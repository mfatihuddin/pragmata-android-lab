#ifndef VKA_PHANDOFF_H
#define VKA_PHANDOFF_H

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <time.h>

// Present-first handoff (CAND79 -> CAND94):
// Prevents vk-replay from submitting a host-signaled FSR4 timeline wait (which parks Turnip's
// VK_QUEUE_SUBMIT_MODE_DEFERRED queue) right ahead of an already-acquired frame present (or LSFG
// compute submit) in the brief window before vkQueueSubmit().
// Preserves 100% of CAND76C's vka_fsr4_sync_drain() anti-tearing guarantee as safety net.
// Leaf lock: never acquires V.qmu, g_pmu, g_f4_pmu, or g_fmu.

enum {
    VKA_PH_NO_WAIT = 0,
    VKA_PH_HIT = 1,        // vk-present completed its queue submit in time
    VKA_PH_NPU_EARLY = 2,  // FSR4 timeline was signaled before present finished
    VKA_PH_ABORT = 3,      // hung, surface gone, or gate pending
    VKA_PH_TIMEOUT = 4     // bounded timeout expired; caller proceeds normally
};

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    _Atomic uint64_t fill_seq;
    _Atomic uint64_t sub_seq;
    _Atomic int active;
    _Atomic uint64_t n_checks, n_yields, n_hit, n_npu_early, n_abort, n_timeout;
    _Atomic uint64_t wait_ns_sum, wait_ns_max;
} vka_phandoff;

#define VKA_PHANDOFF_INIT { \
    .mu = PTHREAD_MUTEX_INITIALIZER, \
    .cv = PTHREAD_COND_INITIALIZER, \
    .fill_seq = 0, .sub_seq = 0, .active = 0 \
}

static inline void vka_ph_set_active(vka_phandoff *ph, int on) {
    pthread_mutex_lock(&ph->mu);
    atomic_store_explicit(&ph->active, on ? 1 : 0, memory_order_release);
    if (!on) pthread_cond_broadcast(&ph->cv);
    pthread_mutex_unlock(&ph->mu);
}

static inline void vka_ph_arm(vka_phandoff *ph, uint64_t seq) {
    if (!seq) return;
    pthread_mutex_lock(&ph->mu);
    if (seq > atomic_load_explicit(&ph->fill_seq, memory_order_relaxed))
        atomic_store_explicit(&ph->fill_seq, seq, memory_order_release);
    pthread_mutex_unlock(&ph->mu);
}

static inline void vka_ph_done(vka_phandoff *ph, uint64_t seq) {
    if (!seq) return;
    pthread_mutex_lock(&ph->mu);
    if (seq > atomic_load_explicit(&ph->sub_seq, memory_order_relaxed))
        atomic_store_explicit(&ph->sub_seq, seq, memory_order_release);
    pthread_cond_broadcast(&ph->cv);
    pthread_mutex_unlock(&ph->mu);
}

static inline void vka_ph_wake(vka_phandoff *ph) {
    pthread_mutex_lock(&ph->mu);
    pthread_cond_broadcast(&ph->cv);
    pthread_mutex_unlock(&ph->mu);
}

static inline int vka_ph_wait(vka_phandoff *ph, uint64_t fsr4_wait_seq,
                              const _Atomic uint64_t *sig_done_seq,
                              uint64_t timeout_ns,
                              int (*stop_fn)(void *ctx), void *ctx,
                              uint64_t (*now_ns_fn)(void)) {
    if (!fsr4_wait_seq || !timeout_ns) return VKA_PH_NO_WAIT;
    atomic_fetch_add_explicit(&ph->n_checks, 1, memory_order_relaxed);
    if (!atomic_load_explicit(&ph->active, memory_order_acquire)) return VKA_PH_NO_WAIT;
    if (stop_fn && stop_fn(ctx)) return VKA_PH_NO_WAIT;
    if (sig_done_seq && fsr4_wait_seq <= atomic_load_explicit(sig_done_seq, memory_order_acquire))
        return VKA_PH_NO_WAIT;
    uint64_t target = atomic_load_explicit(&ph->fill_seq, memory_order_acquire);
    if (target <= atomic_load_explicit(&ph->sub_seq, memory_order_acquire))
        return VKA_PH_NO_WAIT;

    uint64_t t0 = now_ns_fn ? now_ns_fn() : 0;
    struct timespec dl;
    clock_gettime(CLOCK_REALTIME, &dl);
    uint64_t ns = (uint64_t)dl.tv_nsec + (timeout_ns > 1000000000ull ? 1000000000ull : timeout_ns);
    dl.tv_sec += (time_t)(ns / 1000000000ull);
    dl.tv_nsec = (long)(ns % 1000000000ull);

    int res = VKA_PH_TIMEOUT;
    pthread_mutex_lock(&ph->mu);
    for (;;) {
        if (atomic_load_explicit(&ph->sub_seq, memory_order_acquire) >= target) { res = VKA_PH_HIT; break; }
        if (sig_done_seq && fsr4_wait_seq <= atomic_load_explicit(sig_done_seq, memory_order_acquire)) { res = VKA_PH_NPU_EARLY; break; }
        if (!atomic_load_explicit(&ph->active, memory_order_acquire) || (stop_fn && stop_fn(ctx))) { res = VKA_PH_ABORT; break; }
        int rc = pthread_cond_timedwait(&ph->cv, &ph->mu, &dl);
        if (rc == ETIMEDOUT) {
            if (atomic_load_explicit(&ph->sub_seq, memory_order_acquire) >= target) res = VKA_PH_HIT;
            else if (sig_done_seq && fsr4_wait_seq <= atomic_load_explicit(sig_done_seq, memory_order_acquire)) res = VKA_PH_NPU_EARLY;
            else if (!atomic_load_explicit(&ph->active, memory_order_acquire) || (stop_fn && stop_fn(ctx))) res = VKA_PH_ABORT;
            else res = VKA_PH_TIMEOUT;
            break;
        }
    }
    pthread_mutex_unlock(&ph->mu);

    uint64_t dt = now_ns_fn ? (now_ns_fn() - t0) : 0;
    atomic_fetch_add_explicit(&ph->n_yields, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&ph->wait_ns_sum, dt, memory_order_relaxed);
    uint64_t mx = atomic_load_explicit(&ph->wait_ns_max, memory_order_relaxed);
    while (dt > mx && !atomic_compare_exchange_weak_explicit(&ph->wait_ns_max, &mx, dt, memory_order_relaxed, memory_order_relaxed)) {}
    if (res == VKA_PH_HIT) atomic_fetch_add_explicit(&ph->n_hit, 1, memory_order_relaxed);
    else if (res == VKA_PH_NPU_EARLY) atomic_fetch_add_explicit(&ph->n_npu_early, 1, memory_order_relaxed);
    else if (res == VKA_PH_ABORT) atomic_fetch_add_explicit(&ph->n_abort, 1, memory_order_relaxed);
    else atomic_fetch_add_explicit(&ph->n_timeout, 1, memory_order_relaxed);
    return res;
}

#endif
