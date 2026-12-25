// PRAGMATA 196608: the engine floors the half-size DLSS preset after its
// optimal-settings query. Change the finalized performance sizes before the
// caller uses the table to configure rendering. Leave the other modes alone.
//
// Optional Dynamic Resolution Scaling (DM_VK_ASTRA_DRS, default 0 = OFF):
// Verified on PRAGMATA main (b83eeb94da35ff07d0cfa955875e8258):
//  - main+0x14d1528 (add sp, sp, #0x170): DLSS table ready (size[0]=opt, size[1]=max, size[2]=min).
//  - main+0x44ece04 (fminnm s1, s0, s8): DlssBackend::updateDynamicRenderSize clamp entry.
//    Non-branch, non-PC-relative, x16 dead. Writing s0 via fpsimd_context drives RE Engine's
//    native DLSS dynamic render size while keeping RenderConfig+264 == 0 (the game's own C#
//    DRS script stays dormant). Zero probes are installed at 0x44ece04 when DM_VK_ASTRA_DRS=0.
//
// Signal safety (SIGTRAP):
//  - Both prg_scale_sizes() (DRS path) and prg_drs_apply_scale() are strictly lock-free and
//    async-signal-safe: zero pthread_mutex_lock, zero stdio/LOG, zero heap allocation.
//  - Session configuration is published from SIGTRAP to replay/present via a non-blocking
//    atomic seqlock (g_drs_cfg_seq + g_drs_pub_lock atomic_flag) and lazy-consumed on the
//    replay thread in nvn_dlss_drs_observe().
#include "dm.h"
#include "../../gfx/nvn/dlss_scale.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <unistd.h>
#if defined(__linux__) && defined(__aarch64__)
#include <asm/sigcontext.h>
#endif

enum {
    OFF_HALF_SIZE_STORE = 0x14d13a8,
    OFF_TABLE_LOAD = 0x14d14d4,
    OFF_SIZE_READY = 0x14d1528,
    OFF_DRS_FLAG_LOAD = 0x44ecdf8,
    OFF_DRS_MIN_ADRP = 0x44ece00,
    OFF_DRS_CLAMP = 0x44ece04,
    OFF_DRS_MIN_LOAD = 0x44ece08,
    OFF_DRS_MAX_LOAD = 0x44ece10,
};
int dm_probe_register(module_t *m, uint64_t off, uint32_t expect_insn, void (*fn)(ucontext_t *));

static int vision_parse_graph(const char *graph) {
    if (!graph || !*graph) return 0;
    if (!strcmp(graph, "1") || !strcmp(graph, "1080") || !strcmp(graph, "p26-1080")) return 1;
    if (!strcmp(graph, "3") || !strcmp(graph, "720") || !strcmp(graph, "p26-720")) return 3;
    return 0;
}
static int requested_pct, vision_level, vision_graph, drs_mode;
static int vision_request(uint32_t ow, uint32_t oh) {
    if (vision_level == 8)
        return vision_graph == 3 && dlss_scale_is_720_out(ow, oh) ? VISION_720_ULTRALIGHT : 0;
    if (vision_level == 7)
        return vision_graph == 3 && dlss_scale_is_720_out(ow, oh) ? VISION_720_MIN : 0;
    if (vision_level == 6) {
        if (vision_graph == 3 && dlss_scale_is_720_out(ow, oh)) return VISION_720_ULTRA;
        if (vision_graph == 1 && dlss_scale_is_864_out(ow, oh)) return VISION_864_ULTRA;
        return 0;
    }
    if (vision_level == 5) {
        if (vision_graph == 3 && dlss_scale_is_720_out(ow, oh)) return VISION_720_EXTREME;
        if (vision_graph == 1 && dlss_scale_is_864_out(ow, oh)) return VISION_864_EXTREME;
        return 0;
    }
    if (vision_level == 4) {
        if (vision_graph == 3 && dlss_scale_is_720_out(ow, oh)) return VISION_720_TURBO;
        if (vision_graph == 1 && dlss_scale_is_864_out(ow, oh)) return VISION_864_TURBO;
        return 0;
    }
    if (vision_level == 3) {
        if (vision_graph == 3 && dlss_scale_is_720_out(ow, oh)) return VISION_720_FLUID;
        if (vision_graph == 1 && dlss_scale_is_864_out(ow, oh)) return VISION_864_FLUID;
        return 0;
    }
    if (vision_level != 1 && vision_level != 2) return 0;
    if (dlss_scale_is_720_out(ow, oh) && (vision_graph == 1 || vision_graph == 3))
        return vision_level == 1 ? VISION_720_MID : VISION_720_HIGH;
    if (dlss_scale_is_864_out(ow, oh) && vision_graph == 1)
        return vision_level == 1 ? VISION_864_MID : VISION_864_HIGH;
    return 0;
}
static uintptr_t page_mask;
static _Atomic int applied_pct = 100;
static atomic_flag reported_mismatch = ATOMIC_FLAG_INIT;

// Lock-free seqlock-published DRS session config (written in SIGTRAP without
// blocking, read lock-free on replay/present threads).
// Every published word is _Atomic uint32_t so concurrent seqlock reads and
// signal-handler republishes are strictly C11 data-race-free (TSan clean).
enum { DRS_PUB_WORDS = 10 + 2 * ASTRA_DRS_MAX_STEPS };
_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "DRS signal atomics must be lock-free");
static atomic_flag g_drs_pub_busy = ATOMIC_FLAG_INIT;
static _Atomic uint32_t g_drs_cfg_seq = 0; // odd = writer active, even = stable
static _Atomic uint32_t g_drs_cfg_ver = 0; // incremented on each published config
static _Atomic uint32_t g_drs_pub_words[DRS_PUB_WORDS];
static _Atomic int g_drs_active = 0;
static _Atomic uint32_t g_drs_scale_bits = 0x3f800000u; // 1.0f
static _Atomic uint32_t g_drs_mismatch_out = 0; // deferred log from SIGTRAP (ow<<16 | oh)
static int g_drs_probe_ok = 0;

// Replay-thread-only adaptive controller state (NEVER touched by any signal handler!).
static pthread_mutex_t g_drs_obs_mu = PTHREAD_MUTEX_INITIALIZER;
static astra_drs_ctrl_t g_drs_ctrl;
static uint32_t g_drs_ctrl_ver = 0;
static uint32_t g_drs_last_seen_w, g_drs_last_seen_h;
static int g_drs_logged_mismatch = 0;

static inline uint32_t drs_f32_bits(float v) {
    uint32_t b = 0;
    memcpy(&b, &v, sizeof b);
    return b;
}

static inline void drs_pack_cfg_words(const astra_drs_cfg_t *c, uint32_t w[DRS_PUB_WORDS]) {
    w[0] = (uint32_t)c->active;
    w[1] = (uint32_t)c->mode;
    w[2] = (uint32_t)c->graph;
    w[3] = c->ow;
    w[4] = c->oh;
    w[5] = c->max_w;
    w[6] = c->max_h;
    w[7] = c->min_w;
    w[8] = c->min_h;
    w[9] = (uint32_t)c->nsteps;
    for (int i = 0; i < ASTRA_DRS_MAX_STEPS; i++) {
        w[10 + i] = c->step_w[i];
        w[10 + ASTRA_DRS_MAX_STEPS + i] = c->step_h[i];
    }
}

static inline void drs_unpack_cfg_words(const uint32_t w[DRS_PUB_WORDS], astra_drs_cfg_t *c) {
    memset(c, 0, sizeof *c);
    c->active = (int)w[0];
    c->mode = (int)w[1];
    c->graph = (int)w[2];
    c->ow = w[3];
    c->oh = w[4];
    c->max_w = w[5];
    c->max_h = w[6];
    c->min_w = w[7];
    c->min_h = w[8];
    c->nsteps = (int)w[9];
    for (int i = 0; i < ASTRA_DRS_MAX_STEPS; i++) {
        c->step_w[i] = w[10 + i];
        c->step_h[i] = w[10 + ASTRA_DRS_MAX_STEPS + i];
    }
}

// Non-blocking, async-signal-safe config publisher (called only from SIGTRAP).
// Never spins: if another writer is concurrently publishing, drops this write cleanly.
static int drs_publish_cfg_sig(const astra_drs_cfg_t *cfg) {
    if (atomic_flag_test_and_set_explicit(&g_drs_pub_busy, memory_order_acquire))
        return 0;
    uint32_t w[DRS_PUB_WORDS];
    drs_pack_cfg_words(cfg, w);
    uint32_t seq = atomic_load_explicit(&g_drs_cfg_seq, memory_order_relaxed);
    atomic_store_explicit(&g_drs_cfg_seq, seq + 1u, memory_order_relaxed); // odd: writing
    atomic_thread_fence(memory_order_release);
    for (int i = 0; i < DRS_PUB_WORDS; i++)
        atomic_store_explicit(&g_drs_pub_words[i], w[i], memory_order_relaxed);
    atomic_store_explicit(&g_drs_scale_bits, 0x3f800000u, memory_order_relaxed);
    atomic_fetch_add_explicit(&g_drs_cfg_ver, 1u, memory_order_relaxed);
    atomic_thread_fence(memory_order_release);
    atomic_store_explicit(&g_drs_cfg_seq, seq + 2u, memory_order_release); // even: stable
    atomic_store_explicit(&g_drs_active, 1, memory_order_release);
    atomic_flag_clear_explicit(&g_drs_pub_busy, memory_order_release);
    return 1;
}

// Lock-free seqlock reader (safe from any thread, zero mutexes, C11/TSan data-race-free).
static int drs_read_cfg_lockfree(astra_drs_cfg_t *out, uint32_t *ver_out) {
    if (!atomic_load_explicit(&g_drs_active, memory_order_acquire)) {
        if (out) memset(out, 0, sizeof *out);
        return 0;
    }
    for (int tries = 0; tries < 64; tries++) {
        uint32_t s1 = atomic_load_explicit(&g_drs_cfg_seq, memory_order_acquire);
        if (s1 & 1u) continue;
        uint32_t w[DRS_PUB_WORDS];
        for (int i = 0; i < DRS_PUB_WORDS; i++)
            w[i] = atomic_load_explicit(&g_drs_pub_words[i], memory_order_relaxed);
        uint32_t ver = atomic_load_explicit(&g_drs_cfg_ver, memory_order_acquire);
        atomic_thread_fence(memory_order_acquire);
        uint32_t s2 = atomic_load_explicit(&g_drs_cfg_seq, memory_order_acquire);
        if (s1 == s2 && !(s2 & 1u)) {
            astra_drs_cfg_t tmp;
            drs_unpack_cfg_words(w, &tmp);
            if (out) *out = tmp;
            if (ver_out) *ver_out = ver;
            return tmp.active;
        }
    }
    if (out) memset(out, 0, sizeof *out);
    return 0;
}

int nvn_dlss_render_scale(void) {
    return atomic_load_explicit(&applied_pct, memory_order_acquire);
}

int nvn_dlss_drs_active(void) {
    return atomic_load_explicit(&g_drs_active, memory_order_acquire);
}

int nvn_dlss_drs_cfg(astra_drs_cfg_t *out) {
    if (!out) return 0;
    return drs_read_cfg_lockfree(out, NULL);
}

int nvn_dlss_drs_backing_size(uint32_t *max_w, uint32_t *max_h) {
    astra_drs_cfg_t cfg;
    if (!drs_read_cfg_lockfree(&cfg, NULL) || !cfg.max_w || !cfg.max_h) return 0;
    if (max_w) *max_w = cfg.max_w;
    if (max_h) *max_h = cfg.max_h;
    return 1;
}

#if defined(__linux__) && defined(__aarch64__)
static float *drs_uc_sreg(ucontext_t *uc, int n) {
    struct _aarch64_ctx *h = (struct _aarch64_ctx *)(void *)uc->uc_mcontext.__reserved;
    for (int k = 0; k < 32 && h->magic && h->size; k++) {
        if (h->magic == FPSIMD_MAGIC)
            return (float *)(void *)&((struct fpsimd_context *)(void *)h)->vregs[n];
        h = (struct _aarch64_ctx *)(void *)((char *)h + h->size);
    }
    return NULL;
}
#else
static float *drs_uc_sreg(ucontext_t *uc, int n) { (void)uc; (void)n; return NULL; }
#endif

// Called in SIGTRAP at main+0x44ece04 (fminnm s1, s0, s8).
// Strictly async-signal-safe: lock-free atomic reads only.
static void prg_drs_apply_scale(ucontext_t *uc) {
    if (!atomic_load_explicit(&g_drs_active, memory_order_acquire)) return;
    uint32_t bits = atomic_load_explicit(&g_drs_scale_bits, memory_order_acquire);
    if (bits == 0x3f800000u) return; // 1.0f already in s0 when RenderConfig+264==0
    float *s0 = drs_uc_sreg(uc, 0);
    if (!s0) return;
    float target = 1.0f;
    memcpy(&target, &bits, sizeof target);
    if (target >= 0.1f && target <= 1.0f) *s0 = target;
}

// Replay-thread-only observer (never called from SIGTRAP).
void nvn_dlss_drs_observe(uint64_t now_ns, uint64_t frame_id,
                          uint64_t gpu_sample_frame, double gpu_ms,
                          uint64_t pso_made, int fsr4_reset,
                          uint32_t rw, uint32_t rh) {
    uint32_t mm = atomic_load_explicit(&g_drs_mismatch_out, memory_order_acquire);
    if (mm && !g_drs_logged_mismatch) {
        g_drs_logged_mismatch = 1;
        LOG("ASTRA DRS: unexpected or unwritable DLSS size records for %ux%u, keeping fixed table",
            mm >> 16, mm & 0xffffu);
    }

    astra_drs_cfg_t cfg;
    uint32_t ver = 0;
    if (!drs_read_cfg_lockfree(&cfg, &ver)) return;

    int armed_log = 0;
    int ev = ASTRA_DRS_EV_NONE;
    uint32_t old_w = 0, old_h = 0, new_w = 0, new_h = 0;
    double real_fps = 0.0;
    float p50 = 0.0f, p90 = 0.0f;
    uint32_t transitions = 0, stale_rej = 0;
    int mode = 0;
    int size_confirmed = 0;

    pthread_mutex_lock(&g_drs_obs_mu);
    if (ver != g_drs_ctrl_ver) {
        astra_drs_ctrl_init(&g_drs_ctrl, &cfg);
        g_drs_ctrl_ver = ver;
        g_drs_last_seen_w = g_drs_last_seen_h = 0;
        armed_log = 1;
    }
    if (g_drs_ctrl.cfg.active) {
        if (rw && rh && (rw != g_drs_last_seen_w || rh != g_drs_last_seen_h)) {
            g_drs_last_seen_w = rw;
            g_drs_last_seen_h = rh;
            size_confirmed = 1;
        }
        int prev_idx = g_drs_ctrl.cur_idx;
        ev = astra_drs_ctrl_sample(&g_drs_ctrl, now_ns, frame_id, rw, rh,
                                   gpu_sample_frame, gpu_ms, pso_made, fsr4_reset);
        old_w = g_drs_ctrl.cfg.step_w[prev_idx];
        old_h = g_drs_ctrl.cfg.step_h[prev_idx];
        new_w = g_drs_ctrl.cfg.step_w[g_drs_ctrl.cur_idx];
        new_h = g_drs_ctrl.cfg.step_h[g_drs_ctrl.cur_idx];
        real_fps = g_drs_ctrl.last_real_fps;
        p50 = g_drs_ctrl.last_gpu_p50;
        p90 = g_drs_ctrl.last_gpu_p90;
        transitions = g_drs_ctrl.transitions;
        stale_rej = g_drs_ctrl.rejected_stale_gpu;
        mode = g_drs_ctrl.cfg.mode;
        if (ev == ASTRA_DRS_EV_STEP || ev == ASTRA_DRS_EV_TIMEOUT) {
            float s = astra_drs_scale_for_step(&g_drs_ctrl.cfg, g_drs_ctrl.cur_idx);
            atomic_store_explicit(&g_drs_scale_bits, drs_f32_bits(s), memory_order_release);
        }
    }
    pthread_mutex_unlock(&g_drs_obs_mu);

    if (armed_log) {
        LOG("ASTRA DRS: armed mode=%s graph=%d output=%ux%u ladder=%ux%u..%ux%u (%d steps)",
            astra_drs_mode_name(cfg.mode),
            cfg.graph, cfg.ow, cfg.oh, cfg.min_w, cfg.min_h, cfg.max_w, cfg.max_h, cfg.nsteps);
    }
    if (size_confirmed) {
        LOG("ASTRA DRS: engine active input size %ux%u (frame=%llu)",
            rw, rh, (unsigned long long)frame_id);
    }
    if (ev == ASTRA_DRS_EV_STEP) {
        LOG("ASTRA DRS: request %s %ux%u -> %ux%u (real_fps=%.1f gpu_p50=%.1fms gpu_p90=%.1fms transitions=%u stale_gpu_rej=%u mode=%s)",
            new_w < old_w ? "DOWN" : "UP", old_w, old_h, new_w, new_h,
            real_fps, p50, p90, transitions, stale_rej, astra_drs_mode_name(mode));
    } else if (ev == ASTRA_DRS_EV_CONFIRMED) {
        LOG("ASTRA DRS: confirmed %ux%u (frame=%llu, transitions=%u)",
            new_w, new_h, (unsigned long long)frame_id, transitions);
    } else if (ev == ASTRA_DRS_EV_TIMEOUT) {
        LOG("ASTRA DRS: confirmation timeout for %ux%u, resynced to observed %ux%u",
            old_w, old_h, new_w, new_h);
    }
}

static void prg_user_max_for_output(uint32_t ow, uint32_t oh, int id, uint32_t *out_w, uint32_t *out_h) {
    if (id) {
        uint32_t vw = (uint32_t)vision_width(id, ow, oh);
        if (vw) {
            *out_w = vw;
            *out_h = vw / 16u * 9u;
            return;
        }
    }
    if (dlss_scale_is_864_out(ow, oh) && requested_pct != 100) {
        int sw = 0, sh = 0;
        dlss_scaled_input(requested_pct, &sw, &sh);
        *out_w = (uint32_t)sw;
        *out_h = (uint32_t)sh;
        return;
    }
    *out_w = ow / 2u;
    *out_h = oh / 2u;
}

static void prg_scale_sizes(ucontext_t *uc) {
    // The epilogue still has the table in x8 and no subsequent use of x16.
    uintptr_t table = PLAT_UC_X(uc, 8);
    uint32_t output[2];
    prg_dlss_size_entry entries[2];
    const uintptr_t start = table + 0x10;
    if (!table || table > UINTPTR_MAX - 0x50 || (table & 3) ||
        plat_mem_read(table, output, sizeof output) ||
        !dlss_scale_fsr4_out_allowed(output[0], output[1]))
        return;

    int id = vision_request(output[0], output[1]);

    // Optional DRS path (only when DM_VK_ASTRA_DRS != 0 and probe verified).
    // Strictly async-signal-safe: zero mutexes, zero stdio/LOG, zero heap allocations.
    if (drs_mode != ASTRA_DRS_OFF && g_drs_probe_ok) {
        uint32_t umax_w = 0, umax_h = 0;
        prg_user_max_for_output(output[0], output[1], id, &umax_w, &umax_h);
        astra_drs_cfg_t cfg;
        if (astra_drs_cfg_init(&cfg, drs_mode, vision_graph, output[0], output[1], umax_w, umax_h)) {
            if ((start & page_mask) != ((start + sizeof entries - 1) & page_mask) ||
                plat_mem_read(start, entries, sizeof entries) ||
                !prg_dlss_scale_entries_range(entries, output[0], output[1],
                                              cfg.max_w, cfg.max_h, cfg.min_w, cfg.min_h) ||
                plat_mem_write(start, entries, sizeof entries)) {
                uint32_t packed = ((output[0] & 0xffffu) << 16) | (output[1] & 0xffffu);
                atomic_store_explicit(&g_drs_mismatch_out, packed, memory_order_release);
                return;
            }
            if (drs_publish_cfg_sig(&cfg)) {
                if (id) atomic_store_explicit(&applied_pct, id, memory_order_release);
                else if (dlss_scale_is_864_out(output[0], output[1]))
                    atomic_store_explicit(&applied_pct, requested_pct, memory_order_release);
            }
            return;
        }
    }

    if (!id && (!dlss_scale_is_864_out(output[0], output[1]) || requested_pct == 100 ||
                atomic_load_explicit(&applied_pct, memory_order_acquire) > 100)) return;

    // One page and one write for the two records. The engine has finished
    // initializing this preset table and the caller has not resumed.
    if ((start & page_mask) != ((start + sizeof entries - 1) & page_mask) ||
        plat_mem_read(start, entries, sizeof entries) ||
        !(id ? vision_entries(entries, id, output[0], output[1]) :
               prg_dlss_scale_entries(entries, requested_pct)) ||
        plat_mem_write(start, entries, sizeof entries)) {
        if (!atomic_flag_test_and_set_explicit(&reported_mismatch, memory_order_relaxed))
            LOG("prg render scale: unexpected or unwritable half-size records for %ux%u, table unchanged", output[0], output[1]);
        return;
    }
    if (id) {
        if (atomic_exchange_explicit(&applied_pct, id, memory_order_acq_rel) != id)
            LOG("ASTRA VISION: level=%d render=%ux%u output=%ux%u graph=%d", vision_level, entries[0].size[0][0],
                entries[0].size[0][1], output[0], output[1], vision_graph);
    } else if (atomic_exchange_explicit(&applied_pct, requested_pct, memory_order_acq_rel) != requested_pct)
        LOG("prg render scale: engine performance table 768x432 -> %ux%u, output 1536x864 (DM_VK_RENDER_SCALE=%d)",
            entries[0].size[0][0], entries[0].size[0][1], requested_pct);
}

void prg_render_scale_install(void) {
    requested_pct = dlss_scale_pct(getenv("DM_VK_RENDER_SCALE"));
    if (strcmp(DM_GAME_ID, PRG_DLSS_TITLE)) return;
    const char *level = getenv("DM_VK_ASTRA_VISION");
    const char *dlss = getenv("DM_VK_DLSS"), *graph = getenv("DM_VK_FSR4_GRAPH");
    drs_mode = astra_drs_parse_mode(getenv("DM_VK_ASTRA_DRS"));
    vision_level = level && !strcmp(level, "8") ? 8 : level && !strcmp(level, "7") ? 7 :
                   level && !strcmp(level, "6") ? 6 : level && !strcmp(level, "5") ? 5 :
                   level && !strcmp(level, "4") ? 4 : level && !strcmp(level, "3") ? 3 :
                   level && !strcmp(level, "2") ? 2 : level && !strcmp(level, "1") ? 1 : 0;
    vision_graph = vision_parse_graph(graph);
    if (!dlss || strcmp(dlss, "5") || !vision_graph) {
        if (vision_level) LOG("ASTRA VISION: requires explicit P26-720 or P26-1080 and FSR4, keeping profile");
        if (drs_mode) LOG("ASTRA DRS: requires explicit P26-720 or P26-1080 and FSR4 (900p excluded), staying fixed");
        vision_level = 0;
        drs_mode = ASTRA_DRS_OFF;
    }
    if (requested_pct == 100 && !vision_level && !drs_mode) return;
    module_t *main = NULL;
    for (int i = 0; i < g_nmod; i++)
        if (!strcmp(g_mod[i].name, "main")) { main = &g_mod[i]; break; }
    if (!main || strcmp(main->build_id, PRG_DLSS_BUILD)) return;
    if (main->text_end < OFF_SIZE_READY + sizeof(uint32_t) ||
        *(const uint32_t *)(main->base + OFF_HALF_SIZE_STORE) != 0x29032d2au ||
        *(const uint32_t *)(main->base + OFF_TABLE_LOAD) != 0xf942da68u) {
        LOG("prg render scale: unexpected size initializer; keeping engine defaults");
        return;
    }
    page_mask = ~((uintptr_t)getpagesize() - 1);
    dm_probe_register(main, OFF_SIZE_READY, 0x9105c3ffu, prg_scale_sizes);

    if (drs_mode != ASTRA_DRS_OFF) {
        if (main->text_end >= OFF_DRS_MAX_LOAD + sizeof(uint32_t) &&
            *(const uint32_t *)(main->base + OFF_DRS_FLAG_LOAD) == 0x39442308u &&
            *(const uint32_t *)(main->base + OFF_DRS_MIN_ADRP) == 0xd001bae8u &&
            *(const uint32_t *)(main->base + OFF_DRS_CLAMP) == 0x1e287801u &&
            *(const uint32_t *)(main->base + OFF_DRS_MIN_LOAD) == 0xbd4a1d02u &&
            *(const uint32_t *)(main->base + OFF_DRS_MAX_LOAD) == 0x29442d0au &&
            dm_probe_register(main, OFF_DRS_CLAMP, 0x1e287801u, prg_drs_apply_scale) == 0) {
            g_drs_probe_ok = 1;
            LOG("ASTRA DRS: verified main+0x%x probe (mode=%s, graph=%d)",
                OFF_DRS_CLAMP, astra_drs_mode_name(drs_mode), vision_graph);
        } else {
            LOG("ASTRA DRS: unexpected updateDynamicRenderSize code; keeping fixed resolution");
            drs_mode = ASTRA_DRS_OFF;
        }
    }
}
