#ifndef VKA_MEMU_FIT_H
#define VKA_MEMU_FIT_H

#include <stdint.h>

typedef struct { uint32_t words, asked; uint64_t last; } vka_memu_fit_arena;

// Zero-size entries are not retired candidates. Use recent observations only;
// capacity, allocation and the selected arena's shrink rules remain independent.
static inline int vka_memu_pick_fit_win_ex(const vka_memu_fit_arena *slots, int count, int first,
                                           uint32_t limit, uint64_t acquisition, uint64_t window,
                                           uint32_t min_need) {
    if (slots[first].asked > limit) return first;
    uint32_t need = min_need <= limit ? min_need : 0;
    for (int i = 0; i < count; i++) {
        const vka_memu_fit_arena *a = &slots[i];
        if (a->words && acquisition - a->last <= window && a->asked > need && a->asked <= limit)
            need = a->asked;
    }
    if (need <= slots[first].words) return first;
    int best = first;
    for (int i = 0; i < count; i++) {
        const vka_memu_fit_arena *a = &slots[i];
        if (a->words >= need && a->words <= limit && a->asked <= limit &&
            (best == first || a->words < slots[best].words))
            best = i;
    }
    return best;
}

static inline int vka_memu_pick_fit_win(const vka_memu_fit_arena *slots, int count, int first,
                                        uint32_t limit, uint64_t acquisition, uint64_t window) {
    return vka_memu_pick_fit_win_ex(slots, count, first, limit, acquisition, window, 0);
}

static inline int vka_memu_pick_fit(const vka_memu_fit_arena *slots, int count, int first,
                                    uint32_t limit, uint64_t acquisition) {
    return vka_memu_pick_fit_win(slots, count, first, limit, acquisition, 16);
}

// Quantized 1.5x arena size ladder (MiB -> 32-bit words, 1 MiB = 1<<18 words):
// reduces power-of-2 RAM waste (e.g. 35 MiB -> 48 MiB instead of 64; 88 MiB -> 96 instead of 128).
static inline uint32_t vka_memu_quantize_words(uint64_t asked, uint32_t maxw) {
    static const uint32_t steps_mib[] = { 16, 24, 32, 48, 64, 96, 128, 192, 256 };
    uint32_t floor_w = maxw < (4u << 20) ? maxw : (4u << 20);
    if (asked >= maxw) return maxw;
    uint64_t target = asked + (asked >> 4);   // +6.25% headroom to absorb minor jitter
    if (target < floor_w) return floor_w;
    for (unsigned i = 0; i < (unsigned)(sizeof steps_mib / sizeof steps_mib[0]); i++) {
        uint64_t sw = (uint64_t)steps_mib[i] << 18;
        if (sw > maxw) break;
        if (sw >= target) return (uint32_t)sw;
    }
    return maxw;
}

static inline uint32_t vka_memu_shrink_step(uint32_t cur_words, uint32_t maxw) {
    static const uint32_t steps_mib[] = { 16, 24, 32, 48, 64, 96, 128, 192, 256 };
    uint32_t floor_w = maxw < (4u << 20) ? maxw : (4u << 20);
    uint32_t prev = floor_w;
    for (unsigned i = 0; i < (unsigned)(sizeof steps_mib / sizeof steps_mib[0]); i++) {
        uint64_t sw = (uint64_t)steps_mib[i] << 18;
        if (sw >= cur_words || sw > maxw) break;
        prev = (uint32_t)sw;
    }
    return prev < floor_w ? floor_w : prev;
}

typedef struct {
    uint32_t need_subs;   // consecutive low-usage acquisitions before shrinking one step
    uint32_t idle_subs;   // unused acquisitions before freeing a retired arena
    uint32_t next_words;  // target size after shrinking one step
    uint32_t low_limit;   // asked <= low_limit counts toward low_streak
} vka_memu_policy;

// Pressure-aware asymmetric hysteresis (CAND99-TRANSITIONS):
// - role 0 (primary): largest/newest active arena, held warm to avoid 16->32->48 MiB churn.
// - role 1 (companion secondary): 1 double-buffer arena kept calmer so heavy scenes do not
//   destroy/reallocate 48<->32<->16 MiB every 2 s (1,044 events in 77-min Terradomo/Refugio run).
// - role 2 (excess secondary, arenas 2..5): shrink and free promptly so extra arenas do not accumulate.
static inline vka_memu_policy vka_memu_eval_policy_role(uint32_t words, int role, uint32_t avail_mib, uint32_t maxw) {
    vka_memu_policy p;
    p.next_words = vka_memu_shrink_step(words, maxw);
    if (avail_mib > 0 && avail_mib < 768u) {
        // Emergency pressure (< 768 MiB): never let the companion secondary arena delay RAM recovery.
        p.need_subs = role == 0 ? 192u : 64u;
        p.idle_subs = role == 0 ? 384u : 128u;
        p.low_limit = (uint32_t)(((uint64_t)p.next_words * 3u) / 4u);
    } else if (avail_mib >= 768u && avail_mib < 1200u) {
        p.need_subs = role == 0 ? 192u : (role == 1 ? 160u : 64u);
        p.idle_subs = role == 0 ? 384u : (role == 1 ? 320u : 128u);
        p.low_limit = (uint32_t)(((uint64_t)p.next_words * 3u) / 4u);
    } else if (avail_mib >= 1200u && avail_mib < 1400u) {
        p.need_subs = role == 0 ? 256u : (role == 1 ? 192u : 64u);
        p.idle_subs = role == 0 ? 512u : (role == 1 ? 384u : 128u);
        p.low_limit = (uint32_t)(((uint64_t)p.next_words * 3u) / 4u);
    } else {
        p.need_subs = role == 0 ? 384u : (role == 1 ? 256u : 96u);
        p.idle_subs = role == 0 ? 768u : (role == 1 ? 512u : 192u);
        p.low_limit = (uint32_t)(((uint64_t)p.next_words * 3u) / 4u);
    }
    return p;
}

static inline vka_memu_policy vka_memu_eval_policy(uint32_t words, int is_primary, uint32_t avail_mib, uint32_t maxw) {
    return vka_memu_eval_policy_role(words, is_primary ? 0 : 2, avail_mib, maxw);
}


// Keep one recently regrown 48 MiB arena through a short idle burst when
// moderate pressure would step it back to 32 MiB. Unknown or tighter memory
// uses the original policy. Do not hold when demand would also qualify for
// the next shrink (32 to 24 MiB under this pressure band). Idle frees are independent.
enum { VKA_MEMU_WARM_MIN_MIB = 768, VKA_MEMU_WARM_SUBS = 256, VKA_MEMU_DEMAND_HOLD_SUBS = 256 };
static inline int vka_memu_warm_32_to_48(uint32_t words, uint32_t next_words,
                                        uint32_t avail_mib, uint32_t asked, uint64_t age) {
    return words == (48u << 18) && next_words == (32u << 18) &&
           asked > (21u << 18) && avail_mib >= VKA_MEMU_WARM_MIN_MIB && avail_mib < 1200u && age < VKA_MEMU_WARM_SUBS;
}

// Recent demand floor for primary arena shrink hysteresis:
// prevents shrinking the primary arena below the quantized size of a recent peak batch
// (e.g. 37.6 MiB -> 48 MiB) while still allowing shrink after leaving a heavy zone or in emergency (<576 MiB).
static inline uint32_t vka_memu_demand_floor(uint32_t peak_asked, uint64_t peak_age,
                                             uint32_t avail_mib, uint32_t maxw) {
    if (!peak_asked || peak_age >= VKA_MEMU_DEMAND_HOLD_SUBS) return 0;
    if (avail_mib > 0 && avail_mib < 576u) return 0;
    return vka_memu_quantize_words(peak_asked, maxw);
}

// Bounded demand floor for the active companion double-buffer arena:
// - avail >= 900 MiB: capped at 48 MiB (prevents 48 <-> 32 <-> 16 MiB ping-pong).
// - 768 <= avail < 900 MiB (approaching 10 GiB): tightened to 32 MiB (-16 MiB RAM vs legacy).
// - avail < 768 MiB (emergency): drops immediately to 0 so RAM recovery is never blocked.
static inline uint32_t vka_memu_companion_demand_floor(uint32_t peak_asked, uint64_t peak_age,
                                                       uint32_t avail_mib, uint32_t maxw) {
    if (avail_mib > 0 && avail_mib < 768u) return 0;
    uint32_t f = vka_memu_demand_floor(peak_asked, peak_age, avail_mib, maxw);
    uint32_t cap = (avail_mib > 0 && avail_mib < 900u) ? (32u << 18) : (48u << 18);
    return f > cap ? cap : f;
}

// Strict RAM-bounded protection for the 3rd actively rotating slot of a 3-arena working ring:
// only active when confirmed avail >= 900 MiB, recently acquired (prev_age <= 32), and at most
// 2 other live arenas are newer/in-flight (never covers 4th+ burst arenas). Capped at 32 MiB
// so a 48 MiB 3rd arena still steps down to 32 MiB while eliminating 32 <-> 24 <-> 16 MiB churn.
static inline int vka_memu_is_ring3(int k, int primary, int companion,
                                    uint32_t avail_mib, uint64_t prev_age, int newer_live) {
    return k != primary && k != companion && avail_mib >= 900u &&
           prev_age > 0 && prev_age <= 32u && newer_live <= 2;
}
static inline uint32_t vka_memu_ring3_demand_floor(uint32_t peak_asked, uint64_t peak_age,
                                                   uint32_t avail_mib, uint32_t maxw) {
    if (avail_mib < 900u) return 0;
    uint32_t f = vka_memu_demand_floor(peak_asked, peak_age, avail_mib, maxw);
    uint32_t cap = 32u << 18;
    return f > cap ? cap : f;
}

// Smallest quantized arena ladder step that fits `asked` without overflowing.
// Keeps <= 16 MiB workloads at 16 MiB (no idle RAM bloat) and adds a tight 1 MiB
// guard above 16 MiB so a 45.4 MiB workload maps cleanly to 48 MiB instead of 64 MiB.
static inline uint32_t vka_memu_fit_step_words(uint64_t asked, uint32_t maxw) {
    static const uint32_t steps_mib[] = { 16, 24, 32, 48, 64, 96, 128, 192, 256 };
    uint32_t floor_w = maxw < (4u << 20) ? maxw : (4u << 20);
    if (asked >= maxw) return maxw;
    uint64_t target = asked > (uint64_t)floor_w ? asked + (1u << 18) : asked;
    if (target < floor_w) return floor_w;
    for (unsigned i = 0; i < (unsigned)(sizeof steps_mib / sizeof steps_mib[0]); i++) {
        uint64_t sw = (uint64_t)steps_mib[i] << 18;
        if (sw > maxw) break;
        if (sw >= target) return (uint32_t)sw;
    }
    return maxw;
}

// Two-half-window sliding maximum for recent mesh arena demand (DM_VK_MEMU_NO_OVERFLOW):
// unlike a single-timestamp peak that expires onto a small shadow batch even while heavy
// batches run every frame, this holds the true max over the last [256, 512) acquisitions
// and decays cleanly within ~5-10 s after leaving a heavy zone.
enum { VKA_MEMU_DEMAND_HALF_WIN = 256 };
typedef struct {
    uint32_t cur_max;
    uint32_t prev_max;
    uint64_t win_start;
} vka_memu_demand;

static inline void vka_memu_demand_note(vka_memu_demand *d, uint64_t acq, uint32_t asked) {
    if (!d->win_start) d->win_start = acq;
    if (acq >= d->win_start) {
        uint64_t age = acq - d->win_start;
        if (age >= (uint64_t)VKA_MEMU_DEMAND_HALF_WIN * 2u) {
            d->prev_max = 0;
            d->cur_max = 0;
            d->win_start = acq;
        } else if (age >= (uint64_t)VKA_MEMU_DEMAND_HALF_WIN) {
            d->prev_max = d->cur_max;
            d->cur_max = 0;
            d->win_start = acq;
        }
    }
    if (asked > d->cur_max) d->cur_max = asked;
}

static inline uint32_t vka_memu_demand_recent(const vka_memu_demand *d, uint64_t acq) {
    if (!d->win_start || acq < d->win_start)
        return d->cur_max > d->prev_max ? d->cur_max : d->prev_max;
    uint64_t age = acq - d->win_start;
    if (age >= (uint64_t)VKA_MEMU_DEMAND_HALF_WIN * 2u) return 0;
    if (age >= (uint64_t)VKA_MEMU_DEMAND_HALF_WIN) return d->cur_max;
    return d->cur_max > d->prev_max ? d->cur_max : d->prev_max;
}

// Active working ring up to 4 rotating arenas (primary + companion + 2 rotating slots).
// Prevents shrinking an in-flight working-ring arena below recent heavy-batch demand
// (which caused 48->32 MiB shrink/overflow/full-scene-flash cycles every ~5-6 s), while
// never protecting 5th/6th burst arenas or blocking < 768 MiB emergency RAM recovery.
static inline int vka_memu_is_active_ring(int k, int primary, int companion,
                                          uint32_t avail_mib, uint64_t prev_age, int newer_live) {
    if (k == primary) return 0;
    if (avail_mib > 0 && avail_mib < 768u) return 0;
    if (k == companion) return 1;
    return prev_age > 0 && prev_age <= 32u && newer_live <= 3;
}

static inline uint32_t vka_memu_ring_floor_words(uint32_t recent_asked, int is_primary,
                                                 int is_companion, int is_active_ring,
                                                 uint32_t avail_mib, uint32_t maxw) {
    if (!recent_asked) return 0;
    if (is_primary) {
        if (avail_mib > 0 && avail_mib < 576u) return 0;
        return vka_memu_fit_step_words(recent_asked, maxw);
    }
    if (avail_mib > 0 && avail_mib < 700u) return 0;
    uint32_t cap;
    if (avail_mib > 0 && avail_mib < 768u) {
        if (!is_companion) return 0;
        cap = 48u << 18;
    } else {
        if (!is_companion && !is_active_ring) return 0;
        cap = 64u << 18;
    }
    uint32_t f = vka_memu_fit_step_words(recent_asked, maxw);
    // If a rare > 64 MiB spike (e.g. 95 MiB) exceeded the secondary cap anyway, hold
    // secondary ring arenas at 48 MiB rather than pinning all 3 at 64 MiB (+48 MiB RAM).
    if (f > cap && cap > (48u << 18)) return 48u << 18;
    return f > cap ? cap : f;
}

// Proactive pre-grow target for an arena that would literally overflow `recent_asked`
// (recent_asked > cur_words). Strictly capped at 64 MiB and disabled below 768 MiB
// MemAvailable so rare 95 MiB spikes never bloat all ring arenas and CAND99-RAM is untouched.
static inline uint32_t vka_memu_pregrow_words(uint32_t cur_words, uint32_t recent_asked,
                                              int is_primary, int is_companion, int is_active_ring,
                                              uint32_t avail_mib, uint32_t maxw) {
    if (!recent_asked || recent_asked <= cur_words) return 0;
    if (avail_mib > 0 && avail_mib < 768u) return 0;
    if (!is_primary && !is_companion && !is_active_ring && cur_words > 0) return 0;
    uint32_t cap = 64u << 18;
    if (cap > maxw) cap = maxw;
    uint32_t target = vka_memu_fit_step_words(recent_asked, maxw);
    if (target > cap) target = cap > (48u << 18) ? (48u << 18) : cap;
    return target > cur_words ? target : 0;
}

// The least recently used slot is often the next one acquired, so "excess"
// alone does not mean a cold workload. Track actual 32 MiB crossings per
// allocation. Equal-size role changes never refresh this window.
typedef struct { uint64_t peak; uint32_t quiet; int retained; } vka_memu_peak;
static inline void vka_memu_crossing(vka_memu_peak *p, uint64_t now, uint32_t asked) {
    if (asked > (32u << 18)) { p->peak = now; p->quiet = 0; }
    else if (p->quiet < 192) ++p->quiet;
}
static inline int vka_memu_retain_peak(vka_memu_peak *p, uint64_t now, uint32_t avail,
                                        uint32_t words, uint32_t next, unsigned others) {
    p->retained = p->peak && now >= p->peak && now - p->peak < 768 &&
                  p->quiet < 192 && avail >= 832 && others < 2 &&
                  words == (48u << 18) && next == (32u << 18);
    return p->retained;
}

// Setup charges even failed allocations. The word counter must never alias
// a live range by wrapping. place() charges at most cap plus alignment-1,
// and for a nonempty stream its alignment cannot exceed the stream size.
// Task payloads are separate and have a bounded dispatch count.
static inline int vka_memu_charge_fits(uint64_t *sum, uint32_t cap, uint32_t task_groups, uint32_t payload_words) {
    uint64_t charge = cap ? (uint64_t)cap * 2u - 1u : 0;
    if (task_groups) {
        // Failed task allocation leaves ntask zero. A successful one
        // can charge at most cap before place() runs.
        uint64_t task = (uint64_t)task_groups * (payload_words + 1ull);
        charge += cap;
        if (task > charge) charge = task;
        if (charge > UINT32_MAX) charge = UINT32_MAX; // isolate this draw
    }
    if (*sum + charge > UINT32_MAX) return 0;
    *sum += charge;
    return 1;
}

#endif
