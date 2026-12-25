// Present-thread only. Anchors the real half of a DUET x2 pair to the
// generated image's predicted hardware VSync tick on high-refresh panels
// (90-165 Hz), using live actualPresentTime feedback from
// VK_GOOGLE_display_timing to track both VSync grid phase and SurfaceFlinger's
// minimum latch-to-scanout offset (L_SF).
//
// Invariants:
// - Never mutates g_last_desired (the VELOCITY / LOWLAG anchor clock stays
//   untouched, preventing lag accumulation across frames).
// - Enforces strict >= 1 refresh monotonic separation on every consecutive
//   present request (both Real(N-1) -> Gen(N) and Gen(N) -> Real(N)), so
//   anchoring Real(N) can never cause desiredPresentTime inversions, sub-1R
//   request collisions, or SurfaceFlinger FIFO jams on Gen(N+1).
// - At steady 30 FPS, the Real(N-1) -> Gen(N) floor (V_real + 1*R) lies well
//   ahead of Gen(N)'s earliest physical scanout (V_real + 2*R), adding +0.0 ms
//   to Gen(N) while preserving full early-miss observability for L_SF.
// - Never pulls Real(N) earlier than want or shifts it past +2 refreshes.
// - Never runs when DM_VK_ASTRA_FG_LOWLAG != 1 (Off=0 / Response=2 untouched),
//   when sync_present is off, or when period <= 1.5 * refresh (e.g. 60->120).
#pragma once
#include <stdint.h>

typedef struct {
    uint32_t ticket;
    uint64_t submit_ns;
    uint64_t desired_gen;
    uint64_t v_est;
    int is_asap;
} vka_fg_grid_req;

typedef struct {
    vka_fg_grid_req ring[16];
    uint64_t grid_v;           // most recent actualPresentTime on the live VSync grid
    uint64_t l_est;            // estimated SurfaceFlinger latch-to-scanout floor (ns)
    int l_inited;
    uint32_t cur_ticket;
    uint64_t cur_v_est;
    uint64_t cur_gen_target;   // actual target (pre -R/2) sent for Gen(N)
    uint64_t last_real_target; // actual target (pre -R/2) sent for anchored Real(N-1)
    int cur_valid;
    // Mode-segregated telemetry (flushed every 300 real pairs)
    uint64_t n_pairs, n_anchored, n_gen_floored, shift_sum_ns;
    uint64_t obs_hit, obs_early, obs_late;
} vka_fg_grid;

static inline void vka_fg_grid_clear(vka_fg_grid *g) {
    *g = (vka_fg_grid){0};
}

static inline void vka_fg_grid_reset_pair(vka_fg_grid *g) {
    g->cur_valid = 0;
    g->cur_ticket = 0;
    g->cur_v_est = 0;
    g->cur_gen_target = 0;
    g->last_real_target = 0;
}

static inline void vka_fg_grid_reset_stats(vka_fg_grid *g) {
    g->n_pairs = g->n_anchored = g->n_gen_floored = g->shift_sum_ns = 0;
    g->obs_hit = g->obs_early = g->obs_late = 0;
}

static inline int vka_fg_grid_tick_ok(uint64_t tick) {
    return tick >= 6000000ull && tick <= 11500000ull;   // ~87 Hz .. ~167 Hz
}

static inline uint64_t vka_fg_grid_next_vsync(uint64_t t, uint64_t anchor, uint64_t tick) {
    if (!anchor || !tick) return 0;
    uint64_t dist = t >= anchor ? t - anchor : anchor - t;
    if (dist > 500000000ull) return 0;   // stale grid anchor (> 500 ms)
    if (t <= anchor) {
        uint64_t back = (anchor - t) / tick;
        return anchor - back * tick;
    }
    uint64_t fwd = (t - anchor + tick - 1ull) / tick;
    return anchor + fwd * tick;
}

static inline void vka_fg_grid_note_vsync(vka_fg_grid *g, uint64_t actual_ns) {
    if (actual_ns > g->grid_v) g->grid_v = actual_ns;
}

// Called on the generated half of a DUET x2 pair. Returns the display target
// (pre -R/2) for Gen(N): equals `want` unless the previous anchored Real(N-1)
// would otherwise sit closer than 1 refresh, in which case it enforces
// `last_real_target + tick` so desiredPresentTime is always strictly monotonic
// with >= 1 refresh separation. Caller keeps g_last_desired = want.
static inline uint64_t vka_fg_grid_on_gen(vka_fg_grid *g, uint32_t ticket, uint64_t now,
                                          uint64_t want, uint64_t period, uint64_t tick,
                                          int eligible) {
    uint64_t prev_real = g->last_real_target;
    g->cur_valid = 0;
    g->cur_ticket = 0;
    g->cur_v_est = 0;
    g->cur_gen_target = 0;
    g->last_real_target = 0;

    uint64_t ret_want = want;
    // Always enforce >= 1 refresh separation after an anchored Real(N-1), even
    // on the first frame if the feature is toggled off live.
    if (prev_real && tick && want < prev_real + tick &&
        (want >= prev_real || prev_real - want < 4ull * tick)) {
        ret_want = prev_real + tick;
        if (eligible) g->n_gen_floored++;
    }
    g->cur_gen_target = ret_want;

    if (!eligible || !ticket || !vka_fg_grid_tick_ok(tick) ||
        period <= tick + tick / 2ull || period > 50000000ull)
        return ret_want;

    if (!g->l_inited) {
        g->l_est = tick / 2ull;
        g->l_inited = 1;
    }
    uint64_t desired_gen = ret_want > tick / 2ull ? ret_want - tick / 2ull : 0ull;
    uint64_t t_eff = now + g->l_est;
    int is_asap = desired_gen <= t_eff;
    if (desired_gen > t_eff) t_eff = desired_gen;
    uint64_t v_est = vka_fg_grid_next_vsync(t_eff, g->grid_v, tick);
    if (!v_est) return ret_want;

    g->ring[ticket & 15u] = (vka_fg_grid_req){
        .ticket = ticket,
        .submit_ns = now,
        .desired_gen = desired_gen,
        .v_est = v_est,
        .is_asap = is_asap,
    };
    g->cur_ticket = ticket;
    g->cur_v_est = v_est;
    g->cur_valid = 1;
    return ret_want;
}

// Called on the real half of a DUET x2 pair to return the display target before
// the common half-refresh subtraction. Caller keeps g_last_desired = want.
static inline uint64_t vka_fg_grid_anchor_real(vka_fg_grid *g, uint32_t ticket,
                                               uint64_t period, uint64_t want,
                                               uint64_t tick, int eligible) {
    int ok = eligible && g->cur_valid && g->cur_ticket == ticket && g->cur_v_est > 0 &&
             vka_fg_grid_tick_ok(tick) && period > tick + tick / 2ull && period <= 50000000ull;
    uint64_t v_est = g->cur_v_est;
    uint64_t gen_target = g->cur_gen_target;
    g->cur_valid = 0;
    g->cur_ticket = 0;
    g->cur_v_est = 0;
    g->cur_gen_target = 0;

    uint64_t ret_want = want;
    // Guarantee >= 1 refresh after Gen(N)'s actual display target even if
    // velocity_adjust trimmed Real(N) or anchoring was bypassed on this frame.
    if (gen_target && tick && ret_want < gen_target + tick &&
        (ret_want >= gen_target || gen_target - ret_want < 4ull * tick))
        ret_want = gen_target + tick;

    if (!ok) {
        g->last_real_target = ret_want > want ? ret_want : 0ull;
        return ret_want;
    }

    uint64_t anchored = v_est + period;
    if (anchored > ret_want) {
        uint64_t max_shift = g->l_est + tick;
        if (max_shift > 2ull * tick) max_shift = 2ull * tick;
        uint64_t shift = anchored - want;
        if (shift > max_shift) shift = max_shift;
        if (want + shift > ret_want) {
            ret_want = want + shift;
            g->n_anchored++;
            g->shift_sum_ns += ret_want - want;
        }
    }
    g->last_real_target = ret_want > want ? ret_want : 0ull;
    return ret_want;
}

// Called on a matched consecutive (Real(N-1), Gen(N), Real(N)) triple reported
// by vkGetPastPresentationTimingGOOGLE. Refines L_SF using bounded updates from
// ASAP generated presents so single low-jitter outliers never collapse L_est
// and FIFO bursts never inflate it.
static inline void vka_fg_grid_observe(vka_fg_grid *g, uint32_t ticket,
                                       uint64_t prev_real_actual, uint64_t mid_actual,
                                       uint64_t mid_desired, uint64_t tick) {
    if (!ticket || !vka_fg_grid_tick_ok(tick) || !g->l_inited) return;
    vka_fg_grid_req *slot = &g->ring[ticket & 15u];
    if (slot->ticket != ticket || slot->desired_gen != mid_desired) return;
    vka_fg_grid_req q = *slot;
    slot->ticket = 0;
    if (!q.is_asap || !q.v_est || mid_actual <= q.submit_ns ||
        mid_actual - q.submit_ns >= 100000000ull || mid_actual <= prev_real_actual)
        return;

    uint64_t dt = mid_actual - q.submit_ns;
    uint64_t tol = (tick * 2ull) / 5ull;     // 0.4 * R
    uint64_t step = tick / 20ull;            // 0.05 * R (~0.42 ms at 120 Hz)
    uint64_t l_max = (tick * 3ull) / 2ull;   // 1.5 * R hard ceiling

    if (mid_actual + tol < q.v_est) {
        // Gen appeared at least one refresh earlier than predicted: dt is an
        // upper bound on L_SF for this frame. Move decisively downward toward
        // dt (halfway or at least 1 step) without collapsing to a 3-sigma outlier.
        uint64_t target = dt > step ? dt - step : 0ull;
        if (target < g->l_est) {
            uint64_t diff = g->l_est - target;
            uint64_t drop = diff > step ? (diff + 1ull) / 2ull : diff;
            g->l_est = g->l_est > drop ? g->l_est - drop : 0ull;
        }
        g->obs_early++;
    } else if (mid_actual > q.v_est + tol) {
        // Gen appeared at least one refresh later than predicted. Only raise
        // L_SF when Gen was not FIFO-blocked directly behind Real(N-1).
        if (mid_actual - prev_real_actual >= (tick * 3ull) / 2ull) {
            uint64_t lb = q.v_est > q.submit_ns ? q.v_est - q.submit_ns : 0ull;
            uint64_t target = lb + step;
            uint64_t bump = g->l_est + step;
            if (target < bump) target = bump;
            if (target > l_max) target = l_max;
            g->l_est = target;
        }
        g->obs_late++;
    } else {
        // Exact VSync prediction hit. Nudge gently downward if dt < l_est
        // (capped to step/2 so single jitter outliers never pin l_est low),
        // else gentle decay (~16 us/hit) so transient spikes fade cleanly.
        uint64_t decay = tick / 500ull;
        if (dt < g->l_est) {
            uint64_t diff = g->l_est - dt;
            uint64_t nudge = tick / 40ull;
            if (diff < nudge) nudge = diff;
            g->l_est -= nudge;
        } else if (g->l_est > decay) {
            g->l_est -= decay;
        }
        g->obs_hit++;
    }
}
