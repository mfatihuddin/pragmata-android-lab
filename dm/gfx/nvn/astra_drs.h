// SPDX-License-Identifier: GPL-3.0-or-later
// Optional Dynamic Resolution Scaling (DRS) for PRAGMATA (0400C76024710000)
// over POWER R2 + FSR4 NPU (P26-720 / P26-1080).
// Header-only, pure logic (zero Vulkan/guest dependencies) so standalone
// production tests under ASan/UBSan/TSan execute the exact production code.
#ifndef ASTRA_DRS_H
#define ASTRA_DRS_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    ASTRA_DRS_OFF = 0,
    ASTRA_DRS_ADAPTIVE = 1,       // Balanced floor: 512x288 (720p) / 576x324 (864p)
    ASTRA_DRS_DIAG_ROUNDTRIP = 2, // Deterministic 10 s round-trip diagnostic
    ASTRA_DRS_COMBAT = 3,         // Combat / fluidity floor: 448x252 on both graphs
    ASTRA_DRS_MAX_STEPS = 8,
    ASTRA_DRS_WIN_SAMPLES = 64,
    ASTRA_DRS_FRAME_HIST = 64,
};

// Return codes from astra_drs_ctrl_sample()
enum {
    ASTRA_DRS_EV_NONE = 0,
    ASTRA_DRS_EV_STEP = 1,      // New resolution step requested (scale updated)
    ASTRA_DRS_EV_CONFIRMED = 2, // Engine confirmed the pending resolution step
    ASTRA_DRS_EV_TIMEOUT = 3,   // Engine did not confirm within timeout; synced back to observed size
};

// Approved 16:9 ladders up to Ultra/Quality (all multiples of 16 in width, even height,
// verified with astra_k2_plan on P26-720 and P26-1080). 900p (graph=2) is excluded.
//   Balanced (mode=1):
//     P26-720  (1280x720 out): 512x288, 576x324, 640x360, 704x396, 768x432
//     P26-1080 (1536x864 out): 576x324, 640x360, 704x396, 768x432, 832x468, 960x540
//   Combat / Fluidity (mode=3):
//     P26-720  (1280x720 out): 448x252, 512x288, 576x324, 640x360, 704x396, 768x432
//     P26-1080 (1536x864 out): 448x252, 512x288, 576x324, 640x360, 704x396, 768x432, 832x468, 960x540
typedef struct {
    int active;
    int mode;      // ASTRA_DRS_OFF / ASTRA_DRS_ADAPTIVE / ASTRA_DRS_DIAG_ROUNDTRIP / ASTRA_DRS_COMBAT
    int graph;     // 3 = P26-720, 1 = P26-1080 (2 = 900p excluded)
    uint32_t ow, oh;
    uint32_t max_w, max_h;
    uint32_t min_w, min_h;
    int nsteps;    // ascending: step[0] = min, step[nsteps-1] = max
    uint32_t step_w[ASTRA_DRS_MAX_STEPS];
    uint32_t step_h[ASTRA_DRS_MAX_STEPS];
} astra_drs_cfg_t;

static inline int astra_drs_parse_mode(const char *env) {
    if (!env || !*env) return ASTRA_DRS_OFF;
    if (!strcmp(env, "1") || !strcmp(env, "on") || !strcmp(env, "adaptive") || !strcmp(env, "balanced"))
        return ASTRA_DRS_ADAPTIVE;
    if (!strcmp(env, "2") || !strcmp(env, "diag") || !strcmp(env, "roundtrip"))
        return ASTRA_DRS_DIAG_ROUNDTRIP;
    if (!strcmp(env, "3") || !strcmp(env, "combat") || !strcmp(env, "fluid"))
        return ASTRA_DRS_COMBAT;
    return ASTRA_DRS_OFF;
}

static inline const char *astra_drs_mode_name(int mode) {
    if (mode == ASTRA_DRS_DIAG_ROUNDTRIP) return "diag";
    if (mode == ASTRA_DRS_COMBAT) return "combat";
    if (mode == ASTRA_DRS_ADAPTIVE) return "adaptive";
    return "off";
}

// Build an immutable session DRS configuration capped at the user's chosen max
// resolution (up to 768x432 on P26-720 and Ultra 960x540 on P26-1080).
// Returns 1 iff DRS is active with >= 2 valid ladder rungs.
static inline int astra_drs_cfg_init(astra_drs_cfg_t *cfg, int mode, int graph,
                                     uint32_t ow, uint32_t oh,
                                     uint32_t user_max_w, uint32_t user_max_h) {
    memset(cfg, 0, sizeof *cfg);
    if (mode != ASTRA_DRS_ADAPTIVE && mode != ASTRA_DRS_DIAG_ROUNDTRIP && mode != ASTRA_DRS_COMBAT)
        return 0;

    static const uint32_t ladder_720_bal[5] = { 512u, 576u, 640u, 704u, 768u };
    static const uint32_t ladder_720_cbt[6] = { 448u, 512u, 576u, 640u, 704u, 768u };
    static const uint32_t ladder_864_bal[6] = { 576u, 640u, 704u, 768u, 832u, 960u };
    static const uint32_t ladder_864_cbt[8] = { 448u, 512u, 576u, 640u, 704u, 768u, 832u, 960u };
    const uint32_t *base = NULL;
    int nbase = 0;
    const int combat = (mode == ASTRA_DRS_COMBAT);

    if (graph == 3 && ow == 1280u && oh == 720u) {
        base = combat ? ladder_720_cbt : ladder_720_bal;
        nbase = combat ? 6 : 5;
    } else if (graph == 1 && ow == 1536u && oh == 864u) {
        base = combat ? ladder_864_cbt : ladder_864_bal;
        nbase = combat ? 8 : 6;
    } else {
        // Excludes 900p (graph==2), mismatched graph/output pairs, and unknown outputs.
        return 0;
    }

    // Respect user cap: do not override fixed high-res VISION modes above ladder top
    // and never upscale above user_max_w.
    if (user_max_h != user_max_w / 16u * 9u) return 0;
    if (user_max_w > base[nbase - 1]) return 0;

    int n = 0;
    for (int i = 0; i < nbase; i++) {
        if (base[i] <= user_max_w) {
            cfg->step_w[n] = base[i];
            cfg->step_h[n] = base[i] / 16u * 9u;
            n++;
        }
    }
    // Require exact match at top rung and at least 2 rungs (otherwise fixed is identical).
    if (n < 2 || cfg->step_w[n - 1] != user_max_w) {
        memset(cfg, 0, sizeof *cfg);
        return 0;
    }

    cfg->active = 1;
    cfg->mode = mode;
    cfg->graph = graph;
    cfg->ow = ow;
    cfg->oh = oh;
    cfg->nsteps = n;
    cfg->min_w = cfg->step_w[0];
    cfg->min_h = cfg->step_h[0];
    cfg->max_w = cfg->step_w[n - 1];
    cfg->max_h = cfg->step_h[n - 1];
    return 1;
}

static inline int astra_drs_find_step(const astra_drs_cfg_t *cfg, uint32_t rw, uint32_t rh) {
    if (!cfg || !cfg->active) return -1;
    for (int i = 0; i < cfg->nsteps; i++) {
        if (cfg->step_w[i] == rw && cfg->step_h[i] == rh) return i;
    }
    return -1;
}

static inline int astra_drs_input_valid(const astra_drs_cfg_t *cfg,
                                        uint32_t rw, uint32_t rh,
                                        uint32_t ow, uint32_t oh) {
    if (!cfg || !cfg->active || ow != cfg->ow || oh != cfg->oh) return 0;
    return astra_drs_find_step(cfg, rw, rh) >= 0;
}

// Compute the float scale passed into PRAGMATA's DlssBackend::updateDynamicRenderSize
// (main+0x44ece04, s0). Adding +1e-5f prevents float truncation below an exact step
// while keeping RE Engine's ((uint)(s0 * opt) + 1) & ~1 exact for every approved rung.
static inline float astra_drs_scale_for_step(const astra_drs_cfg_t *cfg, int step_idx) {
    if (!cfg || !cfg->active || cfg->nsteps <= 0 || cfg->max_w == 0) return 1.0f;
    if (step_idx < 0) step_idx = 0;
    if (step_idx >= cfg->nsteps) step_idx = cfg->nsteps - 1;
    if (step_idx == cfg->nsteps - 1) return 1.0f;
    float s = (float)cfg->step_w[step_idx] / (float)cfg->max_w + 1e-5f;
    if (s < 0.1f) s = 0.1f;
    if (s > 1.0f) s = 1.0f;
    return s;
}

// Mirrors main+0x44ece04..0x44ece78 exactly so offline tests verify exact integer steps.
static inline void astra_drs_re_engine_eval(float s0, uint32_t opt_w, uint32_t opt_h,
                                            uint32_t max_w, uint32_t max_h,
                                            uint32_t min_w, uint32_t min_h,
                                            uint32_t *out_w, uint32_t *out_h) {
    if (s0 > 1.0f) s0 = 1.0f;
    if (s0 < 0.1f) s0 = 0.1f;
    uint32_t rw = (uint32_t)(s0 * (float)opt_w);
    if (rw > max_w) rw = max_w;
    if (rw < min_w) rw = min_w;
    rw = (rw + 1u) & ~1u;
    uint32_t rh = (uint32_t)(s0 * (float)opt_h);
    if (rh > max_h) rh = max_h;
    if (rh < min_h) rh = min_h;
    rh = (rh + 1u) & ~1u;
    *out_w = rw;
    *out_h = rh;
}

typedef struct {
    uint64_t frame;
    uint32_t rw, rh;
} astra_drs_fhist_t;

// Conservative adaptive DRS controller state (real FPS + resolution-matched GPU ms only).
// - Tracks per-frame (frame_id, rw, rh) in frame_hist[] so 8-frame delayed GPU timestamps
//   from a previous resolution are strictly discarded and never contaminate decisions.
// - Enforces an engine-confirmation gate (pending_confirm): after requesting a step change,
//   all further step decisions stay blocked until RE Engine delivers (rw, rh) == target
//   (or safely resyncs to the observed size on a 3.0 s timeout).
typedef struct {
    astra_drs_cfg_t cfg;
    int cur_idx;
    int pending_confirm;
    uint64_t pending_since_ns;

    int diag_phase;            // 0 = hold max, 1 = hold downstep, 2 = hold max (done)
    uint64_t diag_t0_ns;

    uint64_t last_frame_ns;
    uint64_t win_start_ns;
    uint32_t win_frames;
    int win_tainted;
    uint64_t prev_pso_made;
    int have_pso;

    astra_drs_fhist_t frame_hist[ASTRA_DRS_FRAME_HIST];
    float gpu_samples[ASTRA_DRS_WIN_SAMPLES];
    int gpu_n;

    int down_streak;
    int up_streak;
    uint64_t down_dwell_until_ns;
    uint64_t up_dwell_until_ns;
    uint64_t freeze_until_ns;

    // Telemetry counters for audit logging & verification
    uint32_t transitions;
    uint32_t downsteps;
    uint32_t upsteps;
    uint32_t confirmations;
    uint32_t confirm_timeouts;
    uint32_t rejected_stale_gpu;
    uint32_t ignored_windows;
    double last_real_fps;
    float last_gpu_p50;
    float last_gpu_p90;
} astra_drs_ctrl_t;

static inline void astra_drs_ctrl_init(astra_drs_ctrl_t *st, const astra_drs_cfg_t *cfg) {
    memset(st, 0, sizeof *st);
    if (!cfg || !cfg->active) return;
    st->cfg = *cfg;
    st->cur_idx = cfg->nsteps - 1; // Always start at user max (never grow targets later).
}

static inline void astra_drs_sort_f32(float *a, int n) {
    for (int i = 1; i < n; i++) {
        float v = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > v) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = v;
    }
}

static inline float astra_drs_percentile(const float *sorted, int n, float pct) {
    if (n <= 0) return 0.0f;
    if (n == 1) return sorted[0];
    float pos = pct * (float)(n - 1);
    int idx = (int)pos;
    if (idx < 0) idx = 0;
    if (idx >= n - 1) return sorted[n - 1];
    float frac = pos - (float)idx;
    return sorted[idx] + frac * (sorted[idx + 1] - sorted[idx]);
}

static inline void astra_drs_reset_window(astra_drs_ctrl_t *st, uint64_t now_ns) {
    st->win_start_ns = now_ns;
    st->win_frames = 0;
    st->win_tainted = 0;
    st->gpu_n = 0;
    st->down_streak = 0;
    st->up_streak = 0;
}

// Feed one REAL game frame into the DRS controller.
//   frame_id: current real guest frame number rendered at (rw, rh).
//   gpu_sample_frame: the frame number whose completed GPU busy time is gpu_ms (e.g. frame_id - 8).
// Returns ASTRA_DRS_EV_* (ASTRA_DRS_EV_STEP or ASTRA_DRS_EV_TIMEOUT require publishing new scale).
static inline int astra_drs_ctrl_sample(astra_drs_ctrl_t *st, uint64_t now_ns,
                                        uint64_t frame_id, uint32_t rw, uint32_t rh,
                                        uint64_t gpu_sample_frame, double gpu_ms,
                                        uint64_t pso_made, int fsr4_reset) {
    if (!st || !st->cfg.active || now_ns == 0) return ASTRA_DRS_EV_NONE;

    const uint64_t NS_MS = 1000000ull;
    const uint64_t WIN_NS = 500ull * NS_MS;         // 0.5 s evaluation window
    const uint64_t STALL_NS = 120ull * NS_MS;       // >120 ms frame = streaming/page-fault/pause
    const uint64_t FREEZE_NS = 500ull * NS_MS;      // 0.5 s transition freeze
    const uint64_t DOWN_DWELL_NS = 2000ull * NS_MS; // >=2.0 s after confirmation before next downstep
    const uint64_t UP_DWELL_NS = 8000ull * NS_MS;   // >=8.0 s after confirmation before next upstep (avoids short bounces)
    const uint64_t CONFIRM_TIMEOUT_NS = 3000ull * NS_MS; // 3.0 s max wait for engine confirmation

    // Record this real frame's actual resolution so delayed GPU timestamps are verified against it.
    if (frame_id && rw && rh) {
        st->frame_hist[frame_id & (ASTRA_DRS_FRAME_HIST - 1u)] = (astra_drs_fhist_t){ frame_id, rw, rh };
    }

    // Track pipeline compile spikes even while waiting for confirmation.
    int compiled = 0;
    if (!st->have_pso) {
        st->prev_pso_made = pso_made;
        st->have_pso = 1;
    } else if (pso_made != st->prev_pso_made) {
        st->prev_pso_made = pso_made;
        compiled = 1;
    }

    uint64_t dt_ns = 0;
    if (st->last_frame_ns && now_ns > st->last_frame_ns)
        dt_ns = now_ns - st->last_frame_ns;
    st->last_frame_ns = now_ns;

    const uint32_t target_w = st->cfg.step_w[st->cur_idx];
    const uint32_t target_h = st->cfg.step_h[st->cur_idx];

    // Strict engine-confirmation gate: block any further step decision until RE Engine
    // actually delivers the requested (target_w, target_h).
    if (st->pending_confirm) {
        if (rw == target_w && rh == target_h) {
            st->pending_confirm = 0;
            st->pending_since_ns = 0;
            st->confirmations++;
            st->down_dwell_until_ns = now_ns + DOWN_DWELL_NS;
            st->up_dwell_until_ns = now_ns + UP_DWELL_NS;
            st->freeze_until_ns = now_ns + FREEZE_NS;
            astra_drs_reset_window(st, now_ns);
            if (st->cfg.mode == ASTRA_DRS_DIAG_ROUNDTRIP) st->diag_t0_ns = now_ns;
            return ASTRA_DRS_EV_CONFIRMED;
        }
        if (st->pending_since_ns && now_ns >= st->pending_since_ns + CONFIRM_TIMEOUT_NS) {
            // Engine did not switch within 3 s (e.g. menu/cutscene): resync cleanly to observed size.
            int obs_idx = astra_drs_find_step(&st->cfg, rw, rh);
            if (obs_idx >= 0) st->cur_idx = obs_idx;
            st->pending_confirm = 0;
            st->pending_since_ns = 0;
            st->confirm_timeouts++;
            st->down_dwell_until_ns = now_ns + DOWN_DWELL_NS;
            st->up_dwell_until_ns = now_ns + UP_DWELL_NS;
            st->freeze_until_ns = now_ns + FREEZE_NS;
            astra_drs_reset_window(st, now_ns);
            return ASTRA_DRS_EV_TIMEOUT;
        }
        // Still waiting for RE Engine to apply the requested step: discard window/samples.
        astra_drs_reset_window(st, now_ns);
        return ASTRA_DRS_EV_NONE;
    }

    // Diagnostic deterministic round-trip mode: max (10 s) -> max-1 (10 s after confirm) -> max.
    if (st->cfg.mode == ASTRA_DRS_DIAG_ROUNDTRIP) {
        if (!st->diag_t0_ns) {
            st->diag_t0_ns = now_ns;
            return ASTRA_DRS_EV_NONE;
        }
        uint64_t elapsed = now_ns >= st->diag_t0_ns ? (now_ns - st->diag_t0_ns) : 0;
        if (st->diag_phase == 0 && elapsed >= 10000ull * NS_MS) {
            st->diag_phase = 1;
            st->diag_t0_ns = now_ns;
            if (st->cur_idx > 0) {
                st->cur_idx--;
                st->pending_confirm = 1;
                st->pending_since_ns = now_ns;
                st->transitions++;
                st->downsteps++;
                return ASTRA_DRS_EV_STEP;
            }
        } else if (st->diag_phase == 1 && elapsed >= 10000ull * NS_MS) {
            st->diag_phase = 2;
            st->diag_t0_ns = now_ns;
            if (st->cur_idx + 1 < st->cfg.nsteps) {
                st->cur_idx++;
                st->pending_confirm = 1;
                st->pending_since_ns = now_ns;
                st->transitions++;
                st->upsteps++;
                return ASTRA_DRS_EV_STEP;
            }
        }
        return ASTRA_DRS_EV_NONE;
    }

    // If observed size unexpectedly differs from cur_idx (e.g. external reset), ignore frame.
    if (rw && rh && (rw != target_w || rh != target_h)) {
        astra_drs_reset_window(st, now_ns);
        return ASTRA_DRS_EV_NONE;
    }

    if (!st->win_start_ns || dt_ns > 1000ull * NS_MS) {
        // First frame or >1 s gap (pause/background/load): reset window cleanly.
        astra_drs_reset_window(st, now_ns);
        if (dt_ns > 1000ull * NS_MS || fsr4_reset)
            st->freeze_until_ns = now_ns + FREEZE_NS;
        return ASTRA_DRS_EV_NONE;
    }

    if (fsr4_reset) {
        st->win_tainted = 1;
        st->down_streak = 0;
        st->up_streak = 0;
        st->freeze_until_ns = now_ns + FREEZE_NS;
    }
    if (compiled || dt_ns > STALL_NS) {
        st->win_tainted = 1;
    }

    st->win_frames++;

    // Only accept a delayed GPU timestamp if we have proven that gpu_sample_frame
    // was rendered at the CURRENT active resolution (target_w, target_h)!
    if (isfinite(gpu_ms) && gpu_ms > 0.0 && gpu_ms < 250.0) {
        int gpu_res_ok = 0;
        if (gpu_sample_frame) {
            const astra_drs_fhist_t *fh = &st->frame_hist[gpu_sample_frame & (ASTRA_DRS_FRAME_HIST - 1u)];
            gpu_res_ok = (fh->frame == gpu_sample_frame && fh->rw == target_w && fh->rh == target_h);
        }
        if (gpu_res_ok) {
            if (st->gpu_n < ASTRA_DRS_WIN_SAMPLES)
                st->gpu_samples[st->gpu_n++] = (float)gpu_ms;
        } else {
            st->rejected_stale_gpu++;
        }
    }

    if (now_ns < st->win_start_ns + WIN_NS) return ASTRA_DRS_EV_NONE;

    double win_s = (double)(now_ns - st->win_start_ns) / 1e9;
    double real_fps = win_s > 0.0 ? (double)st->win_frames / win_s : 0.0;
    int tainted = st->win_tainted || now_ns < st->freeze_until_ns || st->win_frames < 5u || real_fps < 10.0;

    float p50 = 0.0f, p90 = 0.0f;
    int have_gpu = st->gpu_n >= 4;
    if (have_gpu) {
        astra_drs_sort_f32(st->gpu_samples, st->gpu_n);
        p50 = astra_drs_percentile(st->gpu_samples, st->gpu_n, 0.50f);
        p90 = astra_drs_percentile(st->gpu_samples, st->gpu_n, 0.90f);
    }

    // Reset window accumulator for next 0.5 s interval.
    st->win_start_ns = now_ns;
    st->win_frames = 0;
    st->win_tainted = 0;
    st->gpu_n = 0;
    st->last_real_fps = real_fps;
    st->last_gpu_p50 = p50;
    st->last_gpu_p90 = p90;

    if (tainted || !have_gpu) {
        st->down_streak = 0;
        st->up_streak = 0;
        st->ignored_windows++;
        return ASTRA_DRS_EV_NONE;
    }

    // Downstep policy: 2 consecutive 0.5 s windows AFTER dwell with real FPS < 28.0 AND GPU p50 > 33.3 ms.
    // Proportional drop: strong GPU overload (p50 > 35.0 ms or real FPS < 25.5) skips 2 rungs at once
    // to halve RE Engine render-target pool rebuild hitches and reach smooth FPS faster.
    if (st->cur_idx > 0 && now_ns >= st->down_dwell_until_ns && real_fps < 28.0 && p50 > 33.3f) {
        st->up_streak = 0;
        st->down_streak++;
        if (st->down_streak >= 2) {
            int drop = (st->cur_idx >= 2 && (p50 > 35.0f || real_fps < 25.5)) ? 2 : 1;
            st->cur_idx -= drop;
            st->down_streak = 0;
            st->up_streak = 0;
            st->pending_confirm = 1;
            st->pending_since_ns = now_ns;
            st->transitions++;
            st->downsteps++;
            return ASTRA_DRS_EV_STEP;
        }
        return ASTRA_DRS_EV_NONE;
    }
    st->down_streak = 0;

    // Upstep policy: >= 8.0 s (16 consecutive 0.5 s windows) with real FPS > 29.5
    // AND conservative area-projected GPU p90 at next higher step < 31.0 ms.
    // Proportional recovery: when huge headroom exists (projected +2 rungs p90 < 26.0 ms),
    // climb 2 rungs at once to halve recovery pool rebuilds.
    if (st->cur_idx + 1 < st->cfg.nsteps && now_ns >= st->freeze_until_ns) {
        float cur_px = (float)st->cfg.step_w[st->cur_idx] * (float)st->cfg.step_h[st->cur_idx];
        float next_px = (float)st->cfg.step_w[st->cur_idx + 1] * (float)st->cfg.step_h[st->cur_idx + 1];
        float proj_p90 = cur_px > 0.0f ? (p90 * (next_px / cur_px)) : p90;
        if (real_fps > 29.5 && proj_p90 < 31.0f) {
            st->up_streak++;
            if (st->up_streak >= 16 && now_ns >= st->up_dwell_until_ns) {
                int climb = 1;
                if (st->cur_idx + 2 < st->cfg.nsteps && cur_px > 0.0f) {
                    float next2_px = (float)st->cfg.step_w[st->cur_idx + 2] * (float)st->cfg.step_h[st->cur_idx + 2];
                    float proj2_p90 = p90 * (next2_px / cur_px);
                    if (proj2_p90 < 26.0f) climb = 2;
                }
                st->cur_idx += climb;
                st->up_streak = 0;
                st->down_streak = 0;
                st->pending_confirm = 1;
                st->pending_since_ns = now_ns;
                st->transitions++;
                st->upsteps++;
                return ASTRA_DRS_EV_STEP;
            }
            return ASTRA_DRS_EV_NONE;
        }
    }
    st->up_streak = 0;
    return ASTRA_DRS_EV_NONE;
}

#endif // ASTRA_DRS_H
