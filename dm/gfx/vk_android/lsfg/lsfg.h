// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2025 lsfg-vk
// SPDX-License-Identifier: GPL-3.0-or-later

// Lossless Scaling frame generation (LSFG) for the Vulkan replay, ported to C for Banana Native from Eden (src/video_core/frame_gen, src/video_core/renderer_vulkan/present/
// frame_gen*, lsfg_*), which builds on lsfg-vk. This folder is GPL-3.0-or-later (LICENSE.md here); an APK built with it (NX_LSFG, the default) is GPL-3.0-or-later as a whole.
// The shaders come from the user's own Lossless.dll at run time: never bundled.
#pragma once
#include <stddef.h>
#include <stdint.h>

// ---------- The DLL (lsfg_dll.c) ----------
enum { LSFG_OK, LSFG_NOT_INSTALLED, LSFG_UNREADABLE, LSFG_NOT_PE, LSFG_MISSING_SHADERS, LSFG_TRANSLATION_FAILED };
enum { LSFG_SH_MIPMAPS = 255, LSFG_SH_GENERATE = 256, LSFG_NATIVE_FP16_OFFSET = 49, LSFG_NMODULES = 25, LSFG_QUALITY_DELTA = 23, LSFG_NMODULES_ALL = 48 };
// The performance shader set (the only one Eden uses): alpha 290..293, beta 298..302, gamma 280, 282..285, delta 280, 286..289, 281, 294..297. The quality set (lsfg-vk's
// v3.1): the same passes at the performance IDs - LSFG_QUALITY_DELTA (257..279); mipmaps and generate are shared
typedef struct { uint32_t id, nwords; uint32_t *words; } lsfg_module;
typedef struct { int n, quality; lsfg_module m[LSFG_NMODULES_ALL]; } lsfg_modules;   // quality: the quality set's 23 modules are there too
int lsfg_dll_load(const char *path, lsfg_modules *out);   // LSFG_OK: out holds the performance set's 25 modules (and the quality set's where the DLL has it), bindings renumbered (lsfg_modules_free)
int lsfg_dll_validate(const char *path);
void lsfg_modules_free(lsfg_modules *m);
const lsfg_module *lsfg_module_get(const lsfg_modules *m, uint32_t id);
const char *lsfg_status_name(int status);

// ---------- The pacer (lsfg_pacer.c): how many frames to generate for the next game frame ----------
typedef struct {
    double last_frame, stable_until, probe_until, next_probe, deficit_since;   // seconds (CLOCK_MONOTONIC); 0 = unset
    float smoothed_interval, output_credit, probe_base_rate, unloaded_base_rate;
    size_t issued, probe_previous_limit, limit; uint32_t probe_failures;
    double below_since;   // decoupled: since when the base has been under min_base while generating (0 = not)
    float min_base;   // set by the caller with decoupled: the floor (DM_LSFG_MIN_FPS, default 30; 0 = none)
    int decoupled;   // set by the caller: the game's speed follows its measured rate (the host's frame limiter), so a slower base does not slow the game down
} lsfg_pacer;
typedef struct { size_t generations; int warm; } lsfg_plan;
// multiplier 2..4 (images per game frame with target_rate 0), target_rate 0 or the output rate to hold (the multiplier then follows it)
lsfg_plan lsfg_pacer_plan(lsfg_pacer *p, size_t capacity, int multiplier, int target_rate, double now);
void lsfg_pacer_reset(lsfg_pacer *p);
float lsfg_pacer_floor(const lsfg_pacer *p);   // decoupled: the base rate generation must not push the game under (min_base, or 3/4 of the game's own rate when lower)

// ---------- Adaptive deadline & backpressure guard (CAND94, lsfg_pacer.c) ----------
// Protects real game FPS and frame pacing in fixed-multiplier (x2..x4) and target modes:
// skips generating an interpolated frame when the current frame already missed its present
// deadline, when vk-replay queue lock contention is elevated, or when real base FPS collapses
// below min_fps, always preserving the real game frame cleanly with hysteresis.
typedef struct {
    double deadline_ms;     // per-frame present lag ceiling (ms); 0 = disabled (default 24.0)
    double qlock_hi_ms;     // enter qlock pause when rolling q_lock EMA >= hi for qlock_hi_hold_s (default 7.5)
    double qlock_lo_ms;     // exit qlock pause when rolling q_lock EMA <= lo for qlock_ok_hold_s (default 4.0)
    double min_fps;         // fixed-mode base FPS pause threshold (default 12.0; 0 = disabled)
    double resume_fps;      // fixed-mode base FPS resume threshold (default 14.0)
    double low_hold_s;      // seconds below min_fps before pausing (default 0.5)
    double ok_hold_s;       // seconds above resume_fps before resuming (default 1.0)
    double qlock_hi_hold_s; // seconds >= qlock_hi_ms before pausing (default 0.20; symmetric enter hysteresis)
    double qlock_ok_hold_s; // seconds <= qlock_lo_ms before resuming (default 0.25)
} lsfg_adaptive_cfg;

enum { LSFG_ADAPT_ALLOW = 0, LSFG_ADAPT_DEADLINE = 1, LSFG_ADAPT_QLOCK = 2, LSFG_ADAPT_LOW_FPS = 3 };

typedef struct {
    int qlock_paused;
    int fps_paused;
    double qlock_hi_since;
    double qlock_ok_since;
    double fps_low_since;
    double fps_ok_since;
    uint64_t n_eval, n_skip_deadline, n_skip_qlock, n_skip_fps;
} lsfg_adaptive;

lsfg_adaptive_cfg lsfg_adaptive_cfg_default(void);
void lsfg_adaptive_reset(lsfg_adaptive *a);
int lsfg_adaptive_eval(lsfg_adaptive *a, const lsfg_adaptive_cfg *cfg, double now_s,
                       double present_lag_ms, double qlock_ema_ms, double base_fps, int fixed_mult);

// ---------- The chain (lsfg_chain.c), Vulkan; needs the replay's device (vka.h) ----------
#ifdef VK_VERSION_1_0
enum { LSFG_MAX_GENERATIONS = 3, LSFG_GENERATION_SLOTS = LSFG_MAX_GENERATIONS * (LSFG_MAX_GENERATIONS + 1) / 2 };
typedef struct lsfg_chain lsfg_chain;
// The chain for frames of extent ext (RGBA8 UNORM inputs); flow_scale 0.25..1 is the optical flow's resolution; gens (1..LSFG_MAX_GENERATIONS) the most generated frames
// a game frame can have (each has its own working images); quality: the quality shader set (mods->quality), else performance. outs[g] are the images generation g writes
// (storage, RGBA8)
lsfg_chain *lsfg_chain_new(const lsfg_modules *mods, VkExtent2D ext, float flow_scale, size_t gens, int quality, VkImage outs[LSFG_MAX_GENERATIONS], VkImageView out_views[LSFG_MAX_GENERATIONS]);
VkFence lsfg_chain_init_fence(const lsfg_chain *c);   // completion fence of lsfg_chain_new()'s initial layout submit (VK_NULL_HANDLE if none)
void lsfg_chain_free(lsfg_chain *c);   // the GPU must be done with it (init_fence and every frame fence)
VkImage lsfg_chain_input(lsfg_chain *c, uint64_t count);   // the image game frame count is copied into (GENERAL layout)
VkImage lsfg_chain_probe(lsfg_chain *c, VkExtent2D *ext);   // a small R8 image of the flow input lsfg_chain_shared writes (GENERAL layout): the still-picture check (vka_framegen.c)
void lsfg_chain_shared(lsfg_chain *c, VkCommandBuffer cb, uint64_t count);                            // after the copy: mipmaps, alpha, beta of frame count
// After lsfg_chain_shared: generations 0..ngen-1 (ngen up to the chain's gens) between frames count - 1 and count, into outs[0..ngen-1]; serial: Eden's order (one
// generation after another, a barrier before each pass) instead of the wavefront (DM_LSFG_SCHED, vka_framegen.c)
void lsfg_chain_generate(lsfg_chain *c, VkCommandBuffer cb, uint64_t count, size_t ngen, int serial);
// Diagnostics (DM_LSFG_DUMP, vka_framegen.c): the chain's images worth looking at, in GENERAL layout: the inputs, the flow input, the motion fields (generation 0's). The count returned
typedef struct { VkImage img; VkExtent2D ext; VkFormat fmt; const char *name; } lsfg_dbg_img;
int lsfg_chain_debug_images(lsfg_chain *c, lsfg_dbg_img *out, int max);
#endif
