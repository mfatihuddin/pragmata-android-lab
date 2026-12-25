// Frame generation in the present (Lossless Scaling's LSFG, ported from Eden in dm/gfx/vk_android/lsfg, GPL-3.0-or-later): the present thread hands each game frame here
// before it presents it (vka_fg_frame, one call in vka_present.c present_main). The frame's picture (the window texture's crop) is copied into the chain's input, the shared
// passes run, and the generated frames between the previous game frame and this one are written to images of their own, which the present shows before the game frame,
// each held for an equal share of the game's measured frame interval (display timing). The work is one command buffer per game frame on the replay's queue: it waits for the
// frame's own timeline value as the present does, and the presents after it read the outputs in queue order behind a full barrier. Off by default; the user's own
// Lossless.dll (the launcher finds it and passes DM_LSFG_DLL) is read once. Without NX_LSFG (a build without the GPL folder) every call reports "not in this build".
// Settings: DM_LSFG=1, DM_LSFG_MULT=2..4, DM_LSFG_TARGET=0|fps, DM_LSFG_FLOW=0 (auto: the optical flow at the game's own resolution) or 25..100 (%), changed while running by
// nxhost_framegen_set (the launcher's in-game settings); DM_LSFG_QUALITY=1 the quality shader set instead of performance (nxhost_framegen_quality)
#if defined(__ANDROID__)
#include "vka.h"
#include "astra_native.h"
#include "vk_android.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#ifdef NX_LSFG
#include "lsfg/lsfg.h"
#endif

static _Atomic int g_on = -1, g_mult = 2, g_target, g_flow = 75, g_quality, g_state;   // g_state: 0 off, 1 generating, 2 on and not generating, -1 unavailable
static char g_reason[256] = "off";
static pthread_mutex_t g_rmu = PTHREAD_MUTEX_INITIALIZER;
static void reason(const char *fmt, const char *a) { pthread_mutex_lock(&g_rmu); snprintf(g_reason, sizeof g_reason, fmt, a); pthread_mutex_unlock(&g_rmu); }

static void settings_init(void) {
    int exp = -1;
    if (atomic_load(&g_on) != -1) return;
    const char *e;
    if ((e = getenv("DM_LSFG_MULT"))) atomic_store(&g_mult, atoi(e));
    if ((e = getenv("DM_LSFG_TARGET"))) atomic_store(&g_target, atoi(e));
    if ((e = getenv("DM_LSFG_FLOW"))) atomic_store(&g_flow, atoi(e));
    if ((e = getenv("DM_LSFG_QUALITY"))) atomic_store(&g_quality, atoi(e) != 0);
    e = getenv("DM_LSFG");
    atomic_compare_exchange_strong(&g_on, &exp, e && atoi(e) ? 1 : 0);
}

int vka_fg_enabled(void) {
    if (atomic_load_explicit(&g_on, memory_order_acquire) == -1) settings_init();
    return atomic_load_explicit(&g_on, memory_order_acquire) > 0;
}

void nxhost_framegen_set(int on, int multiplier, int target_rate, int flow_pct) {
    atomic_store(&g_mult, multiplier < 2 ? 2 : multiplier > 4 ? 4 : multiplier);
    atomic_store(&g_target, target_rate < 0 ? 0 : target_rate);
    atomic_store(&g_flow, flow_pct <= 0 ? 0 : flow_pct < 25 ? 25 : flow_pct > 100 ? 100 : flow_pct);
    atomic_store(&g_on, on ? 1 : 0);
    VLOG("frame generation: %s, x%d, target %d fps, flow %d%%", on ? "on" : "off", atomic_load(&g_mult), atomic_load(&g_target), atomic_load(&g_flow));
}
void nxhost_framegen_quality(int quality) {
    settings_init();
    if (atomic_exchange(&g_quality, quality != 0) != (quality != 0)) VLOG("frame generation: %s shaders", quality ? "quality" : "performance");
}

int nxhost_framegen_status(char *buf, int n) {
    settings_init();
    int st = atomic_load(&g_state);
    if (buf && n > 0) { pthread_mutex_lock(&g_rmu); snprintf(buf, (size_t)n, "%s", g_reason); pthread_mutex_unlock(&g_rmu); }
    return st;
}

// Restart-only. The builder and present must agree about the chain type.
int vka_astra_native(void) {
#ifdef NX_LSFG
    static _Atomic int mode = -1;
    int n = atomic_load_explicit(&mode, memory_order_acquire);
    if (n < 0) {
        const char *s = getenv("DM_VK_ASTRA_NATIVE_FG");
        n = s && !strcmp(s, "1");
        atomic_store_explicit(&mode, n, memory_order_release);
    }
    return n;
#else
    return 0;
#endif
}
static _Atomic int duet_blocked;
int vka_duet_enabled(void) {
#ifdef NX_LSFG
    return VKA_ENV("DM_VK_ASTRA_DUET", 1) == 1 && !atomic_load(&duet_blocked) &&
           atomic_load(&g_mult) == 2 && atomic_load(&g_target) == 0 &&
           !atomic_load(&g_quality) && atomic_load(&g_flow) == 50;
#else
    return 0;
#endif
}
static vka_duet duet_now;
static uint64_t g_cur_ticket;
void vka_fg_set_ticket(uint64_t ticket, vka_duet tag) { g_cur_ticket = ticket; duet_now = tag; }


#ifndef NX_LSFG
int vka_fg_frame(uint64_t serial, const int *crop, double period, uint64_t fence, int format, vka_img **gen, double *hold, double *out_period, double game_t, int *real_only) {
    (void)serial; (void)crop; (void)period; (void)fence; (void)format; (void)gen; (void)game_t;
    settings_init(); *hold = 0; *out_period = 0; *real_only = 0;
    if (atomic_load(&g_on) > 0) { atomic_store(&g_state, -1); reason("%s", "not in this build (built without NX_LSFG)"); vka_fps_fg(-1, 1); }
    return 0;
}
uint32_t vka_fg_cfg_info(char *tag, size_t n) { if (tag && n) snprintf(tag, n, "off"); return 0; }
#else
// Commit continuity only when vkQueueSubmit succeeds. Discard interpolation
// across priming, repeated/skipped source frames and changes of image age.
static int duet_contiguous(vka_duet a, uint64_t before, vka_duet c, uint64_t now) {
    if (!a.pipe && !c.pipe) return 1;
    return a.pipe && c.pipe && a.mv && c.mv && a.seq && c.seq &&
           duet_same_size(a.size, c.size) && before && now == before + 1 &&
           c.frame == a.frame + 1 && c.seq == a.seq + 1;
}
static void duet_stats(vka_duet tag, int paired, int produced, int gap) {
    static unsigned n, pairs, gaps, made, misses;
    if (!tag.pipe) { misses = 0; return; }
    ++n;
    pairs += paired;
    gaps += gap;
    made += produced;
    if (paired || !tag.seq) misses = 0;
    else if (++misses >= 6 && !atomic_exchange(&duet_blocked, 1))
        VLOG("ASTRA DUET: six missing motion pairs, restoring synchronous FSR4");
    if (n <= 3 || !(n % 300))
        VLOG("ASTRA DUET: submitted=%u paired=%u breaks=%u generated=%u source=%llu seq=%llu mv=%llu blocked=%d graph=%u input=%ux%u output=%ux%u",
             n, pairs, gaps, made, (unsigned long long)tag.frame, (unsigned long long)tag.seq,
             (unsigned long long)tag.mv, atomic_load(&duet_blocked),
             tag.size.graph, tag.size.rw, tag.size.rh, tag.size.ow, tag.size.oh);
}

// Observe real game tickets, including bypassed frames. Never base recovery
// on the number of interpolated frames. Present thread only.
typedef struct {
    double start, last, since, lag_sum, longest, second;
    unsigned n, late, bad_lag, soft_low, soft_absorbed, good;
    int held, isolated;
} astra_guard;
static int guard_real(astra_guard *g, int enabled, double game, double now,
                      double deadline_ms, double min_fps, double ql_ms, const char *cfg_tag) {
    if (!enabled || !(game > 0) || !(now >= game) || game <= g->last || game - g->last > 1.0) {
        *g = (astra_guard){0};
        if (enabled && game > 0 && now >= game) g->start = g->last = game;
        return 0;
    }
    if (!g->last) { g->start = g->last = game; return 0; }
    double interval = game - g->last;
    if (interval > g->longest) { g->second = g->longest; g->longest = interval; }
    else if (interval > g->second) g->second = interval;
    g->last = game;
    double lag_ms = (now - game) * 1000.0;
    if (deadline_ms > 0 && lag_ms > deadline_ms) ++g->late;
    g->lag_sum += lag_ms;
    if (++g->n < 12) return g->held;
    double fps = 12.0 / (game - g->start);
    double avg_lag = g->lag_sum / 12.0;
    if (min_fps < 15.0) min_fps = 15.0;
    if (min_fps > 27.0) min_fps = 27.0;
    double soft_floor = min_fps - 2.0;   // default [19, 21) borderline hysteresis band
    double resume_fps = min_fps + 2.0;
    int low_lag = g->late <= 2 && avg_lag < 12.0 && ql_ms <= 2.0;
    int deep_drop = fps < soft_floor;
    int soft_drop = !deep_drop && fps < min_fps && low_lag;
    int lag_drop = !deep_drop && fps < min_fps && !low_lag;
    int old = g->held;
    // Require sustained severe lag (2 consecutive 12-frame windows with >=6/12 late
    // and avg lag >=32 ms) so brief swap/zRAM micro-stutters at 28-30 FPS do not cut LSFG.
    g->bad_lag = (g->late >= 6 && avg_lag >= 32.0) ? g->bad_lag + 1 : 0;
    if (!old) {
        if (soft_drop) {
            if (++g->soft_low == 1) {
                ++g->soft_absorbed;
                if (g->soft_absorbed <= 4 || !(g->soft_absorbed & 31u))
                    VLOG("ASTRA FG GUARD: hysteresis hold base=%.1f late=%u/12 avg_lag=%.1f ms ql=%.2f ms (band=[%.0f,%.0f) win=1/2 mode=%s)",
                         fps, g->late, avg_lag, ql_ms, soft_floor, min_fps, cfg_tag ? cfg_tag : "x2");
            }
        } else {
            g->soft_low = 0;
        }
        if (deep_drop || lag_drop || g->soft_low >= 2 || g->bad_lag >= 2) {
            // A single compile hitch can dominate the 12-ticket average. Still
            // pause immediately. Only a fresh, clean window can end this hold early.
            g->isolated = vka_astra_native() && low_lag && !g->bad_lag &&
                          g->longest >= 0.100 && g->longest <= 0.350 && g->second <= 0.060 &&
                          (game - g->start - g->longest) * resume_fps <= 11.0;
            g->held = 1;
            g->since = game;
            g->good = 0;
        }
    } else {
        g->soft_low = 0;
        g->good = fps >= resume_fps && g->late <= 3 ? g->good + 1 : 0;
        int recovered = g->isolated && g->good && low_lag && !g->late &&
                        g->longest <= 0.055 && game - g->since >= 0.350;
        g->isolated = 0;
        if (recovered) VLOG("ASTRA native FG: isolated hitch recovered after %.0f ms, %.1f real FPS", (game - g->since)*1000.0, fps);
        if (recovered || (g->good >= 2 && game - g->since >= 1.5)) {
            g->held = 0;
            g->good = 0;
            g->bad_lag = 0;
        }
    }
    if (g->held != old) {
        VLOG("ASTRA FG GUARD: real_only=%d base=%.1f late=%u/12 avg_lag=%.1f ms ql=%.2f ms (min=%.0f soft=%u mode=%s)",
             g->held, fps, g->late, avg_lag, ql_ms, min_fps, g->soft_low, cfg_tag ? cfg_tag : "x2");
        if (g->held) g->soft_low = 0;
    }
    g->start = game;
    g->n = g->late = 0;
    g->longest = g->second = 0;
    g->lag_sum = 0.0;
    return g->held;
}

enum { NFG = 3 };
static struct {
    int state;                         // 0 not tried, 1 ready (modules loaded), -1 unavailable
    lsfg_modules mods;
    lsfg_chain *chain; VkExtent2D ext; int flow, quality; size_t gens;   // gens: the generated frames a game frame can have in this chain; quality: its shader set
    vka_img *out[LSFG_MAX_GENERATIONS]; VkImageView out_view[LSFG_MAX_GENERATIONS];
    VkCommandPool pool; struct { VkCommandBuffer cb; VkFence fence; vka_img *held; uint64_t duet_pin; int timed, serial, flow, probed, submitted, fence_unsignaled; size_t ng; uint64_t probe_count; unsigned cgen; } fr[NFG]; unsigned fi;
    unsigned cgen, still_frames;   // cgen: the chain made (counted; the GPU time's average starts again); still_frames: game frames not generated for a still picture
    lsfg_pacer pacer; lsfg_adaptive adapt; astra_guard guard; uint64_t count; uint32_t warm_streak; int hist_stale;
    vka_duet duet_last; uint64_t duet_ticket;
    double out_period, longer_since;   // the output period the window's frame rate is set for, and since when a longer one is wanted
    // The still-picture check (still_*): the probe image of each submission copied to the host, the last one read, and how many game frames in a row matched
    VkBuffer probe_buf; VkDeviceMemory probe_mem; uint8_t *probe_map, *probe_last; VkDeviceSize probe_stride; VkExtent2D probe_ext; uint64_t probe_last_count; uint32_t still;
    size_t fit_held, fit_pending; double fit_since; int fit_set;   // the refresh cap's held verdict (cap_hold)
    int auto_flow, af_user, af_dir; double af_since, fg_ms, fg_at;   // the flow the GPU time allows (autoflow), the GPU time's average and when it was last measured
    int in_pre[2], in_mv[2];           // each chain input holds the picture without UI / its frame had DLSS motion vectors (vka_fgui.c)
} F;

static double mono_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
static void unavailable(const char *why, const char *a) { F.state = -1; reason(why, a); atomic_store(&g_state, -1); VRED("frame generation unavailable: %s", g_reason); }

// The device must have what the shaders use (Float16, StorageImageExtendedFormats, StorageImageWriteWithoutFormat), null descriptors, and storage images of the chain's formats
static int device_ok(void) {
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f12};
    vk.vkGetPhysicalDeviceFeatures2(V.pd, &f2);
    const char *miss = !f12.shaderFloat16 ? "shaderFloat16" : !f2.features.shaderStorageImageExtendedFormats ? "shaderStorageImageExtendedFormats"
                     : !f2.features.shaderStorageImageWriteWithoutFormat ? "shaderStorageImageWriteWithoutFormat" : !V.null_desc ? "null descriptors (robustness2)" : NULL;
    VkFormat fmts[3] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8_UNORM, VK_FORMAT_R16G16B16A16_SFLOAT};
    for (int i = 0; i < 3 && !miss; i++) {
        VkFormatProperties fp; vk.vkGetPhysicalDeviceFormatProperties(V.pd, fmts[i], &fp);
        if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) || !(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) miss = "storage images of R8, RGBA8 or RGBA16F";
    }
    if (miss) { unavailable("the GPU lacks %s", miss); return 0; }
    return 1;
}

static int load(void) {
    if (F.state) return F.state > 0;
    if (!device_ok()) return 0;
    if (vka_astra_native()) {
        F.state = 1;
        VLOG("ASTRA native FG: P26 DUET x2, depth-guided vectors, no Lossless.dll");
        return 1;
    }
    const char *path = getenv("DM_LSFG_DLL");
    if (!path || !*path) { unavailable("%s", "no Lossless.dll (the launcher looks in Documents/Emulation/bios, Switch2 and the app's files; or pick it in the launcher)"); return 0; }
    uint64_t t0 = now_ns();
    int r = lsfg_dll_load(path, &F.mods);
    if (r) { char b[200]; snprintf(b, sizeof b, "%s: %s", path, lsfg_status_name(r)); unavailable("%s", b); return 0; }
    VLOG("frame generation: %d shaders from %s (%.1f ms)%s", F.mods.n, path, (now_ns() - t0) / 1e6, F.mods.quality ? ", with the quality set" : ", no quality set in this DLL");
    F.state = 1;
    return 1;
}

static int probe_make_into(VkExtent2D e, VkBuffer *obuf, VkDeviceMemory *omem, uint8_t **omap, uint8_t **olast, VkDeviceSize *ostride, VkExtent2D *oext) {
    *obuf = VK_NULL_HANDLE; *omem = VK_NULL_HANDLE; *omap = NULL; *olast = NULL; *ostride = 0; *oext = e;
    VkDeviceSize n = (VkDeviceSize)e.width * e.height; VkDeviceSize stride = (n + 255) & ~(VkDeviceSize)255;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = stride * NFG, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE;
    VkResult r = vk.vkCreateBuffer(V.dev, &bi, NULL, &buf);
    VkMemoryRequirements mr = {0}; if (!r) vk.vkGetBufferMemoryRequirements(V.dev, buf, &mr);
    uint32_t t = r ? UINT32_MAX : vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = t};
    if (!r && t == UINT32_MAX) r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    if (!r) r = vk.vkAllocateMemory(V.dev, &ai, NULL, &mem);
    if (!r) r = vk.vkBindBufferMemory(V.dev, buf, mem, 0);
    void *map = NULL; if (!r) r = vk.vkMapMemory(V.dev, mem, 0, VK_WHOLE_SIZE, 0, &map);
    uint8_t *last = (!r) ? malloc((size_t)n) : NULL;
    if (!r && !last) r = VK_ERROR_OUT_OF_HOST_MEMORY;
    if (r) {
        VRED("frame generation: still-picture buffer: %d (the check is off)", r);
        free(last); if (buf) vk.vkDestroyBuffer(V.dev, buf, NULL); if (mem) vk.vkFreeMemory(V.dev, mem, NULL);
        return 0;
    }
    *obuf = buf; *omem = mem; *omap = map; *olast = last; *ostride = stride; *oext = e;
    return 1;
}
static int probe_make(VkExtent2D e) {
    return probe_make_into(e, &F.probe_buf, &F.probe_mem, &F.probe_map, &F.probe_last, &F.probe_stride, &F.probe_ext);
}

// ---------- Deferred teardown & async chain build (CAND94 + CAND95-RE-FIX) ----------
typedef struct {
    lsfg_chain *chain;
    vka_img *out[LSFG_MAX_GENERATIONS];
    VkImageView out_view[LSFG_MAX_GENERATIONS];
    VkImageView fgui_views[VKA_FGUI_MAX_VIEWS];
    unsigned n_fgui_views;
    uint64_t fgui_tl;
    VkCommandPool pool;
    VkFence fences[NFG];
    uint8_t fence_submitted[NFG];
    vka_img *held[NFG];
    uint64_t duet_pin[NFG];
    VkBuffer probe_buf;
    VkDeviceMemory probe_mem;
    uint8_t *probe_last;
} fg_retire_job;

#ifdef VKA_FG_TEST_HOOKS
static fg_retire_job *(*g_fg_retire_alloc_hook)(void);
#endif
static fg_retire_job *fg_retire_alloc(void) {
#ifdef VKA_FG_TEST_HOOKS
    if (g_fg_retire_alloc_hook) return g_fg_retire_alloc_hook();
#endif
    return calloc(1, sizeof(fg_retire_job));
}

static void fg_wait_fence(VkFence f) {
    if (!f) return;
    for (VkResult w; !vka_hung() && (w = vk.vkWaitForFences(V.dev, 1, &f, VK_TRUE, 100000000ull)) == VK_TIMEOUT;) {}
}

// Wait for every GPU submission that can still reference this retired chain, its outputs,
// or detached FGUI views: (1) lsfg_chain_new()'s initial layout transition fence, (2) all
// submitted LSFG + vka_fgui_post slot fences, and (3) any external V.tl consumer of P.iv.
static void fg_retire_wait(const fg_retire_job *j) {
    if (!j) return;
    VkFence init_f = lsfg_chain_init_fence(j->chain);
    if (init_f) fg_wait_fence(init_f);
    for (int i = 0; i < NFG; i++) {
        if (j->fences[i] && j->fence_submitted[i]) fg_wait_fence(j->fences[i]);
    }
    if (j->fgui_tl && !vka_hung()) {
        VkResult vka_tl_wait(VkSemaphore s, uint64_t v, uint64_t timeout_ns);
        vka_tl_wait(V.tl, j->fgui_tl, vka_hang_ns());
    }
}

static void fg_retire_free_now_inner(fg_retire_job *j, int free_struct) {
    if (!j) return;
    for (int i = 0; i < NFG; ++i) {
        if (j->duet_pin[i] && j->fences[i] && j->fence_submitted[i] && !vka_hung() &&
            vk.vkWaitForFences(V.dev, 1, &j->fences[i], VK_TRUE, 0) == VK_SUCCESS) vka_duet_drop(j->duet_pin[i]);
    }
    // Destroy detached FGUI views STRICTLY after fg_retire_wait() and BEFORE freeing chain images.
    for (unsigned i = 0; i < j->n_fgui_views; i++) {
        if (j->fgui_views[i]) vk.vkDestroyImageView(V.dev, j->fgui_views[i], NULL);
    }
    for (int i = 0; i < LSFG_MAX_GENERATIONS; i++) {
        if (j->out_view[i]) vk.vkDestroyImageView(V.dev, j->out_view[i], NULL);
        if (j->out[i]) vka_tex_drop(j->out[i]);
    }
    lsfg_chain_free(j->chain);
    for (int i = 0; i < NFG; i++) if (j->held[i]) vka_tex_drop(j->held[i]);
    if (j->probe_buf) vk.vkDestroyBuffer(V.dev, j->probe_buf, NULL);
    if (j->probe_mem) vk.vkFreeMemory(V.dev, j->probe_mem, NULL);
    free(j->probe_last);
    for (int i = 0; i < NFG; i++) if (j->fences[i]) vk.vkDestroyFence(V.dev, j->fences[i], NULL);
    if (j->pool) vk.vkDestroyCommandPool(V.dev, j->pool, NULL);
    if (free_struct) free(j);
}

static void fg_retire_free_now(fg_retire_job *j) {
    fg_retire_free_now_inner(j, 1);
}

static void *fg_retire_main(void *arg) {
    fg_retire_job *j = (fg_retire_job *)arg;
    pthread_setname_np(pthread_self(), "vk-fg-retire");
    vka_fp_host("vk-fg-retire");
    // Wait on initial layout fence, submitted LSFG slot fences, and any external FGUI consumer timeline.
    fg_retire_wait(j);
    fg_retire_free_now(j);
    if (VKA_ENV("DM_VK_RAM_NEXT", 1)) {
        uint64_t trimmed = vka_imem_trim_empty();
        if (trimmed) VLOG("frame generation: async retire returned %.1f MiB of empty shared image blocks", trimmed / 1048576.0);
    }
    return NULL;
}

static void teardown_reset_state(fg_retire_job *dst) {
    F.duet_last = (vka_duet){0}; F.duet_ticket = 0;
    lsfg_pacer_reset(&F.pacer); lsfg_adaptive_reset(&F.adapt); F.guard = (astra_guard){0}; F.count = 0; F.warm_streak = 0; F.hist_stale = 0; F.out_period = 0; F.longer_since = 0;
    memset(F.in_pre, 0, sizeof F.in_pre); memset(F.in_mv, 0, sizeof F.in_mv);
    if (dst) dst->n_fgui_views = vka_fgui_post_detach(dst->fgui_views, VKA_FGUI_MAX_VIEWS, &dst->fgui_tl);
    else vka_fgui_post_reset();
    F.probe_buf = VK_NULL_HANDLE; F.probe_mem = VK_NULL_HANDLE; F.probe_map = F.probe_last = NULL; F.probe_last_count = 0; F.still = 0;
    for (int i = 0; i < NFG; i++) F.fr[i].probed = 0;
    F.fit_set = 0; F.fit_since = 0; F.fg_ms = 0; F.fg_at = 0;
}

static void teardown_pack_job(fg_retire_job *j) {
    memset(j, 0, sizeof *j);
    j->chain = F.chain; F.chain = NULL;
    for (int i = 0; i < LSFG_MAX_GENERATIONS; i++) {
        j->out[i] = F.out[i]; F.out[i] = NULL;
        j->out_view[i] = F.out_view[i]; F.out_view[i] = VK_NULL_HANDLE;
    }
    j->pool = F.pool; F.pool = VK_NULL_HANDLE;
    for (int i = 0; i < NFG; i++) {
        j->fences[i] = F.fr[i].fence;
        j->fence_submitted[i] = (uint8_t)(F.fr[i].submitted != 0);
        j->held[i] = F.fr[i].held;
        j->duet_pin[i] = F.fr[i].duet_pin;
        memset(&F.fr[i], 0, sizeof F.fr[i]);
    }
    F.fi = 0;
    j->probe_buf = F.probe_buf; j->probe_mem = F.probe_mem; j->probe_last = F.probe_last;
    teardown_reset_state(j);
}

static void teardown(void) {
    if (!F.chain && !F.out[0]) return;
    if (VKA_ENV("DM_LSFG_ASYNC_TEARDOWN", 1)) {
        fg_retire_job *j = fg_retire_alloc();
        if (j) {
            teardown_pack_job(j);
            pthread_t th;
            if (!pthread_create(&th, NULL, fg_retire_main, j)) { pthread_detach(th); return; }
            // Thread creation failed: wait on exact fences/timeline synchronously, never vka_queue_idle().
            fg_retire_wait(j);
            fg_retire_free_now(j);
            return;
        }
        // Retire job OOM: use stack job so ownership is never lost and vka_queue_idle() is not needed.
        fg_retire_job local;
        teardown_pack_job(&local);
        fg_retire_wait(&local);
        fg_retire_free_now_inner(&local, 0);
        return;
    }
    vka_queue_idle();   // (explicit synchronous fallback when DM_LSFG_ASYNC_TEARDOWN=0)
    vka_fgui_post_reset();   // queue is idle: destroy FGUI views BEFORE freeing chain images
    for (int i = 0; i < LSFG_MAX_GENERATIONS; i++) {
        if (F.out_view[i]) vk.vkDestroyImageView(V.dev, F.out_view[i], NULL);
        F.out_view[i] = VK_NULL_HANDLE;
        if (F.out[i]) vka_tex_drop(F.out[i]);
        F.out[i] = NULL;
    }
    lsfg_chain_free(F.chain); F.chain = NULL;
    for (int i = 0; i < NFG; i++) {
        vka_duet_drop(F.fr[i].duet_pin); F.fr[i].duet_pin = 0;
        if (F.fr[i].held) { vka_tex_drop(F.fr[i].held); F.fr[i].held = NULL; }
        F.fr[i].submitted = 0;
    }
    if (F.probe_buf) vk.vkDestroyBuffer(V.dev, F.probe_buf, NULL);
    if (F.probe_mem) vk.vkFreeMemory(V.dev, F.probe_mem, NULL);
    free(F.probe_last);
    teardown_reset_state(NULL);
}
// Adaptive pauses bypass F.fi advancement. A completed slot can otherwise
// hold the head of the eight-entry motion ring for the entire pause.
// Present owns F.fr. Only release the motion generation after fence success.
// Keep the submission, probe, image and fence for normal slot reuse/teardown.
static void duet_retire_paused(void) {
    static unsigned retired;
    if (VKA_ENV("DM_VK_ASTRA_DUET_RETIRE", 1) != 1) return;
    for (unsigned i = 0; i < NFG; ++i) {
        if (!F.fr[i].duet_pin || !F.fr[i].submitted || !F.fr[i].fence ||
            F.fr[i].fence_unsignaled || F.fr[i].probed) continue;
        // probe_poll already checked pending probes. A probe may also be
        // unavailable, so require direct proof even with probed == 0.
        if (vka_hung()) return;
        VkResult r = vk.vkWaitForFences(V.dev, 1, &F.fr[i].fence, VK_TRUE, 0);
        if (r == VK_TIMEOUT) continue;
        if (r != VK_SUCCESS) return;
        vka_duet_drop(F.fr[i].duet_pin);
        F.fr[i].duet_pin = 0;
        if (++retired <= 3 || !(retired % 24))
            VLOG("ASTRA DUET: paused motion releases=%u", retired);
    }
}

static void probe_poll(void) {   // every finished submission's probe, oldest first
    for (;;) {
        int j = -1;
        for (int i = 0; i < NFG; i++) if (F.fr[i].probed && (j < 0 || F.fr[i].probe_count < F.fr[j].probe_count)) j = i;
        if (j < 0 || vk.vkWaitForFences(V.dev, 1, &F.fr[j].fence, VK_TRUE, 0) != VK_SUCCESS) return;
        F.fr[j].probed = 0;
        size_t n = (size_t)F.probe_ext.width * F.probe_ext.height; const uint8_t *p = F.probe_map + (size_t)j * F.probe_stride;
        int same = F.probe_last_count && F.fr[j].probe_count == F.probe_last_count + 1 && !memcmp(p, F.probe_last, n);
        F.still = same ? F.still + 1 : 0;
        memcpy(F.probe_last, p, n); F.probe_last_count = F.fr[j].probe_count;
    }
}

// An output as a vka_img, so the present shows it as it shows the window texture (blit or the rotated copy) and keeps it alive while it reads it
static vka_img *out_new(VkExtent2D e, int i, VkImageView *view) {
    vka_img *im = calloc(1, sizeof *im);
    if (!im) return NULL;
    im->serial = 0xF6000000ull + (uint64_t)i; im->refs = 1; im->inited = 1; im->gpu_owned = 1;
    im->f = (vka_fmt){VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, 0, 0, 4, 1, 1};
    im->d.target = NVN_TEXTURE_TARGET_2D; im->d.width = e.width; im->d.height = e.height; im->d.gob_order = vka_gob_order();
    im->usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    im->aspect = VK_IMAGE_ASPECT_COLOR_BIT; im->w = e.width; im->h = e.height; im->depth = im->layers = im->levels = im->samples = 1;
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = im->f.vk, .extent = {e.width, e.height, 1}, .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = im->usage};
    VkResult r = vk.vkCreateImage(V.dev, &ci, NULL, &im->img);
    VkMemoryRequirements mr = {0}; if (!r) vk.vkGetImageMemoryRequirements(V.dev, im->img, &mr);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    if (!r && ai.memoryTypeIndex == UINT32_MAX) r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    if (!r) r = vk.vkAllocateMemory(V.dev, &ai, NULL, &im->m.dm);   // its own allocation (vka_imem with no block; size 0: not in the image memory stats)
    if (!r) r = vk.vkBindImageMemory(V.dev, im->img, im->m.dm, 0);
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = im->img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = im->f.vk, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (!r) r = vk.vkCreateImageView(V.dev, &vi, NULL, view);
    if (r) { VRED("frame generation: output image %ux%u: %d", e.width, e.height, r); vka_tex_drop(im); return NULL; }
    return im;
}

static VkFormat raw_unorm_twin(VkFormat f) {   // as vka_present.c's
    switch (f) {
    case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
    default: return f;
    }
}
// The window texture's own format when it shares an image of another format (vka_tex.c same_shape; vka_present.c present_fmt presents it through a view in that format),
// else VK_FORMAT_UNDEFINED. Fire Emblem Fortune's Weave's RGBA8 window textures can lie over its A2B10G10R10 target's image when that image is still alive at their first
// use: a blit reads the image's format, the chain got the RGBA8 bits as 10:10:10:2, and every generated frame was blue/violet noise while the game's own frames were clean.
// DM_VK_FG_OWNFMT=0 (live) blits in the image's format as before (A/B)
static VkFormat own_fmt(const vka_img *im, int format) {
    VkFormat own = raw_unorm_twin(im->f.vk); vka_fmt wf;
    if (!format || !VKA_ENV("DM_VK_FG_OWNFMT", 1) || !vka_fmt_of(format, &wf)) return VK_FORMAT_UNDEFINED;
    VkFormat w = raw_unorm_twin(wf.vk);
    if (w == own || !(vkfl_has(&im->fl, im->f.vk, w) || vkfl_has(&im->fl, im->f.vk, wf.vk))) return VK_FORMAT_UNDEFINED;
    return w;
}

static int rebuild_now(VkExtent2D e, int flow, size_t gens, int quality);
// On the present thread, which the game's thread waits for: the gates' time stands still meanwhile (vka_gate_host_stall), or a GPU wait for the game's next signal
// ran out during the chain's 327 ms and banned its event for the rest of the run
static int rebuild(VkExtent2D e, int flow, size_t gens, int quality) { vka_gate_host_stall(1); int ok = rebuild_now(e, flow, gens, quality); vka_gate_host_stall(0); return ok; }
static int rebuild_now(VkExtent2D e, int flow, size_t gens, int quality) {
    teardown();
    // Only the outputs the chain can write (one per generated frame it has room for): all three before, two full-size RGBA8 images (16.6 MB at 1080p) never written at 2x
    VkImage imgs[LSFG_MAX_GENERATIONS] = {0};
    for (size_t i = 0; i < gens && i < LSFG_MAX_GENERATIONS; i++) { if (!(F.out[i] = out_new(e, (int)i, &F.out_view[i]))) { teardown(); return 0; } imgs[i] = F.out[i]->img; }
    uint64_t t0 = now_ns();
    F.chain = lsfg_chain_new(vka_astra_native() ? NULL : &F.mods, e, flow ? flow / 100.0f : 1.0f, gens, quality, imgs, F.out_view);
    if (!F.chain) { teardown(); return 0; }
    F.ext = e; F.flow = flow; F.gens = gens; F.quality = quality; F.cgen++;
    if (!vka_astra_native()) { VkExtent2D pe; lsfg_chain_probe(F.chain, &pe); probe_make(pe); }   // (without it the still-picture check is off)
    VLOG("frame generation: chain for %ux%u, %s shaders, up to %zu generated frames, made in %.1f ms", e.width, e.height, quality ? "quality" : "performance", gens, (now_ns() - t0) / 1e6);
    return 1;
}

// Asynchronous chain builder (CAND94, DM_LSFG_ASYNC_BUILD=1): compiles LSFG shaders and allocates
// working images off vk-present so toggling LSFG on or changing flow/extent never freezes the game.
// At most one builder runs at a time, so lsfg_chain.c's shared pipeline cache (g_ps/g_pc) is never
// accessed concurrently. Leaf lock g_bg_mu is never held across Vulkan calls.
enum { FG_BG_IDLE = 0, FG_BG_BUILDING = 1, FG_BG_READY = 2, FG_BG_FAILED = -1 };
static pthread_mutex_t g_bg_mu = PTHREAD_MUTEX_INITIALIZER;
static struct {
    int state;
    int stale;
    VkExtent2D ext; int flow, quality; size_t gens;
    lsfg_chain *chain;
    vka_img *out[LSFG_MAX_GENERATIONS];
    VkImageView out_view[LSFG_MAX_GENERATIONS];
    VkBuffer probe_buf; VkDeviceMemory probe_mem;
    uint8_t *probe_map, *probe_last;
    VkDeviceSize probe_stride; VkExtent2D probe_ext;
    double build_ms;
} g_bg;

static void fg_unused_free(lsfg_chain *ch, vka_img *out[LSFG_MAX_GENERATIONS], VkImageView out_view[LSFG_MAX_GENERATIONS],
                           VkBuffer pbuf, VkDeviceMemory pmem, uint8_t *plast) {
    // Wait strictly on lsfg_chain_new()'s initial layout fence before freeing chain or output images.
    if (ch) fg_wait_fence(lsfg_chain_init_fence(ch));
    for (int i = 0; i < LSFG_MAX_GENERATIONS; i++) {
        if (out_view[i]) vk.vkDestroyImageView(V.dev, out_view[i], NULL);
        if (out[i]) vka_tex_drop(out[i]);
    }
    if (ch) lsfg_chain_free(ch);
    if (pbuf) vk.vkDestroyBuffer(V.dev, pbuf, NULL);
    if (pmem) vk.vkFreeMemory(V.dev, pmem, NULL);
    free(plast);
}

// Latch DM_LSFG_ASYNC_BUILD once per session (restart required) so a live switch change can never
// launch a synchronous rebuild concurrently with an active vk-fg-build thread.
static _Atomic int g_async_build_mode = -1;
static int fg_async_build_enabled(void) {
    int v = atomic_load_explicit(&g_async_build_mode, memory_order_acquire);
    if (v < 0) {
        const char *e = getenv("DM_LSFG_ASYNC_BUILD");
        int init = (e && *e) ? (atoi(e) != 0) : 1;
        int exp = -1;
        if (atomic_compare_exchange_strong_explicit(&g_async_build_mode, &exp, init, memory_order_acq_rel, memory_order_acquire))
            v = init;
        else
            v = exp;
    }
    return v;
}

static void *fg_build_main(void *arg) {
    (void)arg;
    pthread_setname_np(pthread_self(), "vk-fg-build");
    vka_fp_host("vk-fg-build");
    pthread_mutex_lock(&g_bg_mu);
    VkExtent2D e = g_bg.ext; int flow = g_bg.flow, quality = g_bg.quality; size_t gens = g_bg.gens;
    pthread_mutex_unlock(&g_bg_mu);

    vka_img *out[LSFG_MAX_GENERATIONS] = {0};
    VkImageView out_view[LSFG_MAX_GENERATIONS] = {0};
    VkImage imgs[LSFG_MAX_GENERATIONS] = {0};
    lsfg_chain *ch = NULL;
    VkBuffer pbuf = VK_NULL_HANDLE; VkDeviceMemory pmem = VK_NULL_HANDLE;
    uint8_t *pmap = NULL, *plast = NULL; VkDeviceSize pstride = 0; VkExtent2D pext = {0, 0};

    int ok = 1;
    uint64_t t0 = now_ns();
    for (size_t i = 0; i < gens && i < LSFG_MAX_GENERATIONS; i++) {
        if (!(out[i] = out_new(e, (int)i, &out_view[i]))) { ok = 0; break; }
        imgs[i] = out[i]->img;
    }
    if (ok && !(ch = lsfg_chain_new(vka_astra_native() ? NULL : &F.mods, e, flow ? flow / 100.0f : 1.0f, gens, quality, imgs, out_view))) ok = 0;
    if (ok && !vka_astra_native()) {
        VkExtent2D pe; lsfg_chain_probe(ch, &pe);
        probe_make_into(pe, &pbuf, &pmem, &pmap, &plast, &pstride, &pext);
    }
    double ms = (now_ns() - t0) / 1e6;

    int discard = 0;
    pthread_mutex_lock(&g_bg_mu);
    if (!ok) {
        g_bg.state = g_bg.stale ? FG_BG_IDLE : FG_BG_FAILED;
        g_bg.stale = 0;
        discard = 1;
    } else if (g_bg.stale || vka_hung()) {
        g_bg.state = FG_BG_IDLE;
        g_bg.stale = 0;
        discard = 1;
    } else {
        g_bg.chain = ch;
        for (int i = 0; i < LSFG_MAX_GENERATIONS; i++) { g_bg.out[i] = out[i]; g_bg.out_view[i] = out_view[i]; }
        g_bg.probe_buf = pbuf; g_bg.probe_mem = pmem; g_bg.probe_map = pmap; g_bg.probe_last = plast;
        g_bg.probe_stride = pstride; g_bg.probe_ext = pext;
        g_bg.build_ms = ms;
        g_bg.state = FG_BG_READY;
    }
    pthread_mutex_unlock(&g_bg_mu);

    if (discard) {
        fg_unused_free(ch, out, out_view, pbuf, pmem, plast);
    }
    return NULL;
}

static void *fg_discard_ready_main(void *arg) {
    fg_retire_job *j = (fg_retire_job *)arg;
    pthread_setname_np(pthread_self(), "vk-fg-drop");
    vka_fp_host("vk-fg-drop");
    fg_retire_wait(j);
    fg_retire_free_now(j);
    if (VKA_ENV("DM_VK_RAM_NEXT", 1)) {
        uint64_t trimmed = vka_imem_trim_empty();
        if (trimmed) VLOG("frame generation: async retire returned %.1f MiB of empty shared image blocks", trimmed / 1048576.0);
    }
    return NULL;
}

static void bg_cancel_or_discard(void) {
    fg_retire_job *drop = NULL;
    pthread_mutex_lock(&g_bg_mu);
    if (g_bg.state == FG_BG_BUILDING) {
        g_bg.stale = 1;
    } else if (g_bg.state == FG_BG_READY) {
        g_bg.stale = 1;
        drop = fg_retire_alloc();
        if (drop) {
            drop->chain = g_bg.chain;
            for (int i = 0; i < LSFG_MAX_GENERATIONS; i++) { drop->out[i] = g_bg.out[i]; drop->out_view[i] = g_bg.out_view[i]; }
            drop->probe_buf = g_bg.probe_buf; drop->probe_mem = g_bg.probe_mem; drop->probe_last = g_bg.probe_last;
            g_bg.chain = NULL;
            memset(g_bg.out, 0, sizeof g_bg.out); memset(g_bg.out_view, 0, sizeof g_bg.out_view);
            g_bg.probe_buf = VK_NULL_HANDLE; g_bg.probe_mem = VK_NULL_HANDLE; g_bg.probe_map = g_bg.probe_last = NULL;
            g_bg.state = FG_BG_IDLE; g_bg.stale = 0;
        } else {
            // Preserve ownership in g_bg (state=FG_BG_READY, stale=1) until transfer can succeed.
            VRED_ONCE("frame generation: retire job allocation failed; keeping ready chain owned until retry");
        }
    } else if (g_bg.state == FG_BG_FAILED) {
        g_bg.state = FG_BG_IDLE; g_bg.stale = 0;
    }
    pthread_mutex_unlock(&g_bg_mu);
    if (drop) {
        pthread_t th;
        if (!pthread_create(&th, NULL, fg_discard_ready_main, drop)) pthread_detach(th);
        else { fg_retire_wait(drop); fg_retire_free_now(drop); }
    }
}

// Returns 1 if F.chain is ready for (e, flow, gens, quality), 0 if building asynchronously (caller presents real frame), -1 on failure.
static int rebuild_async(VkExtent2D e, int flow, size_t gens, int quality) {
    if (!fg_async_build_enabled()) {
        // Defense in depth: never start a synchronous build if an async build is somehow still active.
        pthread_mutex_lock(&g_bg_mu);
        int busy = (g_bg.state == FG_BG_BUILDING);
        if (busy) g_bg.stale = 1;
        pthread_mutex_unlock(&g_bg_mu);
        if (busy) return 0;
        return rebuild(e, flow, gens, quality) ? 1 : -1;
    }
    pthread_mutex_lock(&g_bg_mu);
    if (g_bg.state == FG_BG_READY) {
        int match = !g_bg.stale && g_bg.ext.width == e.width && g_bg.ext.height == e.height &&
                    g_bg.flow == flow && g_bg.gens >= gens && g_bg.quality == quality;
        if (match) {
            lsfg_chain *ch = g_bg.chain;
            vka_img *out[LSFG_MAX_GENERATIONS]; VkImageView ov[LSFG_MAX_GENERATIONS];
            for (int i = 0; i < LSFG_MAX_GENERATIONS; i++) { out[i] = g_bg.out[i]; ov[i] = g_bg.out_view[i]; g_bg.out[i] = NULL; g_bg.out_view[i] = VK_NULL_HANDLE; }
            VkBuffer pb = g_bg.probe_buf; VkDeviceMemory pm = g_bg.probe_mem;
            uint8_t *pmap = g_bg.probe_map, *plast = g_bg.probe_last;
            VkDeviceSize pstr = g_bg.probe_stride; VkExtent2D pext = g_bg.probe_ext;
            double bms = g_bg.build_ms;
            size_t bg_gens = g_bg.gens;
            g_bg.chain = NULL; g_bg.probe_buf = VK_NULL_HANDLE; g_bg.probe_mem = VK_NULL_HANDLE; g_bg.probe_map = g_bg.probe_last = NULL;
            g_bg.state = FG_BG_IDLE; g_bg.stale = 0;
            pthread_mutex_unlock(&g_bg_mu);

            teardown();
            F.chain = ch;
            for (int i = 0; i < LSFG_MAX_GENERATIONS; i++) { F.out[i] = out[i]; F.out_view[i] = ov[i]; }
            F.probe_buf = pb; F.probe_mem = pm; F.probe_map = pmap; F.probe_last = plast;
            F.probe_stride = pstr; F.probe_ext = pext;
            F.ext = e; F.flow = flow; F.gens = bg_gens; F.quality = quality; F.cgen++;
            VLOG("frame generation: chain for %ux%u, %s shaders, up to %zu generated frames, made async in %.1f ms",
                 e.width, e.height, quality ? "quality" : "performance", bg_gens, bms);
            return 1;
        }
        pthread_mutex_unlock(&g_bg_mu);
        bg_cancel_or_discard();
        pthread_mutex_lock(&g_bg_mu);
        if (g_bg.state == FG_BG_READY) {
            // Ownership could not be transferred (OOM): do not overwrite g_bg until retry succeeds.
            pthread_mutex_unlock(&g_bg_mu);
            return 0;
        }
    }
    if (g_bg.state == FG_BG_FAILED) {
        g_bg.state = FG_BG_IDLE; g_bg.stale = 0;
        pthread_mutex_unlock(&g_bg_mu);
        return -1;
    }
    if (g_bg.state == FG_BG_BUILDING) {
        if (g_bg.ext.width != e.width || g_bg.ext.height != e.height || g_bg.flow != flow || g_bg.gens < gens || g_bg.quality != quality)
            g_bg.stale = 1;
        pthread_mutex_unlock(&g_bg_mu);
        return 0;
    }
    g_bg.state = FG_BG_BUILDING;
    g_bg.stale = 0;
    g_bg.ext = e; g_bg.flow = flow; g_bg.gens = gens; g_bg.quality = quality;
    pthread_mutex_unlock(&g_bg_mu);

    pthread_t th;
    if (pthread_create(&th, NULL, fg_build_main, NULL)) {
        pthread_mutex_lock(&g_bg_mu); g_bg.state = FG_BG_IDLE; pthread_mutex_unlock(&g_bg_mu);
        return rebuild(e, flow, gens, quality) ? 1 : -1;
    }
    pthread_detach(th);
    return 0;
}

// GPU time of the frame generation (DM_LSFG_GPUTIME=0: off, live): a timestamp after the first barrier of each game frame's command buffer and one before its last,
// read back when its fence is next waited for. Every 600 game frames with generated frames, one log line: the average and the longest, the generated frames a game
// frame, and the order (DM_LSFG_SCHED). The copy of the window texture into the chain is in it
static struct { int ok; VkQueryPool qp; PFN_vkCmdResetQueryPool reset; PFN_vkCmdWriteTimestamp write; PFN_vkGetQueryPoolResults get; double tick; } T;
static struct { int serial; unsigned n, cgen; double sum, max, ng; } TA;   // over one chain and one order
static int gputime_ok(void) {
    if (T.ok) return T.ok > 0;
    T.ok = -1;
    PFN_vkCreateQueryPool create = (PFN_vkCreateQueryPool)vk.vkGetDeviceProcAddr(V.dev, "vkCreateQueryPool");
    T.reset = (PFN_vkCmdResetQueryPool)vk.vkGetDeviceProcAddr(V.dev, "vkCmdResetQueryPool");
    T.write = (PFN_vkCmdWriteTimestamp)vk.vkGetDeviceProcAddr(V.dev, "vkCmdWriteTimestamp");
    T.get = (PFN_vkGetQueryPoolResults)vk.vkGetDeviceProcAddr(V.dev, "vkGetQueryPoolResults");
    VkQueryPoolCreateInfo ci = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 * NFG};
    if (!create || !T.reset || !T.write || !T.get || V.props.limits.timestampPeriod <= 0 || create(V.dev, &ci, NULL, &T.qp)) { VLOG("frame generation: no GPU timestamps"); return 0; }
    double vka_ts_tick_ns(void); T.tick = vka_ts_tick_ns();   // (the tick measured against the host clock where the driver's period is off: vka_exec.c)
    if (!(T.tick > 0)) T.tick = V.props.limits.timestampPeriod;
    T.ok = 1;
    return 1;
}
static void gputime_take(unsigned k) {   // slot k's fence is signalled
    if (!F.fr[k].timed) return;
    F.fr[k].timed = 0;
    uint64_t t[2];
    if (T.get(V.dev, T.qp, 2 * k, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) || t[1] <= t[0]) return;
    if (TA.serial != F.fr[k].serial || TA.cgen != F.fr[k].cgen) { memset(&TA, 0, sizeof TA); TA.serial = F.fr[k].serial; TA.cgen = F.fr[k].cgen; }
    double ms = (double)(t[1] - t[0]) * T.tick / 1e6;
    if (F.fr[k].ng && F.fr[k].flow == F.flow) { F.fg_ms = F.fg_ms > 0 ? F.fg_ms + (ms - F.fg_ms) * 0.1 : ms; F.fg_at = mono_s(); }   // (autoflow: this chain's frames that generated)
    TA.n++; TA.sum += ms; TA.ng += (double)F.fr[k].ng; if (ms > TA.max) TA.max = ms;
    if (TA.n == 600) {
        VLOG("frame generation: GPU %.2f ms a game frame on average (%.2f at most), %.2f generated frames a game frame, %s order, %s shaders, %ux%u flow %d%%; %u game frames "
             "not generated meanwhile for a still picture", TA.sum / TA.n, TA.max, TA.ng / TA.n, TA.serial ? "serial (DM_LSFG_SCHED=0)" : "wavefront",
             F.quality ? "quality" : "performance", F.ext.width, F.ext.height, F.flow, F.still_frames);
        int s = TA.serial; unsigned cg = TA.cgen; memset(&TA, 0, sizeof TA); TA.serial = s; TA.cgen = cg; F.still_frames = 0;
    }
}

// DM_LSFG_DUMP=<n> (live; set it again to another value to dump again): the next n game frames that generate write their chain's images and their generated frames as
// PNGs into the DM_CTL folder (lsfg-<count>-<name>.png), after the frame generation's submission is done; the present waits for it (a diagnostic: the frame hitches).
// RGBA8 as it is, R8 as grey, RGBA16F (motion) channel by channel as grey around 128 scaled to the largest magnitude, logged
static float half_f(uint16_t h) {
    uint32_t s = h >> 15, e = h >> 10 & 31, m = h & 1023; float v = e == 0 ? m / 16777216.0f : e == 31 ? 65504.0f : (1.0f + m / 1024.0f) * (float)(1u << e) / 32768.0f;
    return s ? -v : v;
}
static void fg_dump(unsigned k, uint64_t count, size_t ng) {
    lsfg_dbg_img im[16]; int n = lsfg_chain_debug_images(F.chain, im, 12);
    for (size_t g = 0; g < ng && n < 16; g++) { static const char *gn[3] = {"gen0", "gen1", "gen2"}; im[n++] = (lsfg_dbg_img){F.out[g]->img, F.ext, VK_FORMAT_R8G8B8A8_UNORM, gn[g]}; }
    VkDeviceSize off[16], tot = 0;
    for (int i = 0; i < n; i++) { int bpp = im[i].fmt == VK_FORMAT_R8_UNORM ? 1 : im[i].fmt == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : 4; off[i] = tot; tot += ((VkDeviceSize)im[i].ext.width * im[i].ext.height * bpp + 255) & ~(VkDeviceSize)255; }
    vk.vkWaitForFences(V.dev, 1, &F.fr[k].fence, VK_TRUE, 2000000000ull);
    VkBuffer buf = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; void *map = NULL; VkCommandBuffer cb = VK_NULL_HANDLE; VkFence fe = VK_NULL_HANDLE;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = tot, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VkResult r = vk.vkCreateBuffer(V.dev, &bi, NULL, &buf);
    VkMemoryRequirements mr = {0}; if (!r) vk.vkGetBufferMemoryRequirements(V.dev, buf, &mr);
    uint32_t t = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = t};
    if (!r && t == UINT32_MAX) r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    if (!r) r = vk.vkAllocateMemory(V.dev, &ai, NULL, &mem);
    if (!r) r = vk.vkBindBufferMemory(V.dev, buf, mem, 0);
    if (!r) r = vk.vkMapMemory(V.dev, mem, 0, VK_WHOLE_SIZE, 0, &map);
    static VkCommandBuffer dcb;   // (one for every dump, from the frame generation's pool: the table has no vkFreeCommandBuffers)
    VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = F.pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    if (!r && !dcb) r = vk.vkAllocateCommandBuffers(V.dev, &ca, &dcb);
    cb = dcb; if (!r) vk.vkResetCommandBuffer(cb, 0);
    VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (!r) r = vk.vkCreateFence(V.dev, &fi, NULL, &fe);
    if (!r) {
        VkCommandBufferBeginInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        vk.vkBeginCommandBuffer(cb, &cbi); vka_barrier(cb);
        for (int i = 0; i < n; i++) { VkBufferImageCopy c = {off[i], 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {im[i].ext.width, im[i].ext.height, 1}}; vk.vkCmdCopyImageToBuffer(cb, im[i].img, VK_IMAGE_LAYOUT_GENERAL, buf, 1, &c); }
        VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
        vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        vk.vkEndCommandBuffer(cb);
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
        pthread_mutex_lock(&V.qmu); r = vk.vkQueueSubmit(V.q, 1, &si, fe); pthread_mutex_unlock(&V.qmu);
        if (!r) r = vk.vkWaitForFences(V.dev, 1, &fe, VK_TRUE, 2000000000ull);
    }
    char line[600]; int o = snprintf(line, sizeof line, "frame generation: dump of game frame %llu (%zu generated, %ux%u, flow %d%%):", (unsigned long long)count, ng, F.ext.width, F.ext.height, F.flow);
    for (int i = 0; !r && i < n; i++) {
        int w = (int)im[i].ext.width, h = (int)im[i].ext.height; uint8_t *rgb = malloc((size_t)w * h * 3); if (!rgb) break;
        const uint8_t *s = (const uint8_t *)map + off[i]; float mx[3] = {0, 0, 0};
        if (im[i].fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
            const uint16_t *p = (const uint16_t *)s;
            for (size_t q = 0; q < (size_t)w * h; q++) for (int c = 0; c < 3; c++) { float v = fabsf(half_f(p[4 * q + c])); if (v > mx[c] && v < 65504.0f) mx[c] = v; }
            for (size_t q = 0; q < (size_t)w * h; q++) for (int c = 0; c < 3; c++) { float v = mx[c] > 0 ? half_f(p[4 * q + c]) / mx[c] : 0; if (v > 1) v = 1; if (v < -1) v = -1; rgb[3 * q + c] = (uint8_t)(128 + v * 127); }
        } else if (im[i].fmt == VK_FORMAT_R8_UNORM) { for (size_t q = 0; q < (size_t)w * h; q++) rgb[3 * q] = rgb[3 * q + 1] = rgb[3 * q + 2] = s[q]; }
        else { for (size_t q = 0; q < (size_t)w * h; q++) { rgb[3 * q] = s[4 * q]; rgb[3 * q + 1] = s[4 * q + 1]; rgb[3 * q + 2] = s[4 * q + 2]; } }
        char path[1200]; snprintf(path, sizeof path, "%s/lsfg-%llu-%s.png", vka_ctl_dir(), (unsigned long long)count, im[i].name);
        int ok = vka_png_rgb(path, rgb, w, h); free(rgb);
        if (o < (int)sizeof line) o += snprintf(line + o, sizeof line - (size_t)o, " %s %dx%d%s", im[i].name, w, h, ok ? "" : " (not written)");
        if (im[i].fmt == VK_FORMAT_R16G16B16A16_SFLOAT && o < (int)sizeof line) o += snprintf(line + o, sizeof line - (size_t)o, " [max %.3g %.3g %.3g]", mx[0], mx[1], mx[2]);
    }
    if (r) VLOG("frame generation: dump of game frame %llu failed (%d)", (unsigned long long)count, r); else VLOG("%s", line);
    if (fe) vk.vkDestroyFence(V.dev, fe, NULL);
    if (buf) vk.vkDestroyBuffer(V.dev, buf, NULL);
    if (mem) vk.vkFreeMemory(V.dev, mem, NULL);
}

// Active LSFG configuration key & tag (present thread only) so adaptive/guard/present
// telemetry never mixes x2, x3, x4, target-rate or flow/quality changes.
static uint32_t g_fg_cfg_key;
static char g_fg_cfg_tag[24] = "off";

static uint32_t fg_cfg_make(int on, int mult, int target, int flow, int quality, char *tag, size_t n) {
    if (!on) {
        if (tag && n) snprintf(tag, n, "off");
        return 0;
    }
    int f = flow < 0 ? 0 : flow > 100 ? 100 : flow;
    char q = quality ? 'q' : 'p';
    if (target > 0) {
        int t = target > 1023 ? 1023 : target;
        if (tag && n) snprintf(tag, n, "t%d/f%d%c", t, f, q);
        return 0x80000000u | ((uint32_t)t << 14) | ((uint32_t)f << 6) | (quality ? 1u : 0u);
    }
    int m = mult < 2 ? 2 : mult > 4 ? 4 : mult;
    if (tag && n) snprintf(tag, n, "x%d/f%d%c", m, f, q);
    return 0x80000000u | ((uint32_t)m << 24) | ((uint32_t)f << 6) | (quality ? 1u : 0u);
}

static void fg_cfg_sync(int on, int mult, int target, int flow, int quality) {
    char tag[24];
    uint32_t key = fg_cfg_make(on, mult, target, flow, quality, tag, sizeof tag);
    if (key == g_fg_cfg_key) return;
    if (g_fg_cfg_key && F.adapt.n_eval > 0 &&
        (F.adapt.n_skip_deadline || F.adapt.n_skip_qlock || F.adapt.n_skip_fps)) {
        VLOG("frame generation adaptive: skipped %llu/%llu frames (deadline %llu, qlock %llu, low_fps %llu; qlock_ema=%.2f ms; mode=%s flush; DM_LSFG_ADAPTIVE=0 off)",
             (unsigned long long)(F.adapt.n_skip_deadline + F.adapt.n_skip_qlock + F.adapt.n_skip_fps),
             (unsigned long long)F.adapt.n_eval,
             (unsigned long long)F.adapt.n_skip_deadline, (unsigned long long)F.adapt.n_skip_qlock,
             (unsigned long long)F.adapt.n_skip_fps, vka_qlock_ema_ms(), g_fg_cfg_tag);
    }
    lsfg_adaptive_reset(&F.adapt);
    F.guard = (astra_guard){0};
    g_fg_cfg_key = key;
    memcpy(g_fg_cfg_tag, tag, sizeof g_fg_cfg_tag);
}

uint32_t vka_fg_cfg_info(char *tag, size_t n) {
    if (tag && n) snprintf(tag, n, "%s", g_fg_cfg_tag);
    return g_fg_cfg_key;
}

int vka_fg_frame(uint64_t serial, const int *crop, double period, uint64_t fence, int format, vka_img **gen, double *hold, double *out_period, double game_t, int *real_only) {
    settings_init();
    *hold = 0; *out_period = 0; *real_only = 0;
    // After a GPU hang (vka_dev.c) nothing more goes to the queue, as in the present: the fence of a submission behind the hang is never signalled, and the wait for it
    // below had no end (the present thread never came back, and the host's exit after the hang ran into its time limit)
    if (vka_hung()) return 0;
    int on = atomic_load(&g_on) > 0, mult = atomic_load(&g_mult), target = atomic_load(&g_target), flow = atomic_load(&g_flow);
    if (!on) {
        fg_cfg_sync(0, 0, 0, 0, 0);
        bg_cancel_or_discard();
        if (F.chain) { teardown(); VLOG("frame generation off"); }
        if (F.state >= 0) { atomic_store(&g_state, 0); reason("%s", "off"); }
        vka_fps_fg(F.state < 0 ? -1 : 0, 1);
        return 0;
    }
    int native = vka_astra_native();
    if (native && (!duet_now.pipe || mult != 2 || target || flow != 50 || !vka_duet_enabled())) {
        duet_retire_paused();
        if (!duet_now.pipe) duet_stats(duet_now, 0, 0, 1);
        F.duet_last = (vka_duet){0}; F.duet_ticket = 0;
        F.hist_stale = 1; F.warm_streak = 0;
        *real_only = 1;
        if (atomic_exchange(&g_state, 2) != 2) reason("%s", "Native FG waiting for P26 DUET x2 Performance 50%");
        vka_fps_fg(2, 1);
        return 0;
    }
    if (!load()) { vka_fps_fg(-1, 1); return 0; }
    // The game's frame period is never shorter than the host's frame limit allows (hle_fpslock.c): a game that asks for interval 1 (16.7 ms) but is held to 30 fps has two
    // refreshes of a 60 Hz panel a frame, room for one generated frame, and its output rate is 60, not 120. Donkey Kong Bananza's presents ride the host's tick
    // (DM_PRESENT_INTERVAL=display, 8.3 ms at 120 Hz) whatever its limit
    int nxhost_fps_limit_get(void) __attribute__((weak)), nxhost_fps_decoupled(void) __attribute__((weak));
    { int lim = &nxhost_fps_limit_get ? nxhost_fps_limit_get() : 0; if (lim > 0 && period < 1.0 / lim) period = 1.0 / lim; }
    // The window's frame rate: a shorter output period at once, a longer one only after it held for 2 s. DKB switches its own present interval between 1 and 2 (60 and
    // 30 fps) many times a minute, and each switch would change the panel's mode (120 <-> 60 Hz); the generated frames are paced by hold, not by the panel's rate
    double want = target > 0 ? 1.0 / target : period / (mult < 2 ? 2 : mult > 4 ? 4 : mult), tnow = mono_s();
    if (F.out_period <= 0 || want < F.out_period - 1e-4) { F.out_period = want; F.longer_since = 0; }
    else if (want > F.out_period + 1e-4) { if (!F.longer_since) F.longer_since = tnow; else if (tnow - F.longer_since >= 2.0) { F.out_period = want; F.longer_since = 0; } }
    else F.longer_since = 0;
    *out_period = F.out_period;
    vka_img *im = vka_tex_acquire(serial);
    if (!im) return 0;
    vka_fgui_note_present(serial);   // DM_FG_UI_T2T_LOG
    int cx = 0, cy = 0, cw = (int)im->w, ch = (int)im->h;
    if (crop && crop[2] > 0 && crop[3] > 0) { cx = crop[0]; cy = crop[1]; cw = crop[2]; ch = crop[3]; }
    VkFormatProperties fp = {0}; vk.vkGetPhysicalDeviceFormatProperties(V.pd, im->f.vk, &fp);
    if (!im->inited || im->aspect != VK_IMAGE_ASPECT_COLOR_BIT || im->f.kind || im->samples != 1 || !(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) || cw <= 0 || ch <= 0) {
        VRED_ONCE("frame generation: window texture serial %llu (format %#x) cannot be copied into the chain: not generating", (unsigned long long)im->serial, im->d.format);
        vka_tex_drop(im); F.warm_streak = 0; atomic_store(&g_state, 2); vka_fps_fg(2, 1); return 0;
    }
    // A window texture over an image of another format: copied bit for bit (both 32-bit formats, one sample) into the RGBA8 input (lsfg_chain.c LSFG_FORMAT), so the chain reads it in its own format.
    // Any other format has no such copy into the input: no frame generated
    VkFormat wv = own_fmt(im, format);
    if (wv && (wv != VK_FORMAT_R8G8B8A8_UNORM || !(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_TRANSFER_SRC_BIT) || !(im->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))) {
        VRED_ONCE("frame generation: window texture serial %llu (NVN format %#x, VkFormat %d) shares an image of VkFormat %d (owner serial %llu) and cannot be copied into the chain in its own format: not generating",
                  (unsigned long long)serial, format, wv, im->f.vk, (unsigned long long)im->serial);
        vka_tex_drop(im); F.warm_streak = 0; atomic_store(&g_state, 2); vka_fps_fg(2, 1); return 0;
    }
    if (wv) { static int told; if (!told++) VLOG("frame generation: window texture serial %llu (NVN format %#x, VkFormat %d) shares an image of VkFormat %d (owner serial %llu): copied in its own format",
                                                (unsigned long long)serial, format, wv, im->f.vk, (unsigned long long)im->serial); }
    VkExtent2D e = {(uint32_t)cw, (uint32_t)ch};
    // The chain no larger than the picture on screen (DM_LSFG_FIT=0: the crop's size as before, live). A picture shown smaller than its crop (a 3840x2160 window texture
    // on a 1920x1080 panel, a Picture size under 100 %) is scaled down by the present anyway: the frame goes into the chain at the size it is shown at (a linear blit,
    // as the present's own), the chain's passes and the generated frames have that size, and the present shows them 1:1. Only when both sides are smaller, the format
    // filters linearly, and the frame is blitted (a window texture copied in its own format, wv, cannot be scaled)
    int fit = 0;
    if (!wv && (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) && VKA_ENV("DM_LSFG_FIT", 1)) {
        int pw = 0, ph = 0; vka_present_picture_size(cw, ch, &pw, &ph);
        if (pw >= 64 && ph >= 64 && pw < cw && ph < ch) { e = (VkExtent2D){(uint32_t)pw, (uint32_t)ph}; fit = 1; }
    }
    // Room for the generated frames the settings can ask for (each has working images of its own, lsfg_chain.c): the multiplier's, or all with a target rate. A larger
    // multiplier makes the chain again; a smaller one keeps it until it is made again for another reason
    size_t gens = target > 0 ? LSFG_MAX_GENERATIONS : (size_t)((mult < 2 ? 2 : mult > 4 ? 4 : mult) - 1);
    // The shader set: quality when asked for and the DLL has it (else performance, said once in the log and in the status)
    int quality = atomic_load(&g_quality) && F.mods.quality;
    if (atomic_load(&g_quality) && !F.mods.quality) VRED_ONCE("frame generation: quality asked for, but this Lossless.dll has no quality shader set: performance");
    // Autoflow (DM_LSFG_AUTOFLOW=<% of the game's frame interval>, live, default 25; 0 = off): the flow resolution the user picked is the most it uses. While frame
    // generation's measured GPU time (DM_LSFG_GPUTIME; the average of the frames that generated, at this chain's flow) takes more than that share of the game's frame
    // interval for 2 s, the flow drops a step of 25 points (not under 25 %); while a step up would keep it under 0.8 of the share (the time taken to grow with the flow's
    // area) for 10 s, it rises a step, never above the user's. Each step makes the chain again (its pipelines are kept). The pacer only drops generated frames when the
    // game slows; this lowers their cost first
    {
        int user = flow > 0 ? flow : 100, budget = VKA_ENV("DM_LSFG_AUTOFLOW", 25);
        if (budget <= 0 || !F.auto_flow || F.auto_flow > user || F.af_user != user) { F.auto_flow = user; F.af_user = user; F.af_dir = 0; }
        else if (F.fg_ms > 0 && tnow - F.fg_at < 1.0 && F.pacer.smoothed_interval > 0) {
            double share = F.fg_ms / (F.pacer.smoothed_interval * 1e3) * 100.0, up = F.auto_flow + 25 > user ? user : F.auto_flow + 25;
            int lo = F.auto_flow - 25 < 25 ? 25 : F.auto_flow - 25, hi = (int)up;
            int dir = share > budget && lo < F.auto_flow ? -1 : hi > F.auto_flow && share * (up / F.auto_flow) * (up / F.auto_flow) < budget * 0.8 ? 1 : 0;
            if (dir != F.af_dir) { F.af_dir = dir; F.af_since = tnow; }
            else if (dir && tnow - F.af_since >= (dir < 0 ? 2.0 : 10.0)) {
                int nf = dir < 0 ? lo : hi;
                VLOG("frame generation: flow %d%% -> %d%% (autoflow: GPU %.2f ms a game frame, %.0f%% of the %.1f ms game frame interval, DM_LSFG_AUTOFLOW=%d%%; the setting is %d%%)",
                     F.auto_flow, nf, F.fg_ms, share, F.pacer.smoothed_interval * 1e3, budget, user);
                F.auto_flow = nf; F.af_dir = 0; F.fg_ms = 0;
            }
        } else F.af_dir = 0;
        flow = F.auto_flow;
    }
    fg_cfg_sync(1, mult, target, flow, quality);
    if (!F.chain || F.ext.width != e.width || F.ext.height != e.height || F.flow != flow || F.gens < gens || F.quality != quality) {
        int br = rebuild_async(e, flow, gens, quality);
        if (br < 0) { vka_tex_drop(im); unavailable("%s", "the frame generation chain could not be made (see the [RED] lines)"); vka_fps_fg(-1, 1); return 0; }
        if (br == 0) {
            vka_tex_drop(im);
            if (atomic_exchange(&g_state, 2) != 2) reason("%s", "on, preparing shaders in background");
            vka_fps_fg(2, 1);
            return 0;
        }
    }
    F.pacer.decoupled = &nxhost_fps_decoupled && nxhost_fps_decoupled();   // the game's speed follows its measured rate (hle_fpslock.c sead_rate), not only held by the limiter
    F.pacer.min_base = (float)VKA_ENV("DM_LSFG_MIN_FPS", 30);   // its floor (live)
    // The game frame's interval from the game's side (DM_LSFG_PACE_GAME, live, on): measured here, on the present thread, a present backlog lengthened it, the holds with
    // it, and the backlog kept itself up (Orbitals at 20 fps: the latency grew from 70 to 160 ms and the game fell from 19 to 15 fps within a minute)
    lsfg_plan plan = lsfg_pacer_plan(&F.pacer, F.gens, mult, target, game_t > 0 && VKA_ENV("DM_LSFG_PACE_GAME", 1) ? game_t : mono_s());
    uint64_t count = F.count;
    // Publish the actual generation count and advance history only on a successful submit.
    F.pacer.issued = 0;
    int duet_gap = !duet_contiguous(F.duet_last, F.duet_ticket, duet_now, g_cur_ticket);
    if (duet_gap) { F.hist_stale = 1; F.warm_streak = 0; }
    int warm = !duet_gap && plan.warm && count + 1 >= 2;
    uint32_t warm_streak = warm ? F.warm_streak + 1 : 0;
    // After an adaptive pause or failed submit, require HIST=3 fresh consecutive frames so
    // lsfg_chain's beta pass never reads a stale alpha.out[count-2] slot from before the pause.
    // Native resolve never reads LSFG beta. Keep the normal two-pair
    // warm-up even after a break, preserving all ticket and cut checks.
    uint32_t need_warm = !native && F.hist_stale ? 3u : 2u;
    size_t ng = warm_streak >= need_warm ? plan.generations : 0;
    if (ng > F.gens) ng = F.gens;
    probe_poll();   // (the still-picture check: the submissions done since)
    int still = ng && F.still >= 2 && F.probe_buf && VKA_ENV("DM_LSFG_STILL", 1);
    if (still) { ng = 0; F.still_frames++; }
    // The panel shows one image a refresh (FIFO): more images per game frame than refreshes in the game's period hold the present thread, and the game behind it, to a
    // fraction of its rate. The window asks for the output rate (out_period above), but the system may keep the panel lower: on the Honor phone (LTPO) it sometimes stayed at
    // 60 Hz with the request for 120, and x2 held Donkey Kong Bananza's 60 fps menus at 30 fps (its level was reached 18 s later, int-792f6e4d t1). Generated frames only
    // as many as the refreshes in the game's own period leave room for (its requested period, not the measured interval, which a throttled game would lengthen)
    // DM_VK_FG_REFRESH_CAP=0: no cap (a driver whose display timing reports a refresh the panel does not run at)
    uint64_t rns = VKA_ENV("DM_VK_FG_REFRESH_CAP", 1) ? vka_refresh_ns() : 0; int capped = 0;
    if (ng && rns && period > 0) {
        // The game's frame period: the present's (at least the frame limit's, above), or the measured one when longer. With DM_PRESENT_INTERVAL=display (Donkey Kong
        // Bananza's uncapped mode) every present declares the host's tick (8.3 ms at 120 Hz) whatever the game's own rate, which left no refresh for a generated frame and
        // generation never started; held at 60 on a 120 Hz panel its measured interval came out at 15.3-15.5 ms (1.85 refreshes, under the 1.9 below), where the limit's
        // 16.7 ms leaves room for the one generated frame that fits
        double gp = F.pacer.smoothed_interval > period ? F.pacer.smoothed_interval : period;
        double n = gp * 1e9 / (double)rns;   // refreshes in a game frame (60 fps on 120.46 Hz: 2.01; on 60.00 Hz: 1.00)
        size_t fit = n < 1.9 ? 0 : (size_t)(n + 0.1) - 1;
        // The verdict held (DM_LSFG_CAP_HOLD=<ms>, live, default 3000; 0 = none): a new one is taken after it held for that long, a third of it when it is lower. Generating
        // slows a game whose speed follows its rate, which lengthens its interval and lets it fit, and not generating speeds it up again: Donkey Kong Bananza at 4x on
        // the Thor's 60 Hz panel (Turnip, 2026-11-19) ran 20-25 fps generating and 37 without, and the verdict flipped with the game's 30.3-31.7 ms intervals
        double hold_s = VKA_ENV("DM_LSFG_CAP_HOLD", 3000) / 1000.0;
        if (!F.fit_set || hold_s <= 0) { F.fit_set = 1; F.fit_held = F.fit_pending = fit; F.fit_since = 0; }
        else if (fit == F.fit_held) { F.fit_pending = fit; F.fit_since = 0; }
        else if (fit != F.fit_pending || !F.fit_since) { F.fit_pending = fit; F.fit_since = tnow; }
        else if (tnow - F.fit_since >= (fit < F.fit_held ? hold_s / 3 : hold_s)) { F.fit_held = fit; F.fit_since = 0; }
        fit = F.fit_held;
        if (ng > fit) { ng = fit; capped = 1; }
    }
    // Adaptive deadline & backpressure guard (CAND94, DM_LSFG_ADAPTIVE=1, live):
    // Protects real game FPS and frame pacing in fixed x2..x4 and target modes by skipping interpolation
    // when the frame already missed its present deadline, when V.qmu lock contention is elevated, or
    // when base FPS collapses below min_fps, always preserving the real game frame cleanly.
    int adapt_skip = LSFG_ADAPT_ALLOW;
    int adaptive = VKA_ENV("DM_LSFG_ADAPTIVE", 1);
    int guard_on = adaptive && duet_now.pipe && mult == 2 && target == 0 &&
                   VKA_ENV("DM_VK_ASTRA_FG_GUARD", 1) == 1;
    double deadline_ms = VKA_ENVF("DM_LSFG_DEADLINE_MS", 24.0);
    double guard_min_fps = VKA_ENVF("DM_VK_ASTRA_FG_GUARD_FPS", 21.0);
    double ql_ms_now = vka_qlock_ema_ms();
    int prefer_real = guard_real(&F.guard, guard_on, game_t, tnow, deadline_ms, guard_min_fps, ql_ms_now, g_fg_cfg_tag);
    // A paused frame must pass admission even while the history is too cold to interpolate.
    if ((prefer_real || plan.generations || F.adapt.qlock_paused || F.adapt.fps_paused) && adaptive) {
        lsfg_adaptive_cfg ac = lsfg_adaptive_cfg_default();
        ac.deadline_ms = deadline_ms;
        ac.qlock_hi_ms = VKA_ENVF("DM_LSFG_QLOCK_MAX_MS", ac.qlock_hi_ms);
        ac.qlock_lo_ms = ac.qlock_hi_ms * 0.53;
        ac.min_fps = VKA_ENVF("DM_LSFG_ADAPTIVE_MIN_FPS", ac.min_fps);
        ac.resume_fps = ac.min_fps > 0.0 ? ac.min_fps + 2.0 : 0.0;
        double lag_ms = (ng && game_t > 0.0 && tnow > game_t) ? (tnow - game_t) * 1000.0 : 0.0;
        double ql_ms = ql_ms_now;
        double bfps = F.pacer.smoothed_interval > 0 ? 1.0 / (double)F.pacer.smoothed_interval : 0.0;
        adapt_skip = lsfg_adaptive_eval(&F.adapt, &ac, tnow, lag_ms, ql_ms, bfps, target == 0);
        if (adapt_skip != LSFG_ADAPT_ALLOW) ng = 0;
        if ((F.adapt.n_eval % 600) == 0 && (F.adapt.n_skip_deadline || F.adapt.n_skip_qlock || F.adapt.n_skip_fps)) {
            VLOG("frame generation adaptive: skipped %llu/%llu frames (deadline %llu, qlock %llu, low_fps %llu; qlock_ema=%.2f ms; mode=%s; DM_LSFG_ADAPTIVE=0 off)",
                 (unsigned long long)(F.adapt.n_skip_deadline + F.adapt.n_skip_qlock + F.adapt.n_skip_fps),
                 (unsigned long long)F.adapt.n_eval,
                 (unsigned long long)F.adapt.n_skip_deadline, (unsigned long long)F.adapt.n_skip_qlock,
                 (unsigned long long)F.adapt.n_skip_fps, ql_ms, g_fg_cfg_tag);
        }
        // Under sustained queue-lock backpressure or base-FPS floor pause, bypass LSFG GPU submission
        // completely (0 V.qmu submits, 0 GPU compute) so real game frames run at full unloaded speed.
        if (prefer_real || adapt_skip == LSFG_ADAPT_QLOCK || adapt_skip == LSFG_ADAPT_LOW_FPS) {
            // Preserve refresh selection but use the normal real-frame copy path.
            *real_only = guard_on;
            duet_retire_paused();
            vka_tex_drop(im);
            F.warm_streak = 0;
            F.hist_stale = 1;
            if (atomic_exchange(&g_state, 2) != 2)
                reason("%s", prefer_real ? "on, paused (real frame priority)" : adapt_skip == LSFG_ADAPT_QLOCK ? "on, paused (queue backpressure)" : "on, paused (base FPS floor)");
            vka_fps_fg(2, 1);
            return 0;
        }
    }

    unsigned k = F.fi % NFG;
    if (!F.fr[k].cb) {
        if (!F.pool) { VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = V.qf}; vk.vkCreateCommandPool(V.dev, &pi, NULL, &F.pool); }
        VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = F.pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
        VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT};
        vk.vkAllocateCommandBuffers(V.dev, &ai, &F.fr[k].cb); vk.vkCreateFence(V.dev, &fi, NULL, &F.fr[k].fence);
    }
    // R3. A failed wait cannot retire a slot, with or without a DUET pin.
    if (F.fr[k].submitted) {
        VkResult w = VK_TIMEOUT;
        while (!vka_hung() && (w = vk.vkWaitForFences(V.dev, 1, &F.fr[k].fence, VK_TRUE, 100000000ull)) == VK_TIMEOUT) {}
        if (w != VK_SUCCESS) {
            if (F.fr[k].duet_pin) atomic_store(&duet_blocked, 1);
            if (w == VK_ERROR_DEVICE_LOST) vka_device_lost("R3 frame generation fence wait");
            else if (w != VK_TIMEOUT) VRED_ONCE("R3 frame generation fence wait failed (%d)", w);
            F.hist_stale = 1;
            vka_tex_drop(im);
            return 0;
        }
    }
    if (vka_hung()) { vka_tex_drop(im); return 0; }
    F.fr[k].submitted = 0;
    if (F.fr[k].fence_unsignaled || !F.fr[k].fence) {
        // Prior submit on this slot failed after reset: replace fence before recording a new submit.
        if (F.fr[k].fence) vk.vkDestroyFence(V.dev, F.fr[k].fence, NULL);
        F.fr[k].fence = VK_NULL_HANDLE;
        VkFenceCreateInfo nfi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (vk.vkCreateFence(V.dev, &nfi, NULL, &F.fr[k].fence)) { vka_tex_drop(im); return 0; }
        F.fr[k].fence_unsignaled = 0;
    }
    F.fi++;  // only advance after wait and fence recovery succeeded
    // Arm Present-First Handoff (odd seq = ticket*2-1) ONLY after our slot fence is ready, so vk-replay
    // never parks a deferred FSR4 wait ahead of this frame's LSFG compute submission.
    uint64_t ht = g_cur_ticket ? g_cur_ticket * 2ull - 1ull : 0;
    if (ht) vka_present_handoff_arm(ht);
    gputime_take(k); probe_poll();
    vka_fgui_post_done(k);   // the slot's cut decision (DM_FG_CUT_LOG)
    vka_duet_drop(F.fr[k].duet_pin); F.fr[k].duet_pin = 0;
    if (F.fr[k].held) { vka_tex_drop(F.fr[k].held); F.fr[k].held = NULL; }
    vk.vkResetFences(V.dev, 1, &F.fr[k].fence);
    VkCommandBuffer cb = F.fr[k].cb; vk.vkResetCommandBuffer(cb, 0);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vk.vkBeginCommandBuffer(cb, &bi);
    // DM_LSFG_SCHED=0 (live): the generated frames one after another with a barrier before every pass (Eden's order) instead of the wavefront (lsfg_chain.c), for A/B
    int in_order = !VKA_ENV("DM_LSFG_SCHED", 1), timed = ng && VKA_ENV("DM_LSFG_GPUTIME", 1) && gputime_ok();
    if (timed) T.reset(cb, T.qp, 2 * k, 2);
    vka_barrier(cb);   // the replay's writes to the window texture, and the presents still reading the outputs (earlier submissions)
    if (timed) T.write(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, T.qp, 2 * k);
    // DM_FG_UI=layer: the chain reads this frame's picture without UI (vka_fgui.c), when its frame has one of the chain's size
    vka_fgui_frame u = {0};
    int ugot = 0, paired = 0;
    uint64_t pin = 0;
    if (duet_now.pipe) {
        // Only the K2 source's vectors can warp this 3D picture. The UI
        // remains in the real window as on the stock PRAGMATA LSFG path.
        paired = duet_now.serial == serial && e.width == duet_now.size.ow && e.height == duet_now.size.oh &&
                 vka_fgui_cut() && !vka_fgui_layer() && vka_duet_pin(duet_now, &u);
        u.duet = 1;
        if (paired) {
            pin = duet_now.mv;
            if (!ng) { vka_duet_drop(pin); pin = 0; }
        } else {
            ng = 0; warm_streak = 0; F.hist_stale = 1;
        }
    } else ugot = vka_fgui_take(serial, &u);
    VkImage in_c = lsfg_chain_input(F.chain, count);   // the input this frame is copied into
    int use_pre = ugot && u.has_ui && vka_fgui_layer() && u.w == e.width && u.h == e.height && !cx && !cy, cutg = vka_fgui_cut();
    if (use_pre) {
        VkImageCopy c = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {(uint32_t)cw, (uint32_t)ch, 1}};
        vk.vkCmdCopyImage(cb, u.pre, VK_IMAGE_LAYOUT_GENERAL, in_c, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    } else if (wv) {   // the same rectangle as the blit (1:1, no flip), without the read in the image's format
        VkImageCopy c = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {cx, cy, 0}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {(uint32_t)cw, (uint32_t)ch, 1}};
        vk.vkCmdCopyImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, in_c, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    } else {
        VkImageBlit b = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{cx, cy, 0}, {cx + cw, cy + ch, 1}}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {(int32_t)e.width, (int32_t)e.height, 1}}};
        vk.vkCmdBlitImage(cb, im->img, VK_IMAGE_LAYOUT_GENERAL, in_c, VK_IMAGE_LAYOUT_GENERAL, 1, &b, fit ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
    }
    int pa = (int)((count + 1) & 1), pc_ = (int)(count & 1), force = count >= 1 && F.in_pre[pa] != use_pre, dch = count >= 1 && F.in_mv[pa] != u.has_mv;
    if (!native && warm) lsfg_chain_shared(F.chain, cb, count);
    if (!native && ng) lsfg_chain_generate(F.chain, cb, count, ng, in_order);
    if (timed && !native) T.write(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, T.qp, 2 * k + 1);
    F.fr[k].timed = timed; F.fr[k].serial = in_order; F.fr[k].ng = ng; F.fr[k].flow = F.flow; F.fr[k].cgen = F.cgen;
    vka_barrier(cb);   // the outputs for the presents after this
    // C's UI layer over the generated frames, and frame C again across a scene cut (DM_FG_CUT=repeat) or a change between pre-UI and post-UI input. Off: nothing recorded
    if (ng && (use_pre || cutg || force || duet_now.pipe)) {
        int guarded = vka_fgui_post(cb, k, lsfg_chain_input(F.chain, count + 1), lsfg_chain_input(F.chain, count), F.out_view, ng, e.width, e.height, &u, use_pre, force, dch, count);
        if (duet_now.pipe && !guarded) {
            ng = 0;
            if (!atomic_exchange(&duet_blocked, 1)) VLOG("ASTRA DUET: unavailable cut guard, reverting");
        }
    }
    if (timed && native) T.write(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, T.qp, 2 * k + 1);
    if (warm && F.probe_buf) {   // the still-picture check's probe, behind the barrier above (the shared passes wrote it)
        VkExtent2D pe; VkImage pimg = lsfg_chain_probe(F.chain, &pe);
        VkBufferImageCopy pc = {(VkDeviceSize)k * F.probe_stride, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {pe.width, pe.height, 1}};
        vk.vkCmdCopyImageToBuffer(cb, pimg, VK_IMAGE_LAYOUT_GENERAL, F.probe_buf, 1, &pc);
        VkMemoryBarrier hb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
        vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, NULL, 0, NULL);
        F.fr[k].probed = 1; F.fr[k].probe_count = count;
    }
    vk.vkEndCommandBuffer(cb);
    VkPipelineStageFlags st = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkTimelineSemaphoreSubmitInfo ti = {VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, .waitSemaphoreValueCount = 1, .pWaitSemaphoreValues = &fence};
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &ti, .waitSemaphoreCount = fence ? 1 : 0, .pWaitSemaphores = &V.tl, .pWaitDstStageMask = &st,
                       .commandBufferCount = 1, .pCommandBuffers = &cb};
    // The game frame done on the GPU before the submission, as vka_present.c present_one does before its copy (DM_VK_PRESENT_PREWAIT): a submission that waits for a
    // timeline value still pending is held in the driver (Turnip on KGSL emulates timeline semaphores), and the generated frames' copies and presents queued behind it
    // were shown by Android before the copies were done. On the AYN Thor's rotated main screen (Turnip, 60 Hz) the part of the swapchain image not yet written showed as
    // a dark vertical bar that moved from frame to frame; the frames themselves (DM_LSFG_DUMP) and a screen recording (composed later) were clean. Only a value already
    // handed to the queue is waited for (a later one is never waited for: the submission below would wait for a batch queued behind it), and never past a hang
    if (fence && !vka_hung() && VKA_ENV("DM_VK_PRESENT_PREWAIT", 1)) {
        VkResult vka_tl_wait(VkSemaphore s, uint64_t v, uint64_t timeout_ns);
        if (fence <= __atomic_load_n(&V.tl_queued, __ATOMIC_ACQUIRE)) vka_tl_wait(V.tl, fence, vka_hang_ns());
    }
    // Drain any pending host-signaled FSR4 timeline wait BEFORE taking V.qmu on Turnip so LSFG compute is never
    // parked behind the next frame's deferred FSR4 submission.
    {
        uint64_t gw_ns = (uint64_t)(VKA_ENVF("DM_VK_PRESENT_GATE_WAIT", V.driver_id == VK_DRIVER_ID_MESA_TURNIP ? 30.0 : 0.0) * 1e6);
        uint64_t fw_ns = gw_ns ? (gw_ns > 200000000ull ? gw_ns : 200000000ull) : 0;
        uint64_t fw_t0 = now_ns();
        for (;;) {
            pthread_mutex_lock(&V.qmu);
            int fw_left = vka_hung() ? 0 : vka_fsr4_sync_pending();
            uint64_t el = now_ns() - fw_t0;
            if (!fw_left || !fw_ns || el >= fw_ns) break;
            pthread_mutex_unlock(&V.qmu);
            vka_fsr4_sync_drain(fw_ns - el);
        }
    }
    if (fence > V.tl_queued) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VRED("frame generation waited for fence %llu, %llu is the last handed to the queue: waits for that", (unsigned long long)fence, (unsigned long long)V.tl_queued); fence = V.tl_queued; }
    VkResult r = vka_hung() ? VK_ERROR_DEVICE_LOST : vk.vkQueueSubmit(V.q, 1, &si, F.fr[k].fence); pthread_mutex_unlock(&V.qmu);
    if (ht) vka_present_handoff_done(ht);
    if (!r) {
        F.fr[k].duet_pin = pin;
        F.duet_last = duet_now; F.duet_ticket = g_cur_ticket;
        duet_stats(duet_now, paired, ng != 0, duet_gap);
        if (native) {
            static unsigned submitted, resolved;
            submitted++;
            if (ng && (++resolved == 1 || !(resolved % 300)))
                VLOG("ASTRA native FG: submitted=%u resolves=%u (includes cut repeats) %ux%u -> %ux%u",
                     submitted, resolved, u.mw, u.mh, e.width, e.height);
        }
        F.count++;
        F.warm_streak = warm_streak;
        if (warm_streak >= 3u) F.hist_stale = 0;
        F.in_pre[pc_] = use_pre;
        F.in_mv[pc_] = u.has_mv;
        F.pacer.issued = ng;
        F.fr[k].submitted = 1;
        F.fr[k].fence_unsignaled = 0;
        F.fr[k].held = im;   // the window texture stays alive until this submission is done
    } else {
        vka_duet_drop(pin);
        // Submit failed: never simulate completion or wait on an unsubmitted fence; drop im immediately.
        F.fr[k].submitted = 0;
        F.fr[k].fence_unsignaled = 1;
        vka_tex_drop(im);
        static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("frame generation submission %d", r);
        ng = 0; F.fr[k].timed = 0; F.fr[k].probed = 0; F.warm_streak = 0; F.hist_stale = 1;
    }
    { static int last, left; int d = VKA_ENV("DM_LSFG_DUMP", 0);   // (see fg_dump)
      if (d != last) { last = d; left = d > 0 ? d : 0; }
      if (left > 0 && ng) { left--; fg_dump(k, count, ng); } }
    for (size_t g = 0; g < ng; g++) gen[g] = F.out[g];
    double interval = F.pacer.smoothed_interval > 0 ? F.pacer.smoothed_interval : period;
    if (interval < period) interval = period;
    if (ng) *hold = interval / (double)(ng + 1);
    // A hold within 0.15 refresh of a whole number of refreshes is that number: the measured interval runs a little long (34 ms at a 30 fps frame step), and a hold of 17 ms on a
    // 16.7 ms panel let each image's desired time (vka_present.c, the previous one's plus the hold) drift across a refresh every few dozen frames, two images in one refresh
    if (ng && rns) { double r = *hold * 1e9 / (double)rns, w = floor(r + 0.5); if (w >= 1 && fabs(r - w) <= 0.15) *hold = w * (double)rns / 1e9; }
    int st2 = ng ? 1 : 2;
    static int was_capped, was_still;
    // Why nothing is generated, in the status the launcher shows ("waiting for a steady frame rate" covered every case before, also a game held under its floor for good)
    char idle[160] = "on, waiting for a steady frame rate";
    float base = F.pacer.smoothed_interval > 0 ? 1.0f / F.pacer.smoothed_interval : 0;
    if (st2 == 2 && target > 0 && plan.warm && base > 0) {
        if (F.pacer.decoupled && base < lsfg_pacer_floor(&F.pacer))
            snprintf(idle, sizeof idle, "on, the game runs at %.0f fps, under the %.0f fps it is held to (DM_LSFG_MIN_FPS): generating would slow it", base, lsfg_pacer_floor(&F.pacer));
        else if (base >= target * 0.95f) snprintf(idle, sizeof idle, "on, the game itself reaches the %d fps target", target);
    }
    static char last_idle[160];
    int idle_changed = st2 == 2 && strcmp(idle, last_idle);
    if (atomic_exchange(&g_state, st2) != st2 || (st2 == 2 && (capped != was_capped || still != was_still || idle_changed))) {
        snprintf(last_idle, sizeof last_idle, "%s", idle);
        char why[96]; snprintf(why, sizeof why, "on, the display runs at %.0f Hz: no refresh left for a generated frame", rns ? 1e9 / (double)rns : 0.0);
        const char *adapt_why = adapt_skip == LSFG_ADAPT_DEADLINE ? "on, preserving real frame (present deadline)"
                              : adapt_skip == LSFG_ADAPT_QLOCK    ? "on, preserving real frame (queue backpressure)"
                              : adapt_skip == LSFG_ADAPT_LOW_FPS  ? "on, preserving real frame (base FPS floor)" : NULL;
        reason("%s", st2 == 1 ? (native ? "Native FG x2" : "generating") : adapt_why ? adapt_why : still ? "on, the picture is still: nothing to generate" : capped ? why : idle);
        { static double last; if (st2 == 2 && still && tnow - last >= 10.0) { last = tnow; VLOG("frame generation: the picture is still (%u identical game frames): not generating until it changes (at most a line in 10 s)", F.still + 1); } }
        static int ncap; if (st2 == 2 && capped && ncap++ < 4) VLOG("frame generation: not generating, %s (game frame period %.1f ms, measured %.1f ms)", why + 4, period * 1e3, F.pacer.smoothed_interval * 1e3);
        static int logged; if (st2 == 1 && !logged) { logged = 1; VLOG("frame generation: first %zu generated frame(s), game frame interval %.1f ms", ng, interval * 1e3); }
    }
    was_capped = st2 == 2 && capped; was_still = st2 == 2 && still;
    vka_fps_fg(st2, (int)ng + 1);
    return (int)ng;
}
#endif
#endif
