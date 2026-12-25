// Startup render sizes for the PRAGMATA DLSS profile validated with FSR4 NPU graphs (864p and native 720p).
#ifndef DLSS_SCALE_H
#define DLSS_SCALE_H
#include <stdint.h>
#include <string.h>
#include "astra_drs.h"

enum {
    DLSS_SCALE_OUT_W = 1536, DLSS_SCALE_OUT_H = 864,
    DLSS_SCALE_BASE_W = 768, DLSS_SCALE_BASE_H = 432,
    DLSS_SCALE_720_OUT_W = 1280, DLSS_SCALE_720_OUT_H = 720,
    DLSS_SCALE_720_BASE_W = 640, DLSS_SCALE_720_BASE_H = 360,
};

static inline int dlss_scale_is_864_out(uint32_t ow, uint32_t oh) {
    return ow == DLSS_SCALE_OUT_W && oh == DLSS_SCALE_OUT_H;
}

static inline int dlss_scale_is_720_out(uint32_t ow, uint32_t oh) {
    return ow == DLSS_SCALE_720_OUT_W && oh == DLSS_SCALE_720_OUT_H;
}

static inline int dlss_scale_fsr4_out_allowed(uint32_t ow, uint32_t oh) {
    return dlss_scale_is_864_out(ow, oh) || dlss_scale_is_720_out(ow, oh);
}

static inline int dlss_scale_fsr4_is_native_1to1(uint32_t graph_uw, uint32_t graph_uh, uint32_t ow, uint32_t oh) {
    return graph_uw == ow && graph_uh == oh;
}

static inline int dlss_scale_pct(const char *value) {
    if (value && !strcmp(value, "92")) return 92;
    if (value && !strcmp(value, "83")) return 83;
    return 100;
}

#define PRG_DLSS_TITLE "0400C76024710000"
#define PRG_DLSS_BUILD "b83eeb94da35ff07d0cfa955875e8258"

// Exact 16:9; widths are multiples of 8 and heights are even.
static inline void dlss_scaled_input(int pct, int *w, int *h) {
    *w = pct == 92 ? 704 : pct == 83 ? 640 : DLSS_SCALE_BASE_W;
    *h = *w / 16 * 9;
}

static inline int dlss_scale_reduced_input(int pct, uint32_t w, uint32_t h) {
    int sw, sh;
    dlss_scaled_input(pct, &sw, &sh);
    return sw != DLSS_SCALE_BASE_W && w == (uint32_t)sw && h == (uint32_t)sh;
}

// VISION uses separate internal IDs. They cannot be selected via DM_VK_RENDER_SCALE.
// Authorize a custom input only for the output whose two engine records were verified.
// The ID is a tag above 100, distinct from legacy percentage overrides.
enum {
    VISION_720_MIN = 150, VISION_720_ULTRALIGHT = 155, VISION_720_ULTRA = 160, VISION_720_EXTREME = 170, VISION_720_TURBO = 180, VISION_720_FLUID = 190,
    VISION_720_MID = 110, VISION_720_HIGH = 120,
    VISION_864_ULTRA = 161, VISION_864_EXTREME = 171, VISION_864_TURBO = 181, VISION_864_FLUID = 191,
    VISION_864_MID = 108, VISION_864_HIGH = 125
};
static inline int vision_width(int id, uint32_t ow, uint32_t oh) {
    if (dlss_scale_is_720_out(ow, oh))
        return id == VISION_720_MIN ? 320 : id == VISION_720_ULTRALIGHT ? 352 : id == VISION_720_ULTRA ? 384 :
               id == VISION_720_EXTREME ? 448 : id == VISION_720_TURBO ? 512 :
               id == VISION_720_FLUID ? 576 : id == VISION_720_MID ? 704 : id == VISION_720_HIGH ? 768 : 0;
    if (dlss_scale_is_864_out(ow, oh))
        return id == VISION_864_ULTRA ? 384 : id == VISION_864_EXTREME ? 448 :
               id == VISION_864_TURBO ? 512 : id == VISION_864_FLUID ? 576 :
               id == VISION_864_MID ? 832 : id == VISION_864_HIGH ? 960 : 0;
    return 0;
}
static inline int vision_input(int id, uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh) {
    uint32_t w = (uint32_t)vision_width(id, ow, oh);
    return w && rw == w && rh == w / 16u * 9u;
}
// Validates (rw, rh) -> (ow, oh) for FSR4 NPU evaluation.
// - 864p (1536x864): preserves exact legacy behavior (768x432 base or applied DM_VK_RENDER_SCALE 92/83).
// - 720p native (1280x720, DM_OPMODE=1 + DM_GRAPHICS_SCALE=2): normally accepts exact native half-res
//   640x360 (prevents double scaling) and requires strict format/layout verification.
static inline int dlss_scale_fsr4_input_valid(uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh,
                                              int applied_pct, int *needs_strict_fmt) {
    if (needs_strict_fmt) *needs_strict_fmt = 0;
    if (vision_input(applied_pct, rw, rh, ow, oh)) {
        if (needs_strict_fmt) *needs_strict_fmt = 1;
        return 1;
    }
    if (dlss_scale_is_864_out(ow, oh)) {
        if (rw == DLSS_SCALE_BASE_W && rh == DLSS_SCALE_BASE_H) return 1;
        if (dlss_scale_reduced_input(applied_pct, rw, rh)) {
            if (needs_strict_fmt) *needs_strict_fmt = 1;
            return 1;
        }
        return 0;
    }
    if (dlss_scale_is_720_out(ow, oh)) {
        if (rw == DLSS_SCALE_720_BASE_W && rh == DLSS_SCALE_720_BASE_H) {
            if (needs_strict_fmt) *needs_strict_fmt = 1;
            return 1;
        }
        return 0;
    }
    return 0;
}

// DRS-aware FSR4 input validation: delegates directly to dlss_scale_fsr4_input_valid
// when DRS is off (fixed mode 100% unchanged), and accepts only approved session
// ladder steps <= user max when DRS is active.
static inline int dlss_scale_fsr4_input_valid_drs(uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh,
                                                  int applied_pct, const astra_drs_cfg_t *drs_cfg,
                                                  int *needs_strict_fmt) {
    if (drs_cfg && drs_cfg->active) {
        if (needs_strict_fmt) *needs_strict_fmt = 1;
        return astra_drs_input_valid(drs_cfg, rw, rh, ow, oh);
    }
    return dlss_scale_fsr4_input_valid(rw, rh, ow, oh, applied_pct, needs_strict_fmt);
}

// These two 32-byte records are at table +0x10 and +0x30. Their first
// word contains a validity byte; the remaining bytes are left untouched.
// Verified in PRAGMATA main (b83eeb94, 0x14d1314..0x14d1344 & 0x44ece10..0x44ece68):
// size[0] = optimum (+8), size[1] = maximum (+16), size[2] = minimum (+24).
typedef struct {
    uint8_t valid, padding[3];
    uint32_t method;
    uint32_t size[3][2];   // optimum (+8), maximum (+16), minimum (+24)
} prg_dlss_size_entry;
_Static_assert(sizeof(prg_dlss_size_entry) == 0x20, "PRAGMATA DLSS size record");

static inline int prg_dlss_scale_entries(prg_dlss_size_entry entries[2], int pct) {
    int w, h;
    dlss_scaled_input(pct, &w, &h);
    if (w == DLSS_SCALE_BASE_W) return 0;
    for (int i = 0; i < 2; i++) {
        if (entries[i].valid != 1 || entries[i].method != 0) return 0;
        for (int j = 0; j < 3; j++)
            if (entries[i].size[j][0] != DLSS_SCALE_BASE_W || entries[i].size[j][1] != DLSS_SCALE_BASE_H)
                return 0;
    }
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 3; j++) {
            entries[i].size[j][0] = w;
            entries[i].size[j][1] = h;
        }
    return 1;
}

// Require the exact half-size initializer for this output in all six fields.
// Leave the original R3 table untouched if the build or any entry differs.
static inline int vision_entries(prg_dlss_size_entry entries[2], int id, uint32_t ow, uint32_t oh) {
    uint32_t w = (uint32_t)vision_width(id, ow, oh);
    if (!w) return 0;
    for (int i = 0; i < 2; i++) {
        if (entries[i].valid != 1 || entries[i].method != 0) return 0;
        for (int j = 0; j < 3; j++)
            if (entries[i].size[j][0] != ow / 2 || entries[i].size[j][1] != oh / 2) return 0;
    }
    for (int i = 0; i < 2; i++) for (int j = 0; j < 3; j++) {
        entries[i].size[j][0] = w;
        entries[i].size[j][1] = w / 16 * 9;
    }
    return 1;
}

// Configure PRAGMATA's DLSS performance records with an explicit dynamic range:
// size[0] = opt = max, size[1] = max, size[2] = min (verified at main+0x44ece10..0x44ece68).
static inline int prg_dlss_scale_entries_range(prg_dlss_size_entry entries[2],
                                               uint32_t ow, uint32_t oh,
                                               uint32_t max_w, uint32_t max_h,
                                               uint32_t min_w, uint32_t min_h) {
    if (!max_w || !max_h || !min_w || !min_h || min_w > max_w || min_h > max_h) return 0;
    for (int i = 0; i < 2; i++) {
        if (entries[i].valid != 1 || entries[i].method != 0) return 0;
        for (int j = 0; j < 3; j++)
            if (entries[i].size[j][0] != ow / 2 || entries[i].size[j][1] != oh / 2) return 0;
    }
    for (int i = 0; i < 2; i++) {
        entries[i].size[0][0] = max_w; entries[i].size[0][1] = max_h; // opt (+8)
        entries[i].size[1][0] = max_w; entries[i].size[1][1] = max_h; // max (+16)
        entries[i].size[2][0] = min_w; entries[i].size[2][1] = min_h; // min (+24)
    }
    return 1;
}

// 100 until the matching engine table is successfully updated. The Vulkan
// path still verifies the actual image sizes, formats and input subrectangle.
int nvn_dlss_render_scale(void);
int nvn_dlss_drs_active(void);
int nvn_dlss_drs_cfg(astra_drs_cfg_t *out);
int nvn_dlss_drs_backing_size(uint32_t *max_w, uint32_t *max_h);
void nvn_dlss_drs_observe(uint64_t now_ns, uint64_t frame_id,
                          uint64_t gpu_sample_frame, double gpu_ms,
                          uint64_t pso_made, int fsr4_reset,
                          uint32_t rw, uint32_t rh);
#endif
