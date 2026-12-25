// CAND95-RE: PRAGMATA (0400C76024710000, main b83eeb94da35ff07d0cfa955875e8258)
// RE Engine via::render::RenderConfig runtime tuning logic.
// Pure, portable C header so unit tests can exercise profile resolution, env overrides,
// vtable/field validation, and mutation logic directly under ASan/UBSan/LSan.
#ifndef DM_PRG_RE_CONFIG_H
#define DM_PRG_RE_CONFIG_H

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    PRG_RE_OFF_APPLY_ENTRY   = 0x07a549a0u,  // pacibsp (0xd503237f)
    PRG_RE_OFF_APPLY_HOOK    = 0x07a549c8u,  // stur x0, [x29, #-0x8] (0xf81f83a0)
    PRG_RE_OFF_APPLY_ANCHOR  = 0x07a54ac4u,  // ldr w10, [x14, #0x6c4] (0xb946c5ca)
    PRG_RE_OFF_VTABLE_RC     = 0x08f69310u,  // via::render::RenderConfig vtable

    PRG_RE_INSN_APPLY_ENTRY  = 0xd503237fu,
    PRG_RE_INSN_APPLY_HOOK   = 0xf81f83a0u,
    PRG_RE_INSN_APPLY_ANCHOR = 0xb946c5cau,

    // Verified offsets on via::render::RenderConfig (build b83eeb94da35ff07d0cfa955875e8258).
    PRG_RE_RC_LOD_MIN          = 0x23cu,     // float  LodMinimumSize (default 0.10f)
    PRG_RE_RC_SHADOW_LOD_BIAS  = 0x244u,     // float  DefaultShadowLodBias (default 0.0f)
    PRG_RE_RC_SHADOW_RES_SW2   = 0x6d0u,     // int32  ShadowResolutionSwitch2 (default 1024)
    PRG_RE_RC_TRANSL_SHAD_SW2  = 0x6deu,     // uint8  AllowTranslucentShadowSwitch2 (default 1)
    PRG_RE_RC_MESHLET_TH_SW2   = 0x700u,     // int32  DefaultMeshletRasterSwitchThresholdSwitch2 (default 3)
    PRG_RE_RC_MAX_AO_ELEM_SW2  = 0x778u,     // int32  MaxAOGeometryElementNumSwitch2 (default 256)
    PRG_RE_RC_MESH_LOD_MID     = 0x940u,     // float  MeshLodRateMiddle (default 1.0f)
    PRG_RE_RC_MESH_LOD_HIGH    = 0x944u,     // float  MeshLodRateHigh (default 1.4f)
    PRG_RE_RC_MESH_LOD_HIGHEST = 0x948u,     // float  MeshLodRateHighest (default 1.8f)
    PRG_RE_RC_MIN_SIZE         = 0x950u,
};

typedef enum {
    PRG_RE_ORIGINAL    = 0,  // Exact CAND95 behavior; zero probes installed.
    PRG_RE_OPTIMIZED   = 1,  // Priority 1: equivalent / shadow-LOD engine tuning.
    PRG_RE_PERFORMANCE = 2,  // Priority 1 + Priority 2: moderate mobile quality.
} prg_re_profile_t;

typedef struct {
    prg_re_profile_t profile;
    int active;              // non-zero if at least one control is overridden
    int set_meshlet_thresh;  int32_t meshlet_thresh;     // 0..64
    int set_max_ao_elem;     int32_t max_ao_elem;        // 16..512
    int set_shadow_lod_bias; float   shadow_lod_bias;    // 0.0f..4.0f
    int set_mesh_lod_rate;   float   mesh_lod_rate;      // 0.20f..1.80f (caps Mid/High/Highest)
    int set_lod_min_size;    float   lod_min_size;       // 0.05f..0.50f
    int set_shadow_res;      int32_t shadow_res;         // 384|512|768|1024|2048
    int set_transl_shadow;   uint8_t transl_shadow;      // 0|1
} prg_re_plan_t;

typedef struct {
    uint64_t vtable;
    float    lod_min;
    float    shadow_lod_bias;
    int32_t  shadow_res;
    uint8_t  transl_shadow;
    int32_t  meshlet_thresh;
    int32_t  max_ao_elem;
    float    mesh_lod_mid;
    float    mesh_lod_high;
    float    mesh_lod_highest;
} prg_re_snapshot_t;

typedef const char *(*prg_re_env_fn)(const char *name, void *ctx);

static inline int prg_re_valid_shadow_res(int32_t v) {
    return v == 384 || v == 512 || v == 768 || v == 1024 || v == 2048;
}

static inline prg_re_profile_t prg_re_parse_profile(const char *s) {
    if (!s || !*s) return PRG_RE_ORIGINAL;
    if (!strcmp(s, "1") || !strcmp(s, "optimized") || !strcmp(s, "opt")) return PRG_RE_OPTIMIZED;
    if (!strcmp(s, "2") || !strcmp(s, "performance") || !strcmp(s, "perf")) return PRG_RE_PERFORMANCE;
    return PRG_RE_ORIGINAL;
}

static inline const char *prg_re_profile_name(prg_re_profile_t p) {
    switch (p) {
        case PRG_RE_OPTIMIZED:   return "optimized";
        case PRG_RE_PERFORMANCE: return "performance";
        default:                 return "original";
    }
}

static inline int prg_re_parse_int(const char *s, int *out) {
    if (!s || !*s) return 0;
    char *end = NULL;
    long v = strtol(s, &end, 10);
    if (!end || end == s || *end != '\0') return 0;
    if (v < -1000000L || v > 1000000L) return 0;
    *out = (int)v;
    return 1;
}

static inline void prg_re_build_plan(prg_re_plan_t *p, prg_re_env_fn get_env, void *ctx) {
    memset(p, 0, sizeof *p);
    const char *ps = get_env ? get_env("DM_PRG_RE_PROFILE", ctx) : NULL;
    p->profile = prg_re_parse_profile(ps);
    // Original (0) must unconditionally guarantee zero probes and zero modifications,
    // ignoring any residual DM_PRG_RE_* override variables in the environment.
    if (p->profile == PRG_RE_ORIGINAL) return;

    if (p->profile == PRG_RE_OPTIMIZED) {
        p->set_meshlet_thresh  = 1; p->meshlet_thresh  = 1;     // XBSS/iOS/Android default vs Switch2 3
        p->set_max_ao_elem     = 1; p->max_ao_elem     = 128;   // 256 -> 128
        p->set_shadow_lod_bias = 1; p->shadow_lod_bias = 1.0f;  // shadow-caster LOD only
    } else if (p->profile == PRG_RE_PERFORMANCE) {
        p->set_meshlet_thresh  = 1; p->meshlet_thresh  = 1;
        p->set_max_ao_elem     = 1; p->max_ao_elem     = 64;    // 256 -> 64
        p->set_shadow_lod_bias = 1; p->shadow_lod_bias = 1.5f;  // shadow-caster LOD +1.5
        p->set_mesh_lod_rate   = 1; p->mesh_lod_rate   = 0.65f; // Capcom Low=0.60f, Mid=1.00f
        p->set_lod_min_size    = 1; p->lod_min_size    = 0.14f; // 0.10f -> 0.14f
        p->set_shadow_res      = 1; p->shadow_res      = 768;   // Capcom official Switch1 / Mid tier (0x300)
        p->set_transl_shadow   = 1; p->transl_shadow   = 0;     // disable translucent shadow pass
    }

    int v = 0;
    if (get_env) {
        if (prg_re_parse_int(get_env("DM_PRG_RE_MESHLET_THRESH", ctx), &v) && v >= 0 && v <= 64) {
            p->set_meshlet_thresh = 1; p->meshlet_thresh = (int32_t)v;
        }
        if (prg_re_parse_int(get_env("DM_PRG_RE_MAX_AO_ELEM", ctx), &v) && v >= 16 && v <= 512) {
            p->set_max_ao_elem = 1; p->max_ao_elem = (int32_t)v;
        }
        if (prg_re_parse_int(get_env("DM_PRG_RE_SHADOW_LOD_BIAS", ctx), &v) && v >= 0 && v <= 400) {
            p->set_shadow_lod_bias = 1; p->shadow_lod_bias = (float)v * 0.01f;
        }
        if (prg_re_parse_int(get_env("DM_PRG_RE_MESH_LOD_PCT", ctx), &v) && v >= 20 && v <= 180) {
            p->set_mesh_lod_rate = 1; p->mesh_lod_rate = (float)v * 0.01f;
        }
        if (prg_re_parse_int(get_env("DM_PRG_RE_LOD_MIN_PCT", ctx), &v) && v >= 5 && v <= 50) {
            p->set_lod_min_size = 1; p->lod_min_size = (float)v * 0.01f;
        }
        if (prg_re_parse_int(get_env("DM_PRG_RE_SHADOW_RES", ctx), &v) && prg_re_valid_shadow_res(v)) {
            p->set_shadow_res = 1; p->shadow_res = (int32_t)v;
        }
        if (prg_re_parse_int(get_env("DM_PRG_RE_TRANSLUCENT_SHADOW", ctx), &v) && (v == 0 || v == 1)) {
            p->set_transl_shadow = 1; p->transl_shadow = (uint8_t)v;
        }
    }

    p->active = p->set_meshlet_thresh || p->set_max_ao_elem || p->set_shadow_lod_bias ||
                p->set_mesh_lod_rate || p->set_lod_min_size || p->set_shadow_res ||
                p->set_transl_shadow;
}

static inline int prg_re_validate_snapshot(const prg_re_snapshot_t *s, uint64_t expected_vtable) {
    if (!s) return 0;
    if (expected_vtable && s->vtable != expected_vtable) return 0;
    if (!prg_re_valid_shadow_res(s->shadow_res)) return 0;
    if (s->transl_shadow > 1u) return 0;
    if (s->meshlet_thresh < 0 || s->meshlet_thresh > 64) return 0;
    if (s->max_ao_elem < 16 || s->max_ao_elem > 4096) return 0;
    if (!isfinite(s->lod_min) || s->lod_min < 0.01f || s->lod_min > 1.0f) return 0;
    if (!isfinite(s->shadow_lod_bias) || s->shadow_lod_bias < -4.0f || s->shadow_lod_bias > 8.0f) return 0;
    if (!isfinite(s->mesh_lod_mid) || s->mesh_lod_mid < 0.15f || s->mesh_lod_mid > 2.5f) return 0;
    if (!isfinite(s->mesh_lod_high) || s->mesh_lod_high < 0.15f || s->mesh_lod_high > 3.0f) return 0;
    if (!isfinite(s->mesh_lod_highest) || s->mesh_lod_highest < 0.15f || s->mesh_lod_highest > 3.0f) return 0;
    return 1;
}

// Compute target snapshot from validated live snapshot + plan. Returns number of fields changed.
static inline int prg_re_apply_plan(const prg_re_snapshot_t *orig, const prg_re_plan_t *p, prg_re_snapshot_t *out) {
    *out = *orig;
    if (!p || !p->active) return 0;
    int changed = 0;
    if (p->set_meshlet_thresh && out->meshlet_thresh != p->meshlet_thresh) {
        out->meshlet_thresh = p->meshlet_thresh; changed++;
    }
    if (p->set_max_ao_elem && out->max_ao_elem != p->max_ao_elem) {
        out->max_ao_elem = p->max_ao_elem; changed++;
    }
    if (p->set_shadow_lod_bias && fabsf(out->shadow_lod_bias - p->shadow_lod_bias) > 1e-4f) {
        out->shadow_lod_bias = p->shadow_lod_bias; changed++;
    }
    if (p->set_mesh_lod_rate) {
        // Cap Middle/High/Highest so scene switches between those tiers stay within budget.
        if (out->mesh_lod_mid > p->mesh_lod_rate || fabsf(out->mesh_lod_mid - p->mesh_lod_rate) > 1e-4f) {
            out->mesh_lod_mid = p->mesh_lod_rate; changed++;
        }
        if (out->mesh_lod_high > p->mesh_lod_rate) {
            out->mesh_lod_high = p->mesh_lod_rate; changed++;
        }
        if (out->mesh_lod_highest > p->mesh_lod_rate) {
            out->mesh_lod_highest = p->mesh_lod_rate; changed++;
        }
    }
    if (p->set_lod_min_size && fabsf(out->lod_min - p->lod_min_size) > 1e-4f) {
        out->lod_min = p->lod_min_size; changed++;
    }
    if (p->set_shadow_res && out->shadow_res != p->shadow_res) {
        out->shadow_res = p->shadow_res; changed++;
    }
    if (p->set_transl_shadow && out->transl_shadow != p->transl_shadow) {
        out->transl_shadow = p->transl_shadow; changed++;
    }
    return changed;
}

#endif // DM_PRG_RE_CONFIG_H
