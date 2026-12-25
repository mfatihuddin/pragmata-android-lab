// CAND95-RE: PRAGMATA 196608 RE Engine RenderConfig boot probe.
// Intercepts via::render::RenderConfig::apply() (main+0x07a549c8, stur x0, [x29, #-0x8])
// right after the engine deserializes its RenderConfig + runtime.args and before it
// configures Renderer, MeshSystem, ShadowSystem, and AO_System.
// Build-ID gated (b83eeb94da35ff07d0cfa955875e8258). Zero probes installed when Original (0).
#include "dm.h"
#include "prg_re_config.h"
#include "../../gfx/nvn/dlss_scale.h"
#include <stdatomic.h>
#include <stdlib.h>

int dm_probe_register(module_t *m, uint64_t off, uint32_t expect_insn, void (*fn)(ucontext_t *));

static prg_re_plan_t g_plan;
static uint64_t g_expected_vtable;
static atomic_flag g_reported = ATOMIC_FLAG_INIT;

static const char *prg_re_getenv(const char *name, void *ctx) {
    (void)ctx;
    return getenv(name);
}

static int rc_read_snapshot(uintptr_t rc, prg_re_snapshot_t *s) {
    if (!rc || rc > UINTPTR_MAX - PRG_RE_RC_MIN_SIZE || (rc & 7u)) return -1;
    if (plat_mem_read(rc, &s->vtable, sizeof s->vtable)) return -1;
    if (plat_mem_read(rc + PRG_RE_RC_LOD_MIN, &s->lod_min, sizeof s->lod_min)) return -1;
    if (plat_mem_read(rc + PRG_RE_RC_SHADOW_LOD_BIAS, &s->shadow_lod_bias, sizeof s->shadow_lod_bias)) return -1;
    if (plat_mem_read(rc + PRG_RE_RC_SHADOW_RES_SW2, &s->shadow_res, sizeof s->shadow_res)) return -1;
    if (plat_mem_read(rc + PRG_RE_RC_TRANSL_SHAD_SW2, &s->transl_shadow, sizeof s->transl_shadow)) return -1;
    if (plat_mem_read(rc + PRG_RE_RC_MESHLET_TH_SW2, &s->meshlet_thresh, sizeof s->meshlet_thresh)) return -1;
    if (plat_mem_read(rc + PRG_RE_RC_MAX_AO_ELEM_SW2, &s->max_ao_elem, sizeof s->max_ao_elem)) return -1;
    if (plat_mem_read(rc + PRG_RE_RC_MESH_LOD_MID, &s->mesh_lod_mid, sizeof s->mesh_lod_mid)) return -1;
    if (plat_mem_read(rc + PRG_RE_RC_MESH_LOD_HIGH, &s->mesh_lod_high, sizeof s->mesh_lod_high)) return -1;
    if (plat_mem_read(rc + PRG_RE_RC_MESH_LOD_HIGHEST, &s->mesh_lod_highest, sizeof s->mesh_lod_highest)) return -1;
    return 0;
}

static int rc_write_changes(uintptr_t rc, const prg_re_snapshot_t *orig, const prg_re_snapshot_t *next) {
    if (next->meshlet_thresh != orig->meshlet_thresh &&
        plat_mem_write(rc + PRG_RE_RC_MESHLET_TH_SW2, &next->meshlet_thresh, sizeof next->meshlet_thresh)) return -1;
    if (next->max_ao_elem != orig->max_ao_elem &&
        plat_mem_write(rc + PRG_RE_RC_MAX_AO_ELEM_SW2, &next->max_ao_elem, sizeof next->max_ao_elem)) return -1;
    if (fabsf(next->shadow_lod_bias - orig->shadow_lod_bias) > 1e-4f &&
        plat_mem_write(rc + PRG_RE_RC_SHADOW_LOD_BIAS, &next->shadow_lod_bias, sizeof next->shadow_lod_bias)) return -1;
    if (fabsf(next->mesh_lod_mid - orig->mesh_lod_mid) > 1e-4f &&
        plat_mem_write(rc + PRG_RE_RC_MESH_LOD_MID, &next->mesh_lod_mid, sizeof next->mesh_lod_mid)) return -1;
    if (fabsf(next->mesh_lod_high - orig->mesh_lod_high) > 1e-4f &&
        plat_mem_write(rc + PRG_RE_RC_MESH_LOD_HIGH, &next->mesh_lod_high, sizeof next->mesh_lod_high)) return -1;
    if (fabsf(next->mesh_lod_highest - orig->mesh_lod_highest) > 1e-4f &&
        plat_mem_write(rc + PRG_RE_RC_MESH_LOD_HIGHEST, &next->mesh_lod_highest, sizeof next->mesh_lod_highest)) return -1;
    if (fabsf(next->lod_min - orig->lod_min) > 1e-4f &&
        plat_mem_write(rc + PRG_RE_RC_LOD_MIN, &next->lod_min, sizeof next->lod_min)) return -1;
    if (next->shadow_res != orig->shadow_res &&
        plat_mem_write(rc + PRG_RE_RC_SHADOW_RES_SW2, &next->shadow_res, sizeof next->shadow_res)) return -1;
    if (next->transl_shadow != orig->transl_shadow &&
        plat_mem_write(rc + PRG_RE_RC_TRANSL_SHAD_SW2, &next->transl_shadow, sizeof next->transl_shadow)) return -1;
    return 0;
}

static void prg_re_apply_rc_hit(ucontext_t *uc) {
    uintptr_t rc = PLAT_UC_X(uc, 0);
    prg_re_snapshot_t orig = {0}, next = {0};
    if (rc_read_snapshot(rc, &orig) || !prg_re_validate_snapshot(&orig, g_expected_vtable)) {
        if (!atomic_flag_test_and_set_explicit(&g_reported, memory_order_relaxed))
            LOG("[PRG-RE] RenderConfig sanity check failed (rc=%#lx vt=%#llx exp=%#llx); keeping engine defaults",
                (unsigned long)rc, (unsigned long long)orig.vtable, (unsigned long long)g_expected_vtable);
        return;
    }
    int changed = prg_re_apply_plan(&orig, &g_plan, &next);
    if (changed > 0 && rc_write_changes(rc, &orig, &next)) {
        if (!atomic_flag_test_and_set_explicit(&g_reported, memory_order_relaxed))
            LOG("[PRG-RE] RenderConfig memory not writable (rc=%#lx); keeping engine defaults", (unsigned long)rc);
        return;
    }
    if (!atomic_flag_test_and_set_explicit(&g_reported, memory_order_relaxed)) {
        LOG("[PRG-RE] profile=%s changed=%d: meshletTh=%d->%d maxAO=%d->%d shadowLod=%.2f->%.2f "
            "meshLodMid=%.2f->%.2f lodMin=%.2f->%.2f shadowRes=%d->%d translShad=%u->%u",
            prg_re_profile_name(g_plan.profile), changed,
            orig.meshlet_thresh, next.meshlet_thresh,
            orig.max_ao_elem, next.max_ao_elem,
            orig.shadow_lod_bias, next.shadow_lod_bias,
            orig.mesh_lod_mid, next.mesh_lod_mid,
            orig.lod_min, next.lod_min,
            orig.shadow_res, next.shadow_res,
            (unsigned)orig.transl_shadow, (unsigned)next.transl_shadow);
    }
}

void prg_re_config_install(void) {
    prg_re_build_plan(&g_plan, prg_re_getenv, NULL);
    if (g_plan.profile == PRG_RE_ORIGINAL || !g_plan.active || strcmp(DM_GAME_ID, PRG_DLSS_TITLE)) return;
    module_t *main = NULL;
    for (int i = 0; i < g_nmod; i++)
        if (!strcmp(g_mod[i].name, "main")) { main = &g_mod[i]; break; }
    if (!main || strcmp(main->build_id, PRG_DLSS_BUILD)) return;
    if (main->text_end < PRG_RE_OFF_APPLY_ANCHOR + sizeof(uint32_t) ||
        *(const uint32_t *)(main->base + PRG_RE_OFF_APPLY_ENTRY) != PRG_RE_INSN_APPLY_ENTRY ||
        *(const uint32_t *)(main->base + PRG_RE_OFF_APPLY_HOOK) != PRG_RE_INSN_APPLY_HOOK ||
        *(const uint32_t *)(main->base + PRG_RE_OFF_APPLY_ANCHOR) != PRG_RE_INSN_APPLY_ANCHOR) {
        LOG("[PRG-RE] unexpected RenderConfig::apply signature; keeping engine defaults");
        return;
    }
    g_expected_vtable = (uint64_t)(main->base + PRG_RE_OFF_VTABLE_RC);
    dm_probe_register(main, PRG_RE_OFF_APPLY_HOOK, PRG_RE_INSN_APPLY_HOOK, prg_re_apply_rc_hit);
}
