// SPDX-License-Identifier: GPL-3.0-or-later
// PRAGMATA (Switch 2, update v196608, main build ID b83eeb94da35ff07d0cfa955875e8258):
// 3D cameras and 2D GUI camera that follow DM_VK_PICTURE_ASPECT (Game settings > Aspect ratio / Screen shape).
//
// The game renders its unchanged 16:9 framebuffer (zero extra render-target pixels; LSFG-compatible); vka_present.c fits
// that frame into DM_VK_PICTURE_ASPECT=<w>:<h>. When the shape is unset, invalid, or within 0.02 of 16:9, prg_wide_install()
// installs ZERO runtime probes (zero overhead, byte-identical 16:9 behavior).
//
// Runtime probe sites in main v196608 (all verified non-PC-relative in main.patched.bin, no Re-Prepare needed):
//   1. main+0x91d3d8 (mov x0, x20 / 0xaa1403e0): primary 3D scene via::Camera* (x20), once/frame before calcViewMatrix,
//      calcProjectionMatrix, and all culling/VisBuf/shadow/render workers that read [via::Camera + 0x44].
//   2. main+0x520d70 (ldr w8, [x0, #0x4c] / 0xb9404c08): via::Camera::calcProjectionMatrix (x0), safety net for cutscene
//      and secondary 16:9 perspective cameras (offscreen/shadow/cubemap non-16:9 cameras and ortho cameras are left alone).
//   3. main+0x39d558 (add x0, x19, #0xc0 / 0x91030260): via::gui::GUICamera::update post-convergence for ALL proj_types
//      (0=persp, 1=ortho, 2/3=identity; x19 = GUICamera, fp - 0xb0 = 4x4 projection matrix) -> scales m00 (wider) or m11
//      (narrower) by ws_squeeze(A) into the middle 16:9.
//   4. main+0x39ca2c (ldp d9, d8, [sp, #0x10] / 0x6d4123e9): via::gui::GUICamera::calcProj post-convergence for ALL
//      proj_types (x20 = GUICamera, x19 = out 4x4 projection matrix) -> identical squeeze for 100% consistency.
//
// DM_PRG_WIDE_GUI=0 leaves GUICamera untouched (for A/B diagnosis); default is 1.
#include "wide_shape.h"
#include <signal.h>
#include <ucontext.h>

#define PRG_MAIN_BUILD "b83eeb94da35ff07d0cfa955875e8258"
#define K169 WS_K169

// Verified main v196608 offsets and opcodes
enum {
    OFF_SCENE_CAM     = 0x91d3d8, INSN_SCENE_CAM     = 0xaa1403e0u,   // mov x0, x20
    OFF_CAM_CALCPROJ  = 0x520d70, INSN_CAM_CALCPROJ  = 0xb9404c08u,   // ldr w8, [x0, #0x4c]
    OFF_GUI_UPDATE    = 0x39d558, INSN_GUI_UPDATE    = 0x91030260u,   // add x0, x19, #0xc0
    OFF_GUI_CALCPROJ  = 0x39ca2c, INSN_GUI_CALCPROJ  = 0x6d4123e9u,   // ldp d9, d8, [sp, #0x10]
};

// via::Camera fields (verified by disassembly + live DM_PROBE)
enum {
    CAM_NEAR      = 0x30,
    CAM_FAR       = 0x34,
    CAM_FOV       = 0x38,
    CAM_VERT_EN   = 0x40,
    CAM_ASPECT    = 0x44,
    CAM_PROJ_TYPE = 0x4c,   // 0 = Perspective, 1 = Ortho
};

// via::gui::GUICamera fields
enum {
    GCAM_FLAGS  = 0x30,
    GCAM_ASPECT = 0x44,
    GCAM_OFFSET = 0x50,
};

int dm_probe_register(module_t *m, uint64_t off, uint32_t expect_insn, void (*fn)(ucontext_t *uc));

static ws_cfg_t g_cfg = WS_CFG_INIT;
static ws_seen_t g_seen;
static double g_aspect;
static int g_gui_on = 1;
static _Atomic unsigned g_cam_logs, g_gui_logs[2][4];

static void prg_camera(uint64_t cam, const char *where) {
    double a = g_aspect;
    if (!a || cam < 0x10000 || (cam & 3)) return;
    uint32_t proj_type = 0;
    uint8_t vert_en = 0;
    if (plat_mem_read(cam + CAM_PROJ_TYPE, &proj_type, sizeof proj_type)) return;
    if (proj_type != 0) return;   // perspective only
    float asp = 0, fov = 0;
    if (plat_mem_read(cam + CAM_ASPECT, &asp, 4) || plat_mem_read(cam + CAM_FOV, &fov, 4) ||
        plat_mem_read(cam + CAM_VERT_EN, &vert_en, 1)) return;
    if (!ws_close_to(asp, K169, 0.01)) return;
    if (!(fov > 1.0f && fov < 170.0f)) return;

    float new_fov = fov;
    if (a > K169) {
        // Hor+: vertical_enable==1 keeps vertical FOV automatically when aspect becomes a.
        // If a camera uses horizontal FOV (vertical_enable==0), expand horizontal FOV so vertical FOV stays unchanged.
        if (!vert_en && !ws_seen_has(g_seen, cam, fov)) {
            double half = atan(tan(fov * M_PI / 360.0) * (a / K169));
            if (half > 1.50) half = 1.50;
            new_fov = (float)(2.0 * half * 180.0 / M_PI);
            ws_wrf(cam + CAM_FOV, new_fov);
            ws_seen_set(g_seen, cam, new_fov);
        }
    } else {
        // Vert+: keep horizontal reach when narrower than 16:9.
        if (vert_en && !ws_seen_has(g_seen, cam, fov)) {
            double half = ws_vertplus_half((float)tan(fov * M_PI / 360.0), a);
            new_fov = (float)(2.0 * half * 180.0 / M_PI);
            ws_wrf(cam + CAM_FOV, new_fov);
            ws_seen_set(g_seen, cam, new_fov);
        }
    }
    ws_wrf(cam + CAM_ASPECT, (float)a);

    unsigned n = atomic_load_explicit(&g_cam_logs, memory_order_relaxed);
    if (n < 8 && atomic_fetch_add_explicit(&g_cam_logs, 1, memory_order_relaxed) < 8) {
        float nr = 0, fr = 0;
        plat_mem_read(cam + CAM_NEAR, &nr, 4);
        plat_mem_read(cam + CAM_FAR, &fr, 4);
        LOG("prg wide: cam(%s) %#llx vert=%u fov=%.2f->%.2f asp=%.4f->%.4f near=%.3f far=%.1f",
            where, (unsigned long long)cam, (unsigned)vert_en, fov, new_fov, asp, a, nr, fr);
    }
}

static void prg_gui_mtx(uint64_t gcam, uint64_t mtx, int slot, const char *where) {
    double a = g_aspect;
    if (!a || !g_gui_on || gcam < 0x10000 || mtx < 0x10000 || (gcam & 3) || (mtx & 3)) return;
    float asp = 0, m00 = 0, m11 = 0;
    if (plat_mem_read(gcam + GCAM_ASPECT, &asp, 4)) return;
    if (!ws_close_to(asp, K169, 0.01)) return;
    if (plat_mem_read(mtx + 0x00, &m00, 4) || plat_mem_read(mtx + 0x14, &m11, 4)) return;
    if (!(fabsf(m00) > 1e-6f && fabsf(m11) > 1e-6f)) return;

    float q = ws_squeeze(a);
    if (a > K169) ws_wrf(mtx + 0x00, m00 * q);
    else ws_wrf(mtx + 0x14, m11 * q);

    uint32_t flags = 0;
    plat_mem_read(gcam + GCAM_FLAGS, &flags, 4);
    unsigned pt = (flags >> 6) & 3u;
    if (atomic_fetch_add_explicit(&g_gui_logs[slot][pt], 1, memory_order_relaxed) == 0) {
        float off[2] = { 0, 0 };
        plat_mem_read(gcam + GCAM_OFFSET, off, sizeof off);
        LOG("prg wide: gui(%s) %#llx flags=%#x proj=%u vert=%u asp=%.4f m00=%.5f m11=%.5f off=(%.3f,%.3f) -> %s*%.4f",
            where, (unsigned long long)gcam, flags, pt, (flags >> 1) & 1u,
            asp, m00, m11, off[0], off[1], a > K169 ? "m00" : "m11", q);
    }
}

static void prg_on_scene_cam(ucontext_t *uc)    { prg_camera(PLAT_UC_X(uc, 20), "scene"); }
static void prg_on_cam_calcproj(ucontext_t *uc) { prg_camera(PLAT_UC_X(uc, 0), "calc"); }
static void prg_on_gui_update(ucontext_t *uc)   { prg_gui_mtx(PLAT_UC_X(uc, 19), PLAT_UC_FP(uc) - 0xb0, 0, "update"); }
static void prg_on_gui_calcproj(ucontext_t *uc) { prg_gui_mtx(PLAT_UC_X(uc, 20), PLAT_UC_X(uc, 19), 1, "calcProj"); }

void prg_wide_install(void) {
    double a = ws_aspect(&g_cfg, PRG_MAIN_BUILD, "prg");
    if (!a) return;   // 16:9 / unset / other game or build: ZERO probes installed
    module_t *m = NULL;
    for (int i = 0; i < g_nmod; i++) if (!strcmp(g_mod[i].name, "main")) m = &g_mod[i];
    if (!m) return;
    g_aspect = a;
    const char *ge = getenv("DM_PRG_WIDE_GUI");
    g_gui_on = (!ge || strcmp(ge, "0") != 0);

    int ok = 0;
    if (!dm_probe_register(m, OFF_SCENE_CAM, INSN_SCENE_CAM, prg_on_scene_cam)) ok++;
    if (!dm_probe_register(m, OFF_CAM_CALCPROJ, INSN_CAM_CALCPROJ, prg_on_cam_calcproj)) ok++;
    if (g_gui_on) {
        if (!dm_probe_register(m, OFF_GUI_UPDATE, INSN_GUI_UPDATE, prg_on_gui_update)) ok++;
        if (!dm_probe_register(m, OFF_GUI_CALCPROJ, INSN_GUI_CALCPROJ, prg_on_gui_calcproj)) ok++;
    }
    LOG("prg wide: installed %d runtime probes (aspect %.4f, gui=%d)", ok, a, g_gui_on);
}
