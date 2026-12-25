// SPDX-License-Identifier: GPL-3.0-or-later
// PRAGMATA (0400C76024710000, main build b83eeb94da35ff07d0cfa955875e8258):
// Build-ID-gated post-LateUpdate resynchronization for MotionCameraControllerRoot
// target-Transform race (DM_PRG_CAM_SYNC, default 1; set 0 for exact baseline parity).
//
// Hooks (all non-branch, non-PC-relative, x16 dead, non-overlapping with prg_cam_trace):
//  - main+0xa928e8 (mov x1, x20): MotionCameraControllerRoot::onCameraUpdate pre-syncCamera
//  - main+0x5205b0 (mov x1, sp):  CameraBlender::applyCameraStatus (x0=MainCamera->Transform, x21=ctrl)
//  - main+0x444f2f4 (mov w20,#1): Phase 318 UpdateTransform entry (after all LateUpdate jobs complete)
#include "dm.h"
#include "prg_cam_sync.h"
#include <errno.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>

#define PRG_TITLE_ID   "0400C76024710000"
#define PRG_MAIN_BUILD "b83eeb94da35ff07d0cfa955875e8258"

#define PRG_SYNC_OFF_MC_PRESYNC    0xa928e8u
#define PRG_SYNC_INSN_MC_PRESYNC   0xaa1403e1u  // mov x1, x20
#define PRG_SYNC_OFF_APPLY_STATUS  0x5205b0u
#define PRG_SYNC_INSN_APPLY_STATUS 0x910003e1u  // mov x1, sp
#define PRG_SYNC_OFF_UPDATE_XF     0x444f2f4u
#define PRG_SYNC_INSN_UPDATE_XF    0x52800034u  // mov w20, #1

#define PRG_SYNC_GOT_SCENEMGR      0x8fed740u

int dm_probe_register(module_t *m, uint64_t off, uint32_t expect_insn, void (*fn)(ucontext_t *uc));

typedef struct {
    int      mc_valid;
    int      ap_valid;
    int      has_joint;
    uint32_t scene_frame;
    uint32_t epoch;
    uint64_t scene, tinfo, tgo, cam_parent;
    uint64_t ctrl;
    uint64_t txf;
    uint64_t cam_xf;
    float    sampled_m3[3];
    float    sampled_lp[3];
    float    toff[3];
    float    applied_op[3];
} prg_cam_sync_pending_t;

// Called from SIGTRAP. No mutex, environment lookup, allocator, log, or spin loop here.
// A competing callback invalidates the sample instead of blocking a guest worker.
_Static_assert(ATOMIC_INT_LOCK_FREE == 2, "signal state must be lock-free");
static atomic_flag g_cs_busy = ATOMIC_FLAG_INIT;
static _Atomic unsigned g_cs_epoch;
static _Atomic int g_cs_enabled;
static prg_cam_sync_pending_t g_cs_pend;
static uintptr_t g_cs_main_base;

void prg_cam_sync_set(int on) {
    atomic_fetch_add_explicit(&g_cs_epoch, 1, memory_order_acq_rel);
    atomic_store_explicit(&g_cs_enabled, on, memory_order_release);
}

static int prg_cs_read_scene_frame(uint64_t *scene, uint32_t *out_sf) {
    uint64_t got = 0, sm = 0;
    if (plat_mem_read(g_cs_main_base + PRG_SYNC_GOT_SCENEMGR, &got, 8) || !got || (got & 7u)) return 0;
    if (plat_mem_read((uintptr_t)got, &sm, 8) || !sm || (sm & 7u)) return 0;
    *scene = sm;
    return !plat_mem_read((uintptr_t)sm + 0x478u, out_sf, 4);
}

static void prg_cs_on_mc_presync(ucontext_t *uc) {
    g_cs_pend.mc_valid = g_cs_pend.ap_valid = 0;
    g_cs_pend.epoch = atomic_load_explicit(&g_cs_epoch, memory_order_acquire);
    uint64_t ctrl = (uint64_t)PLAT_UC_X(uc, 20);
    if (!ctrl || (ctrl & 7u)) return;

    uint64_t tinfo = 0, tgo = 0, txf = 0, parent = 0, jstr = 0;
    uint32_t jlen = 0, sf = 0;
    float m3[3], toff[3], lp[3];

    if (plat_mem_read((uintptr_t)ctrl + 0x1c8u, &tinfo, 8) || !tinfo || (tinfo & 7u)) return;
    if (plat_mem_read((uintptr_t)tinfo + 0x30u, &tgo, 8) || !tgo || (tgo & 7u)) return;
    if (plat_mem_read((uintptr_t)tgo + 0x18u, &txf, 8) || !txf || (txf & 7u)) return;
    if (plat_mem_read((uintptr_t)txf + 0x60u, &parent, 8)) return;
    if (!prg_cam_sync_is_root_parent(parent)) return;

    if (plat_mem_read(tinfo + 0x38u, &jstr, 8)) return;
    if (jstr && ((jstr & 7u) || plat_mem_read(jstr + 0x10u, &jlen, 4))) return;
    if (jlen) {
        if (plat_mem_read(txf + 0x30u, lp, sizeof lp)) return;
        memcpy(g_cs_pend.sampled_lp, lp, sizeof lp);
    } else {
        if (plat_mem_read(ctrl + 0x100u, m3, sizeof m3) ||
            plat_mem_read(tinfo + 0x10u, toff, sizeof toff)) return;
        memcpy(g_cs_pend.sampled_m3, m3, sizeof m3);
        memcpy(g_cs_pend.toff, toff, sizeof toff);
    }
    if (!prg_cs_read_scene_frame(&g_cs_pend.scene, &sf)) return;
    g_cs_pend.tinfo = tinfo;
    g_cs_pend.tgo = tgo;
    g_cs_pend.mc_valid = 1;
    g_cs_pend.ap_valid = 0;
    g_cs_pend.has_joint = jlen != 0u;
    g_cs_pend.scene_frame = sf;
    g_cs_pend.ctrl = ctrl;
    g_cs_pend.txf = txf;
    g_cs_pend.cam_xf = 0;
}

static void prg_cs_on_apply_status(ucontext_t *uc) {
    if (!g_cs_pend.mc_valid) return;
    uint64_t cam = (uint64_t)PLAT_UC_X(uc, 0);
    uint64_t ctrl = (uint64_t)PLAT_UC_X(uc, 21);
    if (!cam || (cam & 7u) || cam == g_cs_pend.txf || ctrl != g_cs_pend.ctrl ||
        plat_mem_read(ctrl + 0x50u, g_cs_pend.applied_op, sizeof g_cs_pend.applied_op) ||
        plat_mem_read(cam + 0x60u, &g_cs_pend.cam_parent, 8)) {
        g_cs_pend.mc_valid = g_cs_pend.ap_valid = 0;
        return;
    }
    g_cs_pend.cam_xf = cam;
    g_cs_pend.ap_valid = 1;
}

static void prg_cs_on_update_transform(ucontext_t *uc) {
    (void)uc;
    if (!g_cs_pend.mc_valid) return;
    g_cs_pend.mc_valid = 0;
    if (!g_cs_pend.ap_valid) return;
    prg_cam_sync_pending_t p = g_cs_pend;
    g_cs_pend.ap_valid = 0;
    uint32_t sf;
    uint64_t scene;
    if (p.epoch != atomic_load_explicit(&g_cs_epoch, memory_order_acquire) ||
        !prg_cs_read_scene_frame(&scene, &sf) || scene != p.scene || sf != p.scene_frame) return;

    prg_cam_sync_in_t in;
    memset(&in, 0, sizeof in);
    in.has_joint = p.has_joint;
    memcpy(in.sampled_m3, p.sampled_m3, sizeof in.sampled_m3);
    memcpy(in.sampled_lp, p.sampled_lp, sizeof in.sampled_lp);
    memcpy(in.toff, p.toff, sizeof in.toff);
    memcpy(in.applied_op, p.applied_op, sizeof in.applied_op);

    // One read for local position, quaternion, scale and parent at offsets 30,40,50,60.
    struct { float pos[4], rot[4], scale[4]; uint64_t parent; } xf;
    _Static_assert(sizeof xf == 56, "guest transform layout");
    if (plat_mem_read(p.txf + 0x30u, &xf, sizeof xf)) return;
    in.final_parent = xf.parent;
    memcpy(in.final_lp, xf.pos, sizeof in.final_lp);
    memcpy(in.final_rot, xf.rot, sizeof in.final_rot);
    memcpy(in.final_scale, xf.scale, sizeof in.final_scale);
    if (plat_mem_read(p.cam_xf + 0x30u, in.cam_lp, sizeof in.cam_lp)) return;
    float delta[3];
    if (!prg_cam_sync_compute_delta(&in, delta)) return;

    // Revalidate the owner chain only when a correction would actually be made.
    uint64_t ref;
    uint8_t dirty;
    if (plat_mem_read(p.ctrl + 0x1c8u, &ref, 8) || ref != p.tinfo ||
        plat_mem_read(p.tinfo + 0x30u, &ref, 8) || ref != p.tgo ||
        plat_mem_read(p.tgo + 0x18u, &ref, 8) || ref != p.txf ||
        plat_mem_read(p.cam_xf + 0x60u, &ref, 8) || ref != p.cam_parent ||
        plat_mem_read(p.cam_xf + 0xf8u, &dirty, 1)) return;
    float next[3], wp[3], old_wp[3], op[3];
    int world = !dirty && prg_cam_sync_is_root_parent(p.cam_parent);
    if (world && (plat_mem_read(p.cam_xf + 0xb0u, old_wp, sizeof old_wp) ||
                  !prg_cam_sync_vec3_finite(old_wp))) return;
    if (plat_mem_read(p.ctrl + 0x50u, op, sizeof op)) return;
    int update_op = !memcmp(op, p.applied_op, sizeof op);
    for (unsigned i = 0; i < 3; i++) {
        next[i] = in.cam_lp[i] + delta[i];
        if (world) wp[i] = old_wp[i] + delta[i];
        if (update_op) op[i] += delta[i];
    }
    if (p.epoch != atomic_load_explicit(&g_cs_epoch, memory_order_acquire) ||
        !atomic_load_explicit(&g_cs_enabled, memory_order_acquire)) return;
    if (plat_mem_write(p.cam_xf + 0x30u, next, sizeof next)) return;
    if (world && plat_mem_write(p.cam_xf + 0xb0u, wp, sizeof wp)) {
        (void)plat_mem_write(p.cam_xf + 0x30u, in.cam_lp, sizeof in.cam_lp);
        return;
    }
    if (update_op) (void)plat_mem_write(p.ctrl + 0x50u, op, sizeof op);
}

static void prg_cs_dispatch(ucontext_t *uc, void (*fn)(ucontext_t *)) {
    if (!atomic_load_explicit(&g_cs_enabled, memory_order_acquire)) return;
    if (atomic_flag_test_and_set_explicit(&g_cs_busy, memory_order_acquire)) {
        atomic_fetch_add_explicit(&g_cs_epoch, 1, memory_order_release);
        return;
    }
    int saved = errno;
    fn(uc);
    errno = saved;
    atomic_flag_clear_explicit(&g_cs_busy, memory_order_release);
}
static void prg_cs_mc(ucontext_t *u) { prg_cs_dispatch(u, prg_cs_on_mc_presync); }
static void prg_cs_ap(ucontext_t *u) { prg_cs_dispatch(u, prg_cs_on_apply_status); }
static void prg_cs_ut(ucontext_t *u) { prg_cs_dispatch(u, prg_cs_on_update_transform); }

void prg_cam_sync_install(void) {
    const char *e = getenv("DM_PRG_CAM_SYNC");
    if (e && !atoi(e)) return;
    if (strcmp(DM_GAME_ID, PRG_TITLE_ID)) return;

    module_t *m = NULL;
    for (int i = 0; i < g_nmod; i++)
        if (!strcmp(g_mod[i].name, "main")) { m = &g_mod[i]; break; }
    if (!m || strcmp(m->build_id, PRG_MAIN_BUILD)) return;
    if (m->text_end < PRG_SYNC_OFF_UPDATE_XF + sizeof(uint32_t)) return;

    // Preflight all three sites before installing the first breakpoint.
    const uint32_t offsets[] = {PRG_SYNC_OFF_MC_PRESYNC, PRG_SYNC_OFF_APPLY_STATUS, PRG_SYNC_OFF_UPDATE_XF};
    const uint32_t insns[] = {PRG_SYNC_INSN_MC_PRESYNC, PRG_SYNC_INSN_APPLY_STATUS, PRG_SYNC_INSN_UPDATE_XF};
    for (unsigned k = 0; k < 3; ++k) {
        uint32_t insn;
        if (plat_mem_read((uintptr_t)m->base + offsets[k], &insn, sizeof insn) || insn != insns[k]) {
            LOG("[RED] prg cam sync: instruction mismatch at %#x, disabled", offsets[k]);
            return;
        }
    }
    g_cs_main_base = (uintptr_t)m->base;
    memset(&g_cs_pend, 0, sizeof g_cs_pend);
    int r0 = dm_probe_register(m, PRG_SYNC_OFF_MC_PRESYNC, PRG_SYNC_INSN_MC_PRESYNC, prg_cs_mc);
    int r1 = dm_probe_register(m, PRG_SYNC_OFF_APPLY_STATUS, PRG_SYNC_INSN_APPLY_STATUS, prg_cs_ap);
    int r2 = dm_probe_register(m, PRG_SYNC_OFF_UPDATE_XF, PRG_SYNC_INSN_UPDATE_XF, prg_cs_ut);
    prg_cam_sync_set(!r0 && !r1 && !r2);
    LOG("prg cam sync: probes r=(mc:%d ap:%d ut:%d)", r0, r1, r2);
}
