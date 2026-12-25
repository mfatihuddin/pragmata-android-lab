// SPDX-License-Identifier: GPL-3.0-or-later
// Pure, host-independent math and safety gating for PRAGMATA MotionCameraControllerRoot
// target-Transform race resynchronization (DM_PRG_CAM_SYNC).
//
// Root cause (proven via static ELF analysis + live on-device probes on build b83eeb94):
//   CameraBlender::lateUpdate runs concurrently with character Motion/CharacterController
//   jobs during RE Engine's parallel LateUpdate phase, before Phase 318 UpdateTransform
//   (main+0x444f2d4). On ~8.7% of frames in Cabin/ladders, MotionCameraControllerRoot
//   reads Hugh->Transform->localPosition in the microsecond window between animation root
//   motion and position-anchor/rail clamping (e.g. (-9.597,0.282,10.290) vs final
//   (-9.480,0.282,10.222), delta = 0.1353 m). By the entry of UpdateTransform, all
//   LateUpdate jobs have converged and Hugh->Transform->localPosition holds the exact
//   final pose for the current frame. Applying the exact displacement delta before
//   UpdateTransform flushes dirty transforms eliminates the 1-frame camera jump with
//   zero 1-frame lag, zero smoothing, zero multi-core penalty, and zero effect on
//   PlayerCameraController or legitimate camera collisions.
#pragma once
#include <math.h>
#include <stdint.h>

#define PRG_CAM_SYNC_MIN_DELTA_M 0.001f
#define PRG_CAM_SYNC_MAX_DELTA_M 2.000f
#define PRG_CAM_SYNC_MAX_CAM_DRIFT_M 0.500f

static inline int prg_cam_sync_vec3_finite(const float v[3]) {
    return isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]);
}

static inline int prg_cam_sync_quat_finite(const float q[4]) {
    return isfinite(q[0]) && isfinite(q[1]) && isfinite(q[2]) && isfinite(q[3]);
}

static inline int prg_cam_sync_is_root_parent(uint64_t parent) {
    return parent == 0ull || (parent & 1ull) != 0ull;
}

// Computes out = (v * scale) rotated by unit quaternion q=(qx,qy,qz,qw) in RE Engine
// row-vector convention (matches Transform::getWorldMatrix main+0x454cc and 0xa93000).
static inline void prg_cam_sync_transform_offset(
    const float q[4], const float scale[3], const float v[3], float out[3]) {
    float sx = v[0] * scale[0];
    float sy = v[1] * scale[1];
    float sz = v[2] * scale[2];
    if (sx == 0.0f && sy == 0.0f && sz == 0.0f) {
        out[0] = out[1] = out[2] = 0.0f;
        return;
    }
    float qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    float tx = qy * sz - qz * sy + qw * sx;
    float ty = qz * sx - qx * sz + qw * sy;
    float tz = qx * sy - qy * sx + qw * sz;
    out[0] = sx + 2.0f * (qy * tz - qz * ty);
    out[1] = sy + 2.0f * (qz * tx - qx * tz);
    out[2] = sz + 2.0f * (qx * ty - qy * tx);
}

typedef struct {
    int      has_joint;       // 1 if MotionCamera target attaches via JointName (jl > 0)
    float    sampled_m3[3];   // ctrl+0x100 translation computed by 0xa92fd8 (used when !has_joint)
    float    sampled_lp[3];   // target Transform localPos sampled at 0xa928e8 (used when has_joint)
    float    toff[3];         // target attach local offset (tinfo+0x10)
    float    applied_op[3];   // ctrl+0x50 written by applyCameraStatus
    uint64_t final_parent;    // target Transform parent at UpdateTransform entry
    float    final_lp[3];     // target Transform localPos at UpdateTransform entry
    float    final_rot[4];    // target Transform localRot at UpdateTransform entry
    float    final_scale[3];  // target Transform localScale at UpdateTransform entry
    float    cam_lp[3];       // MainCamera Transform localPos at UpdateTransform entry
} prg_cam_sync_in_t;

// Returns 1 and writes exact world-space correction out_delta[3] if and only if:
//  - target Transform is a root Transform (no parent hierarchy drift)
//  - all inputs are finite
//  - target moved by delta in (0.001 m, 2.0 m) between LateUpdate and UpdateTransform
//  - MainCamera was not independently teleported/cut away from applied_op (< 0.5 m drift)
static inline int prg_cam_sync_compute_delta(const prg_cam_sync_in_t *in, float out_delta[3]) {
    if (!in || !out_delta) return 0;
    if (!prg_cam_sync_is_root_parent(in->final_parent)) return 0;
    if (!prg_cam_sync_vec3_finite(in->final_lp) ||
        !prg_cam_sync_vec3_finite(in->applied_op) ||
        !prg_cam_sync_vec3_finite(in->cam_lp))
        return 0;

    float dx, dy, dz;
    if (!in->has_joint) {
        if (!prg_cam_sync_vec3_finite(in->sampled_m3) ||
            !prg_cam_sync_vec3_finite(in->toff) ||
            !prg_cam_sync_quat_finite(in->final_rot) ||
            !prg_cam_sync_vec3_finite(in->final_scale))
            return 0;
        float roff[3];
        prg_cam_sync_transform_offset(in->final_rot, in->final_scale, in->toff, roff);
        float exp_x = in->final_lp[0] + roff[0];
        float exp_y = in->final_lp[1] + roff[1];
        float exp_z = in->final_lp[2] + roff[2];
        dx = exp_x - in->sampled_m3[0];
        dy = exp_y - in->sampled_m3[1];
        dz = exp_z - in->sampled_m3[2];
    } else {
        if (!prg_cam_sync_vec3_finite(in->sampled_lp)) return 0;
        dx = in->final_lp[0] - in->sampled_lp[0];
        dy = in->final_lp[1] - in->sampled_lp[1];
        dz = in->final_lp[2] - in->sampled_lp[2];
    }

    if (!isfinite(dx) || !isfinite(dy) || !isfinite(dz)) return 0;
    float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 <= PRG_CAM_SYNC_MIN_DELTA_M * PRG_CAM_SYNC_MIN_DELTA_M ||
        d2 >= PRG_CAM_SYNC_MAX_DELTA_M * PRG_CAM_SYNC_MAX_DELTA_M)
        return 0;

    float cx = in->cam_lp[0] - in->applied_op[0];
    float cy = in->cam_lp[1] - in->applied_op[1];
    float cz = in->cam_lp[2] - in->applied_op[2];
    float c2 = cx * cx + cy * cy + cz * cz;
    if (!isfinite(c2) || c2 > PRG_CAM_SYNC_MAX_CAM_DRIFT_M * PRG_CAM_SYNC_MAX_CAM_DRIFT_M)
        return 0;

    out_delta[0] = dx;
    out_delta[1] = dy;
    out_delta[2] = dz;
    return 1;
}
