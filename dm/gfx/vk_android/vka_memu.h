// SPDX-FileCopyrightText: Copyright 2026 Hokkaido contributors (the compute mesh emulation: pavelgajdo/Hokkaido #569, #642)
// SPDX-FileCopyrightText: Copyright 2026 Banana Native (this port)
// SPDX-License-Identifier: GPL-3.0-or-later
// NVN2 task and mesh draws through compute (vka_memu.c, the draws in vka_draw.c's memu batch, the look-ahead in vka_exec.c memu_scan). See vka_memu_abi.h for the licence.
#pragma once
#include <stdint.h>
#include <vulkan/vulkan_core.h>
#include "vka_memu_spv.h"
#include "../nvn/dmsh_abi_vk.h"
struct vka_shader;
// A slimmed (dead-output-stripped) mesh shader variant for a subset of its per-vertex generic locations
enum { VKA_MEMU_SLIM_MAX = 8 };
enum { VKA_MEMU_CS_FORMS = 4 };   // GL depth in bit 0, direct mesh in bit 1
typedef struct vka_memu_slim {
    uint64_t mask;                   // effective kept vloc bitmask (strict subset of the mesh's full vlocs, or full when prim_id dropped)
    int keep_pid;                    // 1: BuiltIn PrimitiveId kept; 0: dropped (DM_VK_MEMU_SLIM_PRIMID)
    vka_memu_layout L;
    dmsh_vk_entry ce, ve;
    struct vka_shader *cs[VKA_MEMU_CS_FORMS], *cs_w64_refused[2], *vs;
} vka_memu_slim;
// A task or mesh shader's emulation: its layout and, made at first use, its compute forms (by GL depth) and the vertex shader of its output
typedef struct vka_memu_sh {
    int state;                       // 1 usable, -1 refused (logged once)
    vka_memu_layout L;
    uint64_t full_vlocs;             // bitmask of L.vloc[]
    uint32_t nsb;                    // its storage buffer descriptors (with the emulation's two: within maxPerStageDescriptorStorageBuffers)
    dmsh_vk_entry ce, ve;            // the entries of its compute form (the stage compute) and of its vertex shader (no binding)
    struct vka_shader *cs[VKA_MEMU_CS_FORMS], *cs_w64_refused[2], *vs;
    vka_memu_slim slim[VKA_MEMU_SLIM_MAX];
    int nslim;
} vka_memu_sh;
#define VKA_MEMU_KEY_CS 0x4d454d555f43535full   // a compute form's key: the shader's key XOR this (XOR VKA_MEMU_KEY_GL for GL depth): no library key
#define VKA_MEMU_KEY_GL 0x00000000474c3130ull
#define VKA_MEMU_KEY_W64 0x0000000057363431ull
#define VKA_MEMU_KEY_DIRECT 0x41535452414d5331ull
#define VKA_MEMU_KEY_VS 0x4d454d555f56535full
vka_memu_sh *vka_memu_of(struct vka_shader *s);                 // NULL: s cannot be drawn through compute (logged)
struct vka_shader *vka_memu_cs_of(struct vka_shader *s, int gl); // its compute form, NULL = not made (logged)
struct vka_shader *vka_memu_vs_of(struct vka_shader *s);         // its vertex shader (a mesh shader's), NULL = not made
uint64_t vka_memu_fs_mask(struct vka_shader *fs, int *known);    // cached vka_memu_fs_input_locs for fs (*known = 1 when mask is valid)
uint64_t vka_memu_fs_mask_ex(struct vka_shader *fs, int *known, int *reads_prim_id);
int vka_memu_slim_of(struct vka_shader *ms, uint64_t keep_mask, int gl, vka_memu_layout *out_L, struct vka_shader **out_cs, struct vka_shader **out_vs);
int vka_memu_slim_of_ex(struct vka_shader *ms, uint64_t keep_mask, int keep_prim_id, int gl, int direct_mesh,
                       vka_memu_layout *out_L, struct vka_shader **out_cs, struct vka_shader **out_vs);
struct vka_shader *vka_memu_cs_fallback_w32(struct vka_shader *ms, uint64_t keep_mask, int keep_prim_id, int gl);   // replaces a refused Wave64 variant with Wave32
struct vka_shader *vka_memu_by_key(uint64_t key);                // a compute form or vertex shader by its key (the prewarm list), NULL = none
// 0 when the generated vertex shader vs (vka_memu_vs_of) leaves an input of pixel shader fs unwritten, a pipeline Vulkan does not allow (VUID-RuntimeSpirv-OpEntryPoint-08743;
// Qualcomm's driver answers VK_ERROR_UNKNOWN): no mesh draw pairs them, so a prewarm record of the pair is stale (vka_pso.c). 1 otherwise, or when it cannot tell
int vka_memu_vs_feeds(struct vka_shader *vs, struct vka_shader *fs);
// The generic output location carrying BuiltIn PrimitiveId for an emulated mesh's vertex shader (vka_memu_vs_of), or -1 when the mesh does not write PrimitiveId
int vka_memu_primid_loc(struct vka_shader *vs);
// The arena of the submission being recorded (acquired at its first emulated draw: its control words cleared in cb), the records of a batch, the helper passes
int vka_memu_arena(VkCommandBuffer cb, VkBuffer *buf, VkBuffer *ctl, uint32_t *cap_words);   // 0 = none (logged), 2 = taken now (its control words cleared), 1 = the submission's
int vka_memu_batch_cap(void);                                   // the most mesh draws a batch takes now (vka_exec.c memu_walk; 128 unless a batch outgrew the arena)
void vka_memu_retire(uint64_t fence);                            // the arena used since the last call belongs to the submission of fence (signalled)
void vka_memu_retire_ex(uint64_t fence, int signalled, unsigned slot);   // retire with timeline-signal flag and exec slot index for deadlock-free arena waits
int vka_memu_helpers(VkPipeline *setup, VkPipeline *dist, VkPipelineLayout *layout);   // the setup and distribution pipelines, their layout (push descriptors: records, control, arena)
VkPipeline vka_memu_gather_pipeline(void);                     // optional BDA setup, using the ordinary helpers' layout
extern uint64_t vka_memu_n_gather;
void vka_memu_stats(char *b, size_t n);                          // the replay's statistics line part
extern uint64_t vka_memu_n_batches, vka_memu_n_draws, vka_memu_n_splits, vka_memu_n_skip;
