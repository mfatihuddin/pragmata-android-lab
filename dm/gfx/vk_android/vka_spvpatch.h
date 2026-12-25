// SPIR-V rewrites made by the replay at pipeline time (vka_spvpatch.c). Plain C, no Vulkan
#pragma once
#include <stddef.h>
#include <stdint.h>
// The vertex module w (nw words) with the vec4 float Input variables at the locations of umask retyped as uvec4 and those of smask as ivec4, every load of them bit-cast back
// to float: the shader then sees the integer register bits Maxwell's fetch gives an integer format. A malloc'd copy (*out_nw words), or NULL with the reason in err
uint32_t *vka_spv_vin_retype(const uint32_t *w, size_t nw, uint32_t umask, uint32_t smask, size_t *out_nw, char *err, size_t errn);
// Subgroup operations and built-ins rewritten as subgroups of one invocation, for a stage the device runs none in (vka_spvpatch.c). A malloc'd copy (*out_nw words,
// *changed = 1), NULL with err empty when the module has none, NULL with the reason in err when it cannot be rewritten
uint32_t *vka_spv_subgroup_single(const uint32_t *w, size_t nw, size_t *out_nw, int *changed, char *err, size_t errn);
// 1 when module w (nw words) decorates BuiltIn SubgroupId or NumSubgroups: it addresses whole subgroups, which vka_spv_subgroup_single leaves as the device has them
int vka_spv_subgroup_rows(const uint32_t *w, size_t nw);
// A geometry shader's memory writes, counted (the return; -1 with err on failure) and, with out and a count above 0, the module with each of them made only by the run of
// the shader that first claims its primitive in the storage buffer at set 0 binding (zeroed for each draw, a word per primitive), malloc'd (*out_nw words): vka_spvpatch.c
int vka_spv_gs_claim(const uint32_t *w, size_t nw, uint32_t binding, uint32_t **out, size_t *out_nw, char *err, size_t errn);
// A pixel shader's float colour outputs at the locations of umask / smask as unsigned / signed integers of their bits (each store bit-cast), for integer attachments: malloc'd
// (*out_nw words), NULL with the reason in err (vka_spvpatch.c)
uint32_t *vka_spv_fout_retype(const uint32_t *w, size_t nw, uint32_t umask, uint32_t smask, size_t *out_nw, char *err, size_t errn);
// A compute-like module's specialization constants made plain constants, SpecId spec_id taking value, when it reads a subgroup lane built-in (Qualcomm's driver reads the
// lane as 0 in such a module that has any specialization constant): malloc'd (*out_nw words), NULL when there is nothing to do or it cannot (vka_spvpatch.c)
uint32_t *vka_spv_spec_freeze(const uint32_t *w, size_t nw, uint32_t spec_id, uint32_t value, size_t *out_nw);
// The module's float storage images of unknown format at set 0 bindings base + n (n in umask / smask) as images of uint / int sampled type, each read and written texel
// bit-cast, for integer textures bound to them (a formatted surface access moves register bits the texture's format reads): malloc'd (*out_nw words), NULL with the reason in err
uint32_t *vka_spv_img_retype(const uint32_t *w, size_t nw, uint32_t base, uint64_t umask, uint64_t smask, size_t *out_nw, char *err, size_t errn);
// An instanced variant of a vertex or pixel shader: reads of the uniform block at `binding` moved by a per-instance offset (a uint vertex input at `loc`, passed flat to
// the pixel shader), malloc'd (*out_nw words), NULL with the reason in err (vka_spvpatch.c)
uint32_t *vka_spv_instance(const uint32_t *w, size_t nw, uint32_t binding, uint32_t loc, size_t *out_nw, char *err, size_t errn);
// A geometry shader with outputs added for the pixel shader's inputs it does not write, each copied from the vertex shader's output at the same location for the vertex
// emitted (or null when the vertex shader has none): the passthrough copies a shader translated alone lacks (vka_spvpatch.c). A malloc'd copy (*out_nw words; *copied /
// *nulled the locations added); NULL with err empty when the pixel shader reads nothing more, NULL with the reason in err when it cannot be made
uint32_t *vka_spv_gs_link(const uint32_t *gw, size_t gn, const uint32_t *vw, size_t vn, const uint32_t *fw, size_t fn, uint32_t *copied, uint32_t *nulled, size_t *out_nw, char *err, size_t errn);
// A geometry shader that may emit nothing for a primitive made to emit one degenerate primitive instead (Adreno's binning pass; vka_spvpatch.c). NULL with err empty: nothing to do
uint32_t *vka_spv_gs_fill(const uint32_t *w, size_t nw, size_t *out_nw, char *err, size_t errn);
// A pixel shader's colour outputs: the components each location's stores can write (bit c of comp[loc]), for the colour write mask: 0, or -1 when the module is not read
int vka_spv_fout_comps(const uint32_t *w, size_t nw, uint8_t comp[8]);
// Texture-use feedback for the texture pool (vka_spvpatch.c vka_spv_pool_fb): before each read of the pool (a one-index access chain into the sampled-image array at set
// `set` binding `tex_binding`) the module sets bit (id & 31) of word id >> 5 of a storage buffer at set `fb_set` binding `fb_binding`, id the index's low 20 bits: an atomic
// OR when a load finds the bit clear. flags: VKA_PFB_VTX_STORES (the device has vertexPipelineStoresAndAtomics: vertex, tessellation and geometry modules may take it),
// VKA_PFB_EARLY (a pixel shader whose tests can give the same result early gets EarlyFragmentTests: its stores would otherwise move its depth test after shading).
// alpha_spec: the SpecId of the alpha test's function (DMSH_VK_SPEC_ALPHA_FUNC). A malloc'd copy (*out_nw words; *sites the reads given code; *early 0 no mode added,
// 1 added and right for every pipeline without alpha to coverage, 2 added and right only with the alpha test off too); NULL with err empty when the module reads no pool,
// NULL with the reason in err when it cannot take the code (the module is then used as it is: its pool reads report nothing)
// VKA_PFB_RO_BATCH: read the bitmap via a NonWritable alias at set fb_set binding fb_binding+1 (same VkBuffer) and batch same-block checks into one cold atomicOr branch.
enum { VKA_PFB_VTX_STORES = 1, VKA_PFB_EARLY = 2, VKA_PFB_EARLY_ATOMIC = 4, VKA_PFB_EARLY_ALL_RW = 8, VKA_PFB_RO_BATCH = 16 };
uint32_t *vka_spv_pool_fb(const uint32_t *w, size_t nw, uint32_t set, uint32_t tex_binding, uint32_t fb_set, uint32_t fb_binding, unsigned flags, uint32_t alpha_spec, size_t *out_nw, int *sites, int *early, char *err, size_t errn);
// A pixel shader's user inputs moved to other locations, or made constant, for another earlier stage than its own (vka_spvpatch.c vka_spv_input_remap): the input at location
// L < 16 moves to nibble L of map, or with nibble 0xf becomes a Private (0, 0, 0, 1). A malloc'd copy (*out_nw words; *moved / *consts the original locations of each kind);
// NULL with err empty when nothing changes, NULL with the reason in err when it cannot be made
uint32_t *vka_spv_input_remap(const uint32_t *w, size_t nw, uint64_t map, size_t *out_nw, uint32_t *moved, uint32_t *consts, char *err, size_t errn);

// preserve the rounding of arithmetic feeding a translated FragDepth store. NULL if no decorations are needed.
uint32_t *vka_spv_precise_depth(const uint32_t *words, size_t count, size_t *out_count);
// NonUniform on a module's dynamically indexed sampled-image arrays outside the texture pool (set pool_set bindings pool_tex / pool_smp), for the game profile's
// nonuniform_texture_arrays (vka_spvpatch.c vka_spv_nonuniform): only decorations, capabilities and the extension added. A malloc'd copy (*out_nw words), NULL with
// err empty when there is nothing to add, NULL with the reason in err when refused (c->refused). c: sites taken, decorations / capabilities / extension added, dynamic
// chains into the pool and into other arrays left alone
typedef struct { int sites, decorated, caps, ext, pool, skipped, refused; } vka_nu_count;
uint32_t *vka_spv_nonuniform(const uint32_t *w, size_t nw, uint32_t pool_set, uint32_t pool_tex, uint32_t pool_smp, size_t *out_nw, vka_nu_count *c, char *err, size_t errn);
// A module whose only 64-bit integers make physical-storage-buffer pointers from two 32-bit words, rewritten without them for a device that has no shaderInt64 (SPIR-V 1.5:
// OpBitcast from the vector to the pointer). NULL with *changed 0: nothing to do or not this case (the module as it is)
uint32_t *vka_spv_no_int64(const uint32_t *w, size_t nw, size_t *out_nw, int *changed, char *err, size_t errn);
int vka_spv_declares_int64(const uint32_t *w, size_t nw);   // 1 = the module declares the Int64 capability
// Scan a SPIR-V module for VK_EXT_shader_image_atomic_int64 (Int64ImageEXT / R64ui / R64i storage images) and record set-0 bindings that need R64_UINT views.
// Returns 1 on success, 0 on malformed SPIR-V / OOM, -1 if more than 16 distinct R64 bindings are declared.
typedef struct {
    int has_img_atomic_i64;
    int has_prim_id;
    int nr64;
    uint32_t r64_bindings[16];
} vka_spv_i64_info;
int vka_spv_scan_i64_img(const uint32_t *w, size_t nw, vka_spv_i64_info *out);
// Clamp float colour outputs at locations of u11_mask (B10G11R11 / E5B9G9R9: RGB -> [0, u11_hi] or [0, u11_blend_hi]
// when blending is enabled in u11_blend_mask so hardware post-blend addition cannot overflow 64512/65024 to +Inf,
// and A -> [0, 1] so NaN/out-of-range alpha cannot blow up (1 - SRC_ALPHA) * dst) and f16_mask (R16*_SFLOAT: RGBA -> [-65504, 65504])
// via GLSL.std.450 NClamp before each OpStore.
// Returns a malloc'd copy (*out_nw words), NULL with err empty when nothing matches, or NULL with err on failure.
uint32_t *vka_spv_fout_clamp(const uint32_t *w, size_t nw, uint32_t u11_mask, uint32_t u11_blend_mask, uint32_t f16_mask, float u11_hi, float u11_blend_hi, size_t *out_nw, char *err, size_t errn);
// Hoists loop-invariant OpImageQuerySize on global UniformConstant non-array OpTypeImage variables into the entry block of main() when the entry function contains a loop.
// Returns a malloc'd rewritten module (*out_nw words, *hoisted > 0), or NULL with err empty when there is nothing to hoist.
uint32_t *vka_spv_hoist_img_size(const uint32_t *w, size_t nw, size_t *out_nw, int *hoisted, char *err, size_t errn);
// Splits a translator-generated shared Function-scope uint loop-guard counter (incremented and compared < 4096 across >= 2 loops in main(), such as persistent-queue culling
// compute shaders) into one dedicated Function-scope uint variable per loop, reset to 0 at each loop's single pre-header OpBranch. Prevents inner/pre-PQ loops from exhausting
// the outer persistent-queue loop's 4096 budget and leaking active_workers. Returns a malloc'd rewritten module (*out_nw words, *split_loops >= 2), or NULL when not applicable.
uint32_t *vka_spv_pq_guard_split(const uint32_t *w, size_t nw, size_t *out_nw, int *split_loops, char *err, size_t errn);
// Adds a subgroup-uniform consecutive-idle-poll exit guard (max_idle in [16..4095]) to the outer persistent-queue compute loop while leaving the 4096 total-work cap intact.
// Enforces LocalSize X*Y*Z <= max_wg_size (effective minimum subgroup size) so Subgroup == Workgroup (zero intra-workgroup barrier divergence), combines all 4 ballot words (up to
// 128 lanes), and resets the idle counter on every iteration where any lane processes a root item, pops a non-zero ring item, pushes a child item, enters an inner work loop, or retires active_workers.
// Returns a malloc'd rewritten module or NULL.
uint32_t *vka_spv_pq_idle_cap(const uint32_t *w, size_t nw, uint32_t max_idle, uint32_t max_wg_size, size_t *out_nw, int *work_sites, char *err, size_t errn);
// Rewrites read-only raw global-memory (gmem_map) lookup helpers (Form A vk_android_spv and Form B GlobalToStorage) to index direct_entry (DMSH_GMEM_MAP_ENTRIES = 8192)
// in O(1), bypassing the 2 MiB hint and 13-iteration binary-search loop while preserving exact [va_lo, va_hi) OOB->0/sink safety and skipping all write/atomic helpers.
// When bypass_cached != 0, also bypasses the redundant cached-range fast/slow diamond in Form A cached helpers (patching entry OpBranchConditional directly to the single-check
// direct_entry path after verifying fast_lbl is pure and feeds entry_mrg directly), eliminating branch diamonds and dead cached range live values while remaining exact for all
// in-bounds, OOB, and sentinel/uninitialized-cache inputs.
// Returns a malloc'd rewritten module (*out_nw words, *rewritten > 0), or NULL with err empty when no read-only helper matches.
uint32_t *vka_spv_gmem_direct_ex(const uint32_t *w, size_t nw, uint32_t gm_set, uint32_t gm_binding, uint32_t direct_entry, int bypass_cached, size_t *out_nw, int *rewritten, int *cached_bypassed, char *err, size_t errn);
uint32_t *vka_spv_gmem_direct(const uint32_t *w, size_t nw, uint32_t gm_set, uint32_t gm_binding, uint32_t direct_entry, size_t *out_nw, int *rewritten, char *err, size_t errn);
// Rewrites constant-offset 64-bit PhysicalStorageBuffer address arithmetic (manual 32-bit carry (lo+c, hi+carry) -> OpConvertUToPtr) into a shared base OpConvertUToPtr
// plus OpPtrAccessChain (ArrayStride 4), exposing constant byte offsets to NIR/IR3 so Turnip emits native immediate-offset ldg/stg and collapses live 64-bit address pairs.
// Returns a malloc'd rewritten module (*out_nw words, *sites > 0), or NULL with err empty when no sites match.
uint32_t *vka_spv_psb_ptr_chain(const uint32_t *w, size_t nw, size_t *out_nw, int *sites, char *err, size_t errn);
// Defers read-only PhysicalStorageBuffer material struct loads across 3-path uniform/waterfall/bounds-checked blocks (after vka_spv_psb_ptr_chain): replaces N eager
// per-field loads and Function-variable copies with a 4-scalar handle (base_lo, base_hi, valid, size_guard) and emits offset-sorted block-top loads at consumer blocks
// (eliminating DRAM register spills and redundant waterfall/fallback load paths while remaining bit-exact). Requires 0 PSB writes/atomics in the module.
// Returns a malloc'd rewritten module (*out_nw words, *deferred > 0), or NULL with err empty when no eligible group matches.
uint32_t *vka_spv_mat_defer(const uint32_t *w, size_t nw, size_t *out_nw, int *deferred, char *err, size_t errn);
// Rewrites StorageBuffer word-index arithmetic emitted by dmsh_xlate:
//   ((base + dyn + C) - (base & -64)) >> 2  ==>  (((base & 63) + dyn) >> 2) + (C >> 2)
// where base is a 32-bit scalar integer (or identical constant-chain read-only Uniform/UBO load),
// C is a 4-byte aligned non-negative constant <= 1 MiB, and every use of the shifted result
// (following OpBitcast) feeds OpAccessChain / OpInBoundsAccessChain into a StorageBuffer (or
// BufferBlock Uniform) variable. Exposes contiguous constant word offsets (+0,+1,+2,+3) so
// Turnip NIR vectorizes scalar 32-bit isam.v loads into 128-bit xyzw fetches.
// Returns a malloc'd rewritten module (*out_nw words, *sites >= min_sites), or NULL on no-op/error.
uint32_t *vka_spv_sbuf_vec(const uint32_t *w, size_t nw, int min_sites, size_t *out_nw, int *sites, char *err, size_t errn);
// Narrow translator-emitted SharedMemoryFence helpers (OpMemoryBarrier Workgroup, 3400 -> 264 WorkgroupMemory)
// when structurally proven to guard only StorageClass Workgroup accesses. Eliminates spurious global fence.g on Turnip.
uint32_t *vka_spv_tg_fence_narrow(const uint32_t *w, size_t nw, size_t *out_nw, int *narrowed, char *err, size_t errn);
// Narrow dead-result Device-scope RMW atomics (AcquireRelease|UniformMemory 72 -> Release|UniformMemory 68) on
// persistent-queue shaders where order_persistent_queue over-strengthened fire-and-forget status counters.
uint32_t *vka_spv_pq_atomic_rel(const uint32_t *w, size_t nw, size_t *out_nw, int *sites, char *err, size_t errn);
// Mark OpLoopMerge loops with DontUnroll (0x2) on persistent-queue compute shaders to prevent NIR register-pressure
// unroll spikes (promotes 251426e9 & 12a52b68 from 6->8 waves/core on Adreno 830 with zero semantic change).
uint32_t *vka_spv_pq_dont_unroll(const uint32_t *w, size_t nw, size_t *out_nw, int *loops, char *err, size_t errn);
