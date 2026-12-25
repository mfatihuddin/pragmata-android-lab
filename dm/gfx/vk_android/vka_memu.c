// SPDX-FileCopyrightText: Copyright 2026 Hokkaido contributors (the compute mesh emulation: pavelgajdo/Hokkaido #569 per-submission arena, #642 descriptor budget)
// SPDX-FileCopyrightText: Copyright 2026 Banana Native (this port)
// SPDX-License-Identifier: GPL-3.0-or-later
//
// NVN2 task and mesh draws through compute (docs/reference/rendering.md "Mesh draws through compute"), the Vulkan side that is not a draw: each task / mesh shader's
// compute form and vertex shader (made from the library's own modules by vka_memu_spv.c, as derived shaders with keys of their own, so the pipeline cache and the
// prewarm list keep them), the arena the converted modules write into (device-local, one per submission in flight, grown when a submission asked for more), and the
// helper passes (memu/memu_setup.comp, memu/memu_dist.comp). The batches of a pass's draws are vka_draw.c's (vka_memu_draw.inc); the look-ahead that finds them is
// vka_exec.c's memu_scan. GPL-3.0-or-later: see vka_memu_abi.h.
#if defined(__ANDROID__)
#include "vka.h"
#include "vka_memu.h"
#include "vka_memu_abi.h"
#include "vka_memu_fit.h"
#include "vka_memu_helpers_spv.h"
#include "vka_memu_gather_spv.h"
#include "vka_astra_reserve.h"
#include "vka_spvpatch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint64_t vka_memu_n_batches, vka_memu_n_draws, vka_memu_n_splits, vka_memu_n_skip, vka_memu_n_slim;
static _Atomic uint64_t g_memu_n_w64, g_memu_n_w32_fb, g_memu_n_w64_pfb;
extern uint64_t vka_memu_n_cross, vka_memu_n_dropped, vka_memu_n_nbar;   // vka_memu_draw.inc
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static const char *stage_name(int st) { return st == DMSH_VK_STAGE_TS ? "task" : "mesh"; }
// Returns bitmask of permitted dual-meshlet Wave64 modes:
//   0 = off or device cannot launch 64x1x1 compute workgroups
//   1 = lid-based Wave64 only (no subgroup ops / SubgroupLocalInvocationId)
//   3 = lid-based + sgid-based Wave64 (computeFullSubgroups + 64-lane compute subgroup guaranteed)
static int memu_want_w64(void) {
    if (!VKA_ENV("DM_VK_MEMU_WAVE64", 0)) return 0;
    if (V.props.limits.maxComputeWorkGroupInvocations < 64u || V.props.limits.maxComputeWorkGroupSize[0] < 64u) return 0;
    int sg64 = 0;
    if (V.subgroup_full) {
        if ((V.subgroup_req_stages & VK_SHADER_STAGE_COMPUTE_BIT) && V.subgroup_min <= 64u && V.subgroup_max >= 64u) sg64 = 1;
        else if (V.subgroup_size == 64u && V.subgroup_min == 64u && V.subgroup_max == 64u) sg64 = 1;
    }
    return sg64 ? 3 : 1;
}

// ---------- Shaders ----------
static VkShaderModule make_module(const uint32_t *w, size_t n) {
    VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = n * 4, .pCode = w};
    VkShaderModule m = VK_NULL_HANDLE; if (vk.vkCreateShaderModule(V.dev, &ci, NULL, &m)) m = VK_NULL_HANDLE;
    return m;
}
// Full 533/533 Turnip Adreno 830 (ir3) post-MEMU Mesh Shader audit (0 compile errors, 0 STP/LDP spills):
// 522/533 shaders keep identical occupancy/registers while cutting cat5 loads by -28.66% (21,051 -> 15,017).
// These 11 shaders cross an Adreno 830 register-allocation bucket when vectorized loads widen live ranges
// (8->6 waves / 24->32 regs on 8 shaders; 10->8 waves / 19->24 regs on 2; 14->12 waves / 13->16 regs on 1).
static int memu_sbuf_vec_excluded(uint64_t key) {
    switch (key) {
    case 0x2ed7cd320254f57aull: // sites=26, w 14->12, r 13->16
    case 0x4018558ec13a9f59ull: // sites=77, w  8->6,  r 24->32
    case 0x487e6e24b2a8baf1ull: // sites=63, w 10->8,  r 19->24
    case 0x4d1c75b0cb643fa5ull: // sites=77, w  8->6,  r 24->32
    case 0x53a63eb054942e85ull: // sites=76, w  8->6,  r 24->32
    case 0x53d6abc475ac8291ull: // sites=76, w  8->6,  r 24->32
    case 0x57f2ba630d928f6dull: // sites=77, w  8->6,  r 24->32
    case 0x60a964b6798a0a8dull: // sites=76, w  8->6,  r 24->32
    case 0x87f1eb020e0ac6ecull: // sites=77, w  8->6,  r 24->32
    case 0xbc51d8ba213df6c6ull: // sites=63, w 10->8,  r 19->24
    case 0xf9867a33bd8832eeull: // sites=76, w  8->6,  r 24->32
        return 1;
    default:
        return 0;
    }
}
// No mutation of the original MS, its derived entry or the MEMU arena.
static VkShaderModule make_mesh_output(uint64_t key, const uint32_t *o, size_t on, int eligible, int is_ms) {
    if (!o) return VK_NULL_HANDLE;
    uint32_t *candidate = NULL;
    size_t n = 0;
    int family = eligible ? vka_ev_mesh_output(key, o, on, &candidate, &n) : 0;
    const uint32_t *src = family ? candidate : o;
    size_t sn = family ? n : on;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (is_ms && vka_sbuf_vec_gen_mode() >= 3) {
        if (memu_sbuf_vec_excluded(key)) {
            static _Atomic uint64_t g_ms_excl;
            uint64_t nx = atomic_fetch_add(&g_ms_excl, 1) + 1;
            if (nx <= 4)
                VLOG("DM_VK_SBUF_VEC_GEN (MEMU MS): skipped excluded shader %016llx (Adreno 830 IR3 occupancy guard; %llu skipped)",
                     (unsigned long long)key, (unsigned long long)nx);
        } else {
            size_t vn = 0; int ns = 0; char verr[160] = "";
            uint32_t *vec = vka_spv_sbuf_vec(src, sn, 4, &vn, &ns, verr, sizeof verr);
            if (vec) {
                mod = make_module(vec, vn);
                free(vec);
                if (mod) {
                    static _Atomic uint64_t g_ms_mods, g_ms_sites;
                    uint64_t nm = atomic_fetch_add(&g_ms_mods, 1) + 1;
                    uint64_t tot = atomic_fetch_add(&g_ms_sites, (uint64_t)ns) + (uint64_t)ns;
                    if (nm <= 6 || !(nm & (nm - 1)))
                        VLOG("DM_VK_SBUF_VEC_GEN (MEMU MS): %llu modules, %llu SBUF_UBO sites vectorized (shader %016llx: %d sites; DM_VK_SBUF_VEC_GEN=2 off)",
                             (unsigned long long)nm, (unsigned long long)tot, (unsigned long long)key, ns);
                }
            } else if (verr[0]) {
                static _Atomic int ne;
                if (atomic_fetch_add(&ne, 1) < 8)
                    VRED("mesh shader %016llx: DM_VK_SBUF_VEC_GEN failed (%s): keeping scalar indices", (unsigned long long)key, verr);
            }
        }
    }
    if (family) {
        if (!mod) mod = make_module(candidate, n);
        free(candidate);
        if (mod) {
            static _Atomic unsigned hits[2];
            if (atomic_fetch_add(&hits[family - 1], 1) < 12) {
                if (family == 1) VLOG("EVOLUTION Visibility Tile %016llx: %zu -> %zu words", (unsigned long long)key, on, n);
                else VLOG("EVOLUTION Mesh Export %016llx: %zu -> %zu words", (unsigned long long)key, on, n);
            }
            return mod;
        }
        VLOG("EVOLUTION mesh %016llx: rejected module, using original MEMU", (unsigned long long)key);
    }
    return mod ? mod : make_module(o, on);
}
vka_memu_sh *vka_memu_of(vka_shader *s) {
    if (!s || !s->e || (s->e->stage != DMSH_VK_STAGE_TS && s->e->stage != DMSH_VK_STAGE_MS)) return NULL;
    pthread_mutex_lock(&g_mu);
    vka_memu_sh *d = s->memu_d;
    if (d) { pthread_mutex_unlock(&g_mu); return d->state > 0 ? d : NULL; }
    d = calloc(1, sizeof *d); char err[256] = ""; size_t nb = 0;
    uint32_t *w = vka_shader_memu_words(s, &nb, err, sizeof err);
    if (w && vka_memu_layout_of(w, nb / 4, &d->L, err, sizeof err)) {
        d->state = 1;
        // The storage buffers its stage binds and the emulation's two, within the device's limit for one compute stage (Hokkaido #642). And its workgroup
        for (unsigned i = 0; i < s->e->bind_count; i++) if (s->b[i].desc == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) d->nsb += s->b[i].count ? s->b[i].count : 1;
        d->nsb += 2;
        if (d->nsb > V.props.limits.maxPerStageDescriptorStorageBuffers) { snprintf(err, sizeof err, "%u storage buffers with the arena and the records, the device's compute stage takes %u", d->nsb, V.props.limits.maxPerStageDescriptorStorageBuffers); d->state = -1; }
        if (d->L.threads > V.props.limits.maxComputeWorkGroupInvocations) { snprintf(err, sizeof err, "a workgroup of %u invocations", d->L.threads); d->state = -1; }
        d->ce = *s->e; d->ce.stage = DMSH_VK_STAGE_CS; d->ce.key = s->key ^ VKA_MEMU_KEY_CS;
        memset(&d->ve, 0, sizeof d->ve); d->ve.key = s->key ^ VKA_MEMU_KEY_VS; d->ve.stage = DMSH_VK_STAGE_VS;
        d->full_vlocs = 0; for (int k = 0; k < d->L.nvloc; k++) d->full_vlocs |= 1ull << d->L.vloc[k];
    } else d->state = -1;
    free(w);
    if (d->state < 0) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) VRED("%s shader %016llx is not drawn through compute: %s; its draws are skipped", stage_name(s->e->stage), (unsigned long long)s->key, err); }
    else { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VLOG("%s shader %016llx through compute: %u x %u x %u invocations%s", stage_name(s->e->stage), (unsigned long long)s->key, d->L.local[0], d->L.local[1], d->L.local[2],
                                                                     d->L.task ? "" : d->L.indexed ? ", indexed triangles" : d->L.points ? ", points" : ", triangles with per-primitive values"); }
    s->memu_d = d;
    pthread_mutex_unlock(&g_mu);
    return d->state > 0 ? d : NULL;
}
// A derived shader: s's fields, its own entry, key and module (vka_shader_remap's form)
static vka_shader *derive(vka_shader *s, const dmsh_vk_entry *e, VkShaderModule mod, uint8_t kind) {
    vka_shader *v = calloc(1, sizeof *v);
    vka_shader_derive_copy(v, s); memset(v->mods, 0, sizeof v->mods); v->mods[DMSH_VK_MOD_BASE] = mod;
    v->vin = v->fout = NULL; v->img = NULL; v->tex = NULL; v->gslink = NULL; v->gs_claim = VK_NULL_HANDLE; v->inst_bind = 0; v->frz[0] = v->frz[1] = VK_NULL_HANDLE; v->frz_none = 1;
    v->memu_d = NULL; v->memu = kind; v->memu_w64 = 0; v->memu_vlocs = 0; v->memu_pid_loc = -1; v->fs_in_st = 0; v->e = e; v->key = e->key; v->chash = 0;
    if (kind == 2) { v->b = NULL; v->c1_len = 0; }
    return v;
}
static vka_shader *make_cs_variant(vka_shader *s, const dmsh_vk_entry *base_ce, uint64_t key, int gl,
                                  uint64_t keep_mask, int keep_prim_id, int force_w32, int direct_mesh) {
    char err[256] = ""; size_t nb = 0, fn = 0, on = 0;
    int vec4_cs = VKA_ENV("DM_VK_MEMU_CS_VEC4", 0) != 0;
    uint32_t smax = V.props.limits.maxComputeSharedMemorySize;
    // Cap doubled Wave64 SCWorkgroup at half of device LDS (e.g. 16 KiB on 32 KiB Adreno SPs, at most 24 KiB)
    // so >= 2 concurrent 64-lane workgroups per SP remain resident instead of collapsing occupancy to 1.
    uint32_t w64_shm_cap = (smax && (smax / 2u) < 24576u) ? (smax / 2u) : 24576u;
    int want_w64 = (!force_w32 && !direct_mesh && s->e->stage == DMSH_VK_STAGE_MS) ? memu_want_w64() : 0;
    if (want_w64 && w64_shm_cap && (uint64_t)base_ce->shared * 2u > w64_shm_cap) want_w64 = 0;
    int got_w64 = 0;
    uint32_t w64_wg_bytes = 0;
    uint32_t *w = vka_shader_memu_words(s, &nb, err, sizeof err);
    uint32_t *fz = w ? vka_spv_spec_freeze(w, nb / 4, DMSH_VK_SPEC_GL_DEPTH, (uint32_t)gl, &fn) : NULL;   // (folded: Qualcomm's lanes read 0 in a compute module with a specialization constant)
    const uint32_t *src_w = fz ? fz : w;
    size_t src_n = fz ? fn : nb / 4;
    uint32_t *o = w ? vka_memu_cs_mode(src_w, src_n, keep_mask, keep_prim_id, vec4_cs, direct_mesh,
                                       want_w64, w64_shm_cap, &got_w64, &w64_wg_bytes, &on, err, sizeof err) : NULL;
    VkShaderModule mod = make_mesh_output(s->key, o, on, !gl && !got_w64 && !direct_mesh &&
                                            vec4_cs && s->e->stage == DMSH_VK_STAGE_MS,
                                            s->e->stage == DMSH_VK_STAGE_MS);
    // Selective Wave32 fallback if Wave64 shader module creation fails
    if (!mod && got_w64 && w) {
        free(o); o = NULL; on = 0; got_w64 = 0; w64_wg_bytes = 0; err[0] = 0;
        o = vka_memu_cs_slim_ex2(src_w, src_n, keep_mask, keep_prim_id, vec4_cs, 0, w64_shm_cap, &got_w64, &w64_wg_bytes, &on, err, sizeof err);
        mod = o ? make_module(o, on) : VK_NULL_HANDLE;
        if (mod) {
            atomic_fetch_add_explicit(&g_memu_n_w32_fb, 1, memory_order_relaxed);
            static _Atomic int nfb;
            if (atomic_fetch_add(&nfb, 1) < 8) VLOG("mesh shader %016llx: Wave64 module refused, fell back to Wave32", (unsigned long long)s->key);
        }
    }
    free(w); free(fz); free(o);
    if (!mod) {
        if (!direct_mesh) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) VRED("%s shader %016llx: its compute form not made (%s); its draws are skipped", stage_name(s->e->stage), (unsigned long long)s->key, err[0] ? err : "vkCreateShaderModule failed"); }
        return NULL;
    }
    dmsh_vk_entry *e = malloc(sizeof *e); *e = *base_ce; e->key = got_w64 ? (key ^ VKA_MEMU_KEY_W64) : key;
    if (got_w64) {
        e->local[0] = 64u; e->local[1] = 1u; e->local[2] = 1u;
        uint32_t sh2 = e->shared * 2u;
        e->shared = sh2 > w64_wg_bytes ? sh2 : w64_wg_bytes;
        uint64_t n64 = atomic_fetch_add_explicit(&g_memu_n_w64, 1, memory_order_relaxed) + 1;
        if (n64 <= 4) VLOG("mesh shader %016llx -> dual-meshlet Wave64 (64x1x1, mode=%d, shared=%u B; DM_VK_MEMU_WAVE64)", (unsigned long long)s->key, got_w64, e->shared);
    } else if (want_w64) {
        atomic_fetch_add_explicit(&g_memu_n_w32_fb, 1, memory_order_relaxed);
    }
    e->flags &= (uint16_t)~DMSH_VK_F_GL_DEPTH;   // (the depth convention is in the module)
    vka_shader *v = derive(s, e, mod, 1);
    v->memu_w64 = (uint8_t)got_w64;
    return v;
}
static vka_shader *make_vs_variant(vka_shader *s, const dmsh_vk_entry *ve, const vka_memu_layout *L) {
    char err[256] = ""; size_t on = 0;
    int vec4 = (VKA_ENV("DM_VK_MEMU_VEC4", 1) != 0 ? 1 : 0) | (VKA_ENV("DM_VK_MEMU_INTERLEAVED_V4", 0) != 0 ? 2 : 0);
    uint32_t *o = vka_memu_vs_ex(L, vec4, &on, err, sizeof err);
    VkShaderModule mod = o ? make_module(o, on) : VK_NULL_HANDLE; free(o);
    if (!mod) { VRED_ONCE("mesh shader %016llx: the vertex shader of its output not made (%s); its draws are skipped", (unsigned long long)s->key, err[0] ? err : "vkCreateShaderModule failed"); return NULL; }
    vka_shader *v = derive(s, ve, mod, 2);
    memset(v->fcomp, 0xf, sizeof v->fcomp);
    v->memu_vlocs = vka_memu_vs_locs(L);
    v->memu_pid_loc = L->prim_id ? (int8_t)L->prim_id_loc : -1;
    return v;
}
static vka_shader *memu_cs_form(vka_shader *s, int gl, int direct_mesh) {
    vka_memu_sh *d = vka_memu_of(s); if (!d) return NULL;
    if (direct_mesh && (d->L.task || d->L.payload_words)) return NULL;
    gl = gl && (s->e->flags & DMSH_VK_F_GL_DEPTH) ? 1 : 0;
    int form = gl | (direct_mesh ? 2 : 0);
    pthread_mutex_lock(&g_mu); vka_shader *have = d->cs[form]; pthread_mutex_unlock(&g_mu);
    if (have) return have;
    uint64_t key = s->key ^ VKA_MEMU_KEY_CS ^ (gl ? VKA_MEMU_KEY_GL : 0) ^ (direct_mesh ? VKA_MEMU_KEY_DIRECT : 0);
    vka_shader *v = make_cs_variant(s, &d->ce, key, gl, ~0ull, 1, 0, direct_mesh);
    if (!v) return NULL;
    pthread_mutex_lock(&g_mu);
    if (d->cs[form]) { vka_shader *h = d->cs[form]; pthread_mutex_unlock(&g_mu); vk.vkDestroyShaderModule(V.dev, v->mods[DMSH_VK_MOD_BASE], NULL); free((void *)v->e); free(v); return h; }
    d->cs[form] = v; pthread_mutex_unlock(&g_mu);
    return v;
}
vka_shader *vka_memu_cs_of(vka_shader *s, int gl) { return memu_cs_form(s, gl, 0); }
vka_shader *vka_memu_vs_of(vka_shader *s) {
    vka_memu_sh *d = vka_memu_of(s); if (!d || d->L.task) return NULL;
    pthread_mutex_lock(&g_mu); vka_shader *have = d->vs; pthread_mutex_unlock(&g_mu);
    if (have) return have;
    vka_shader *v = make_vs_variant(s, &d->ve, &d->L);
    if (!v) return NULL;
    pthread_mutex_lock(&g_mu);
    if (d->vs) { vka_shader *h = d->vs; pthread_mutex_unlock(&g_mu); vk.vkDestroyShaderModule(V.dev, v->mods[DMSH_VK_MOD_BASE], NULL); free(v); return h; }
    d->vs = v; pthread_mutex_unlock(&g_mu);
    return v;
}
uint64_t vka_memu_fs_mask_ex(vka_shader *fs, int *known, int *reads_prim_id) {
    if (known) *known = 0;
    if (reads_prim_id) *reads_prim_id = 1;
    if (!fs || !fs->e || fs->e->stage != DMSH_VK_STAGE_FS) return 0;
    uint8_t st = __atomic_load_n(&fs->fs_in_st, __ATOMIC_ACQUIRE);
    if (st) {
        int ok = (st == 1 || st == 3);
        if (known) *known = ok;
        if (reads_prim_id) *reads_prim_id = ok ? (st == 3) : 1;
        return ok ? fs->memu_vlocs : 0;
    }
    char err[128]; size_t nb = 0; uint64_t in = 0; int rpid = 1;
    uint32_t *w = vka_shader_memu_words(fs, &nb, err, sizeof err);   // (the pixel shader's base words; their inputs are every module's)
    int ok = w && vka_memu_fs_inputs(w, nb / 4, &in, &rpid);
    free(w);
    if (ok) fs->memu_vlocs = in;
    __atomic_store_n(&fs->fs_in_st, ok ? (rpid ? 3 : 1) : 2, __ATOMIC_RELEASE);
    if (known) *known = ok;
    if (reads_prim_id) *reads_prim_id = ok ? rpid : 1;
    return ok ? in : 0;
}
uint64_t vka_memu_fs_mask(vka_shader *fs, int *known) {
    return vka_memu_fs_mask_ex(fs, known, NULL);
}
int vka_memu_slim_of_ex(vka_shader *ms, uint64_t keep_mask, int keep_prim_id, int gl, int direct_mesh,
                       vka_memu_layout *out_L, vka_shader **out_cs, vka_shader **out_vs) {
    vka_memu_sh *d = vka_memu_of(ms); if (!d || d->L.task) return 0;
    gl = gl && (ms->e->flags & DMSH_VK_F_GL_DEPTH) ? 1 : 0;
    int form = gl | (direct_mesh ? 2 : 0);
    int drop_pid = !keep_prim_id && d->L.prim_id && VKA_ENV("DM_VK_MEMU_SLIM_PRIMID", 0);
    int keep_pid = !drop_pid;
    uint64_t eff = VKA_ENV("DM_VK_MEMU_SLIM", 1) ? (keep_mask & d->full_vlocs) : d->full_vlocs;
    if (eff == d->full_vlocs && keep_pid) {
        *out_L = d->L;
        *out_cs = memu_cs_form(ms, gl, direct_mesh);
        *out_vs = vka_memu_vs_of(ms);
        return *out_cs && *out_vs;
    }
    pthread_mutex_lock(&g_mu);
    int idx = -1;
    for (int i = 0; i < d->nslim; i++) if (d->slim[i].mask == eff && d->slim[i].keep_pid == keep_pid) { idx = i; break; }
    if (idx < 0 && d->nslim < VKA_MEMU_SLIM_MAX) {
        idx = d->nslim++;
        vka_memu_slim *sl = &d->slim[idx];
        memset(sl, 0, sizeof *sl);
        sl->mask = eff;
        sl->keep_pid = keep_pid;
        vka_memu_layout_slim_ex(&d->L, eff, keep_pid, &sl->L);
        uint64_t salt = ((eff + 1ull) ^ (drop_pid ? 0x517cc1b727220a95ull : 0ull)) * 0x9e3779b97f4a7c15ull;
        sl->ce = d->ce; sl->ce.key = ms->key ^ VKA_MEMU_KEY_CS ^ salt;
        sl->ve = d->ve; sl->ve.key = ms->key ^ VKA_MEMU_KEY_VS ^ salt;
        static _Atomic int nlog;
        if (atomic_fetch_add(&nlog, 1) < 16)
            VLOG("mesh shader %016llx slimmed (keep %#llx pid=%d): %d -> %d vlocs, vw %u -> %u, idx %d -> %d (%s)",
                 (unsigned long long)ms->key, (unsigned long long)eff, keep_pid, d->L.nvloc, sl->L.nvloc, d->L.vw, sl->L.vw, d->L.indexed, sl->L.indexed,
                 drop_pid ? "DM_VK_MEMU_SLIM_PRIMID" : "DM_VK_MEMU_SLIM");
    }
    if (idx < 0) {
        pthread_mutex_unlock(&g_mu);
        *out_L = d->L; *out_cs = memu_cs_form(ms, gl, direct_mesh); *out_vs = vka_memu_vs_of(ms);
        return *out_cs && *out_vs;
    }
    vka_memu_slim *sl = &d->slim[idx];
    vka_shader *cs = sl->cs[form], *vs = sl->vs;
    vka_memu_layout L = sl->L;
    dmsh_vk_entry base_ce = sl->ce;
    const dmsh_vk_entry *ve_ptr = &sl->ve;
    pthread_mutex_unlock(&g_mu);
    if (!cs) {
        uint64_t key = base_ce.key ^ (gl ? VKA_MEMU_KEY_GL : 0) ^ (direct_mesh ? VKA_MEMU_KEY_DIRECT : 0);
        vka_shader *v = make_cs_variant(ms, &base_ce, key, gl, eff, keep_pid, 0, direct_mesh);
        if (!v) return 0;
        pthread_mutex_lock(&g_mu);
        if (sl->cs[form]) { cs = sl->cs[form]; pthread_mutex_unlock(&g_mu); vk.vkDestroyShaderModule(V.dev, v->mods[DMSH_VK_MOD_BASE], NULL); free((void *)v->e); free(v); }
        else { sl->cs[form] = cs = v; pthread_mutex_unlock(&g_mu); }
    }
    if (!vs) {
        vka_shader *v = make_vs_variant(ms, ve_ptr, &L);
        if (!v) return 0;
        pthread_mutex_lock(&g_mu);
        if (sl->vs) { vs = sl->vs; pthread_mutex_unlock(&g_mu); vk.vkDestroyShaderModule(V.dev, v->mods[DMSH_VK_MOD_BASE], NULL); free(v); }
        else { sl->vs = vs = v; pthread_mutex_unlock(&g_mu); }
    }
    vka_memu_n_slim++;
    *out_L = L; *out_cs = cs; *out_vs = vs;
    return 1;
}
int vka_memu_slim_of(vka_shader *ms, uint64_t keep_mask, int gl, vka_memu_layout *out_L, vka_shader **out_cs, vka_shader **out_vs) {
    return vka_memu_slim_of_ex(ms, keep_mask, 1, gl, 0, out_L, out_cs, out_vs);
}
vka_shader *vka_memu_cs_fallback_w32(vka_shader *ms, uint64_t keep_mask, int keep_prim_id, int gl) {
    vka_memu_sh *d = vka_memu_of(ms); if (!d || d->L.task) return NULL;
    gl = gl && (ms->e->flags & DMSH_VK_F_GL_DEPTH) ? 1 : 0;
    int drop_pid = !keep_prim_id && d->L.prim_id && VKA_ENV("DM_VK_MEMU_SLIM_PRIMID", 0);
    int keep_pid = !drop_pid;
    uint64_t eff = VKA_ENV("DM_VK_MEMU_SLIM", 1) ? (keep_mask & d->full_vlocs) : d->full_vlocs;
    vka_memu_slim *sl = NULL;
    dmsh_vk_entry base_ce = d->ce;
    pthread_mutex_lock(&g_mu);
    if (eff != d->full_vlocs || !keep_pid) {
        for (int i = 0; i < d->nslim; i++) if (d->slim[i].mask == eff && d->slim[i].keep_pid == keep_pid) { sl = &d->slim[i]; break; }
        if (sl) {
            if (sl->cs[gl] && !sl->cs[gl]->memu_w64) { vka_shader *h = sl->cs[gl]; pthread_mutex_unlock(&g_mu); return h; }
            base_ce = sl->ce;
        }
    }
    if (!sl && d->cs[gl] && !d->cs[gl]->memu_w64) { vka_shader *h = d->cs[gl]; pthread_mutex_unlock(&g_mu); return h; }
    pthread_mutex_unlock(&g_mu);
    uint64_t key = base_ce.key ^ (gl ? VKA_MEMU_KEY_GL : 0);
    vka_shader *v = make_cs_variant(ms, &base_ce, key, gl, sl ? eff : ~0ull, sl ? keep_pid : 1, 1, 0);
    if (!v) return NULL;
    pthread_mutex_lock(&g_mu);
    vka_shader **slot = sl ? &sl->cs[gl] : &d->cs[gl];
    vka_shader **ref = sl ? &sl->cs_w64_refused[gl] : &d->cs_w64_refused[gl];
    if (*slot && !(*slot)->memu_w64) {
        vka_shader *h = *slot;
        pthread_mutex_unlock(&g_mu);
        vk.vkDestroyShaderModule(V.dev, v->mods[DMSH_VK_MOD_BASE], NULL); free((void *)v->e); free(v);
        return h;
    }
    if (!*ref) *ref = *slot;
    *slot = v;
    pthread_mutex_unlock(&g_mu);
    uint64_t n = atomic_fetch_add_explicit(&g_memu_n_w64_pfb, 1, memory_order_relaxed) + 1;
    if (n <= 8) VLOG("mesh shader %016llx: Wave64 pipeline refused, fell back to Wave32", (unsigned long long)ms->key);
    return v;
}
vka_shader *vka_memu_by_key(uint64_t key) {
    static const uint64_t tag[] = {
        VKA_MEMU_KEY_CS,
        VKA_MEMU_KEY_CS ^ VKA_MEMU_KEY_GL,
        VKA_MEMU_KEY_CS ^ VKA_MEMU_KEY_W64,
        VKA_MEMU_KEY_CS ^ VKA_MEMU_KEY_GL ^ VKA_MEMU_KEY_W64,
        VKA_MEMU_KEY_VS,
        VKA_MEMU_KEY_CS ^ VKA_MEMU_KEY_DIRECT,
        VKA_MEMU_KEY_CS ^ VKA_MEMU_KEY_DIRECT ^ VKA_MEMU_KEY_GL,
    };
    int w64 = memu_want_w64();
    for (unsigned i = 0; i < sizeof(tag) / sizeof(tag[0]); i++) {
        if ((i == 2 || i == 3) && !w64) continue;
        if (i >= 5 && !vka_astra_mesh_enabled()) continue;
        uint64_t k = key ^ tag[i];
        if (!vka_shader_lib_has(k)) continue;
        vka_shader *s = vka_shader_by_key(k); if (!s || !s->e || s->e->stage < DMSH_VK_STAGE_TS) continue;
        vka_shader *r = (i == 4) ? vka_memu_vs_of(s) : memu_cs_form(s, i == 1 || i == 3 || i == 6, i >= 5);
        if (r && r->key == key) return r;
    }
    return NULL;
}

int vka_memu_vs_feeds(vka_shader *vs, vka_shader *fs) {
    if (!vs || vs->memu != 2 || !fs || !fs->e || fs->e->stage != DMSH_VK_STAGE_FS) return 1;
    int known = 0, rpid = 0;
    uint64_t in = vka_memu_fs_mask_ex(fs, &known, &rpid);
    if (!known) return 1;
    if (rpid && vs->memu_pid_loc < 0) return 0;
    return !(in & ~vs->memu_vlocs);
}
int vka_memu_primid_loc(vka_shader *vs) {
    if (!vs || vs->memu != 2) return -1;
    return (int)vs->memu_pid_loc;
}

// ---------- The arena ----------
// One per submission in flight: taken at the submission's first emulated batch (its counter cleared in the command buffer), given the submission's fence at its commit
// (vka_memu_retire), free again once that fence is done. Each batch hands it out from its start (vka_memu_draw.inc memu_restart, DM_VK_MESH_EMU_RESET), so it holds the
// largest batch, not the whole submission. Its control words are host-visible: before reuse, the most a batch of the last submission asked for is read, and an arena
// that was too small is made again larger (to DM_VK_MESH_EMU_MB, default 256 MiB, and the device's maxStorageBufferRange, 128 MiB on Turnip; it starts at 16 MiB)
enum { NARENA = 6 };
// The most mesh draws a batch takes (vka_exec.c memu_walk; at most VKA_MEMU_ORDER_MAX, 128). One batch's output can still pass the arena's limit (a Hyrule Field
// batch of Ocarina of Time asked 128.5 MiB on Turnip, whose maxStorageBufferRange is 128 MiB): when a batch of the last submission asked for more than the arena
// at its limit, the next batches take half as many draws (down to 8), and after 64 submissions whose largest batch used at most a third of the limit they may
// take twice as many again, but never again as many as the size that outgrew it, for the rest of the run (the phone: back at 128 after a few seconds, the same
// Hyrule Field batches outgrew it again). DM_VK_MESH_EMU_BATCH=<n> (live) fixes it instead
static _Atomic int g_bcap = 128; static int g_bcap_calm, g_bceil = 128;
int vka_memu_batch_cap(void) {
    int f = VKA_ENV("DM_VK_MESH_EMU_BATCH", 0);
    if (f > 0) return f < 128 ? f : 128;
    return atomic_load_explicit(&g_bcap, memory_order_relaxed);
}
static void bcap_after(uint64_t asked, uint32_t maxw, int used) {   // the largest batch of a submission that ended (made with batches of at most used draws), against the arena's limit (words)
    int c = atomic_load_explicit(&g_bcap, memory_order_relaxed);
    if (asked > maxw) {
        // Halved from the size that submission was made with, not from the current one: the submissions still in flight when the first overflow is read
        // were made with the old size and report the same overflow (the phone: four in two seconds took 128 down to 8)
        int n = used / 2 > 8 ? used / 2 : 8;
        g_bcap_calm = 0;
        if (n < c) { atomic_store(&g_bcap, n); if (g_bceil > n) g_bceil = n;
            VLOG("mesh draws through compute: a batch of at most %d draws asked for %.1f MiB, more than the arena's %u MiB: batches take at most %d draws now, for the rest of the run (DM_VK_MESH_EMU_BATCH)", used, asked / 262144.0, maxw >> 18, n); }
    } else if (c < g_bceil && asked * 3 <= maxw && ++g_bcap_calm >= 64) {
        g_bcap_calm = 0; atomic_store(&g_bcap, c * 2);
        VLOG("mesh draws through compute: 64 submissions with every batch within a third of the arena's %u MiB: batches take at most %d draws again", maxw >> 18, c * 2);
    } else if (asked * 3 > maxw) g_bcap_calm = 0;
}
typedef struct { VkBuffer buf, ctl; VkDeviceMemory mem, cmem; volatile uint32_t *cp; uint32_t words, low_streak; uint64_t fence, last, grew_32_to_48; vka_memu_peak recent; int used, bcap, signalled; unsigned slot; } arena;   // bcap: the batch size its submission was made with
static arena g_ar[NARENA]; static int g_cur = -1; static uint64_t g_acq;
// At most one arena can be held past the existing shrink threshold (16 MiB).
static arena *g_warm_arena;
static void arena_free(arena *a) {
    if (g_warm_arena == a) g_warm_arena = NULL;
    a->grew_32_to_48 = 0;
    a->recent = (vka_memu_peak){0};
    if (a->buf) {
        vk.vkDestroyBuffer(V.dev, a->buf, NULL);
        vk.vkFreeMemory(V.dev, a->mem, NULL);
        atomic_fetch_add_explicit(&vka_seg_gen, 1, memory_order_release);   // invalidate buf_bda cache on reused VkBuffer handles
    }
    a->buf = VK_NULL_HANDLE; a->mem = VK_NULL_HANDLE; a->words = 0;
}
static int arena_make(arena *a, uint32_t words) {
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (VkDeviceSize)words * 4, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | (V.db_on ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0)};
    if (vk.vkCreateBuffer(V.dev, &bi, NULL, &a->buf)) { a->buf = VK_NULL_HANDLE; return 0; }
    VkMemoryRequirements mr; vk.vkGetBufferMemoryRequirements(V.dev, a->buf, &mr);
    uint32_t t = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0); if (t == UINT32_MAX) t = vka_mem_type(mr.memoryTypeBits, 0, 0);
    VkMemoryAllocateFlagsInfo afi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = V.db_on ? &afi : NULL, .allocationSize = mr.size, .memoryTypeIndex = t};
    if (t == UINT32_MAX || vk.vkAllocateMemory(V.dev, &ai, NULL, &a->mem) || vk.vkBindBufferMemory(V.dev, a->buf, a->mem, 0)) {
        if (a->mem) vk.vkFreeMemory(V.dev, a->mem, NULL); vk.vkDestroyBuffer(V.dev, a->buf, NULL); a->buf = VK_NULL_HANDLE; a->mem = VK_NULL_HANDLE; return 0; }
    a->words = words; vka_mem_grew(mr.size);
    if (!a->ctl) {
        VkBufferCreateInfo ci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = VKA_MEMU_CTL_WORDS * 4, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | (V.db_on ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0)};
        if (vk.vkCreateBuffer(V.dev, &ci, NULL, &a->ctl)) { a->ctl = VK_NULL_HANDLE; arena_free(a); return 0; }
        vk.vkGetBufferMemoryRequirements(V.dev, a->ctl, &mr);
        t = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
        VkMemoryAllocateInfo ci2 = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = V.db_on ? &afi : NULL, .allocationSize = mr.size, .memoryTypeIndex = t}; void *p = NULL;
        if (t == UINT32_MAX || vk.vkAllocateMemory(V.dev, &ci2, NULL, &a->cmem) || vk.vkBindBufferMemory(V.dev, a->ctl, a->cmem, 0) || vk.vkMapMemory(V.dev, a->cmem, 0, VK_WHOLE_SIZE, 0, &p)) {
            if (a->cmem) vk.vkFreeMemory(V.dev, a->cmem, NULL); vk.vkDestroyBuffer(V.dev, a->ctl, NULL); a->ctl = VK_NULL_HANDLE; a->cmem = VK_NULL_HANDLE; arena_free(a); return 0; }
        a->cp = p; a->cp[VKA_MEMU_CTL_COUNTER] = a->cp[VKA_MEMU_CTL_ASKED] = 0;
    }
    return 1;
}
int vka_memu_arena(VkCommandBuffer cb, VkBuffer *buf, VkBuffer *ctl, uint32_t *cap) {
    if (vka_hung()) return 0;
    int fresh = 0;
    if (g_cur < 0) {
        uint64_t done = vka_done(); int k = -1;
        for (int i = 0; i < NARENA && k < 0; i++) if (g_ar[i].buf && !g_ar[i].used && g_ar[i].fence <= done) k = i;
        for (int i = 0; i < NARENA && k < 0; i++) if (!g_ar[i].buf) k = i;
        if (k < 0 && !vka_hung()) {
            // All NARENA arenas are in flight (e.g. DM_VK_EXEC_SLOTS > 8): wait on the oldest already-submitted arena
            // without raising NARENA (keeps GPU arena RAM bounded) and without waiting on an unsignalled timeline value
            // (which would deadlock a parked vka_qsched queue: use its slot's VkFence instead).
            int ws = -1, wu = -1;
            for (int i = 0; i < NARENA; i++) {
                if (!g_ar[i].buf || g_ar[i].used) continue;
                if (g_ar[i].signalled) {
                    if (ws < 0 || g_ar[i].fence < g_ar[ws].fence) ws = i;
                } else {
                    if (wu < 0 || g_ar[i].fence < g_ar[wu].fence) wu = i;
                }
            }
            if (ws >= 0) {
                uint64_t wf = g_ar[ws].fence;
                vka_wait_done(wf, vka_hang_ns());
                done = vka_done();
                if (wf <= done) k = ws;
            } else if (wu >= 0) {
                if (vka_exec_wait_slot_vf(g_ar[wu].slot, g_ar[wu].fence)) {
                    g_ar[wu].fence = 0; g_ar[wu].signalled = 0;
                    done = vka_done();
                    k = wu;
                }
            }
            if (k >= 0) {
                static _Atomic int nw;
                if (atomic_fetch_add(&nw, 1) < 8)
                    VLOG("mesh draws through compute: waited for arena %d (%s) instead of skipping mesh draws", k, ws >= 0 ? "timeline" : "slot-fence");
            }
        }
        if (vka_hung()) return 0;
        if (k < 0) { VRED_ONCE("mesh draws through compute: more than %d submissions in flight with them; the draws of this one are skipped", NARENA); return 0; }
        uint32_t maxw = (uint32_t)((uint64_t)VKA_ENV("DM_VK_MESH_EMU_MB", 256) << 18);
        uint32_t rng = V.props.limits.maxStorageBufferRange / 4, byrng = rng && maxw > rng;
        if (byrng) maxw = rng;   // bound whole as a storage buffer
        int ram_next_memu = VKA_ENV("DM_VK_RAM_NEXT", 1) && VKA_ENV("DM_VK_RAM_NEXT_MEMU", 1);
        int use_policy = VKA_ENV("DM_VK_MEMU_ARENA_POLICY", ram_next_memu ? 1 : 0) != 0;
        int no_overflow = use_policy && VKA_ENV("DM_VK_MEMU_NO_OVERFLOW", 1) != 0;
        int peaks = use_policy && VKA_ENV("DM_VK_ASTRA_MEMU_PEAK", 0);
        uint32_t avail_mib = use_policy ? vka_tex_avail_mib() : 0;
        static vka_memu_demand g_demand;
        uint32_t recent_asked = no_overflow ? vka_memu_demand_recent(&g_demand, g_acq) : 0;
        if (g_ar[k].buf && VKA_ENV("DM_VK_MEMU_ARENA_FIT", 0)) {
            vka_memu_fit_arena retired[NARENA] = {0};
            for (int i = 0; i < NARENA; i++) {
                const arena *slot = &g_ar[i];
                if (slot->buf && slot->cp && !slot->used && slot->fence && slot->fence <= done)
                    retired[i] = (vka_memu_fit_arena){slot->words, slot->cp[VKA_MEMU_CTL_ASKED], slot->last};
            }
            if (retired[k].words) k = vka_memu_pick_fit_win_ex(retired, NARENA, k, maxw, g_acq, use_policy ? 32 : 16, recent_asked);
        }
        int primary = -1, companion = -1;
        if (use_policy) {
            for (int i = 0; i < NARENA; i++) {
                if (!g_ar[i].buf) continue;
                if (primary < 0 || g_ar[i].words > g_ar[primary].words ||
                    (g_ar[i].words == g_ar[primary].words && g_ar[i].last > g_ar[primary].last))
                    primary = i;
            }
            for (int i = 0; i < NARENA; i++) {
                if (i == primary || !g_ar[i].buf) continue;
                if (companion < 0 || g_ar[i].last > g_ar[companion].last)
                    companion = i;
            }
        }
        arena *a = &g_ar[k];
        uint64_t prev_age = (a->buf && a->last && g_acq >= a->last) ? (g_acq - a->last) : UINT64_MAX;
        int newer_live = 0;
        if (use_policy && a->buf) {
            for (int i = 0; i < NARENA; i++)
                if (i != k && g_ar[i].buf && (g_ar[i].used || g_ar[i].last > a->last)) newer_live++;
        }
        static uint64_t g_ar_grows, g_ar_shrinks, g_ar_idle_freed, g_ar_pregrows;
        // Arenas left idle (not taken for ARENA_IDLE submissions: burst of submissions in flight) give their GPU memory back
        enum { ARENA_IDLE = 256 };
        int idle = VKA_ENV("DM_VK_MESH_EMU_IDLE", ARENA_IDLE);
        g_acq++; a->last = g_acq;
        if (idle > 0) for (int i = 0; i < NARENA; i++) {
            arena *o = &g_ar[i];
            if (i == k || !o->buf || o->used || o->fence > done) continue;
            int orole = i == primary ? 0 : (i == companion ? 1 : 2);
            uint64_t o_idle = use_policy ? (uint64_t)vka_memu_eval_policy_role(o->words, orole, avail_mib, maxw).idle_subs : (uint64_t)idle;
            if (g_acq - o->last < o_idle) continue;
            g_ar_idle_freed++;
            static _Atomic int nl; if (atomic_fetch_add(&nl, 1) < 16) VLOG("mesh draws through compute: arena %d not used for %llu submissions: its %.0f MiB freed", i, (unsigned long long)o_idle, o->words / 262144.0);
            arena_free(o);
        }
        uint32_t want = maxw < (4u << 20) ? maxw : (4u << 20);   // words: up to 16 MiB to start
        uint32_t fallback_w = 0;
        static uint32_t g_peak_asked;
        static uint64_t g_peak_acq;
        if (a->buf && a->cp) {
            uint32_t cur_asked = a->cp[VKA_MEMU_CTL_ASKED];
            vka_memu_demand_note(&g_demand, g_acq, cur_asked);
            if (no_overflow) recent_asked = vka_memu_demand_recent(&g_demand, g_acq);
            if (peaks && a->words == (48u << 18)) {
                vka_memu_crossing(&a->recent, g_acq, cur_asked);
                if (avail_mib < 832 || a->recent.quiet >= 192) a->recent.retained = 0;
            } else a->recent = (vka_memu_peak){0};
            if (cur_asked) {
                if (g_acq - g_peak_acq >= VKA_MEMU_DEMAND_HOLD_SUBS || cur_asked >= g_peak_asked) {
                    g_peak_asked = cur_asked;
                    g_peak_acq = g_acq;
                }
            }
            bcap_after(cur_asked, maxw, a->bcap ? a->bcap : 128);   // (the submission that used this arena last is done: its fence was reached)
        } else if (no_overflow) {
            uint32_t pre = vka_memu_pregrow_words(want, recent_asked, k == primary, k == companion, 1, avail_mib, maxw);
            if (pre > want) {
                fallback_w = want;
                want = pre;
                g_ar_pregrows++;
                static _Atomic int np;
                if (atomic_fetch_add(&np, 1) < 16)
                    VLOG("mesh draws through compute: seeding fresh arena %d at %.0f MiB for recent %.1f MiB demand (avail=%u MiB, DM_VK_MEMU_NO_OVERFLOW)",
                         k, want / 262144.0, recent_asked / 262144.0, avail_mib);
            }
        }
        if (a->buf && a->cp && a->cp[VKA_MEMU_CTL_ASKED] > a->words && a->words < maxw) {   // the last submission asked for more: larger, up to the limit
            uint64_t asked = a->cp[VKA_MEMU_CTL_ASKED], w = a->words;
            if (use_policy) { w = vka_memu_quantize_words(asked, maxw); if (w <= a->words) w = maxw; }
            else { while (w < asked && w < maxw) w *= 2; if (w > maxw) w = maxw; }
            g_ar_grows++;
            VLOG("mesh draws through compute: a batch asked for %.1f MiB of arena, it had %.1f: now %.1f MiB (at most %u MiB: %s)", asked / 262144.0, a->words / 262144.0, w / 262144.0, maxw >> 18,
                 byrng ? "the device's maxStorageBufferRange" : "DM_VK_MESH_EMU_MB");
            int grew_32_to_48 = a->words == (32u << 18) && w == (48u << 18);
            arena_free(a); a->low_streak = 0; want = (uint32_t)w;
            if (use_policy && grew_32_to_48) a->grew_32_to_48 = g_acq;
            if (peaks && want == (48u << 18)) vka_memu_crossing(&a->recent, g_acq, (uint32_t)asked);
        } else if (a->buf && a->cp && a->cp[VKA_MEMU_CTL_ASKED] > a->words) { a->low_streak = 0; VRED_ONCE("mesh draws through compute: a batch asked for %.1f MiB of arena, more than %u MiB (%s): some mesh workgroups were not drawn",
                                                                                     a->cp[VKA_MEMU_CTL_ASKED] / 262144.0, maxw >> 18, byrng ? "the device's maxStorageBufferRange" : "DM_VK_MESH_EMU_MB"); }
        else if (a->buf) {
            uint64_t asked = a->cp ? a->cp[VKA_MEMU_CTL_ASKED] : 0;
            if (use_policy) {
                int ring3 = vka_memu_is_ring3(k, primary, companion, avail_mib, prev_age, newer_live);
                int active_ring = no_overflow && vka_memu_is_active_ring(k, primary, companion, avail_mib, prev_age, newer_live);
                uint32_t pre = no_overflow ? vka_memu_pregrow_words(a->words, recent_asked, k == primary, k == companion, active_ring, avail_mib, maxw) : 0;
                if (pre > a->words) {
                    fallback_w = a->words;
                    g_ar_pregrows++;
                    static _Atomic int np;
                    if (atomic_fetch_add(&np, 1) < 16)
                        VLOG("mesh draws through compute: pre-growing arena %d %.0f -> %.0f MiB for recent %.1f MiB demand (avail=%u MiB, DM_VK_MEMU_NO_OVERFLOW)",
                             k, a->words / 262144.0, pre / 262144.0, recent_asked / 262144.0, avail_mib);
                    arena_free(a); a->low_streak = 0; want = pre;
                } else {
                    int krole = k == primary ? 0 : ((k == companion || ring3 || active_ring) ? 1 : 2);
                    vka_memu_policy pol = vka_memu_eval_policy_role(a->words, krole, avail_mib, maxw);
                    uint64_t peak_age = g_acq >= g_peak_acq ? g_acq - g_peak_acq : 0;
                    uint32_t demand_floor = no_overflow
                        ? vka_memu_ring_floor_words(recent_asked, k == primary, k == companion, active_ring, avail_mib, maxw)
                        : (k == primary
                            ? vka_memu_demand_floor(g_peak_asked, peak_age, avail_mib, maxw)
                            : (k == companion ? vka_memu_companion_demand_floor(g_peak_asked, peak_age, avail_mib, maxw)
                                              : (ring3 ? vka_memu_ring3_demand_floor(g_peak_asked, peak_age, avail_mib, maxw) : 0)));
                    if (VKA_ENV("DM_VK_MESH_EMU_SHRINK", 1) && a->words > (4u << 20) && pol.next_words < a->words &&
                        pol.next_words >= demand_floor && asked <= pol.low_limit) {
                        if (a->low_streak < pol.need_subs) a->low_streak++;
                        int hold = a->low_streak >= pol.need_subs && a->words <= maxw && a->grew_32_to_48 &&
                                   (!g_warm_arena || g_warm_arena == a) &&
                                   vka_memu_warm_32_to_48(a->words, pol.next_words, avail_mib, (uint32_t)asked,
                                                         g_acq - a->grew_32_to_48);
                        if (hold) g_warm_arena = a;
                        if (peaks && !hold && a->low_streak >= pol.need_subs && a->words <= maxw) {
                            // Only CPU history is read for other slots, never their in-flight control words.
                            unsigned others = 0;
                            for (int i = 0; i < NARENA; ++i)
                                if (i != k && g_ar[i].recent.retained) ++others;
                            hold = vka_memu_retain_peak(&a->recent, g_acq, avail_mib, a->words, pol.next_words, others);
                        }
                        if (a->low_streak >= pol.need_subs && !hold) {
                            g_ar_shrinks++;
                            static _Atomic int nsh;
                            if (atomic_fetch_add(&nsh, 1) < 32) VLOG("mesh draws through compute: arena %d (%s, avail=%u MiB) used <= %.1f MiB for %u submissions: shrinking %.0f -> %.0f MiB (DM_VK_MEMU_ARENA_POLICY)", k, k == primary ? "primary" : (k == companion ? "companion" : ((ring3 || active_ring) ? "ring" : "excess")), avail_mib, pol.low_limit / 262144.0, pol.need_subs, a->words / 262144.0, pol.next_words / 262144.0);
                            arena_free(a); a->low_streak = 0; want = pol.next_words;
                        } else want = a->words;
                    } else { a->low_streak = 0; want = a->words; }
                }
            } else {
                int sh_subs = VKA_ENV("DM_VK_MESH_EMU_SHRINK_SUBS", 128);
                if (sh_subs < 16) sh_subs = 16;
                uint32_t need_subs = (a->words >= (16u << 20) && sh_subs > 64) ? 64u : (uint32_t)sh_subs;
                if (VKA_ENV("DM_VK_MESH_EMU_SHRINK", 1) && a->words > (4u << 20) && asked <= a->words / 4) {
                    if (++a->low_streak >= need_subs) {
                        uint32_t nw = a->words / 2; if (nw < (4u << 20)) nw = 4u << 20;
                        static _Atomic int nsh;
                        if (atomic_fetch_add(&nsh, 1) < 32) VLOG("mesh draws through compute: arena %d used <= 25%% for %u submissions: shrinking %.0f -> %.0f MiB (DM_VK_MESH_EMU_SHRINK)", k, need_subs, a->words / 262144.0, nw / 262144.0);
                        arena_free(a); a->low_streak = 0; want = nw;
                    } else want = a->words;
                } else { a->low_streak = 0; want = a->words; }
            }
        }
        if (!a->buf && !arena_make(a, want)) {
            if (!fallback_w || !arena_make(a, fallback_w)) {
                VRED_ONCE("mesh draws through compute: no arena of %.0f MiB; the mesh draws are skipped", want / 262144.0);
                return 0;
            }
        }
        if (g_acq == 256 || !(g_acq & 4095)) {
            int nlive = 0; uint64_t live_w = 0;
            for (int i = 0; i < NARENA; i++) if (g_ar[i].buf) { nlive++; live_w += g_ar[i].words; }
            VLOG("ASTRA STREAM ARENA: acq=%llu live=%d (%.0f MiB) grows=%llu pregrows=%llu shrinks=%llu idle_freed=%llu avail=%u MiB",
                 (unsigned long long)g_acq, nlive, live_w / 262144.0,
                 (unsigned long long)g_ar_grows, (unsigned long long)g_ar_pregrows, (unsigned long long)g_ar_shrinks,
                 (unsigned long long)g_ar_idle_freed, avail_mib);
        }
        a->used = 1; g_cur = k; fresh = 1; a->bcap = vka_memu_batch_cap();
        vk.vkCmdFillBuffer(cb, a->ctl, 0, VKA_MEMU_CTL_WORDS * 4, 0);   // (outside a pass; the batch's barrier after it)
    }
    arena *a = &g_ar[g_cur]; *buf = a->buf; *ctl = a->ctl; *cap = a->words;
    return fresh ? 2 : 1;
}
void vka_memu_retire_ex(uint64_t fence, int signalled, unsigned slot) {
    if (g_cur >= 0) {
        g_ar[g_cur].fence = fence;
        g_ar[g_cur].signalled = signalled;
        g_ar[g_cur].slot = slot;
        g_ar[g_cur].used = 0;
        g_cur = -1;
    }
}
void vka_memu_retire(uint64_t fence) { vka_memu_retire_ex(fence, 1, 0); }

// CAND95-RAM-NEXT: proactively release idle, fence-completed secondary MEMU arenas under memory pressure.
// Called exclusively on the replay thread outside any open mesh batch (g_cur < 0); keeps the primary arena intact.
uint64_t vka_memu_trim_cold(uint32_t band) {
    if (!band || g_cur >= 0 || vka_hung()) return 0;
    if (!VKA_ENV("DM_VK_RAM_NEXT", 1) || !VKA_ENV("DM_VK_RAM_NEXT_MEMU", 1)) return 0;
    int primary = -1;
    for (int i = 0; i < NARENA; i++) {
        if (!g_ar[i].buf) continue;
        if (primary < 0 || g_ar[i].words > g_ar[primary].words ||
            (g_ar[i].words == g_ar[primary].words && g_ar[i].last > g_ar[primary].last))
            primary = i;
    }
    if (primary < 0) return 0;
    // Also preserve one active secondary arena (for double-buffered frames in flight) so
    // RAM NEXT does not free it every 0.1-0.3s and trigger 16->24->32->48 MiB allocation storms.
    int secondary = -1;
    for (int i = 0; i < NARENA; i++) {
        if (i == primary || !g_ar[i].buf) continue;
        if (secondary < 0 || g_ar[i].last > g_ar[secondary].last) secondary = i;
    }
    uint64_t done = vka_done();
    uint64_t idle_need = band >= 3 ? 96ull : (band >= 2 ? 192ull : 384ull);
    uint64_t freed = 0;
    for (int i = 0; i < NARENA; i++) {
        arena *o = &g_ar[i];
        if (i == primary || !o->buf || o->used || o->fence > done) continue;
        if (i == secondary && band < 3 && g_acq >= o->last && g_acq - o->last < idle_need * 2ull) continue;
        if (g_acq < o->last || g_acq - o->last < idle_need) continue;
        uint64_t bytes = (uint64_t)o->words * 4ull;
        arena_free(o);
        freed += bytes;
    }
    if (freed) {
        static _Atomic int nl;
        if (atomic_fetch_add(&nl, 1) < 16)
            VLOG("mesh draws through compute: RAM NEXT trimmed %.1f MiB of idle secondary arenas (band %u)", freed / 1048576.0, band);
    }
    return freed;
}

// ---------- The helper passes ----------
static VkResult make_helper_pipeline(VkPipelineLayout layout, const uint32_t *code, size_t bytes, VkPipeline *out) {
    VkShaderModule m = make_module(code, bytes / sizeof *code);
    if (!m) return VK_ERROR_INITIALIZATION_FAILED;
    VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = layout,
        .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"}};
    VkResult result = vk.vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &ci, NULL, out);
    vk.vkDestroyShaderModule(V.dev, m, NULL);
    return result;
}

int vka_memu_helpers(VkPipeline *setup, VkPipeline *dist, VkPipelineLayout *layout) {
    static int state; static VkPipeline ps, pd; static VkPipelineLayout pl;
    if (!state) {
        state = -1;
        VkDescriptorSetLayoutBinding b[3]; for (uint32_t i = 0; i < 3; i++) b[i] = (VkDescriptorSetLayoutBinding){i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
        VkDescriptorSetLayoutCreateInfo li = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, .bindingCount = 3, .pBindings = b};
        VkDescriptorSetLayout sl; VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
        if (!V.push_desc || vk.vkCreateDescriptorSetLayout(V.dev, &li, NULL, &sl)) { VRED("mesh draws through compute: no push descriptors for the helper passes; the mesh draws are skipped"); return 0; }
        VkPipelineLayoutCreateInfo pi = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &sl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
        if (vk.vkCreatePipelineLayout(V.dev, &pi, NULL, &pl)) return 0;
        const uint32_t *code[2] = {SPV_MEMU_SETUP, SPV_MEMU_DIST}; size_t len[2] = {sizeof SPV_MEMU_SETUP, sizeof SPV_MEMU_DIST}; VkPipeline *out[2] = {&ps, &pd};
        for (int i = 0; i < 2; i++) {
            VkResult r = VK_ERROR_INITIALIZATION_FAILED;
            if (!i && vka_astra_reserve_enabled())
                r = make_helper_pipeline(pl, ASTRA_SETUP, sizeof ASTRA_SETUP, out[i]);
            if (r != VK_SUCCESS) r = make_helper_pipeline(pl, code[i], len[i], out[i]);
            if (r) { VRED("mesh draws through compute: helper pipeline %d: %d", i, r); return 0; }
        }
        state = 1;
    }
    if (state < 0) return 0;
    *setup = ps; *dist = pd; *layout = pl; return 1;
}
VkPipeline vka_memu_gather_pipeline(void) {
    static int tried;
    static VkPipeline gather;
    if (!tried) {
        tried = 1;
        VkPipeline setup, dist;
        VkPipelineLayout layout;
        if (!vka_memu_helpers(&setup, &dist, &layout)) return VK_NULL_HANDLE;
        VkResult result = VK_ERROR_INITIALIZATION_FAILED;
        if (vka_astra_reserve_enabled())
            result = make_helper_pipeline(layout, ASTRA_GATHER, sizeof ASTRA_GATHER, &gather);
        if (result != VK_SUCCESS)
            result = make_helper_pipeline(layout, SPV_MEMU_SETUP_GATHER, sizeof SPV_MEMU_SETUP_GATHER, &gather);
        if (result != VK_SUCCESS) {
            if (gather) vk.vkDestroyPipeline(V.dev, gather, NULL);
            gather = VK_NULL_HANDLE;
            VLOG("MEMU indirect gather unavailable (%d); keeping transfer copies", result);
        }
    }
    return gather;
}

uint64_t vka_memu_n_gather;

void vka_memu_stats(char *b, size_t n) {
    static uint64_t b0, d0, s0, k0, c0, x0, r0, m0, g0;
    uint64_t nb = vka_memu_n_batches - b0, nd = vka_memu_n_draws - d0, ns = vka_memu_n_splits - s0, nk = vka_memu_n_skip - k0, nc = vka_memu_n_cross - c0, nx = vka_memu_n_dropped - x0;
    uint64_t nr = vka_memu_n_nbar - r0, nm = vka_memu_n_slim - m0, ng = vka_memu_n_gather - g0;
    b0 = vka_memu_n_batches; d0 = vka_memu_n_draws; s0 = vka_memu_n_splits; k0 = vka_memu_n_skip; c0 = vka_memu_n_cross; x0 = vka_memu_n_dropped; r0 = vka_memu_n_nbar; m0 = vka_memu_n_slim; g0 = vka_memu_n_gather;
    if (!nb && !nd) { if (n) b[0] = 0; return; }
    snprintf(b, n, "mesh draws through compute: %llu draws in %llu batches (%.1f a batch, %llu slimmed), %llu render passes split for one, %llu not prepared; %llu draws prepared past a game barrier "
             "(DM_VK_MESH_EMU_BAR), %llu of them dropped at a barrier that ended the pass; %llu compute barriers besides one full barrier a batch", (unsigned long long)nd, (unsigned long long)nb,
             nb ? (double)nd / (double)nb : 0.0, (unsigned long long)nm, (unsigned long long)ns, (unsigned long long)nk, (unsigned long long)nc, (unsigned long long)nx, (unsigned long long)nr);
    if (ng && n) {
        size_t used = strlen(b);
        snprintf(b + used, n - used, "; %llu indirect argument copies avoided", (unsigned long long)ng);
    }
    uint64_t nw64 = atomic_load_explicit(&g_memu_n_w64, memory_order_relaxed);
    uint64_t nfb = atomic_load_explicit(&g_memu_n_w32_fb, memory_order_relaxed);
    uint64_t npfb = atomic_load_explicit(&g_memu_n_w64_pfb, memory_order_relaxed);
    if ((nw64 || nfb || npfb) && n) {
        size_t used = strlen(b);
        snprintf(b + used, n - used, "; wave64=%llu (fb=%llu, pfb=%llu)", (unsigned long long)nw64, (unsigned long long)nfb, (unsigned long long)npfb);
    }
}
#endif
