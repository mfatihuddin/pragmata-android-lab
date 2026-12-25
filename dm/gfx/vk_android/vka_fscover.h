#ifndef VKA_FSCOVER_H
#define VKA_FSCOVER_H
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

enum {
    VKA_FS_F_DISCARD = 1u,
    VKA_FS_F_DEPTH_OR_SMASK = 2u,
    VKA_FS_F_BAD = 4u,
    VKA_FS_F_ALPHA_KILL = 8u,
};

static inline int fsc_id_in(const uint32_t *arr, uint32_t n, uint32_t id) {
    for (uint32_t i = 0; i < n; i++) if (arr[i] == id) return 1;
    return 0;
}

static inline void fsc_id_add(uint32_t *arr, uint32_t *n, uint32_t cap, uint32_t id) {
    if (*n < cap && !fsc_id_in(arr, *n, id)) arr[(*n)++] = id;
}

/* Scans a fragment shader SPIR-V module once at load time (fail-closed on
 * malformed SPIR-V, discard/kill/demote, FragDepth, SampleMask, or depth/stencil
 * replacement execution modes). Recognizes a single dead-by-SpecId-1==0
 * dm_alpha_func kill block as VKA_FS_F_ALPHA_KILL iff no other CFG edge targets it. */
static inline uint8_t vka_spv_fs_flags(const uint32_t *w, size_t nw) {
    if (!w || nw < 5 || w[0] != 0x07230203u) return VKA_FS_F_BAD;
    uint8_t flags = 0;
    uint32_t int32_ty[16]; uint32_t n_int32_ty = 0;
    uint32_t nz_const[1024]; uint32_t n_nz = 0;
    uint32_t true_ids[64]; uint32_t n_true = 0;
    uint32_t false_ids[64]; uint32_t n_false = 0;
    uint32_t spec_cand = 0, spec_id1 = 0;
    int spec_bad = 0;
    uint32_t last_br_cond = 0, last_br_t = 0, last_br_f = 0;
    size_t last_br_pos = 0;
    uint32_t cand_lbl = 0;
    size_t cand_next = 0, cand_br_pos = 0;
    uint32_t alpha_kill_lbl = 0;
    size_t alpha_kill_br_pos = 0;

    for (size_t i = 5; i < nw; ) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
        if (!wc || i + wc > nw) return VKA_FS_F_BAD;
        if (op == 252u || op == 4416u || op == 5380u) {
            if (i == cand_next && cand_lbl != 0u && alpha_kill_lbl == 0u) {
                alpha_kill_lbl = cand_lbl;
                alpha_kill_br_pos = cand_br_pos;
                flags |= VKA_FS_F_ALPHA_KILL;
            } else {
                flags |= VKA_FS_F_DISCARD;   // OpKill / OpTerminateInvocation / OpDemoteToHelperInvocation
            }
        } else if (op == 21u && wc >= 4u) {
            if (w[i + 2] == 32u) fsc_id_add(int32_ty, &n_int32_ty, 16u, w[i + 1]);
        } else if (op == 71u && wc >= 4u) {
            if (w[i + 2] == 11u) {
                uint32_t bi = w[i + 3];
                if (bi == 20u || bi == 24u) flags |= VKA_FS_F_DEPTH_OR_SMASK;   // SampleMask / FragDepth
            } else if (w[i + 2] == 1u && w[i + 3] == 1u) {
                if (spec_cand && spec_cand != w[i + 1]) spec_bad = 1;
                else spec_cand = w[i + 1];
            }
        } else if (op == 72u && wc >= 5u && w[i + 3] == 11u) {
            uint32_t bi = w[i + 4];
            if (bi == 20u || bi == 24u) flags |= VKA_FS_F_DEPTH_OR_SMASK;
        } else if (op == 16u && wc >= 3u) {
            uint32_t mode = w[i + 2];
            if (mode == 12u || mode == 5027u) flags |= VKA_FS_F_DEPTH_OR_SMASK;   // DepthReplacing / StencilRefReplacingEXT
        } else if (op == 50u && wc == 4u) {
            if (!spec_bad && spec_cand && w[i + 2] == spec_cand &&
                fsc_id_in(int32_ty, n_int32_ty, w[i + 1]) && w[i + 3] == 0u) {
                spec_id1 = w[i + 2];
            }
        } else if (op == 41u && wc >= 3u) {
            fsc_id_add(true_ids, &n_true, 64u, w[i + 2]);
        } else if (op == 42u && wc >= 3u) {
            fsc_id_add(false_ids, &n_false, 64u, w[i + 2]);
        } else if (op == 43u && wc == 4u) {
            if (fsc_id_in(int32_ty, n_int32_ty, w[i + 1]) && w[i + 3] != 0u)
                fsc_id_add(nz_const, &n_nz, 1024u, w[i + 2]);
        } else if (op == 170u && wc == 5u && spec_id1 != 0u) {
            if ((w[i + 3] == spec_id1 && fsc_id_in(nz_const, n_nz, w[i + 4])) ||
                (w[i + 4] == spec_id1 && fsc_id_in(nz_const, n_nz, w[i + 3]))) {
                fsc_id_add(false_ids, &n_false, 64u, w[i + 2]);
            }
        } else if (op == 169u && wc == 6u) {
            if ((fsc_id_in(false_ids, n_false, w[i + 3]) && fsc_id_in(true_ids, n_true, w[i + 5])) ||
                (fsc_id_in(true_ids, n_true, w[i + 3]) && fsc_id_in(true_ids, n_true, w[i + 4]))) {
                fsc_id_add(true_ids, &n_true, 64u, w[i + 2]);
            }
        } else if (op == 250u && wc >= 4u) {
            last_br_cond = w[i + 1];
            last_br_t = w[i + 2];
            last_br_f = w[i + 3];
            last_br_pos = i;
        } else if (op == 248u && wc == 2u) {
            if (last_br_pos != 0u && i == last_br_pos + (w[last_br_pos] >> 16) &&
                w[i + 1] == last_br_f && last_br_t != last_br_f &&
                fsc_id_in(true_ids, n_true, last_br_cond)) {
                cand_lbl = w[i + 1];
                cand_next = i + wc;
                cand_br_pos = last_br_pos;
            }
        }
        i += wc;
    }

    if ((flags & VKA_FS_F_ALPHA_KILL) && !(flags & (VKA_FS_F_DISCARD | VKA_FS_F_BAD))) {
        for (size_t i = 5; i < nw; ) {
            uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
            if (op == 249u && wc >= 2u && w[i + 1] == alpha_kill_lbl) {
                flags |= VKA_FS_F_DISCARD;
                break;
            } else if (op == 250u && wc >= 4u && i != alpha_kill_br_pos &&
                       (w[i + 2] == alpha_kill_lbl || w[i + 3] == alpha_kill_lbl)) {
                flags |= VKA_FS_F_DISCARD;
                break;
            } else if (op == 251u && wc >= 3u) {
                for (uint32_t k = 2u; k < wc; k++) {
                    if (w[i + k] == alpha_kill_lbl) { flags |= VKA_FS_F_DISCARD; break; }
                }
                if (flags & VKA_FS_F_DISCARD) break;
            } else if (op == 246u && wc >= 3u &&
                       (w[i + 1] == alpha_kill_lbl || w[i + 2] == alpha_kill_lbl)) {
                flags |= VKA_FS_F_DISCARD;
                break;
            } else if (op == 247u && wc >= 2u && w[i + 1] == alpha_kill_lbl) {
                flags |= VKA_FS_F_DISCARD;
                break;
            } else if (op == 245u && wc >= 4u) {
                for (uint32_t k = 4u; k < wc; k += 2u) {
                    if (w[i + k] == alpha_kill_lbl) { flags |= VKA_FS_F_DISCARD; break; }
                }
                if (flags & VKA_FS_F_DISCARD) break;
            }
            i += wc;
        }
    }
    return flags;
}

/* Evaluates a compiled Vulkan viewport + winding + cull state against a proven
 * fullscreen clip-space triangle:
 *   vs_wind == 1 -> A_ndc > 0, vs_wind == 2 -> A_ndc < 0
 *   vk_vp_w, vk_vp_h are the actual VkViewport width/height passed to Vulkan.
 *   nvn_cull: 0=NONE, 1=FRONT, 2=BACK, 3=FRONT_AND_BACK
 *   nvn_front: 0=CW, 1=CCW
 * Returns 1 iff the triangle is guaranteed NOT culled. */
static inline int vka_fstri_not_culled(uint8_t vs_wind, uint32_t nvn_cull,
                                       uint32_t nvn_front, int queue_origin_ll,
                                       float vk_vp_w, float vk_vp_h) {
    if (!vs_wind || nvn_cull == 3u) return 0;
    if (nvn_cull == 0u) return 1;
    if (vk_vp_w == 0.0f || vk_vp_h == 0.0f) return 0;
    float a_sign = (vs_wind == 1u) ? 1.0f : -1.0f;
    /* In Vulkan framebuffer space (Y-down), cross_fb = 0.25 * vp.w * vp.h * A_ndc.
     * cross_fb < 0 => CCW, cross_fb > 0 => CW. */
    float prod = vk_vp_w * vk_vp_h * a_sign;
    if (prod == 0.0f) return 0;
    int tri_is_ccw = (prod < 0.0f) ? 1 : 0;
    int front_is_ccw = ((nvn_front == 1u) != (queue_origin_ll != 0)) ? 1 : 0;
    int is_front = (tri_is_ccw == front_is_ccw);
    if (nvn_cull == 1u && is_front) return 0;    // cull FRONT
    if (nvn_cull == 2u && !is_front) return 0;   // cull BACK
    return 1;
}

enum {
    VKA_FSCOVER_MAX_BOUND = 1024u,
    VKA_FSCOVER_MAX_FUNC_VARS = 32u,
};

enum {
    FSC_V_UNK = 0,
    FSC_V_SCALAR = 1,
    FSC_V_VEC4 = 2,
    FSC_V_PTR_POS_VEC = 3,
    FSC_V_PTR_POS_COMP = 4,
    FSC_V_PTR_VINDEX = 5,
    FSC_V_PTR_C0_BASEV = 6,
    FSC_V_PTR_CLIP_CULL = 7,
    FSC_V_PTR_OTHER_OUT = 8,
    FSC_V_PTR_FUNC = 9,
};

typedef struct {
    uint8_t kind;
    uint8_t comp;
    uint8_t fvar_idx;
    uint32_t u32;
    uint32_t v4[4];
} fsc_val;

typedef struct {
    uint32_t type_id;
    uint8_t is_float;
    uint8_t is_int;
    uint8_t is_signed;
    uint8_t is_bool;
    uint8_t vec_len;
    uint32_t elem_type;
    uint32_t sc;
    uint32_t arr_stride;
    int32_t builtin;
    int32_t spec_id;
    int32_t desc_set;
    int32_t binding;
    uint8_t has_desc_set;
    uint8_t has_binding;
    int32_t pos_member;
    int32_t clip_member;
    int32_t cull_member;
    uint8_t has_offset0;
} fsc_meta;

static inline uint32_t fsc_f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float fsc_u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline int32_t fsc_u2i(uint32_t u) { int32_t i; memcpy(&i, &u, 4); return i; }
static inline uint32_t fsc_i2u(int32_t i) { uint32_t u; memcpy(&u, &i, 4); return u; }

/* Scans a selection block [start_i .. end_i) up to merge_label: returns 1 if
 * it contains no stores to gl_Position/Clip/Cull, and invalidates any Function
 * variables written inside it so a non-Position branch (e.g. UV setup) can be
 * safely skipped while any Position-modifying branch fails closed. */
static inline int fsc_skip_selection(const uint32_t *w, size_t nw, size_t *ip,
                                     uint32_t merge_id, uint32_t bound,
                                     const fsc_val *vals, fsc_val *fvars,
                                     uint32_t pos_var_id) {
    size_t i = *ip;
    while (i < nw) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
        if (!wc || i + wc > nw) return 0;
        if (op == 248u && wc >= 2u && w[i + 1] == merge_id) {
            *ip = i + wc;
            return 1;
        }
        if (op == 246u || op == 57u || op == 252u || op == 4416u || op == 253u || op == 254u) return 0;
        if (op == 62u && wc >= 3u) {
            uint32_t ptr = w[i + 1];
            if (ptr < bound) {
                uint8_t k = vals[ptr].kind;
                if (k == FSC_V_PTR_POS_VEC || k == FSC_V_PTR_POS_COMP || k == FSC_V_PTR_CLIP_CULL || ptr == pos_var_id)
                    return 0;
                if (k == FSC_V_PTR_FUNC && vals[ptr].fvar_idx < VKA_FSCOVER_MAX_FUNC_VARS)
                    fvars[vals[ptr].fvar_idx].kind = FSC_V_UNK;
            }
        }
        i += wc;
    }
    return 0;
}

/* Mathematically proves that a Vertex shader (invoked as direct non-indexed
 * TRIANGLES with firstVertex == 0, vertexCount == 3) emits a single clip-space
 * triangle covering 100% of NDC [-1,1]x[-1,1] with w > 0, finite z/w in [0,1],
 * no ClipDistance/CullDistance writes, and no dependency on attributes, buffers,
 * textures, or uniforms other than vp_c0[100].x (0x640 == 0) and SpecId 0
 * (dm_gl_depth, verified for BOTH false and true). */
static inline int vka_spv_vs_fullscreen_tri(const uint32_t *w, size_t nw,
                                            uint8_t *wind_out, float z_range_out[2]) {
    if (!w || nw < 5 || w[0] != 0x07230203u) return 0;
    uint32_t bound = w[3];
    if (bound == 0u || bound > VKA_FSCOVER_MAX_BOUND) return 0;

    fsc_meta meta[VKA_FSCOVER_MAX_BOUND];
    memset(meta, 0, (size_t)bound * sizeof(meta[0]));
    for (uint32_t k = 0; k < bound; k++) {
        meta[k].builtin = -1;
        meta[k].spec_id = -1;
        meta[k].pos_member = -1;
        meta[k].clip_member = -1;
        meta[k].cull_member = -1;
    }

    uint32_t entry_id = 0, glsl_ext = 0, pos_var = 0, vindex_var = 0, c0_var = 0;
    int entry_found = 0;
    uint32_t iface_vars[32];
    uint32_t n_iface = 0;

    for (size_t i = 5; i < nw; ) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
        if (!wc || i + wc > nw) return 0;
        if (op == 11u && wc >= 3u) {
            /* OpExtInstImport */
            const char *name = (const char *)&w[i + 2];
            if (strncmp(name, "GLSL.std.450", 12) == 0 && w[i + 1] < bound) glsl_ext = w[i + 1];
        } else if (op == 15u && wc >= 4u) {
            /* OpEntryPoint */
            if (w[i + 1] == 0u && !entry_found) {
                entry_found = 1;
                entry_id = w[i + 2];
                size_t k = i + 3;
                while (k < i + wc) {
                    uint32_t word = w[k++];
                    if ((word & 0xffu) == 0u || (word & 0xff00u) == 0u || (word & 0xff0000u) == 0u || (word & 0xff000000u) == 0u)
                        break;
                }
                while (k < i + wc && n_iface < 32u) iface_vars[n_iface++] = w[k++];
                if (k < i + wc) return 0;
            }
        } else if (op == 71u && wc >= 3u) {
            uint32_t id = w[i + 1], dec = w[i + 2];
            if (id < bound) {
                if (dec == 11u && wc >= 4u) meta[id].builtin = (int32_t)w[i + 3];
                else if (dec == 1u && wc >= 4u) meta[id].spec_id = (int32_t)w[i + 3];
                else if (dec == 6u && wc >= 4u) meta[id].arr_stride = w[i + 3];
                else if (dec == 34u && wc >= 4u) { meta[id].desc_set = (int32_t)w[i + 3]; meta[id].has_desc_set = 1; }
                else if (dec == 33u && wc >= 4u) { meta[id].binding = (int32_t)w[i + 3]; meta[id].has_binding = 1; }
            }
        } else if (op == 72u && wc >= 4u) {
            uint32_t id = w[i + 1], mem = w[i + 2], dec = w[i + 3];
            if (id < bound) {
                if (dec == 11u && wc >= 5u) {
                    if (w[i + 4] == 0u) meta[id].pos_member = (int32_t)mem;
                    else if (w[i + 4] == 3u) meta[id].clip_member = (int32_t)mem;
                    else if (w[i + 4] == 4u) meta[id].cull_member = (int32_t)mem;
                } else if (dec == 35u && wc >= 5u && mem == 0u && w[i + 4] == 0u) {
                    meta[id].has_offset0 = 1;
                }
            }
        } else if (op == 20u && wc >= 2u && w[i + 1] < bound) {
            meta[w[i + 1]].is_bool = 1;
        } else if (op == 21u && wc >= 4u && w[i + 1] < bound) {
            if (w[i + 2] == 32u) { meta[w[i + 1]].is_int = 1; meta[w[i + 1]].is_signed = (w[i + 3] != 0u); }
        } else if (op == 22u && wc >= 3u && w[i + 1] < bound) {
            if (w[i + 2] == 32u) meta[w[i + 1]].is_float = 1;
        } else if (op == 23u && wc >= 4u && w[i + 1] < bound) {
            meta[w[i + 1]].elem_type = w[i + 2];
            meta[w[i + 1]].vec_len = (uint8_t)w[i + 3];
        } else if (op == 32u && wc >= 4u && w[i + 1] < bound) {
            meta[w[i + 1]].sc = w[i + 2];
            meta[w[i + 1]].type_id = w[i + 3];
        } else if (op == 59u && wc >= 4u && w[i + 2] < bound) {
            uint32_t sc = w[i + 3], vid = w[i + 2], pty = w[i + 1];
            meta[vid].type_id = pty;
            meta[vid].sc = sc;
            uint32_t base_ty = (pty < bound) ? meta[pty].type_id : 0u;
            if (sc == 1u) {
                /* Input variable: ONLY BuiltIn VertexIndex (42) allowed! */
                if (meta[vid].builtin != 42) return 0;
                vindex_var = vid;
            } else if (sc == 3u) {
                if (meta[vid].builtin == 0 || (base_ty < bound && meta[base_ty].pos_member >= 0)) pos_var = vid;
            } else if (sc == 2u) {
                /* Uniform: identify vp_c0 (set 0, binding 1) for base_vertex offset 0x640 */
                if (meta[vid].has_desc_set && meta[vid].desc_set == 0 && meta[vid].has_binding && meta[vid].binding == 1)
                    c0_var = vid;
            }
        }
        i += wc;
    }

    if (!entry_found || !pos_var) return 0;
    for (uint32_t k = 0; k < n_iface; k++) {
        uint32_t iv = iface_vars[k];
        if (iv < bound && meta[iv].sc == 1u && iv != vindex_var) return 0;
    }

    /* Locate entry function body [func_start .. func_end) */
    size_t func_start = 0, func_end = 0;
    for (size_t i = 5; i < nw; ) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
        if (!wc || i + wc > nw) return 0;
        if (op == 54u && wc >= 5u && w[i + 2] == entry_id) {
            func_start = i + wc;
            size_t j = func_start;
            while (j < nw) {
                uint32_t jwc = w[j] >> 16, jop = w[j] & 0xffffu;
                if (!jwc || j + jwc > nw) return 0;
                if (jop == 57u || jop == 246u || jop == 251u) return 0;   // FunctionCall / LoopMerge / Switch
                if (jop == 56u) { func_end = j; break; }
                j += jwc;
            }
            break;
        }
        i += wc;
    }
    if (!func_start || !func_end) return 0;

    float z_min = 1.0f, z_max = 0.0f;
    uint8_t prev_wind = 0;

    for (uint32_t gl_depth = 0u; gl_depth <= 1u; gl_depth++) {
        float ndc[3][4];
        for (uint32_t vi = 0u; vi < 3u; vi++) {
            fsc_val vals[VKA_FSCOVER_MAX_BOUND];
            fsc_val fvars[VKA_FSCOVER_MAX_FUNC_VARS];
            memset(vals, 0, (size_t)bound * sizeof(vals[0]));
            memset(fvars, 0, sizeof(fvars));
            uint32_t n_fvars = 0;

            /* Populate constants, spec constants, and key global pointers */
            for (size_t i = 5; i < func_start; ) {
                uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
                if (op == 41u && wc >= 3u && w[i + 2] < bound) {
                    vals[w[i + 2]].kind = FSC_V_SCALAR; vals[w[i + 2]].u32 = 1u;
                } else if (op == 42u && wc >= 3u && w[i + 2] < bound) {
                    vals[w[i + 2]].kind = FSC_V_SCALAR; vals[w[i + 2]].u32 = 0u;
                } else if (op == 43u && wc >= 4u && w[i + 2] < bound) {
                    vals[w[i + 2]].kind = FSC_V_SCALAR; vals[w[i + 2]].u32 = w[i + 3];
                } else if (op == 44u && wc >= 7u && w[i + 2] < bound) {
                    uint32_t id = w[i + 2];
                    vals[id].kind = FSC_V_VEC4;
                    for (uint32_t c = 0; c < 4u; c++) {
                        uint32_t cid = w[i + 3 + c];
                        vals[id].v4[c] = (cid < bound && vals[cid].kind == FSC_V_SCALAR) ? vals[cid].u32 : 0u;
                    }
                } else if (op == 48u && wc >= 3u && w[i + 2] < bound) {
                    uint32_t id = w[i + 2];
                    vals[id].kind = FSC_V_SCALAR;
                    vals[id].u32 = (meta[id].spec_id == 0) ? gl_depth : 1u;
                } else if (op == 49u && wc >= 3u && w[i + 2] < bound) {
                    uint32_t id = w[i + 2];
                    vals[id].kind = FSC_V_SCALAR;
                    vals[id].u32 = (meta[id].spec_id == 0) ? gl_depth : 0u;
                } else if (op == 59u && wc >= 4u && w[i + 2] < bound) {
                    uint32_t vid = w[i + 2], sc = w[i + 3];
                    if (vid == vindex_var) vals[vid].kind = FSC_V_PTR_VINDEX;
                    else if (vid == pos_var) {
                        uint32_t bty = (meta[vid].type_id < bound) ? meta[meta[vid].type_id].type_id : 0u;
                        vals[vid].kind = (bty < bound && meta[bty].pos_member >= 0) ? FSC_V_PTR_OTHER_OUT : FSC_V_PTR_POS_VEC;
                    } else if (sc == 3u) vals[vid].kind = FSC_V_PTR_OTHER_OUT;
                    else if (vid == c0_var) vals[vid].kind = FSC_V_PTR_C0_BASEV;
                }
                i += wc;
            }

            uint32_t pos_v4[4] = {0u, 0u, 0u, fsc_f2u(1.0f)};
            uint8_t pos_known = 0;
            uint32_t pending_merge = 0;
            int returned = 0;

            for (size_t i = func_start; i < func_end; ) {
                uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
                if (op == 248u || op == 317u || op == 8u) {
                    i += wc; continue;
                } else if (op == 247u && wc >= 2u) {
                    pending_merge = w[i + 1];
                    i += wc; continue;
                } else if (op == 250u && wc >= 4u) {
                    uint32_t cond = w[i + 1], t_lbl = w[i + 2], f_lbl = w[i + 3];
                    if (!pending_merge) return 0;
                    uint32_t merge = pending_merge; pending_merge = 0;
                    if (cond < bound && vals[cond].kind == FSC_V_SCALAR) {
                        uint32_t take = vals[cond].u32 ? t_lbl : f_lbl;
                        size_t j = i + wc;
                        /* Fast-forward to taken label or merge; fail if skipped branch touches Position */
                        while (j < func_end) {
                            uint32_t jwc = w[j] >> 16, jop = w[j] & 0xffffu;
                            if (jop == 248u && jwc >= 2u && (w[j + 1] == take || w[j + 1] == merge)) {
                                i = j; break;
                            }
                            if (jop == 62u && jwc >= 3u) {
                                uint32_t ptr = w[j + 1];
                                if (ptr < bound && (vals[ptr].kind == FSC_V_PTR_POS_VEC || vals[ptr].kind == FSC_V_PTR_POS_COMP || vals[ptr].kind == FSC_V_PTR_CLIP_CULL))
                                    return 0;
                            }
                            j += jwc;
                        }
                        continue;
                    }
                    size_t j = i + wc;
                    if (!fsc_skip_selection(w, func_end, &j, merge, bound, vals, fvars, pos_var)) return 0;
                    i = j; continue;
                } else if (op == 249u && wc >= 2u) {
                    uint32_t tgt = w[i + 1];
                    size_t j = i + wc;
                    int found_lbl = 0;
                    while (j < func_end) {
                        uint32_t jwc = w[j] >> 16, jop = w[j] & 0xffffu;
                        if (jop == 248u && jwc >= 2u && w[j + 1] == tgt) { i = j; found_lbl = 1; break; }
                        j += jwc;
                    }
                    if (!found_lbl) return 0;
                    continue;
                } else if (op == 253u) {
                    returned = 1; break;
                } else if (op == 59u && wc >= 4u && w[i + 2] < bound && w[i + 3] == 7u) {
                    if (n_fvars < VKA_FSCOVER_MAX_FUNC_VARS) {
                        vals[w[i + 2]].kind = FSC_V_PTR_FUNC;
                        vals[w[i + 2]].fvar_idx = (uint8_t)n_fvars++;
                    }
                } else if ((op == 65u || op == 66u) && wc >= 5u && w[i + 2] < bound) {
                    uint32_t dst = w[i + 2], base = w[i + 3];
                    if (base == pos_var) {
                        uint32_t idx0 = w[i + 4];
                        int32_t mem = (idx0 < bound && vals[idx0].kind == FSC_V_SCALAR) ? fsc_u2i(vals[idx0].u32) : -1;
                        uint32_t bty = (meta[pos_var].type_id < bound) ? meta[meta[pos_var].type_id].type_id : 0u;
                        if (bty < bound && mem == meta[bty].pos_member) {
                            if (wc == 5u) vals[dst].kind = FSC_V_PTR_POS_VEC;
                            else if (wc == 6u && w[i + 5] < bound && vals[w[i + 5]].kind == FSC_V_SCALAR) {
                                uint32_t comp = vals[w[i + 5]].u32;
                                if (comp < 4u) { vals[dst].kind = FSC_V_PTR_POS_COMP; vals[dst].comp = (uint8_t)comp; }
                            }
                        } else if (bty < bound && (mem == meta[bty].clip_member || mem == meta[bty].cull_member)) {
                            vals[dst].kind = FSC_V_PTR_CLIP_CULL;
                        } else {
                            vals[dst].kind = FSC_V_PTR_OTHER_OUT;
                        }
                    } else if (base == c0_var && wc == 7u) {
                        uint32_t idx0 = w[i + 4], idx1 = w[i + 5], idx2 = w[i + 6];
                        if (idx0 < bound && idx1 < bound && idx2 < bound &&
                            vals[idx0].kind == FSC_V_SCALAR && vals[idx0].u32 == 0u &&
                            vals[idx1].kind == FSC_V_SCALAR && vals[idx1].u32 == 100u &&
                            vals[idx2].kind == FSC_V_SCALAR && vals[idx2].u32 == 0u) {
                            vals[dst].kind = FSC_V_PTR_C0_BASEV;
                        }
                    }
                } else if (op == 61u && wc >= 4u && w[i + 2] < bound && w[i + 3] < bound) {
                    uint32_t dst = w[i + 2], ptr = w[i + 3];
                    uint8_t pk = vals[ptr].kind;
                    if (pk == FSC_V_PTR_VINDEX) { vals[dst].kind = FSC_V_SCALAR; vals[dst].u32 = vi; }
                    else if (pk == FSC_V_PTR_C0_BASEV) { vals[dst].kind = FSC_V_SCALAR; vals[dst].u32 = 0u; }
                    else if (pk == FSC_V_PTR_POS_VEC && pos_known == 0xfu) {
                        vals[dst].kind = FSC_V_VEC4;
                        memcpy(vals[dst].v4, pos_v4, sizeof pos_v4);
                    } else if (pk == FSC_V_PTR_POS_COMP && (pos_known & (1u << vals[ptr].comp))) {
                        vals[dst].kind = FSC_V_SCALAR; vals[dst].u32 = pos_v4[vals[ptr].comp];
                    } else if (pk == FSC_V_PTR_FUNC && vals[ptr].fvar_idx < VKA_FSCOVER_MAX_FUNC_VARS) {
                        vals[dst] = fvars[vals[ptr].fvar_idx];
                    }
                } else if (op == 62u && wc >= 3u && w[i + 1] < bound && w[i + 2] < bound) {
                    uint32_t ptr = w[i + 1], src = w[i + 2];
                    uint8_t pk = vals[ptr].kind;
                    if (pk == FSC_V_PTR_CLIP_CULL) return 0;
                    if (pk == FSC_V_PTR_POS_VEC) {
                        if (vals[src].kind != FSC_V_VEC4) return 0;
                        memcpy(pos_v4, vals[src].v4, sizeof pos_v4);
                        pos_known = 0xfu;
                    } else if (pk == FSC_V_PTR_POS_COMP) {
                        if (vals[src].kind != FSC_V_SCALAR) return 0;
                        pos_v4[vals[ptr].comp] = vals[src].u32;
                        pos_known |= (uint8_t)(1u << vals[ptr].comp);
                    } else if (pk == FSC_V_PTR_FUNC && vals[ptr].fvar_idx < VKA_FSCOVER_MAX_FUNC_VARS) {
                        fvars[vals[ptr].fvar_idx] = vals[src];
                    }
                } else if (op == 124u && wc >= 4u && w[i + 2] < bound && w[i + 3] < bound) {
                    /* OpBitcast */
                    vals[w[i + 2]] = vals[w[i + 3]];
                } else if (op == 81u && wc >= 5u && w[i + 2] < bound && w[i + 3] < bound) {
                    uint32_t dst = w[i + 2], vec = w[i + 3], comp = w[i + 4];
                    if (vals[vec].kind == FSC_V_VEC4 && comp < 4u) {
                        vals[dst].kind = FSC_V_SCALAR; vals[dst].u32 = vals[vec].v4[comp];
                    }
                } else if (op == 82u && wc >= 6u && w[i + 2] < bound && w[i + 3] < bound && w[i + 4] < bound) {
                    uint32_t dst = w[i + 2], sc = w[i + 3], vec = w[i + 4], comp = w[i + 5];
                    if (vals[sc].kind == FSC_V_SCALAR && vals[vec].kind == FSC_V_VEC4 && comp < 4u) {
                        vals[dst] = vals[vec];
                        vals[dst].v4[comp] = vals[sc].u32;
                    }
                } else if (op == 80u && wc >= 7u && w[i + 2] < bound) {
                    uint32_t dst = w[i + 2];
                    int ok = 1;
                    for (uint32_t c = 0; c < 4u; c++)
                        if (w[i + 3 + c] >= bound || vals[w[i + 3 + c]].kind != FSC_V_SCALAR) { ok = 0; break; }
                    if (ok) {
                        vals[dst].kind = FSC_V_VEC4;
                        for (uint32_t c = 0; c < 4u; c++) vals[dst].v4[c] = vals[w[i + 3 + c]].u32;
                    }
                } else if (op == 12u && wc >= 8u && w[i + 2] < bound && w[i + 3] == glsl_ext && w[i + 4] == 50u) {
                    /* GLSL Fma(a, b, c) */
                    uint32_t dst = w[i + 2], a = w[i + 5], b = w[i + 6], c = w[i + 7];
                    if (a < bound && b < bound && c < bound &&
                        vals[a].kind == FSC_V_SCALAR && vals[b].kind == FSC_V_SCALAR && vals[c].kind == FSC_V_SCALAR) {
                        vals[dst].kind = FSC_V_SCALAR;
                        vals[dst].u32 = fsc_f2u(fmaf(fsc_u2f(vals[a].u32), fsc_u2f(vals[b].u32), fsc_u2f(vals[c].u32)));
                    }
                } else if (op == 169u && wc >= 6u && w[i + 2] < bound) {
                    /* OpSelect */
                    uint32_t dst = w[i + 2], c = w[i + 3], a = w[i + 4], b = w[i + 5];
                    if (c < bound && a < bound && b < bound && vals[c].kind == FSC_V_SCALAR)
                        vals[dst] = vals[c].u32 ? vals[a] : vals[b];
                } else if ((op == 111u || op == 112u || op == 127u || op == 168u || op == 200u) && wc >= 4u && w[i + 2] < bound && w[i + 3] < bound) {
                    uint32_t dst = w[i + 2], a = w[i + 3];
                    if (vals[a].kind == FSC_V_SCALAR) {
                        vals[dst].kind = FSC_V_SCALAR;
                        uint32_t x = vals[a].u32;
                        if (op == 111u) vals[dst].u32 = fsc_f2u((float)fsc_u2i(x));
                        else if (op == 112u) vals[dst].u32 = fsc_f2u((float)x);
                        else if (op == 127u) vals[dst].u32 = fsc_f2u(-fsc_u2f(x));
                        else if (op == 168u) vals[dst].u32 = (x == 0u) ? 1u : 0u;
                        else vals[dst].u32 = ~x;
                    }
                } else if (wc >= 5u && w[i + 2] < bound && w[i + 3] < bound && w[i + 4] < bound) {
                    uint32_t dst = w[i + 2], a = w[i + 3], b = w[i + 4];
                    if (vals[a].kind == FSC_V_SCALAR && vals[b].kind == FSC_V_SCALAR) {
                        uint32_t ua = vals[a].u32, ub = vals[b].u32;
                        int32_t ia = fsc_u2i(ua), ib = fsc_u2i(ub);
                        float fa = fsc_u2f(ua), fb = fsc_u2f(ub);
                        uint32_t res = 0; int handled = 1;
                        switch (op) {
                        case 128u: res = ua + ub; break;
                        case 129u: res = fsc_f2u(fa + fb); break;
                        case 130u: res = ua - ub; break;
                        case 131u: res = fsc_f2u(fa - fb); break;
                        case 132u: res = fsc_i2u(ia * ib); break;
                        case 133u: res = fsc_f2u(fa * fb); break;
                        case 134u: if (!ub) return 0; res = ua / ub; break;
                        case 135u: if (!ib) return 0; res = fsc_i2u(ia / ib); break;
                        case 136u: res = fsc_f2u(fa / fb); break;
                        case 166u: res = (ua || ub) ? 1u : 0u; break;
                        case 167u: res = (ua && ub) ? 1u : 0u; break;
                        case 170u: res = (ua == ub) ? 1u : 0u; break;
                        case 171u: res = (ua != ub) ? 1u : 0u; break;
                        case 172u: res = (ua > ub) ? 1u : 0u; break;
                        case 173u: res = (ia > ib) ? 1u : 0u; break;
                        case 174u: res = (ua >= ub) ? 1u : 0u; break;
                        case 175u: res = (ia >= ib) ? 1u : 0u; break;
                        case 176u: res = (ua < ub) ? 1u : 0u; break;
                        case 177u: res = (ia < ib) ? 1u : 0u; break;
                        case 178u: res = (ua <= ub) ? 1u : 0u; break;
                        case 179u: res = (ia <= ib) ? 1u : 0u; break;
                        case 194u: res = (ub < 32u) ? (ua >> ub) : 0u; break;
                        case 195u: res = (ub < 32u) ? fsc_i2u(ia >> ub) : 0u; break;
                        case 196u: res = (ub < 32u) ? (ua << ub) : 0u; break;
                        case 197u: res = ua | ub; break;
                        case 198u: res = ua ^ ub; break;
                        case 199u: res = ua & ub; break;
                        default: handled = 0; break;
                        }
                        if (handled) { vals[dst].kind = FSC_V_SCALAR; vals[dst].u32 = res; }
                    }
                }
                i += wc;
            }

            if (!returned || pos_known != 0xfu) return 0;
            float cw = fsc_u2f(pos_v4[3]);
            if (!isfinite(cw) || cw <= 0.0f) return 0;
            for (int c = 0; c < 4; c++) {
                float v = fsc_u2f(pos_v4[c]);
                if (!isfinite(v)) return 0;
                ndc[vi][c] = v / cw;
            }
            if (ndc[vi][2] < 0.0f || ndc[vi][2] > 1.0f) return 0;
            if (ndc[vi][2] < z_min) z_min = ndc[vi][2];
            if (ndc[vi][2] > z_max) z_max = ndc[vi][2];
        }

        /* Verify strict geometric coverage of [-1, 1] x [-1, 1] */
        float area = (ndc[1][0] - ndc[0][0]) * (ndc[2][1] - ndc[0][1]) -
                     (ndc[1][1] - ndc[0][1]) * (ndc[2][0] - ndc[0][0]);
        if (fabsf(area) < 8.0f) return 0;
        uint8_t wind = (area > 0.0f) ? 1u : 2u;
        if (prev_wind && prev_wind != wind) return 0;
        prev_wind = wind;

        static const float corners[4][2] = {{-1.0f, -1.0f}, {1.0f, -1.0f}, {1.0f, 1.0f}, {-1.0f, 1.0f}};
        for (int c = 0; c < 4; c++) {
            float px = corners[c][0], py = corners[c][1];
            for (int e = 0; e < 3; e++) {
                int e2 = (e + 1) % 3;
                float cross = (ndc[e2][0] - ndc[e][0]) * (py - ndc[e][1]) -
                              (ndc[e2][1] - ndc[e][1]) * (px - ndc[e][0]);
                if (wind == 1u ? (cross < 0.0f) : (cross > 0.0f)) return 0;
            }
        }
    }

    if (wind_out) *wind_out = prev_wind;
    if (z_range_out) { z_range_out[0] = z_min; z_range_out[1] = z_max; }
    return 1;
}
#endif
