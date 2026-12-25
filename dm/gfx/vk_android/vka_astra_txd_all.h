#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// General Ampere TXD Grad de-interleaving (DM_VK_ASTRA_TXD_ALL).
//
// In Ryujinx's Ampere texture emitter (InstEmitAmpereMem.cs case 0xb6c, opcodes
// 0xb6c/0xf6c/0x36d), NVIDIA TXD passes explicit derivatives in Rb interleaved
// per coordinate: (du/dx, du/dy, dv/dx, dv/dy[, dw/dx, dw/dy]) — and for 1D-as-2D
// appends (0, 0) producing (du/dx, du/dy, 0, 0). Spirv/Instructions.cs consumes
// them as two contiguous vectors g1, g2:
//   vec2: g1 = (ux, uy),     g2 = (vx, vy)     -> SPIR-V Grad expects (ux, vx),     (uy, vy)
//   vec3: g1 = (ux, uy, vx), g2 = (vy, wx, wy) -> SPIR-V Grad expects (ux, vx, wx), (uy, vy, wy)
//
// Rewrites each Grad operand pair in-place right before the image sample using
// two SSA-local OpVectorShuffle instructions on g1 and g2:
//   vec2: id1 = Shuffle(g1, g2, 0, 2);    id2 = Shuffle(g1, g2, 1, 3);
//   vec3: id1 = Shuffle(g1, g2, 0, 2, 4); id2 = Shuffle(g1, g2, 1, 3, 5);
//
// Because g1 and g2 already dominate the sample instruction, this preserves SSA
// dominance unconditionally, never mutates shared producers, works across all
// stages and variants, and folds away in Mesa NIR with zero extra IR3 cost.
// Callers must skip modules already patched by astra_txd_fix to prevent double swap.
static inline int astra_txd_all_grad_oidx(uint32_t op) {
    switch (op) {
        case 88u:  /* OpImageSampleExplicitLod */
        case 92u:  /* OpImageSampleProjExplicitLod */
        case 306u: /* OpImageSparseSampleExplicitLod */
        case 310u: /* OpImageSparseSampleProjExplicitLod */
            return 5;
        case 90u:  /* OpImageSampleDrefExplicitLod */
        case 94u:  /* OpImageSampleProjDrefExplicitLod */
        case 308u: /* OpImageSparseSampleDrefExplicitLod */
        case 312u: /* OpImageSparseSampleProjDrefExplicitLod */
            return 6;
        default:
            return 0;
    }
}

static inline int astra_txd_all_has_res(uint32_t op) {
    switch (op) {
        case 1u:   /* OpUndef */
        case 12u:  /* OpExtInst */
        case 44u:  /* OpConstantComposite */
        case 51u:  /* OpSpecConstantComposite */
        case 55u:  /* OpFunctionParameter */
        case 57u:  /* OpFunctionCall */
        case 61u:  /* OpLoad */
        case 79u:  /* OpVectorShuffle */
        case 80u:  /* OpCompositeConstruct */
        case 83u:  /* OpCopyObject */
        case 124u: /* OpBitcast */
        case 127u: /* OpFNegate */
        case 129u: /* OpFAdd */
        case 131u: /* OpFSub */
        case 133u: /* OpFMul */
        case 136u: /* OpFDiv */
        case 142u: /* OpVectorTimesScalar */
        case 169u: /* OpSelect */
        case 245u: /* OpPhi */
            return 1;
        default:
            return 0;
    }
}

static inline int astra_txd_all_fix(uint32_t **w_io, size_t *nb_io) {
    if (!w_io || !*w_io || !nb_io || (*nb_io & 3u) || *nb_io < 20u) return 0;
    const uint32_t *w = *w_io;
    const size_t nw = *nb_io / 4u;
    if (w[0] != 0x07230203u) return 0;
    const uint32_t bound = w[3];
    if (bound < 2u || bound > (1u << 24)) return 0;

    // Zero-allocation fast pre-check: skip modules with no Grad sample sites.
    int maybe = 0;
    for (size_t i = 5; i < nw; ) {
        uint32_t op = w[i] & 0xffffu, wc = w[i] >> 16;
        if (!wc || i + wc > nw) return 0;
        int oidx = astra_txd_all_grad_oidx(op);
        if (oidx && wc > (uint32_t)oidx && (w[i + oidx] & 4u)) {
            maybe = 1;
        }
        i += wc;
    }
    if (!maybe) return 0;

    uint8_t *ty_dim = (uint8_t *)calloc(bound, sizeof *ty_dim);
    uint32_t *def_ty = (uint32_t *)calloc(bound, sizeof *def_ty);
    if (!ty_dim || !def_ty) {
        free(ty_dim);
        free(def_ty);
        return 0;
    }

    // Pass 1: gather f32/vec2/vec3 types, value result types, and count valid Grad sites.
    int in_fn = 0;
    uint32_t sites = 0;
    size_t extra_words = 0;
    for (size_t i = 5; i < nw; ) {
        uint32_t op = w[i] & 0xffffu, wc = w[i] >> 16;
        if (!wc || i + wc > nw) {
            free(ty_dim);
            free(def_ty);
            return 0;
        }
        if (op == 54u) {
            in_fn = 1;
        } else if (op == 56u) {
            in_fn = 0;
        } else if (op == 22u && wc >= 3u && w[i + 2] == 32u && w[i + 1] < bound) {
            ty_dim[w[i + 1]] = 1u;
        } else if (op == 23u && wc >= 4u && w[i + 1] < bound && w[i + 2] < bound &&
                   ty_dim[w[i + 2]] == 1u && (w[i + 3] == 2u || w[i + 3] == 3u)) {
            ty_dim[w[i + 1]] = (uint8_t)w[i + 3];
        } else if (wc >= 3u && astra_txd_all_has_res(op) && w[i + 2] < bound) {
            def_ty[w[i + 2]] = w[i + 1];
        } else if (in_fn) {
            int oidx = astra_txd_all_grad_oidx(op);
            if (oidx && wc > (uint32_t)oidx && (w[i + oidx] & 4u)) {
                uint32_t mask = w[i + oidx];
                uint32_t gidx = (uint32_t)oidx + 1u + ((mask & 1u) ? 1u : 0u) + ((mask & 2u) ? 1u : 0u);
                if (gidx + 1u < wc) {
                    uint32_t g1 = w[i + gidx], g2 = w[i + gidx + 1u];
                    if (g1 < bound && g2 < bound) {
                        uint32_t t1 = def_ty[g1], t2 = def_ty[g2];
                        if (t1 && t1 == t2 && t1 < bound) {
                            uint8_t dim = ty_dim[t1];
                            if (dim == 2u || dim == 3u) {
                                sites++;
                                extra_words += (dim == 2u) ? 14u : 16u;
                            }
                        }
                    }
                }
            }
        }
        i += wc;
    }

    if (!sites || (uint64_t)bound + (uint64_t)sites * 2ull > 0x00ffffffull ||
        extra_words > (SIZE_MAX / sizeof(uint32_t)) - nw) {
        free(ty_dim);
        free(def_ty);
        return 0;
    }

    const size_t out_nw = nw + extra_words;
    uint32_t *out = (uint32_t *)malloc(out_nw * sizeof *out);
    if (!out) {
        free(ty_dim);
        free(def_ty);
        return 0;
    }

    memcpy(out, w, 5u * sizeof *out);
    uint32_t next_id = bound;
    size_t dst = 5u;
    in_fn = 0;

    // Pass 2: emit de-interleaving OpVectorShuffle pairs immediately before each matched Grad sample.
    for (size_t i = 5; i < nw; ) {
        uint32_t op = w[i] & 0xffffu, wc = w[i] >> 16;
        if (op == 54u) in_fn = 1;
        else if (op == 56u) in_fn = 0;

        int patched = 0;
        if (in_fn) {
            int oidx = astra_txd_all_grad_oidx(op);
            if (oidx && wc > (uint32_t)oidx && (w[i + oidx] & 4u)) {
                uint32_t mask = w[i + oidx];
                uint32_t gidx = (uint32_t)oidx + 1u + ((mask & 1u) ? 1u : 0u) + ((mask & 2u) ? 1u : 0u);
                if (gidx + 1u < wc) {
                    uint32_t g1 = w[i + gidx], g2 = w[i + gidx + 1u];
                    if (g1 < bound && g2 < bound) {
                        uint32_t t1 = def_ty[g1], t2 = def_ty[g2];
                        if (t1 && t1 == t2 && t1 < bound && (ty_dim[t1] == 2u || ty_dim[t1] == 3u)) {
                            uint8_t dim = ty_dim[t1];
                            uint32_t id1 = next_id++;
                            uint32_t id2 = next_id++;
                            if (dim == 2u) {
                                out[dst++] = (7u << 16) | 79u; /* OpVectorShuffle */
                                out[dst++] = t1;
                                out[dst++] = id1;
                                out[dst++] = g1;
                                out[dst++] = g2;
                                out[dst++] = 0u;
                                out[dst++] = 2u;
                                out[dst++] = (7u << 16) | 79u; /* OpVectorShuffle */
                                out[dst++] = t1;
                                out[dst++] = id2;
                                out[dst++] = g1;
                                out[dst++] = g2;
                                out[dst++] = 1u;
                                out[dst++] = 3u;
                            } else {
                                out[dst++] = (8u << 16) | 79u; /* OpVectorShuffle */
                                out[dst++] = t1;
                                out[dst++] = id1;
                                out[dst++] = g1;
                                out[dst++] = g2;
                                out[dst++] = 0u;
                                out[dst++] = 2u;
                                out[dst++] = 4u;
                                out[dst++] = (8u << 16) | 79u; /* OpVectorShuffle */
                                out[dst++] = t1;
                                out[dst++] = id2;
                                out[dst++] = g1;
                                out[dst++] = g2;
                                out[dst++] = 1u;
                                out[dst++] = 3u;
                                out[dst++] = 5u;
                            }
                            memcpy(out + dst, w + i, wc * sizeof *out);
                            out[dst + gidx] = id1;
                            out[dst + gidx + 1u] = id2;
                            dst += wc;
                            patched = 1;
                        }
                    }
                }
            }
        }
        if (!patched) {
            memcpy(out + dst, w + i, wc * sizeof *out);
            dst += wc;
        }
        i += wc;
    }

    free(ty_dim);
    free(def_ty);
    if (dst != out_nw) {
        free(out);
        return 0;
    }
    out[3] = next_id;
    free(*w_io);
    *w_io = out;
    *nb_io = out_nw * sizeof *out;
    return (int)sites;
}
