// SPIR-V rewrites the replay makes at pipeline time (plain C, no Vulkan: unit-tested on the Mac by dm/host/tests/t_android_spvpatch.c).
//
// vka_spv_vin_retype: vertex inputs fed integer formats. The translator declares every vertex input a vec4 of floats (the library's vin_types say float for all of
// Donkey Kong Bananza's 65,846 inputs) and a shader that uses one as integer bits bit-casts it. On Maxwell an attribute of an integer format (UINT8 â€¦ SINT32) puts the
// integer, widened by its own sign, into the 32-bit register the shader reads, so those bits are what the bit-cast must see (bone indices, packed data). Vulkan gives a float
// input only a float, normalized or scaled format, and a USCALED stand-in hands the shader the bits of 5.0 instead of 5. So for a pipeline whose integer attributes feed float
// inputs, the vertex module is rewritten: those inputs become uvec4 / ivec4 (Input variables of the integer vector type), and each load of one, or of a component through an
// access chain, is followed by an OpBitcast back to the float type the body expects. The bits are then Maxwell's, and the attribute keeps its own integer format.
// nvn_mtl.m reaches the same bits by converting such attributes on the CPU into float32 bits (vconv_int); the Apple chain's dmsh_vin is the reverse case (integer inputs fed float formats).
#include "vka_spvpatch.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

enum { OpExtInst = 12, OpName = 5, OpMemberName = 6, OpEntryPoint = 15, OpTypeInt = 21, OpTypeFloat = 22, OpTypeVector = 23, OpTypePointer = 32, OpFunction = 54,
       OpVariable = 59, OpLoad = 61, OpAccessChain = 65, OpInBoundsAccessChain = 66, OpDecorate = 71, OpMemberDecorate = 72, OpBitcast = 124,
       OpDecorateId = 332, OpDecorateString = 5632, OpMemberDecorateString = 5633 };
enum { DecLocation = 30, SCInput = 1 };
enum { OpConstantFalse = 42, OpSpecConstantTrue = 48, OpSpecConstantFalse = 49, OpSpecConstant = 50, OpSpecConstantComposite = 51, OpSpecConstantOp = 52, DecSpecId = 1 };

typedef struct { uint32_t *w; size_t n, cap; } vec_t;
static int put(vec_t *v, uint32_t x) {
    if (v->n == v->cap) { size_t c = v->cap ? 2 * v->cap : 4096; uint32_t *p = realloc(v->w, c * 4); if (!p) return 0; v->w = p; v->cap = c; }
    v->w[v->n++] = x; return 1;
}
static int put_n(vec_t *v, const uint32_t *x, size_t n) { for (size_t i = 0; i < n; i++) if (!put(v, x[i])) return 0; return 1; }

uint32_t *vka_spv_vin_retype(const uint32_t *w, size_t nw, uint32_t umask, uint32_t smask, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t *cls = NULL; vec_t o = {0};   // cls[id]: 0 untouched, 1 a retyped input or a chain into one, as uint, 2 as int (bit 4: the id is a pointer to a vec4)
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    if (!(cls = calloc(bound, 4))) { snprintf(err, errn, "out of memory"); return NULL; }
    if ((umask | smask) == 0 || (umask & smask)) FAIL("no input, or an input both uint and int");
    // Pass 1: locations, the types, the Input variables
    uint32_t *loc = calloc(bound, 4); if (!loc) FAIL("out of memory");
    for (uint32_t i = 0; i < bound; i++) loc[i] = ~0u;
    uint32_t t_f32 = 0, t_u32 = 0, t_i32 = 0, t_v4f = 0, t_v4u = 0, t_v4i = 0, p_in_v4f = 0;
    uint32_t p_in[2][2] = {{0}};   // [uint/int][scalar/vec4] Input pointers that exist
    size_t first_fn = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) { free(loc); FAIL("bad instruction at word %zu", i); }
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecLocation && w[i + 1] < bound) loc[w[i + 1]] = w[i + 3];
        else if (op == OpTypeFloat && len >= 3 && w[i + 2] == 32) t_f32 = w[i + 1];
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32) { if (w[i + 3]) t_i32 = w[i + 1]; else t_u32 = w[i + 1]; }
        else if (op == OpTypeVector && len >= 4 && w[i + 3] == 4) {
            if (w[i + 2] == t_f32 && t_f32) t_v4f = w[i + 1]; else if (w[i + 2] == t_u32 && t_u32) t_v4u = w[i + 1]; else if (w[i + 2] == t_i32 && t_i32) t_v4i = w[i + 1]; }
        else if (op == OpTypePointer && len >= 4 && w[i + 2] == SCInput) {
            uint32_t t = w[i + 3];
            if (t == t_v4f && t) p_in_v4f = w[i + 1];
            for (int c = 0; c < 2; c++) { if (t == (c ? t_i32 : t_u32) && t) p_in[c][0] = w[i + 1]; if (t == (c ? t_v4i : t_v4u) && t) p_in[c][1] = w[i + 1]; }
        }
        else if (op == OpFunction && first_fn == nw) first_fn = i;
        i += len;
    }
    if (!t_f32 || !t_v4f || !p_in_v4f) { free(loc); FAIL("no vec4 float input type"); }
    // New ids for the types the module lacks
    uint32_t nb = bound;
    int need_c[2] = {(umask != 0), (smask != 0)};
    uint32_t t_s[2] = {t_u32, t_i32}, t_v[2] = {t_v4u, t_v4i};
    uint32_t mk_s[2] = {0}, mk_v[2] = {0}, mk_p[2][2] = {{0}};
    for (int c = 0; c < 2; c++) if (need_c[c]) {
        if (!t_s[c]) t_s[c] = mk_s[c] = nb++;
        if (!t_v[c]) t_v[c] = mk_v[c] = nb++;
        if (!p_in[c][0]) p_in[c][0] = mk_p[c][0] = nb++;
        if (!p_in[c][1]) p_in[c][1] = mk_p[c][1] = nb++;
    }
    // The input variables to retype: Location in a mask, type pointer-to-vec4-float
    uint32_t moved[32]; int nmoved = 0, found = 0;
    for (size_t i = 5; i < first_fn;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpVariable && len >= 4 && w[i + 3] == SCInput && w[i + 2] < bound && w[i + 1] == p_in_v4f) {
            uint32_t id = w[i + 2], l = loc[id];
            if (l < 32 && ((umask | smask) >> l & 1)) { cls[id] = (umask >> l & 1 ? 1 : 2) | 16; if (nmoved < 32) moved[nmoved++] = id; found |= 1u << l; }
        }
        i += len;
    }
    free(loc);
    if ((uint32_t)found != (umask | smask)) FAIL("inputs %#x are not vec4 float Input variables", (umask | smask) & ~(uint32_t)found);
    // Pass 2: copy, retyping. The globals up to the first function, minus the moved variables; then the new types and the variables; then the functions
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == first_fn) {
            for (int c = 0; c < 2; c++) if (need_c[c]) {
                if (mk_s[c]) { uint32_t x[4] = {4u << 16 | OpTypeInt, mk_s[c], 32, (uint32_t)c}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                if (mk_v[c]) { uint32_t x[4] = {4u << 16 | OpTypeVector, mk_v[c], t_s[c], 4}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                if (mk_p[c][0]) { uint32_t x[4] = {4u << 16 | OpTypePointer, mk_p[c][0], SCInput, t_s[c]}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                if (mk_p[c][1]) { uint32_t x[4] = {4u << 16 | OpTypePointer, mk_p[c][1], SCInput, t_v[c]}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            }
            for (int k = 0; k < nmoved; k++) { uint32_t x[4] = {4u << 16 | OpVariable, p_in[(cls[moved[k]] & 3) - 1][1], moved[k], SCInput}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
        }
        if (op == OpVariable && len >= 4 && w[i + 2] < bound && cls[w[i + 2]] && i < first_fn) { i += len; continue; }   // re-emitted above
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && cls[w[i + 3]]) {
            int c = (cls[w[i + 3]] & 3) - 1; uint32_t rt = w[i + 1], r = w[i + 2];
            // The chain's result: a component (pointer to float) or the vector itself (no index)
            if (r >= bound) FAIL("bad id");
            int vec = len == 4;
            if (!vec && len != 5) FAIL("an access chain of %u indexes into a retyped input", len - 4);
            (void)rt;
            cls[r] = (uint32_t)(c + 1) | (vec ? 16 : 0);
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = p_in[c][vec];
            i += len; continue;
        }
        if (op == OpLoad && len >= 4 && w[i + 3] < bound && cls[w[i + 3]]) {
            int c = (cls[w[i + 3]] & 3) - 1, vec = (cls[w[i + 3]] & 16) != 0;
            uint32_t ft = w[i + 1], r = w[i + 2], tmp = nb++;
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = vec ? t_v[c] : t_s[c]; o.w[o.n - len + 2] = tmp;
            uint32_t x[4] = {4u << 16 | OpBitcast, ft, r, tmp}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            i += len; continue;
        }
        // Any other use of a retyped variable or chain (a call argument, a copy): not understood, refused. Debug names, decorations and the entry point's interface are fine
        if (op != OpName && op != OpMemberName && op != OpEntryPoint && op != OpDecorate && op != OpMemberDecorate && op != OpDecorateId && op != OpDecorateString && op != OpMemberDecorateString
            && i >= first_fn)
            for (uint32_t k = 1; k < len; k++) if (!(op == OpExtInst && k == 4) && w[i + k] < bound && cls[w[i + k]] && op != OpVariable) FAIL("opcode %u uses a retyped input (id %u)", op, w[i + k]);
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(cls);
    *out_nw = o.n; return o.w;
fail:
    free(cls); free(o.w);
    return NULL;
#undef FAIL
}

// vka_spv_subgroup_single: subgroup operations in a stage the device has none for. The Adreno 840 lists subgroup operations for the fragment and compute stages only
// (VkPhysicalDeviceSubgroupProperties::supportedStages 0xf0), and the translator emits them wherever the Maxwell code votes or shuffles: in Donkey Kong Bananza four geometry
// shaders (the terrain's culling shader 5d537f7630ec3671 among them) count each warp's surviving triangles with a ballot, let one lane add them to the chunk's indirect draw
// record and hand the base to the others with a shuffle. The driver takes the module and gives no meaningful lanes, so triangles were dropped or written over each other:
// black holes in the cave walls. Rewritten as subgroups of one invocation, which every warp-level algorithm must already handle (a warp with one active lane): the
// invocation's id is 0, the subgroup size 1, a ballot is its predicate in bit 0, the equal / less-or-equal / greater-or-equal masks are bit 0, the less / greater masks 0,
// a shuffle or broadcast returns its own value, all / any return the predicate, all-equal and elect true. Ballot counts, finds and inverse ballots are refused (none met)
enum { OpTypeBool = 20, OpConstantTrue = 41, OpConstant = 43, OpConstantComposite = 44, OpCompositeConstruct = 80, OpCopyObject = 83, OpSelect = 169,
       OpGNUElect = 333, OpGNUAll = 334, OpGNUAny = 335, OpGNUAllEqual = 336, OpGNUBroadcast = 337, OpGNUBroadcastFirst = 338, OpGNUBallot = 339,
       OpGNUShuffle = 345, OpGNUShuffleXor = 346, OpGNUShuffleUp = 347, OpGNUShuffleDown = 348 };
enum { DecBuiltIn = 11, BISubgroupSize = 36, BISubgroupLocalInvocationId = 41, BIEq = 4416, BIGe = 4417, BIGt = 4418, BILe = 4419, BILt = 4420 };
static int bi_kind(uint32_t b) {   // 1 = value 0 (id, lt, gt), 2 = value 1 (size, eq, le, ge), 0 = not a subgroup built-in
    switch (b) { case BISubgroupLocalInvocationId: case BILt: case BIGt: return 1; case BISubgroupSize: case BIEq: case BILe: case BIGe: return 2; default: return 0; }
}
int vka_spv_subgroup_rows(const uint32_t *w, size_t nw) {
    enum { BINumSubgroups = 38, BISubgroupId = 40 };
    if (nw < 5 || w[0] != 0x07230203) return 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) return 0;
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && (w[i + 3] == BINumSubgroups || w[i + 3] == BISubgroupId)) return 1;
        if (op == OpFunction) return 0;   // decorations come before the functions
        i += len;
    }
    return 0;
}
uint32_t *vka_spv_subgroup_single(const uint32_t *w, size_t nw, size_t *out_nw, int *changed, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint8_t *bi = NULL, *chain = NULL; int32_t *cval = NULL; vec_t o = {0}; *changed = 0;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3], nb = bound;
    bi = calloc(bound, 1); chain = calloc(bound, 1); cval = malloc((size_t)bound * 4);
    if (!bi || !chain || !cval) FAIL("out of memory");
    for (uint32_t i = 0; i < bound; i++) cval[i] = -1;
    uint32_t t_u32 = 0, t_v4u = 0, t_bool = 0; size_t first_fn = nw; int any = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && w[i + 1] < bound && bi_kind(w[i + 3])) bi[w[i + 1]] = (uint8_t)bi_kind(w[i + 3]) | (w[i + 3] >= BIEq ? 4 : 0);   // bit 2: a vec4 mask
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32 && !w[i + 3]) t_u32 = w[i + 1];
        else if (op == OpTypeBool && len >= 2) t_bool = w[i + 1];
        else if (op == OpTypeVector && len >= 4 && w[i + 3] == 4 && w[i + 2] == t_u32 && t_u32) t_v4u = w[i + 1];
        else if (op == OpConstant && len >= 4 && w[i + 2] < bound) cval[w[i + 2]] = (int32_t)w[i + 3];
        else if (op == OpFunction && first_fn == nw) first_fn = i;
        else if (op >= OpGNUElect && op <= OpGNUShuffleDown) any = 1;
        i += len;
    }
    for (uint32_t i = 0; i < bound && !any; i++) any = bi[i] != 0;
    if (!any) { free(bi); free(chain); free(cval); return NULL; }   // nothing to do
    if (!t_u32) FAIL("no 32-bit unsigned type");
    uint32_t mk_v4 = t_v4u ? 0 : nb++, mk_bool = t_bool ? 0 : nb++; if (!t_v4u) t_v4u = mk_v4; if (!t_bool) t_bool = mk_bool;
    uint32_t c0 = nb++, c1 = nb++, cv0 = nb++, cv1 = nb++, ctrue = nb++;   // uint 0, uint 1, uvec4(0), uvec4(1, 0, 0, 0), true
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == first_fn) {
            if (mk_bool) { uint32_t x[2] = {2u << 16 | OpTypeBool, mk_bool}; if (!put_n(&o, x, 2)) FAIL("out of memory"); }
            if (mk_v4) { uint32_t x[4] = {4u << 16 | OpTypeVector, mk_v4, t_u32, 4}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            uint32_t x[] = {4u << 16 | OpConstant, t_u32, c0, 0, 4u << 16 | OpConstant, t_u32, c1, 1, 7u << 16 | OpConstantComposite, t_v4u, cv0, c0, c0, c0, c0,
                            7u << 16 | OpConstantComposite, t_v4u, cv1, c1, c0, c0, c0, 3u << 16 | OpConstantTrue, t_bool, ctrue};
            if (!put_n(&o, x, sizeof x / 4)) FAIL("out of memory");
        }
        if (i >= first_fn) {
            if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && bi[w[i + 3]]) {   // a component of a mask
                if (len != 5 || w[i + 4] >= bound || cval[w[i + 4]] < 0) FAIL("an access chain into a subgroup mask with a non-constant index");
                int k = bi[w[i + 3]] & 3; chain[w[i + 2]] = (uint8_t)(k == 2 && cval[w[i + 4]] == 0 ? 2 : 1);   // bit 0 only for eq / le / ge
                i += len; continue;   // dropped: its loads become constants
            }
            if (op == OpLoad && len >= 4 && w[i + 3] < bound && (bi[w[i + 3]] || chain[w[i + 3]])) {
                uint32_t v = chain[w[i + 3]] ? (chain[w[i + 3]] == 2 ? c1 : c0) : (bi[w[i + 3]] & 4) ? ((bi[w[i + 3]] & 3) == 2 ? cv1 : cv0) : ((bi[w[i + 3]] & 3) == 2 ? c1 : c0);
                uint32_t x[4] = {4u << 16 | OpCopyObject, w[i + 1], w[i + 2], v}; if (!put_n(&o, x, 4)) FAIL("out of memory");
                i += len; *changed = 1; continue;
            }
            if (op >= OpGNUElect && op <= OpGNUShuffleDown) {
                uint32_t rt = w[i + 1], r = w[i + 2], v;
                switch (op) {
                case OpGNUElect: case OpGNUAllEqual: v = ctrue; break;
                case OpGNUAll: case OpGNUAny: case OpGNUBroadcast: case OpGNUBroadcastFirst: case OpGNUShuffle: case OpGNUShuffleXor: case OpGNUShuffleUp: case OpGNUShuffleDown:
                    if (len < 5) FAIL("short subgroup instruction %u", op);
                    v = w[i + 4]; break;
                case OpGNUBallot: {
                    if (len < 5 || rt != t_v4u) FAIL("a ballot of an unexpected type");
                    uint32_t tmp = nb++;
                    uint32_t x[] = {6u << 16 | OpSelect, t_u32, tmp, w[i + 4], c1, c0, 7u << 16 | OpCompositeConstruct, t_v4u, r, tmp, c0, c0, c0};
                    if (!put_n(&o, x, sizeof x / 4)) FAIL("out of memory");
                    i += len; *changed = 1; continue; }
                default: FAIL("subgroup instruction %u not rewritten", op);
                }
                uint32_t x[4] = {4u << 16 | OpCopyObject, rt, r, v}; if (!put_n(&o, x, 4)) FAIL("out of memory");
                i += len; *changed = 1; continue;
            }
        }
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(bi); free(chain); free(cval);
    *out_nw = o.n; return o.w;
fail:
    free(bi); free(chain); free(cval); free(o.w);
    return NULL;
#undef FAIL
}

// vka_spv_gs_claim: a geometry shader that writes memory, made to write it once per primitive. The Adreno 840 runs a geometry shader several times for each primitive (three
// times for a triangle in and three vertices out, counted with an atomic add per gl_PrimitiveIDIn), each run executing the whole body: whatever the shader writes to memory
// is written that many times. Donkey Kong Bananza's terrain culling shader 5d537f7630ec3671 added each surviving triangle 3 times to its chunk's indirect draw record and wrote
// its indices 3 times, past the chunk's index buffer into the next chunk's: black holes in the cave walls. Vulkan says nothing of how many times a geometry shader runs, so the
// module claims its primitive first: one word per primitive in a storage buffer the replay binds at set 0 binding `binding` (VKA_GS_CLAIM_BINDING, zeroed for each draw), set by an atomic exchange
// at gl_PrimitiveIDIn; only the run that finds it 0 writes memory. Every store and copy into Uniform / StorageBuffer / PhysicalStorageBuffer / Image memory, image write and
// atomic is put under that condition (its block split around it); the other runs see an atomic's result as the memory's value (a compare-exchange its comparator, so a
// compare-exchange loop ends). What the shader emits is left alone: every run emits as before. Returns the count of memory writes (0: nothing to do, *out NULL), -1 with err
// on failure; with out and a count above 0, the rewritten module (malloc'd, *out_nw words)
enum { OpUndef = 1, OpExecutionMode = 16, OpTypeRuntimeArray = 29, OpTypeStruct = 30, OpTypeForwardPointer = 39,
       OpFunctionEnd = 56, OpFunctionParameter = 55, OpImageTexelPointer = 60, OpStore = 62, OpCopyMemory = 63, OpCopyMemorySized = 64, OpPtrAccessChain = 67,
       OpInBoundsPtrAccessChain = 70, OpImageWrite = 99, OpConvertUToPtr = 120, OpIEqual = 170, OpPhi = 245, OpLoopMerge = 246, OpSelectionMerge = 247, OpLabel = 248,
       OpBranch = 249, OpBranchConditional = 250, OpSwitch = 251, OpKill = 252, OpReturn = 253, OpReturnValue = 254, OpUnreachable = 255, OpTerminateInvocation = 4416,
       OpAtomicStore = 228, OpAtomicExchange = 229, OpAtomicCompareExchange = 230, OpAtomicCompareExchangeWeak = 231, OpAtomicXor = 242,
       OpAtomicFMinEXT = 5614, OpAtomicFMaxEXT = 5615, OpAtomicFAddEXT = 6035, OpDecorationGroup = 73, OpGroupDecorate = 74, OpGroupMemberDecorate = 75 };
enum { SCUniform = 2, SCPrivate = 6, SCImage = 11, SCStorageBuffer = 12, SCPhysicalStorageBuffer = 5349, DecBufferBlock = 3, DecArrayStride = 6, DecOffset = 35,
       DecBinding = 33, DecDescriptorSet = 34, BIPrimitiveId = 7 };
static int sc_mem(uint32_t sc) { return sc == SCUniform || sc == SCImage || sc == SCStorageBuffer || sc == SCPhysicalStorageBuffer; }
static int is_term(uint32_t op) { return op == OpBranch || op == OpBranchConditional || op == OpSwitch || op == OpKill || op == OpReturn || op == OpReturnValue || op == OpUnreachable || op == OpTerminateInvocation; }
static int is_annot(uint32_t op) { return op == OpDecorate || op == OpMemberDecorate || op == OpDecorationGroup || op == OpGroupDecorate || op == OpGroupMemberDecorate || op == OpDecorateId || op == OpDecorateString || op == OpMemberDecorateString; }
// One pass of the rewrite, run twice: the first records in rec where each split block of the input ends, the second gives that to the phis (last) that name such a block
// as their parent (the new ids are the same in both passes)
static int claim_pass(const uint32_t *w, size_t nw, uint32_t binding, const uint32_t *last, uint32_t *rec, vec_t *o, int *found, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t bound = w[3], nb = bound;
    // From SPIR-V 1.4 (a module vka_spv_no_int64 moved to 1.5) the claim buffer is a Block in the StorageBuffer class (BufferBlock is gone) and the entry point lists it and the
    // guard variable (every global it uses); before, a BufferBlock in the Uniform class
    const int v14 = w[1] >= 0x10400; const uint32_t scb = v14 ? SCStorageBuffer : SCUniform, blk = v14 ? 2u /* Block */ : DecBufferBlock;
    uint32_t *psc = calloc(bound, 4), *ty = calloc(bound, 4);   // psc[pointer type]: storage class + 1; ty[id]: the type of a pointer-valued id
    if (!psc || !ty) FAIL("out of memory");
    uint32_t t_bool = 0, t_u32 = 0, t_i32 = 0, p_in_i32 = 0, p_priv_bool = 0, p_uni_u32 = 0, main_fn = 0, prim_var = 0;
    size_t first_fn = nw, first_annot = nw, ep_at = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if ((op == OpTypePointer || op == OpTypeForwardPointer) && len >= 3 && w[i + 1] < bound) psc[w[i + 1]] = w[i + 2] + 1;
        if (op == OpTypePointer && len >= 4) {
            if (w[i + 2] == SCInput && w[i + 3] && w[i + 3] == t_i32) p_in_i32 = w[i + 1];
            if (w[i + 2] == SCPrivate && w[i + 3] && w[i + 3] == t_bool) p_priv_bool = w[i + 1];
            if (w[i + 2] == scb && w[i + 3] && w[i + 3] == t_u32) p_uni_u32 = w[i + 1];
        }
        else if ((op == OpVariable || op == OpAccessChain || op == OpInBoundsAccessChain || op == OpPtrAccessChain || op == OpInBoundsPtrAccessChain || op == OpConvertUToPtr ||
                  op == OpBitcast || op == OpCopyObject || op == OpImageTexelPointer || op == OpFunctionParameter) && len >= 3 && w[i + 2] < bound) ty[w[i + 2]] = w[i + 1];
        if (op == OpTypeBool) t_bool = w[i + 1];
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32) { if (w[i + 3]) t_i32 = w[i + 1]; else t_u32 = w[i + 1]; }
        else if (op == OpEntryPoint && len >= 3) { if (main_fn) FAIL("more than one entry point"); main_fn = w[i + 2]; ep_at = i; }
        else if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && w[i + 3] == BIPrimitiveId) prim_var = w[i + 1];
        else if (op == OpExecutionMode && len >= 4 && w[i + 2] == 0 && w[i + 3] > 1) FAIL("%u invocations a primitive: they would share its claim", w[i + 3]);   // Invocations
        if (is_annot(op) && first_annot == nw) first_annot = i;
        if (op == OpFunction && first_fn == nw) first_fn = i;
        i += len;
    }
    if (!main_fn || first_fn == nw || !t_u32) FAIL("no entry point, function or 32-bit unsigned type");
    if (first_annot > first_fn) first_annot = first_fn;
    if (prim_var && (!p_in_i32 || ty[prim_var] != p_in_i32)) FAIL("a PrimitiveId input that is not a 32-bit int");
    // New ids: types missing, the claim buffer's types and variable, the constants, the guard variable
    uint32_t mk_bool = t_bool ? 0 : nb++, mk_i32 = t_i32 ? 0 : nb++; if (!t_bool) t_bool = mk_bool; if (!t_i32) t_i32 = mk_i32;
    uint32_t mk_pin = p_in_i32 && !mk_i32 ? 0 : nb++, mk_ppb = p_priv_bool && !mk_bool ? 0 : nb++, mk_pu = p_uni_u32 ? 0 : nb++;
    if (mk_pin) p_in_i32 = mk_pin; if (mk_ppb) p_priv_bool = mk_ppb; if (mk_pu) p_uni_u32 = mk_pu;
    uint32_t mk_prim = prim_var ? 0 : nb++; if (!prim_var) prim_var = mk_prim;
    uint32_t rta = nb++, st = nb++, pst = nb++, cvar = nb++, c0 = nb++, c1 = nb++, gvar = nb++;
    if (!put_n(o, w, 5)) FAIL("out of memory");
    uint32_t cur = 0, cur_orig = 0; int in_fn = 0, in_main_entry = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == ep_at) {   // the PrimitiveId input joins the interface, and from 1.4 the claim buffer and the guard
            size_t at = o->n;
            if (!put_n(o, in, len) || (mk_prim && !put(o, prim_var)) || (v14 && (!put(o, cvar) || !put(o, gvar)))) FAIL("out of memory");
            o->w[at] = (uint32_t)(o->n - at) << 16 | OpEntryPoint; i += len; continue;
        }
        if (i == first_annot) {
            uint32_t x[] = {4u << 16 | OpDecorate, rta, DecArrayStride, 4, 3u << 16 | OpDecorate, st, blk, 5u << 16 | OpMemberDecorate, st, 0, DecOffset, 0,
                            4u << 16 | OpDecorate, cvar, DecDescriptorSet, 0, 4u << 16 | OpDecorate, cvar, DecBinding, binding};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
            if (mk_prim) { uint32_t y[] = {4u << 16 | OpDecorate, mk_prim, DecBuiltIn, BIPrimitiveId}; if (!put_n(o, y, 4)) FAIL("out of memory"); }
        }
        if (i == first_fn) {
            if (mk_bool) { uint32_t x[] = {2u << 16 | OpTypeBool, mk_bool}; if (!put_n(o, x, 2)) FAIL("out of memory"); }
            if (mk_i32) { uint32_t x[] = {4u << 16 | OpTypeInt, mk_i32, 32, 1}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_pin) { uint32_t x[] = {4u << 16 | OpTypePointer, mk_pin, SCInput, t_i32}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_ppb) { uint32_t x[] = {4u << 16 | OpTypePointer, mk_ppb, SCPrivate, t_bool}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_pu) { uint32_t x[] = {4u << 16 | OpTypePointer, mk_pu, scb, t_u32}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_prim) { uint32_t x[] = {4u << 16 | OpVariable, p_in_i32, mk_prim, SCInput}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            uint32_t x[] = {3u << 16 | OpTypeRuntimeArray, rta, t_u32, 3u << 16 | OpTypeStruct, st, rta, 4u << 16 | OpTypePointer, pst, scb, st,
                            4u << 16 | OpVariable, pst, cvar, scb, 4u << 16 | OpConstant, t_u32, c0, 0, 4u << 16 | OpConstant, t_u32, c1, 1,
                            4u << 16 | OpVariable, p_priv_bool, gvar, SCPrivate};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
        }
        if (op == OpFunction) { in_fn = 1; in_main_entry = w[i + 2] == main_fn ? 1 : 0; }
        else if (op == OpFunctionEnd) in_fn = 0;
        if (op == OpLabel) { cur = cur_orig = w[i + 1]; if (!put_n(o, in, len)) FAIL("out of memory"); i += len; continue; }
        if (in_main_entry == 1 && op != OpVariable && cur) {   // the claim, after the entry block's variables
            uint32_t pid = nb++, ptr = nb++, old = nb++, first = nb++;
            uint32_t x[] = {4u << 16 | OpLoad, t_i32, pid, prim_var, 6u << 16 | OpAccessChain, p_uni_u32, ptr, cvar, c0, pid,
                            7u << 16 | OpAtomicExchange, t_u32, old, ptr, c1, c0, c1, 5u << 16 | OpIEqual, t_bool, first, old, c0, 3u << 16 | OpStore, gvar, first};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
            in_main_entry = 2;
        }
        if (op == OpPhi && last) {   // a parent block that was split ends in its last piece
            if (!put_n(o, in, 3)) FAIL("out of memory");
            for (uint32_t k = 3; k + 1 < len; k += 2) { uint32_t par = in[k + 1]; if (!put(o, in[k]) || !put(o, par < bound && last[par] ? last[par] : par)) FAIL("out of memory"); }
            i += len; continue;
        }
        #define SC(id) ((id) < bound && ty[id] < bound && psc[ty[id]] ? psc[ty[id]] - 1 : 0u)
        int drop = 0, atomic = 0;
        if (in_fn && (op == OpStore || op == OpCopyMemory || op == OpCopyMemorySized || op == OpAtomicStore) && len >= 2 && sc_mem(SC(in[1]))) drop = 1;
        else if (in_fn && op == OpImageWrite) drop = 1;
        else if (in_fn && ((op >= OpAtomicExchange && op <= OpAtomicXor) || op == OpAtomicFMinEXT || op == OpAtomicFMaxEXT || op == OpAtomicFAddEXT) && len >= 4 && sc_mem(SC(in[3]))) atomic = 1;
        if (drop || atomic) {
            (*found)++;
            for (size_t j = i; j < nw;) { uint32_t oj = w[j] & 0xffff; if (oj == OpLoopMerge) FAIL("a memory write in a loop header block"); if (is_term(oj)) break; j += w[j] >> 16; }
            uint32_t g = nb++, a = nb++, l = nb++, fb = 0;
            if (atomic) {
                uint32_t sc = SC(in[3]);
                if ((op == OpAtomicCompareExchange || op == OpAtomicCompareExchangeWeak) && len >= 9) fb = in[8];
                else { fb = nb++;
                    if (sc == SCImage) { uint32_t x[] = {3u << 16 | OpUndef, in[1], fb}; if (!put_n(o, x, 3)) FAIL("out of memory"); }
                    else if (sc == SCPhysicalStorageBuffer) { uint32_t x[] = {6u << 16 | OpLoad, in[1], fb, in[3], 2, 4}; if (!put_n(o, x, 6)) FAIL("out of memory"); }   // Aligned 4
                    else { uint32_t x[] = {4u << 16 | OpLoad, in[1], fb, in[3]}; if (!put_n(o, x, 4)) FAIL("out of memory"); } }
            }
            uint32_t x[] = {4u << 16 | OpLoad, t_bool, g, gvar, 3u << 16 | OpSelectionMerge, l, 0, 4u << 16 | OpBranchConditional, g, a, l, 2u << 16 | OpLabel, a};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
            if (atomic) { uint32_t r = in[2]; if (!put(o, in[0]) || !put(o, in[1]) || !put(o, nb) || !put_n(o, in + 3, len - 3)) FAIL("out of memory");
                uint32_t ra = nb++, y[] = {2u << 16 | OpBranch, l, 2u << 16 | OpLabel, l, 7u << 16 | OpPhi, in[1], r, ra, a, fb, cur};
                if (!put_n(o, y, sizeof y / 4)) FAIL("out of memory"); }
            else { if (!put_n(o, in, len)) FAIL("out of memory"); uint32_t y[] = {2u << 16 | OpBranch, l, 2u << 16 | OpLabel, l}; if (!put_n(o, y, 4)) FAIL("out of memory"); }
            cur = l; if (rec && cur_orig < bound) rec[cur_orig] = l;
            i += len; continue;
        }
        #undef SC
        if (!put_n(o, in, len)) FAIL("out of memory");
        i += len;
    }
    o->w[3] = nb;
    free(psc); free(ty);
    return 0;
fail:
    free(psc); free(ty);
    return -1;
#undef FAIL
}
int vka_spv_gs_claim(const uint32_t *w, size_t nw, uint32_t binding, uint32_t **out, size_t *out_nw, char *err, size_t errn) {
    if (out) *out = NULL;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return -1; }
    uint32_t *rec = calloc(w[3], 4); vec_t o = {0}; int found = 0;
    if (!rec) { snprintf(err, errn, "out of memory"); return -1; }
    if (claim_pass(w, nw, binding, NULL, rec, &o, &found, err, errn)) { free(rec); free(o.w); return -1; }
    if (found && out) {
        free(o.w); o = (vec_t){0}; int f2 = 0;
        if (claim_pass(w, nw, binding, rec, NULL, &o, &f2, err, errn)) { free(rec); free(o.w); return -1; }
        *out = o.w; *out_nw = o.n; o.w = NULL;
    }
    free(rec); free(o.w);
    return found;
}

// vka_spv_fout_retype: float colour outputs drawn into integer targets. On Maxwell / Ampere a colour output is a 32-bit register per component and the target's format decides
// how its bits are read: a pixel shader the translator types as float (its outputs computed with float instructions, or moved through float registers) still writes the bits
// it holds into a UINT / SINT target. Vulkan leaves a float output to an integer attachment undefined, and the library's MOD_UINT / MOD_UINT_MIXED variants exist only for
// shaders whose outputs come from integer bits or constants (vk_android_build.py ps_variants). So for a pipeline where a float output meets an integer attachment, the module's
// Output variables at those locations (a float or a float vector) become the unsigned / signed integer type of as many components, each store into one (whole, or a component
// through an access chain) stores the OpBitcast of its value, and each load of one is bit-cast back. The bits reach the target unchanged, as on the Switch.
// Mario Kart World's fragment dcb0504c844f1ecc (DrivePassShaderDefault, paired with task-less mesh programs: by their shape ShadingRateWrite) writes its UINT target 0 this way
enum { SCOutput = 3 };
uint32_t *vka_spv_fout_retype(const uint32_t *w, size_t nw, uint32_t umask, uint32_t smask, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t *cls = NULL, *loc = NULL, *ty = NULL; vec_t o = {0};   // cls[id]: 1 uint / 2 int, bit 4 the whole variable (else a component chain); ty: for each float type id its components (1..4), 0 none
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    if ((umask | smask) == 0 || (umask & smask)) { snprintf(err, errn, "no output, or an output both uint and int"); return NULL; }
    if (!(cls = calloc(bound, 4)) || !(loc = calloc(bound, 4)) || !(ty = calloc(bound, 4))) FAIL("out of memory");
    for (uint32_t i = 0; i < bound; i++) loc[i] = ~0u;
    uint32_t t_f32 = 0, t_int[2] = {0}, t_ivec[2][5] = {{0}}, p_out_int[2][5] = {{0}};   // [uint/int][components]; the existing types
    uint32_t *ptee = calloc(bound, 4); if (!ptee) FAIL("out of memory");                // Output pointer type â†’ its pointee
    size_t first_fn = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) { free(ptee); FAIL("bad instruction at word %zu", i); }
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecLocation && w[i + 1] < bound) loc[w[i + 1]] = w[i + 3];
        else if (op == OpTypeFloat && len >= 3 && w[i + 2] == 32 && w[i + 1] < bound) { t_f32 = w[i + 1]; ty[t_f32] = 1; }
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32) t_int[w[i + 3] ? 1 : 0] = w[i + 1];
        else if (op == OpTypeVector && len >= 4 && w[i + 3] >= 2 && w[i + 3] <= 4 && w[i + 1] < bound) {
            if (w[i + 2] == t_f32 && t_f32) ty[w[i + 1]] = w[i + 3];
            for (int c = 0; c < 2; c++) if (w[i + 2] == t_int[c] && t_int[c]) t_ivec[c][w[i + 3]] = w[i + 1];
        }
        else if (op == OpTypePointer && len >= 4 && w[i + 2] == SCOutput && w[i + 1] < bound) {
            ptee[w[i + 1]] = w[i + 3];
            for (int c = 0; c < 2; c++) { if (w[i + 3] == t_int[c] && t_int[c]) p_out_int[c][1] = w[i + 1]; for (int n = 2; n <= 4; n++) if (w[i + 3] == t_ivec[c][n] && t_ivec[c][n]) p_out_int[c][n] = w[i + 1]; }
        }
        else if (op == OpFunction && first_fn == nw) first_fn = i;
        i += len;
    }
    for (int c = 0; c < 2; c++) t_ivec[c][1] = t_int[c];
    // The output variables to retype: Location in a mask, a pointer to a float or float vector
    uint32_t moved[32], mcomp[32]; int nmoved = 0; uint32_t found = 0, need[2] = {0};   // need[c]: bit n = the integer type of n components (and its pointers) is used
    for (size_t i = 5; i < first_fn;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpVariable && len >= 4 && w[i + 3] == SCOutput && w[i + 1] < bound && w[i + 2] < bound) {
            uint32_t id = w[i + 2], l = loc[id], pt = ptee[w[i + 1]], n = pt < bound ? ty[pt] : 0;
            if (l < 32 && ((umask | smask) >> l & 1)) {
                if (!n) { free(ptee); FAIL("output %u is not a float or float vector", l); }
                if (len > 4) { free(ptee); FAIL("output %u has an initializer", l); }   // (the translator emits none; re-emitted without it, unwritten components would change)
                if (nmoved == 32) { free(ptee); FAIL("too many outputs"); }
                int c = umask >> l & 1 ? 0 : 1;
                cls[id] = (uint32_t)(c + 1) | 16; mcomp[nmoved] = n; moved[nmoved++] = id;
                found |= 1u << l; need[c] |= 1u << n | 2u;   // (the scalar for component chains)
            }
        }
        i += len;
    }
    free(ptee);
    if (found != (umask | smask)) FAIL("outputs %#x are not float Output variables", (umask | smask) & ~found);
    // New ids for the types the module lacks
    uint32_t nb = bound, mk_t[2][5] = {{0}}, mk_p[2][5] = {{0}};
    for (int c = 0; c < 2; c++) for (int n = 1; n <= 4; n++) if (need[c] >> n & 1) {
        if (!t_ivec[c][n]) t_ivec[c][n] = mk_t[c][n] = nb++;
        if (!p_out_int[c][n]) p_out_int[c][n] = mk_p[c][n] = nb++;
    }
    if ((need[0] && !t_ivec[0][1]) || (need[1] && !t_ivec[1][1])) FAIL("no scalar type");
    // Pass 2: copy, retyping (the new types and the moved variables go right before the first function, as in vka_spv_vin_retype)
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == first_fn) {
            for (int c = 0; c < 2; c++) {
                if (mk_t[c][1]) { uint32_t x[4] = {4u << 16 | OpTypeInt, mk_t[c][1], 32, (uint32_t)c}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                for (int n = 2; n <= 4; n++) if (mk_t[c][n]) { uint32_t x[4] = {4u << 16 | OpTypeVector, mk_t[c][n], t_ivec[c][1], (uint32_t)n}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                for (int n = 1; n <= 4; n++) if (mk_p[c][n]) { uint32_t x[4] = {4u << 16 | OpTypePointer, mk_p[c][n], SCOutput, t_ivec[c][n]}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            }
            for (int k = 0; k < nmoved; k++) { uint32_t x[4] = {4u << 16 | OpVariable, p_out_int[(cls[moved[k]] & 3) - 1][mcomp[k]], moved[k], SCOutput}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
        }
        if (op == OpVariable && len >= 4 && w[i + 2] < bound && cls[w[i + 2]] && i < first_fn) { i += len; continue; }   // re-emitted above
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && cls[w[i + 3]]) {
            int c = (cls[w[i + 3]] & 3) - 1; uint32_t r = w[i + 2];
            if (r >= bound) FAIL("bad id");
            if (len != 5 || !(cls[w[i + 3]] & 16)) FAIL("an access chain of %u indexes into a retyped output", len - 4);
            cls[r] = (uint32_t)(c + 1);   // a component: pointer to the integer scalar
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = p_out_int[c][1];
            i += len; continue;
        }
        if (op == OpStore && len >= 3 && w[i + 1] < bound && cls[w[i + 1]]) {
            uint32_t p = w[i + 1], c = (cls[p] & 3) - 1, n = 1;
            if (cls[p] & 16) { for (int k = 0; k < nmoved; k++) if (moved[k] == p) n = mcomp[k]; }
            uint32_t tmp = nb++;
            uint32_t x[4] = {4u << 16 | OpBitcast, t_ivec[c][n], tmp, w[i + 2]}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 2] = tmp;
            i += len; continue;
        }
        if (op == OpLoad && len >= 4 && w[i + 3] < bound && cls[w[i + 3]]) {
            uint32_t p = w[i + 3], c = (cls[p] & 3) - 1, n = 1, ft = w[i + 1], r = w[i + 2], tmp = nb++;
            if (cls[p] & 16) { for (int k = 0; k < nmoved; k++) if (moved[k] == p) n = mcomp[k]; }
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = t_ivec[c][n]; o.w[o.n - len + 2] = tmp;
            uint32_t x[4] = {4u << 16 | OpBitcast, ft, r, tmp}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            i += len; continue;
        }
        if (op != OpName && op != OpMemberName && op != OpEntryPoint && op != OpDecorate && op != OpMemberDecorate && op != OpDecorateId && op != OpDecorateString && op != OpMemberDecorateString
            && i >= first_fn)
            for (uint32_t k = 1; k < len; k++) if (!(op == OpExtInst && k == 4) && w[i + k] < bound && cls[w[i + k]]) FAIL("opcode %u uses a retyped output (id %u)", op, w[i + k]);
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(cls); free(loc); free(ty);
    *out_nw = o.n; return o.w;
fail:
    free(cls); free(loc); free(ty); free(o.w);
    return NULL;
#undef FAIL
}

// vka_spv_spec_freeze: Qualcomm's Adreno 840 driver (Vulkan 1.4, driver 2150932524) reads SubgroupLocalInvocationId as 0 in every invocation of a compute or mesh shader
// whose module has a specialization constant (any SpecId, used or not, with or without VkSpecializationInfo), and the subgroup masks derived from it (Eq/Ge/Gt/Le/Lt) as
// those of lane 0; the subgroup operations themselves (shuffle, ballot, scans) still use the real lanes, and pixel shaders are not affected. Such a module with its
// specialization constants made plain constants reads its lanes right: SpecId spec_id takes value (a bool one: nonzero is true), the others keep their defaults, and the SpecId
// decorations are dropped. A malloc'd copy (*out_nw words); NULL when the module reads no lane built-in or has no SpecId (nothing to do), or has a specialization constant
// composite or operation (not folded here)
uint32_t *vka_spv_spec_freeze(const uint32_t *w, size_t nw, uint32_t spec_id, uint32_t value, size_t *out_nw) {
    if (nw < 5 || w[0] != 0x07230203) return NULL;
    enum { MAXSPEC = 16 }; uint32_t sid[MAXSPEC], sval[MAXSPEC]; int ns = 0, lane = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) return NULL;
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecSpecId) { if (ns == MAXSPEC) return NULL; sid[ns] = w[i + 1]; sval[ns++] = w[i + 3]; }
        else if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && (w[i + 3] == BISubgroupLocalInvocationId || (w[i + 3] >= BIEq && w[i + 3] <= BILt))) lane = 1;
        else if (op == OpSpecConstantComposite || op == OpSpecConstantOp) return NULL;
        i += len;
    }
    if (!lane || !ns) return NULL;
    uint32_t *o = malloc(nw * 4); if (!o) return NULL;
    size_t n = 0; memcpy(o, w, 5 * 4); n = 5;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecSpecId) { i += len; continue; }
        memcpy(o + n, w + i, len * 4);
        if ((op == OpSpecConstantTrue || op == OpSpecConstantFalse || op == OpSpecConstant) && len >= 3) {
            int k = 0; while (k < ns && sid[k] != w[i + 2]) k++;
            int mine = k < ns && sval[k] == spec_id;
            if (op == OpSpecConstant) { o[n] = len << 16 | OpConstant; if (mine && len == 4) o[n + 3] = value; }
            else o[n] = len << 16 | (mine ? (value ? OpConstantTrue : OpConstantFalse) : op == OpSpecConstantTrue ? OpConstantTrue : OpConstantFalse);
        }
        n += len; i += len;
    }
    *out_nw = n; return o;
}

// vka_spv_img_retype: shader images and textures the translator types as float, bound to textures of an integer format. On Maxwell / Ampere a formatted surface access
// (SULD.P / SUST.P) and a texture fetch move 32-bit registers, and the bound texture's format decides how their bits are read and written: a float typed shader that packs RGB9E5
// or R11G11B10 texels into integer bits and stores them through an R32_UINT texture view writes those bits (Ocarina of Time's agl_ndsr_vr_light compute shader a335c1db6270c355),
// and one that samples an R16G16_UINT, R32_UINT or RGBA8_UINT view gets the integers in its registers. The translator knows an image's format and a texture's class only from
// the shader facts, and without them (no PC pairing) it declares every formatted image a float image of unknown format and every texture a float texture. Vulkan leaves another
// class than the view's undefined, and a float view of the same size in its place (vka_tex.c class_twin) converts: an R16G16 or R8G8B8A8 one as floats or normalized values,
// and even an R32 float view may flush the bits that make a denormal or NaN. So for a pipeline that binds integer textures there, the module's UniformConstant image and
// sampled image variables at set 0 bindings base + n (n in umask / smask) become images of uint / int sampled type, each read, fetch, sample or gather is bit-cast back to
// the float vector the body expects and each texel written is the bit-cast of its float vector: the bits pass unchanged, as on the Switch. Taken: non-arrayed bindings of an
// unknown-format float storage image, a float sampled image or a combined float image and sampler (not a depth image); any other use of them (a depth comparison, a sparse
// read, an atomic through a texel pointer, a copy, a call argument) refuses the module
enum { OpConstantNull = 46, OpTypeImage = 25, OpTypeSampledImage = 27, OpSampledImage = 86, OpImageSampleImplicitLod = 87, OpImageSampleExplicitLod = 88,
       OpImageSampleProjImplicitLod = 91, OpImageSampleProjExplicitLod = 92, OpImageFetch = 95, OpImageGather = 96, OpImageRead = 98, OpImage = 100,
       OpImageQuerySizeLod = 103, OpImageQuerySize = 104, OpImageQueryLod = 105, OpImageQueryLevels = 106, OpImageQuerySamples = 107, SCUniformConstant = 0 };
static int texel_read_op(uint32_t op) {   // a read whose result is the texel vector (operand 3 the image or sampled image)
    return op == OpImageSampleImplicitLod || op == OpImageSampleExplicitLod || op == OpImageSampleProjImplicitLod || op == OpImageSampleProjExplicitLod
        || op == OpImageFetch || op == OpImageGather || op == OpImageRead;
}
uint32_t *vka_spv_img_retype(const uint32_t *w, size_t nw, uint32_t base, uint64_t umask, uint64_t smask, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t *cls = NULL, *bind = NULL, *set = NULL, *ty = NULL, *rt = NULL, *ptee = NULL, *si_of = NULL, *limg = NULL; vec_t o = {0};
    // cls[id]: 1 uint / 2 int (bit 4: a retyped variable, else a loaded image; bit 5: a sampled image); ty[id]: components of a float scalar / vector type; rt[id]: an id's
    // result type; si_of[id]: the image type of sampled image type id
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    if ((umask | smask) == 0 || (umask & smask)) { snprintf(err, errn, "no image, or an image both uint and int"); return NULL; }
    if (!(cls = calloc(bound, 4)) || !(bind = calloc(bound, 4)) || !(set = calloc(bound, 4)) || !(ty = calloc(bound, 4)) || !(rt = calloc(bound, 4)) || !(ptee = calloc(bound, 4))
        || !(si_of = calloc(bound, 4)) || !(limg = calloc(bound, 4))) FAIL("out of memory");
    for (uint32_t i = 0; i < bound; i++) bind[i] = set[i] = ~0u;
    enum { MAXIMG = 16 };
    struct { uint32_t f[8]; } img[MAXIMG]; uint32_t img_id[MAXIMG]; int nimg = 0;   // every OpTypeImage: its 8 operand words after the result (sampled type .. format)
    uint32_t t_f32 = 0, t_int[2] = {0}, t_ivec[2][5] = {{0}};
    size_t first_fn = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (op == OpDecorate && len >= 4 && w[i + 1] < bound) { if (w[i + 2] == DecBinding) bind[w[i + 1]] = w[i + 3]; else if (w[i + 2] == DecDescriptorSet) set[w[i + 1]] = w[i + 3]; }
        else if (op == OpTypeFloat && len >= 3 && w[i + 2] == 32 && w[i + 1] < bound) { t_f32 = w[i + 1]; ty[t_f32] = 1; }
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32) t_int[w[i + 3] ? 1 : 0] = w[i + 1];
        else if (op == OpTypeVector && len >= 4 && w[i + 3] >= 2 && w[i + 3] <= 4 && w[i + 1] < bound) {
            if (w[i + 2] == t_f32 && t_f32) ty[w[i + 1]] = w[i + 3];
            for (int c = 0; c < 2; c++) if (w[i + 2] == t_int[c] && t_int[c]) t_ivec[c][w[i + 3]] = w[i + 1];
        }
        else if (op == OpTypeImage && len >= 9 && w[i + 1] < bound) { if (nimg == MAXIMG) FAIL("more than %d image types", MAXIMG); img_id[nimg] = w[i + 1]; memset(img[nimg].f, 0, 32); memcpy(img[nimg].f, w + i + 2, 7 * 4); nimg++; }
        else if (op == OpTypeSampledImage && len >= 3 && w[i + 1] < bound) si_of[w[i + 1]] = w[i + 2];
        else if (op == OpTypePointer && len >= 4 && w[i + 2] == SCUniformConstant && w[i + 1] < bound) ptee[w[i + 1]] = w[i + 3];
        else if (op == OpFunction && first_fn == nw) first_fn = i;
        if ((i >= first_fn || op == OpConstant || op == OpConstantComposite || op == OpConstantNull || op == OpUndef) && len >= 3 && w[i + 1] < bound && w[i + 2] < bound
            && op != OpStore && op != OpImageWrite && op != OpDecorate && op != OpName && op != OpFunction) rt[w[i + 2]] = w[i + 1];
        i += len;
    }
    for (int c = 0; c < 2; c++) t_ivec[c][1] = t_int[c];
    // The variables to retype: set 0, binding base + n of a mask, a pointer to a float, non-arrayed, unknown-format storage image (Sampled 2), a float sampled image (Sampled 1)
    // or a sampled image type of one (a combined image and sampler)
    enum { MAXV = 64 };
    uint32_t vid[MAXV], vimg[MAXV]; int nv = 0; uint64_t found = 0;
    for (size_t i = 5; i < first_fn;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpVariable && len >= 4 && w[i + 3] == SCUniformConstant && w[i + 2] < bound && w[i + 1] < bound) {
            uint32_t id = w[i + 2], b = bind[id];
            if (set[id] == 0 && b >= base && b - base < 64 && ((umask | smask) >> (b - base) & 1)) {
                uint32_t pt = ptee[w[i + 1]]; int comb = 0;
                if (pt && pt < bound && si_of[pt]) { pt = si_of[pt]; comb = 1; }
                int k = 0; while (k < nimg && img_id[k] != pt) k++;
                if (k == nimg) FAIL("binding %u is not an image (or an array of them)", b);
                const uint32_t *f = img[k].f;   // sampled type, dim, depth, arrayed, ms, sampled, format
                int storage = f[5] == 2 && f[6] == 0 && !comb, sampled = f[5] == 1 && f[2] != 1;
                if (f[0] != t_f32 || !(storage || sampled)) FAIL("binding %u is not a float storage image of unknown format or a float texture", b);
                if (nv == MAXV) FAIL("too many images");
                int c = umask >> (b - base) & 1 ? 0 : 1;
                cls[id] = (uint32_t)(c + 1) | 16 | (comb ? 32 : 0); vid[nv] = id; vimg[nv++] = (uint32_t)k;
                found |= 1ull << (b - base);
            }
        }
        i += len;
    }
    if (found != (umask | smask)) FAIL("bindings %#llx are not image or texture variables", (unsigned long long)((umask | smask) & ~found));
    // New ids: the integer scalar / vector types the module lacks, an integer twin of each image type taken (or the existing one), its sampled image type (for a texture),
    // and pointers to them
    uint32_t nb = bound, mk_t[2][5] = {{0}}, need[2] = {0};
    for (int k = 0; k < nv; k++) need[(cls[vid[k]] & 3) - 1] = 1;
    for (int c = 0; c < 2; c++) if (need[c]) for (int n = 1; n <= 4; n++) if (!t_ivec[c][n]) t_ivec[c][n] = mk_t[c][n] = nb++;
    uint32_t twin[MAXIMG][2] = {{0}}, mk_twin[MAXIMG][2] = {{0}}, ptwin[MAXIMG][2] = {{0}}, mk_ptwin[MAXIMG][2] = {{0}};
    uint32_t stwin[MAXIMG][2] = {{0}}, mk_stwin[MAXIMG][2] = {{0}}, pstwin[MAXIMG][2] = {{0}}, mk_pstwin[MAXIMG][2] = {{0}};
    for (int k = 0; k < nv; k++) {
        int c = (cls[vid[k]] & 3) - 1, m = (int)vimg[k], comb = (cls[vid[k]] & 32) != 0;
        if (!twin[m][c]) {
            for (int j = 0; j < nimg; j++) if (img[j].f[0] == t_int[c] && t_int[c] && !memcmp(img[j].f + 1, img[m].f + 1, 6 * 4)) twin[m][c] = img_id[j];
            if (!twin[m][c]) twin[m][c] = mk_twin[m][c] = nb++;
            if (img[m].f[5] == 1) {   // a texture: its sampled image type (OpSampledImage of a separate one makes it too)
                for (uint32_t x = 0; x < bound && !mk_twin[m][c] && !stwin[m][c]; x++) if (si_of[x] == twin[m][c]) stwin[m][c] = x;
                if (!stwin[m][c]) stwin[m][c] = mk_stwin[m][c] = nb++;
            }
        }
        uint32_t (*pt)[2] = comb ? pstwin : ptwin, (*mk)[2] = comb ? mk_pstwin : mk_ptwin, pointee = comb ? stwin[m][c] : twin[m][c];
        if (pt[m][c]) continue;
        for (uint32_t p = 0; p < bound && !pt[m][c]; p++) if (ptee[p] == pointee && pointee < bound) pt[m][c] = p;
        if (!pt[m][c]) pt[m][c] = mk[m][c] = nb++;
    }
    // Pass 2: copy, retyping (the new types and the moved variables go right before the first function)
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == first_fn) {
            for (int c = 0; c < 2; c++) {
                if (mk_t[c][1]) { uint32_t x[4] = {4u << 16 | OpTypeInt, mk_t[c][1], 32, (uint32_t)c}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                for (int n = 2; n <= 4; n++) if (mk_t[c][n]) { uint32_t x[4] = {4u << 16 | OpTypeVector, mk_t[c][n], t_ivec[c][1], (uint32_t)n}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            }
            for (int m = 0; m < nimg; m++) for (int c = 0; c < 2; c++) {
                if (mk_twin[m][c]) { uint32_t x[9] = {9u << 16 | OpTypeImage, mk_twin[m][c], t_ivec[c][1]}; memcpy(x + 3, img[m].f + 1, 6 * 4); if (!put_n(&o, x, 9)) FAIL("out of memory"); }
                if (mk_stwin[m][c]) { uint32_t x[3] = {3u << 16 | OpTypeSampledImage, mk_stwin[m][c], twin[m][c]}; if (!put_n(&o, x, 3)) FAIL("out of memory"); }
                if (mk_ptwin[m][c]) { uint32_t x[4] = {4u << 16 | OpTypePointer, mk_ptwin[m][c], SCUniformConstant, twin[m][c]}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
                if (mk_pstwin[m][c]) { uint32_t x[4] = {4u << 16 | OpTypePointer, mk_pstwin[m][c], SCUniformConstant, stwin[m][c]}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
            }
            for (int k = 0; k < nv; k++) { int c = (cls[vid[k]] & 3) - 1; uint32_t x[4] = {4u << 16 | OpVariable, cls[vid[k]] & 32 ? pstwin[vimg[k]][c] : ptwin[vimg[k]][c], vid[k], SCUniformConstant};
                                           if (!put_n(&o, x, 4)) FAIL("out of memory"); }
        }
        if (op == OpVariable && len >= 4 && w[i + 2] < bound && cls[w[i + 2]] && i < first_fn) { i += len; continue; }   // re-emitted above
        if (op == OpLoad && len >= 4 && w[i + 3] < bound && (cls[w[i + 3]] & 16) && w[i + 2] < bound) {
            uint32_t v = w[i + 3], c = (cls[v] & 3) - 1; int k = 0; while (vid[k] != v) k++;
            cls[w[i + 2]] = (c + 1) | (cls[v] & 32); limg[w[i + 2]] = vimg[k] + 1;
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = cls[v] & 32 ? stwin[vimg[k]][c] : twin[vimg[k]][c];
            i += len; continue;
        }
        if ((op == OpSampledImage || op == OpImage) && len >= 4 && w[i + 3] < bound && cls[w[i + 3]] && w[i + 2] < bound) {   // a texture and a sampler combined, or the image of a combined one
            uint32_t x3 = w[i + 3], c = (cls[x3] & 3) - 1, m = limg[x3] - 1;
            if (!limg[x3] || (op == OpSampledImage) == ((cls[x3] & 32) != 0)) FAIL("opcode %u on a retyped image of the other kind (id %u)", op, x3);
            if (op == OpSampledImage && !stwin[m][c]) FAIL("a storage image combined with a sampler (id %u)", x3);
            cls[w[i + 2]] = (c + 1) | (op == OpSampledImage ? 32 : 0); limg[w[i + 2]] = m + 1;
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = op == OpSampledImage ? stwin[m][c] : twin[m][c];
            i += len; continue;
        }
        if (texel_read_op(op) && len >= 5 && w[i + 3] < bound && cls[w[i + 3]]) {
            uint32_t c = (cls[w[i + 3]] & 3) - 1, ft = w[i + 1], r = w[i + 2], n = ft < bound ? ty[ft] : 0, tmp = nb++;
            if (!n) FAIL("a read of a retyped image into a non-float type %u", ft);
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 1] = t_ivec[c][n]; o.w[o.n - len + 2] = tmp;
            uint32_t x[4] = {4u << 16 | OpBitcast, ft, r, tmp}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            i += len; continue;
        }
        if (op == OpImageWrite && len >= 4 && w[i + 1] < bound && cls[w[i + 1]]) {
            uint32_t c = (cls[w[i + 1]] & 3) - 1, tx = w[i + 3], ft = tx < bound ? rt[tx] : 0, n = ft && ft < bound ? ty[ft] : 0, tmp = nb++;
            if (!n) FAIL("a write of a non-float texel (id %u) into a retyped image", tx);
            uint32_t x[4] = {4u << 16 | OpBitcast, t_ivec[c][n], tmp, tx}; if (!put_n(&o, x, 4)) FAIL("out of memory");
            if (!put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 3] = tmp;
            i += len; continue;
        }
        int query = op == OpImageQuerySize || op == OpImageQuerySizeLod || op == OpImageQueryLevels || op == OpImageQuerySamples || op == OpImageQueryLod;   // (the image operand only: their results are integers, or the LOD)
        if (!query && op != OpName && op != OpMemberName && op != OpEntryPoint && op != OpDecorate && op != OpMemberDecorate && op != OpDecorateId && op != OpDecorateString
            && op != OpMemberDecorateString && i >= first_fn)
            for (uint32_t k = 1; k < len; k++) if (!(op == OpExtInst && k == 4) && w[i + k] < bound && cls[w[i + k]]) FAIL("opcode %u uses a retyped image (id %u)", op, w[i + k]);
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(cls); free(bind); free(set); free(ty); free(rt); free(ptee); free(si_of); free(limg);
    *out_nw = o.n; return o.w;
fail:
    free(cls); free(bind); free(set); free(ty); free(rt); free(ptee); free(si_of); free(limg); free(o.w);
    return NULL;
#undef FAIL
}

// vka_spv_instance: an instanced variant of a vertex or pixel shader (vka_draw.c's instanced runs, DM_VK_INSTANCE). Draws that repeat one mesh with only one uniform
// block's offset changed become one instanced draw: every read of the block at `binding` (the translator's vec4 data[4096] constant buffer) goes to data[i + d],
// d (vec4 units) a uint vertex input at location `loc`, fed per instance by the replay, and passed on as a flat uint output at the same location; in the pixel shader a
// flat uint input at `loc`. Checked against a Python reference built on SPIRV-Tools (for Donkey Kong Bananza's 14 most used
// pairs both give the same module byte for byte once reassembled, and spirv-val accepts it), made at pipeline time. Where a read of the block could not be moved (a chain with one index, a load of the whole
// block, the block handed to a function) this refuses the shader instead
enum { OpTypeVoid = 19, OpTypeForwardPointerX = 39, OpFunctionCall = 57, OpIAdd = 128, DecFlat = 14, BIInstanceIndex = 43 };
static int no_result(uint32_t op) {   // function-body instructions without a result type (the rest carry [type, result] in words 1-2)
    return op == OpStore || op == OpBranch || op == OpBranchConditional || op == OpSwitch || op == OpReturn || op == OpReturnValue || op == OpKill || op == OpUnreachable
        || op == OpSelectionMerge || op == OpLoopMerge || op == OpLabel || op == OpCopyMemory || op == OpCopyMemorySized || op == OpImageWrite || op == OpAtomicStore
        || op == OpTerminateInvocation || op == OpFunctionEnd || op == 224 || op == 225 || op == 8 || op == 317 || op == 5380 || op == 218 || op == 219;
}
uint32_t *vka_spv_instance(const uint32_t *w, size_t nw, uint32_t binding, uint32_t loc, size_t *out_nw, char *err, size_t errn) {
#undef FAIL
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t *type_of = NULL; vec_t o = {0};
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    if (!(type_of = calloc(bound, 4))) { snprintf(err, errn, "out of memory"); return NULL; }
    // Pass 1: the stage and entry point, the block's variable, the int types, the places the additions go, the result type of every value an index can be
    int model = -1; uint32_t entry = 0, var = 0, t_u = 0, t_s = 0;
    size_t first_type = 0, first_dec = 0, first_fn = 0, last_gvar = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (op == OpEntryPoint && model < 0 && len >= 3) { model = (int)w[i + 1]; entry = w[i + 2]; }
        else if (op == OpDecorate && len >= 4 && w[i + 2] == DecBinding && w[i + 3] == binding) var = w[i + 1];
        else if (op == OpDecorate && len >= 4 && w[i + 2] == DecLocation && w[i + 3] == loc) FAIL("location %u is taken", loc);
        else if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && w[i + 3] == BIInstanceIndex) FAIL("the shader reads its instance index");
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32) { if (w[i + 3] && !t_s) t_s = w[i + 1]; else if (!w[i + 3] && !t_u) t_u = w[i + 1]; }
        if (op == OpDecorate && !first_dec) first_dec = i;
        if (op >= OpTypeVoid && op < OpTypeForwardPointerX && !first_type) first_type = i;
        if (op == OpFunction && !first_fn) first_fn = i;
        if (op == OpVariable && !first_fn) last_gvar = i;
        if ((op == OpConstant || op == OpSpecConstant) && len >= 3 && w[i + 2] < bound) type_of[w[i + 2]] = w[i + 1];
        else if (first_fn && op != OpFunction && !no_result(op) && len >= 3 && w[i + 2] < bound) type_of[w[i + 2]] = w[i + 1];
        i += len;
    }
    if (model != 0 && model != 4) FAIL("only vertex and pixel shaders (execution model %d)", model);
    if (!var) FAIL("no variable at binding %u", binding);
    if (!first_type || !first_dec || !first_fn || !last_gvar) FAIL("no types, decorations, functions or global variables");
    // New ids in the tool's order: uint (when missing), the Input pointer, the input; for a vertex shader the Output pointer and the output
    uint32_t nid = bound, u_new = 0;
    if (!t_u) t_u = u_new = nid++;
    uint32_t p_in = nid++, v_in = nid++, p_out = 0, v_out = 0;
    if (model == 0) { p_out = nid++; v_out = nid++; }
    // Pass 2: the module with the additions; per function the input loaded once (after the entry block's variables) and every chain into the block moved by it
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    int in_fn = 0, need_load = 0; uint32_t fn = 0, ld = 0, ldi = 0, moved = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (i == first_dec) {
            uint32_t d[] = {4u << 16 | OpDecorate, v_in, DecLocation, loc, 3u << 16 | OpDecorate, v_in, DecFlat};
            if (model == 0) { uint32_t dv[] = {4u << 16 | OpDecorate, v_in, DecLocation, loc, 4u << 16 | OpDecorate, v_out, DecLocation, loc, 3u << 16 | OpDecorate, v_out, DecFlat};
                              if (!put_n(&o, dv, 11)) FAIL("out of memory"); }
            else if (!put_n(&o, d, 7)) FAIL("out of memory");
        }
        if (op == OpFunction) { in_fn = 1; fn = w[i + 2]; need_load = 0; if (!put_n(&o, w + i, len)) FAIL("out of memory"); i += len; continue; }
        if (op == OpLabel && in_fn && !need_load && !ld) { need_load = 1; if (!put_n(&o, w + i, len)) FAIL("out of memory"); i += len; continue; }
        if (in_fn && need_load == 1 && op != OpVariable) {   // the entry block's loads, after its variables
            ld = nid++; ldi = t_s ? nid++ : 0;
            uint32_t l[] = {4u << 16 | OpLoad, t_u, ld, v_in}; if (!put_n(&o, l, 4)) FAIL("out of memory");
            if (ldi) { uint32_t b[] = {4u << 16 | OpBitcast, t_s, ldi, ld}; if (!put_n(&o, b, 4)) FAIL("out of memory"); }
            if (v_out && fn == entry) { uint32_t s[] = {3u << 16 | OpStore, v_out, ld}; if (!put_n(&o, s, 3)) FAIL("out of memory"); }
            need_load = 2;
        }
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] == var) {
            if (len < 6) FAIL("a chain into the block with one index");
            uint32_t idx = w[i + 5], it = idx < bound ? type_of[idx] : 0, add = nid++;
            if (it != t_u && !(it == t_s && t_s)) FAIL("an index of a type other than a 32-bit int");
            uint32_t a[] = {5u << 16 | OpIAdd, it, add, idx, it == t_u ? ld : ldi}; if (!put_n(&o, a, 5)) FAIL("out of memory");
            size_t at = o.n; if (!put_n(&o, w + i, len)) FAIL("out of memory");
            o.w[at + 5] = add; moved++; i += len; continue;
        }
        if ((op == OpLoad && len >= 4 && w[i + 3] == var) || (op == OpStore && len >= 3 && w[i + 1] == var) || (op == OpCopyObject && len >= 4 && w[i + 3] == var)
            || ((op == OpPtrAccessChain || op == OpInBoundsPtrAccessChain) && len >= 4 && w[i + 3] == var)) FAIL("the block used other than through chains");
        if (op == OpFunctionCall) for (uint32_t k = 4; k < len; k++) if (w[i + k] == var) FAIL("the block handed to a function");
        if (op == OpFunctionEnd) { in_fn = 0; ld = ldi = 0; }
        if (op == OpEntryPoint) {   // the interface gets the new variables
            size_t at = o.n; if (!put_n(&o, w + i, len) || !put(&o, v_in) || (v_out && !put(&o, v_out))) FAIL("out of memory");
            o.w[at] = (len + 1 + (v_out != 0)) << 16 | OpEntryPoint; i += len; continue;
        }
        if (!put_n(&o, w + i, len)) FAIL("out of memory");
        if (i == first_type) {
            if (u_new) { uint32_t t[] = {4u << 16 | OpTypeInt, u_new, 32, 0}; if (!put_n(&o, t, 4)) FAIL("out of memory"); }
            uint32_t p[] = {4u << 16 | OpTypePointer, p_in, SCInput, t_u}; if (!put_n(&o, p, 4)) FAIL("out of memory");
            if (p_out) { uint32_t q[] = {4u << 16 | OpTypePointer, p_out, SCOutput, t_u}; if (!put_n(&o, q, 4)) FAIL("out of memory"); }
        }
        if (i == last_gvar) {
            uint32_t v[] = {4u << 16 | OpVariable, p_in, v_in, SCInput}; if (!put_n(&o, v, 4)) FAIL("out of memory");
            if (v_out) { uint32_t x[] = {4u << 16 | OpVariable, p_out, v_out, SCOutput}; if (!put_n(&o, x, 4)) FAIL("out of memory"); }
        }
        i += len;
    }
    if (!moved) FAIL("no reads of the block");
    o.w[3] = nid;
    free(type_of); *out_nw = o.n; return o.w;
fail:
    free(type_of); free(o.w); return NULL;
#undef FAIL
}

// vka_spv_gs_link: the pixel shader's inputs a geometry shader does not write. A passthrough geometry shader (SPH word 0 bit 24) hands the rasterizer its input primitive
// with every vertex attribute as the vertex shader wrote it; the device has no SPV_NV_geometry_shader_passthrough, so the translator emits the vertices itself
// (EmitterContext gs_passthrough false) and copies the attributes the next stage reads, which it learns only from a linked pixel shader (AttributeUsage.PassthroughAttributes,
// set by TranslatorContext.SetNextStage). The library translates each shader alone, so those copies are missing: DKB's terrain culling geometry shader 5d537f7630ec3671
// writes only gl_Position while the ground's pixel shader 7f7781d3621f0ce6 reads location 19. Turnip links that (the input reads undefined values); Qualcomm's Adreno
// driver (build 718a07726a) refuses the whole pipeline with VK_ERROR_UNKNOWN (-13), so the breakable ground was never drawn. Here, at pipeline time, where the three modules
// are known: each scalar or vector pixel input (32-bit float, int or uint) at a location the geometry shader has no output for gets an output, written before every
// OpEmitVertex from the vertex shader's output at that location for the vertex being emitted (the gl_in index of that vertex's position read, as the translator writes it
// right before; else vertex 0), or a null value when the vertex shader does not write that location either (undefined on the hardware too). *copied / *nulled: the locations.
// NULL with err empty: nothing to add
enum { OpTypeArrayL = 28, OpConstantNullL = 46, OpEmitVertexL = 218, OpEmitStreamVertexL = 220, OpMemberDecorateL = 72, BIPositionL = 0, DecComponentL = 2 };
typedef struct { const uint32_t *w; size_t n; uint32_t bound, *op, *a1, *a2, *a3; } spvmod_t;   // per id declared before the first function: its opcode and operands (smod_open)
static int smod_open(spvmod_t *m, const uint32_t *w, size_t n) {
    memset(m, 0, sizeof *m); m->w = w; m->n = n;
    if (n < 5 || w[0] != 0x07230203) return 0;
    m->bound = w[3];
    if (!(m->op = calloc(m->bound, 4)) || !(m->a1 = calloc(m->bound, 4)) || !(m->a2 = calloc(m->bound, 4)) || !(m->a3 = calloc(m->bound, 4))) return 0;
    for (size_t i = 5; i < n;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > n) return 0;
        if (op == OpFunction) break;
        // a type: its operands after the result; a variable or constant: its type, then the operands after the result (storage class; value)
        uint32_t r = 0, a[3] = {0};
        if (op == OpTypeFloat || op == OpTypeInt || op == OpTypeVector || op == OpTypePointer || op == OpTypeArrayL || op == OpTypeStruct) {
            r = w[i + 1]; for (int k = 0; k < 3; k++) a[k] = 2u + k < len ? w[i + 2 + k] : 0; }
        else if ((op == OpVariable || op == OpConstant) && len >= 4) { r = w[i + 2]; a[0] = w[i + 1]; a[1] = w[i + 3]; a[2] = len > 4 ? w[i + 4] : 0; }
        if (r && r < m->bound) { m->op[r] = op; m->a1[r] = a[0]; m->a2[r] = a[1]; m->a3[r] = a[2]; }
        i += len;
    }
    return 1;
}
static void smod_close(spvmod_t *m) { free(m->op); free(m->a1); free(m->a2); free(m->a3); }
// A type's signature: kind (1 float, 2 int, 3 uint, all 32-bit) << 4 | components; 0 = not a 32-bit scalar or vector
static uint32_t smod_sig(const spvmod_t *m, uint32_t t) {
    if (t >= m->bound) return 0;
    uint32_t n = 1;
    if (m->op[t] == OpTypeVector) { n = m->a2[t]; t = m->a1[t]; if (t >= m->bound || n < 2 || n > 4) return 0; }
    if (m->op[t] == OpTypeFloat && m->a1[t] == 32) return 1u << 4 | n;
    if (m->op[t] == OpTypeInt && m->a1[t] == 32) return (m->a2[t] ? 2u : 3u) << 4 | n;
    return 0;
}
// The user Input or Output variables (sc) by Location: sig[loc] their type's signature (0 none, 0xff a location whose variable has another type or a Component)
static void smod_io(const spvmod_t *m, uint32_t sc, uint8_t sig[32]) {
    memset(sig, 0, 32);
    uint8_t *comp = calloc(m->bound, 1); uint32_t *loc = malloc(m->bound * 4); if (!comp || !loc) { free(comp); free(loc); return; }
    for (uint32_t i = 0; i < m->bound; i++) loc[i] = ~0u;
    for (size_t i = 5; i < m->n;) {
        uint32_t op = m->w[i] & 0xffff, len = m->w[i] >> 16;
        if (op == OpFunction) break;
        if (op == OpDecorate && len >= 4 && m->w[i + 1] < m->bound) { if (m->w[i + 2] == DecLocation) loc[m->w[i + 1]] = m->w[i + 3]; else if (m->w[i + 2] == DecComponentL) comp[m->w[i + 1]] = 1; }
        i += len;
    }
    for (uint32_t v = 0; v < m->bound; v++) {
        if (m->op[v] != OpVariable || m->a2[v] != sc || loc[v] >= 32) continue;
        uint32_t pt = m->a1[v], s = pt < m->bound && m->op[pt] == OpTypePointer ? smod_sig(m, m->a2[pt]) : 0;
        sig[loc[v]] = comp[v] || !s ? 0xff : (uint8_t)s;
    }
    free(comp); free(loc);
}
uint32_t *vka_spv_gs_link(const uint32_t *gw, size_t gn, const uint32_t *vw, size_t vn, const uint32_t *fw, size_t fn, uint32_t *copied, uint32_t *nulled, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    spvmod_t G, Vm, F; vec_t o = {0}, decl = {0}, annot = {0}; uint8_t *isconst = NULL;   // isconst: 2 a Position block, then 1 an integer constant
    *copied = *nulled = 0; err[0] = 0;
    int okg = smod_open(&G, gw, gn), okv = smod_open(&Vm, vw, vn), okf = smod_open(&F, fw, fn);
    if (!okg || !okv || !okf) FAIL("not SPIR-V (%s)", !okg ? "geometry" : !okv ? "vertex" : "pixel");
    uint8_t fin[32], vout[32], gout[32]; smod_io(&F, SCInput, fin); smod_io(&Vm, SCOutput, vout); smod_io(&G, SCOutput, gout);
    uint32_t need = 0;
    for (int l = 0; l < 32; l++) if (fin[l] && fin[l] != 0xff && !gout[l]) need |= 1u << l;
    if (!need) goto none;
    // gl_in: the Input array of a block whose member 0 is BuiltIn Position; its length; constant ids (indexes taken from its access chains)
    uint32_t glin = 0, nvert = 0, ep_at = 0, first_fn = 0, first_annot = 0;
    if (!(isconst = calloc(G.bound, 1))) FAIL("out of memory");   // first: the blocks with a Position member 0 (gl_PerVertex in and out), then the integer constants
    for (size_t i = 5; i < gn;) {
        uint32_t op = gw[i] & 0xffff, len = gw[i] >> 16;
        if (op == OpFunction) { first_fn = (uint32_t)i; break; }
        if (op == OpEntryPoint) ep_at = (uint32_t)i;
        if (is_annot(op) && !first_annot) first_annot = (uint32_t)i;
        if (op == OpMemberDecorateL && len >= 5 && gw[i + 2] == 0 && gw[i + 3] == DecBuiltIn && gw[i + 4] == BIPositionL && gw[i + 1] < G.bound) isconst[gw[i + 1]] = 2;
        i += len;
    }
    if (!first_fn || !ep_at || !first_annot) FAIL("no function, entry point or decoration");
    for (uint32_t v = 0; v < G.bound; v++) {
        if (G.op[v] != OpVariable || G.a2[v] != SCInput) continue;
        uint32_t pt = G.a1[v], at = pt < G.bound ? G.a2[pt] : 0;
        if (at < G.bound && G.op[at] == OpTypeArrayL && G.a1[at] < G.bound && isconst[G.a1[at]] == 2 && G.a2[at] < G.bound && G.op[G.a2[at]] == OpConstant) { glin = v; nvert = G.a2[G.a2[at]]; }
    }
    if (!glin || !nvert || nvert > 6) FAIL("no gl_in array");
    for (uint32_t v = 0; v < G.bound; v++) isconst[v] = G.op[v] == OpConstant && G.a1[v] < G.bound && G.op[G.a1[v]] == OpTypeInt;
    // Types: reused when the module has them (a second declaration of a scalar, vector or pointer type is invalid), else declared before the first function
    uint32_t nb = G.bound;
    #define FIND(cond) ({ uint32_t _r = 0; for (uint32_t _t = 1; _t < G.bound && !_r; _t++) if (cond) _r = _t; _r; })
    uint32_t sc_t[4] = {0}, vec_t_[4][5] = {{0}};
    uint32_t mkp_sc[64], mkp_pt[64], mkp_id[64]; int nmkp = 0;   // pointer types made here
    uint32_t outv[32] = {0}, inv[32] = {0}, pin[32] = {0}, nul[32] = {0}, ty[32] = {0};
    for (int l = 0; l < 32; l++) if (need >> l & 1) {
        uint32_t s = fin[l], k = s >> 4, n = s & 15;
        if (!sc_t[k]) {
            sc_t[k] = k == 1 ? FIND(G.op[_t] == OpTypeFloat && G.a1[_t] == 32) : FIND(G.op[_t] == OpTypeInt && G.a1[_t] == 32 && G.a2[_t] == (k == 2));
            if (!sc_t[k]) { sc_t[k] = nb++; uint32_t x[4] = {(k == 1 ? 3u : 4u) << 16 | (k == 1 ? OpTypeFloat : OpTypeInt), sc_t[k], 32, k == 2}; if (!put_n(&decl, x, k == 1 ? 3 : 4)) FAIL("out of memory"); }
        }
        uint32_t t = sc_t[k];
        if (n > 1) {
            if (!vec_t_[k][n]) { vec_t_[k][n] = FIND(G.op[_t] == OpTypeVector && G.a1[_t] == sc_t[k] && G.a2[_t] == n);
                                 if (!vec_t_[k][n]) { vec_t_[k][n] = nb++; uint32_t x[4] = {4u << 16 | OpTypeVector, vec_t_[k][n], sc_t[k], n}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); } }
            t = vec_t_[k][n];
        }
        ty[l] = t;
        for (int pass = 0; pass < 2; pass++) {   // the Output pointer, then (a copy) the Input pointer to the same type
            uint32_t sc = pass ? SCInput : SCOutput;
            if (pass && vout[l] != s) break;
            uint32_t p = FIND(G.op[_t] == OpTypePointer && G.a1[_t] == sc && G.a2[_t] == t);
            for (int q = 0; q < nmkp && !p; q++) if (mkp_sc[q] == sc && mkp_pt[q] == t) p = mkp_id[q];
            if (!p) { if (nmkp == 64) FAIL("too many types"); p = nb++; mkp_sc[nmkp] = sc; mkp_pt[nmkp] = t; mkp_id[nmkp++] = p; uint32_t x[4] = {4u << 16 | OpTypePointer, p, sc, t}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
            if (!pass) { outv[l] = nb++; uint32_t x[4] = {4u << 16 | OpVariable, p, outv[l], SCOutput}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
            else pin[l] = p;
        }
        uint32_t d[4] = {4u << 16 | OpDecorate, outv[l], DecLocation, (uint32_t)l}; if (!put_n(&annot, d, 4)) FAIL("out of memory");
        if (pin[l]) {   // uint length, the array type, its Input pointer, the variable
            uint32_t u = FIND(G.op[_t] == OpTypeInt && G.a1[_t] == 32 && G.a2[_t] == 0);
            if (!u) { if (!sc_t[3]) { sc_t[3] = nb++; uint32_t x[4] = {4u << 16 | OpTypeInt, sc_t[3], 32, 0}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); } u = sc_t[3]; }
            uint32_t len_c = nb++, arr = nb++, parr = nb++; inv[l] = nb++;
            uint32_t x[] = {4u << 16 | OpConstant, u, len_c, nvert, 4u << 16 | OpTypeArrayL, arr, t, len_c, 4u << 16 | OpTypePointer, parr, SCInput, arr, 4u << 16 | OpVariable, parr, inv[l], SCInput};
            if (!put_n(&decl, x, sizeof x / 4)) FAIL("out of memory");
            uint32_t y[4] = {4u << 16 | OpDecorate, inv[l], DecLocation, (uint32_t)l}; if (!put_n(&annot, y, 4)) FAIL("out of memory");
            *copied |= 1u << l;
        } else { nul[l] = nb++; uint32_t x[3] = {3u << 16 | OpConstantNullL, t, nul[l]}; if (!put_n(&decl, x, 3)) FAIL("out of memory"); *nulled |= 1u << l; }
    }
    #undef FIND
    uint32_t zero = 0;   // vertex 0 when no gl_in read names the vertex: a uint constant
    { uint32_t u = sc_t[3]; if (!u) for (uint32_t t = 1; t < G.bound && !u; t++) if (G.op[t] == OpTypeInt && G.a1[t] == 32 && G.a2[t] == 0) u = t;
      if (!u) { u = sc_t[3] = nb++; uint32_t x[4] = {4u << 16 | OpTypeInt, u, 32, 0}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
      zero = nb++; uint32_t x[4] = {4u << 16 | OpConstant, u, zero, 0}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
    // Copy: annotations before the first one, declarations before the first function, the entry point's interface grown, the copies before each vertex emitted
    if (!put_n(&o, gw, 5)) FAIL("out of memory");
    uint32_t vtx = zero;
    for (size_t i = 5; i < gn;) {
        uint32_t op = gw[i] & 0xffff, len = gw[i] >> 16; const uint32_t *in = gw + i;
        if (i == first_annot && !put_n(&o, annot.w, annot.n)) FAIL("out of memory");
        if (i == first_fn && !put_n(&o, decl.w, decl.n)) FAIL("out of memory");
        if (i == ep_at) {
            size_t at = o.n; if (!put_n(&o, in, len)) FAIL("out of memory");
            for (int l = 0; l < 32; l++) { if (outv[l] && !put(&o, outv[l])) FAIL("out of memory"); if (inv[l] && !put(&o, inv[l])) FAIL("out of memory"); }
            o.w[at] = (uint32_t)(o.n - at) << 16 | OpEntryPoint; i += len; continue;
        }
        if (op == OpFunction) vtx = zero;
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 5 && gw[i + 3] == glin && gw[i + 4] < G.bound && isconst[gw[i + 4]]) vtx = gw[i + 4];
        if (op == OpEmitVertexL || op == OpEmitStreamVertexL)
            for (int l = 0; l < 32; l++) {
                if (!outv[l]) continue;
                uint32_t val = nul[l];
                if (inv[l]) { uint32_t p = nb++; val = nb++; uint32_t x[] = {5u << 16 | OpAccessChain, pin[l], p, inv[l], vtx, 4u << 16 | OpLoad, ty[l], val, p}; if (!put_n(&o, x, 9)) FAIL("out of memory"); }
                uint32_t s[3] = {3u << 16 | OpStore, outv[l], val}; if (!put_n(&o, s, 3)) FAIL("out of memory");
            }
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    smod_close(&G); smod_close(&Vm); smod_close(&F); free(decl.w); free(annot.w); free(isconst);
    *out_nw = o.n; return o.w;
none:
fail:
    smod_close(&G); smod_close(&Vm); smod_close(&F); free(decl.w); free(annot.w); free(isconst); free(o.w);
    *copied = *nulled = 0;
    return NULL;
#undef FAIL
}

// vka_spv_gs_fill: a geometry shader that may end without emitting anything is made to emit one degenerate primitive instead (its vertices all at (0, 0, 0, -1), outside
// the clip volume), so every input primitive has the same output count. Adreno renders in tiles: a binning pass runs the vertex and geometry stages to sort the primitives
// into screen tiles, and the rendering pass runs them again. A geometry shader that decides by a float test whether to emit (Donkey Kong Bananza's terrain culling
// shader 5d537f7630ec3671 emits only front-facing, on-screen triangles that cover a pixel) can decide differently in the two passes for a triangle on the edge; with the
// camera inside the ground there are many, and Qualcomm's driver then draws stray triangles and stops the GPU for good (kgsl "possible gpu syncpoint deadlock", a fence never
// reached). The same shader emitting every triangle, or deciding by an exact test, does not; with a degenerate primitive in place of none it does not either (2026-11-08,
// Odin 2 Portal, Adreno 740). Taken: one Geometry entry point, a strip or point output whose OutputVertices holds one primitive, every OpEmitVertex / OpEndPrimitive in the
// entry function (no streams), gl_Position as member 0 of an Output block or a BuiltIn Position Output variable, a vec4 of 32-bit floats. A Private flag cleared at the
// start of the entry function and set after each OpEmitVertex; before each OpReturn of the entry function, when it is still clear, the degenerate primitive is emitted
// (the other outputs as they are: the primitive covers nothing). NULL with err empty: nothing to do (not such a shader); with err: not rewritten
uint32_t *vka_spv_gs_fill(const uint32_t *w, size_t nw, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    enum { ModeOutputVertices = 26, ModeOutputPoints = 27, ModeOutputLineStrip = 28, ModeOutputTriangleStrip = 29, ExecGeometry = 3,
           OpEndPrimitiveF = 219, OpEndStreamPrimitiveF = 221, OpLineF = 8, OpNoLineF = 317 };
    spvmod_t G; vec_t o = {0}, decl = {0}; uint8_t *posblk = NULL;
    err[0] = 0;
    if (!smod_open(&G, w, nw)) FAIL("not SPIR-V");
    uint32_t ep = 0, ep_at = 0, neps = 0, nv = 0, maxv = 0, first_fn = 0, t_bool = 0, posvar_direct = 0;
    if (!(posblk = calloc(G.bound, 1))) FAIL("out of memory");   // 1: a struct whose member 0 is BuiltIn Position; 2: a variable decorated BuiltIn Position
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpFunction) { first_fn = (uint32_t)i; break; }
        if (op == OpEntryPoint && len >= 3) { neps++; if (w[i + 1] == ExecGeometry) { ep = w[i + 2]; ep_at = (uint32_t)i; } }
        if (op == OpExecutionMode && len >= 3 && w[i + 1] == ep) {
            uint32_t m = w[i + 2];
            if (m == ModeOutputVertices && len >= 4) maxv = w[i + 3];
            else if (m == ModeOutputPoints) nv = 1; else if (m == ModeOutputLineStrip) nv = 2; else if (m == ModeOutputTriangleStrip) nv = 3;
        }
        if (op == OpMemberDecorateL && len >= 5 && w[i + 2] == 0 && w[i + 3] == DecBuiltIn && w[i + 4] == BIPositionL && w[i + 1] < G.bound) posblk[w[i + 1]] = 1;
        if (op == OpDecorate && len >= 4 && w[i + 2] == DecBuiltIn && w[i + 3] == BIPositionL && w[i + 1] < G.bound) posblk[w[i + 1]] = 2;
        if (op == OpTypeBool && len >= 2) t_bool = w[i + 1];
        i += len;
    }
    if (!ep || neps != 1 || !nv || maxv < nv || !first_fn) goto none;
    // The emits: all in the entry function, none to a stream
    uint32_t fn = 0, nemit = 0;
    for (size_t i = first_fn; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction length");
        if (op == OpFunction && len >= 3) fn = w[i + 2];
        if (op == OpEmitStreamVertexL || op == OpEndStreamPrimitiveF) goto none;
        if (op == OpEmitVertexL || op == OpEndPrimitiveF) { if (fn != ep) goto none; nemit += op == OpEmitVertexL; }
        i += len;
    }
    if (!nemit) goto none;
    // gl_Position: an Output variable of a block with member 0 Position (a chain to member 0), or one decorated Position itself
    uint32_t posvar = 0, v4 = 0;
    for (uint32_t v = 1; v < G.bound && !posvar; v++) {
        if (G.op[v] != OpVariable || G.a2[v] != SCOutput || G.a1[v] >= G.bound) continue;
        uint32_t t = G.a2[G.a1[v]];
        if (t < G.bound && G.op[t] == OpTypeStruct && posblk[t] == 1) { posvar = v; v4 = G.a1[t]; }
        else if (posblk[v] == 2) { posvar = v; posvar_direct = 1; v4 = t; }
    }
    if (!posvar || v4 >= G.bound || G.op[v4] != OpTypeVector || G.a2[v4] != 4) goto none;
    uint32_t t_f = G.a1[v4];
    if (t_f >= G.bound || G.op[t_f] != OpTypeFloat || G.a1[t_f] != 32) goto none;
    // Declarations (types reused when the module has them: a second scalar, vector or pointer type of the same kind is invalid), before the first function
    uint32_t nb = G.bound;
    #define FIND(cond) ({ uint32_t _r = 0; for (uint32_t _t = 1; _t < G.bound && !_r; _t++) if (cond) _r = _t; _r; })
    uint32_t t_u = FIND(G.op[_t] == OpTypeInt && G.a1[_t] == 32 && G.a2[_t] == 0);
    if (!t_u) { t_u = nb++; uint32_t x[4] = {4u << 16 | OpTypeInt, t_u, 32, 0}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
    if (!t_bool) { t_bool = nb++; uint32_t x[2] = {2u << 16 | OpTypeBool, t_bool}; if (!put_n(&decl, x, 2)) FAIL("out of memory"); }
    uint32_t p_priv = FIND(G.op[_t] == OpTypePointer && G.a1[_t] == SCPrivate && G.a2[_t] == t_u);
    if (!p_priv) { p_priv = nb++; uint32_t x[4] = {4u << 16 | OpTypePointer, p_priv, SCPrivate, t_u}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); }
    uint32_t p_out = 0;
    if (!posvar_direct) { p_out = FIND(G.op[_t] == OpTypePointer && G.a1[_t] == SCOutput && G.a2[_t] == v4);
                          if (!p_out) { p_out = nb++; uint32_t x[4] = {4u << 16 | OpTypePointer, p_out, SCOutput, v4}; if (!put_n(&decl, x, 4)) FAIL("out of memory"); } }
    #undef FIND
    uint32_t u0 = nb++, u1 = nb++, f0 = nb++, fm1 = nb++, dead = nb++, flag = nb++;
    { uint32_t x[] = {4u << 16 | OpConstant, t_u, u0, 0, 4u << 16 | OpConstant, t_u, u1, 1, 4u << 16 | OpConstant, t_f, f0, 0, 4u << 16 | OpConstant, t_f, fm1, 0xbf800000u,
                      7u << 16 | OpConstantComposite, v4, dead, f0, f0, f0, fm1, 4u << 16 | OpVariable, p_priv, flag, SCPrivate};
      if (!put_n(&decl, x, sizeof x / 4)) FAIL("out of memory"); }
    // Copy: the flag in the entry point's interface from SPIR-V 1.4 (every global there), the declarations before the first function, the entry function rewritten
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    int in_ep = 0, cleared = 0, nret = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == first_fn && !put_n(&o, decl.w, decl.n)) FAIL("out of memory");
        if (i == ep_at && w[1] >= 0x10400) {
            size_t at = o.n; if (!put_n(&o, in, len) || !put(&o, flag)) FAIL("out of memory");
            o.w[at] = (uint32_t)(o.n - at) << 16 | OpEntryPoint; i += len; continue;
        }
        if (op == OpFunction && len >= 3) { in_ep = w[i + 2] == ep; cleared = 0; }
        if (in_ep && !cleared && op != OpFunction && op != OpFunctionParameter && op != OpLabel && op != OpVariable && op != OpLineF && op != OpNoLineF) {
            uint32_t x[3] = {3u << 16 | OpStore, flag, u0}; if (!put_n(&o, x, 3)) FAIL("out of memory"); cleared = 1;
        }
        if (in_ep && op == OpReturn) {
            uint32_t ld = nb++, z = nb++, fill = nb++, merge = nb++;
            uint32_t x[] = {4u << 16 | OpLoad, t_u, ld, flag, 5u << 16 | OpIEqual, t_bool, z, ld, u0, 3u << 16 | OpSelectionMerge, merge, 0,
                            4u << 16 | OpBranchConditional, z, fill, merge, 2u << 16 | OpLabel, fill};
            if (!put_n(&o, x, sizeof x / 4)) FAIL("out of memory");
            for (uint32_t k = 0; k < nv; k++) {
                uint32_t dst = posvar;
                if (!posvar_direct) { dst = nb++; uint32_t c[5] = {5u << 16 | OpAccessChain, p_out, dst, posvar, u0}; if (!put_n(&o, c, 5)) FAIL("out of memory"); }
                uint32_t st[4] = {3u << 16 | OpStore, dst, dead, 1u << 16 | OpEmitVertexL}; if (!put_n(&o, st, 4)) FAIL("out of memory");
            }
            uint32_t y[] = {1u << 16 | OpEndPrimitiveF, 2u << 16 | OpBranch, merge, 2u << 16 | OpLabel, merge};
            if (!put_n(&o, y, sizeof y / 4)) FAIL("out of memory");
            nret++;
        }
        if (!put_n(&o, in, len)) FAIL("out of memory");
        if (in_ep && op == OpEmitVertexL) { uint32_t x[3] = {3u << 16 | OpStore, flag, u1}; if (!put_n(&o, x, 3)) FAIL("out of memory"); }
        i += len;
    }
    if (!nret) FAIL("no OpReturn in the entry function");
    o.w[3] = nb;
    smod_close(&G); free(decl.w); free(posblk);
    *out_nw = o.n; return o.w;
none:
fail:
    smod_close(&G); free(decl.w); free(posblk); free(o.w);
    return NULL;
#undef FAIL
}

// A pixel shader's colour outputs by location: the components it can write (bit c of comp[loc], loc < 8), for the colour write mask (vka_draw.c). A whole-variable store
// writes all of the variable's components, a chain with a constant index its component, any other use of the variable (a chain with a variable index, a copy, a call) all
// of them; a component the variable does not have (a vec3 output at an RGBA target) is never written. 0 = done; -1 when the module is not read (outputs split by Component
// decorations, not SPIR-V): the caller then masks nothing more than before
int vka_spv_fout_comps(const uint32_t *w, size_t nw, uint8_t comp[8]) {
    enum { DecComponent = 2 };
    memset(comp, 0, 8);
    if (nw < 5 || w[0] != 0x07230203) return -1;
    uint32_t bound = w[3];
    uint32_t *loc = calloc(bound, 4), *ty = calloc(bound, 4), *ptee = calloc(bound, 4), *cval = calloc(bound, 4); uint8_t *isc = calloc(bound, 1), *var = calloc(bound, 1);
    int rc = -1;
    if (!loc || !ty || !ptee || !cval || !isc || !var) goto out;
    for (uint32_t i = 0; i < bound; i++) loc[i] = ~0u;
    uint32_t t_f32 = 0, ncomp_of[8] = {0}, var_of[8] = {0};
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) goto out;
        if (op == OpDecorate && len >= 4 && w[i + 1] < bound) { if (w[i + 2] == DecLocation) loc[w[i + 1]] = w[i + 3]; else if (w[i + 2] == DecComponent) goto out; }
        else if (op == OpTypeFloat && len >= 3 && w[i + 2] == 32 && w[i + 1] < bound) { t_f32 = w[i + 1]; ty[t_f32] = 1; }
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32 && w[i + 1] < bound) ty[w[i + 1]] = 1;   // (an integer output: its components count the same)
        else if (op == OpTypeVector && len >= 4 && w[i + 2] < bound && ty[w[i + 2]] && w[i + 1] < bound) ty[w[i + 1]] = w[i + 3];
        else if (op == OpTypePointer && len >= 4 && w[i + 2] == SCOutput && w[i + 1] < bound) ptee[w[i + 1]] = w[i + 3];
        else if (op == OpConstant && len >= 4 && w[i + 2] < bound) { isc[w[i + 2]] = 1; cval[w[i + 2]] = w[i + 3]; }
        else if (op == OpVariable && len >= 4 && w[i + 3] == SCOutput && w[i + 1] < bound && w[i + 2] < bound) {
            uint32_t id = w[i + 2], l = loc[id], pt = ptee[w[i + 1]], n = pt < bound ? ty[pt] : 0;
            if (l < 8 && n >= 1 && n <= 4) { var[id] = 1; var_of[l] = id; ncomp_of[l] = n; if (len > 4) comp[l] = (uint8_t)((1u << n) - 1); }   // (an initializer writes them all)
        }
        i += len;
    }
    (void)t_f32;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op != OpVariable && op != OpDecorate && op != OpName && op != OpEntryPoint && op != OpLoad && op != OpConstant && op > 17) {   // (not the literals of debug, mode and constant instructions)
            int chain = (op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 5;
            for (uint32_t k = 1; k < len; k++) {
                uint32_t id = w[i + k]; if (id >= bound || !var[id]) continue;
                uint32_t l = loc[id], all = (1u << ncomp_of[l]) - 1;
                if (chain && k == 3) { uint32_t x = w[i + 4]; comp[l] |= (uint8_t)(x < bound && isc[x] && cval[x] < ncomp_of[l] ? 1u << cval[x] : all); }
                else comp[l] |= (uint8_t)all;
            }
        }
        i += len;
    }
    (void)var_of;
    rc = 0;
out:
    free(loc); free(ty); free(ptee); free(cval); free(isc); free(var);
    return rc;
}

// vka_spv_pool_fb: texture-use feedback for the texture pool. A shader whose texture handle the translator could not trace to a slot reads the NVN texture pool, the
// update-after-bind sampled-image array at set 1 binding 0 (dmsh_abi_vk.h DMSH_VK_POOL_TEX_BINDING), at the handle's texture ID: agl / gsys lit materials read their
// lightmaps that way, from a handle in a material record in a storage buffer. The host cannot see those IDs (no draw binds them), so it could only make an image for every
// registered texture (DM_VK_EAGER_TEX=1: Ocarina of Time's 6,000 images, issue #97) or for none (the lightmaps read 0: black walls). With this rewrite the GPU says which:
// before each access chain into the pool it loads word id >> 5 of a storage buffer (set `fb_set` binding `fb_binding`, a Block of uint words) and, when bit id & 31 is
// clear, sets it with an atomic OR; vka_tex.c reads the bits back after each submission and makes the images of the IDs read. The same index read again in the same block
// gets no second test. In a loop header block (whose first instructions must stay the header's) the atomic OR is done without the test. The idea and the bitmap's layout
// follow Anka Native's texture-use feedback (MIT, copyright 2026 seedds and 2026 EddizEge: vk_android_spv.py tex_feedback), which rewrites the library's modules at build time; here
// the replay rewrites them at pipeline time, so no library changes. A pixel shader with a store loses its early depth test (its stores must not happen for fragments the
// test would kill): VKA_PFB_EARLY adds EarlyFragmentTests where that gives the same result, which the module decides here (no discard, demote or terminate, no depth, sample
// mask or stencil export, no other memory write; or one discard, the alpha test's under the alpha_spec constant, which the pipeline turns off) except for alpha to coverage
// and the alpha test, which the pipeline decides (vka_tex.c vka_tex_pfb_module gives a pipeline that needs late tests the module without the mode)
enum { PF_BitwiseAnd = 199, PF_BitwiseOr = 197, PF_Not = 200, PF_INotEqual = 171, PF_ShiftRightLogical = 194, PF_ShiftLeftLogical = 196, PF_AtomicOr = 241, PF_Demote = 5380,
       PF_OpFunctionCall = 57, PF_DecNonWritable = 24, PF_EarlyFragmentTests = 9, PF_DepthReplacing = 12,
       PF_BISampleMask = 20, PF_BIFragDepth = 22, PF_BIStencilRef = 5014, PF_Fragment = 4, PF_GLCompute = 5 };
// Word k of an instruction of opcode op (length len) is a literal, not an id, in the instructions a function body has that carry literals among ids (others: none)
static int pf_lit(uint32_t op, uint32_t k) {
    switch (op) {
    case OpExtInst: return k == 4;
    case OpLoad: return k >= 4;
    case OpStore: return k >= 3;
    case 79: return k >= 5;                         // OpVectorShuffle: its components
    case 81: return k >= 4;                         // OpCompositeExtract: its indices
    case 82: return k >= 5;                         // OpCompositeInsert
    case OpSelectionMerge: return k == 2;
    case OpLoopMerge: return k >= 3;
    case OpBranchConditional: return k >= 4;        // branch weights
    case OpSwitch: return k >= 3 && !((k - 3) & 1);
    case 87: case 88: case 91: case 92: case 95: case 98: return k == 5;   // image operands' mask (the operands after it are ids)
    case 89: case 90: case 93: case 94: case 96: case 97: return k == 6;
    default: return 0;
    }
}
static int pf_mem_write(uint32_t op) { return op == OpStore || op == OpCopyMemory || op == OpCopyMemorySized || (op >= 228 && op <= 242) || op == 5614 || op == 5615 || op == 6035; }
static int pf_fb_atomic(uint32_t op) { return op >= 236 && op <= 241; }   // OpAtomicSMin/UMin/SMax/UMax/And/Or (monotone feedback atomics, e.g. virtual-texture mip streaming)
static int pf_pass(const uint32_t *w, size_t nw, uint32_t set, uint32_t tex_binding, uint32_t fb_set, uint32_t fb_binding, unsigned flags, uint32_t alpha_spec, const uint32_t *last, uint32_t *rec, vec_t *o,
                   int *sites, int *early, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    uint32_t bound = w[3], nb = bound;
    uint32_t *psc = calloc(bound, 4), *rt = calloc(bound, 4), *dset = malloc(bound * 4), *dbind = malloc(bound * 4), *ity = calloc(bound, 4), *bi = calloc(bound, 4), *vsc = calloc(bound, 4);
    uint8_t *pool = calloc(bound, 1);
    if (!psc || !rt || !dset || !dbind || !ity || !bi || !vsc || !pool) FAIL("out of memory");
    memset(dset, 0xff, bound * 4); memset(dbind, 0xff, bound * 4);
    uint32_t t_u32 = 0, t_bool = 0, p_uni_u32 = 0, model = UINT32_MAX;
    const uint32_t scb = w[1] >= 0x10300 ? SCStorageBuffer : SCUniform, blk = w[1] >= 0x10300 ? 2u : DecBufferBlock;   // (1.3 on: StorageBuffer and Block; before: Uniform and BufferBlock)
    int vtx = 0, kill = 0, mem_writes = 0, fb_atomics = 0, has_early = 0, depth_mode = 0, nsites = 0, aspec = 0;
    size_t first_fn = nw, first_annot = nw, last_ep = nw;
    for (size_t i = 5; i < nw;) {   // what the rewrite needs: types, the pool's variables, the sites, and whether a pixel shader's tests can run early
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (op == OpEntryPoint && len >= 3) { last_ep = i; if (model == UINT32_MAX) model = w[i + 1]; else if (model != w[i + 1]) FAIL("entry points of two execution models"); if (w[i + 1] >= 1 && w[i + 1] <= 3) vtx = 1; if (w[i + 1] == 0) vtx = 1; }
        else if (op == OpExecutionMode && len >= 3) { if (w[i + 2] == PF_EarlyFragmentTests) has_early = 1; if (w[i + 2] == PF_DepthReplacing || (w[i + 2] >= 14 && w[i + 2] <= 16)) depth_mode = 1; }
        else if (op == OpDecorate && len >= 4 && w[i + 1] < bound) {
            if (w[i + 2] == DecDescriptorSet) dset[w[i + 1]] = w[i + 3];
            else if (w[i + 2] == DecBinding) dbind[w[i + 1]] = w[i + 3];
            else if (w[i + 2] == DecBuiltIn) bi[w[i + 1]] = w[i + 3] + 1;
            else if (w[i + 2] == DecSpecId && w[i + 3] == alpha_spec) aspec = 1;
        }
        else if (op == OpTypeInt && len >= 4 && w[i + 1] < bound) { ity[w[i + 1]] = w[i + 2] | (w[i + 3] ? 0x100u : 0); if (w[i + 2] == 32 && !w[i + 3] && !t_u32) t_u32 = w[i + 1]; }
        else if (op == OpTypeBool && len >= 2 && !t_bool) t_bool = w[i + 1];
        else if ((op == OpTypePointer || op == OpTypeForwardPointer) && len >= 3 && w[i + 1] < bound) {
            psc[w[i + 1]] = w[i + 2] + 1;
            if (op == OpTypePointer && len >= 4 && w[i + 2] == scb && w[i + 3] && w[i + 3] == t_u32 && !p_uni_u32) p_uni_u32 = w[i + 1];
        }
        else if (op == OpVariable && len >= 4 && w[i + 2] < bound) { rt[w[i + 2]] = w[i + 1]; vsc[w[i + 2]] = w[i + 3] + 1; if (dset[w[i + 2]] == set && dbind[w[i + 2]] == tex_binding) pool[w[i + 2]] = 1; }
        else if ((op == OpConstant || op == OpSpecConstant || op == OpConstantNull || op == OpUndef) && len >= 3 && w[i + 2] < bound) rt[w[i + 2]] = w[i + 1];
        if (is_annot(op) && first_annot == nw) first_annot = i;
        if (op == OpFunction && first_fn == nw) first_fn = i;
        if (first_fn < nw) {   // a function's body
            if (op == OpKill || op == OpTerminateInvocation || op == PF_Demote) kill++;
            if (op == OpImageWrite) mem_writes = 1;
            else if (pf_mem_write(op) && len >= 2) { uint32_t p = op == OpStore || op == OpCopyMemory || op == OpCopyMemorySized || op == 228 ? w[i + 1] : len >= 4 ? w[i + 3] : 0;
                uint32_t sc = p < bound && rt[p] < bound && psc[rt[p]] ? psc[rt[p]] - 1 : SCUniform;   // (a pointer of unknown class: counted as memory)
                if (sc_mem(sc)) { if (pf_fb_atomic(op)) fb_atomics = 1; else mem_writes = 1; } }
            if (!no_result(op) && op != OpLabel && op != OpFunction && len >= 3 && w[i + 2] < bound) rt[w[i + 2]] = w[i + 1];
            else if (op == OpFunction && len >= 3 && w[i + 2] < bound) rt[w[i + 2]] = w[i + 1];
            int site = (op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && pool[w[i + 3]];
            if (site) {
                if (len != 5) FAIL("a texture pool access chain with %u indices", len - 4);
                uint32_t x = w[i + 4], t = x < bound ? rt[x] : 0;
                if (!t || t >= bound || (ity[t] & 0xff) != 32) FAIL("a texture pool index that is not a 32-bit integer");
                nsites++;
            }
            for (uint32_t k = 1; k < len; k++) if (w[i + k] < bound && pool[w[i + k]] && !(site && k == 3) && !pf_lit(op, k)) FAIL("the texture pool used by opcode %u, not a one-index access chain", op);
        }
        i += len;
    }
    int exports = depth_mode;
    for (uint32_t id = 1; id < bound; id++) if (bi[id] && vsc[id] == SCOutput + 1 && (bi[id] - 1 == PF_BIFragDepth || bi[id] - 1 == PF_BISampleMask || bi[id] - 1 == PF_BIStencilRef)) exports = 1;
    // Early tests give the result late ones do: kind 1 always, kind 2 when the alpha test is off (its one discard, under the alpha_spec constant, the only one), 0 never.
    // On Switch 2 (NVN2), pixel shaders with monotone feedback atomics (e.g. virtual-texture mip streaming OpAtomicUMin) have no NVN1 EarlyZForce control byte emitted;
    // without EarlyFragmentTests Vulkan forces late-Z and runs full material shading on occluded/rejected tiles.
    int mem_ok = (!mem_writes && (!fb_atomics || (flags & VKA_PFB_EARLY_ATOMIC))) || (flags & VKA_PFB_EARLY_ALL_RW);
    int kind = model != PF_Fragment || has_early || exports || !mem_ok ? 0 : !kill ? 1 : kill == 1 && aspec ? 2 : 0;
    int add_early = (flags & VKA_PFB_EARLY) && kind && (nsites || fb_atomics || (mem_writes && (flags & VKA_PFB_EARLY_ALL_RW)));
    if (!nsites && !add_early) { free(psc); free(rt); free(dset); free(dbind); free(ity); free(bi); free(vsc); free(pool); return 0; }
    if (model == UINT32_MAX || first_fn == nw) FAIL("no entry point or function");
    if (nsites && vtx && !(flags & VKA_PFB_VTX_STORES)) FAIL("a vertex-pipeline stage on a device without vertexPipelineStoresAndAtomics");
    if (!nsites) {
        // Only adding OpExecutionMode EarlyFragmentTests (no pool feedback descriptor/instrumentation needed)
        if (!put_n(o, w, 5)) FAIL("out of memory");
        for (size_t i = 5; i < nw;) {
            uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
            if (!put_n(o, in, len)) FAIL("out of memory");
            if (op == OpEntryPoint && i == last_ep) {
                uint32_t x[] = {3u << 16 | OpExecutionMode, in[2], PF_EarlyFragmentTests};
                if (!put_n(o, x, 3)) FAIL("out of memory");
            }
            i += len;
        }
        if (early) *early = kind;
        free(psc); free(rt); free(dset); free(dbind); free(ity); free(bi); free(vsc); free(pool);
        return 1;
    }
    const int ro_batch = (flags & VKA_PFB_RO_BATCH) != 0;
    if (first_annot > first_fn) first_annot = first_fn;
    // New ids, in the same order in both passes: missing types, the buffer's types and variable, the constants; then each site's
    uint32_t mk_u32 = t_u32 ? 0 : nb++, mk_bool = t_bool ? 0 : nb++; if (!t_u32) t_u32 = mk_u32; if (!t_bool) t_bool = mk_bool;
    uint32_t mk_pu = p_uni_u32 && !mk_u32 ? 0 : nb++; if (mk_pu) p_uni_u32 = mk_pu;
    uint32_t rta = nb++, st = nb++, pst = nb++, fbv = nb++, c0 = nb++, c1 = nb++, c5 = nb++, c31 = nb++, cmask = nb++;
    uint32_t fbv_ro = ro_batch ? nb++ : 0;
    if (!put_n(o, w, 5)) FAIL("out of memory");
    uint32_t cur = 0, cur_orig = 0, done[64], pend_x[64]; int ndone = 0, npend = 0, blk_hdr = 0, in_fn = 0;
#define PF_FLUSH_BATCH() do { \
        if (npend > 0) { \
            if (blk_hdr) { \
                for (int _k = 0; _k < npend; _k++) { \
                    uint32_t _x = pend_x[_k], _iu = _x; \
                    if (rt[_x] != t_u32) { _iu = nb++; uint32_t _bc[] = {4u << 16 | OpBitcast, t_u32, _iu, _x}; if (!put_n(o, _bc, 4)) FAIL("out of memory"); } \
                    uint32_t _m = nb++, _wi = nb++, _bt = nb++, _bit = nb++, _pw = nb++, _r = nb++; \
                    uint32_t _y[] = {5u << 16 | PF_BitwiseAnd, t_u32, _m, _iu, cmask, 5u << 16 | PF_ShiftRightLogical, t_u32, _wi, _m, c5, \
                                     5u << 16 | PF_BitwiseAnd, t_u32, _bt, _m, c31, 5u << 16 | PF_ShiftLeftLogical, t_u32, _bit, c1, _bt, \
                                     6u << 16 | OpAccessChain, p_uni_u32, _pw, fbv, c0, _wi, 7u << 16 | PF_AtomicOr, t_u32, _r, _pw, c1, c0, _bit}; \
                    if (!put_n(o, _y, sizeof _y / 4)) FAIL("out of memory"); \
                } \
            } else { \
                uint32_t _bwi[64], _bbit[64], _miss = 0; \
                for (int _k = 0; _k < npend; _k++) { \
                    uint32_t _x = pend_x[_k], _iu = _x; \
                    if (rt[_x] != t_u32) { _iu = nb++; uint32_t _bc[] = {4u << 16 | OpBitcast, t_u32, _iu, _x}; if (!put_n(o, _bc, 4)) FAIL("out of memory"); } \
                    uint32_t _m = nb++, _wi = nb++, _bt = nb++, _bit = nb++, _pr = nb++, _ld = nb++, _inv = nb++, _mb = nb++; \
                    uint32_t _y[] = {5u << 16 | PF_BitwiseAnd, t_u32, _m, _iu, cmask, 5u << 16 | PF_ShiftRightLogical, t_u32, _wi, _m, c5, \
                                     5u << 16 | PF_BitwiseAnd, t_u32, _bt, _m, c31, 5u << 16 | PF_ShiftLeftLogical, t_u32, _bit, c1, _bt, \
                                     6u << 16 | OpAccessChain, p_uni_u32, _pr, fbv_ro, c0, _wi, 4u << 16 | OpLoad, t_u32, _ld, _pr, \
                                     4u << 16 | PF_Not, t_u32, _inv, _ld, 5u << 16 | PF_BitwiseAnd, t_u32, _mb, _inv, _bit}; \
                    if (!put_n(o, _y, sizeof _y / 4)) FAIL("out of memory"); \
                    if (!_miss) _miss = _mb; \
                    else { uint32_t _nx = nb++, _or[] = {5u << 16 | PF_BitwiseOr, t_u32, _nx, _miss, _mb}; if (!put_n(o, _or, 5)) FAIL("out of memory"); _miss = _nx; } \
                    _bwi[_k] = _wi; _bbit[_k] = _bit; \
                } \
                uint32_t _need = nb++, _a = nb++, _l = nb++; \
                uint32_t _br[] = {5u << 16 | PF_INotEqual, t_bool, _need, _miss, c0, 3u << 16 | OpSelectionMerge, _l, 0, \
                                  4u << 16 | OpBranchConditional, _need, _a, _l, 2u << 16 | OpLabel, _a}; \
                if (!put_n(o, _br, sizeof _br / 4)) FAIL("out of memory"); \
                for (int _k = 0; _k < npend; _k++) { \
                    uint32_t _pw = nb++, _r = nb++; \
                    uint32_t _at[] = {6u << 16 | OpAccessChain, p_uni_u32, _pw, fbv, c0, _bwi[_k], 7u << 16 | PF_AtomicOr, t_u32, _r, _pw, c1, c0, _bbit[_k]}; \
                    if (!put_n(o, _at, sizeof _at / 4)) FAIL("out of memory"); \
                } \
                uint32_t _end[] = {2u << 16 | OpBranch, _l, 2u << 16 | OpLabel, _l}; \
                if (!put_n(o, _end, 4)) FAIL("out of memory"); \
                cur = _l; if (rec && cur_orig < bound) rec[cur_orig] = _l; \
            } \
            (*sites) += npend; npend = 0; \
        } \
    } while (0)
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *in = w + i;
        if (op == OpEntryPoint && w[1] >= 0x10400) {   // SPIR-V 1.4 on: every global variable the entry point uses is in its interface
            if (!put(o, (len + (ro_batch ? 2u : 1u)) << 16 | OpEntryPoint) || !put_n(o, in + 1, len - 1) || !put(o, fbv)) FAIL("out of memory");
            if (ro_batch && !put(o, fbv_ro)) FAIL("out of memory");
            if (i == last_ep && add_early) { uint32_t x[] = {3u << 16 | OpExecutionMode, in[2], PF_EarlyFragmentTests}; if (!put_n(o, x, 3)) FAIL("out of memory"); }
            i += len; continue;
        }
        if (i == first_annot) {
            uint32_t x[] = {4u << 16 | OpDecorate, rta, DecArrayStride, 4, 3u << 16 | OpDecorate, st, blk, 5u << 16 | OpMemberDecorate, st, 0, DecOffset, 0,
                            4u << 16 | OpDecorate, fbv, DecDescriptorSet, fb_set, 4u << 16 | OpDecorate, fbv, DecBinding, fb_binding};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
            if (ro_batch) {
                uint32_t xr[] = {4u << 16 | OpDecorate, fbv_ro, DecDescriptorSet, fb_set, 4u << 16 | OpDecorate, fbv_ro, DecBinding, fb_binding + 1,
                                 3u << 16 | OpDecorate, fbv_ro, PF_DecNonWritable};
                if (!put_n(o, xr, sizeof xr / 4)) FAIL("out of memory");
            }
        }
        if (i == first_fn) {
            if (mk_u32) { uint32_t x[] = {4u << 16 | OpTypeInt, mk_u32, 32, 0}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            if (mk_bool) { uint32_t x[] = {2u << 16 | OpTypeBool, mk_bool}; if (!put_n(o, x, 2)) FAIL("out of memory"); }
            if (mk_pu) { uint32_t x[] = {4u << 16 | OpTypePointer, mk_pu, scb, t_u32}; if (!put_n(o, x, 4)) FAIL("out of memory"); }
            uint32_t x[] = {3u << 16 | OpTypeRuntimeArray, rta, t_u32, 3u << 16 | OpTypeStruct, st, rta, 4u << 16 | OpTypePointer, pst, scb, st,
                            4u << 16 | OpVariable, pst, fbv, scb, 4u << 16 | OpConstant, t_u32, c0, 0, 4u << 16 | OpConstant, t_u32, c1, 1,
                            4u << 16 | OpConstant, t_u32, c5, 5, 4u << 16 | OpConstant, t_u32, c31, 31, 4u << 16 | OpConstant, t_u32, cmask, 0xFFFFFu};
            if (!put_n(o, x, sizeof x / 4)) FAIL("out of memory");
            if (ro_batch) { uint32_t vr[] = {4u << 16 | OpVariable, pst, fbv_ro, scb}; if (!put_n(o, vr, 4)) FAIL("out of memory"); }
        }
        if (op == OpFunction) in_fn = 1;
        else if (op == OpFunctionEnd) { if (ro_batch) PF_FLUSH_BATCH(); in_fn = 0; }
        if (op == OpEntryPoint && i == last_ep && add_early) {   // (before 1.4: the mode after the last entry point)
            if (!put_n(o, in, len)) FAIL("out of memory");
            uint32_t x[] = {3u << 16 | OpExecutionMode, in[2], PF_EarlyFragmentTests}; if (!put_n(o, x, 3)) FAIL("out of memory");
            i += len; continue;
        }
        if (op == OpLabel) {
            cur = cur_orig = in[1]; ndone = 0; npend = 0; blk_hdr = 0;
            if (ro_batch) { for (size_t j = i + len; j < nw;) { uint32_t oj = w[j] & 0xffff; if (oj == OpLoopMerge) { blk_hdr = 1; break; } if (is_term(oj)) break; j += w[j] >> 16; } }
            if (!put_n(o, in, len)) FAIL("out of memory"); i += len; continue;
        }
        if (op == OpPhi && last) {   // a parent block that was split ends in its last piece
            if (!put_n(o, in, 3)) FAIL("out of memory");
            for (uint32_t k = 3; k + 1 < len; k += 2) { uint32_t par = in[k + 1]; if (!put(o, in[k]) || !put(o, par < bound && last[par] ? last[par] : par)) FAIL("out of memory"); }
            i += len; continue;
        }
        if (ro_batch && in_fn && npend > 0 && (op == OpSelectionMerge || op == OpLoopMerge || op == PF_OpFunctionCall || op == PF_Demote || is_term(op))) {
            PF_FLUSH_BATCH();
        }
        if (in_fn && (op == OpAccessChain || op == OpInBoundsAccessChain) && len == 5 && in[3] < bound && pool[in[3]]) {
            uint32_t x = in[4]; int seen = 0;
            int lim = ro_batch ? 64 : 16;
            for (int k = 0; k < ndone; k++) if (done[k] == x) seen = 1;
            if (!seen) {
                if (ndone < lim) done[ndone++] = x;
                if (ro_batch) {
                    if (npend == 64) PF_FLUSH_BATCH();
                    pend_x[npend++] = x;
                } else {
                    (*sites)++;
                    int header = 0;
                    for (size_t j = i; j < nw;) { uint32_t oj = w[j] & 0xffff; if (oj == OpLoopMerge) header = 1; if (is_term(oj)) break; j += w[j] >> 16; }
                    uint32_t iu = x;
                    if (rt[x] != t_u32) { iu = nb++; uint32_t y[] = {4u << 16 | OpBitcast, t_u32, iu, x}; if (!put_n(o, y, 4)) FAIL("out of memory"); }
                    uint32_t m = nb++, wi = nb++, bt = nb++, bit = nb++, p = nb++;
                    uint32_t y[] = {5u << 16 | PF_BitwiseAnd, t_u32, m, iu, cmask, 5u << 16 | PF_ShiftRightLogical, t_u32, wi, m, c5, 5u << 16 | PF_BitwiseAnd, t_u32, bt, m, c31,
                                    5u << 16 | PF_ShiftLeftLogical, t_u32, bit, c1, bt, 6u << 16 | OpAccessChain, p_uni_u32, p, fbv, c0, wi};
                    if (!put_n(o, y, sizeof y / 4)) FAIL("out of memory");
                    if (header) { uint32_t r = nb++, z[] = {7u << 16 | PF_AtomicOr, t_u32, r, p, c1, c0, bit}; if (!put_n(o, z, 7)) FAIL("out of memory"); }   // (scope Device, semantics None)
                    else {
                        uint32_t old = nb++, has = nb++, clr = nb++, a = nb++, l = nb++, r = nb++;
                        uint32_t z[] = {4u << 16 | OpLoad, t_u32, old, p, 5u << 16 | PF_BitwiseAnd, t_u32, has, old, bit, 5u << 16 | OpIEqual, t_bool, clr, has, c0,
                                        3u << 16 | OpSelectionMerge, l, 0, 4u << 16 | OpBranchConditional, clr, a, l, 2u << 16 | OpLabel, a,
                                        7u << 16 | PF_AtomicOr, t_u32, r, p, c1, c0, bit, 2u << 16 | OpBranch, l, 2u << 16 | OpLabel, l};
                        if (!put_n(o, z, sizeof z / 4)) FAIL("out of memory");
                        cur = l; if (rec && cur_orig < bound) rec[cur_orig] = l;
                    }
                }
            }
        }
        if (!put_n(o, in, len)) FAIL("out of memory");
        i += len;
    }
#undef PF_FLUSH_BATCH
    (void)cur;
    o->w[3] = nb;
    if (early) *early = add_early ? kind : 0;
    free(psc); free(rt); free(dset); free(dbind); free(ity); free(bi); free(vsc); free(pool);
    return 1;
fail:
    free(psc); free(rt); free(dset); free(dbind); free(ity); free(bi); free(vsc); free(pool);
    return -1;
#undef FAIL
}
uint32_t *vka_spv_pool_fb(const uint32_t *w, size_t nw, uint32_t set, uint32_t tex_binding, uint32_t fb_set, uint32_t fb_binding, unsigned flags, uint32_t alpha_spec, size_t *out_nw, int *sites, int *early, char *err, size_t errn) {
    int s0 = 0, e0 = 0; if (!sites) sites = &s0; if (!early) early = &e0;
    *sites = 0; *early = 0; if (errn) err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t *rec = calloc(w[3], 4); vec_t o = {0};
    if (!rec) { snprintf(err, errn, "out of memory"); return NULL; }
    int r = pf_pass(w, nw, set, tex_binding, fb_set, fb_binding, flags, alpha_spec, NULL, rec, &o, sites, early, err, errn);
    if (r <= 0) { free(rec); free(o.w); *sites = 0; return NULL; }   // (0: nothing to rewrite, err empty)
    if (!*sites) { free(rec); *out_nw = o.n; return o.w; }   // (EarlyFragmentTests only: no blocks were split)
    free(o.w); o = (vec_t){0}; *sites = 0;
    r = pf_pass(w, nw, set, tex_binding, fb_set, fb_binding, flags, alpha_spec, rec, NULL, &o, sites, early, err, errn);
    free(rec);
    if (r <= 0) { free(o.w); *sites = 0; return NULL; }
    *out_nw = o.n;
    return o.w;
}

// vka_spv_input_remap: a pixel shader drawn behind another stage than the one it was made for. A depth-only prepass whose own mesh modules Qualcomm's driver draws wrong
// is drawn with its colour pass's mesh module instead (vka_draw.c mesh_cut, profile mesh_prepass_cut): that module writes the values the prepass's pixel shader reads at
// other locations, and some not at all. So each user Input variable at location L (L < 16) moves to location (map >> 4L) & 0xf, or, where that nibble is 0xf, becomes a
// Private vec4 holding (0, 0, 0, 1): what Maxwell reads for a generic attribute no earlier stage writes, and what a vertex shader's padded outputs give (vk_android_spv.py
// init_outputs). Its decorations go, and before SPIR-V 1.4 it leaves the entry point's interface; access chains into it are retyped as Private pointers
uint32_t *vka_spv_input_remap(const uint32_t *w, size_t nw, uint64_t map, size_t *out_nw, uint32_t *moved, uint32_t *consts, char *err, size_t errn) {
    *moved = *consts = 0; if (errn) err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3], ver = w[1];
    uint32_t *loc = calloc(bound, 4), *ptr_sc = calloc(bound, 4), *ptr_to = calloc(bound, 4), *var_ty = calloc(bound, 4);
    uint8_t *kind = calloc(bound, 1);   // 1 an Input variable with a location, 2 a built-in, 4 a constant input (or a pointer into one), 8 a moved input
    vec_t o = {0}; char *e = err;
    if (!loc || !ptr_sc || !ptr_to || !var_ty || !kind) { snprintf(e, errn, "out of memory"); goto fail; }
    for (uint32_t i = 0; i < bound; i++) loc[i] = ~0u;
    uint32_t t_f32 = 0, t_v4f = 0;
    for (size_t i = 5; i < nw;) {   // pass 1: types, Input variables, their locations
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) { snprintf(e, errn, "bad instruction at word %zu", i); goto fail; }
        if (op == OpDecorate && len >= 4 && w[i + 1] < bound) { if (w[i + 2] == DecLocation) loc[w[i + 1]] = w[i + 3]; else if (w[i + 2] == 11) kind[w[i + 1]] |= 2; }
        else if (op == OpTypeFloat && len >= 3 && w[i + 2] == 32 && !t_f32) t_f32 = w[i + 1];
        else if (op == OpTypeVector && len >= 4 && w[i + 2] == t_f32 && t_f32 && w[i + 3] == 4 && !t_v4f) t_v4f = w[i + 1];
        else if (op == OpTypePointer && len >= 4 && w[i + 1] < bound) { ptr_sc[w[i + 1]] = w[i + 2]; ptr_to[w[i + 1]] = w[i + 3]; }
        else if (op == OpVariable && len >= 4 && w[i + 2] < bound && w[i + 3] == SCInput) var_ty[w[i + 2]] = w[i + 1];
        i += len;
    }
    uint16_t taken = 0;
    for (uint32_t v = 0; v < bound; v++) {
        if (!var_ty[v] || (kind[v] & 2)) continue;
        if (loc[v] >= 16) { snprintf(e, errn, "input %u at location %u (%s)", v, loc[v], loc[v] == ~0u ? "none" : "past 15"); goto fail; }
        uint32_t to = (uint32_t)(map >> (4 * loc[v])) & 0xf;
        if (to == 0xf) {
            if (ptr_to[var_ty[v]] != t_v4f || !t_v4f) { snprintf(e, errn, "input at location %u is not a float vec4", loc[v]); goto fail; }
            kind[v] |= 4; (*consts) |= 1u << loc[v];
        } else {
            if (taken >> to & 1) { snprintf(e, errn, "two inputs moved to location %u", to); goto fail; }
            taken |= (uint16_t)(1u << to);
            if (to != loc[v]) { kind[v] |= 8; (*moved) |= 1u << loc[v]; loc[v] = to; }
        }
    }
    if (!*consts && !*moved) { e[0] = 0; goto fail; }
    // Pass 2: pointers derived from a constant input (access chains into it), and refusals: a pointer to it stored, copied, passed or selected
    for (size_t i = 5; i < nw; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && (kind[w[i + 3]] & 4)) {
            if (ptr_sc[w[i + 1]] != SCInput) { snprintf(e, errn, "access chain %u into a constant input with a pointer of another storage class", w[i + 2]); goto fail; }
            kind[w[i + 2]] |= 4;
            continue;
        }
        uint32_t from = op == 62 /*OpStore*/ || op == 63 /*OpCopyMemory*/ ? 1 : op == 57 /*OpFunctionCall*/ ? 4 : op == 83 /*OpCopyObject*/ || op == 67 /*OpPtrAccessChain*/ ? 3
                      : op == 245 /*OpPhi*/ || op == 169 /*OpSelect*/ ? 3 : 0;
        for (uint32_t k = from; from && k < len; k++) if (w[i + k] < bound && (kind[w[i + k]] & 4)) { snprintf(e, errn, "a constant input's pointer used by opcode %u", op); goto fail; }
    }
    // New ids: a Private pointer per pointee a constant input or a chain into one has, the constants 0.0, 1.0 and (0, 0, 0, 1)
    uint32_t nb = bound, priv_of[8][2], npriv = 0;   // [pointee, Private pointer]
    for (uint32_t v = 0; v < bound; v++) {
        if (!(kind[v] & 4)) continue;
        if (!var_ty[v] || (kind[v] & 2)) continue;
        uint32_t pt = ptr_to[var_ty[v]]; int f = 0; for (uint32_t k = 0; k < npriv; k++) f |= priv_of[k][0] == pt;
        if (!f) { if (npriv == 8) { snprintf(e, errn, "too many pointee types"); goto fail; } priv_of[npriv][0] = pt; priv_of[npriv++][1] = nb++; }
    }
    for (size_t i = 5; i < nw; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff;
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && w[i + 2] < bound && (kind[w[i + 2]] & 4)) {
            uint32_t pt = ptr_to[w[i + 1]]; int f = 0;
            for (uint32_t k = 0; k < npriv; k++) f |= priv_of[k][0] == pt;
            if (!f) { if (npriv == 8) { snprintf(e, errn, "too many pointee types"); goto fail; } priv_of[npriv][0] = pt; priv_of[npriv++][1] = nb++; }
        }
    }
    uint32_t c0 = 0, c1 = 0, cc = 0;
    if (*consts) { c0 = nb++; c1 = nb++; cc = nb++; }
    // Pass 3: the module
    put_n(&o, w, 5); o.w[3] = nb;
    int decl_done = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (op == OpEntryPoint && ver < 0x00010400) {
            size_t at = o.n; if (!put(&o, 0)) goto oom;
            uint32_t k = 3; while (k < len && (w[i + k] & 0xff000000u) && (w[i + k] & 0xff) && (w[i + k] >> 8 & 0xff) && (w[i + k] >> 16 & 0xff)) k++;   // the name's words (a word with a zero byte ends it)
            k++; if (k > len) k = len;
            for (uint32_t j = 1; j < k; j++) if (!put(&o, w[i + j])) goto oom;
            for (uint32_t j = k; j < len; j++) if (!(w[i + j] < bound && (kind[w[i + j]] & 4) && var_ty[w[i + j]])) { if (!put(&o, w[i + j])) goto oom; }
            o.w[at] = (uint32_t)(o.n - at) << 16 | OpEntryPoint;
        } else if ((op == OpDecorate || op == OpDecorateId || op == OpDecorateString) && len >= 3 && w[i + 1] < bound && (kind[w[i + 1]] & 4) && var_ty[w[i + 1]]) {
            /* dropped: a Private variable takes no interface decoration */
        } else if (op == OpDecorate && len >= 4 && w[i + 2] == DecLocation && w[i + 1] < bound && (kind[w[i + 1]] & 8)) {
            if (!put_n(&o, w + i, 3) || !put(&o, loc[w[i + 1]])) goto oom;
        } else if (op == OpVariable && len >= 4 && w[i + 2] < bound && (kind[w[i + 2]] & 4) && var_ty[w[i + 2]]) {
            if (!decl_done) {   // the new types and constants, before the first constant input (its pointee types are declared before it)
                for (uint32_t k = 0; k < npriv; k++) { uint32_t x[] = {4u << 16 | OpTypePointer, priv_of[k][1], SCPrivate, priv_of[k][0]}; if (!put_n(&o, x, 4)) goto oom; }
                uint32_t x[] = {4u << 16 | OpConstant, t_f32, c0, 0, 4u << 16 | OpConstant, t_f32, c1, 0x3f800000u, 7u << 16 | OpConstantComposite, t_v4f, cc, c0, c0, c0, c1};
                if (!put_n(&o, x, sizeof x / 4)) goto oom;
                decl_done = 1;
            }
            uint32_t pp = 0; for (uint32_t k = 0; k < npriv; k++) if (priv_of[k][0] == ptr_to[w[i + 1]]) pp = priv_of[k][1];
            uint32_t x[] = {5u << 16 | OpVariable, pp, w[i + 2], SCPrivate, cc};
            if (!put_n(&o, x, 5)) goto oom;
        } else if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 2] < bound && (kind[w[i + 2]] & 4)) {
            uint32_t pp = 0; for (uint32_t k = 0; k < npriv; k++) if (priv_of[k][0] == ptr_to[w[i + 1]]) pp = priv_of[k][1];
            if (!put(&o, w[i]) || !put(&o, pp) || !put_n(&o, w + i + 2, len - 2)) goto oom;
        } else if (!put_n(&o, w + i, len)) goto oom;
        i += len;
    }
    free(loc); free(ptr_sc); free(ptr_to); free(var_ty); free(kind);
    *out_nw = o.n;
    return o.w;
oom:
    snprintf(e, errn, "out of memory");
fail:
    free(loc); free(ptr_sc); free(ptr_to); free(var_ty); free(kind); free(o.w);
    return NULL;
}

// a later EQUAL pass may compare this depth with a value calculated by a different shader.
// Preserve the guest's separate arithmetic instructions as well as its explicit fused multiply-add. Follow the
// scalar SSA expression feeding a direct FragDepth store. Sampling coordinates and unrelated colour math stay fast.
uint32_t *vka_spv_precise_depth(const uint32_t *w, size_t nw, size_t *out_count) {
    enum { ExtInstImport = 11, FNegate = 127, FAdd = 129, FSub = 131, FMul = 133, FDiv = 136,
           GLSLstd450Fma = 50, NoContraction = 42 };
    if (nw < 5 || w[0] != 0x07230203 || !w[3] || w[3] > 0x3fffff) return NULL;
    uint32_t bound = w[3], glsl = 0, depth = 0;
    size_t insert = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || len > nw - i) return NULL;
        if (op == OpFunction) break;
        if (op == ExtInstImport && len == 6 && !memcmp(w + i + 2, "GLSL.std.450", 13)) glsl = w[i+1];
        if (op == OpDecorate && len == 4 && w[i+2] == DecBuiltIn && w[i+3] == PF_BIFragDepth) {
            insert = i;
            depth = w[i+1];
        }
        i += len;
    }
    if (!depth || depth >= bound) return NULL;
    struct expr { size_t offset; unsigned char first, stride, arithmetic, precise, seen; };
    struct expr *expr = calloc(bound, sizeof *expr);
    uint32_t *queue = malloc((size_t)bound * sizeof *queue), *out = NULL;
    size_t size = 0, additions = 0;
    if (!expr || !queue) goto done;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || len > nw - i) goto done;
        if (op == OpDecorate && len == 3 && w[i+2] == NoContraction && w[i+1] < bound)
            expr[w[i+1]].precise = 1;
        if (op == OpStore && len >= 3 && w[i+1] == depth && w[i+2] < bound && !expr[w[i+2]].seen) {
            expr[w[i+2]].seen = 1;
            queue[size++] = w[i+2];
        }
        unsigned first = 0, stride = 1, arithmetic = 0;
        if ((op == FAdd || op == FSub || op == FMul || op == FDiv) && len == 5) {
            first = 3; arithmetic = 1;
        } else if (op == OpExtInst && len == 8 && glsl && w[i+3] == glsl && w[i+4] == GLSLstd450Fma) {
            first = 5; arithmetic = 1;
        } else if ((op == FNegate || op == OpCopyObject) && len == 4) first = 3;
        else if (op == OpSelect && len == 6) first = 4;
        else if (op == OpPhi && len >= 5) { first = 3; stride = 2; }
        if (first && w[i+2] < bound) {
            struct expr *e = &expr[w[i+2]];
            e->offset = i; e->first = first; e->stride = stride; e->arithmetic = arithmetic;
        }
        i += len;
    }
    for (size_t q = 0; q < size; q++) {
        const struct expr *e = &expr[queue[q]];
        if (!e->first) continue;
        if (e->arithmetic && !e->precise) additions++;
        unsigned len = w[e->offset] >> 16;
        for (unsigned j = e->first; j < len; j += e->stride) {
            uint32_t id = w[e->offset+j];
            if (id >= bound || expr[id].seen) continue;
            expr[id].seen = 1;
            queue[size++] = id;
        }
    }
    if (!additions || nw > SIZE_MAX / sizeof *out - 3 * additions) goto done;
    out = malloc((nw + 3 * additions) * sizeof *out);
    if (!out) goto done;
    memcpy(out, w, insert * sizeof *out);
    size_t pos = insert;
    for (size_t q = 0; q < size; q++) {
        uint32_t id = queue[q];
        if (expr[id].arithmetic && !expr[id].precise) {
            out[pos++] = (3u << 16) | OpDecorate; out[pos++] = id; out[pos++] = NoContraction;
        }
    }
    memcpy(out + pos, w + insert, (nw - insert) * sizeof *out);
    *out_count = nw + 3 * additions;
done:
    free(expr); free(queue);
    return out;
}

// vka_spv_nonuniform: NonUniform on the dynamically indexed texture arrays a game profile asks for (nonuniform_texture_arrays; vka_shader.c lib_words). The translator
// never marks an index NonUniform (its host query for it answers no), so a pixel shader that picks an element of a sampled-image array by a per-pixel value reads it as
// if the index were the same across the subgroup: Adreno takes one element per 64-lane wave, so in an 8x8 pixel tile whose pixels pick different elements all read one
// of them (Fire Emblem Fortune's Weave's deferred lighting: its probe cube arrays, square blocks on the walls). Taken: each access chain into a UniformConstant array of
// sampled images (or of images with Sampled 1), not a buffer or subpass image, outside the texture pool (set pool_set bindings pool_tex and pool_smp: left alone), with
// an index that is not a constant. The index, the chain, each load of it and each OpSampledImage / OpImage / OpCopyObject of such a load are decorated NonUniform (the
// Vulkan rule: the value an image instruction uses must be, when its descriptor is not dynamically uniform). ShaderNonUniform and SampledImageArrayNonUniformIndexing are
// added when a site is decorated, OpExtension "SPV_EXT_descriptor_indexing" below SPIR-V 1.5. Nothing else moves and no id is added (the bound stays). Ids already
// decorated and capabilities already there are kept, so a second run changes nothing. Counted, not changed: dynamic chains into the pool and into other arrays (storage,
// buffer or input attachment images, samplers, buffer blocks). Refused (NULL with the reason in err; the module is then used as it is): a chain of more than one index
// or into an array of such arrays, or a site's chain used by anything but an OpLoad. NULL with err empty: nothing to do. c may be NULL
enum { NU_OpExtension = 10, NU_OpCapability = 17, NU_OpTypeImage = 25, NU_OpTypeSampler = 26, NU_OpTypeSampledImage = 27, NU_OpTypeArray = 28, NU_OpTypeRuntimeArray = 29,
       NU_OpTypePointer = 32, NU_OpFunction = 54, NU_OpVariable = 59, NU_OpLoad = 61, NU_OpAccessChain = 65, NU_OpInBoundsAccessChain = 66, NU_OpDecorate = 71,
       NU_OpCopyObject = 83, NU_OpSampledImage = 86, NU_OpImage = 100, NU_OpLine = 8,
       NU_DecNonUniform = 5300, NU_CapShaderNonUniform = 5301, NU_CapSampledImageArrayNonUniformIndexing = 5307, NU_DimBuffer = 5, NU_DimSubpassData = 6,
       NU_SCUniformConstant = 0, NU_SCUniform = 2, NU_SCStorageBuffer = 12, NU_ARRAY = 0x10 };
static const char NU_EXT[] = "SPV_EXT_descriptor_indexing";
uint32_t *vka_spv_nonuniform(const uint32_t *w, size_t nw, uint32_t pool_set, uint32_t pool_tex, uint32_t pool_smp, size_t *out_nw, vka_nu_count *c, char *err, size_t errn) {
    vka_nu_count z; if (!c) c = &z;
    memset(c, 0, sizeof *c);
    if (err && errn) err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203u || !w[3]) { if (err && errn) snprintf(err, errn, "not a SPIR-V module"); c->refused = 1; return NULL; }
    uint32_t bound = w[3], ver = w[1];
    // per id: flag 1 a constant, 2 already NonUniform; tkind 1 an eligible element type, 2 another image or sampler type, NU_ARRAY an array (ptee its element);
    // mark 1 a site's chain, 2 a load of one, 4 to be decorated
    uint8_t *flag = calloc(bound, 1), *mark = calloc(bound, 1);
    uint32_t *tkind = calloc(bound, 4), *ptee = calloc(bound, 4), *psc = calloc(bound, 4), *vptr = calloc(bound, 4), *dset = malloc(bound * 4), *dbind = malloc(bound * 4);
    uint32_t *o = NULL;
#define NU_FAIL(...) do { if (err && errn) snprintf(err, errn, __VA_ARGS__); c->refused = 1; goto done; } while (0)
    if (!flag || !mark || !tkind || !ptee || !psc || !vptr || !dset || !dbind) NU_FAIL("out of memory");
    memset(dset, 0xff, bound * 4); memset(dbind, 0xff, bound * 4);
    int cap_nu = 0, cap_si = 0, has_ext = 0, in_fn = 0;
    size_t cap_end = 0, annot_end = 0, pre_end = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) NU_FAIL("bad instruction at word %zu", i);
        if (op == NU_OpFunction) in_fn = 1;
        if (!in_fn) {
            if (op == NU_OpCapability && len >= 2) { cap_end = i + len; if (w[i + 1] == NU_CapShaderNonUniform) cap_nu = 1; if (w[i + 1] == NU_CapSampledImageArrayNonUniformIndexing) cap_si = 1; }
            else if (op == NU_OpExtension && (size_t)(len - 1) * 4 >= sizeof NU_EXT && !memcmp(w + i + 1, NU_EXT, sizeof NU_EXT)) has_ext = 1;
            else if (is_annot(op)) annot_end = i + len;
            if ((op >= 2 && op <= 17 && op != NU_OpLine) || op == 330 || op == 331) pre_end = i + len;   // the preamble and debug instructions (where decorations go in a module that has none)
            if (op == NU_OpDecorate && len >= 3 && w[i + 1] < bound) {
                if (w[i + 2] == NU_DecNonUniform) flag[w[i + 1]] |= 2;
                else if (len >= 4 && w[i + 2] == DecDescriptorSet) dset[w[i + 1]] = w[i + 3];
                else if (len >= 4 && w[i + 2] == DecBinding) dbind[w[i + 1]] = w[i + 3];
            }
            else if (op == NU_OpTypeImage && len >= 9 && w[i + 1] < bound) tkind[w[i + 1]] = w[i + 3] != NU_DimBuffer && w[i + 3] != NU_DimSubpassData && w[i + 7] == 1 ? 1 : 2;
            else if (op == NU_OpTypeSampledImage && len >= 3 && w[i + 1] < bound) tkind[w[i + 1]] = w[i + 2] < bound && tkind[w[i + 2]] == 1 ? 1 : 2;
            else if (op == NU_OpTypeSampler && len >= 2 && w[i + 1] < bound) tkind[w[i + 1]] = 2;
            else if ((op == NU_OpTypeArray || op == NU_OpTypeRuntimeArray) && len >= 3 && w[i + 1] < bound) { tkind[w[i + 1]] = NU_ARRAY; ptee[w[i + 1]] = w[i + 2]; }
            else if (op == NU_OpTypePointer && len >= 4 && w[i + 1] < bound) { psc[w[i + 1]] = w[i + 2] + 1; ptee[w[i + 1]] = w[i + 3]; }
            else if (op >= 41 && op <= 52 && len >= 3 && w[i + 2] < bound) flag[w[i + 2]] |= 1;   // OpConstantTrue .. OpSpecConstantOp
            else if (op == NU_OpVariable && len >= 4 && w[i + 2] < bound) vptr[w[i + 2]] = w[i + 1];
            i += len; continue;
        }
        if ((op == NU_OpAccessChain || op == NU_OpInBoundsAccessChain) && len >= 5 && w[i + 3] < bound && vptr[w[i + 3]] && w[i + 4] < bound && !(flag[w[i + 4]] & 1)) {
            uint32_t v = w[i + 3], pt = vptr[v] < bound ? vptr[v] : 0, sc = pt && psc[pt] ? psc[pt] - 1 : UINT32_MAX, arr = pt ? ptee[pt] : 0;
            uint32_t el = arr && arr < bound && tkind[arr] == NU_ARRAY ? ptee[arr] : 0, ek = 0, depth = 1;
            while (el && el < bound && tkind[el] == NU_ARRAY && depth < 8) el = ptee[el], depth++;   // (an array of arrays: its element type)
            if (el && el < bound) ek = tkind[el];
            if (el && (sc == NU_SCUniformConstant || sc == NU_SCUniform || sc == NU_SCStorageBuffer)) {   // a dynamic index into a descriptor array
                if (dset[v] == pool_set && (dbind[v] == pool_tex || dbind[v] == pool_smp)) c->pool++;
                else if (sc != NU_SCUniformConstant || ek != 1) c->skipped++;
                else {
                    if (len != 5 || depth != 1) NU_FAIL("a texture array access chain with %u indices", len - 4);
                    c->sites++; mark[w[i + 2]] |= 1 | 4; mark[w[i + 4]] |= 4;
                    i += len; continue;
                }
            }
        }
        // a site's chain may be used only as an OpLoad's pointer; an OpSampledImage / OpImage / OpCopyObject of a load of one is decorated too
        for (uint32_t k = 1; k < len; k++) {
            uint32_t id = w[i + k];
            if (id >= bound || !(mark[id] & 3) || pf_lit(op, k) || (op == NU_OpLine && k >= 2)) continue;
            if (mark[id] & 1) { if (op != NU_OpLoad || k != 3) NU_FAIL("a texture array access chain used by opcode %u, not a load", op); mark[w[i + 2]] |= 2 | 4; }
            else if ((op == NU_OpSampledImage || op == NU_OpImage || op == NU_OpCopyObject) && k == 3) mark[w[i + 2]] |= 4;
        }
        i += len;
    }
    {
        int ndec = 0;
        for (uint32_t id = 1; id < bound; id++) if ((mark[id] & 4) && !(flag[id] & 2)) ndec++;
        int add_nu = c->sites && !cap_nu, add_si = c->sites && !cap_si, add_ext = c->sites && ver < 0x10500 && !has_ext;
        if (!ndec && !add_nu && !add_si && !add_ext) goto done;   // nothing to do: no site, or a module this has been through
        if (!cap_end) NU_FAIL("no OpCapability");
        size_t dec_at = annot_end ? annot_end : pre_end, extw = (sizeof NU_EXT + 3) / 4;
        if (dec_at < cap_end) dec_at = cap_end;
        if (!(o = malloc((nw + 2 * (size_t)(add_nu + add_si) + (add_ext ? 1 + extw : 0) + 3 * (size_t)ndec) * 4))) NU_FAIL("out of memory");
        size_t n = cap_end;
        memcpy(o, w, cap_end * 4);   // the header and capabilities, then the new capabilities and extension
        if (add_nu) { o[n++] = 2u << 16 | NU_OpCapability; o[n++] = NU_CapShaderNonUniform; }
        if (add_si) { o[n++] = 2u << 16 | NU_OpCapability; o[n++] = NU_CapSampledImageArrayNonUniformIndexing; }
        if (add_ext) { o[n++] = (uint32_t)(1 + extw) << 16 | NU_OpExtension; memset(o + n, 0, extw * 4); memcpy(o + n, NU_EXT, sizeof NU_EXT); n += extw; }
        memcpy(o + n, w + cap_end, (dec_at - cap_end) * 4); n += dec_at - cap_end;   // up to the end of the decorations, then the new ones by id
        for (uint32_t id = 1; id < bound; id++) if ((mark[id] & 4) && !(flag[id] & 2)) { o[n++] = 3u << 16 | NU_OpDecorate; o[n++] = id; o[n++] = NU_DecNonUniform; }
        memcpy(o + n, w + dec_at, (nw - dec_at) * 4); n += nw - dec_at;
        c->decorated = ndec; c->caps = add_nu + add_si; c->ext = add_ext;
        *out_nw = n;
    }
done:
#undef NU_FAIL
    free(flag); free(mark); free(tkind); free(ptee); free(psc); free(vptr); free(dset); free(dbind);
    return o;
}

// vka_spv_no_int64: a module that declares 64-bit integers only to make a physical-storage-buffer pointer from two 32-bit words, for a device without shaderInt64. The translator
// writes such a pointer as %u64 = OpBitcast %ulong %uvec2 (the two words), %p = OpConvertUToPtr %ptr %u64, and declares the Int64 capability for that one type. Qualcomm's
// driver on the Adreno 740 (512.676, Vulkan 1.3.128) has no shaderInt64 and refuses every pipeline of such a module (-13): Kirby and the Forgotten Land - Nintendo Switch 2
// Edition's Star-Crossed World draws, 7,739 modules of its library and 61% of its draws skipped. SPIR-V 1.5 lets OpBitcast make the pointer from the 2-component 32-bit vector
// directly, so the pair becomes %p = OpBitcast %ptr %uvec2, and the 64-bit types, their bitcasts and the capability go. The module moves to SPIR-V 1.5 (from 1.4 on an entry
// point lists every global variable it uses, not only its inputs and outputs: every global variable is added to each entry point's interface; and the BufferBlock decoration
// is gone: a Uniform-class storage buffer becomes a Block in the StorageBuffer class, with every pointer into it). Kirby's 7,739 such modules all come out valid (spirv-val,
// Vulkan 1.3). NULL with *changed 0: nothing to
// do (no Int64, or a 64-bit integer used some other way: the module stays as it is); NULL with err set: a module this does not read
uint32_t *vka_spv_no_int64(const uint32_t *w, size_t nw, size_t *out_nw, int *changed, char *err, size_t errn) {
    enum { OpCapability = 17, CapInt64 = 11, OpConvertUToPtr = 120, OpConstant = 43, OpConstantComposite = 44, SCFunction = 7 };
    *changed = 0; if (err && errn) err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    uint8_t *k = calloc(bound, 1);   // 1: a 64-bit integer type; 2: a bitcast to one from a 2 x 32-bit vector; 4: a 2 x 32-bit integer vector type; 8: a global variable
    uint32_t *vtype = calloc(bound, 4), *bc_from = calloc(bound, 4);   // the result type of a value (bitcast operands); a bitcast's operand
    if (!k || !vtype || !bc_from) { free(k); free(vtype); free(bc_from); snprintf(err, errn, "out of memory"); return NULL; }
    int int64 = 0, ok = 1;
    uint8_t *istype = calloc(bound, 1);
    if (!istype) { free(k); free(vtype); free(bc_from); snprintf(err, errn, "out of memory"); return NULL; }
    for (size_t i = 5; i < nw && ok;) {   // pass 1: the types, 64-bit integers, the bitcasts to them, the global variables
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) { snprintf(err, errn, "truncated"); ok = 0; break; }
        const uint32_t *a = w + i + 1;
        if (op >= 19 && op <= 39 && len >= 2 && a[0] < bound) istype[a[0]] = 1;   // OpTypeVoid â€¦ OpTypeForwardPointer
        if (op == OpCapability && a[0] == CapInt64) int64 = 1;
        else if (op == OpTypeInt && len >= 4 && a[0] < bound) { if (a[1] == 64) k[a[0]] |= 1; }
        else if (op == OpTypeVector && len >= 4 && a[0] < bound && a[1] < bound) {
            if (k[a[1]] & 1) ok = 0;   // a vector of 64-bit integers: another use
            else if (a[2] == 2) { size_t j; for (j = 5; j < nw; j += w[j] >> 16) { if (!(w[j] >> 16)) { j = nw; break; } if ((w[j] & 0xffff) == OpTypeInt && w[j + 1] == a[1] && w[j + 2] == 32) break; } if (j < nw) k[a[0]] |= 4; }
        }
        else if (op >= 19 && op <= 39) { for (uint32_t x = 1; x < len - 1; x++) if (a[x] < bound && (k[a[x]] & 1)) ok = 0; }   // a struct, pointer, array or function type of one: another use
        else if (op == OpVariable && len >= 4 && a[1] < bound && a[2] != SCFunction) k[a[1]] |= 8;
        else if (op == OpBitcast && len == 4 && a[0] < bound && a[1] < bound && a[2] < bound && (k[a[0]] & 1)) { k[a[1]] |= 2; bc_from[a[1]] = a[2]; }
        if (len >= 3 && a[0] < bound && istype[a[0]] && a[1] < bound) vtype[a[1]] = a[0];   // an instruction with a result type
        i += len;
    }
    for (size_t i = 5; i < nw && ok;) {   // pass 2: any other use of a 64-bit type or of such a bitcast's result
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *a = w + i + 1;
        int skip = op == OpName || op == OpDecorate || op == OpMemberDecorate || op == OpEntryPoint || (op >= 19 && op <= 39) || op == OpCapability
                   || (op == OpBitcast && len == 4 && a[1] < bound && (k[a[1]] & 2)) || (op == OpConvertUToPtr && len == 4 && a[2] < bound && (k[a[2]] & 2));
        // (the literal words of the common instructions are not ids: a constant's value, memory operands, indices and the like)
        uint32_t ids = len - 1;
        switch (op) {
        case 3: case 6: case 7: case 8: case 10: case 11: case 14: case 16: case 246: case 247: ids = 0; break;   // Source, MemberName, String, Line, Extension, ExtInstImport, MemoryModel, ExecutionMode, merges
        case OpConstant: case 50: ids = 2; break;   // (Spec)Constant: the type and the result
        case 61: ids = ids < 3 ? ids : 3; break;   // Load: type, result, pointer
        case 82: ids = ids < 4 ? ids : 4; break;   // CompositeInsert: type, result, object, composite
        case 62: ids = ids < 2 ? ids : 2; break;   // Store: pointer, object
        case 81: ids = ids < 3 ? ids : 3; break;   // CompositeExtract: type, result, composite
        case 79: ids = ids < 4 ? ids : 4; break;   // VectorShuffle: type, result, the two vectors
        case 251: ids = ids < 1 ? ids : 1; break;   // Switch: the selector (then literals and labels)
        }
        if (!skip) for (uint32_t x = 0; x < ids; x++) if (a[x] < bound && (k[a[x]] & 3) && !(op == 12 && x == 3)) { ok = 0; break; }   // (ExtInst: its 4th word is the instruction number)
        i += len;
    }
    free(istype);    for (uint32_t x = 0; x < bound && ok; x++) if ((k[x] & 2) && !(bc_from[x] < bound && (k[vtype[bc_from[x]]] & 4))) ok = 0;   // a bitcast from something other than 2 x 32-bit
    if (!int64 || !ok) { free(k); free(vtype); free(bc_from); return NULL; }
    // SPIR-V 1.4 drops the BufferBlock decoration that the translator's storage buffers carry (a Uniform-class block): each becomes Block, its variables and every pointer
    // into them StorageBuffer-class (a StorageBuffer pointer type to the same pointee: the module's own, or a new one declared after the Uniform one)
    enum { OpTypeArray = 28, OpTypeRuntimeArray = 29, OpTypePointer = 32, OpFunctionParameter = 55, OpFunctionCall = 57, OpAccessChain = 65, OpInBoundsAccessChain = 66,
           OpPtrAccessChain = 67, OpInBoundsPtrAccessChain = 70, OpCopyObject = 83, OpSelect = 169, OpPhi = 245, DecBufferBlock = 3, DecBlock = 2, SCUniform = 2, SCStorageBuffer = 12 };
    uint8_t *sb = calloc(bound, 1);   // 1: a BufferBlock struct or an array of one; 2: a pointer into a storage buffer; 4: a Uniform pointer type such a pointer has
    uint32_t *pt_sc = calloc(bound, 4), *pt_to = calloc(bound, 4), *sbty = calloc(bound, 4), nbound = bound;   // a pointer type's class and pointee; its StorageBuffer twin
    if (!sb || !pt_sc || !pt_to || !sbty) { free(sb); free(pt_sc); free(pt_to); free(sbty); free(k); free(vtype); free(bc_from); snprintf(err, errn, "out of memory"); return NULL; }
    for (size_t i = 5; i < nw && ok; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *a = w + i + 1;
        if (op == OpDecorate && len >= 3 && a[1] == DecBufferBlock && a[0] < bound) sb[a[0]] |= 1;
        else if ((op == OpTypeArray || op == OpTypeRuntimeArray) && len >= 3 && a[0] < bound && a[1] < bound && (sb[a[1]] & 1)) sb[a[0]] |= 1;
        else if (op == OpTypePointer && len == 4 && a[0] < bound) { pt_sc[a[0]] = a[1]; pt_to[a[0]] = a[2]; }
        else if (op == OpVariable && len >= 4 && a[0] < bound && a[1] < bound && a[2] == SCUniform && pt_to[a[0]] < bound && (sb[pt_to[a[0]]] & 1)) { sb[a[1]] |= 2; sb[a[0]] |= 4; }
        else if ((op == OpAccessChain || op == OpInBoundsAccessChain || op == OpPtrAccessChain || op == OpInBoundsPtrAccessChain || op == OpCopyObject) && len >= 4 && a[0] < bound
                 && a[1] < bound && a[2] < bound && (sb[a[2]] & 2)) { if (pt_sc[a[0]] != SCUniform) ok = 0; sb[a[1]] |= 2; sb[a[0]] |= 4; }
        else if (op == OpFunctionParameter && len >= 3 && a[0] < bound && pt_sc[a[0]] == SCUniform) ok = 0;   // (a pointer passed to a function: not rewritten)
        else if ((op == OpPhi || op == OpSelect || op == OpFunctionCall) && len >= 3) { for (uint32_t x = 2; x < len - 1; x++) if (a[x] < bound && (sb[a[x]] & 2)) ok = 0; }
    }
    for (uint32_t t = 0; t < bound && ok; t++) {   // each Uniform pointer type a storage-buffer pointer has: its StorageBuffer twin
        if (!(sb[t] & 4)) continue;
        for (uint32_t u = 0; u < bound && !sbty[t]; u++) if (pt_sc[u] == SCStorageBuffer && pt_to[u] == pt_to[t]) sbty[t] = u;
        if (!sbty[t]) sbty[t] = nbound++;
    }
    if (!ok) { snprintf(err, errn, "a storage-buffer pointer passed to a function, selected or merged"); free(sb); free(pt_sc); free(pt_to); free(sbty); free(k); free(vtype); free(bc_from); return NULL; }
    vec_t o = {0};
    int good = put_n(&o, w, 5);
    if (good && o.w[1] < 0x10500) o.w[1] = 0x10500;
    if (good) o.w[3] = nbound;
    for (size_t i = 5; i < nw && good;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16; const uint32_t *a = w + i + 1;
        if (op == OpDecorate && len >= 3 && a[1] == DecBufferBlock) { good = put_n(&o, w + i, len); if (good) o.w[o.n - len + 2] = DecBlock; i += len; continue; }
        if (op == OpTypePointer && len == 4 && a[0] < bound && (sb[a[0]] & 4) && sbty[a[0]] >= bound) {   // a new StorageBuffer twin after the Uniform type
            good = put_n(&o, w + i, len) && put(&o, 4u << 16 | OpTypePointer) && put(&o, sbty[a[0]]) && put(&o, SCStorageBuffer) && put(&o, a[2]); i += len; continue; }
        if (op == OpVariable && len >= 4 && a[1] < bound && (sb[a[1]] & 2)) { good = put_n(&o, w + i, len); if (good) { o.w[o.n - len + 1] = sbty[a[0]]; o.w[o.n - len + 3] = SCStorageBuffer; } i += len; continue; }
        if ((op == OpAccessChain || op == OpInBoundsAccessChain || op == OpPtrAccessChain || op == OpInBoundsPtrAccessChain || op == OpCopyObject) && len >= 4 && a[1] < bound && (sb[a[1]] & 2)) {
            good = put_n(&o, w + i, len); if (good) o.w[o.n - len + 1] = sbty[a[0]]; i += len; continue; }
        if (op == OpCapability && a[0] == CapInt64) { i += len; continue; }
        if ((op == OpTypeInt && (k[a[0]] & 1)) || (op == OpBitcast && len == 4 && (k[a[1]] & 2))) { i += len; continue; }
        if ((op == OpName || op == OpDecorate) && len >= 2 && a[0] < bound && (k[a[0]] & 3)) { i += len; continue; }
        if (op == OpConvertUToPtr && len == 4 && (k[a[2]] & 2)) { good = put(&o, 4u << 16 | OpBitcast) && put(&o, a[0]) && put(&o, a[1]) && put(&o, bc_from[a[2]]); i += len; continue; }
        if (op == OpEntryPoint && len >= 4) {
            uint32_t s = 2; while (s < len - 1 && (a[s] >> 24)) s++; s++;   // past the name's last word (its last byte is 0)
            size_t at = o.n; good = put_n(&o, w + i, len);
            for (uint32_t g = 0; g < bound && good; g++) {
                if (!(k[g] & 8)) continue;
                int listed = 0; for (uint32_t x = s; x < len - 1; x++) if (a[x] == g) listed = 1;
                if (!listed) good = put(&o, g);
            }
            if (good) o.w[at] = (uint32_t)(o.n - at) << 16 | OpEntryPoint;
            i += len; continue;
        }
        good = put_n(&o, w + i, len); i += len;
    }
    free(k); free(vtype); free(bc_from); free(sb); free(pt_sc); free(pt_to); free(sbty);
    if (!good) { free(o.w); snprintf(err, errn, "out of memory"); return NULL; }
    *changed = 1; *out_nw = o.n; return o.w;
}
int vka_spv_declares_int64(const uint32_t *w, size_t nw) {   // 1 = OpCapability Int64
    if (nw < 5 || w[0] != 0x07230203) return 0;
    for (size_t i = 5; i < nw;) { uint32_t op = w[i] & 0xffff, len = w[i] >> 16; if (!len) return 0; if (op == 17 && len >= 2 && w[i + 1] == 11) return 1; if (op == 54) return 0; i += len; }   // (capabilities come first; stops at the first function)
    return 0;
}
int vka_spv_scan_i64_img(const uint32_t *w, size_t nw, vka_spv_i64_info *out) {
    enum { OpEP = 15, OpCap = 17, OpTypeImg = 25, OpTypeArr = 28, OpTypeRarr = 29, OpTypePtr = 32, OpFn = 54, OpVar = 59, OpDec = 71,
           DecBuiltIn = 11, DecBind = 33, DecSet = 34, SCUniformConst = 0, SCIn = 1, EMFrag = 4, BIPrimId = 7, CapInt64ImgEXT = 5016, FmtR64ui = 40, FmtR64i = 41 };
    if (!out) return 0;
    memset(out, 0, sizeof *out);
    if (!w || nw < 5 || w[0] != 0x07230203u) return 0;
    uint32_t bound = w[3];
    if (!bound || bound > (1u << 24)) return 0;
    size_t first_fn = nw; int has = 0, is_fs = 0, has_prim = 0;
    uint32_t prim_bi[16]; int n_pbi = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (!len || i + len > nw) return 0;
        if (op == OpFn) { first_fn = i; break; }
        if (op == OpEP && len >= 2 && w[i + 1] == EMFrag) is_fs = 1;
        else if (op == OpDec && len >= 4 && w[i + 2] == DecBuiltIn && w[i + 3] == BIPrimId && n_pbi < 16) prim_bi[n_pbi++] = w[i + 1];
        else if (op == OpVar && len >= 4 && w[i + 3] == SCIn) {
            for (int k = 0; k < n_pbi; k++) if (prim_bi[k] == w[i + 2]) { has_prim = 1; break; }
        } else if (op == OpCap && len >= 2 && w[i + 1] == CapInt64ImgEXT) has = 1;
        else if (op == OpTypeImg && len >= 9 && (w[i + 8] == FmtR64ui || w[i + 8] == FmtR64i)) has = 1;
        i += len;
    }
    if (is_fs && has_prim) out->has_prim_id = 1;
    if (!has) return 1;
    out->has_img_atomic_i64 = 1;
    uint32_t *set = calloc(bound, 4), *bind = calloc(bound, 4), *elem_t = calloc(bound, 4), *ptee = calloc(bound, 4);
    uint8_t *has_bind = calloc(bound, 1), *r64_img = calloc(bound, 1);
    if (!set || !bind || !elem_t || !ptee || !has_bind || !r64_img) {
        free(set); free(bind); free(elem_t); free(ptee); free(has_bind); free(r64_img);
        return 0;
    }
    for (size_t i = 5; i < first_fn;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op == OpDec && len >= 4 && w[i + 1] < bound) {
            if (w[i + 2] == DecBind) { bind[w[i + 1]] = w[i + 3]; has_bind[w[i + 1]] = 1; }
            else if (w[i + 2] == DecSet) set[w[i + 1]] = w[i + 3];
        } else if (op == OpTypeImg && len >= 9 && w[i + 1] < bound) {
            if (w[i + 7] == 2 && (w[i + 8] == FmtR64ui || w[i + 8] == FmtR64i)) r64_img[w[i + 1]] = 1;
        } else if ((op == OpTypeArr || op == OpTypeRarr) && len >= 3 && w[i + 1] < bound) {
            elem_t[w[i + 1]] = w[i + 2];
        } else if (op == OpTypePtr && len >= 4 && w[i + 1] < bound && w[i + 2] == SCUniformConst) {
            ptee[w[i + 1]] = w[i + 3];
        }
        i += len;
    }
    int ok = 1;
    for (size_t i = 5; i < first_fn && ok > 0;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op == OpVar && len >= 4 && w[i + 3] == SCUniformConst && w[i + 1] < bound && w[i + 2] < bound) {
            uint32_t t = ptee[w[i + 1]];
            for (int hop = 0; hop < 4 && t < bound && elem_t[t]; hop++) t = elem_t[t];
            uint32_t vid = w[i + 2];
            if (t < bound && r64_img[t] && set[vid] == 0 && has_bind[vid]) {
                int dup = 0;
                for (int k = 0; k < out->nr64; k++) if (out->r64_bindings[k] == bind[vid]) { dup = 1; break; }
                if (!dup) {
                    if (out->nr64 >= (int)(sizeof out->r64_bindings / sizeof *out->r64_bindings)) { ok = -1; break; }
                    out->r64_bindings[out->nr64++] = bind[vid];
                }
            }
        }
        i += len;
    }
    free(set); free(bind); free(elem_t); free(ptee); free(has_bind); free(r64_img);
    return ok;
}

// vka_spv_fout_clamp: clamp float colour outputs targeting B10G11R11_UFLOAT / E5B9G9R9_UFLOAT (u11_mask; blended locations in
// u11_blend_mask) or R16*_SFLOAT (f16_mask) right before each OpStore using GLSL.std.450 NClamp. On Switch 2 (NVIDIA NVN2 with
// nvnCommandBufferSetFloatBlendClamp(1)), hardware clamps post-blend HDR sums to finite range; on Adreno/Turnip, additive or
// premultiplied blending (ADD(ONE, 1-SRC_A) / ADD(ONE, ONE)) overflows B10G11R11 (max 65024 R/G, 64512 B) to +Inf if pre-blend
// outputs approach 64512 or if alpha is NaN/out-of-range (NClamp(NaN, -65504, 65504) == -65504 -> (1-A) == +65505). Clamping
// opaque u11 RGB to [0, u11_hi], blended u11 RGB to [0, u11_blend_hi], and u11 alpha (not stored in memory) to [0, 1] keeps
// post-blend sums finite and ensures NaN sanitizes to 0.0 across all four channels (PRAGMATA CAND17/CAND25).
uint32_t *vka_spv_fout_clamp(const uint32_t *w, size_t nw, uint32_t u11_mask, uint32_t u11_blend_mask, uint32_t f16_mask, float u11_hi, float u11_blend_hi, size_t *out_nw, char *err, size_t errn) {
#define FAIL(...) do { snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    enum { OpExtInstImport = 11, OpMemoryModel = 14, GLSLstd450NClamp = 81 };
    if (errn) err[0] = 0;
    if (!w || nw < 5 || w[0] != 0x07230203u) { snprintf(err, errn, "not SPIR-V"); return NULL; }
    if ((u11_mask | f16_mask) == 0 || (u11_mask & f16_mask)) return NULL;
    u11_blend_mask &= u11_mask;
    if (!(u11_hi > 0.0f) || u11_hi > 65024.0f) u11_hi = 16384.0f;
    if (!(u11_blend_hi > 0.0f) || u11_blend_hi > u11_hi) u11_blend_hi = u11_hi < 1024.0f ? u11_hi : 1024.0f;
    uint32_t bound = w[3];
    if (!bound || bound > (1u << 24)) { snprintf(err, errn, "bad bound"); return NULL; }
    uint32_t *loc = calloc(bound, 4), *ty = calloc(bound, 4), *ptee = calloc(bound, 4), *cval = calloc(bound, 4);
    uint8_t *cval_ok = calloc(bound, 1), *ckind = calloc(bound, 1), *ccomp = calloc(bound, 1);
    vec_t o = {0};
    if (!loc || !ty || !ptee || !cval || !cval_ok || !ckind || !ccomp) FAIL("out of memory");
    for (uint32_t i = 0; i < bound; i++) loc[i] = ~0u;
    uint32_t glsl_id = 0, t_f32 = 0, t_fvec[5] = {0}, t_i32 = 0, t_u32 = 0;
    size_t mem_model_at = nw, first_fn = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (op == OpExtInstImport && len == 6 && !memcmp(w + i + 2, "GLSL.std.450", 13)) glsl_id = w[i + 1];
        else if (op == OpMemoryModel && mem_model_at == nw) mem_model_at = i;
        else if (op == OpDecorate && len >= 4 && w[i + 2] == DecLocation && w[i + 1] < bound) loc[w[i + 1]] = w[i + 3];
        else if (op == OpTypeFloat && len >= 3 && w[i + 2] == 32 && w[i + 1] < bound) { t_f32 = w[i + 1]; ty[t_f32] = 1; t_fvec[1] = t_f32; }
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32 && w[i + 1] < bound) { if (w[i + 3]) t_i32 = w[i + 1]; else t_u32 = w[i + 1]; }
        else if (op == OpTypeVector && len >= 4 && w[i + 2] == t_f32 && t_f32 && w[i + 3] >= 2 && w[i + 3] <= 4 && w[i + 1] < bound) {
            ty[w[i + 1]] = w[i + 3]; t_fvec[w[i + 3]] = w[i + 1];
        } else if (op == OpTypePointer && len >= 4 && w[i + 2] == SCOutput && w[i + 1] < bound) ptee[w[i + 1]] = w[i + 3];
        else if (op == OpConstant && len == 4 && w[i + 2] < bound && (w[i + 1] == t_i32 || w[i + 1] == t_u32)) {
            cval[w[i + 2]] = w[i + 3]; cval_ok[w[i + 2]] = 1;
        } else if (op == OpFunction && first_fn == nw) { first_fn = i; break; }
        i += len;
    }
    if (!t_f32 || first_fn == nw || mem_model_at == nw) goto nothing;
    // Classify target Output variables: ckind = 1 (u11 opaque) | 2 (u11 blended) | 3 (f16), bit 4 = whole variable (ccomp = 1..4 components);
    // for component access chains: bit 4 clear, ccomp = component index 0..3 (or 0xff if dynamic).
    int nvars = 0;
    for (size_t i = 5; i < first_fn;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op == OpVariable && len >= 4 && w[i + 3] == SCOutput && w[i + 1] < bound && w[i + 2] < bound) {
            uint32_t id = w[i + 2], l = loc[id], pt = ptee[w[i + 1]], n = pt < bound ? ty[pt] : 0;
            if (l < 32 && n >= 1 && n <= 4 && ((u11_mask | f16_mask) >> l & 1)) {
                uint8_t kd = (u11_mask >> l & 1) ? ((u11_blend_mask >> l & 1) ? 2u : 1u) : 3u;
                ckind[id] = (uint8_t)(kd | 16u);
                ccomp[id] = (uint8_t)n;
                nvars++;
            }
        }
        i += len;
    }
    if (!nvars) goto nothing;
    // Scan functions to track access chains and see which vector/scalar clamp constants are actually needed
    uint32_t need_vec[3] = {0};   // 0: u11 opaque, 1: u11 blended, 2: f16 (bit n for vec2..vec4)
    int nstores = 0;
    for (size_t i = first_fn; i < nw;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if ((op == OpAccessChain || op == OpInBoundsAccessChain) && len >= 4 && w[i + 3] < bound && ckind[w[i + 3]]) {
            uint32_t base = w[i + 3], r = w[i + 2];
            if (r >= bound) FAIL("bad id");
            if (len == 4) { ckind[r] = ckind[base]; ccomp[r] = ccomp[base]; }
            else if (len == 5 && (ckind[base] & 16u)) {
                ckind[r] = (uint8_t)(ckind[base] & 3u);
                ccomp[r] = (w[i + 4] < bound && cval_ok[w[i + 4]] && cval[w[i + 4]] < 4) ? (uint8_t)cval[w[i + 4]] : 0xffu;
            }
        } else if (op == OpStore && len >= 3 && w[i + 1] < bound && ckind[w[i + 1]]) {
            uint32_t p = w[i + 1];
            nstores++;
            if ((ckind[p] & 16u) && ccomp[p] >= 2 && ccomp[p] <= 4) need_vec[(ckind[p] & 3u) - 1] |= 1u << ccomp[p];
        }
        i += len;
    }
    if (!nstores) goto nothing;
    uint32_t nb = bound;
    int mk_glsl = !glsl_id; if (mk_glsl) glsl_id = nb++;
    uint32_t c_zero = nb++, c_one = nb++, c_u11_hi = nb++, c_u11_bhi = nb++, c_f16_lo = nb++, c_f16_hi = nb++;
    uint32_t cv_lo[3][5] = {{0}}, cv_hi[3][5] = {{0}};
    for (int k = 0; k < 3; k++) for (int n = 2; n <= 4; n++) if (need_vec[k] >> n & 1) {
        cv_lo[k][n] = nb++; cv_hi[k][n] = nb++;
    }
    uint32_t b_zero, b_one, b_u11_hi, b_u11_bhi, b_f16_lo, b_f16_hi;
    float f_zero = 0.0f, f_one = 1.0f, f_f16_lo = -65504.0f, f_f16_hi = 65504.0f;
    memcpy(&b_zero, &f_zero, 4); memcpy(&b_one, &f_one, 4);
    memcpy(&b_u11_hi, &u11_hi, 4); memcpy(&b_u11_bhi, &u11_blend_hi, 4);
    memcpy(&b_f16_lo, &f_f16_lo, 4); memcpy(&b_f16_hi, &f_f16_hi, 4);
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16; const uint32_t *in = w + i;
        if (i == mem_model_at && mk_glsl) {
            uint32_t x[6] = {6u << 16 | OpExtInstImport, glsl_id, 0x4c534c47u, 0x6474732eu, 0x3035342eu, 0u};
            if (!put_n(&o, x, 6)) FAIL("out of memory");
        }
        if (i == first_fn) {
            uint32_t x[] = {
                4u << 16 | OpConstant, t_f32, c_zero, b_zero,
                4u << 16 | OpConstant, t_f32, c_one, b_one,
                4u << 16 | OpConstant, t_f32, c_u11_hi, b_u11_hi,
                4u << 16 | OpConstant, t_f32, c_u11_bhi, b_u11_bhi,
                4u << 16 | OpConstant, t_f32, c_f16_lo, b_f16_lo,
                4u << 16 | OpConstant, t_f32, c_f16_hi, b_f16_hi,
            };
            if (!put_n(&o, x, sizeof x / 4)) FAIL("out of memory");
            for (int k = 0; k < 3; k++) for (int n = 2; n <= 4; n++) if (cv_lo[k][n]) {
                uint32_t lo[7] = {(uint32_t)(3 + n) << 16 | OpConstantComposite, t_fvec[n], cv_lo[k][n]};
                uint32_t hi[7] = {(uint32_t)(3 + n) << 16 | OpConstantComposite, t_fvec[n], cv_hi[k][n]};
                for (int c = 0; c < n; c++) {
                    if (k < 2) {
                        lo[3 + c] = c_zero;
                        hi[3 + c] = c < 3 ? (k == 1 ? c_u11_bhi : c_u11_hi) : c_one;
                    } else {
                        lo[3 + c] = c_f16_lo;
                        hi[3 + c] = c_f16_hi;
                    }
                }
                if (!put_n(&o, lo, (size_t)(3 + n)) || !put_n(&o, hi, (size_t)(3 + n))) FAIL("out of memory");
            }
        }
        if (i >= first_fn && op == OpStore && len >= 3 && w[i + 1] < bound && ckind[w[i + 1]]) {
            uint32_t p = w[i + 1], kd = ckind[p] & 3u, is_v = (ckind[p] & 16u) != 0;
            uint32_t vty, lo_id, hi_id;
            if (is_v && ccomp[p] >= 2) {
                vty = t_fvec[ccomp[p]]; lo_id = cv_lo[kd - 1][ccomp[p]]; hi_id = cv_hi[kd - 1][ccomp[p]];
            } else {
                vty = t_f32;
                if (kd <= 2) {
                    int is_alpha = !is_v && ccomp[p] == 3;
                    lo_id = c_zero;
                    hi_id = is_alpha ? c_one : (kd == 2 ? c_u11_bhi : c_u11_hi);
                } else {
                    lo_id = c_f16_lo;
                    hi_id = c_f16_hi;
                }
            }
            uint32_t tmp = nb++;
            uint32_t cl[8] = {8u << 16 | OpExtInst, vty, tmp, glsl_id, GLSLstd450NClamp, w[i + 2], lo_id, hi_id};
            if (!put_n(&o, cl, 8) || !put_n(&o, in, len)) FAIL("out of memory");
            o.w[o.n - len + 2] = tmp;
            i += len; continue;
        }
        if (!put_n(&o, in, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    free(loc); free(ty); free(ptee); free(cval); free(cval_ok); free(ckind); free(ccomp);
    *out_nw = o.n; return o.w;
nothing:
    free(loc); free(ty); free(ptee); free(cval); free(cval_ok); free(ckind); free(ccomp);
    return NULL;
fail:
    free(loc); free(ty); free(ptee); free(cval); free(cval_ok); free(ckind); free(ccomp); free(o.w);
    return NULL;
#undef FAIL
}

uint32_t *vka_spv_hoist_img_size(const uint32_t *w, size_t nw, size_t *out_nw, int *hoisted, char *err, size_t errn) {
#define FAIL(...) do { if (err && errn) snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    if (hoisted) *hoisted = 0;
    if (err && errn) err[0] = 0;
    if (nw < 5 || w[0] != 0x07230203u) { if (err && errn) snprintf(err, errn, "not SPIR-V"); return NULL; }
    uint32_t bound = w[3];
    enum {
        OpTypeImage_ = 25, OpFunctionEnd_ = 56, OpCopyObject_ = 83,
        OpImageQuerySize_ = 104, OpLoopMerge_ = 246, OpLabel_ = 248,
        SCUniformConstant_ = 0, SCFunction_ = 7,
    };
    uint8_t *is_img_ty = NULL, *is_uc_img_var = NULL, *drop_inst = NULL;
    uint32_t *ptr_img_ty = NULL, *load_var = NULL, *load_ty = NULL, *use_cnt = NULL;
    size_t *load_pos = NULL;
    vec_t o = {0};
    typedef struct { uint32_t img_var, img_ty, res_ty, res_id, dup_of; size_t q_pos, ld_pos; } hoist_t;
    hoist_t sites[64];
    int nsites = 0;

    // Pass 1: find single entry point, global UniformConstant non-array OpTypeImage variables, and quick check for OpImageQuerySize + OpLoopMerge
    uint32_t entry_fn = 0; int n_ep = 0, has_q = 0, has_loop = 0;
    size_t first_fn = nw;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (op == OpEntryPoint && len >= 3) { entry_fn = w[i + 2]; n_ep++; }
        else if (op == OpFunction && first_fn == nw) first_fn = i;
        else if (op == OpImageQuerySize_ && len == 4) has_q = 1;
        else if (op == OpLoopMerge_) has_loop = 1;
        i += len;
    }
    if (n_ep != 1 || !entry_fn || !has_q || !has_loop || first_fn == nw) return NULL;

    is_img_ty = calloc(bound, 1);
    ptr_img_ty = calloc(bound, 4);
    is_uc_img_var = calloc(bound, 1);
    load_var = calloc(bound, 4);
    load_ty = calloc(bound, 4);
    load_pos = calloc(bound, sizeof *load_pos);
    use_cnt = calloc(bound, 4);
    if (!is_img_ty || !ptr_img_ty || !is_uc_img_var || !load_var || !load_ty || !load_pos || !use_cnt) FAIL("out of memory");

    for (size_t i = 5; i < first_fn;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op == OpTypeImage_ && len >= 3 && w[i + 1] < bound) {
            is_img_ty[w[i + 1]] = 1;
        } else if (op == OpTypePointer && len >= 4 && w[i + 1] < bound && w[i + 2] == SCUniformConstant_ && w[i + 3] < bound && is_img_ty[w[i + 3]]) {
            ptr_img_ty[w[i + 1]] = w[i + 3];
        } else if (op == OpVariable && len >= 4 && w[i + 2] < bound && w[i + 3] == SCUniformConstant_ && w[i + 1] < bound && ptr_img_ty[w[i + 1]]) {
            is_uc_img_var[w[i + 2]] = 1;
        }
        i += len;
    }

    // Pass 2: locate entry function, its entry-block insertion point (after leading Function OpVariables), and hoistable OpImageQuerySize sites in non-entry blocks
    int in_entry = 0, fn_has_loop = 0, block_idx = 0;
    size_t insert_pos = 0;
    for (size_t i = first_fn; i < nw;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op == OpFunction && len >= 5) {
            in_entry = (w[i + 2] == entry_fn);
            block_idx = 0;
        } else if (op == OpFunctionEnd_) {
            in_entry = 0;
        } else if (in_entry) {
            if (op == OpLabel_) {
                block_idx++;
                if (block_idx == 1) insert_pos = i + len;
            } else if (block_idx == 1 && op == OpVariable && len >= 4 && w[i + 3] == SCFunction_) {
                insert_pos = i + len;
            } else if (op == OpLoopMerge_) {
                fn_has_loop = 1;
            } else if (op == OpLoad && len == 4 && w[i + 2] < bound && w[i + 3] < bound && is_uc_img_var[w[i + 3]]) {
                load_var[w[i + 2]] = w[i + 3];
                load_ty[w[i + 2]] = w[i + 1];
                load_pos[w[i + 2]] = i;
            } else if (block_idx > 1 && op == OpImageQuerySize_ && len == 4 && w[i + 3] < bound && load_var[w[i + 3]]) {
                if (nsites < 64) {
                    uint32_t iv = load_var[w[i + 3]], it = load_ty[w[i + 3]], rt = w[i + 1], rid = w[i + 2];
                    uint32_t dup_of = 0;
                    for (int k = 0; k < nsites; k++) {
                        if (sites[k].img_var == iv && sites[k].res_ty == rt && !sites[k].dup_of) {
                            dup_of = sites[k].res_id;
                            break;
                        }
                    }
                    sites[nsites++] = (hoist_t){iv, it, rt, rid, dup_of, i, load_pos[w[i + 3]]};
                }
            }
        }
        i += len;
    }
    if (!fn_has_loop || !insert_pos || !nsites) goto nothing;

    // Pass 3: count every word reference to candidate load IDs across the whole module (safe dead-load pruning)
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        uint32_t start = 1;
        if (op == OpLoad && len >= 4) start = 3;
        else if (op == OpVariable && len >= 4) start = 3;
        for (uint32_t k = start; k < len; k++) {
            uint32_t id = w[i + k];
            if (id < bound && load_var[id]) use_cnt[id]++;
        }
        i += len;
    }

    drop_inst = calloc(nw, 1);
    if (!drop_inst) FAIL("out of memory");
    for (int k = 0; k < nsites; k++) {
        drop_inst[sites[k].q_pos] = 1;
        uint32_t ld_id = w[sites[k].q_pos + 3];
        if (ld_id < bound && use_cnt[ld_id] == 1 && sites[k].ld_pos > insert_pos)
            drop_inst[sites[k].ld_pos] = 1;
    }

    // Pass 4: emit rewritten module
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    uint32_t nb = bound;
    for (size_t i = 5; i < nw;) {
        uint32_t len = w[i] >> 16;
        if (i == insert_pos) {
            for (int k = 0; k < nsites; k++) {
                if (!sites[k].dup_of) {
                    uint32_t fresh_img = nb++;
                    uint32_t ins_ld[4] = {4u << 16 | OpLoad, sites[k].img_ty, fresh_img, sites[k].img_var};
                    uint32_t ins_q[4]  = {4u << 16 | OpImageQuerySize_, sites[k].res_ty, sites[k].res_id, fresh_img};
                    if (!put_n(&o, ins_ld, 4) || !put_n(&o, ins_q, 4)) FAIL("out of memory");
                } else {
                    uint32_t ins_cp[4] = {4u << 16 | OpCopyObject_, sites[k].res_ty, sites[k].res_id, sites[k].dup_of};
                    if (!put_n(&o, ins_cp, 4)) FAIL("out of memory");
                }
            }
        }
        if (!drop_inst[i]) {
            if (!put_n(&o, w + i, len)) FAIL("out of memory");
        }
        i += len;
    }
    o.w[3] = nb;
    if (hoisted) *hoisted = nsites;
    if (out_nw) *out_nw = o.n;
    free(is_img_ty); free(ptr_img_ty); free(is_uc_img_var); free(load_var); free(load_ty); free(load_pos); free(use_cnt); free(drop_inst);
    return o.w;
nothing:
    free(is_img_ty); free(ptr_img_ty); free(is_uc_img_var); free(load_var); free(load_ty); free(load_pos); free(use_cnt); free(drop_inst);
    return NULL;
fail:
    free(is_img_ty); free(ptr_img_ty); free(is_uc_img_var); free(load_var); free(load_ty); free(load_pos); free(use_cnt); free(drop_inst); free(o.w);
    return NULL;
#undef FAIL
}

// vka_spv_pq_guard_split: splits a shared Function-scope uint loop-guard variable (OpLoad -> OpIAdd +1 -> OpStore -> OpULessThan 4096)
// used by >= 2 structured loops in main() into one dedicated Function-scope uint variable per loop, zeroed immediately before each loop's
// single non-backedge OpBranch entry. Preserves the 4096 cap per loop (hang-safe) while stopping nested/prior loops from exhausting an outer
// persistent-queue loop's budget and leaking active_workers.
uint32_t *vka_spv_pq_guard_split(const uint32_t *w, size_t nw, size_t *out_nw, int *split_loops, char *err, size_t errn) {
#define FAIL(...) do { if (err && errn) snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    enum { OpConstantNull_ = 46, OpIAdd_ = 128, OpULessThan_ = 176, SCFunction_ = 7, MAX_PQ_LOOPS = 64 };
    if (err && errn) err[0] = 0;
    if (split_loops) *split_loops = 0;
    if (nw < 5 || w[0] != 0x07230203u) return NULL;
    uint32_t bound = w[3];
    if (bound < 8 || bound > 500000) return NULL;

    uint8_t *is_c0 = NULL, *is_c1 = NULL, *is_c4096 = NULL, *is_fn_u32 = NULL;
    uint32_t *lbl_pos = NULL, *lbl_end = NULL;
    uint32_t *load_var = NULL, *load_pos = NULL, *add_var = NULL, *add_ld_pos = NULL, *store_pos_by_val = NULL;
    uint16_t *var_loops = NULL;
    vec_t o = {0};

    is_c0 = calloc(bound, 1); is_c1 = calloc(bound, 1); is_c4096 = calloc(bound, 1); is_fn_u32 = calloc(bound, 1);
    lbl_pos = calloc(bound, 4); lbl_end = calloc(bound, 4);
    load_var = calloc(bound, 4); load_pos = calloc(bound, 4); add_var = calloc(bound, 4); add_ld_pos = calloc(bound, 4); store_pos_by_val = calloc(bound, 4);
    var_loops = calloc(bound, 2);
    if (!is_c0 || !is_c1 || !is_c4096 || !is_fn_u32 || !lbl_pos || !lbl_end || !load_var || !load_pos || !add_var || !add_ld_pos || !store_pos_by_val || !var_loops)
        FAIL("out of memory");

    uint32_t t_u32 = 0, t_bool = 0, p_fn_u32 = 0, main_fn = 0, c0_id = 0;
    size_t main_start = 0, main_end = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad instruction at word %zu", i);
        if (op == OpEntryPoint && len >= 3 && !main_fn) main_fn = w[i + 2];
        else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32 && w[i + 3] == 0) t_u32 = w[i + 1];
        else if (op == OpTypeBool && len >= 2) t_bool = w[i + 1];
        else if (op == OpTypePointer && len >= 4 && w[i + 2] == SCFunction_ && t_u32 && w[i + 3] == t_u32) p_fn_u32 = w[i + 1];
        else if (op == OpConstant && len >= 4 && t_u32 && w[i + 1] == t_u32 && w[i + 2] < bound) {
            if (w[i + 3] == 0) { is_c0[w[i + 2]] = 1; if (!c0_id) c0_id = w[i + 2]; }
            else if (w[i + 3] == 1) is_c1[w[i + 2]] = 1;
            else if (w[i + 3] == 4096) is_c4096[w[i + 2]] = 1;
        } else if (op == OpConstantNull_ && len >= 3 && t_u32 && w[i + 1] == t_u32 && w[i + 2] < bound) {
            is_c0[w[i + 2]] = 1; if (!c0_id) c0_id = w[i + 2];
        } else if (op == OpFunction && len >= 3 && w[i + 2] == main_fn && main_fn) {
            main_start = i;
        } else if (op == OpFunctionEnd && main_start && !main_end) {
            main_end = i;
            break;
        }
        i += len;
    }
    if (!main_start || !main_end || !t_u32 || !t_bool || !p_fn_u32 || !c0_id) goto nothing;

    // Pass 2: record block ranges, Function uint vars, OpLoopMerge headers, and guard patterns inside main()
    typedef struct {
        uint32_t hdr_lbl, merge_lbl, cont_lbl;
        size_t hdr_pos, merge_pos, cont_pos, cont_end;
        uint32_t gvar, new_var;
        size_t ld_pos, st_pos;
        size_t insert_reset_pos;
        int entry_cnt;
    } pq_loop_t;
    pq_loop_t loops[MAX_PQ_LOOPS];
    int nloops = 0;

    size_t entry_var_pos = 0;
    uint32_t cur_lbl = 0;
    int seen_entry_lbl = 0;
    for (size_t i = main_start; i < main_end;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op == OpLabel && len >= 2 && w[i + 1] < bound) {
            if (cur_lbl) lbl_end[cur_lbl] = (uint32_t)i;
            cur_lbl = w[i + 1];
            lbl_pos[cur_lbl] = (uint32_t)i;
            if (!seen_entry_lbl) seen_entry_lbl = 1;
        } else if (seen_entry_lbl == 1) {
            if (op == OpVariable && len >= 4 && w[i + 3] == SCFunction_ && w[i + 2] < bound) {
                if (w[i + 1] == p_fn_u32) is_fn_u32[w[i + 2]] = 1;
            } else if (op != OpFunction && op != OpFunctionParameter) {
                entry_var_pos = i;
                seen_entry_lbl = 2;
            }
        }
        if (op == OpLoopMerge && len >= 3 && cur_lbl && w[i + 1] < bound && w[i + 2] < bound && nloops < MAX_PQ_LOOPS) {
            loops[nloops++] = (pq_loop_t){
                .hdr_lbl = cur_lbl, .merge_lbl = w[i + 1], .cont_lbl = w[i + 2],
                .hdr_pos = lbl_pos[cur_lbl]
            };
        }
        i += len;
    }
    if (cur_lbl) lbl_end[cur_lbl] = (uint32_t)main_end;
    if (!entry_var_pos || nloops < 2) goto nothing;

    // Resolve merge/cont block bounds
    for (int k = 0; k < nloops; k++) {
        loops[k].merge_pos = lbl_pos[loops[k].merge_lbl];
        loops[k].cont_pos = lbl_pos[loops[k].cont_lbl];
        loops[k].cont_end = lbl_end[loops[k].cont_lbl];
    }

    // Match guard pattern inside each loop's continue block
    for (int k = 0; k < nloops; k++) {
        size_t cs = loops[k].cont_pos, ce = loops[k].cont_end;
        if (!cs || ce <= cs || loops[k].merge_pos <= loops[k].hdr_pos) continue;
        for (size_t i = cs; i < ce;) {
            uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
            if (op == OpLoad && len >= 4 && w[i + 1] == t_u32 && w[i + 2] < bound && w[i + 3] < bound && is_fn_u32[w[i + 3]]) {
                load_var[w[i + 2]] = w[i + 3];
                load_pos[w[i + 2]] = (uint32_t)i;
            } else if (op == OpIAdd_ && len >= 5 && w[i + 1] == t_u32 && w[i + 2] < bound && w[i + 3] < bound && w[i + 4] < bound) {
                uint32_t a = w[i + 3], b = w[i + 4];
                if (load_var[a] && is_c1[b]) { add_var[w[i + 2]] = load_var[a]; add_ld_pos[w[i + 2]] = load_pos[a]; }
                else if (load_var[b] && is_c1[a]) { add_var[w[i + 2]] = load_var[b]; add_ld_pos[w[i + 2]] = load_pos[b]; }
            } else if (op == OpStore && len >= 3 && w[i + 1] < bound && w[i + 2] < bound && add_var[w[i + 2]] == w[i + 1]) {
                store_pos_by_val[w[i + 2]] = (uint32_t)i;
            } else if (op == OpULessThan_ && len >= 5 && w[i + 1] == t_bool && w[i + 3] < bound && w[i + 4] < bound &&
                       is_c4096[w[i + 4]] && add_var[w[i + 3]] && store_pos_by_val[w[i + 3]]) {
                uint32_t gv = add_var[w[i + 3]];
                if (!loops[k].gvar) {
                    loops[k].gvar = gv;
                    loops[k].ld_pos = add_ld_pos[w[i + 3]];
                    loops[k].st_pos = store_pos_by_val[w[i + 3]];
                    var_loops[gv]++;
                }
            }
            i += len;
        }
    }

    // Keep only loops whose guard variable is shared across >= 2 loops
    int active[MAX_PQ_LOOPS];
    int nactive = 0;
    for (int k = 0; k < nloops; k++) {
        if (loops[k].gvar && var_loops[loops[k].gvar] >= 2) active[nactive++] = k;
    }
    if (nactive < 2) goto nothing;

    // Find every branch in main() targeting each active loop's header (outside [hdr_pos, merge_pos])
    size_t prev_pos = 0;
    uint32_t prev_op = 0;
    for (size_t i = main_start; i < main_end;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op == OpBranch && len >= 2) {
            uint32_t tgt = w[i + 1];
            for (int a = 0; a < nactive; a++) {
                pq_loop_t *lp = &loops[active[a]];
                if (tgt == lp->hdr_lbl && !(i >= lp->hdr_pos && i < lp->merge_pos)) {
                    lp->entry_cnt++;
                    lp->insert_reset_pos = (prev_op == OpLoopMerge || prev_op == OpSelectionMerge) ? prev_pos : i;
                }
            }
        } else if (op == OpBranchConditional && len >= 4) {
            uint32_t t1 = w[i + 2], t2 = w[i + 3];
            for (int a = 0; a < nactive; a++) {
                pq_loop_t *lp = &loops[active[a]];
                if ((t1 == lp->hdr_lbl || t2 == lp->hdr_lbl) && !(i >= lp->hdr_pos && i < lp->merge_pos))
                    lp->entry_cnt += 2; // refuse conditional entry without pre-header
            }
        } else if (op == OpSwitch && len >= 3) {
            for (uint32_t s = 2; s < len; s += (s == 2 ? 2u : 2u)) {
                uint32_t tgt = w[i + s];
                for (int a = 0; a < nactive; a++) {
                    pq_loop_t *lp = &loops[active[a]];
                    if (tgt == lp->hdr_lbl && !(i >= lp->hdr_pos && i < lp->merge_pos))
                        lp->entry_cnt += 2;
                }
                if (s == 2) s--; // default is at +2, pairs start at +3 (lit, lbl at +4)
            }
        }
        prev_pos = i; prev_op = op;
        i += len;
    }

    // Require every active loop to have a clean single unconditional OpBranch entry
    int valid_active[MAX_PQ_LOOPS];
    int nvalid = 0;
    for (int a = 0; a < nactive; a++) {
        pq_loop_t *lp = &loops[active[a]];
        if (lp->entry_cnt == 1 && lp->insert_reset_pos > entry_var_pos)
            valid_active[nvalid++] = active[a];
    }
    if (nvalid < 2) goto nothing;

    // Assign a dedicated variable ID to each valid loop (keep original gvar for the first one per gvar, allocate fresh IDs for the rest)
    uint32_t nb = bound;
    uint32_t new_vars[MAX_PQ_LOOPS];
    int n_new_vars = 0;
    uint8_t *kept_orig = calloc(bound, 1);
    if (!kept_orig) FAIL("out of memory");
    for (int v = 0; v < nvalid; v++) {
        pq_loop_t *lp = &loops[valid_active[v]];
        if (!kept_orig[lp->gvar]) {
            kept_orig[lp->gvar] = 1;
            lp->new_var = lp->gvar;
        } else {
            lp->new_var = nb++;
            new_vars[n_new_vars++] = lp->new_var;
        }
    }
    free(kept_orig);

    // Pass 3: emit rewritten SPIR-V
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (i == entry_var_pos) {
            for (int v = 0; v < n_new_vars; v++) {
                uint32_t decl[4] = {4u << 16 | OpVariable, p_fn_u32, new_vars[v], SCFunction_};
                if (!put_n(&o, decl, 4)) FAIL("out of memory");
            }
            for (int v = 0; v < n_new_vars; v++) {
                uint32_t init[3] = {3u << 16 | OpStore, new_vars[v], c0_id};
                if (!put_n(&o, init, 3)) FAIL("out of memory");
            }
        }
        // Emit zero-reset store right before each loop's entry branch
        for (int v = 0; v < nvalid; v++) {
            pq_loop_t *lp = &loops[valid_active[v]];
            if (i == lp->insert_reset_pos) {
                uint32_t rst[3] = {3u << 16 | OpStore, lp->new_var, c0_id};
                if (!put_n(&o, rst, 3)) FAIL("out of memory");
            }
        }
        // Rewrite continue-block OpLoad / OpStore to the loop's dedicated guard variable
        int patched = 0;
        if (op == OpLoad || op == OpStore) {
            for (int v = 0; v < nvalid; v++) {
                pq_loop_t *lp = &loops[valid_active[v]];
                if (op == OpLoad && i == lp->ld_pos) {
                    if (!put_n(&o, w + i, len)) FAIL("out of memory");
                    o.w[o.n - len + 3] = lp->new_var;
                    patched = 1;
                    break;
                }
                if (op == OpStore && i == lp->st_pos) {
                    if (!put_n(&o, w + i, len)) FAIL("out of memory");
                    o.w[o.n - len + 1] = lp->new_var;
                    patched = 1;
                    break;
                }
            }
        }
        if (!patched && !put_n(&o, w + i, len)) FAIL("out of memory");
        i += len;
    }
    o.w[3] = nb;
    if (split_loops) *split_loops = nvalid;
    if (out_nw) *out_nw = o.n;
    free(is_c0); free(is_c1); free(is_c4096); free(is_fn_u32);
    free(lbl_pos); free(lbl_end); free(load_var); free(load_pos); free(add_var); free(add_ld_pos); free(store_pos_by_val); free(var_loops);
    return o.w;
nothing:
    free(is_c0); free(is_c1); free(is_c4096); free(is_fn_u32);
    free(lbl_pos); free(lbl_end); free(load_var); free(load_pos); free(add_var); free(add_ld_pos); free(store_pos_by_val); free(var_loops);
    return NULL;
fail:
    free(is_c0); free(is_c1); free(is_c4096); free(is_fn_u32);
    free(lbl_pos); free(lbl_end); free(load_var); free(load_pos); free(add_var); free(add_ld_pos); free(store_pos_by_val); free(var_loops);
    free(o.w);
    return NULL;
#undef FAIL
}

// vka_spv_pq_idle_cap: adds a subgroup-uniform consecutive-idle-poll exit guard to the outer
// persistent-queue compute loop while leaving the 4096 total-work cap intact.
// Enforces OpExecutionMode LocalSize X*Y*Z <= max_wg_size (effective minimum subgroup size) so
// Subgroup == Workgroup (zero risk of intra-workgroup barrier deadlock), combines all 4 words of
// OpGroupNonUniformBallot (up to 128 lanes), and resets the idle counter on every iteration where
// any lane processes a root batch, pops a non-zero ring item (OpAtomicUMin != 0), pushes a child
// item (OpAtomicCompareExchange), executes an inner work-loop iteration (marked in each inner
// loop's continue block rather than its pre-test OpLoopMerge header, which idle polls enter
// unconditionally before testing for work and breaking to merge), or retires active_workers.
// Returns a malloc'd rewritten module (*out_nw words, *work_sites > 0), or NULL when not applicable.
uint32_t *vka_spv_pq_idle_cap(const uint32_t *w, size_t nw, uint32_t max_idle, uint32_t max_wg_size, size_t *out_nw, int *work_sites, char *err, size_t errn) {
#define FAIL(...) do { if (err && errn) snprintf(err, errn, __VA_ARGS__); goto fail; } while (0)
    enum {
        OpExecutionMode_ = 16, OpCapability_ = 17,
        ExecModeLocalSize_ = 17, ExecModeLocalSizeId_ = 38,
        CapGroupNonUniformBallot_ = 64,
        OpTypeVector_ = 23, OpConstantNull_ = 46,
        OpCompositeExtract_ = 81, OpIAdd_ = 128, OpLogicalAnd_ = 167, OpSelect_ = 169,
        OpINotEqual_ = 171, OpULessThan_ = 176, OpBitwiseOr_ = 197,
        OpAtomicIAdd_ = 234, OpAtomicUMin_ = 237, OpAtomicOr_ = 241,
        OpGroupNonUniformBallot_ = 339,
        SCFunction_ = 7, EMGLCompute_ = 5
    };
    if (err && errn) err[0] = 0;
    if (out_nw) *out_nw = 0;
    if (work_sites) *work_sites = 0;
    if (!w || nw < 5 || w[0] != 0x07230203u || max_idle < 16u || max_idle >= 4096u || !max_wg_size) return NULL;
    if (max_wg_size > 128u) max_wg_size = 128u;
    uint32_t bound = w[3];
    if (bound < 4 || bound > (1u << 22)) return NULL;

    vec_t o = {0};
    uint32_t *lbl_pos = calloc(bound, sizeof(uint32_t));
    uint32_t *lbl_end = calloc(bound, sizeof(uint32_t));
    uint8_t *mark_before = calloc(nw, 1);  // emit OpStore %v_work %c1 before instruction word index
    uint8_t *mark_umin = calloc(nw, 1);    // emit branchless non-zero check after OpAtomicUMin
    if (!lbl_pos || !lbl_end || !mark_before || !mark_umin) FAIL("out of memory");

    int has_ballot_cap = 0, has_local_size = 0, bad_local_size = 0;
    uint64_t wg_size = 0;
    uint32_t t_bool = 0, t_u32 = 0, t_v4u = 0, p_fn_u32 = 0;
    uint32_t c0_id = 0, c1_id = 0, c3_id = 0;
    uint32_t main_fn = 0;
    size_t first_fn = nw, main_start = 0, main_end = 0;

    // Pass 1: header, types, constants, entry point, LocalSize
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (!len || i + len > nw) FAIL("bad SPIR-V instruction at word %zu", i);
        if (op == OpCapability_ && len >= 2 && w[i + 1] == CapGroupNonUniformBallot_) has_ballot_cap = 1;
        else if (op == OpEntryPoint && len >= 3 && w[i + 1] == EMGLCompute_) {
            if (!main_fn) main_fn = w[i + 2];
        } else if (op == OpExecutionMode_ && len >= 3 && main_fn && w[i + 1] == main_fn) {
            if (w[i + 2] == ExecModeLocalSize_ && len >= 6) {
                uint64_t lx = w[i + 3], ly = w[i + 4], lz = w[i + 5];
                if (!lx || !ly || !lz || lx > 1024 || ly > 1024 || lz > 1024) bad_local_size = 1;
                else { wg_size = lx * ly * lz; has_local_size = 1; }
            } else if (w[i + 2] == ExecModeLocalSizeId_) {
                bad_local_size = 1;
            }
        } else if (op == OpTypeBool && len >= 2) {
            t_bool = w[i + 1];
        } else if (op == OpTypeInt && len >= 4 && w[i + 2] == 32 && w[i + 3] == 0) {
            t_u32 = w[i + 1];
        } else if (op == OpTypeVector_ && len >= 4 && t_u32 && w[i + 2] == t_u32 && w[i + 3] == 4) {
            t_v4u = w[i + 1];
        } else if (op == OpTypePointer && len >= 4 && w[i + 2] == SCFunction_ && t_u32 && w[i + 3] == t_u32) {
            p_fn_u32 = w[i + 1];
        } else if (op == OpConstant && len >= 4 && t_u32 && w[i + 1] == t_u32 && w[i + 2] < bound) {
            if (w[i + 3] == 0 && !c0_id) c0_id = w[i + 2];
            else if (w[i + 3] == 1 && !c1_id) c1_id = w[i + 2];
            else if (w[i + 3] == 3 && !c3_id) c3_id = w[i + 2];
        } else if (op == OpConstantNull_ && len >= 3 && t_u32 && w[i + 1] == t_u32 && w[i + 2] < bound) {
            if (!c0_id) c0_id = w[i + 2];
        } else if (op == OpFunction && len >= 5) {
            if (first_fn == nw) first_fn = i;
            if (w[i + 2] == main_fn) main_start = i;
        } else if (op == OpFunctionEnd && main_start && !main_end) {
            main_end = i;
        }
        i += len;
    }
    if (!has_ballot_cap || !has_local_size || bad_local_size || !wg_size || wg_size > (uint64_t)max_wg_size ||
        !main_fn || !main_start || !main_end || !t_bool || !t_u32 || !t_v4u || !p_fn_u32 || !c0_id || !c1_id)
        goto nothing;

    // Pass 2: index blocks and loops in main()
    enum { MAX_LOOPS = 64 };
    typedef struct { uint32_t hdr_lbl, mrg_lbl, cnt_lbl; uint32_t hdr_pos, mrg_pos, cnt_pos, cnt_end, lm_pos; } loop_t;
    loop_t loops[MAX_LOOPS];
    int nloops = 0;
    uint32_t cur_lbl = 0;
    size_t entry_var_pos = 0;
    int seen_entry_lbl = 0;
    for (size_t i = main_start; i < main_end;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op == OpLabel && len >= 2 && w[i + 1] < bound) {
            if (cur_lbl) lbl_end[cur_lbl] = (uint32_t)i;
            cur_lbl = w[i + 1];
            lbl_pos[cur_lbl] = (uint32_t)i;
            if (!seen_entry_lbl) seen_entry_lbl = 1;
        } else if (seen_entry_lbl == 1) {
            if (op != OpVariable && op != OpFunction && op != OpFunctionParameter) {
                entry_var_pos = i;
                seen_entry_lbl = 2;
            }
        }
        if (op == OpLoopMerge && len >= 3 && cur_lbl && w[i + 1] < bound && w[i + 2] < bound && nloops < MAX_LOOPS) {
            loops[nloops++] = (loop_t){ cur_lbl, w[i + 1], w[i + 2], lbl_pos[cur_lbl], 0, 0, 0, (uint32_t)i };
        }
        i += len;
    }
    if (cur_lbl) lbl_end[cur_lbl] = (uint32_t)main_end;
    if (!entry_var_pos || nloops < 2) goto nothing;
    for (int k = 0; k < nloops; k++) {
        loops[k].mrg_pos = lbl_pos[loops[k].mrg_lbl];
        loops[k].cnt_pos = lbl_pos[loops[k].cnt_lbl];
        loops[k].cnt_end = lbl_end[loops[k].cnt_lbl];
    }

    // Identify the outer persistent-queue loop: >= 2 OpAtomicOr, >= 1 OpAtomicUMin, >= 1 OpAtomicCompareExchange, >= 1 inner OpLoopMerge
    int outer_idx = -1;
    size_t or2_pos = 0, umin_first_pos = 0, last_iadd_pos = 0;
    for (int k = 0; k < nloops; k++) {
        if (!loops[k].cnt_pos || loops[k].cnt_end <= loops[k].cnt_pos || loops[k].mrg_pos <= loops[k].hdr_pos) continue;
        int n_or = 0, n_umin = 0, n_cas = 0, n_inner = 0;
        size_t t_or2 = 0, t_umin = 0, t_last_iadd = 0;
        for (size_t i = loops[k].hdr_pos; i < loops[k].mrg_pos;) {
            uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
            if (op == OpAtomicOr_) { n_or++; if (n_or == 2) t_or2 = i; }
            else if (op == OpAtomicUMin_) { n_umin++; if (!t_umin) t_umin = i; }
            else if (op == OpAtomicCompareExchange) n_cas++;
            else if (op == OpAtomicIAdd_) t_last_iadd = i;
            else if (op == OpLoopMerge && i != loops[k].lm_pos) n_inner++;
            i += len;
        }
        if (n_or >= 2 && n_umin >= 1 && n_cas >= 1 && n_inner >= 1) {
            // Check idempotency: continue block must not already contain OpGroupNonUniformBallot
            int already = 0;
            for (size_t i = loops[k].cnt_pos; i < loops[k].cnt_end;) {
                uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
                if (op == OpGroupNonUniformBallot_) { already = 1; break; }
                i += len;
            }
            if (already) goto nothing;
            outer_idx = k; or2_pos = t_or2; umin_first_pos = t_umin; last_iadd_pos = t_last_iadd;
            break;
        }
    }
    if (outer_idx < 0) goto nothing;
    loop_t *ol = &loops[outer_idx];

    // Verify continue block ends with OpBranchConditional %orig_cond %hdr %mrg
    size_t cont_bc_pos = 0;
    uint32_t orig_cond = 0;
    for (size_t i = ol->cnt_pos; i < ol->cnt_end;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op == OpBranchConditional && len >= 4 && w[i + 2] == ol->hdr_lbl && w[i + 3] == ol->mrg_lbl) {
            cont_bc_pos = i;
            orig_cond = w[i + 1];
        }
        i += len;
    }
    if (!cont_bc_pos || !orig_cond) goto nothing;

    // Find single unconditional pre-header OpBranch to outer loop header
    int entry_cnt = 0;
    size_t insert_reset_pos = 0, prev_pos = 0;
    uint32_t prev_op = 0;
    for (size_t i = main_start; i < main_end;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op == OpBranch && len >= 2 && w[i + 1] == ol->hdr_lbl && !(i >= ol->hdr_pos && i < ol->mrg_pos)) {
            entry_cnt++;
            insert_reset_pos = (prev_op == OpLoopMerge || prev_op == OpSelectionMerge) ? prev_pos : i;
        } else if (op == OpBranchConditional && len >= 4 && (w[i + 2] == ol->hdr_lbl || w[i + 3] == ol->hdr_lbl) && !(i >= ol->hdr_pos && i < ol->mrg_pos)) {
            entry_cnt += 2;
        }
        prev_pos = i; prev_op = op;
        i += len;
    }
    if (entry_cnt != 1 || insert_reset_pos <= entry_var_pos) goto nothing;

    // Find insertion point at top of outer loop header (right after OpLabel + any OpPhi, before OpLoopMerge)
    size_t hdr_reset_work_pos = 0;
    for (size_t i = ol->hdr_pos; i < lbl_end[ol->hdr_lbl];) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op != OpLabel && op != OpPhi) { hdr_reset_work_pos = i; break; }
        i += len;
    }
    if (!hdr_reset_work_pos) goto nothing;

    // Collect ALL real-work progress sites inside [ol->hdr_pos, ol->mrg_pos):
    int nsites = 0;
    // (1) All OpAtomicCompareExchange (ring pushes), (3) OpAtomicUMin (branchless != 0)
    for (size_t i = ol->hdr_pos; i < ol->mrg_pos;) {
        uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
        if (op == OpAtomicCompareExchange) {
            mark_before[i] = 1; nsites++;
        } else if (op == OpAtomicUMin_ && len >= 4 && w[i + 1] == t_u32) {
            mark_umin[i] = 1; nsites++;
        }
        i += len;
    }
    // (2) Continue blocks of inner loops inside [ol->hdr_pos, ol->mrg_pos):
    //     reached ONLY when an inner loop executes a real work iteration, never when an
    //     unconditional pre-test `while (any_lane_has_work)` header tests false on an idle poll
    //     and breaks straight to its merge block.
    for (int k = 0; k < nloops; k++) {
        if (k == outer_idx) continue;
        if (loops[k].hdr_pos <= ol->hdr_pos || loops[k].mrg_pos >= ol->mrg_pos) continue;
        if (!loops[k].cnt_pos || loops[k].cnt_end <= loops[k].cnt_pos) continue;
        if (loops[k].cnt_pos <= ol->hdr_pos || loops[k].cnt_pos >= ol->mrg_pos) continue;
        if (loops[k].cnt_pos == loops[k].hdr_pos || loops[k].cnt_pos == ol->cnt_pos) continue;
        for (size_t j = loops[k].cnt_pos; j < loops[k].cnt_end;) {
            uint32_t jop = w[j] & 0xffffu, jlen = w[j] >> 16;
            if (!jlen || j + jlen > loops[k].cnt_end) break;
            if (jop != OpLabel && jop != OpPhi) {
                if (!mark_before[j]) { mark_before[j] = 1; nsites++; }
                break;
            }
            j += jlen;
        }
    }
    // (4) Last OpAtomicIAdd inside outer loop (active_workers -= 1 retirement)
    if (last_iadd_pos && !mark_before[last_iadd_pos]) {
        mark_before[last_iadd_pos] = 1; nsites++;
    }
    // (5) Root-batch branch right after the 2nd OpAtomicOr exit check: marking b1 (the
    //     `root_id < total_roots` true target of post_lbl) guarantees any WG holding root
    //     items / active_workers never counts as idle, while idle WGs take the false target.
    if (or2_pos && umin_first_pos > or2_pos) {
        size_t exit_end = 0;
        for (size_t i = or2_pos; i < umin_first_pos;) {
            uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
            if ((op == OpBranch && len >= 2 && w[i + 1] == ol->mrg_lbl) || op == OpReturn) {
                exit_end = i + len;
                break;
            }
            i += len;
        }
        // Follow post-exit block -> true target b1 (root-batch branch)
        if (exit_end && exit_end < umin_first_pos && (w[exit_end] & 0xffffu) == OpLabel) {
            uint32_t post_lbl = w[exit_end + 1];
            uint32_t b1 = 0;
            for (size_t i = lbl_pos[post_lbl]; i < lbl_end[post_lbl];) {
                uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
                if (op == OpBranchConditional && len >= 4) { b1 = w[i + 2]; break; }
                i += len;
            }
            if (b1 && b1 < bound && lbl_pos[b1] > exit_end && lbl_pos[b1] < umin_first_pos) {
                for (size_t i = lbl_pos[b1]; i < lbl_end[b1];) {
                    uint32_t op = w[i] & 0xffffu, len = w[i] >> 16;
                    if (op != OpLabel && op != OpPhi) {
                        if (!mark_before[i]) { mark_before[i] = 1; nsites++; }
                        break;
                    }
                    i += len;
                }
            }
        }
    }
    if (nsites < 3) goto nothing;

    // Allocate fresh IDs
    uint32_t nb = bound;
    uint32_t mk_c3 = c3_id ? 0 : nb++;
    if (!c3_id) c3_id = mk_c3;
    uint32_t c_max_idle = nb++;
    uint32_t v_idle = nb++, v_work = nb++;
    // Continue block temporaries (combine all 4 ballot words: covers up to 128-lane subgroups)
    uint32_t id_dw_v = nb++, id_dw_b = nb++, id_dw_bal = nb++;
    uint32_t id_dw_x = nb++, id_dw_y = nb++, id_dw_z = nb++, id_dw_w = nb++;
    uint32_t id_dw_or0 = nb++, id_dw_or1 = nb++, id_dw_or = nb++, id_dw_any = nb++;
    uint32_t id_ic_old = nb++, id_ic_inc = nb++, id_ic_nxt = nb++;
    uint32_t id_ic_ok = nb++, id_new_c = nb++;

    // Pass 3: emit rewritten SPIR-V
    if (!put_n(&o, w, 5)) FAIL("out of memory");
    for (size_t i = 5; i < nw;) {
        uint32_t len = w[i] >> 16;
        if (i == first_fn) {
            if (mk_c3) {
                uint32_t cc[4] = {4u << 16 | OpConstant, t_u32, mk_c3, 3u};
                if (!put_n(&o, cc, 4)) FAIL("out of memory");
            }
            uint32_t cm[4] = {4u << 16 | OpConstant, t_u32, c_max_idle, max_idle};
            if (!put_n(&o, cm, 4)) FAIL("out of memory");
        }
        if (i == entry_var_pos) {
            uint32_t decls[] = {
                4u << 16 | OpVariable, p_fn_u32, v_idle, SCFunction_,
                4u << 16 | OpVariable, p_fn_u32, v_work, SCFunction_,
                3u << 16 | OpStore, v_idle, c0_id,
                3u << 16 | OpStore, v_work, c0_id,
            };
            if (!put_n(&o, decls, sizeof decls / 4)) FAIL("out of memory");
        }
        if (i == insert_reset_pos) {
            uint32_t rst[3] = {3u << 16 | OpStore, v_idle, c0_id};
            if (!put_n(&o, rst, 3)) FAIL("out of memory");
        }
        if (i == hdr_reset_work_pos) {
            uint32_t clr[3] = {3u << 16 | OpStore, v_work, c0_id};
            if (!put_n(&o, clr, 3)) FAIL("out of memory");
        }
        if (mark_before[i]) {
            uint32_t mk[3] = {3u << 16 | OpStore, v_work, c1_id};
            if (!put_n(&o, mk, 3)) FAIL("out of memory");
        }
        if (i == cont_bc_pos) {
            uint32_t chk[] = {
                4u << 16 | OpLoad, t_u32, id_dw_v, v_work,
                5u << 16 | OpINotEqual_, t_bool, id_dw_b, id_dw_v, c0_id,
                5u << 16 | OpGroupNonUniformBallot_, t_v4u, id_dw_bal, c3_id, id_dw_b,
                5u << 16 | OpCompositeExtract_, t_u32, id_dw_x, id_dw_bal, 0u,
                5u << 16 | OpCompositeExtract_, t_u32, id_dw_y, id_dw_bal, 1u,
                5u << 16 | OpCompositeExtract_, t_u32, id_dw_z, id_dw_bal, 2u,
                5u << 16 | OpCompositeExtract_, t_u32, id_dw_w, id_dw_bal, 3u,
                5u << 16 | OpBitwiseOr_, t_u32, id_dw_or0, id_dw_x, id_dw_y,
                5u << 16 | OpBitwiseOr_, t_u32, id_dw_or1, id_dw_z, id_dw_w,
                5u << 16 | OpBitwiseOr_, t_u32, id_dw_or, id_dw_or0, id_dw_or1,
                5u << 16 | OpINotEqual_, t_bool, id_dw_any, id_dw_or, c0_id,
                4u << 16 | OpLoad, t_u32, id_ic_old, v_idle,
                5u << 16 | OpIAdd_, t_u32, id_ic_inc, id_ic_old, c1_id,
                6u << 16 | OpSelect_, t_u32, id_ic_nxt, id_dw_any, c0_id, id_ic_inc,
                3u << 16 | OpStore, v_idle, id_ic_nxt,
                5u << 16 | OpULessThan_, t_bool, id_ic_ok, id_ic_nxt, c_max_idle,
                5u << 16 | OpLogicalAnd_, t_bool, id_new_c, orig_cond, id_ic_ok,
                4u << 16 | OpBranchConditional, id_new_c, ol->hdr_lbl, ol->mrg_lbl,
            };
            if (!put_n(&o, chk, sizeof chk / 4)) FAIL("out of memory");
            i += len;
            continue;
        }
        if (!put_n(&o, w + i, len)) FAIL("out of memory");
        if (mark_umin[i]) {
            uint32_t val_id = w[i + 2];
            uint32_t id_nz = nb++, id_ow = nb++, id_nw = nb++;
            uint32_t um[] = {
                5u << 16 | OpINotEqual_, t_bool, id_nz, val_id, c0_id,
                4u << 16 | OpLoad, t_u32, id_ow, v_work,
                6u << 16 | OpSelect_, t_u32, id_nw, id_nz, c1_id, id_ow,
                3u << 16 | OpStore, v_work, id_nw,
            };
            if (!put_n(&o, um, sizeof um / 4)) FAIL("out of memory");
        }
        i += len;
    }
    o.w[3] = nb;
    if (work_sites) *work_sites = nsites;
    if (out_nw) *out_nw = o.n;
    free(lbl_pos); free(lbl_end); free(mark_before); free(mark_umin);
    return o.w;
nothing:
    free(lbl_pos); free(lbl_end); free(mark_before); free(mark_umin);
    return NULL;
fail:
    free(lbl_pos); free(lbl_end); free(mark_before); free(mark_umin);
    free(o.w);
    return NULL;
#undef FAIL
}

// Rewrites read-only gmem_map lookup helpers (Form A vk_android_spv and Form B GlobalToStorage)
// to index direct_entry (DMSH_GMEM_MAP_ENTRIES) in O(1), eliminating the binary-search loop
// while preserving strict [va_lo, va_hi) OOB safety and leaving all write/atomic helpers untouched.
uint32_t *vka_spv_gmem_direct_ex(const uint32_t *w, size_t nw, uint32_t gm_set, uint32_t gm_binding, uint32_t direct_entry, int bypass_cached, size_t *out_nw, int *rewritten, int *cached_bypassed, char *err, size_t errn) {
    enum {
        GD_OpEntryPoint = 15, GD_OpTypeVoid = 19, GD_OpTypeBool = 20, GD_OpTypeInt = 21,
        GD_OpTypePointer = 32, GD_OpConstantTrue = 41, GD_OpConstantFalse = 42, GD_OpConstant = 43,
        GD_OpFunction = 54, GD_OpFunctionEnd = 56, GD_OpVariable = 59, GD_OpLoad = 61, GD_OpStore = 62,
        GD_OpAccessChain = 65, GD_OpInBoundsAC = 66, GD_OpDecorate = 71, GD_OpCompositeConstruct = 80,
        GD_OpCompositeExtract = 81, GD_OpCopyObject = 83, GD_OpConvertUToPtr = 120, GD_OpBitcast = 124,
        GD_OpIAdd = 128, GD_OpISub = 130, GD_OpIMul = 132, GD_OpUAddCarry = 149, GD_OpUSubBorrow = 150,
        GD_OpLogicalOr = 166, GD_OpLogicalAnd = 167, GD_OpLogicalNot = 168, GD_OpSelect = 169,
        GD_OpIEqual = 170, GD_OpINotEqual = 171, GD_OpUGreaterThan = 172, GD_OpUGreaterThanEqual = 174,
        GD_OpULessThan = 176, GD_OpULessThanEqual = 178, GD_OpShiftRightLogical = 194,
        GD_OpShiftLeftLogical = 196, GD_OpBitwiseOr = 197, GD_OpBitwiseXor = 198, GD_OpBitwiseAnd = 199,
        GD_OpAtomicMin = 227, GD_OpAtomicMax = 240,
        GD_OpPhi = 245, GD_OpLoopMerge = 246, GD_OpSelectionMerge = 247,
        GD_OpLabel = 248, GD_OpBranch = 249, GD_OpBranchConditional = 250,
        GD_DecBinding = 33, GD_DecDescSet = 34,
        GD_SCPrivate = 6, GD_SCFunction = 7,
    };
    typedef struct { size_t word_idx; uint32_t val; int kind; } gd_patch;
    // kind 0: set word[word_idx] = val; kind 1: set word[word_idx] = c_true; kind 2: c_false;
    // kind 3: c_i32_dir; kind 4: c_u32_dir; kind 5: replace 4-word OpLoad with OpCopyObject t_u32 res c_u32_dir;
    // kind 6: set word[word_idx] = c_u32_zero (keeps shared Private last-entry var valid for any unrewritten write helper)

    if (out_nw) *out_nw = 0;
    if (rewritten) *rewritten = 0;
    if (cached_bypassed) *cached_bypassed = 0;
    if (err && errn) err[0] = 0;
    if (!w || nw < 5 || w[0] != 0x07230203u) return NULL;
    uint32_t bound = w[3];
    if (bound < 8 || bound > (1u << 22)) return NULL;

    uint32_t *dec_set = calloc(bound, sizeof(uint32_t));
    uint32_t *dec_bind = calloc(bound, sizeof(uint32_t));
    uint8_t *has_bind = calloc(bound, 1);
    uint8_t *is_gm_var = calloc(bound, 1);
    uint8_t *is_priv_u32_ptr_ty = calloc(bound, 1);
    uint8_t *is_fn_bool_ptr_ty = calloc(bound, 1);
    uint8_t *is_priv_u32_var = calloc(bound, 1);
    uint8_t *psb_ptr = calloc(bound, 1);
    uint32_t *lbl_pos = calloc(bound, sizeof(uint32_t));
    uint32_t *lbl_end = calloc(bound, sizeof(uint32_t));
    gd_patch *patches = NULL;
    size_t npatches = 0, cpatches = 0;
    uint32_t *out = NULL;
    if (!dec_set || !dec_bind || !has_bind || !is_gm_var || !is_priv_u32_ptr_ty ||
        !is_fn_bool_ptr_ty || !is_priv_u32_var || !psb_ptr || !lbl_pos || !lbl_end) {
        if (err && errn) snprintf(err, errn, "out of memory");
        goto done;
    }

    uint32_t entry_fn = 0, t_void = 0, t_bool = 0, t_i32 = 0, t_u32 = 0;
    uint32_t c_true = 0, c_false = 0, c_i32_dir = 0, c_u32_dir = 0, c_u32_zero = 0;
    size_t first_fn_pos = 0;
    int gm_found = 0, mod_has_psb_write = 0;

    // Pass 1: types, constants, decorations, global variables, PSB pointer propagation & write scan.
    for (size_t i = 5; i < nw; ) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffffu;
        if (!len || i + len > nw) goto done;
        if (op == GD_OpEntryPoint && len >= 3 && !entry_fn) entry_fn = w[i + 2];
        else if (op == GD_OpDecorate && len >= 4 && w[i + 1] < bound) {
            if (w[i + 2] == GD_DecDescSet) dec_set[w[i + 1]] = w[i + 3];
            else if (w[i + 2] == GD_DecBinding) { dec_bind[w[i + 1]] = w[i + 3]; has_bind[w[i + 1]] = 1; }
        } else if (op == GD_OpTypeVoid && len >= 2) t_void = w[i + 1];
        else if (op == GD_OpTypeBool && len >= 2) t_bool = w[i + 1];
        else if (op == GD_OpTypeInt && len >= 4 && w[i + 2] == 32) {
            if (w[i + 3] == 1 && !t_i32) t_i32 = w[i + 1];
            else if (w[i + 3] == 0 && !t_u32) t_u32 = w[i + 1];
        } else if (op == GD_OpTypePointer && len >= 4 && w[i + 1] < bound) {
            if (w[i + 2] == GD_SCPrivate && t_u32 && w[i + 3] == t_u32) is_priv_u32_ptr_ty[w[i + 1]] = 1;
            else if (w[i + 2] == GD_SCFunction && t_bool && w[i + 3] == t_bool) is_fn_bool_ptr_ty[w[i + 1]] = 1;
        } else if (op == GD_OpConstantTrue && len >= 3 && t_bool && w[i + 1] == t_bool && !c_true) {
            c_true = w[i + 2];
        } else if (op == GD_OpConstantFalse && len >= 3 && t_bool && w[i + 1] == t_bool && !c_false) {
            c_false = w[i + 2];
        } else if (op == GD_OpConstant && len == 4) {
            if (t_i32 && w[i + 1] == t_i32 && w[i + 3] == direct_entry && !c_i32_dir) c_i32_dir = w[i + 2];
            else if (t_u32 && w[i + 1] == t_u32 && w[i + 3] == direct_entry && !c_u32_dir) c_u32_dir = w[i + 2];
            else if (t_u32 && w[i + 1] == t_u32 && w[i + 3] == 0 && !c_u32_zero) c_u32_zero = w[i + 2];
        } else if (op == GD_OpVariable && len >= 4 && w[i + 2] < bound && w[i + 3] != GD_SCFunction) {
            uint32_t pty = w[i + 1], vid = w[i + 2], sc = w[i + 3];
            if (has_bind[vid] && dec_set[vid] == gm_set && dec_bind[vid] == gm_binding) {
                is_gm_var[vid] = 1; gm_found = 1;
            }
            if (sc == GD_SCPrivate && pty < bound && is_priv_u32_ptr_ty[pty]) is_priv_u32_var[vid] = 1;
        } else if (op == GD_OpFunction && !first_fn_pos) {
            first_fn_pos = i;
        } else if (op == GD_OpConvertUToPtr && len >= 4 && w[i + 2] < bound) {
            psb_ptr[w[i + 2]] = 1;
        } else if ((op == GD_OpAccessChain || op == GD_OpInBoundsAC || op == GD_OpBitcast) &&
                   len >= 4 && w[i + 2] < bound && w[i + 3] < bound && psb_ptr[w[i + 3]]) {
            psb_ptr[w[i + 2]] = 1;
        } else if (op == GD_OpStore && len >= 3 && w[i + 1] < bound && psb_ptr[w[i + 1]]) {
            mod_has_psb_write = 1;
        } else if (op >= GD_OpAtomicMin && op <= GD_OpAtomicMax && len >= 4 && w[i + 3] < bound && psb_ptr[w[i + 3]]) {
            mod_has_psb_write = 1;
        }
        i += len;
    }
    if (!gm_found || !first_fn_pos || !t_bool || !t_i32 || !t_u32) goto done;

    // Pass 2: analyze every non-entry helper function referencing is_gm_var.
    int nrew = 0, ncached = 0;
    int need_true = 0, need_false = 0, need_i32_dir = 0, need_u32_dir = 0, need_u32_zero = 0;
    for (size_t i = first_fn_pos; i < nw; ) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffffu;
        if (!len || i + len > nw) goto done;
        if (op != GD_OpFunction || len < 5) { i += len; continue; }
        size_t fn_start = i, fn_end = 0;
        uint32_t fn_ret = w[i + 1], fn_id = w[i + 2];
        for (size_t j = i + len; j < nw; ) {
            uint32_t jl = w[j] >> 16, jo = w[j] & 0xffffu;
            if (!jl || j + jl > nw) goto done;
            if (jo == GD_OpFunctionEnd) { fn_end = j; break; }
            j += jl;
        }
        if (!fn_end) goto done;
        i = fn_end + (w[fn_end] >> 16);

        if (fn_id == entry_fn || fn_ret == t_void) continue;

        int uses_gm = 0, fn_psb_ld = 0, fn_psb_wr = 0;
        size_t first_loop_pos = 0;
        uint32_t loop_merge_lbl = 0, entry_lbl = 0, cur_lbl = 0;
        for (size_t j = fn_start; j < fn_end; ) {
            uint32_t jl = w[j] >> 16, jo = w[j] & 0xffffu;
            if (jo == GD_OpLabel && jl >= 2 && w[j + 1] < bound) {
                if (cur_lbl) lbl_end[cur_lbl] = (uint32_t)j;
                cur_lbl = w[j + 1];
                lbl_pos[cur_lbl] = (uint32_t)j;
                if (!entry_lbl) entry_lbl = cur_lbl;
            } else if ((jo == GD_OpAccessChain || jo == GD_OpInBoundsAC) && jl >= 4 && w[j + 3] < bound && is_gm_var[w[j + 3]]) {
                uses_gm = 1;
            } else if (jo == GD_OpLoopMerge && jl >= 3 && !first_loop_pos) {
                first_loop_pos = j;
                loop_merge_lbl = w[j + 1];
            } else if (jo == GD_OpLoad && jl >= 4 && w[j + 3] < bound && psb_ptr[w[j + 3]]) {
                fn_psb_ld = 1;
            } else if (jo == GD_OpStore && jl >= 3 && w[j + 1] < bound && psb_ptr[w[j + 1]]) {
                fn_psb_wr = 1;
            } else if (jo >= GD_OpAtomicMin && jo <= GD_OpAtomicMax && jl >= 4 && w[j + 3] < bound && psb_ptr[w[j + 3]]) {
                fn_psb_wr = 1;
            }
            j += jl;
        }
        if (cur_lbl) lbl_end[cur_lbl] = (uint32_t)fn_end;
        if (!uses_gm || !first_loop_pos || !entry_lbl || fn_psb_wr) continue;
        if (!fn_psb_ld && mod_has_psb_write) continue; // Form A address resolver only when module has zero PSB writes

        // Helper macro to stage patches for this function
        gd_patch fn_p[8];
        int nfp = 0;
        int matched = 0;

        // ---- Try Form B (GlobalToStorage scalar read helper) ----
        do {
            if (!fn_psb_ld) break;
            size_t eb_s = lbl_pos[entry_lbl], eb_e = lbl_end[entry_lbl];
            uint32_t skip_var = 0, priv_var = 0, chosen_lbl = 0, miss_lbl = 0;
            size_t ld_priv_pos = 0, bc0_pos = 0;
            int n_priv_ld = 0;
            uint32_t prev_op = 0, prev_merge = 0;
            for (size_t j = eb_s; j < eb_e; ) {
                uint32_t jl = w[j] >> 16, jo = w[j] & 0xffffu;
                if (jo == GD_OpVariable && jl >= 4 && w[j + 3] == GD_SCFunction && w[j + 1] < bound && is_fn_bool_ptr_ty[w[j + 1]]) {
                    skip_var = w[j + 2];
                } else if (jo == GD_OpLoad && jl == 4 && w[j + 1] == t_u32 && w[j + 3] < bound && is_priv_u32_var[w[j + 3]]) {
                    priv_var = w[j + 3]; ld_priv_pos = j; n_priv_ld++;
                } else if (jo == GD_OpSelectionMerge && jl >= 2) {
                    prev_merge = w[j + 1];
                } else if (jo == GD_OpBranchConditional && jl >= 4 && prev_op == GD_OpSelectionMerge) {
                    bc0_pos = j;
                    if (w[j + 3] == prev_merge) { miss_lbl = w[j + 2]; chosen_lbl = w[j + 3]; }
                    else if (w[j + 2] == prev_merge) { miss_lbl = w[j + 3]; chosen_lbl = w[j + 2]; }
                }
                prev_op = jo;
                j += jl;
            }
            if (!skip_var || n_priv_ld != 1 || !bc0_pos || !miss_lbl || !chosen_lbl || miss_lbl >= bound || chosen_lbl >= bound) break;
            size_t mb_s = lbl_pos[miss_lbl], mb_e = lbl_end[miss_lbl];
            if (!mb_s || mb_e <= mb_s) break;
            size_t bc1_pos = 0;
            uint32_t hmerge_lbl = 0, bs_lbl = 0;
            int bc1_hmerge_is_true = 0;
            prev_op = 0; prev_merge = 0;
            for (size_t j = mb_s; j < mb_e; ) {
                uint32_t jl = w[j] >> 16, jo = w[j] & 0xffffu;
                if (jo == GD_OpSelectionMerge && jl >= 2) prev_merge = w[j + 1];
                else if (jo == GD_OpBranchConditional && jl >= 4 && prev_op == GD_OpSelectionMerge) {
                    bc1_pos = j;
                    if (w[j + 3] == prev_merge) { bs_lbl = w[j + 2]; hmerge_lbl = w[j + 3]; bc1_hmerge_is_true = 0; }
                    else if (w[j + 2] == prev_merge) { hmerge_lbl = w[j + 2]; bs_lbl = w[j + 3]; bc1_hmerge_is_true = 1; }
                }
                prev_op = jo;
                j += jl;
            }
            if (!bc1_pos || !hmerge_lbl || !bs_lbl || hmerge_lbl >= bound || bs_lbl >= bound) break;
            size_t hm_s = lbl_pos[hmerge_lbl], hm_e = lbl_end[hmerge_lbl];
            size_t bs_s = lbl_pos[bs_lbl];
            if (!hm_s || hm_e <= hm_s || !bs_s || !(first_loop_pos >= bs_s && first_loop_pos < hm_s)) break;
            size_t st_skip_pos = 0, st_priv_pos = 0;
            int hm_to_chosen = 0;
            for (size_t j = hm_s; j < hm_e; ) {
                uint32_t jl = w[j] >> 16, jo = w[j] & 0xffffu;
                if (jo == GD_OpStore && jl >= 3) {
                    if (w[j + 1] == skip_var) st_skip_pos = j;
                    else if (w[j + 1] == priv_var) st_priv_pos = j;
                } else if (jo == GD_OpBranch && jl >= 2 && w[j + 1] == chosen_lbl) {
                    hm_to_chosen = 1;
                }
                j += jl;
            }
            if (!st_skip_pos || !hm_to_chosen) break;
            // Verify chosen_lbl loads skip_var
            size_t ch_s = lbl_pos[chosen_lbl], ch_e = lbl_end[chosen_lbl];
            int ch_loads_skip = 0;
            for (size_t j = ch_s; j < ch_e; ) {
                uint32_t jl = w[j] >> 16, jo = w[j] & 0xffffu;
                if (jo == GD_OpLoad && jl >= 4 && w[j + 3] == skip_var) { ch_loads_skip = 1; break; }
                j += jl;
            }
            if (!ch_loads_skip) break;

            fn_p[nfp++] = (gd_patch){ld_priv_pos, 0, 5}; // OpLoad -> OpCopyObject c_u32_dir
            fn_p[nfp++] = (gd_patch){bc1_pos + 1, 0, bc1_hmerge_is_true ? 1 : 2}; // skip binary search
            fn_p[nfp++] = (gd_patch){st_skip_pos + 2, 0, 1}; // skip_var = true (OOB -> return 0)
            if (st_priv_pos) { fn_p[nfp++] = (gd_patch){st_priv_pos + 2, 0, 6}; need_u32_zero = 1; } // priv_var = 0 (never leaks direct_entry to write helpers)
            need_true = 1;
            if (!bc1_hmerge_is_true) need_false = 1;
            need_u32_dir = 1;
            matched = 1;
        } while (0);

        // ---- Else Try Form A (vk_android_spv read / address-resolver helper) ----
        if (!matched) {
            size_t last_bc_pos = 0;
            uint32_t hint_blk_lbl = 0, merge_lbl = 0, last_bc_merge = 0;
            int bc_merge_is_true = 0;
            uint32_t cl = 0, prev_op = 0, prev_merge = 0;
            for (size_t j = fn_start; j < first_loop_pos; ) {
                uint32_t jl = w[j] >> 16, jo = w[j] & 0xffffu;
                if (jo == GD_OpLabel && jl >= 2 && w[j + 1] < bound) cl = w[j + 1];
                else if (jo == GD_OpSelectionMerge && jl >= 2) prev_merge = w[j + 1];
                else if (jo == GD_OpBranchConditional && jl >= 4 && prev_op == GD_OpSelectionMerge) {
                    if (w[j + 2] == prev_merge || w[j + 3] == prev_merge) {
                        last_bc_pos = j;
                        hint_blk_lbl = cl;
                        last_bc_merge = prev_merge;
                        bc_merge_is_true = (w[j + 2] == prev_merge);
                    }
                }
                prev_op = jo;
                j += jl;
            }
            merge_lbl = last_bc_merge;
            if (last_bc_pos && hint_blk_lbl && merge_lbl && merge_lbl < bound &&
                lbl_pos[merge_lbl] > first_loop_pos && lbl_end[merge_lbl] > lbl_pos[merge_lbl]) {
                size_t mg_s = lbl_pos[merge_lbl], mg_e = lbl_end[merge_lbl];
                size_t lm_s = (loop_merge_lbl && loop_merge_lbl < bound) ? lbl_pos[loop_merge_lbl] : 0;
                size_t phi_val_idx = 0;
                int phi_is_u32 = 0, phi_ok = 0;
                int mg_reads_gm = 0;
                for (size_t j = mg_s; j < mg_e; ) {
                    uint32_t jl = w[j] >> 16, jo = w[j] & 0xffffu;
                    if (jo == GD_OpPhi && jl >= 7 && (w[j + 1] == t_i32 || w[j + 1] == t_u32)) {
                        int has_hint = 0, has_loop = 0;
                        size_t h_idx = 0;
                        for (uint32_t k = 3; k + 1 < jl; k += 2) {
                            uint32_t pred = w[j + k + 1];
                            if (pred == hint_blk_lbl) { has_hint = 1; h_idx = j + k; }
                            else if (pred < bound && lm_s && lbl_pos[pred] >= lm_s && lbl_pos[pred] < mg_s) has_loop = 1;
                        }
                        if (has_hint && has_loop) {
                            phi_val_idx = h_idx;
                            phi_is_u32 = (w[j + 1] == t_u32);
                            phi_ok = 1;
                        }
                    } else if ((jo == GD_OpAccessChain || jo == GD_OpInBoundsAC) && jl >= 4 && w[j + 3] < bound && is_gm_var[w[j + 3]]) {
                        mg_reads_gm = 1;
                    }
                    j += jl;
                }
                if (phi_ok && mg_reads_gm) {
                    fn_p[nfp++] = (gd_patch){last_bc_pos + 1, 0, bc_merge_is_true ? 1 : 2};
                    fn_p[nfp++] = (gd_patch){phi_val_idx, 0, phi_is_u32 ? 4 : 3};
                    if (bc_merge_is_true) need_true = 1; else need_false = 1;
                    if (phi_is_u32) need_u32_dir = 1; else need_i32_dir = 1;
                    matched = 1;

                    // Optional DM_VK_GMEM_DIRECT_NOCACHE: in Form A cached helpers (entry_lbl != hint_blk_lbl),
                    // entry_lbl branches between a cached-range fast_lbl and slow path hint_blk_lbl -> merge_lbl -> entry_mrg.
                    // Under DM_VK_GMEM_DIRECT, gmem_map[direct_entry] is the sole direct window (uniform/preamble-hoisted),
                    // so branching around a cached copy duplicates the range check and creates an un-flattenable branch diamond
                    // at every call site. Bypass entry_lbl directly to hint_blk_lbl after verifying strict purity and CFG invariants.
                    if (bypass_cached && entry_lbl != hint_blk_lbl && entry_lbl < bound &&
                        lbl_pos[entry_lbl] && lbl_end[entry_lbl] > lbl_pos[entry_lbl]) {
                        size_t eb_s = lbl_pos[entry_lbl], eb_e = lbl_end[entry_lbl];
                        size_t ebc_pos = 0;
                        uint32_t e_mrg = 0, fast_lbl = 0;
                        int hint_is_true = 0;
                        uint32_t ep_op = 0, ep_mrg = 0;
                        for (size_t j = eb_s; j < eb_e; ) {
                            uint32_t jl = w[j] >> 16, jo = w[j] & 0xffffu;
                            if (jo == GD_OpSelectionMerge && jl >= 2) ep_mrg = w[j + 1];
                            else if (jo == GD_OpBranchConditional && jl >= 4 && ep_op == GD_OpSelectionMerge) {
                                if (w[j + 2] == hint_blk_lbl && w[j + 3] != ep_mrg && w[j + 3] != hint_blk_lbl) {
                                    ebc_pos = j; e_mrg = ep_mrg; fast_lbl = w[j + 3]; hint_is_true = 1;
                                } else if (w[j + 3] == hint_blk_lbl && w[j + 2] != ep_mrg && w[j + 2] != hint_blk_lbl) {
                                    ebc_pos = j; e_mrg = ep_mrg; fast_lbl = w[j + 2]; hint_is_true = 0;
                                }
                            }
                            ep_op = jo;
                            j += jl;
                        }
                        if (ebc_pos && e_mrg && e_mrg < bound && fast_lbl && fast_lbl < bound &&
                            lbl_pos[fast_lbl] && lbl_end[fast_lbl] > lbl_pos[fast_lbl] &&
                            lbl_pos[e_mrg] > mg_s && lbl_end[e_mrg] > lbl_pos[e_mrg] &&
                            w[ebc_pos + 1] != c_true && w[ebc_pos + 1] != c_false) {
                            // 1) Verify fast_lbl contains ONLY pure value arithmetic/logic and ends with OpBranch e_mrg.
                            int fast_ok = 1, fast_to_emrg = 0;
                            for (size_t j = lbl_pos[fast_lbl]; j < lbl_end[fast_lbl]; ) {
                                uint32_t jl = w[j] >> 16, jo = w[j] & 0xffffu;
                                if (jo == GD_OpLabel) {
                                    // header
                                } else if (jo == GD_OpBranch && jl >= 2 && w[j + 1] == e_mrg) {
                                    fast_to_emrg = 1;
                                } else if (jo == GD_OpIAdd || jo == GD_OpISub || jo == GD_OpIMul ||
                                           jo == GD_OpUAddCarry || jo == GD_OpUSubBorrow ||
                                           jo == GD_OpULessThan || jo == GD_OpULessThanEqual ||
                                           jo == GD_OpUGreaterThan || jo == GD_OpUGreaterThanEqual ||
                                           jo == GD_OpIEqual || jo == GD_OpINotEqual ||
                                           jo == GD_OpLogicalOr || jo == GD_OpLogicalAnd || jo == GD_OpLogicalNot ||
                                           jo == GD_OpSelect || jo == GD_OpCopyObject || jo == GD_OpBitcast ||
                                           jo == GD_OpCompositeConstruct || jo == GD_OpCompositeExtract ||
                                           jo == GD_OpShiftRightLogical || jo == GD_OpShiftLeftLogical ||
                                           jo == GD_OpBitwiseOr || jo == GD_OpBitwiseXor || jo == GD_OpBitwiseAnd) {
                                    // pure value op
                                } else {
                                    fast_ok = 0; break;
                                }
                                j += jl;
                            }
                            // 2) Verify merge_lbl terminates with OpBranch e_mrg.
                            int mg_to_emrg = 0;
                            for (size_t j = mg_s; j < mg_e; ) {
                                uint32_t jl = w[j] >> 16, jo = w[j] & 0xffffu;
                                if (jo == GD_OpBranch && jl >= 2 && w[j + 1] == e_mrg) mg_to_emrg = 1;
                                j += jl;
                            }
                            // 3) Verify every OpPhi in e_mrg has an incoming edge from merge_lbl.
                            int emrg_phis_ok = 1;
                            for (size_t j = lbl_pos[e_mrg]; j < lbl_end[e_mrg]; ) {
                                uint32_t jl = w[j] >> 16, jo = w[j] & 0xffffu;
                                if (jo == GD_OpPhi) {
                                    int has_mg = 0;
                                    for (uint32_t k = 3; k + 1 < jl; k += 2) {
                                        if (w[j + k + 1] == merge_lbl) { has_mg = 1; break; }
                                    }
                                    if (!has_mg) { emrg_phis_ok = 0; break; }
                                }
                                j += jl;
                            }
                            if (fast_ok && fast_to_emrg && mg_to_emrg && emrg_phis_ok && nfp < 8) {
                                fn_p[nfp++] = (gd_patch){ebc_pos + 1, 0, hint_is_true ? 1 : 2};
                                if (hint_is_true) need_true = 1; else need_false = 1;
                                ncached++;
                            }
                        }
                    }
                }
            }
        }

        if (matched && nfp > 0) {
            if (npatches + (size_t)nfp > cpatches) {
                size_t nc = cpatches ? cpatches * 2 : 32;
                while (nc < npatches + (size_t)nfp) nc *= 2;
                gd_patch *np = realloc(patches, nc * sizeof *np);
                if (!np) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
                patches = np; cpatches = nc;
            }
            for (int k = 0; k < nfp; k++) patches[npatches++] = fn_p[k];
            nrew++;
        }
    }

    if (!nrew) goto done;

    // Pass 3: emit new constants (if needed) at first_fn_pos and apply all patches.
    uint32_t nb = bound;
    uint32_t ins_buf[20];
    size_t nins = 0;
    if (need_true && !c_true) { c_true = nb++; ins_buf[nins++] = 3u << 16 | GD_OpConstantTrue; ins_buf[nins++] = t_bool; ins_buf[nins++] = c_true; }
    if (need_false && !c_false) { c_false = nb++; ins_buf[nins++] = 3u << 16 | GD_OpConstantFalse; ins_buf[nins++] = t_bool; ins_buf[nins++] = c_false; }
    if (need_i32_dir && !c_i32_dir) { c_i32_dir = nb++; ins_buf[nins++] = 4u << 16 | GD_OpConstant; ins_buf[nins++] = t_i32; ins_buf[nins++] = c_i32_dir; ins_buf[nins++] = direct_entry; }
    if (need_u32_dir && !c_u32_dir) { c_u32_dir = nb++; ins_buf[nins++] = 4u << 16 | GD_OpConstant; ins_buf[nins++] = t_u32; ins_buf[nins++] = c_u32_dir; ins_buf[nins++] = direct_entry; }
    if (need_u32_zero && !c_u32_zero) { c_u32_zero = nb++; ins_buf[nins++] = 4u << 16 | GD_OpConstant; ins_buf[nins++] = t_u32; ins_buf[nins++] = c_u32_zero; ins_buf[nins++] = 0u; }

    size_t total = nw + nins;
    out = malloc(total * sizeof(uint32_t));
    if (!out) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
    memcpy(out, w, first_fn_pos * sizeof(uint32_t));
    if (nins) memcpy(out + first_fn_pos, ins_buf, nins * sizeof(uint32_t));
    memcpy(out + first_fn_pos + nins, w + first_fn_pos, (nw - first_fn_pos) * sizeof(uint32_t));
    out[3] = nb;

    for (size_t p = 0; p < npatches; p++) {
        size_t idx = patches[p].word_idx + (patches[p].word_idx >= first_fn_pos ? nins : 0);
        switch (patches[p].kind) {
        case 0: out[idx] = patches[p].val; break;
        case 1: out[idx] = c_true; break;
        case 2: out[idx] = c_false; break;
        case 3: out[idx] = c_i32_dir; break;
        case 4: out[idx] = c_u32_dir; break;
        case 5:
            out[idx + 0] = (4u << 16) | GD_OpCopyObject;
            out[idx + 3] = c_u32_dir;
            break;
        case 6: out[idx] = c_u32_zero; break;
        }
    }
    if (out_nw) *out_nw = total;
    if (rewritten) *rewritten = nrew;
    if (cached_bypassed) *cached_bypassed = ncached;

done:
    free(dec_set); free(dec_bind); free(has_bind); free(is_gm_var);
    free(is_priv_u32_ptr_ty); free(is_fn_bool_ptr_ty); free(is_priv_u32_var);
    free(psb_ptr); free(lbl_pos); free(lbl_end); free(patches);
    return out;
}

uint32_t *vka_spv_gmem_direct(const uint32_t *w, size_t nw, uint32_t gm_set, uint32_t gm_binding, uint32_t direct_entry, size_t *out_nw, int *rewritten, char *err, size_t errn) {
    return vka_spv_gmem_direct_ex(w, nw, gm_set, gm_binding, direct_entry, 0, out_nw, rewritten, NULL, err, errn);
}

// ---------- DM_VK_PSB_PTR_CHAIN: OpPtrAccessChain for constant-offset PhysicalStorageBuffer addresses ----------
// Translates the 7-instruction 32-bit carry pattern:
//   %lo2 = OpIAdd %uint %blo %c_off      (c_off > 0, c_off % 4 == 0, c_off <= 0x7fffffff)
//   %cmp = OpULessThan %bool %lo2 %blo   (or %lo2 < %c_off)
//   %ci  = OpSelect %uint %cmp %uint_1 %uint_0
//   %hi2 = OpIAdd %uint %bhi %ci
//   %v2  = OpCompositeConstruct %v2uint %lo2 %hi2
//   %u64 = OpBitcast %ulong %v2
//   %ptr = OpConvertUToPtr %ptr_psb_T %u64
// into a per-block shared base OpConvertUToPtr(%blo, %bhi) plus OpPtrAccessChain(%bptr, c_off >> 2)
// with OpDecorate %ptr_psb_T ArrayStride 4, exposing constant byte offsets to NIR/IR3.

enum {
    PC_OpMemoryModel = 14,
    PC_OpTypeBool = 20, PC_OpTypeInt = 21, PC_OpTypeFloat = 22, PC_OpTypeVector = 23, PC_OpTypePointer = 32,
    PC_OpConstantTrue = 41, PC_OpConstantFalse = 42, PC_OpConstant = 43, PC_OpConstantNull = 46,
    PC_OpFunction = 54, PC_OpFunctionEnd = 56, PC_OpFunctionCall = 57,
    PC_OpVariable = 59, PC_OpLoad = 61, PC_OpStore = 62, PC_OpCopyMemory = 63, PC_OpCopyMemorySized = 64,
    PC_OpAccessChain = 65, PC_OpInBoundsAccessChain = 66, PC_OpPtrAccessChain = 67,
    PC_OpDecorate = 71, PC_OpMemberDecorate = 72,
    PC_OpVectorShuffle = 79, PC_OpCompositeConstruct = 80, PC_OpCompositeExtract = 81, PC_OpCompositeInsert = 82,
    PC_OpConvertUToPtr = 120, PC_OpBitcast = 124, PC_OpIAdd = 128,
    PC_OpLogicalAnd = 167, PC_OpLogicalNot = 168, PC_OpSelect = 169,
    PC_OpUGreaterThanEqual = 174, PC_OpULessThan = 176,
    PC_OpControlBarrier = 224, PC_OpMemoryBarrier = 225,
    PC_OpAtomicLoad = 227, PC_OpAtomicXor = 244,
    PC_OpAtomicFMinEXT = 5614, PC_OpAtomicFMaxEXT = 5615, PC_OpAtomicFAddEXT = 6035,
    PC_OpPhi = 245, PC_OpLoopMerge = 246, PC_OpSelectionMerge = 247, PC_OpLabel = 248,
    PC_OpBranch = 249, PC_OpBranchConditional = 250, PC_OpSwitch = 251,
    PC_OpKill = 252, PC_OpReturn = 253, PC_OpReturnValue = 254, PC_OpUnreachable = 255,
    PC_AddrPSB64 = 5348, PC_SCFunction = 7, PC_SCPSB = 5349, PC_DecArrayStride = 6,
    PC_MemAligned = 2
};

typedef struct {
    size_t word_idx;
    uint32_t ptr_ty, res_id, blo, bhi, elem_idx;
} pc_match_t;

typedef struct {
    uint32_t blo, bhi, ptr_ty, bptr_id;
} pc_bcache_t;

typedef struct {
    uint32_t val, cid;
} pc_uconst_t;

static int pc_uconst_cmp(const void *a, const void *b) {
    uint32_t va = ((const pc_uconst_t *)a)->val, vb = ((const pc_uconst_t *)b)->val;
    return (va > vb) - (va < vb);
}

static uint32_t pc_uconst_find(const pc_uconst_t *arr, size_t n, uint32_t val) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        size_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid].val < val) lo = mid + 1;
        else if (arr[mid].val > val) hi = mid;
        else return arr[mid].cid;
    }
    return 0;
}

uint32_t *vka_spv_psb_ptr_chain(const uint32_t *w, size_t nw, size_t *out_nw, int *sites, char *err, size_t errn) {
    if (out_nw) *out_nw = 0;
    if (sites) *sites = 0;
    if (err && errn) err[0] = 0;
    if (!w || nw < 5 || w[0] != 0x07230203u) {
        if (err && errn) snprintf(err, errn, "not SPIR-V");
        return NULL;
    }
    uint32_t bound = w[3];
    if (bound < 4 || bound > (1u << 24)) {
        if (err && errn) snprintf(err, errn, "invalid SPIR-V id bound %u", bound);
        return NULL;
    }

    uint32_t *ptr_sc = NULL, *ptr_elem = NULL, *ptr_stride = NULL;
    uint8_t *ptr_has_stride = NULL, *vec_u32_len = NULL, *is_const = NULL;
    uint32_t *const_val = NULL, *def_pos = NULL;
    uint8_t *need_dec = NULL;
    pc_match_t *matches = NULL;
    pc_uconst_t *uconsts = NULL;
    pc_bcache_t *bcache = NULL;
    vec_t o = {0};
    uint32_t *ret = NULL;

    // Quick pre-check: require AddressingModelPhysicalStorageBuffer64 before allocating bound arrays.
    int has_psb64 = 0;
    size_t first_fn_pos = nw, first_type_pos = nw, last_dec_end = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffffu;
        if (!len || i + len > nw) {
            if (err && errn) snprintf(err, errn, "malformed instruction at word %zu", i);
            goto done;
        }
        if (op == PC_OpMemoryModel && len >= 3 && w[i + 1] == PC_AddrPSB64) has_psb64 = 1;
        else if ((op == PC_OpDecorate || op == PC_OpMemberDecorate) && first_fn_pos == nw) last_dec_end = i + len;
        else if (op >= 19 && op <= 39 && first_type_pos == nw) first_type_pos = i;
        else if (op == PC_OpFunction && first_fn_pos == nw) first_fn_pos = i;
        i += len;
    }
    if (!has_psb64 || first_fn_pos >= nw) goto done;

    ptr_sc = calloc(bound, sizeof *ptr_sc);
    ptr_elem = calloc(bound, sizeof *ptr_elem);
    ptr_stride = calloc(bound, sizeof *ptr_stride);
    ptr_has_stride = calloc(bound, sizeof *ptr_has_stride);
    vec_u32_len = calloc(bound, sizeof *vec_u32_len);
    is_const = calloc(bound, sizeof *is_const);
    const_val = calloc(bound, sizeof *const_val);
    def_pos = calloc(bound, sizeof *def_pos);
    need_dec = calloc(bound, sizeof *need_dec);
    if (!ptr_sc || !ptr_elem || !ptr_stride || !ptr_has_stride || !vec_u32_len ||
        !is_const || !const_val || !def_pos || !need_dec) {
        if (err && errn) snprintf(err, errn, "out of memory");
        goto done;
    }

    uint32_t t_u32 = 0, t_v2u = 0, t_u64 = 0;
    size_t nuconsts = 0, cuconsts = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffffu;
        if (op == PC_OpDecorate && len >= 4 && w[i + 2] == PC_DecArrayStride && w[i + 1] < bound) {
            ptr_has_stride[w[i + 1]] = 1;
            ptr_stride[w[i + 1]] = w[i + 3];
        } else if (op == PC_OpTypeInt && len >= 4 && w[i + 1] < bound) {
            if (w[i + 2] == 32 && w[i + 3] == 0) t_u32 = w[i + 1];
            else if (w[i + 2] == 64 && w[i + 3] == 0) t_u64 = w[i + 1];
        } else if (op == PC_OpTypeVector && len >= 4 && w[i + 1] < bound) {
            if (t_u32 && w[i + 2] == t_u32) {
                if (w[i + 3] <= 16) vec_u32_len[w[i + 1]] = (uint8_t)w[i + 3];
                if (w[i + 3] == 2) t_v2u = w[i + 1];
            }
        } else if (op == PC_OpTypePointer && len >= 4 && w[i + 1] < bound) {
            ptr_sc[w[i + 1]] = w[i + 2];
            ptr_elem[w[i + 1]] = w[i + 3];
        } else if (op == PC_OpConstant && len == 4 && w[i + 2] < bound) {
            if (t_u32 && w[i + 1] == t_u32) {
                is_const[w[i + 2]] = 1;
                const_val[w[i + 2]] = w[i + 3];
                if (nuconsts == cuconsts) {
                    size_t nc = cuconsts ? cuconsts * 2 : 256;
                    pc_uconst_t *nu = realloc(uconsts, nc * sizeof *nu);
                    if (!nu) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
                    uconsts = nu; cuconsts = nc;
                }
                uconsts[nuconsts++] = (pc_uconst_t){w[i + 3], w[i + 2]};
            }
        } else if (op == PC_OpConstantNull && len >= 3 && w[i + 2] < bound) {
            if (t_u32 && w[i + 1] == t_u32) {
                is_const[w[i + 2]] = 1;
                const_val[w[i + 2]] = 0;
            }
        } else if (i >= first_fn_pos && len >= 4 && w[i + 2] < bound &&
                   (op == PC_OpIAdd || op == PC_OpULessThan || op == PC_OpSelect ||
                    op == PC_OpCompositeConstruct || op == PC_OpBitcast || op == PC_OpConvertUToPtr)) {
            def_pos[w[i + 2]] = (uint32_t)i;
        }
        i += len;
    }

    if (!t_u32 || !t_v2u || !t_u64) goto done;

    // Match 32-bit carry -> OpConvertUToPtr sites inside functions.
    size_t nmatch = 0, cmatch = 0;
    for (size_t i = first_fn_pos; i < nw;) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffffu;
        if (op == PC_OpConvertUToPtr && len == 4) {
            uint32_t ptr_ty = w[i + 1], res_id = w[i + 2], u64_id = w[i + 3];
            if (ptr_ty < bound && u64_id < bound && ptr_sc[ptr_ty] == PC_SCPSB) {
                uint32_t et = ptr_elem[ptr_ty];
                int ok_et = (et == t_u32) || (et < bound && (vec_u32_len[et] == 2 || vec_u32_len[et] == 4));
                int ok_st = (!ptr_has_stride[ptr_ty] || ptr_stride[ptr_ty] == 4u);
                uint32_t u64_p = def_pos[u64_id];
                if (ok_et && ok_st && u64_p && (w[u64_p] & 0xffffu) == PC_OpBitcast && (w[u64_p] >> 16) == 4) {
                    uint32_t v2_id = w[u64_p + 3];
                    uint32_t v2_p = (v2_id < bound) ? def_pos[v2_id] : 0;
                    if (v2_p && (w[v2_p] & 0xffffu) == PC_OpCompositeConstruct && (w[v2_p] >> 16) == 5) {
                        uint32_t lo2_id = w[v2_p + 3], hi2_id = w[v2_p + 4];
                        uint32_t lo2_p = (lo2_id < bound) ? def_pos[lo2_id] : 0;
                        uint32_t hi2_p = (hi2_id < bound) ? def_pos[hi2_id] : 0;
                        if (lo2_p && hi2_p && (w[lo2_p] & 0xffffu) == PC_OpIAdd && (w[lo2_p] >> 16) == 5 &&
                            (w[hi2_p] & 0xffffu) == PC_OpIAdd && (w[hi2_p] >> 16) == 5) {
                            uint32_t la = w[lo2_p + 3], lb = w[lo2_p + 4];
                            uint32_t blo = 0, c_off = 0;
                            if (la < bound && lb < bound) {
                                if (is_const[lb] && !is_const[la]) { blo = la; c_off = const_val[lb]; }
                                else if (is_const[la] && !is_const[lb]) { blo = lb; c_off = const_val[la]; }
                            }
                            if (blo && c_off > 0 && (c_off & 3u) == 0 && c_off <= 0x7ffffff0u) {
                                uint32_t ha = w[hi2_p + 3], hb = w[hi2_p + 4], bhi = 0;
                                for (int side = 0; side < 2 && !bhi; side++) {
                                    uint32_t cand_ci = side ? ha : hb, cand_bhi = side ? hb : ha;
                                    uint32_t ci_p = (cand_ci < bound) ? def_pos[cand_ci] : 0;
                                    if (ci_p && (w[ci_p] & 0xffffu) == PC_OpSelect && (w[ci_p] >> 16) == 6) {
                                        uint32_t cond = w[ci_p + 3], tv = w[ci_p + 4], fv = w[ci_p + 5];
                                        if (cond < bound && tv < bound && fv < bound &&
                                            is_const[tv] && const_val[tv] == 1u &&
                                            is_const[fv] && const_val[fv] == 0u) {
                                            uint32_t cp = def_pos[cond];
                                            if (cp && (w[cp] & 0xffffu) == PC_OpULessThan && (w[cp] >> 16) == 5) {
                                                uint32_t ca = w[cp + 3], cb = w[cp + 4];
                                                if (ca == lo2_id && (cb == blo || (cb < bound && is_const[cb] && const_val[cb] == c_off)))
                                                    bhi = cand_bhi;
                                            }
                                        }
                                    }
                                }
                                if (bhi && bhi < bound) {
                                    if (nmatch == cmatch) {
                                        size_t nc = cmatch ? cmatch * 2 : 128;
                                        pc_match_t *nm = realloc(matches, nc * sizeof *nm);
                                        if (!nm) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
                                        matches = nm; cmatch = nc;
                                    }
                                    matches[nmatch++] = (pc_match_t){i, ptr_ty, res_id, blo, bhi, c_off >> 2};
                                    if (!ptr_has_stride[ptr_ty]) need_dec[ptr_ty] = 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        i += len;
    }

    if (!nmatch) goto done;

    // Sort existing u32 constants, then collect & allocate any missing elem_idx constants.
    if (nuconsts > 1) qsort(uconsts, nuconsts, sizeof *uconsts, pc_uconst_cmp);
    uint32_t nb = bound;
    size_t n_new_uconsts = 0;
    pc_uconst_t *new_uconsts = calloc(nmatch, sizeof *new_uconsts);
    if (!new_uconsts) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
    for (size_t m = 0; m < nmatch; m++) {
        uint32_t ev = matches[m].elem_idx;
        if (!pc_uconst_find(uconsts, nuconsts, ev)) {
            int dup = 0;
            for (size_t k = 0; k < n_new_uconsts; k++) {
                if (new_uconsts[k].val == ev) { dup = 1; break; }
            }
            if (!dup) new_uconsts[n_new_uconsts++] = (pc_uconst_t){ev, nb++};
        }
    }
    if (n_new_uconsts) {
        pc_uconst_t *nu = realloc(uconsts, (nuconsts + n_new_uconsts) * sizeof *nu);
        if (!nu) { free(new_uconsts); if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
        uconsts = nu;
        for (size_t k = 0; k < n_new_uconsts; k++) uconsts[nuconsts++] = new_uconsts[k];
        qsort(uconsts, nuconsts, sizeof *uconsts, pc_uconst_cmp);
    }

    size_t dec_ins_pos = last_dec_end ? last_dec_end : first_type_pos;
    if (dec_ins_pos > first_fn_pos) dec_ins_pos = first_fn_pos;

    size_t nbcache = 0, cbcache = 0;
    size_t mi = 0;
    if (!put_n(&o, w, 5)) { free(new_uconsts); if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
    int dec_emitted = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffffu;
        if (!dec_emitted && i == dec_ins_pos) {
            for (uint32_t tid = 0; tid < bound; tid++) {
                if (need_dec[tid]) {
                    uint32_t d[4] = {4u << 16 | PC_OpDecorate, tid, PC_DecArrayStride, 4u};
                    if (!put_n(&o, d, 4)) { free(new_uconsts); if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
                }
            }
            dec_emitted = 1;
        }
        if (i == first_fn_pos) {
            for (size_t k = 0; k < n_new_uconsts; k++) {
                uint32_t c[4] = {4u << 16 | PC_OpConstant, t_u32, new_uconsts[k].cid, new_uconsts[k].val};
                if (!put_n(&o, c, 4)) { free(new_uconsts); if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
            }
        }
        if (op == PC_OpLabel) nbcache = 0;
        if (mi < nmatch && matches[mi].word_idx == i) {
            pc_match_t *m = &matches[mi++];
            uint32_t bptr = 0;
            for (size_t k = 0; k < nbcache; k++) {
                if (bcache[k].blo == m->blo && bcache[k].bhi == m->bhi && bcache[k].ptr_ty == m->ptr_ty) {
                    bptr = bcache[k].bptr_id;
                    break;
                }
            }
            if (!bptr) {
                uint32_t v2 = nb++, u64 = nb++;
                bptr = nb++;
                uint32_t e0[5] = {5u << 16 | PC_OpCompositeConstruct, t_v2u, v2, m->blo, m->bhi};
                uint32_t e1[4] = {4u << 16 | PC_OpBitcast, t_u64, u64, v2};
                uint32_t e2[4] = {4u << 16 | PC_OpConvertUToPtr, m->ptr_ty, bptr, u64};
                if (!put_n(&o, e0, 5) || !put_n(&o, e1, 4) || !put_n(&o, e2, 4)) {
                    free(new_uconsts); if (err && errn) snprintf(err, errn, "out of memory"); goto done;
                }
                if (nbcache == cbcache) {
                    size_t nc = cbcache ? cbcache * 2 : 32;
                    pc_bcache_t *nbp = realloc(bcache, nc * sizeof *nbp);
                    if (!nbp) { free(new_uconsts); if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
                    bcache = nbp; cbcache = nc;
                }
                bcache[nbcache++] = (pc_bcache_t){m->blo, m->bhi, m->ptr_ty, bptr};
            }
            uint32_t cid = pc_uconst_find(uconsts, nuconsts, m->elem_idx);
            uint32_t pac[5] = {5u << 16 | PC_OpPtrAccessChain, m->ptr_ty, m->res_id, bptr, cid};
            if (!put_n(&o, pac, 5)) { free(new_uconsts); if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
        } else {
            if (!put_n(&o, w + i, len)) { free(new_uconsts); if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
        }
        i += len;
    }
    free(new_uconsts);
    o.w[3] = nb;
    if (out_nw) *out_nw = o.n;
    if (sites) *sites = (int)nmatch;
    ret = o.w;
    o.w = NULL;

done:
    free(o.w);
    free(ptr_sc); free(ptr_elem); free(ptr_stride); free(ptr_has_stride);
    free(vec_u32_len); free(is_const); free(const_val); free(def_pos);
    free(need_dec); free(matches); free(uconsts); free(bcache);
    return ret;
}

// ---------- DM_VK_MAT_DEFER: Deferred Read-Only PSB Material Load Sinking (3-path waterfall) ----------
// Runs after vka_spv_psb_ptr_chain() on modules with ZERO PhysicalStorageBuffer stores/atomics/copies.
// Replaces 3-path uniform/waterfall/bounds-checked material struct copies into Function variables with
// a 4-scalar handle (base_lo, base_hi, valid, size_guard) and emits offset-sorted deferred loads at
// the top of consumer blocks (rematerializing across <= 4 non-loop dominated blocks, else at merge).

typedef struct { uint32_t pos; uint16_t op, len; uint32_t blk; } md_inst_t;
typedef struct { uint32_t val, blk, inst_idx; } md_st_t;
typedef struct { uint32_t res_id, blk, inst_idx; } md_ld_t;
typedef struct { md_st_t *a; uint32_t n, cap; } md_st_vec_t;
typedef struct { md_ld_t *a; uint32_t n, cap; } md_ld_vec_t;
typedef struct { uint32_t blk, lo, hi, valid; } md_loop_info_t;
typedef struct { uint32_t sb, pb, lo, hi, valid, sz, bound_c; } md_cond_info_t;

typedef struct {
    uint32_t v, sv;
    uint32_t ssv[4];
    uint32_t nssv;
    uint32_t off, bound_c;
    uint32_t ld_id, ld_blk, ld_inst, ld_type;
    uint32_t d_blk, d_lo, d_hi, d_val, m_blk;
    md_loop_info_t loop[8];
    uint32_t nloop;
    md_cond_info_t cond[4];
    uint32_t ncond;
    int group_id;
} md_cand_t;

typedef struct {
    uint32_t inst_idx;
    uint16_t op_idx; // word offset within instruction (1..len-1)
    uint32_t blk;
} md_use_t;

typedef struct {
    uint32_t *w;
    size_t n, cap;
} md_chunk_t;

typedef struct {
    uint32_t blk_id;
    uint32_t label_inst, first_nonphi_inst, term_ins_inst;
    uint32_t fn_idx;
    uint8_t in_loop;
    int succ_n;
    int succ[4]; // local block indices within function (if <= 4)
    int *succ_ext;
    int succ_ext_n, succ_ext_cap;
} md_blk_t;

typedef struct {
    uint32_t fn_id;
    uint32_t start_inst, end_inst, entry_label_inst;
    uint32_t blk_start, blk_count;
} md_fn_t;

static int md_chunk_put(md_chunk_t *c, const uint32_t *src, size_t cnt) {
    if (c->n + cnt > c->cap) {
        size_t nc = c->cap ? c->cap * 2 : 32;
        while (nc < c->n + cnt) nc *= 2;
        uint32_t *p = realloc(c->w, nc * sizeof *p);
        if (!p) return 0;
        c->w = p; c->cap = nc;
    }
    memcpy(c->w + c->n, src, cnt * sizeof *src);
    c->n += cnt;
    return 1;
}

// Classify which operand word indices (1..len-1) of instruction `op` are SSA value IDs.
// Returns count of operand word indices written to `out_idx`, or -1 if the opcode is unrecognized/unsafe to rewrite.
static int md_value_operand_words(uint32_t op, uint32_t len, int *out_idx, int max_out) {
    int n = 0;
#define ADD(k) do { if (n < max_out) out_idx[n++] = (int)(k); else return -1; } while (0)
    switch (op) {
    case PC_OpStore:
        if (len >= 3) ADD(2); // object (word 1 is pointer, 3+ memory operands)
        return n;
    case PC_OpReturnValue:
        if (len >= 2) ADD(1);
        return n;
    case PC_OpBranchConditional:
        if (len >= 4) ADD(1);
        return n;
    case PC_OpSwitch:
        if (len >= 3) ADD(1);
        return n;
    case PC_OpPhi:
        for (uint32_t k = 3; k < len; k += 2) ADD(k);
        return n;
    case PC_OpLoad:
        if (len >= 4) ADD(3); // pointer only; 4+ are memory operands
        return n;
    case PC_OpCopyMemory:
        if (len >= 3) { ADD(1); ADD(2); }
        return n;
    case PC_OpCopyMemorySized:
        if (len >= 4) { ADD(1); ADD(2); ADD(3); }
        return n;
    case PC_OpCompositeExtract:
        if (len >= 4) ADD(3);
        return n;
    case PC_OpCompositeInsert:
        if (len >= 5) { ADD(3); ADD(4); }
        return n;
    case PC_OpVectorShuffle:
        if (len >= 5) { ADD(3); ADD(4); }
        return n;
    case 12: // OpExtInst: w[1]=ty w[2]=res w[3]=set w[4]=ext_op w[5..]=ids
        for (uint32_t k = 5; k < len; k++) ADD(k);
        return n;
    case PC_OpFunctionCall:
        for (uint32_t k = 4; k < len; k++) ADD(k);
        return n;
    // Image ops with ImageOperands literal mask word:
    case 87: case 88: case 91: case 92: case 95: case 98: // SampleImplicit/Explicit, SampleProjImplicit/Explicit, ImageFetch, ImageRead
        if (len >= 5) { ADD(3); ADD(4); }
        // word 5 is ImageOperands literal; words 6+ are IDs
        for (uint32_t k = 6; k < len; k++) ADD(k);
        return n;
    case 89: case 90: case 93: case 94: case 96: case 97: // SampleDref*, ImageGather, ImageDrefGather
        if (len >= 6) { ADD(3); ADD(4); ADD(5); }
        for (uint32_t k = 7; k < len; k++) ADD(k);
        return n;
    case 99: // OpImageWrite: w[1]=img w[2]=coord w[3]=texel w[4]=img_ops_lit w[5..]=ids
        if (len >= 4) { ADD(1); ADD(2); ADD(3); }
        for (uint32_t k = 5; k < len; k++) ADD(k);
        return n;
    case 86: // OpSampledImage
    case 100: // OpImage
    case 101: // OpImageQueryFormat
    case 102: // OpImageQueryOrder
    case 103: // OpImageQuerySizeLod
    case 104: // OpImageQuerySize
    case 105: // OpImageQueryLod
    case 106: // OpImageQueryLevels
    case 107: // OpImageQuerySamples
        for (uint32_t k = 3; k < len; k++) ADD(k);
        return n;
    case PC_OpAccessChain:
    case PC_OpInBoundsAccessChain:
    case PC_OpPtrAccessChain:
    case PC_OpCompositeConstruct:
    case 77: // OpVectorExtractDynamic
    case 78: // OpVectorInsertDynamic
    case 83: // OpCopyObject
    case 84: // OpTranspose
    case 207: case 208: case 209: case 210: case 211: case 212: // OpDPdx/y/Fwidth
    case 213: case 214: case 215: case 216: case 217: case 218: // OpDPdxFine/Coarse...
        for (uint32_t k = 3; k < len; k++) ADD(k);
        return n;
    default:
        // All standard conversion, arithmetic, bit, relational, logical ops (109..206) have SSA IDs in words 3..len-1!
        if (op >= 109 && op <= 206) {
            for (uint32_t k = 3; k < len; k++) ADD(k);
            return n;
        }
        // GroupNonUniform broadcast/shuffle/elect/all/any/ballot (333..348): word 3 is Scope, 4+ IDs.
        // Excludes 349+ (IAdd/FAdd/...) whose word 4 is a GroupOperation literal (0/1/2), not an SSA ID.
        if (op >= 333 && op <= 348) {
            for (uint32_t k = 4; k < len; k++) ADD(k);
            return n;
        }
        // Non-value / declaration / metadata / control ops never take scalar value operands:
        if (op <= 56 || op == 59 || (op >= 71 && op <= 75) ||
            (op >= 246 && op <= 249) || op == 252 || op == 253 || op == 255 ||
            op == 331 || op == 332 || op == 5632 || op == 5633)
            return 0;
        return -1;
    }
#undef ADD
}

typedef struct {
    int kind; // 0=none, 1=CONST0, 2=VAR, 3=PSB
    uint32_t var_id;
    uint32_t lo, hi, off, valid;
} md_trace_t;

typedef struct {
    const uint32_t *w;
    const md_inst_t *insts;
    uint32_t bound;
    const uint32_t *def_inst; // id -> inst_idx + 1 (0 if none)
    const uint32_t *var_sc;
    const uint8_t *is_const;
    const uint32_t *const_val;
} md_ctx_t;

static int md_unwrap_base_lohi(const md_ctx_t *c, uint32_t ptr_id, uint32_t *out_lo, uint32_t *out_hi) {
    if (!ptr_id || ptr_id >= c->bound || !c->def_inst[ptr_id]) return 0;
    const md_inst_t *pi = &c->insts[c->def_inst[ptr_id] - 1];
    if (pi->op != PC_OpConvertUToPtr || pi->len != 4) return 0;
    uint32_t u64 = c->w[pi->pos + 3];
    if (!u64 || u64 >= c->bound || !c->def_inst[u64]) return 0;
    const md_inst_t *bi = &c->insts[c->def_inst[u64] - 1];
    if (bi->op != PC_OpBitcast || bi->len != 4) return 0;
    uint32_t v2 = c->w[bi->pos + 3];
    if (!v2 || v2 >= c->bound || !c->def_inst[v2]) return 0;
    const md_inst_t *ci = &c->insts[c->def_inst[v2] - 1];
    if (ci->op != PC_OpCompositeConstruct || ci->len != 5) return 0;
    *out_lo = c->w[ci->pos + 3];
    *out_hi = c->w[ci->pos + 4];
    return (*out_lo < c->bound && *out_hi < c->bound);
}

static md_trace_t md_trace_psb(const md_ctx_t *c, uint32_t vid, int depth) {
    md_trace_t z = {0};
    if (depth > 8 || !vid || vid >= c->bound) return z;
    if (c->is_const[vid] && c->const_val[vid] == 0u) { z.kind = 1; return z; }
    if (!c->def_inst[vid]) return z;
    const md_inst_t *in = &c->insts[c->def_inst[vid] - 1];
    if (in->op == PC_OpBitcast && in->len == 4)
        return md_trace_psb(c, c->w[in->pos + 3], depth + 1);
    if (in->op == PC_OpSelect && in->len == 6) {
        uint32_t cond = c->w[in->pos + 3], tv = c->w[in->pos + 4], fv = c->w[in->pos + 5];
        if (fv < c->bound && c->is_const[fv] && c->const_val[fv] == 0u) {
            md_trace_t r = md_trace_psb(c, tv, depth + 1);
            if (r.kind == 3 && !r.valid) { r.valid = cond; return r; }
        }
        return z;
    }
    if (in->op == PC_OpCompositeExtract && in->len == 5) {
        uint32_t src = c->w[in->pos + 3], lane = c->w[in->pos + 4];
        md_trace_t r = md_trace_psb(c, src, depth + 1);
        if (r.kind == 3 && lane < 4u) { r.off += lane * 4u; return r; }
        return z;
    }
    if (in->op == PC_OpLoad && in->len >= 4) {
        uint32_t ptr = c->w[in->pos + 3];
        if (!ptr || ptr >= c->bound) return z;
        if (c->var_sc[ptr] == PC_SCFunction) { z.kind = 2; z.var_id = ptr; return z; }
        if (!c->def_inst[ptr]) return z;
        const md_inst_t *pi = &c->insts[c->def_inst[ptr] - 1];
        if (pi->op == PC_OpPtrAccessChain && pi->len == 5) {
            uint32_t base = c->w[pi->pos + 3], elem = c->w[pi->pos + 4];
            if (elem < c->bound && c->is_const[elem]) {
                uint32_t lo = 0, hi = 0;
                if (md_unwrap_base_lohi(c, base, &lo, &hi)) {
                    z.kind = 3; z.lo = lo; z.hi = hi; z.off = c->const_val[elem] * 4u;
                    return z;
                }
            }
        } else if (pi->op == PC_OpConvertUToPtr && pi->len == 4) {
            uint32_t lo = 0, hi = 0;
            if (md_unwrap_base_lohi(c, ptr, &lo, &hi)) {
                z.kind = 3; z.lo = lo; z.hi = hi; z.off = 0u;
                return z;
            }
        }
    }
    return z;
}

static int md_cand_off_cmp(const void *a, const void *b) {
    const md_cand_t *ca = *(const md_cand_t *const *)a;
    const md_cand_t *cb = *(const md_cand_t *const *)b;
    if (ca->off != cb->off) return (ca->off > cb->off) - (ca->off < cb->off);
    return (ca->v > cb->v) - (ca->v < cb->v);
}

static int md_dom_check(const int *idom, int nblk, int a, int b) {
    if (a < 0 || b < 0 || a >= nblk || b >= nblk) return 0;
    int cur = b;
    for (int step = 0; step <= nblk; step++) {
        if (cur == a) return 1;
        if (cur == 0 || cur < 0) return 0;
        int p = idom[cur];
        if (p == cur) return 0;
        cur = p;
    }
    return 0;
}

static int md_intersect_dom(const int *idom, const int *rpo_num, int b1, int b2, int nblk) {
    int guard = 0;
    while (b1 != b2 && ++guard <= nblk * 2) {
        while (rpo_num[b1] > rpo_num[b2] && ++guard <= nblk * 2) b1 = idom[b1];
        while (rpo_num[b2] > rpo_num[b1] && ++guard <= nblk * 2) b2 = idom[b2];
    }
    return (b1 == b2) ? b1 : 0;
}

// Compute immediate dominators for blocks [fn->blk_start .. fn->blk_start + fn->blk_count - 1].
// Returns malloc'd int[blk_count] (idom[0] = 0, idom[unreachable] = -1), or NULL on OOM.
static int *md_compute_idom(const md_blk_t *blks, uint32_t b0, uint32_t nb) {
    int *idom = malloc(nb * sizeof *idom);
    int *rpo = malloc(nb * sizeof *rpo);
    int *rpo_num = malloc(nb * sizeof *rpo_num);
    int *stk_b = malloc(nb * sizeof *stk_b);
    int *stk_s = malloc(nb * sizeof *stk_s);
    uint8_t *vis = calloc(nb, 1);
    int *pred_head = malloc(nb * sizeof *pred_head);
    int *pred_to = NULL, *pred_next = NULL;
    size_t pe = 0, pecap = 0;
    if (!idom || !rpo || !rpo_num || !stk_b || !stk_s || !vis || !pred_head) {
        free(idom); idom = NULL; goto out;
    }
    for (uint32_t i = 0; i < nb; i++) { idom[i] = -1; rpo_num[i] = -1; pred_head[i] = -1; }

    // Build reverse predecessor adjacency lists + iterative DFS for postorder.
    for (uint32_t i = 0; i < nb; i++) {
        const md_blk_t *b = &blks[b0 + i];
        int total_s = b->succ_n + b->succ_ext_n;
        for (int k = 0; k < total_s; k++) {
            int s = (k < b->succ_n) ? b->succ[k] : b->succ_ext[k - b->succ_n];
            if (s < 0 || (uint32_t)s >= nb) continue;
            if (pe == pecap) {
                size_t nc = pecap ? pecap * 2 : (size_t)nb * 2 + 16;
                int *nt = realloc(pred_to, nc * sizeof *nt);
                int *nn = realloc(pred_next, nc * sizeof *nn);
                if (!nt || !nn) { free(nt); free(nn); free(idom); idom = NULL; goto out; }
                pred_to = nt; pred_next = nn; pecap = nc;
            }
            pred_to[pe] = (int)i;
            pred_next[pe] = pred_head[s];
            pred_head[s] = (int)pe++;
        }
    }

    int top = 0, po_n = 0;
    vis[0] = 1;
    stk_b[0] = 0; stk_s[0] = 0; top = 1;
    while (top > 0) {
        int u = stk_b[top - 1];
        int si = stk_s[top - 1];
        const md_blk_t *b = &blks[b0 + (uint32_t)u];
        int total_s = b->succ_n + b->succ_ext_n;
        if (si < total_s) {
            stk_s[top - 1] = si + 1;
            int v = (si < b->succ_n) ? b->succ[si] : b->succ_ext[si - b->succ_n];
            if (v >= 0 && (uint32_t)v < nb && !vis[v]) {
                vis[v] = 1;
                stk_b[top] = v; stk_s[top] = 0; top++;
            }
        } else {
            rpo[po_n++] = u;
            top--;
        }
    }
    // Reverse postorder in rpo[0..po_n-1]
    for (int i = 0; i < po_n / 2; i++) { int t = rpo[i]; rpo[i] = rpo[po_n - 1 - i]; rpo[po_n - 1 - i] = t; }
    for (int i = 0; i < po_n; i++) rpo_num[rpo[i]] = i;

    idom[0] = 0;
    int changed = 1;
    for (int iter = 0; changed && iter < 64; iter++) {
        changed = 0;
        for (int i = 1; i < po_n; i++) {
            int b = rpo[i];
            int new_idom = -1;
            for (int e = pred_head[b]; e >= 0; e = pred_next[e]) {
                int p = pred_to[e];
                if (idom[p] < 0) continue;
                if (new_idom < 0) new_idom = p;
                else new_idom = md_intersect_dom(idom, rpo_num, p, new_idom, (int)nb);
            }
            if (new_idom >= 0 && idom[b] != new_idom) {
                idom[b] = new_idom;
                changed = 1;
            }
        }
    }
out:
    free(rpo); free(rpo_num); free(stk_b); free(stk_s); free(vis);
    free(pred_head); free(pred_to); free(pred_next);
    return idom;
}

// Mark every block belonging to any natural loop (including loop headers themselves!) using CFG back-edges
// (edge u -> v where v dominates u). Replaces fragile lexical OpLoopMerge stack tracking.
static int md_mark_natural_loops(md_blk_t *blks, uint32_t b0, uint32_t nb, const int *idom) {
    int *pred_head = malloc(nb * sizeof *pred_head);
    int *pred_to = NULL, *pred_next = NULL;
    int *q = malloc(nb * sizeof *q);
    uint8_t *seen = malloc(nb);
    size_t pe = 0, pecap = 0;
    int ok = 0;
    if (!pred_head || !q || !seen) goto out;
    for (uint32_t i = 0; i < nb; i++) pred_head[i] = -1;

    for (uint32_t i = 0; i < nb; i++) {
        const md_blk_t *b = &blks[b0 + i];
        int total_s = b->succ_n + b->succ_ext_n;
        for (int k = 0; k < total_s; k++) {
            int s = (k < b->succ_n) ? b->succ[k] : b->succ_ext[k - b->succ_n];
            if (s < 0 || (uint32_t)s >= nb) continue;
            if (pe == pecap) {
                size_t nc = pecap ? pecap * 2 : (size_t)nb * 2 + 16;
                int *nt = realloc(pred_to, nc * sizeof *nt);
                int *nn = realloc(pred_next, nc * sizeof *nn);
                if (!nt || !nn) { free(nt); free(nn); goto out; }
                pred_to = nt; pred_next = nn; pecap = nc;
            }
            pred_to[pe] = (int)i;
            pred_next[pe] = pred_head[s];
            pred_head[s] = (int)pe++;
        }
    }

    for (uint32_t u = 0; u < nb; u++) {
        if (idom[u] < 0) continue; // unreachable
        const md_blk_t *bu = &blks[b0 + u];
        int total_s = bu->succ_n + bu->succ_ext_n;
        for (int k = 0; k < total_s; k++) {
            int v = (k < bu->succ_n) ? bu->succ[k] : bu->succ_ext[k - bu->succ_n];
            if (v < 0 || (uint32_t)v >= nb) continue;
            if (!md_dom_check(idom, (int)nb, v, (int)u)) continue; // not a back-edge
            // Natural loop for back-edge u -> v: mark header v and reverse-walk predecessors from u to v.
            memset(seen, 0, nb);
            seen[v] = 1;
            blks[b0 + (uint32_t)v].in_loop = 1;
            int qh = 0, qt = 0;
            if (!seen[u]) {
                seen[u] = 1;
                blks[b0 + u].in_loop = 1;
                q[qt++] = (int)u;
            }
            while (qh < qt) {
                int cur = q[qh++];
                for (int e = pred_head[cur]; e >= 0; e = pred_next[e]) {
                    int p = pred_to[e];
                    if (p >= 0 && (uint32_t)p < nb && !seen[p]) {
                        seen[p] = 1;
                        blks[b0 + (uint32_t)p].in_loop = 1;
                        q[qt++] = p;
                    }
                }
            }
        }
    }
    ok = 1;
out:
    free(pred_head); free(pred_to); free(pred_next); free(q); free(seen);
    return ok;
}

static int md_emit_load_seq(md_chunk_t *dst, uint32_t *nb,
                            uint32_t ty_u32, uint32_t ty_bool, uint32_t ty_ptr_psb_u32,
                            uint32_t hptr, uint32_t hv_v, uint32_t hs_v,
                            uint32_t c_zero, uint32_t c_word_idx, uint32_t c_bound,
                            uint32_t off, uint32_t bound_c, uint32_t ld_type, uint32_t out_id) {
    uint32_t p_id = hptr;
    if ((off >> 2) != 0u) {
        p_id = (*nb)++;
        uint32_t pac[5] = {5u << 16 | PC_OpPtrAccessChain, ty_ptr_psb_u32, p_id, hptr, c_word_idx};
        if (!md_chunk_put(dst, pac, 5)) return 0;
    }
    uint32_t raw_id = (*nb)++;
    uint32_t ld[6] = {6u << 16 | PC_OpLoad, ty_u32, raw_id, p_id, PC_MemAligned, 4u};
    if (!md_chunk_put(dst, ld, 6)) return 0;
    uint32_t ok_id = hv_v;
    if (bound_c > 0u) {
        uint32_t cmp_id = (*nb)++;
        ok_id = (*nb)++;
        uint32_t cmp[5] = {5u << 16 | PC_OpUGreaterThanEqual, ty_bool, cmp_id, hs_v, c_bound};
        uint32_t land[5] = {5u << 16 | PC_OpLogicalAnd, ty_bool, ok_id, hv_v, cmp_id};
        if (!md_chunk_put(dst, cmp, 5) || !md_chunk_put(dst, land, 5)) return 0;
    }
    if (ld_type == ty_u32) {
        uint32_t sel[6] = {6u << 16 | PC_OpSelect, ty_u32, out_id, ok_id, raw_id, c_zero};
        if (!md_chunk_put(dst, sel, 6)) return 0;
    } else {
        uint32_t sel_id = (*nb)++;
        uint32_t sel[6] = {6u << 16 | PC_OpSelect, ty_u32, sel_id, ok_id, raw_id, c_zero};
        uint32_t bc[4] = {4u << 16 | PC_OpBitcast, ld_type, out_id, sel_id};
        if (!md_chunk_put(dst, sel, 6) || !md_chunk_put(dst, bc, 4)) return 0;
    }
    return 1;
}

uint32_t *vka_spv_mat_defer(const uint32_t *w, size_t nw, size_t *out_nw, int *deferred, char *err, size_t errn) {
    if (out_nw) *out_nw = 0;
    if (deferred) *deferred = 0;
    if (err && errn) err[0] = 0;
    if (!w || nw < 5 || w[0] != 0x07230203u) {
        if (err && errn) snprintf(err, errn, "not SPIR-V");
        return NULL;
    }
    uint32_t bound = w[3];
    if (bound < 4 || bound > (1u << 24)) {
        if (err && errn) snprintf(err, errn, "invalid SPIR-V id bound %u", bound);
        return NULL;
    }

    // Quick scan: count instructions, check PSB64 addressing model and at least 16 OpVariable Function.
    int has_psb64 = 0;
    size_t ninst = 0, first_fn_inst = SIZE_MAX, fn_vars = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t len = w[i] >> 16, op = w[i] & 0xffffu;
        if (!len || i + len > nw) {
            if (err && errn) snprintf(err, errn, "malformed instruction at word %zu", i);
            return NULL;
        }
        if (op == PC_OpMemoryModel && len >= 3 && w[i + 1] == PC_AddrPSB64) has_psb64 = 1;
        else if (op == PC_OpFunction && first_fn_inst == SIZE_MAX) first_fn_inst = ninst;
        else if (op == PC_OpVariable && len >= 4 && w[i + 3] == PC_SCFunction) fn_vars++;
        ninst++;
        i += len;
    }
    if (!has_psb64 || first_fn_inst == SIZE_MAX || fn_vars < 16) return NULL;

    // Allocate index arrays.
    md_inst_t *insts = calloc(ninst, sizeof *insts);
    uint32_t *ptr_sc = calloc(bound, sizeof *ptr_sc);
    uint32_t *ptr_elem = calloc(bound, sizeof *ptr_elem);
    uint32_t *ptr_stride = calloc(bound, sizeof *ptr_stride);
    uint32_t *var_sc = calloc(bound, sizeof *var_sc);
    uint32_t *def_inst = calloc(bound, sizeof *def_inst); // inst_idx + 1
    uint32_t *def_blk = calloc(bound, sizeof *def_blk);
    uint8_t *is_const = calloc(bound, sizeof *is_const);
    uint32_t *const_val = calloc(bound, sizeof *const_val);
    uint32_t *blk_id_to_idx = calloc(bound, sizeof *blk_id_to_idx); // blk_idx + 1
    uint32_t *blk_cond_sz = calloc(bound, sizeof *blk_cond_sz);
    uint32_t *blk_cond_bound = calloc(bound, sizeof *blk_cond_bound);
    uint8_t *blk_has_cond = calloc(bound, sizeof *blk_has_cond);
    md_st_vec_t *f_stores = calloc(bound, sizeof *f_stores);
    md_ld_vec_t *f_loads = calloc(bound, sizeof *f_loads);
    md_blk_t *blks = NULL; size_t nblk = 0, cblk = 0;
    md_fn_t *fns = NULL; size_t nfn = 0, cfn = 0;
    pc_uconst_t *uconsts = NULL; size_t nuconsts = 0, cuconsts = 0;
    pc_uconst_t *new_uconsts = NULL; size_t n_new_uconsts = 0, c_new_uconsts = 0;
    md_cand_t *cands = NULL; size_t ncands = 0, ccands = 0;
    uint8_t *is_inter = NULL;
    uint8_t *fn_var_escaped = NULL;
    uint32_t *id_total_uses = NULL;
    uint32_t *ld_to_cand = NULL;
    md_use_t *uses_buf = NULL;
    uint32_t *use_head = NULL, *use_cnt = NULL, *use_bad = NULL;
    md_chunk_t *ins_before = NULL, *ins_after = NULL;
    uint8_t *del_inst = NULL;
    uint32_t *rew_words = NULL;
    int *idom = NULL;
    vec_t o = {0};
    uint32_t *ret = NULL;

    fn_var_escaped = calloc(bound, 1);
    id_total_uses = calloc(bound, sizeof *id_total_uses);
    if (!insts || !ptr_sc || !ptr_elem || !ptr_stride || !var_sc || !def_inst || !def_blk ||
        !is_const || !const_val || !blk_id_to_idx || !blk_cond_sz || !blk_cond_bound ||
        !blk_has_cond || !f_stores || !f_loads || !fn_var_escaped || !id_total_uses) {
        if (err && errn) snprintf(err, errn, "out of memory");
        goto done;
    }

    uint32_t ty_u32 = 0, ty_bool = 0, ty_v2u = 0, ty_u64 = 0;
    uint32_t ty_ptr_fn_u32 = 0, ty_ptr_fn_bool = 0, ty_ptr_psb_u32 = 0;
    int psb_writes = 0;
    uint32_t cur_blk_id = 0;
    size_t cur_fn_idx = SIZE_MAX, cur_blk_idx = SIZE_MAX;

    // Pass 1: parse all instructions, types, constants, functions, blocks, Function stores/loads, and check PSB writes/atomics/barriers.
    size_t ii = 0;
    for (size_t pos = 5; pos < nw; ii++) {
        uint32_t len = w[pos] >> 16, op = w[pos] & 0xffffu;
        if (op == PC_OpFunction && len >= 5) {
            if (nfn == cfn) {
                size_t nc = cfn ? cfn * 2 : 16;
                md_fn_t *nf = realloc(fns, nc * sizeof *nf);
                if (!nf) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
                fns = nf; cfn = nc;
            }
            cur_fn_idx = nfn++;
            fns[cur_fn_idx] = (md_fn_t){w[pos + 2], (uint32_t)ii, 0, UINT32_MAX, (uint32_t)nblk, 0};
            cur_blk_id = 0; cur_blk_idx = SIZE_MAX;
        } else if (op == PC_OpFunctionEnd && cur_fn_idx != SIZE_MAX) {
            fns[cur_fn_idx].end_inst = (uint32_t)ii;
            fns[cur_fn_idx].blk_count = (uint32_t)nblk - fns[cur_fn_idx].blk_start;
            cur_fn_idx = SIZE_MAX; cur_blk_id = 0; cur_blk_idx = SIZE_MAX;
        } else if (op == PC_OpLabel && len >= 2 && cur_fn_idx != SIZE_MAX) {
            cur_blk_id = w[pos + 1];
            if (nblk == cblk) {
                size_t nc = cblk ? cblk * 2 : 256;
                md_blk_t *nbp = realloc(blks, nc * sizeof *nbp);
                if (!nbp) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
                blks = nbp; cblk = nc;
            }
            cur_blk_idx = nblk++;
            blks[cur_blk_idx] = (md_blk_t){cur_blk_id, (uint32_t)ii, UINT32_MAX, UINT32_MAX, (uint32_t)cur_fn_idx, 0, 0, {0,0,0,0}, NULL, 0, 0};
            if (cur_blk_id < bound) blk_id_to_idx[cur_blk_id] = (uint32_t)(cur_blk_idx + 1);
            if (fns[cur_fn_idx].entry_label_inst == UINT32_MAX) fns[cur_fn_idx].entry_label_inst = (uint32_t)ii;
        }
        insts[ii] = (md_inst_t){(uint32_t)pos, (uint16_t)op, (uint16_t)len, cur_blk_id};

        if (cur_blk_idx != SIZE_MAX) {
            if (blks[cur_blk_idx].first_nonphi_inst == UINT32_MAX &&
                op != PC_OpLabel && op != PC_OpPhi && op != PC_OpVariable)
                blks[cur_blk_idx].first_nonphi_inst = (uint32_t)ii;
            if (op == PC_OpBranch || op == PC_OpBranchConditional || op == PC_OpSwitch ||
                op == PC_OpKill || op == PC_OpReturn || op == PC_OpReturnValue || op == PC_OpUnreachable) {
                uint32_t ins_pt = (uint32_t)ii;
                if (ii > 0 && (insts[ii - 1].op == PC_OpSelectionMerge || insts[ii - 1].op == PC_OpLoopMerge))
                    ins_pt = (uint32_t)(ii - 1);
                blks[cur_blk_idx].term_ins_inst = ins_pt;
            }
            if (op == PC_OpLoopMerge)
                blks[cur_blk_idx].in_loop = 1; // loop header itself is always inside its loop
        }

        if (op == PC_OpTypeBool && len >= 2 && w[pos + 1] < bound) ty_bool = w[pos + 1];
        else if (op == PC_OpTypeInt && len >= 4 && w[pos + 1] < bound) {
            if (w[pos + 2] == 32 && w[pos + 3] == 0) ty_u32 = w[pos + 1];
            else if (w[pos + 2] == 64 && w[pos + 3] == 0) ty_u64 = w[pos + 1];
        } else if (op == PC_OpTypeVector && len >= 4 && w[pos + 1] < bound) {
            if (ty_u32 && w[pos + 2] == ty_u32 && w[pos + 3] == 2) ty_v2u = w[pos + 1];
        } else if (op == PC_OpTypePointer && len >= 4 && w[pos + 1] < bound) {
            ptr_sc[w[pos + 1]] = w[pos + 2];
            ptr_elem[w[pos + 1]] = w[pos + 3];
            if (w[pos + 2] == PC_SCFunction && ty_u32 && w[pos + 3] == ty_u32) ty_ptr_fn_u32 = w[pos + 1];
            if (w[pos + 2] == PC_SCFunction && ty_bool && w[pos + 3] == ty_bool) ty_ptr_fn_bool = w[pos + 1];
        } else if (op == PC_OpDecorate && len >= 4 && w[pos + 2] == PC_DecArrayStride && w[pos + 1] < bound) {
            ptr_stride[w[pos + 1]] = w[pos + 3];
        } else if (op == PC_OpConstant && len == 4 && w[pos + 2] < bound) {
            is_const[w[pos + 2]] = 1;
            const_val[w[pos + 2]] = w[pos + 3];
            if (ty_u32 && w[pos + 1] == ty_u32) {
                if (nuconsts == cuconsts) {
                    size_t nc = cuconsts ? cuconsts * 2 : 256;
                    pc_uconst_t *nu = realloc(uconsts, nc * sizeof *nu);
                    if (!nu) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
                    uconsts = nu; cuconsts = nc;
                }
                uconsts[nuconsts++] = (pc_uconst_t){w[pos + 3], w[pos + 2]};
            }
        } else if ((op == PC_OpConstantNull || op == PC_OpConstantFalse) && len >= 3 && w[pos + 2] < bound) {
            is_const[w[pos + 2]] = 1; const_val[w[pos + 2]] = 0;
        } else if (op == PC_OpConstantTrue && len >= 3 && w[pos + 2] < bound) {
            is_const[w[pos + 2]] = 1; const_val[w[pos + 2]] = 1;
        } else if (op == PC_OpVariable && len >= 4 && w[pos + 2] < bound) {
            var_sc[w[pos + 2]] = w[pos + 3];
            def_inst[w[pos + 2]] = (uint32_t)(ii + 1);
            def_blk[w[pos + 2]] = cur_blk_id;
        } else if (op == PC_OpStore && len >= 3) {
            uint32_t ptr = w[pos + 1], val = w[pos + 2];
            if (ptr < bound && var_sc[ptr] == PC_SCFunction) {
                md_st_vec_t *sv = &f_stores[ptr];
                if (sv->n == sv->cap) {
                    uint32_t nc = sv->cap ? sv->cap * 2 : 4;
                    md_st_t *na = realloc(sv->a, nc * sizeof *na);
                    if (!na) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
                    sv->a = na; sv->cap = nc;
                }
                sv->a[sv->n++] = (md_st_t){val, cur_blk_id, (uint32_t)ii};
            } else if (ptr < bound && def_inst[ptr]) {
                uint32_t pt = w[insts[def_inst[ptr] - 1].pos + 1];
                if (pt < bound && ptr_sc[pt] == PC_SCPSB) psb_writes++;
            }
        } else if (op == PC_OpControlBarrier || op == PC_OpMemoryBarrier) {
            psb_writes++; // conservative coherence guard: never defer PSB loads across sync/memory barriers
        } else if (op == PC_OpCopyMemory || op == PC_OpCopyMemorySized) {
            uint32_t p0 = (len >= 2) ? w[pos + 1] : 0;
            if (p0 < bound && def_inst[p0]) {
                uint32_t pt = w[insts[def_inst[p0] - 1].pos + 1];
                if (pt < bound && ptr_sc[pt] == PC_SCPSB) psb_writes++;
            }
        } else if ((op >= PC_OpAtomicLoad && op <= PC_OpAtomicXor) ||
                   op == PC_OpAtomicFMinEXT || op == PC_OpAtomicFMaxEXT || op == PC_OpAtomicFAddEXT) {
            uint32_t ptr = (len >= 4) ? w[pos + 3] : 0;
            if (ptr < bound && def_inst[ptr]) {
                uint32_t pt = w[insts[def_inst[ptr] - 1].pos + 1];
                if (pt < bound && ptr_sc[pt] == PC_SCPSB) psb_writes++;
            }
            if (len >= 3 && w[pos + 2] < bound) {
                def_inst[w[pos + 2]] = (uint32_t)(ii + 1);
                def_blk[w[pos + 2]] = cur_blk_id;
            }
        } else if (op == PC_OpLoad && len >= 4 && w[pos + 2] < bound) {
            def_inst[w[pos + 2]] = (uint32_t)(ii + 1);
            def_blk[w[pos + 2]] = cur_blk_id;
            uint32_t ptr = w[pos + 3];
            if (ptr < bound && var_sc[ptr] == PC_SCFunction) {
                md_ld_vec_t *lv = &f_loads[ptr];
                if (lv->n == lv->cap) {
                    uint32_t nc = lv->cap ? lv->cap * 2 : 4;
                    md_ld_t *na = realloc(lv->a, nc * sizeof *na);
                    if (!na) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
                    lv->a = na; lv->cap = nc;
                }
                lv->a[lv->n++] = (md_ld_t){w[pos + 2], cur_blk_id, (uint32_t)ii};
            }
        } else if (ii >= first_fn_inst && len >= 3 && w[pos + 2] < bound &&
                   op != PC_OpBranch && op != PC_OpBranchConditional && op != PC_OpSwitch &&
                   op != PC_OpSelectionMerge && op != PC_OpLoopMerge && op != PC_OpLabel &&
                   op != PC_OpReturn && op != PC_OpReturnValue && op != PC_OpKill && op != PC_OpUnreachable &&
                   op != PC_OpFunction && op != PC_OpFunctionEnd && op != 99) {
            def_inst[w[pos + 2]] = (uint32_t)(ii + 1);
            def_blk[w[pos + 2]] = cur_blk_id;
        }
        pos += len;
    }

    // Strict read-only PhysicalStorageBuffer & barrier-free requirement!
    if (psb_writes > 0) goto done;

    // Scan function bodies for: (1) escaped Function variables (referenced outside direct OpLoad/OpStore),
    // and (2) total SSA reference counts (to ensure deleted sv/ssv copy loads have exactly 1 use).
    for (size_t idx = first_fn_inst; idx < ninst; idx++) {
        uint32_t op = insts[idx].op, len = insts[idx].len, pos = insts[idx].pos;
        if (op == PC_OpVariable || op == PC_OpFunction || op == PC_OpFunctionEnd || op == PC_OpLabel ||
            op == PC_OpSelectionMerge || op == PC_OpLoopMerge || op == PC_OpBranch) continue;
        int has_res = (op != PC_OpStore && op != PC_OpCopyMemory && op != PC_OpCopyMemorySized &&
                       op != PC_OpBranchConditional && op != PC_OpSwitch && op != PC_OpReturn &&
                       op != PC_OpReturnValue && op != PC_OpKill && op != PC_OpUnreachable && op != 99);
        for (uint32_t k = 1; k < len; k++) {
            if (has_res && (k == 1 || k == 2)) continue;
            uint32_t id = w[pos + k];
            if (id < bound) {
                id_total_uses[id]++;
                if (var_sc[id] == PC_SCFunction) {
                    int direct_rw = (op == PC_OpLoad && k == 3) || (op == PC_OpStore && k == 1);
                    if (!direct_rw) fn_var_escaped[id] = 1;
                }
            }
        }
    }

    // Find an existing PSB uint pointer type with ArrayStride 4 (guaranteed after vka_spv_psb_ptr_chain!).
    for (uint32_t tid = 0; tid < bound; tid++) {
        if (ptr_sc[tid] == PC_SCPSB && ptr_elem[tid] == ty_u32 && ptr_stride[tid] == 4u) {
            ty_ptr_psb_u32 = tid;
            break;
        }
    }
    if (!ty_u32 || !ty_bool || !ty_v2u || !ty_u64 || !ty_ptr_psb_u32) goto done;

    // Populate CFG successors AND map conditional bounds-check blocks !(size < bound_c).
    for (size_t bi = 0; bi < nblk; bi++) {
        md_blk_t *b = &blks[bi];
        if (b->term_ins_inst == UINT32_MAX) continue;
        // Find actual terminator instruction (may be term_ins_inst or term_ins_inst + 1 if merge preceded it).
        uint32_t ti = b->term_ins_inst;
        if (insts[ti].op == PC_OpSelectionMerge || insts[ti].op == PC_OpLoopMerge) ti++;
        if (ti >= ninst) continue;
        uint32_t op = insts[ti].op, len = insts[ti].len, pos = insts[ti].pos;
        uint32_t b0 = fns[b->fn_idx].blk_start;
        uint32_t targets[2]; int nt = 0;
        if (op == PC_OpBranch && len >= 2) {
            targets[nt++] = w[pos + 1];
        } else if (op == PC_OpBranchConditional && len >= 4) {
            uint32_t cond = w[pos + 1], t_blk = w[pos + 2], f_blk = w[pos + 3];
            targets[nt++] = t_blk; targets[nt++] = f_blk;
            // Check cond = OpLogicalNot(OpULessThan(bitcast?(sz), const_bound))
            if (cond < bound && def_inst[cond] && t_blk < bound) {
                const md_inst_t *ci = &insts[def_inst[cond] - 1];
                if (ci->op == PC_OpLogicalNot && ci->len == 4) {
                    uint32_t inn = w[ci->pos + 3];
                    if (inn < bound && def_inst[inn]) {
                        const md_inst_t *li = &insts[def_inst[inn] - 1];
                        if (li->op == PC_OpULessThan && li->len == 5) {
                            uint32_t lhs = w[li->pos + 3], rhs = w[li->pos + 4];
                            if (lhs < bound && rhs < bound && is_const[rhs]) {
                                uint32_t sz_id = lhs;
                                if (def_inst[sz_id] && insts[def_inst[sz_id] - 1].op == PC_OpBitcast &&
                                    insts[def_inst[sz_id] - 1].len == 4)
                                    sz_id = w[insts[def_inst[sz_id] - 1].pos + 3];
                                if (sz_id < bound) {
                                    blk_has_cond[t_blk] = 1;
                                    blk_cond_sz[t_blk] = sz_id;
                                    blk_cond_bound[t_blk] = const_val[rhs];
                                }
                            }
                        }
                    }
                }
            }
        } else if (op == PC_OpSwitch && len >= 3) {
            // default at pos+2, then pairs (lit, target) at pos+3, pos+4, ...
            uint32_t def_t = w[pos + 2];
            if (def_t < bound && blk_id_to_idx[def_t]) {
                int s = (int)(blk_id_to_idx[def_t] - 1 - b0);
                b->succ[b->succ_n++] = s;
            }
            for (uint32_t k = 4; k < len; k += 2) {
                uint32_t tgt = w[pos + k];
                if (tgt < bound && blk_id_to_idx[tgt]) {
                    int s = (int)(blk_id_to_idx[tgt] - 1 - b0);
                    if (b->succ_n < 4) b->succ[b->succ_n++] = s;
                    else {
                        if (b->succ_ext_n == b->succ_ext_cap) {
                            int nc = b->succ_ext_cap ? b->succ_ext_cap * 2 : 8;
                            int *ns = realloc(b->succ_ext, (size_t)nc * sizeof *ns);
                            if (!ns) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
                            b->succ_ext = ns; b->succ_ext_cap = nc;
                        }
                        b->succ_ext[b->succ_ext_n++] = s;
                    }
                }
            }
        }
        for (int k = 0; k < nt; k++) {
            uint32_t tgt = targets[k];
            if (tgt < bound && blk_id_to_idx[tgt]) {
                int s = (int)(blk_id_to_idx[tgt] - 1 - b0);
                if (b->succ_n < 4) b->succ[b->succ_n++] = s;
            }
        }
    }

    // Pass 2: match 3-path waterfall material Function variables!
    md_ctx_t ctx = {w, insts, bound, def_inst, var_sc, is_const, const_val};
    for (uint32_t v = 0; v < bound; v++) {
        if (var_sc[v] != PC_SCFunction || fn_var_escaped[v]) continue;
        if (f_stores[v].n != 2 || f_loads[v].n != 1) continue;
        md_trace_t t0 = md_trace_psb(&ctx, f_stores[v].a[0].val, 0);
        md_trace_t t1 = md_trace_psb(&ctx, f_stores[v].a[1].val, 0);
        int dir_i = -1, var_i = -1;
        if (t0.kind == 3 && t1.kind == 2) { dir_i = 0; var_i = 1; }
        else if (t1.kind == 3 && t0.kind == 2) { dir_i = 1; var_i = 0; }
        else continue;
        md_trace_t dt = (dir_i == 0) ? t0 : t1;
        md_trace_t vt = (var_i == 0) ? t0 : t1;
        if (!dt.valid) continue;
        uint32_t d_blk = f_stores[v].a[dir_i].blk;
        uint32_t m_blk = f_stores[v].a[var_i].blk;
        uint32_t sv = vt.var_id;
        if (sv >= bound || fn_var_escaped[sv] || !f_stores[sv].n) continue;

        md_cand_t cand;
        memset(&cand, 0, sizeof cand);
        cand.v = v; cand.sv = sv; cand.off = dt.off;
        cand.ld_id = f_loads[v].a[0].res_id;
        cand.ld_blk = f_loads[v].a[0].blk;
        cand.ld_inst = f_loads[v].a[0].inst_idx;
        cand.ld_type = w[insts[cand.ld_inst].pos + 1];
        cand.d_blk = d_blk; cand.d_lo = dt.lo; cand.d_hi = dt.hi; cand.d_val = dt.valid;
        cand.m_blk = m_blk; cand.group_id = -1;

        int ok = 1;
        for (uint32_t s = 0; s < f_stores[sv].n; s++) {
            md_trace_t st = md_trace_psb(&ctx, f_stores[sv].a[s].val, 0);
            uint32_t sb = f_stores[sv].a[s].blk;
            if (st.kind == 3) {
                if (st.off != dt.off || !st.valid || cand.nloop >= 8) { ok = 0; break; }
                cand.loop[cand.nloop++] = (md_loop_info_t){sb, st.lo, st.hi, st.valid};
            } else if (st.kind == 2) {
                uint32_t ssv = st.var_id;
                if (ssv >= bound || fn_var_escaped[ssv] || f_stores[ssv].n != 2 || cand.nssv >= 4 || cand.ncond >= 4) { ok = 0; break; }
                md_trace_t ss0 = md_trace_psb(&ctx, f_stores[ssv].a[0].val, 0);
                md_trace_t ss1 = md_trace_psb(&ctx, f_stores[ssv].a[1].val, 0);
                int pi = -1;
                if (ss0.kind == 3 && ss1.kind == 1) pi = 0;
                else if (ss1.kind == 3 && ss0.kind == 1) pi = 1;
                else { ok = 0; break; }
                md_trace_t pt = (pi == 0) ? ss0 : ss1;
                uint32_t pb = f_stores[ssv].a[pi].blk;
                if (pt.off != dt.off || !pt.valid || pb >= bound || !blk_has_cond[pb]) { ok = 0; break; }
                cand.cond[cand.ncond++] = (md_cond_info_t){sb, pb, pt.lo, pt.hi, pt.valid, blk_cond_sz[pb], blk_cond_bound[pb]};
                cand.ssv[cand.nssv++] = ssv;
            } else {
                ok = 0; break;
            }
        }
        // Strictly require 3-path waterfall (nloop > 0): 2-path non-spilling shaders already win cleanly from PAC alone.
        if (!ok || cand.nloop == 0) continue;
        cand.bound_c = (cand.ncond > 0) ? cand.cond[0].bound_c : 0u;
        // Verify all cond paths agree on bound_c (in practice ncond is 0 or 1).
        for (uint32_t k = 1; k < cand.ncond; k++) {
            if (cand.cond[k].bound_c != cand.bound_c) { ok = 0; break; }
        }
        if (!ok) continue;

        if (ncands == ccands) {
            size_t nc = ccands ? ccands * 2 : 128;
            md_cand_t *na = realloc(cands, nc * sizeof *na);
            if (!na) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
            cands = na; ccands = nc;
        }
        cands[ncands++] = cand;
    }

    if (ncands < 16) goto done;

    // Exclude any candidate whose v appears as another candidate's sv or ssv!
    is_inter = calloc(bound, 1);
    if (!is_inter) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
    for (size_t i = 0; i < ncands; i++) {
        is_inter[cands[i].sv] = 1;
        for (uint32_t k = 0; k < cands[i].nssv; k++) is_inter[cands[i].ssv[k]] = 1;
    }
    size_t kept = 0;
    for (size_t i = 0; i < ncands; i++) {
        if (!is_inter[cands[i].v]) cands[kept++] = cands[i];
    }
    ncands = kept;
    if (ncands < 16) goto done;

    // Group candidates by exact handle signature (d_blk, d_lo, d_hi, d_val, m_blk, ld_blk, cond handle signature).
    typedef struct {
        uint32_t d_blk, d_lo, d_hi, d_val, m_blk, ld_blk;
        uint32_t ncond;
        uint32_t c_sb[4], c_lo[4], c_hi[4], c_val[4], c_sz[4];
        md_loop_info_t lmap[16];
        uint32_t nlmap;
        uint32_t count;
        int valid;
    } md_grp_t;
    md_grp_t grps[16];
    int ngrp = 0;
    for (size_t i = 0; i < ncands; i++) {
        md_cand_t *c = &cands[i];
        int found = -1;
        for (int g = 0; g < ngrp; g++) {
            if (grps[g].d_blk == c->d_blk && grps[g].d_lo == c->d_lo && grps[g].d_hi == c->d_hi &&
                grps[g].d_val == c->d_val && grps[g].m_blk == c->m_blk && grps[g].ld_blk == c->ld_blk &&
                grps[g].ncond == c->ncond) {
                int eq = 1;
                for (uint32_t k = 0; k < c->ncond; k++) {
                    if (grps[g].c_sb[k] != c->cond[k].sb || grps[g].c_lo[k] != c->cond[k].lo ||
                        grps[g].c_hi[k] != c->cond[k].hi || grps[g].c_val[k] != c->cond[k].valid ||
                        grps[g].c_sz[k] != c->cond[k].sz) { eq = 0; break; }
                }
                if (eq) { found = g; break; }
            }
        }
        if (found < 0) {
            if (ngrp >= 16) continue;
            found = ngrp++;
            memset(&grps[found], 0, sizeof grps[found]);
            grps[found].d_blk = c->d_blk; grps[found].d_lo = c->d_lo; grps[found].d_hi = c->d_hi;
            grps[found].d_val = c->d_val; grps[found].m_blk = c->m_blk; grps[found].ld_blk = c->ld_blk;
            grps[found].ncond = c->ncond;
            for (uint32_t k = 0; k < c->ncond; k++) {
                grps[found].c_sb[k] = c->cond[k].sb; grps[found].c_lo[k] = c->cond[k].lo;
                grps[found].c_hi[k] = c->cond[k].hi; grps[found].c_val[k] = c->cond[k].valid;
                grps[found].c_sz[k] = c->cond[k].sz;
            }
            grps[found].valid = 1;
        }
        // Check/merge loop block handle consistency
        for (uint32_t k = 0; k < c->nloop; k++) {
            int lseen = 0;
            for (uint32_t j = 0; j < grps[found].nlmap; j++) {
                if (grps[found].lmap[j].blk == c->loop[k].blk) {
                    if (grps[found].lmap[j].lo != c->loop[k].lo ||
                        grps[found].lmap[j].hi != c->loop[k].hi ||
                        grps[found].lmap[j].valid != c->loop[k].valid)
                        grps[found].valid = 0;
                    lseen = 1; break;
                }
            }
            if (!lseen) {
                if (grps[found].nlmap < 16) grps[found].lmap[grps[found].nlmap++] = c->loop[k];
                else grps[found].valid = 0;
            }
        }
        c->group_id = found;
        grps[found].count++;
    }

    int any_valid_grp = 0;
    for (int g = 0; g < ngrp; g++) {
        if (grps[g].count < 16) grps[g].valid = 0;
        if (grps[g].valid) any_valid_grp = 1;
    }
    if (!any_valid_grp) goto done;

    // Collect ALL uses of every candidate's ld_id across all instructions (exact SSA operand classification!).
    ld_to_cand = calloc(bound, sizeof *ld_to_cand); // cand_idx + 1
    use_cnt = calloc(ncands, sizeof *use_cnt);
    use_bad = calloc(ncands, sizeof *use_bad);
    if (!ld_to_cand || !use_cnt || !use_bad) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
    for (size_t i = 0; i < ncands; i++) {
        if (cands[i].group_id >= 0 && grps[cands[i].group_id].valid && cands[i].ld_id < bound)
            ld_to_cand[cands[i].ld_id] = (uint32_t)(i + 1);
    }

    size_t tot_uses = 0;
    int op_words[64];
    for (size_t idx = first_fn_inst; idx < ninst; idx++) {
        uint32_t op = insts[idx].op, len = insts[idx].len, pos = insts[idx].pos;
        int nop = md_value_operand_words(op, len, op_words, 64);
        if (nop < 0) {
            // Conservative: if ANY word matches a candidate ld_id, mark that candidate unsafe for rematerialization!
            for (uint32_t k = 1; k < len; k++) {
                uint32_t id = w[pos + k];
                if (id < bound && ld_to_cand[id]) use_bad[ld_to_cand[id] - 1] = 1;
            }
            continue;
        }
        // Record classified SSA operand uses AND verify no non-operand word matches a candidate ld_id.
        int has_res = (op != PC_OpStore && op != PC_OpCopyMemory && op != PC_OpCopyMemorySized &&
                       op != PC_OpBranchConditional && op != PC_OpSwitch && op != PC_OpReturn &&
                       op != PC_OpReturnValue && op != PC_OpKill && op != PC_OpUnreachable &&
                       op != PC_OpLabel && op != PC_OpBranch && op != PC_OpSelectionMerge &&
                       op != PC_OpLoopMerge && op != PC_OpFunction && op != PC_OpFunctionEnd && op != 99);
        for (uint32_t k = 1; k < len; k++) {
            if (has_res && (k == 1 || k == 2)) continue;
            uint32_t id = w[pos + k];
            if (id < bound && ld_to_cand[id]) {
                int in_op = 0;
                for (int m = 0; m < nop; m++) {
                    if ((uint32_t)op_words[m] == k) { in_op = 1; break; }
                }
                if (in_op) {
                    use_cnt[ld_to_cand[id] - 1]++;
                    tot_uses++;
                } else {
                    use_bad[ld_to_cand[id] - 1] = 1;
                }
            }
        }
    }

    use_head = calloc(ncands + 1, sizeof *use_head);
    uses_buf = calloc(tot_uses ? tot_uses : 1, sizeof *uses_buf);
    if (!use_head || !uses_buf) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
    for (size_t i = 0; i < ncands; i++) use_head[i + 1] = use_head[i] + use_cnt[i];
    uint32_t *use_fill = calloc(ncands, sizeof *use_fill);
    if (!use_fill) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
    for (size_t idx = first_fn_inst; idx < ninst; idx++) {
        uint32_t op = insts[idx].op, len = insts[idx].len, pos = insts[idx].pos;
        int nop = md_value_operand_words(op, len, op_words, 64);
        if (nop <= 0) continue;
        for (int m = 0; m < nop; m++) {
            uint32_t id = w[pos + (uint32_t)op_words[m]];
            if (id < bound && ld_to_cand[id]) {
                uint32_t ci = ld_to_cand[id] - 1;
                uint32_t slot = use_head[ci] + use_fill[ci]++;
                uses_buf[slot] = (md_use_t){(uint32_t)idx, (uint16_t)op_words[m], insts[idx].blk};
            }
        }
    }
    free(use_fill);

    // Prepare u32 constant lookup + insertion buffers + copy of original words (for operand rewrites).
    if (nuconsts > 1) qsort(uconsts, nuconsts, sizeof *uconsts, pc_uconst_cmp);
    uint32_t nb = bound;

    // Helper macro to ensure uint32 constant `val` exists and return its ID.
#define ENSURE_UCONST(val_, out_cid_) do { \
        uint32_t _v = (val_); \
        uint32_t _cid = pc_uconst_find(uconsts, nuconsts, _v); \
        if (!_cid) { \
            for (size_t _k = 0; _k < n_new_uconsts; _k++) { \
                if (new_uconsts[_k].val == _v) { _cid = new_uconsts[_k].cid; break; } \
            } \
        } \
        if (!_cid) { \
            if (n_new_uconsts == c_new_uconsts) { \
                size_t _nc = c_new_uconsts ? c_new_uconsts * 2 : 128; \
                pc_uconst_t *_p = realloc(new_uconsts, _nc * sizeof *_p); \
                if (!_p) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; } \
                new_uconsts = _p; c_new_uconsts = _nc; \
            } \
            _cid = nb++; \
            new_uconsts[n_new_uconsts++] = (pc_uconst_t){_v, _cid}; \
        } \
        (out_cid_) = _cid; \
    } while (0)

    int need_ptr_fn_u32 = (!ty_ptr_fn_u32);
    int need_ptr_fn_bool = (!ty_ptr_fn_bool);
    if (need_ptr_fn_u32) ty_ptr_fn_u32 = nb++;
    if (need_ptr_fn_bool) ty_ptr_fn_bool = nb++;

    uint32_t c_zero = 0, c_all1 = 0;
    ENSURE_UCONST(0u, c_zero);
    ENSURE_UCONST(0xffffffffu, c_all1);

    ins_before = calloc(ninst, sizeof *ins_before);
    ins_after = calloc(ninst, sizeof *ins_after);
    del_inst = calloc(ninst, 1);
    rew_words = malloc(nw * sizeof *rew_words);
    if (!ins_before || !ins_after || !del_inst || !rew_words) {
        if (err && errn) snprintf(err, errn, "out of memory");
        goto done;
    }
    memcpy(rew_words, w, nw * sizeof *rew_words);

    int total_deferred = 0;
    uint32_t idom_fn = UINT32_MAX;

    for (int g = 0; g < ngrp; g++) {
        if (!grps[g].valid) continue;
        md_grp_t *gr = &grps[g];
        if (gr->ld_blk >= bound || !blk_id_to_idx[gr->ld_blk]) continue;
        uint32_t ld_bi = blk_id_to_idx[gr->ld_blk] - 1;
        uint32_t fn_idx = blks[ld_bi].fn_idx;
        md_fn_t *fn = &fns[fn_idx];
        uint32_t b0 = fn->blk_start, bcnt = fn->blk_count;
        if (fn->entry_label_inst == UINT32_MAX || bcnt == 0) continue;

        if (idom_fn != fn_idx) {
            free(idom);
            idom = md_compute_idom(blks, b0, bcnt);
            if (!idom || !md_mark_natural_loops(blks, b0, bcnt, idom)) {
                if (err && errn) snprintf(err, errn, "out of memory");
                goto done;
            }
            idom_fn = fn_idx;
        }

        // Require distinct blocks for direct/merge/load and ensure no loop/cond store lands in m_blk or ld_blk.
        if (gr->d_blk == gr->m_blk || gr->d_blk == gr->ld_blk || gr->m_blk == gr->ld_blk) continue;
        int blk_sep_ok = 1;
        for (uint32_t k = 0; k < gr->nlmap; k++)
            if (gr->lmap[k].blk == gr->m_blk || gr->lmap[k].blk == gr->ld_blk) blk_sep_ok = 0;
        for (uint32_t k = 0; k < gr->ncond; k++)
            if (gr->c_sb[k] == gr->m_blk || gr->c_sb[k] == gr->ld_blk) blk_sep_ok = 0;
        if (!blk_sep_ok) continue;

        // Verify dominance of ALL handle values at their respective store blocks!
        int dom_ok = 1;
#define CHECK_DOM(val_id_, dst_blk_id_) do { \
            uint32_t _vid = (val_id_), _db = (dst_blk_id_); \
            if (_vid >= bound || _db >= bound || !blk_id_to_idx[_db]) { dom_ok = 0; } \
            else if (def_blk[_vid]) { \
                uint32_t _sb = def_blk[_vid]; \
                if (_sb >= bound || !blk_id_to_idx[_sb]) dom_ok = 0; \
                else { \
                    int _sl = (int)(blk_id_to_idx[_sb] - 1 - b0); \
                    int _dl = (int)(blk_id_to_idx[_db] - 1 - b0); \
                    if (!md_dom_check(idom, (int)bcnt, _sl, _dl)) dom_ok = 0; \
                } \
            } \
        } while (0)
        CHECK_DOM(gr->d_lo, gr->d_blk); CHECK_DOM(gr->d_hi, gr->d_blk); CHECK_DOM(gr->d_val, gr->d_blk);
        for (uint32_t k = 0; k < gr->nlmap && dom_ok; k++) {
            CHECK_DOM(gr->lmap[k].lo, gr->lmap[k].blk);
            CHECK_DOM(gr->lmap[k].hi, gr->lmap[k].blk);
            CHECK_DOM(gr->lmap[k].valid, gr->lmap[k].blk);
        }
        for (uint32_t k = 0; k < gr->ncond && dom_ok; k++) {
            CHECK_DOM(gr->c_lo[k], gr->c_sb[k]); CHECK_DOM(gr->c_hi[k], gr->c_sb[k]);
            CHECK_DOM(gr->c_val[k], gr->c_sb[k]); CHECK_DOM(gr->c_sz[k], gr->c_sb[k]);
        }
#undef CHECK_DOM
        if (!dom_ok) continue;

        // Verify all required block insertion points exist.
        if (blks[blk_id_to_idx[gr->d_blk] - 1].term_ins_inst == UINT32_MAX ||
            blks[blk_id_to_idx[gr->m_blk] - 1].term_ins_inst == UINT32_MAX ||
            blks[ld_bi].first_nonphi_inst == UINT32_MAX)
            continue;
        int pts_ok = 1;
        for (uint32_t k = 0; k < gr->nlmap; k++)
            if (blks[blk_id_to_idx[gr->lmap[k].blk] - 1].term_ins_inst == UINT32_MAX) pts_ok = 0;
        for (uint32_t k = 0; k < gr->ncond; k++)
            if (blks[blk_id_to_idx[gr->c_sb[k]] - 1].term_ins_inst == UINT32_MAX) pts_ok = 0;
        if (!pts_ok) continue;

        // Allocate 8 Function variables (h_lo/hi/val/sz, t_lo/hi/val/sz) at function entry OpLabel.
        uint32_t h_lo = nb++, h_hi = nb++, h_val = nb++, h_sz = nb++;
        uint32_t t_lo = nb++, t_hi = nb++, t_val = nb++, t_sz = nb++;
        uint32_t vars_seq[32] = {
            4u << 16 | PC_OpVariable, ty_ptr_fn_u32,  h_lo,  PC_SCFunction,
            4u << 16 | PC_OpVariable, ty_ptr_fn_u32,  h_hi,  PC_SCFunction,
            4u << 16 | PC_OpVariable, ty_ptr_fn_bool, h_val, PC_SCFunction,
            4u << 16 | PC_OpVariable, ty_ptr_fn_u32,  h_sz,  PC_SCFunction,
            4u << 16 | PC_OpVariable, ty_ptr_fn_u32,  t_lo,  PC_SCFunction,
            4u << 16 | PC_OpVariable, ty_ptr_fn_u32,  t_hi,  PC_SCFunction,
            4u << 16 | PC_OpVariable, ty_ptr_fn_bool, t_val, PC_SCFunction,
            4u << 16 | PC_OpVariable, ty_ptr_fn_u32,  t_sz,  PC_SCFunction,
        };
        if (!md_chunk_put(&ins_after[fn->entry_label_inst], vars_seq, 32)) {
            if (err && errn) snprintf(err, errn, "out of memory");
            goto done;
        }

        // 1. Direct path store -> h_*
        {
            uint32_t pt = blks[blk_id_to_idx[gr->d_blk] - 1].term_ins_inst;
            uint32_t s[12] = {
                3u << 16 | PC_OpStore, h_lo,  gr->d_lo,
                3u << 16 | PC_OpStore, h_hi,  gr->d_hi,
                3u << 16 | PC_OpStore, h_val, gr->d_val,
                3u << 16 | PC_OpStore, h_sz,  c_all1,
            };
            if (!md_chunk_put(&ins_before[pt], s, 12)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
        }
        // 2. Loop path(s) store -> t_*
        for (uint32_t k = 0; k < gr->nlmap; k++) {
            uint32_t pt = blks[blk_id_to_idx[gr->lmap[k].blk] - 1].term_ins_inst;
            uint32_t s[12] = {
                3u << 16 | PC_OpStore, t_lo,  gr->lmap[k].lo,
                3u << 16 | PC_OpStore, t_hi,  gr->lmap[k].hi,
                3u << 16 | PC_OpStore, t_val, gr->lmap[k].valid,
                3u << 16 | PC_OpStore, t_sz,  c_all1,
            };
            if (!md_chunk_put(&ins_before[pt], s, 12)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
        }
        // 3. Cond fallback path store -> t_*
        for (uint32_t k = 0; k < gr->ncond; k++) {
            uint32_t pt = blks[blk_id_to_idx[gr->c_sb[k]] - 1].term_ins_inst;
            uint32_t sz_u = gr->c_sz[k];
            if (def_inst[sz_u] && w[insts[def_inst[sz_u] - 1].pos + 1] != ty_u32) {
                uint32_t bc_id = nb++;
                uint32_t bc[4] = {4u << 16 | PC_OpBitcast, ty_u32, bc_id, sz_u};
                if (!md_chunk_put(&ins_before[pt], bc, 4)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
                sz_u = bc_id;
            }
            uint32_t s[12] = {
                3u << 16 | PC_OpStore, t_lo,  gr->c_lo[k],
                3u << 16 | PC_OpStore, t_hi,  gr->c_hi[k],
                3u << 16 | PC_OpStore, t_val, gr->c_val[k],
                3u << 16 | PC_OpStore, t_sz,  sz_u,
            };
            if (!md_chunk_put(&ins_before[pt], s, 12)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
        }
        // 4. Merge copy block m_blk: copy t_* -> h_*
        {
            uint32_t pt = blks[blk_id_to_idx[gr->m_blk] - 1].term_ins_inst;
            uint32_t tl = nb++, th = nb++, tv = nb++, ts = nb++;
            uint32_t s[28] = {
                4u << 16 | PC_OpLoad,  ty_u32,  tl, t_lo,
                4u << 16 | PC_OpLoad,  ty_u32,  th, t_hi,
                4u << 16 | PC_OpLoad,  ty_bool, tv, t_val,
                4u << 16 | PC_OpLoad,  ty_u32,  ts, t_sz,
                3u << 16 | PC_OpStore, h_lo,  tl,
                3u << 16 | PC_OpStore, h_hi,  th,
                3u << 16 | PC_OpStore, h_val, tv,
                3u << 16 | PC_OpStore, h_sz,  ts,
            };
            if (!md_chunk_put(&ins_before[pt], s, 28)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
        }
        // 5. At ld_blk top (first_nonphi_inst): load h_* and build shared hptr ONCE!
        uint32_t hl_v = nb++, hh_v = nb++, hv_v = nb++, hs_v = nb++;
        uint32_t hv2 = nb++, hu64 = nb++, hptr = nb++;
        uint32_t ld_top = blks[ld_bi].first_nonphi_inst;
        {
            uint32_t s[29] = {
                4u << 16 | PC_OpLoad,               ty_u32,        hl_v, h_lo,
                4u << 16 | PC_OpLoad,               ty_u32,        hh_v, h_hi,
                4u << 16 | PC_OpLoad,               ty_bool,       hv_v, h_val,
                4u << 16 | PC_OpLoad,               ty_u32,        hs_v, h_sz,
                5u << 16 | PC_OpCompositeConstruct, ty_v2u,        hv2,  hl_v, hh_v,
                4u << 16 | PC_OpBitcast,            ty_u64,        hu64, hv2,
                4u << 16 | PC_OpConvertUToPtr,      ty_ptr_psb_u32, hptr, hu64,
            };
            if (!md_chunk_put(&ins_before[ld_top], s, 29)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
        }

        // Collect and sort this group's candidates by byte offset ascending (enables NIR ldg.4/ldg.2 vectorization!).
        md_cand_t **gitems = malloc(gr->count * sizeof *gitems);
        if (!gitems) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
        uint32_t ngi = 0;
        for (size_t i = 0; i < ncands; i++) {
            if (cands[i].group_id == g) gitems[ngi++] = &cands[i];
        }
        qsort(gitems, ngi, sizeof *gitems, md_cand_off_cmp);

        int ld_local = (int)(ld_bi - b0);
        for (uint32_t gi = 0; gi < ngi; gi++) {
            md_cand_t *c = gitems[gi];
            size_t cidx = (size_t)(c - cands);
            // Delete stores to v, and delete exclusive intermediate stores/loads of sv and ssv ONLY when their single load has 1 use!
            for (uint32_t k = 0; k < f_stores[c->v].n; k++) del_inst[f_stores[c->v].a[k].inst_idx] = 1;
            if (f_loads[c->sv].n == 1 && f_loads[c->sv].a[0].blk == gr->m_blk &&
                f_loads[c->sv].a[0].res_id < bound && id_total_uses[f_loads[c->sv].a[0].res_id] == 1u) {
                del_inst[f_loads[c->sv].a[0].inst_idx] = 1;
                for (uint32_t k = 0; k < f_stores[c->sv].n; k++) del_inst[f_stores[c->sv].a[k].inst_idx] = 1;
                for (uint32_t j = 0; j < c->nssv; j++) {
                    uint32_t ssv = c->ssv[j];
                    if (f_loads[ssv].n == 1 && f_loads[ssv].a[0].res_id < bound &&
                        id_total_uses[f_loads[ssv].a[0].res_id] == 1u) {
                        del_inst[f_loads[ssv].a[0].inst_idx] = 1;
                        for (uint32_t k = 0; k < f_stores[ssv].n; k++) del_inst[f_stores[ssv].a[k].inst_idx] = 1;
                    }
                }
            }
            del_inst[c->ld_inst] = 1;
            total_deferred++;

            uint32_t u0 = use_head[cidx], uc = use_cnt[cidx];
            if (uc == 0) continue;

            uint32_t c_widx = 0, c_bnd = 0;
            if ((c->off >> 2) != 0u) ENSURE_UCONST(c->off >> 2, c_widx);
            if (c->bound_c > 0u) ENSURE_UCONST(c->bound_c, c_bnd);

            // Inspect consumer blocks for blk_top sinking!
            int can_sink = !use_bad[cidx];
            uint32_t ublks[5];
            int nublk = 0;
            for (uint32_t u = 0; u < uc && can_sink; u++) {
                md_use_t *um = &uses_buf[u0 + u];
                if (insts[um->inst_idx].op == PC_OpPhi) { can_sink = 0; break; }
                if (um->blk >= bound || !blk_id_to_idx[um->blk]) { can_sink = 0; break; }
                uint32_t ubi = blk_id_to_idx[um->blk] - 1;
                if (blks[ubi].fn_idx != fn_idx || blks[ubi].in_loop || blks[ubi].first_nonphi_inst == UINT32_MAX) {
                    can_sink = 0; break;
                }
                if (!md_dom_check(idom, (int)bcnt, ld_local, (int)(ubi - b0))) {
                    can_sink = 0; break;
                }
                int seen = 0;
                for (int k = 0; k < nublk; k++) if (ublks[k] == um->blk) { seen = 1; break; }
                if (!seen) {
                    if (nublk >= 4) { can_sink = 0; break; }
                    ublks[nublk++] = um->blk;
                }
            }

            if (!can_sink || nublk == 0) {
                if (!md_emit_load_seq(&ins_before[ld_top], &nb, ty_u32, ty_bool, ty_ptr_psb_u32,
                                      hptr, hv_v, hs_v, c_zero, c_widx, c_bnd,
                                      c->off, c->bound_c, c->ld_type, c->ld_id)) {
                    free(gitems); if (err && errn) snprintf(err, errn, "out of memory"); goto done;
                }
            } else if (nublk == 1) {
                uint32_t ins_pt = blks[blk_id_to_idx[ublks[0]] - 1].first_nonphi_inst;
                if (!md_emit_load_seq(&ins_before[ins_pt], &nb, ty_u32, ty_bool, ty_ptr_psb_u32,
                                      hptr, hv_v, hs_v, c_zero, c_widx, c_bnd,
                                      c->off, c->bound_c, c->ld_type, c->ld_id)) {
                    free(gitems); if (err && errn) snprintf(err, errn, "out of memory"); goto done;
                }
            } else {
                for (int b = 0; b < nublk; b++) {
                    uint32_t ub = ublks[b];
                    uint32_t ins_pt = blks[blk_id_to_idx[ub] - 1].first_nonphi_inst;
                    uint32_t new_id = nb++;
                    if (!md_emit_load_seq(&ins_before[ins_pt], &nb, ty_u32, ty_bool, ty_ptr_psb_u32,
                                          hptr, hv_v, hs_v, c_zero, c_widx, c_bnd,
                                          c->off, c->bound_c, c->ld_type, new_id)) {
                        free(gitems); if (err && errn) snprintf(err, errn, "out of memory"); goto done;
                    }
                    for (uint32_t u = 0; u < uc; u++) {
                        md_use_t *um = &uses_buf[u0 + u];
                        if (um->blk == ub)
                            rew_words[insts[um->inst_idx].pos + um->op_idx] = new_id;
                    }
                }
            }
        }
        free(gitems);
    }
#undef ENSURE_UCONST

    if (!total_deferred) goto done;

    // Pass 3: assemble final SPIR-V stream!
    if (!put_n(&o, w, 5)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
    for (size_t idx = 0; idx < ninst; idx++) {
        if (idx == first_fn_inst) {
            if (need_ptr_fn_u32) {
                uint32_t x[4] = {4u << 16 | PC_OpTypePointer, ty_ptr_fn_u32, PC_SCFunction, ty_u32};
                if (!put_n(&o, x, 4)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
            }
            if (need_ptr_fn_bool) {
                uint32_t x[4] = {4u << 16 | PC_OpTypePointer, ty_ptr_fn_bool, PC_SCFunction, ty_bool};
                if (!put_n(&o, x, 4)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
            }
            for (size_t k = 0; k < n_new_uconsts; k++) {
                uint32_t x[4] = {4u << 16 | PC_OpConstant, ty_u32, new_uconsts[k].cid, new_uconsts[k].val};
                if (!put_n(&o, x, 4)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
            }
        }
        if (ins_before[idx].n && !put_n(&o, ins_before[idx].w, ins_before[idx].n)) {
            if (err && errn) snprintf(err, errn, "out of memory");
            goto done;
        }
        if (!del_inst[idx] && !put_n(&o, rew_words + insts[idx].pos, insts[idx].len)) {
            if (err && errn) snprintf(err, errn, "out of memory");
            goto done;
        }
        if (ins_after[idx].n && !put_n(&o, ins_after[idx].w, ins_after[idx].n)) {
            if (err && errn) snprintf(err, errn, "out of memory");
            goto done;
        }
    }

    o.w[3] = nb;
    if (out_nw) *out_nw = o.n;
    if (deferred) *deferred = total_deferred;
    ret = o.w;
    o.w = NULL;

done:
    free(o.w);
    free(insts); free(ptr_sc); free(ptr_elem); free(ptr_stride); free(var_sc);
    free(def_inst); free(def_blk); free(is_const); free(const_val);
    free(blk_id_to_idx); free(blk_cond_sz); free(blk_cond_bound); free(blk_has_cond);
    if (f_stores) { for (uint32_t i = 0; i < bound; i++) free(f_stores[i].a); free(f_stores); }
    if (f_loads)  { for (uint32_t i = 0; i < bound; i++) free(f_loads[i].a);  free(f_loads); }
    if (blks) { for (size_t i = 0; i < nblk; i++) free(blks[i].succ_ext); free(blks); }
    free(fns); free(uconsts); free(new_uconsts); free(cands); free(is_inter);
    free(fn_var_escaped); free(id_total_uses);
    free(ld_to_cand); free(uses_buf); free(use_head); free(use_cnt); free(use_bad);
    if (ins_before) { for (size_t i = 0; i < ninst; i++) free(ins_before[i].w); free(ins_before); }
    if (ins_after)  { for (size_t i = 0; i < ninst; i++) free(ins_after[i].w);  free(ins_after); }
    free(del_inst); free(rew_words); free(idom);
    return ret;
}

// ---------- DM_VK_SBUF_VEC_GEN: General StorageBuffer UBO-base Word-Index Algebraic Cancellation ----------
// Rewrites dmsh_xlate's per-word StorageBuffer index:
//   ((base + dyn + C) - (base & -64)) >> 2  ==>  (((base & 63) + dyn) >> 2) + (C >> 2)
// Exact mod 2^32 for all valid in-buffer byte offsets (< 2^32 - C) when:
//   1. Every use of the shifted result (following OpBitcast) is an index operand of
//      OpAccessChain / OpInBoundsAccessChain into a StorageBuffer (or BufferBlock Uniform) variable.
//   2. C is a 4-byte aligned non-negative constant <= 1 MiB (0x100000u).
//   3. `base` matches either the exact same SSA ID or an identical constant-index load from a
//      read-only Uniform (non-BufferBlock) UBO variable (non-Volatile).
//   4. All operands are 32-bit scalar integers (OpTypeInt 32).
// Exposes contiguous word offsets (+0, +1, +2, +3) so Turnip NIR vectorizes scalar 32-bit isam.v
// loads into 128-bit xyzw fetches in both render (VS0/FS) and binning (VS2) passes.

typedef struct {
    uint32_t var_id;
    uint8_t nidx;
    uint32_t idx[4];
} sv_ubo_key_t;

typedef struct {
    uint32_t ty;
    uint32_t val;
    uint32_t cid;
} sv_const_t;

typedef struct {
    uint32_t src;
    uint32_t dst;
} sv_bc_edge_t;

typedef struct { size_t pos; uint32_t len; uint16_t op; } sv_inst_t;

typedef struct {
    const uint32_t *w;
    const sv_inst_t *insts;
    uint32_t bound;
    const uint32_t *def_inst;
    const uint8_t *is_int32;
    const uint8_t *is_const32;
    const uint32_t *const_val;
} sv_flat_ctx_t;

static int sv_flatten_add(const sv_flat_ctx_t *ctx, uint32_t vid, int depth,
                          uint32_t *terms, int *nterms, int max_terms, uint32_t *csum) {
    if (vid >= ctx->bound) return 0;
    if (ctx->is_const32[vid]) {
        *csum += ctx->const_val[vid];
        return 1;
    }
    if (depth < 16 && ctx->def_inst[vid]) {
        size_t di = ctx->def_inst[vid] - 1;
        uint16_t op = ctx->insts[di].op;
        uint32_t len = ctx->insts[di].len;
        size_t pos = ctx->insts[di].pos;
        if (op == 128 && len == 5) { // OpIAdd
            uint32_t ty = ctx->w[pos + 1];
            if (ty < ctx->bound && ctx->is_int32[ty]) {
                return sv_flatten_add(ctx, ctx->w[pos + 3], depth + 1, terms, nterms, max_terms, csum) &&
                       sv_flatten_add(ctx, ctx->w[pos + 4], depth + 1, terms, nterms, max_terms, csum);
            }
        }
    }
    if (*nterms >= max_terms) return 0;
    terms[(*nterms)++] = vid;
    return 1;
}

static int sv_ubo_same(const sv_ubo_key_t *a, const sv_ubo_key_t *b) {
    if (!a->var_id || a->var_id != b->var_id || a->nidx != b->nidx) return 0;
    for (uint8_t k = 0; k < a->nidx; k++) {
        if (a->idx[k] != b->idx[k]) return 0;
    }
    return 1;
}

static int sv_only_ssbo_uses(uint32_t vid, uint32_t bound, const uint8_t *use_bad,
                             const uint32_t *use_good, const sv_bc_edge_t *edges, size_t nedges,
                             const uint32_t *bc_head, const uint32_t *bc_next, int depth) {
    if (vid >= bound || depth > 4 || use_bad[vid]) return 0;
    int has_any = use_good[vid] > 0;
    for (uint32_t e = bc_head[vid]; e != 0; e = bc_next[e - 1]) {
        has_any = 1;
        if (!sv_only_ssbo_uses(edges[e - 1].dst, bound, use_bad, use_good, edges, nedges, bc_head, bc_next, depth + 1))
            return 0;
    }
    return has_any;
}

static uint32_t sv_get_const(uint32_t ty, uint32_t val, sv_const_t **consts, size_t *nconsts, size_t *cap_consts,
                             sv_const_t **new_consts, size_t *nnew, size_t *cap_new, uint32_t *nb) {
    for (size_t i = 0; i < *nconsts; i++) {
        if ((*consts)[i].ty == ty && (*consts)[i].val == val) return (*consts)[i].cid;
    }
    if (*nconsts == *cap_consts) {
        size_t nc = *cap_consts ? (*cap_consts) * 2 : 64;
        sv_const_t *p = realloc(*consts, nc * sizeof *p);
        if (!p) return 0;
        *consts = p; *cap_consts = nc;
    }
    if (*nnew == *cap_new) {
        size_t nc = *cap_new ? (*cap_new) * 2 : 32;
        sv_const_t *p = realloc(*new_consts, nc * sizeof *p);
        if (!p) return 0;
        *new_consts = p; *cap_new = nc;
    }
    uint32_t cid = (*nb)++;
    sv_const_t c = { ty, val, cid };
    (*consts)[(*nconsts)++] = c;
    (*new_consts)[(*nnew)++] = c;
    return cid;
}

uint32_t *vka_spv_sbuf_vec(const uint32_t *w, size_t nw, int min_sites,
                           size_t *out_nw, int *sites, char *err, size_t errn) {
    if (out_nw) *out_nw = 0;
    if (sites) *sites = 0;
    if (err && errn) err[0] = 0;
    if (!w || nw < 5 || w[0] != 0x07230203u) return NULL;
    if (min_sites < 1) min_sites = 1;
    uint32_t bound = w[3];
    if (bound < 4 || bound > (1u << 24)) return NULL;

    sv_inst_t *insts = NULL;
    size_t ninst = 0, cap_inst = 0;
    size_t first_fn = SIZE_MAX;

    uint8_t *is_int32 = NULL, *is_any_type = NULL, *is_block = NULL, *is_bufblock = NULL, *is_ssbo_var = NULL, *is_ubo_var = NULL;
    uint8_t *is_const32 = NULL, *use_bad = NULL;
    uint32_t *arr_elem = NULL, *ptr_sc = NULL, *ptr_elem = NULL;
    uint32_t *const_ty = NULL, *const_val = NULL, *def_inst = NULL;
    uint32_t *use_good = NULL, *bc_head = NULL, *bc_next = NULL;
    sv_ubo_key_t *ubo_key = NULL;
    sv_const_t *all_consts = NULL, *new_consts = NULL;
    size_t n_all_consts = 0, cap_all_consts = 0, n_new_consts = 0, cap_new_consts = 0;
    sv_bc_edge_t *bc_edges = NULL;
    size_t n_bc = 0, cap_bc = 0;
    vec_t *reps = NULL;
    vec_t o = {0};
    uint32_t *ret = NULL;

    // Pass 0: parse instruction stream
    for (size_t pos = 5; pos < nw;) {
        uint32_t hdr = w[pos];
        uint32_t len = hdr >> 16;
        uint16_t op = (uint16_t)(hdr & 0xffffu);
        if (!len || pos + len > nw) goto done;
        if (ninst == cap_inst) {
            size_t nc = cap_inst ? cap_inst * 2 : 1024;
            sv_inst_t *p = realloc(insts, nc * sizeof *p);
            if (!p) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
            insts = p; cap_inst = nc;
        }
        if (op == 54 && first_fn == SIZE_MAX) first_fn = ninst; // OpFunction
        insts[ninst++] = (sv_inst_t){ pos, len, op };
        pos += len;
    }
    if (first_fn == SIZE_MAX || first_fn == 0) goto done;

    is_int32    = calloc(bound, 1);
    is_any_type = calloc(bound, 1);
    is_block    = calloc(bound, 1);
    is_bufblock = calloc(bound, 1);
    is_ssbo_var = calloc(bound, 1);
    is_ubo_var  = calloc(bound, 1);
    is_const32  = calloc(bound, 1);
    use_bad     = calloc(bound, 1);
    arr_elem    = calloc(bound, sizeof(uint32_t));
    ptr_sc      = calloc(bound, sizeof(uint32_t));
    ptr_elem    = calloc(bound, sizeof(uint32_t));
    const_ty    = calloc(bound, sizeof(uint32_t));
    const_val   = calloc(bound, sizeof(uint32_t));
    def_inst    = calloc(bound, sizeof(uint32_t));
    use_good    = calloc(bound, sizeof(uint32_t));
    bc_head     = calloc(bound, sizeof(uint32_t));
    ubo_key     = calloc(bound, sizeof(sv_ubo_key_t));
    if (!is_int32 || !is_any_type || !is_block || !is_bufblock || !is_ssbo_var || !is_ubo_var || !is_const32 || !use_bad ||
        !arr_elem || !ptr_sc || !ptr_elem || !const_ty || !const_val || !def_inst ||
        !use_good || !bc_head || !ubo_key) {
        if (err && errn) snprintf(err, errn, "out of memory");
        goto done;
    }

    // Pass 1a: collect types, decorations, constants
    for (size_t i = 0; i < first_fn; i++) {
        size_t pos = insts[i].pos;
        uint32_t len = insts[i].len;
        uint16_t op = insts[i].op;
        if (op >= 19 && op <= 39 && len >= 2 && w[pos + 1] < bound) { // All OpType* (OpTypeVoid..OpTypeForwardPointer)
            is_any_type[w[pos + 1]] = 1;
        }
        if (op == 71 && len >= 3 && w[pos + 1] < bound) { // OpDecorate Block / BufferBlock
            if (w[pos + 2] == 2u) is_block[w[pos + 1]] = 1;
            else if (w[pos + 2] == 3u) is_bufblock[w[pos + 1]] = 1;
        } else if (op == 21 && len >= 4 && w[pos + 2] == 32u && w[pos + 1] < bound) { // OpTypeInt 32
            is_int32[w[pos + 1]] = 1;
        } else if ((op == 28 || op == 29) && len >= 3 && w[pos + 1] < bound && w[pos + 2] < bound) { // OpTypeArray/RuntimeArray
            arr_elem[w[pos + 1]] = w[pos + 2];
        } else if (op == 32 && len >= 4 && w[pos + 1] < bound && w[pos + 3] < bound) { // OpTypePointer
            ptr_sc[w[pos + 1]] = w[pos + 2];
            ptr_elem[w[pos + 1]] = w[pos + 3];
        } else if (op == 43 && len == 4 && w[pos + 1] < bound && w[pos + 2] < bound) { // OpConstant
            uint32_t ty = w[pos + 1], cid = w[pos + 2], val = w[pos + 3];
            if (is_int32[ty]) {
                is_const32[cid] = 1;
                const_ty[cid] = ty;
                const_val[cid] = val;
                if (n_all_consts == cap_all_consts) {
                    size_t nc = cap_all_consts ? cap_all_consts * 2 : 64;
                    sv_const_t *p = realloc(all_consts, nc * sizeof *p);
                    if (!p) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
                    all_consts = p; cap_all_consts = nc;
                }
                all_consts[n_all_consts++] = (sv_const_t){ ty, val, cid };
            }
        }
    }
    // Pass 1b: classify global OpVariable after all types/decorations are known
    for (size_t i = 0; i < first_fn; i++) {
        if (insts[i].op != 59 || insts[i].len < 4) continue;
        size_t pos = insts[i].pos;
        uint32_t pty = w[pos + 1], vid = w[pos + 2], sc = w[pos + 3];
        if (pty >= bound || vid >= bound) continue;
        if (sc == 12u) { // StorageBuffer
            is_ssbo_var[vid] = 1;
        } else if (sc == 2u) { // Uniform (either read-only Block UBO or legacy BufferBlock SSBO)
            uint32_t elem = ptr_elem[pty];
            for (int d = 0; d < 4 && elem < bound && arr_elem[elem]; d++) elem = arr_elem[elem];
            if (elem < bound && is_bufblock[elem]) is_ssbo_var[vid] = 1;
            else if (elem < bound && is_block[elem]) is_ubo_var[vid] = 1;
        }
    }

    // Pass 2: scan functions for defs, UBO constant-chain CSE keys, and strict SSBO-use tracking
    for (size_t i = first_fn; i < ninst; i++) {
        size_t pos = insts[i].pos;
        uint32_t len = insts[i].len;
        uint16_t op = insts[i].op;

        if ((op == 61 || op == 65 || op == 66 || op == 124 || op == 128 || op == 130 || op == 194 || op == 199) &&
            len >= 4 && w[pos + 2] < bound) {
            def_inst[w[pos + 2]] = (uint32_t)(i + 1);
        }

        // Track read-only UBO constant-chain keys
        if ((op == 65 || op == 66) && len >= 5 && w[pos + 2] < bound && w[pos + 3] < bound) {
            uint32_t base = w[pos + 3];
            if (is_ubo_var[base]) {
                uint32_t nidx = len - 4;
                if (nidx <= 4) {
                    int all_c = 1;
                    sv_ubo_key_t k = { base, (uint8_t)nidx, {0, 0, 0, 0} };
                    for (uint32_t c = 0; c < nidx; c++) {
                        uint32_t id = w[pos + 4 + c];
                        if (id >= bound || !is_const32[id]) { all_c = 0; break; }
                        k.idx[c] = const_val[id];
                    }
                    if (all_c) ubo_key[w[pos + 2]] = k;
                }
            }
        } else if (op == 61 && len >= 4 && w[pos + 2] < bound && w[pos + 3] < bound) { // OpLoad
            int is_vol = (len >= 5 && (w[pos + 4] & 1u) != 0);
            if (!is_vol && ubo_key[w[pos + 3]].var_id)
                ubo_key[w[pos + 2]] = ubo_key[w[pos + 3]];
        } else if (op == 124 && len == 4 && w[pos + 2] < bound && w[pos + 3] < bound) { // OpBitcast
            if (ubo_key[w[pos + 3]].var_id)
                ubo_key[w[pos + 2]] = ubo_key[w[pos + 3]];
        }

        // Strict use tracking for every value operand in function bodies
        if (op == 65 || op == 66) { // OpAccessChain / OpInBoundsAccessChain
            if (len >= 4 && w[pos + 3] < bound) use_bad[w[pos + 3]] = 1;
            int ssbo = (len >= 4 && w[pos + 3] < bound && is_ssbo_var[w[pos + 3]]);
            for (uint32_t k = 4; k < len; k++) {
                uint32_t u = w[pos + k];
                if (u < bound) {
                    if (ssbo) use_good[u]++;
                    else use_bad[u] = 1;
                }
            }
        } else if (op == 124 && len == 4) { // OpBitcast
            uint32_t src = w[pos + 3], dst = w[pos + 2];
            if (src < bound && dst < bound) {
                if (n_bc == cap_bc) {
                    size_t nc = cap_bc ? cap_bc * 2 : 256;
                    sv_bc_edge_t *pe = realloc(bc_edges, nc * sizeof *pe);
                    uint32_t *pn = realloc(bc_next, nc * sizeof *pn);
                    if (pe) bc_edges = pe;
                    if (pn) bc_next = pn;
                    if (!pe || !pn) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
                    cap_bc = nc;
                }
                bc_edges[n_bc] = (sv_bc_edge_t){ src, dst };
                bc_next[n_bc] = bc_head[src];
                bc_head[src] = (uint32_t)(n_bc + 1);
                n_bc++;
            }
        } else if (op == 54 || op == 55 || op == 56 || op == 59 || op == 246 || op == 247 ||
                   op == 248 || op == 249 || op == 253 || op == 252 || op == 255 || op == 8 || op == 317) {
            // OpFunction/Parameter/End/Variable/LoopMerge/SelectionMerge/Label/Branch/Return/Kill/Unreachable/Line/NoLine
        } else if (op == 62) { // OpStore ptr obj [mem]
            if (len >= 3) {
                if (w[pos + 1] < bound) use_bad[w[pos + 1]] = 1;
                if (w[pos + 2] < bound) use_bad[w[pos + 2]] = 1;
            }
        } else if (op == 61) { // OpLoad ty res ptr [mem]
            if (len >= 4 && w[pos + 3] < bound) use_bad[w[pos + 3]] = 1;
        } else if (op == 250 || op == 251 || op == 254) { // OpBranchConditional / OpSwitch / OpReturnValue
            if (len >= 2 && w[pos + 1] < bound) use_bad[w[pos + 1]] = 1;
        } else if (op == 81) { // OpCompositeExtract ty res comp lit...
            if (len >= 4 && w[pos + 3] < bound) use_bad[w[pos + 3]] = 1;
        } else if (op == 82 || op == 79) { // OpCompositeInsert / OpVectorShuffle
            if (len >= 5) {
                if (w[pos + 3] < bound) use_bad[w[pos + 3]] = 1;
                if (w[pos + 4] < bound) use_bad[w[pos + 4]] = 1;
            }
        } else if (op == 12) { // OpExtInst ty res set extop args...
            for (uint32_t k = 5; k < len; k++) if (w[pos + k] < bound) use_bad[w[pos + k]] = 1;
        } else if (op == 57) { // OpFunctionCall ty res fn args...
            for (uint32_t k = 4; k < len; k++) if (w[pos + k] < bound) use_bad[w[pos + k]] = 1;
        } else if (op == 245) { // OpPhi ty res (val blk)...
            for (uint32_t k = 3; k + 1 < len; k += 2) if (w[pos + k] < bound) use_bad[w[pos + k]] = 1;
        } else if (op == 224 || op == 225 || op == 99 || op == 228 || op == 63 || op == 64) {
            // Void ops with value operands starting at word 1: OpControlBarrier/MemoryBarrier/ImageWrite/AtomicStore/CopyMemory(Sized)
            for (uint32_t k = 1; k < len; k++) if (w[pos + k] < bound) use_bad[w[pos + k]] = 1;
        } else if (len >= 2) {
            // Result-bearing ops have a declared type ID in word 1 and result ID in word 2 -> operands start at word 3;
            // any other void op scans conservatively from word 1.
            uint32_t k0 = (len >= 4 && w[pos + 1] < bound && is_any_type[w[pos + 1]]) ? 3u : 1u;
            for (uint32_t k = k0; k < len; k++) if (w[pos + k] < bound) use_bad[w[pos + k]] = 1;
        }
    }

    // Pass 3: match candidate OpShiftRightLogical(..., 2) sites and build replacements
    reps = calloc(ninst, sizeof(vec_t));
    if (!reps) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }

    sv_flat_ctx_t fctx = {
        w, insts, bound, def_inst, is_int32, is_const32, const_val
    };
    uint32_t nb = bound;
    int n_sites = 0;

    for (size_t i = first_fn; i < ninst; i++) {
        if (insts[i].op != 194 || insts[i].len != 5) continue; // OpShiftRightLogical
        size_t pos = insts[i].pos;
        uint32_t sh_ty = w[pos + 1], sh_res = w[pos + 2], sh_src = w[pos + 3], sh_amt = w[pos + 4];
        if (sh_ty >= bound || sh_res >= bound || sh_src >= bound || sh_amt >= bound) continue;
        if (!is_int32[sh_ty] || !is_const32[sh_amt] || const_val[sh_amt] != 2u) continue;
        if (!sv_only_ssbo_uses(sh_res, bound, use_bad, use_good, bc_edges, n_bc, bc_head, bc_next, 0)) continue;

        // Match sh_src = OpISub(lhs, aligned)
        if (!def_inst[sh_src]) continue;
        size_t di_sub = def_inst[sh_src] - 1;
        if (insts[di_sub].op != 130 || insts[di_sub].len != 5) continue;
        size_t ps = insts[di_sub].pos;
        uint32_t sub_ty = w[ps + 1], sub_lhs = w[ps + 3], sub_rhs = w[ps + 4];
        if (sub_ty >= bound || !is_int32[sub_ty] || sub_lhs >= bound || sub_rhs >= bound) continue;

        // Match sub_rhs = OpBitwiseAnd(base_id, 0xFFFFFFC0)
        if (!def_inst[sub_rhs]) continue;
        size_t di_and = def_inst[sub_rhs] - 1;
        if (insts[di_and].op != 199 || insts[di_and].len != 5) continue;
        size_t pa = insts[di_and].pos;
        uint32_t and_ty = w[pa + 1], a0 = w[pa + 3], a1 = w[pa + 4];
        if (and_ty >= bound || !is_int32[and_ty] || a0 >= bound || a1 >= bound) continue;
        uint32_t base_id = 0;
        if (is_const32[a1] && const_val[a1] == 0xFFFFFFC0u) base_id = a0;
        else if (is_const32[a0] && const_val[a0] == 0xFFFFFFC0u) base_id = a1;
        else continue;

        // Flatten sub_lhs OpIAdd tree
        uint32_t terms[16];
        int nterms = 0;
        uint32_t csum = 0;
        if (!sv_flatten_add(&fctx, sub_lhs, 0, terms, &nterms, 16, &csum)) continue;
        if ((csum & 3u) != 0 || csum > 0x00100000u) continue;

        int match_i = -1;
        for (int ti = 0; ti < nterms; ti++) {
            if (terms[ti] == base_id || sv_ubo_same(&ubo_key[terms[ti]], &ubo_key[base_id])) {
                match_i = ti;
                break;
            }
        }
        if (match_i < 0) continue;
        if (nterms - 1 > 12) continue;

        // Build replacement sequence defining sh_res in-place:
        //   base_rem = OpBitwiseAnd sh_ty base_id 63
        //   cur = base_rem + rem_terms...
        //   if cword == 0: sh_res = OpShiftRightLogical sh_ty cur 2
        //   else:          shd    = OpShiftRightLogical sh_ty cur 2
        //                  sh_res = OpIAdd sh_ty shd cword
        uint32_t c63 = sv_get_const(sh_ty, 63u, &all_consts, &n_all_consts, &cap_all_consts,
                                    &new_consts, &n_new_consts, &cap_new_consts, &nb);
        if (!c63) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
        uint32_t cword = csum >> 2;
        uint32_t cw_id = 0;
        if (cword != 0) {
            cw_id = sv_get_const(sh_ty, cword, &all_consts, &n_all_consts, &cap_all_consts,
                                 &new_consts, &n_new_consts, &cap_new_consts, &nb);
            if (!cw_id) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
        }

        vec_t *r = &reps[i];
        uint32_t cur = nb++;
        uint32_t ins_and[5] = { (5u << 16) | 199u, sh_ty, cur, base_id, c63 };
        if (!put_n(r, ins_and, 5)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }

        for (int ti = 0; ti < nterms; ti++) {
            if (ti == match_i) continue;
            uint32_t nxt = nb++;
            uint32_t ins_add[5] = { (5u << 16) | 128u, sh_ty, nxt, cur, terms[ti] };
            if (!put_n(r, ins_add, 5)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
            cur = nxt;
        }

        if (cword != 0) {
            uint32_t shd = nb++;
            uint32_t ins_shr[5] = { (5u << 16) | 194u, sh_ty, shd, cur, sh_amt };
            uint32_t ins_cadd[5] = { (5u << 16) | 128u, sh_ty, sh_res, shd, cw_id };
            if (!put_n(r, ins_shr, 5) || !put_n(r, ins_cadd, 5)) {
                if (err && errn) snprintf(err, errn, "out of memory");
                goto done;
            }
        } else {
            uint32_t ins_shr[5] = { (5u << 16) | 194u, sh_ty, sh_res, cur, sh_amt };
            if (!put_n(r, ins_shr, 5)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
        }
        n_sites++;
    }

    if (n_sites < min_sites) goto done;

    // Pass 4: assemble final SPIR-V stream
    if (!put_n(&o, w, 5)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
    for (size_t i = 0; i < ninst; i++) {
        if (i == first_fn) {
            for (size_t k = 0; k < n_new_consts; k++) {
                uint32_t x[4] = { (4u << 16) | 43u, new_consts[k].ty, new_consts[k].cid, new_consts[k].val };
                if (!put_n(&o, x, 4)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
            }
        }
        if (reps[i].n) {
            if (!put_n(&o, reps[i].w, reps[i].n)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
        } else {
            if (!put_n(&o, w + insts[i].pos, insts[i].len)) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
        }
    }

    o.w[3] = nb;
    if (out_nw) *out_nw = o.n;
    if (sites) *sites = n_sites;
    ret = o.w;
    o.w = NULL;

done:
    free(o.w);
    if (reps) { for (size_t i = 0; i < ninst; i++) free(reps[i].w); free(reps); }
    free(insts); free(is_int32); free(is_any_type); free(is_block); free(is_bufblock); free(is_ssbo_var); free(is_ubo_var);
    free(is_const32); free(use_bad); free(arr_elem); free(ptr_sc); free(ptr_elem);
    free(const_ty); free(const_val); free(def_inst); free(use_good);
    free(bc_head); free(bc_next); free(bc_edges); free(ubo_key);
    free(all_consts); free(new_consts);
    return ret;
}

// ---------- DM_VK_SPV_TG_FENCE_NARROW: Workgroup-only SharedMemoryFence lowering ----------
// Ryujinx's SharedMemoryFence.cs emits a pure helper (dmsh_tg_fence: OpLabel; OpMemoryBarrier Workgroup, 3400; OpReturn)
// solely to prevent compiler reordering between warp-synchronous Workgroup shared-memory stores and loads. On Metal,
// dmsh_rewrite.py lowers it to a threadgroup-only fence; on Android Vulkan, the global bits in 3400 (0xD48:
// UniformMemory|ImageMemory|OutputMemory) force a full global fence.g.l.r.w on Turnip Adreno 830.
// This pass verifies structurally (without relying on OpName) that:
//   1. The helper body contains only OpLabel, OpMemoryBarrier(Scope=2, Sem=3400), OpReturn (0 parameters).
//   2. The helper has >= 1 OpFunctionCall site, and EVERY call site is followed in the same basic block
//      (with no intervening OpFunctionCall, image op, barrier, or non-Workgroup atomic) by a Workgroup access.
// Then narrows 3400 -> 264 (0x108 = AcquireRelease | WorkgroupMemory).
uint32_t *vka_spv_tg_fence_narrow(const uint32_t *w, size_t nw, size_t *out_nw, int *narrowed, char *err, size_t errn) {
    if (out_nw) *out_nw = 0;
    if (narrowed) *narrowed = 0;
    if (err && errn) err[0] = 0;
    if (!w || nw < 5 || w[0] != 0x07230203u) return NULL;
    uint32_t bound = w[3];
    if (bound < 4 || bound > (1u << 24)) return NULL;

    uint32_t *cval = calloc(bound, sizeof *cval);
    uint8_t *chas = calloc(bound, 1);
    uint8_t *is_wg_ptr_ty = calloc(bound, 1);
    uint8_t *is_wg_ptr = calloc(bound, 1);
    uint8_t *cand_fn = calloc(bound, 1);
    uint32_t *cand_mb_pos = calloc(bound, sizeof *cand_mb_pos);
    uint32_t *cand_calls = calloc(bound, sizeof *cand_calls);
    uint32_t *cand_safe = calloc(bound, sizeof *cand_safe);
    uint32_t *ret = NULL;
    if (!cval || !chas || !is_wg_ptr_ty || !is_wg_ptr || !cand_fn || !cand_mb_pos || !cand_calls || !cand_safe) {
        if (err && errn) snprintf(err, errn, "out of memory");
        goto done;
    }

    uint32_t u32_ty = 0, c264 = 0;
    size_t first_fn = 0;
    uint32_t cur_fn = 0;
    int fn_step = 0;
    size_t fn_mb_pos = 0;
    int n_cand = 0;

    // Pass 1: collect uint32 constants, Workgroup pointer types/vars, and pure 3-inst OpMemoryBarrier(2, 3400) helpers.
    for (size_t pos = 5; pos < nw;) {
        uint32_t wc = w[pos] >> 16;
        uint16_t op = (uint16_t)(w[pos] & 0xffffu);
        if (!wc || pos + wc > nw) goto done;
        if (op == 21 && wc == 4 && w[pos + 2] == 32u && w[pos + 3] == 0u && !u32_ty) {
            u32_ty = w[pos + 1];
        } else if (op == 43 && wc == 4 && w[pos + 2] < bound) {
            cval[w[pos + 2]] = w[pos + 3];
            chas[w[pos + 2]] = 1;
            if (u32_ty && w[pos + 1] == u32_ty && w[pos + 3] == 264u && !c264) c264 = w[pos + 2];
        } else if (op == 32 && wc == 4 && w[pos + 1] < bound && w[pos + 2] == 4u) { // OpTypePointer Workgroup
            is_wg_ptr_ty[w[pos + 1]] = 1;
        } else if (op == 59 && wc >= 4 && w[pos + 2] < bound && w[pos + 3] == 4u) { // OpVariable Workgroup
            is_wg_ptr[w[pos + 2]] = 1;
        } else if ((op == 65 || op == 66 || op == 83) && wc >= 4 && w[pos + 2] < bound) { // AccessChain / InBounds / CopyObject
            if (w[pos + 1] < bound && is_wg_ptr_ty[w[pos + 1]]) is_wg_ptr[w[pos + 2]] = 1;
        } else if (op == 54 && wc >= 5) { // OpFunction
            if (!first_fn) first_fn = pos;
            cur_fn = w[pos + 2] < bound ? w[pos + 2] : 0;
            fn_step = 1;
            fn_mb_pos = 0;
        } else if (op == 56) { // OpFunctionEnd
            if (cur_fn && fn_step == 4 && fn_mb_pos && fn_mb_pos <= UINT32_MAX) {
                cand_fn[cur_fn] = 1;
                cand_mb_pos[cur_fn] = (uint32_t)fn_mb_pos;
                n_cand++;
            }
            cur_fn = 0; fn_step = 0; fn_mb_pos = 0;
        } else if (cur_fn) {
            if (fn_step == 1 && op == 248 && wc == 2) { // OpLabel (0 OpFunctionParameter)
                fn_step = 2;
            } else if (fn_step == 2 && op == 225 && wc == 3) { // OpMemoryBarrier
                uint32_t sc = (w[pos + 1] < bound && chas[w[pos + 1]]) ? cval[w[pos + 1]] : 0xffffffffu;
                uint32_t sm = (w[pos + 2] < bound && chas[w[pos + 2]]) ? cval[w[pos + 2]] : 0xffffffffu;
                if (sc == 2u && sm == 3400u) { fn_step = 3; fn_mb_pos = pos; }
                else fn_step = -1;
            } else if (fn_step == 3 && op == 253 && wc == 1) { // OpReturn
                fn_step = 4;
            } else {
                fn_step = -1;
            }
        }
        pos += wc;
    }
    if (!n_cand || !u32_ty || !first_fn) goto done;

    // Pass 2: verify EVERY call site of each candidate helper is immediately followed in-block by a Workgroup access.
    for (size_t pos = first_fn; pos < nw;) {
        uint32_t wc = w[pos] >> 16;
        uint16_t op = (uint16_t)(w[pos] & 0xffffu);
        if (!wc || pos + wc > nw) goto done;
        if (op == 57 && wc == 4 && w[pos + 3] < bound && cand_fn[w[pos + 3]]) { // OpFunctionCall with 0 args
            uint32_t fn = w[pos + 3];
            cand_calls[fn]++;
            int saw_wg = 0, saw_bad = 0;
            for (size_t p2 = pos + wc; p2 < nw;) {
                uint32_t wc2 = w[p2] >> 16;
                uint16_t op2 = (uint16_t)(w[p2] & 0xffffu);
                if (!wc2 || p2 + wc2 > nw) break;
                if (op2 == 248 || op2 == 249 || op2 == 250 || op2 == 251 || op2 == 253 || op2 == 254 || op2 == 255 || op2 == 56) break;
                if ((op2 == 65 || op2 == 66) && wc2 >= 4 && w[p2 + 2] < bound && is_wg_ptr[w[p2 + 2]]) { saw_wg = 1; break; }
                if (op2 == 61 && wc2 >= 4 && w[p2 + 3] < bound && is_wg_ptr[w[p2 + 3]]) { saw_wg = 1; break; }
                if (op2 == 62 && wc2 >= 3 && w[p2 + 1] < bound && is_wg_ptr[w[p2 + 1]]) { saw_wg = 1; break; }
                if (op2 == 57 || op2 == 98 || op2 == 99 || op2 == 224 || op2 == 225) { saw_bad = 1; break; }
                if (op2 >= 227 && op2 <= 241) {
                    uint32_t ptr_op = (op2 == 228) ? (wc2 >= 2 ? w[p2 + 1] : bound) : (wc2 >= 4 ? w[p2 + 3] : bound);
                    if (ptr_op < bound && is_wg_ptr[ptr_op]) { saw_wg = 1; break; }
                    saw_bad = 1; break;
                }
                p2 += wc2;
            }
            if (saw_wg && !saw_bad) cand_safe[fn]++;
        }
        pos += wc;
    }

    int n_narrow = 0;
    for (uint32_t id = 0; id < bound; id++) {
        if (cand_fn[id]) {
            if (cand_calls[id] > 0 && cand_safe[id] == cand_calls[id]) n_narrow++;
            else cand_fn[id] = 0;
        }
    }
    if (!n_narrow) goto done;

    // Pass 3: emit updated SPIR-V (insert OpConstant %u32_ty %c264 264 at first_fn if needed).
    int add_c264 = (c264 == 0);
    size_t extra = add_c264 ? 4 : 0;
    uint32_t *out = malloc((nw + extra) * sizeof *out);
    if (!out) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
    memcpy(out, w, first_fn * sizeof *out);
    if (add_c264) {
        c264 = bound;
        out[3] = bound + 1u;
        out[first_fn + 0] = (4u << 16) | 43u;
        out[first_fn + 1] = u32_ty;
        out[first_fn + 2] = c264;
        out[first_fn + 3] = 264u;
    }
    memcpy(out + first_fn + extra, w + first_fn, (nw - first_fn) * sizeof *out);
    int total_sites = 0;
    for (uint32_t id = 0; id < bound; id++) {
        if (cand_fn[id]) {
            size_t mbp = (size_t)cand_mb_pos[id] + extra;
            out[mbp + 2] = c264;
            total_sites += (int)cand_calls[id];
        }
    }
    if (out_nw) *out_nw = nw + extra;
    if (narrowed) *narrowed = total_sites;
    ret = out;

done:
    free(cval); free(chas); free(is_wg_ptr_ty); free(is_wg_ptr);
    free(cand_fn); free(cand_mb_pos); free(cand_calls); free(cand_safe);
    return ret;
}

// ---------- DM_VK_SPV_PQ_ATOMIC_REL: Release-only dead-result Device atomics ----------
// vk_android_spv.py's order_persistent_queue stamps AcquireRelease|UniformMemory (72) on every atomic touching
// a persistent queue SSBO, including fire-and-forget OpAtomicIAdd status updates whose return value is never read.
// On Turnip Adreno 830, the unused Acquire bit emits a post-atomic fence.g.w + ccinv (L1/UCHE cache invalidation).
// Narrowing dead-result Device RMW atomics (234..241) from 72 (0x48) -> 68 (0x44 = Release|UniformMemory) keeps the
// full pre-atomic release fence (fence.g.l.r.w) while eliminating the wasted post-atomic cache invalidations.
uint32_t *vka_spv_pq_atomic_rel(const uint32_t *w, size_t nw, size_t *out_nw, int *sites, char *err, size_t errn) {
    if (out_nw) *out_nw = 0;
    if (sites) *sites = 0;
    if (err && errn) err[0] = 0;
    if (!w || nw < 5 || w[0] != 0x07230203u) return NULL;
    uint32_t bound = w[3];
    if (bound < 4 || bound > (1u << 24)) return NULL;

    uint32_t *cval = calloc(bound, sizeof *cval);
    uint8_t *chas = calloc(bound, 1);
    uint32_t *refs = calloc(bound, sizeof *refs);
    uint32_t *ret = NULL;
    if (!cval || !chas || !refs) {
        if (err && errn) snprintf(err, errn, "out of memory");
        goto done;
    }

    uint32_t u32_ty = 0, c68 = 0;
    size_t first_fn = 0;

    // Pass 1: collect uint32 constants and count all references to every SSA ID (conservative: never under-counts).
    for (size_t pos = 5; pos < nw;) {
        uint32_t wc = w[pos] >> 16;
        uint16_t op = (uint16_t)(w[pos] & 0xffffu);
        if (!wc || pos + wc > nw) goto done;
        if (op == 21 && wc == 4 && w[pos + 2] == 32u && w[pos + 3] == 0u && !u32_ty) {
            u32_ty = w[pos + 1];
        } else if (op == 43 && wc == 4 && w[pos + 2] < bound) {
            cval[w[pos + 2]] = w[pos + 3];
            chas[w[pos + 2]] = 1;
            if (u32_ty && w[pos + 1] == u32_ty && w[pos + 3] == 68u && !c68) c68 = w[pos + 2];
        } else if (op == 54 && !first_fn) {
            first_fn = pos;
        }
        // Count every word as a potential ID reference in function bodies and decorations (skipping string/debug/constant literals).
        if (op != 2 && op != 3 && op != 4 && op != 5 && op != 6 && op != 7 && op != 8 &&
            op != 10 && op != 11 && op != 15 && op != 16 && op != 43 && op != 50 && op != 317 && op != 330) {
            for (uint32_t k = 1; k < wc; k++) {
                uint32_t id = w[pos + k];
                if (id < bound && refs[id] < UINT32_MAX) refs[id]++;
            }
        }
        pos += wc;
    }
    if (!u32_ty || !first_fn) goto done;

    // Pass 2: count dead-result Device-scope RMW atomics (234..241) with semantics 72 (AcquireRelease | UniformMemory).
    int n_sites = 0;
    for (size_t pos = first_fn; pos < nw;) {
        uint32_t wc = w[pos] >> 16;
        uint16_t op = (uint16_t)(w[pos] & 0xffffu);
        if (!wc || pos + wc > nw) goto done;
        if (op >= 234u && op <= 241u && wc == 7u) {
            uint32_t res_id = w[pos + 2];
            uint32_t sc = (w[pos + 4] < bound && chas[w[pos + 4]]) ? cval[w[pos + 4]] : 0xffffffffu;
            uint32_t sm = (w[pos + 5] < bound && chas[w[pos + 5]]) ? cval[w[pos + 5]] : 0xffffffffu;
            if (res_id < bound && refs[res_id] == 1u && sc == 1u && sm == 72u) n_sites++;
        }
        pos += wc;
    }
    if (!n_sites) goto done;

    // Pass 3: emit updated SPIR-V (insert OpConstant %u32_ty %c68 68 at first_fn if needed).
    int add_c68 = (c68 == 0);
    size_t extra = add_c68 ? 4 : 0;
    uint32_t *out = malloc((nw + extra) * sizeof *out);
    if (!out) { if (err && errn) snprintf(err, errn, "out of memory"); goto done; }
    memcpy(out, w, first_fn * sizeof *out);
    if (add_c68) {
        c68 = bound;
        out[3] = bound + 1u;
        out[first_fn + 0] = (4u << 16) | 43u;
        out[first_fn + 1] = u32_ty;
        out[first_fn + 2] = c68;
        out[first_fn + 3] = 68u;
    }
    memcpy(out + first_fn + extra, w + first_fn, (nw - first_fn) * sizeof *out);
    for (size_t pos = first_fn + extra; pos < nw + extra;) {
        uint32_t wc = out[pos] >> 16;
        uint16_t op = (uint16_t)(out[pos] & 0xffffu);
        if (op >= 234u && op <= 241u && wc == 7u) {
            uint32_t res_id = out[pos + 2];
            uint32_t sc = (out[pos + 4] < bound && chas[out[pos + 4]]) ? cval[out[pos + 4]] : 0xffffffffu;
            uint32_t sm = (out[pos + 5] < bound && chas[out[pos + 5]]) ? cval[out[pos + 5]] : 0xffffffffu;
            if (res_id < bound && refs[res_id] == 1u && sc == 1u && sm == 72u) out[pos + 5] = c68;
        }
        pos += wc;
    }
    if (out_nw) *out_nw = nw + extra;
    if (sites) *sites = n_sites;
    ret = out;

done:
    free(cval); free(chas); free(refs);
    return ret;
}

// ---------- DM_VK_SPV_PQ_DONT_UNROLL: Prevent NIR register-pressure unroll spikes in PQ CS ----------
// Pure compiler hint (OpLoopMerge LoopControl DontUnroll = 0x2): identical semantics, avoids speculative unrolling
// of inner work loops in persistent-queue shaders (promotes 251426e9 and 12a52b68 from 6->8 waves/core on Adreno 830).
uint32_t *vka_spv_pq_dont_unroll(const uint32_t *w, size_t nw, size_t *out_nw, int *loops, char *err, size_t errn) {
    if (out_nw) *out_nw = 0;
    if (loops) *loops = 0;
    if (err && errn) err[0] = 0;
    if (!w || nw < 5 || w[0] != 0x07230203u) return NULL;
    int n_loops = 0;
    for (size_t pos = 5; pos < nw;) {
        uint32_t wc = w[pos] >> 16;
        uint16_t op = (uint16_t)(w[pos] & 0xffffu);
        if (!wc || pos + wc > nw) return NULL;
        if (op == 246u && wc >= 4u && (w[pos + 3] & 2u) == 0u) n_loops++;
        pos += wc;
    }
    if (!n_loops) return NULL;
    uint32_t *out = malloc(nw * sizeof *out);
    if (!out) { if (err && errn) snprintf(err, errn, "out of memory"); return NULL; }
    memcpy(out, w, nw * sizeof *out);
    for (size_t pos = 5; pos < nw;) {
        uint32_t wc = out[pos] >> 16;
        uint16_t op = (uint16_t)(out[pos] & 0xffffu);
        if (op == 246u && wc >= 4u && (out[pos + 3] & 2u) == 0u) {
            out[pos + 3] = (out[pos + 3] & ~1u) | 2u;
        }
        pos += wc;
    }
    if (out_nw) *out_nw = nw;
    if (loops) *loops = n_loops;
    return out;
}
