// Open-source export stub for vka_evolution.h.
// Offline per-shader SPIR-V delta patch tables (vka_ev_*.inc) derived from
// copyrighted game shaders are intentionally omitted from the public source drop.
// Generic, game-independent SPIR-V passes implemented in C (e.g. vka_spv_sbuf_vec,
// vka_spvpatch, vka_astra_txd_all, vka_memu) remain active.
#ifndef VKA_EVOLUTION_H
#define VKA_EVOLUTION_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static inline int ev_material(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_gbuffer(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_vertex(uint64_t key, uint32_t **module, size_t *bytes,
                            uint64_t lo, uint64_t hi, uint64_t delta) {
    (void)key; (void)module; (void)bytes; (void)lo; (void)hi; (void)delta; return 0;
}
static inline int ev_stream(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_reuse(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline uint8_t ev_word_slot(uint64_t key, const void *bindings,
                                   unsigned count, unsigned modules,
                                   uint32_t base_bytes, uint32_t lds_bytes) {
    (void)key; (void)bindings; (void)count; (void)modules;
    (void)base_bytes; (void)lds_bytes; return 0;
}
static inline int ev_compute_words(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_leader_target(const uint8_t uuid[16], uint32_t device) {
    static const uint8_t expected[16] = {
        0xc0,0x1f,0x4d,0xbd,0xfc,0x14,0x74,0xa6,0xe6,0x76,0xff,0xcc,0x6a,0x52,0x5d,0xa5
    };
    return device == 0x44050001u && !memcmp(uuid, expected, sizeof expected);
}
static inline int ev_leader(uint64_t key, const uint32_t *module, size_t *bytes, uint32_t **result) {
    (void)key; (void)module; (void)bytes; (void)result; return 0;
}
static inline int ev_mesh_output(int tile, int export_on, uint64_t key,
                                 const uint32_t *module, size_t words,
                                 uint32_t **result, size_t *out_words) {
    (void)tile; (void)export_on; (void)key; (void)module;
    (void)words; (void)result; (void)out_words; return 0;
}
static inline int ev_wave_native(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_lds_pack(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_match_all(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_wg_fence(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_stride(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_warp(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_cs_burst(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_shfl_opt(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_sbuf_vec(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_visbuf_fskip(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_visbuf_nc_key(uint64_t key) {
    (void)key; return 0;
}
static inline int ev_stride_ext(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_shflnat_is_target(uint64_t key) {
    (void)key; return 0;
}
static inline int ev_shfl_nat(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_wgf_ext(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
static inline int ev_raster_span(uint64_t key, uint32_t **module, size_t *bytes) {
    (void)key; (void)module; (void)bytes; return 0;
}
#endif
