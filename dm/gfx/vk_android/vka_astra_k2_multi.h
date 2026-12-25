// Open-source export stub: the offline P26 pass-28 SPIR-V binary (vka_astra_k2.inc)
// is intentionally omitted from the public repository because its upstream shader
// binary provenance is not unambiguously covered by MIT. When built with
// -PnxFsr4Npu=true and user-supplied HTP v79 assets, vka_fsr4.c falls back cleanly
// to the stock K2 pipeline loaded from the user's own asset bundle.
#pragma once
#include <stddef.h>
#include <stdint.h>

static const uint8_t astra_k2_sha[32] = {0};

typedef struct {
    uint32_t w, h, rw, rh, num, den, pitch;
    float inv;
} astra_k2_plan_t;

static inline int astra_k2_plan(uint32_t w, uint32_t h, uint32_t rw, uint32_t rh, astra_k2_plan_t *out) {
    (void)w; (void)h; (void)rw; (void)rh; (void)out;
    return 0;
}

static inline int astra_k2_eligible(const astra_k2_plan_t *plan, const f4_consts *k) {
    (void)plan; (void)k;
    return 0;
}

static inline uint32_t *astra_k2_build(const astra_k2_plan_t *p, size_t *sz) {
    (void)p;
    if (sz) *sz = 0;
    return NULL;
}
