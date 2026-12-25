#pragma once
#include <stdint.h>
#include <string.h>
#include "../../host/plat/plat.h"

// The shipped TXD decoder consumes consecutive Rb operands as two vectors.
// NVIDIA orders the registers per coordinate (ux,uy,vx,vy). SPIR-V Grad
// expects (ux,vx),(uy,vy). These two independent vec2 constructors are used
// exclusively by the sample. Both middle IDs are defined before either one.
// Accept the exact base words or the exact e585 Quad X output. No opcode,
// register computation, mask, discard, decoration or descriptor is changed.
static inline int astra_txd_fix(uint64_t key, uint32_t *w, size_t bytes) {
    static const struct {
        uint64_t key;
        uint32_t bytes, a, b, uy, vx;
        uint8_t hash[32];
    } sites[] = {
        { UINT64_C(0xe585afe0f1015ab3), 12992, 2056, 2060, 647, 659, { 0x00, 0xbe, 0xc5, 0xb6, 0x67, 0x20, 0x6c, 0x52, 0xc2, 0x67, 0x60, 0xbe, 0xc1, 0xf5, 0x8d, 0x8b, 0xb3, 0xf4, 0xee, 0x1e, 0x89, 0x35, 0xa6, 0x50, 0xa7, 0x9d, 0x79, 0xb2, 0xd5, 0x21, 0xdb, 0xf1 } },
        { UINT64_C(0xe585afe0f1015ab3), 13088, 2080, 2084, 647, 659, { 0x17, 0x97, 0x4e, 0x32, 0x90, 0xff, 0xee, 0x6d, 0xc7, 0xef, 0x96, 0xbd, 0x42, 0x7c, 0x44, 0x54, 0x50, 0xad, 0x3f, 0xd6, 0x4b, 0xb6, 0x22, 0xf7, 0x41, 0x8e, 0x7c, 0x35, 0x29, 0xa0, 0x31, 0x56 } },
        { UINT64_C(0x26144a2a94618592), 24360, 4094, 4098, 1579, 1591, { 0x41, 0xd6, 0x26, 0x60, 0x42, 0xc5, 0xa0, 0xbc, 0xa2, 0xf0, 0xa8, 0x3a, 0xf0, 0x03, 0xe0, 0x7d, 0xf9, 0x3d, 0x7d, 0x2d, 0x83, 0x53, 0xc0, 0x1a, 0xb6, 0xe1, 0x62, 0x0b, 0xaa, 0x6a, 0x3b, 0xd7 } },
    };
    if (!w) return 0;
    for (size_t i = 0; i < sizeof sites / sizeof sites[0]; ++i) {
        if (sites[i].key != key || sites[i].bytes != bytes) continue;
        uint32_t a = sites[i].a, b = sites[i].b;
        if (w[a] != sites[i].uy || w[b] != sites[i].vx) return 0;
        uint8_t digest[32];
        plat_sha256(w, bytes, digest);
        if (memcmp(digest, sites[i].hash, sizeof digest)) return 0;
        w[a] = sites[i].vx;
        w[b] = sites[i].uy;
        return 1;
    }
    return 0;
}
