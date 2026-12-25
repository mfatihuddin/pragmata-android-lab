// Indexed NVN2 push constants. SDK 20 stores compute block i at state + 0x8b8 + i*0x100;
// nxnative 2a40e528 uses the same flattened offset in OP_PUSH_CONST and driver bank 24.
#pragma once
#include <stdint.h>
#include <string.h>
#include "dmsh_abi.h"

static inline int nvn_push_offset(int compute, uint64_t block, uint64_t off, uint64_t size, uint16_t *out) {
    if (block >= (compute ? DMSH_PUSH_BLOCKS : 6) || size > DMSH_PUSH_SIZE || off > DMSH_PUSH_SIZE - size) return 0;
    *out = (uint16_t)(block * DMSH_PUSH_SIZE + off);
    return 1;
}
static inline int nvn_push_apply(uint8_t *dst, unsigned off, unsigned size, const void *src) {
    if (size > DMSH_PUSH_BYTES || off > DMSH_PUSH_BYTES - size || !src) return 0;
    memcpy(dst + off, src, size);
    return 1;
}
