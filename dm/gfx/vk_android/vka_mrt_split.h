#ifndef VKA_MRT_SPLIT_H
#define VKA_MRT_SPLIT_H
#include <stdint.h>

enum {
    VKA_MRT_SPLIT_MIN_COLORS = 2u,
    VKA_MRT_SPLIT_MULT = 4u,
    VKA_MRT_SPLIT_HARD_CAP = 2400u,
};

/* Returns 1 when a mid-pass chunk split (DM_VK_CHUNK_PASS) should be deferred:
 * - Preserves the existing >= 16M-pixel tiler protection unconditionally.
 * - For active MRT passes (ncolor >= 2), defers mid-pass GMEM flushes up to a
 *   bounded submission-safety ceiling (max(cp * 4, VKA_MRT_SPLIT_HARD_CAP),
 *   clamped at 8192) so descriptor pool / scratch / watchdog limits hold. */
static inline int vka_mrt_chunk_defer(uint64_t draws_in_part, int cp,
                                      uint32_t w, uint32_t h,
                                      uint32_t active_colors) {
    if ((uint64_t)w * (uint64_t)h >= (16ull << 20)) return 1;
    if (cp <= 0 || active_colors < VKA_MRT_SPLIT_MIN_COLORS) return 0;
    uint64_t cap = (uint64_t)cp * (uint64_t)VKA_MRT_SPLIT_MULT;
    if (cap < VKA_MRT_SPLIT_HARD_CAP) cap = VKA_MRT_SPLIT_HARD_CAP;
    if (cap > 8192u) cap = 8192u;
    return draws_in_part < cap;
}
#endif
