// Hardware-SMMU direct virtual addressing window (DM_VK_GMEM_DIRECT) — pure geometry,
// alignment, chunk-splitting, and accounting logic (shared between vka_mem.c and unit tests).
//
// Maps guest virtual addresses [va_lo, va_hi) linearly into a single sparse VkBuffer
// (or contiguous chunks when nchunks > 1) at [bda_base, bda_base + (va_hi - va_lo)) with
// constant delta = bda_base - va_lo (mod 2^64). Unbound holes inside [va_lo, va_hi) rely on
// Vulkan sparseResidencyBuffer + sparseResidencyNonResidentStrict (KGSL MAP_ZERO).
#ifndef DM_VKA_GMEM_DIRECT_H
#define DM_VKA_GMEM_DIRECT_H

#include <stdint.h>
#include <stddef.h>

enum {
    VKA_GMEM_DIRECT_MIN_PG = 4096ULL,
    VKA_GMEM_DIRECT_GRAN = 2ULL << 30,                   // 2 GiB window granularity
    VKA_GMEM_DIRECT_DEFAULT_GB = 112ULL,                 // 72 GiB guest AS + 40 GiB VPOOL (leaves 144 GiB of 256 GiB sparse VA)
    VKA_GMEM_DIRECT_MIN_VPOOL_HEADROOM = 8ULL << 30,     // minimum 8 GiB above guest AS for VPOOL
    VKA_GMEM_DIRECT_DESIRED_VPOOL_HEADROOM = 40ULL << 30,// desired 40 GiB above guest AS for VPOOL
    VKA_GMEM_DIRECT_SPARE_VA = 64ULL << 30,              // leave >= 64 GiB sparse VA free for textures/VPOOL
    VKA_GMEM_DIRECT_MAX_CHUNKS = 128,
};

typedef struct {
    uint64_t va_lo, va_hi;     // guest virtual window [va_lo, va_hi)
    uint64_t bda_base;         // contiguous GPU device address at va_lo
    uint64_t delta;            // bda_base - va_lo (mod 2^64): host_bda = guest_va + delta
    uint64_t chunk_sz;         // size of each sparse VkBuffer (equals va_hi - va_lo when nchunks == 1)
    uint64_t align;            // required sparse bind alignment (<= 4096 on Adreno 830 KGSL)
    uint32_t nchunks;          // 1 for single-VBO mode (preferred on KGSL/Turnip)
    int active;                // 1 only after buffer(s) created, BDA-verified, and self-tested
    int degraded;              // 1 if any runtime OOB/unaligned/bind failure occurred
    uint64_t binds, unbinds, vp_binds, vp_unbinds;
    uint64_t rej_oob, rej_align, bind_fail;
} vka_gmem_direct_state;

typedef int (*vka_gmem_direct_emit_fn)(void *ctx, uint32_t chunk_idx, uint64_t chunk_off,
                                       uint64_t size, uint64_t mem_id, uint64_t mem_off);

// Compute gran-aligned guest virtual window [va_lo, va_hi) strictly covering
// [as_base, as_base + as_size) AND giving VPOOL at least VKA_GMEM_DIRECT_MIN_VPOOL_HEADROOM
// (up to VKA_GMEM_DIRECT_DESIRED_VPOOL_HEADROOM) starting at vpool_lo, bounded by max_win_bytes.
// Returns 1 on success, 0 if it cannot fit within max_win_bytes.
static inline int vka_gmem_direct_calc_window(
    uint64_t as_base, uint64_t as_size, uint64_t vpool_lo,
    uint64_t max_win_bytes, uint64_t gran,
    uint64_t *out_lo, uint64_t *out_hi)
{
    if (!as_base || !as_size || !gran || (gran & (gran - 1)) != 0)
        return 0;
    if (as_base > UINT64_MAX - as_size)
        return 0;

    uint64_t as_end = as_base + as_size;
    uint64_t eff_vpool_lo = vpool_lo;
    if (eff_vpool_lo < as_end)
        eff_vpool_lo = (as_end + 0x1FFFFFULL) & ~0x1FFFFFULL;

    uint64_t lo = as_base & ~(gran - 1);
    uint64_t min_hi = eff_vpool_lo + VKA_GMEM_DIRECT_MIN_VPOOL_HEADROOM;
    if (min_hi < eff_vpool_lo) return 0;
    min_hi = (min_hi + gran - 1) & ~(gran - 1);

    uint64_t want_hi = eff_vpool_lo + VKA_GMEM_DIRECT_DESIRED_VPOOL_HEADROOM;
    if (want_hi < eff_vpool_lo) want_hi = min_hi;
    want_hi = (want_hi + gran - 1) & ~(gran - 1);

    uint64_t max_win = max_win_bytes & ~(gran - 1);
    if (!max_win || min_hi <= lo) return 0;
    if (min_hi - lo > max_win) return 0;

    uint64_t cap_hi = lo + max_win;
    if (cap_hi < lo) return 0;
    uint64_t hi = want_hi <= cap_hi ? want_hi : cap_hi;
    if (hi < min_hi) hi = min_hi;

    *out_lo = lo;
    *out_hi = hi;
    return 1;
}

// Validate [addr, addr + size) against [st->va_lo, st->va_hi) and st->align, split across
// chunk_sz boundaries (single call when nchunks == 1), and invoke emit() for each sub-range.
// Returns 1 on full success, 0 on OOB / unaligned / emit failure (updates counters).
static inline int vka_gmem_direct_split(
    vka_gmem_direct_state *st,
    uint64_t addr, uint64_t size,
    uint64_t mem_id, uint64_t mem_off,
    vka_gmem_direct_emit_fn emit, void *ctx)
{
    if (!st || !st->active || !size) return 1;
    if (addr > UINT64_MAX - size) { st->rej_oob++; return 0; }
    uint64_t end = addr + size;
    if (addr < st->va_lo || end > st->va_hi) {
        st->rej_oob++;
        return 0;
    }
    uint64_t al = st->align ? st->align : VKA_GMEM_DIRECT_MIN_PG;
    if ((addr & (al - 1)) != 0 || (size & (al - 1)) != 0 || (mem_id && (mem_off & (al - 1)) != 0)) {
        st->rej_align++;
        return 0;
    }

    if (st->nchunks == 1) {
        if (!emit(ctx, 0, addr - st->va_lo, size, mem_id, mem_id ? mem_off : 0)) {
            st->bind_fail++;
            return 0;
        }
        return 1;
    }

    uint64_t cur = addr;
    uint64_t cur_moff = mem_off;
    while (cur < end) {
        uint64_t rel = cur - st->va_lo;
        uint32_t ci = (uint32_t)(rel / st->chunk_sz);
        uint64_t coff = rel - (uint64_t)ci * st->chunk_sz;
        uint64_t room = st->chunk_sz - coff;
        uint64_t take = (end - cur < room) ? (end - cur) : room;
        if (ci >= st->nchunks) { st->rej_oob++; return 0; }
        if (!emit(ctx, ci, coff, take, mem_id, mem_id ? cur_moff : 0)) {
            st->bind_fail++;
            return 0;
        }
        cur += take;
        cur_moff += take;
    }
    return 1;
}

#endif
