// Virtual memory pool sparse-buffer aliasing helper (shared between vka_mem.c and host unit tests).
// Pure bookkeeping for chunked sparse buffers, physical-segment splitting, remap/partial-unmap tracking,
// virtual segment coalescing, and safe invalidation when physical memory or virtual pools go away.
#ifndef DM_VKA_VPOOL_H
#define DM_VKA_VPOOL_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    VKA_VPOOL_PG = 4096ULL,
    VKA_VPOOL_DEFAULT_CHUNK = 512ULL << 20,
    VKA_VPOOL_WIN_LO = 0x5200000000ULL,
    VKA_VPOOL_PIDX_SPAN = 0x1fe0000000ULL,   // 127.5 GiB (DM_VK_GMEM_PIDX_MB=256 minus 2*VKA_PIDX_GRAN)
};

typedef struct {
    uint64_t lo, hi;
    uint64_t buf_id;     // opaque handle (VkBuffer cast or test ID), 0 if not yet allocated
    uint64_t bda;        // buffer device address at chunk start
    uint64_t align;      // required sparse alignment from VkMemoryRequirements
} vka_vp_chunk;

typedef struct {
    uint64_t lo, hi;     // virtual address range [lo, hi)
    uint64_t mem_id;     // opaque physical VkDeviceMemory handle
    uint64_t mem_off;    // byte offset inside mem_id
    uint64_t paddr;      // guest physical address at lo
    uint64_t gen;        // pool map_gen when this mapping was installed
} vka_vp_map;

typedef struct {
    uint64_t lo, hi;     // virtual address range [lo, hi)
    uint64_t plo, phi;   // guest physical address range [plo, phi) that backed [lo, hi)
    uint64_t mem_id;     // opaque physical VkDeviceMemory handle
    uint64_t gen;        // pool map_gen at the time the unmap was deferred
    uint64_t fence;      // GPU fence serial that must complete before unmapping
} vka_vp_defer;

typedef struct {
    uint64_t lo, hi;     // reserved virtual pool window [lo, hi)
    uint64_t chunk_sz;   // nominal chunk size (power-of-2 multiple of VKA_VPOOL_PG)
    size_t nchunk;
    vka_vp_chunk *chunk;
    vka_vp_map *maps;
    size_t nmaps, cmaps;
    vka_vp_defer *defers;
    size_t ndefers, cdefers;
    uint64_t map_gen;
    uint64_t *retired_mems;
    size_t nretired, cretired;
    int dropping;
} vka_vp_pool;

typedef struct {
    vka_vp_pool *pools;
    size_t npools, cpools;
} vka_vp_tab;

// Input physical segment descriptor (sorted, disjoint [lo, hi)).
typedef struct {
    uint64_t lo, hi;
    uint64_t mem_id;
} vka_vp_phys_seg;

// Emitted sparse bind/unbind record (mem_id == 0 means unbind).
typedef struct {
    uint64_t buf_id;
    uint64_t chunk_off;
    uint64_t size;
    uint64_t mem_id;
    uint64_t mem_off;
    uint64_t vaddr;      // guest virtual address corresponding to chunk_off
} vka_vp_bind;

typedef struct {
    // Lazily create a chunk sparse buffer covering [lo, hi). Returns 1 on success with *buf_id, *bda, *align populated.
    int (*chunk_create)(void *ctx, uint64_t lo, uint64_t hi, uint64_t *buf_id, uint64_t *bda, uint64_t *align);
    // Optional: destroy a chunk sparse buffer created during a failed map transaction.
    void (*chunk_destroy)(void *ctx, uint64_t lo, uint64_t hi, uint64_t buf_id);
    // Emit one sparse buffer bind or unbind (mem_id == 0). Returns 1 on success.
    int (*bind_emit)(void *ctx, const vka_vp_bind *b);
    // Optional: roll back the last `emitted` binds emitted during the current transaction on failure.
    void (*bind_cancel)(void *ctx, size_t emitted);
    // Optional: atomically commit/queue the full batch of `nbinds` binds before maps/vseg commit. Returns 1 on success.
    int (*bind_flush)(void *ctx, const vka_vp_bind *binds, size_t nbinds);
    // Optional: pre-reserve capacity in the caller's segment table for `extra` additional entries. Returns 1 on success.
    int (*vseg_reserve)(void *ctx, size_t extra);
    // Update the caller's sorted segment table (g_sg) for mapped/unmapped virtual subranges.
    void (*vseg_add)(void *ctx, uint64_t lo, uint64_t hi, uint64_t buf_id, uint64_t chunk_lo, uint64_t chunk_bda);
    void (*vseg_del)(void *ctx, uint64_t lo, uint64_t hi);
} vka_vp_ops;

static inline uint64_t vka_vp_choose_chunk(uint64_t max_buf, uint64_t va_lim, uint64_t env_mb) {
    uint64_t c = env_mb ? (env_mb << 20) : (uint64_t)VKA_VPOOL_DEFAULT_CHUNK;
    if (c < VKA_VPOOL_PG) c = VKA_VPOOL_PG;
    if (max_buf && c > max_buf) c = max_buf;
    if (va_lim && c > va_lim / 4 && va_lim / 4 >= VKA_VPOOL_PG) c = va_lim / 4;
    // Round down to a power of two >= VKA_VPOOL_PG so chunk math is exact.
    uint64_t p = VKA_VPOOL_PG;
    while (p <= (c >> 1)) p <<= 1;
    return p;
}

static inline void vka_vp_calc_window(uint64_t as_base, uint64_t as_size, uint64_t *win_lo, uint64_t *win_hi) {
    uint64_t lo = VKA_VPOOL_WIN_LO;
    if (as_base) {
        uint64_t as_end = (as_base + as_size + 0x1FFFFFULL) & ~0x1FFFFFULL;
        if (as_end > lo) lo = as_end;
        uint64_t pidx_base = as_base & ~((1ULL << 28) - 1);
        *win_hi = pidx_base + VKA_VPOOL_PIDX_SPAN;
    } else {
        *win_hi = VKA_VPOOL_WIN_LO + (64ULL << 30);
    }
    *win_lo = lo;
}

static inline uint64_t vka_vp_clamp_reserve(uint64_t req_size, uint64_t win_lo, uint64_t win_hi, uint64_t headroom) {
    uint64_t sz = (req_size + VKA_VPOOL_PG - 1) & ~(VKA_VPOOL_PG - 1);
    if (win_hi <= win_lo) return 0;
    uint64_t avail = (win_hi - win_lo) & ~(VKA_VPOOL_PG - 1);
    if (sz <= avail) return sz;
    if (headroom && avail > headroom + (1ULL << 30)) return (avail - headroom) & ~(VKA_VPOOL_PG - 1);
    return avail;
}

static inline vka_vp_pool *vka_vp_find(const vka_vp_tab *t, uint64_t addr) {
    size_t lo = 0, hi = t->npools;
    while (lo < hi) {
        size_t m = lo + (hi - lo) / 2;
        if (t->pools[m].hi <= addr) lo = m + 1;
        else hi = m;
    }
    if (lo < t->npools && addr >= t->pools[lo].lo && addr < t->pools[lo].hi)
        return &t->pools[lo];
    return NULL;
}

static inline vka_vp_pool *vka_vp_ensure_pool(vka_vp_tab *t, uint64_t lo, uint64_t hi, uint64_t chunk_sz) {
    vka_vp_pool *ex = vka_vp_find(t, lo);
    if (ex && ex->lo == lo && ex->hi == hi) return ex->dropping ? NULL : ex;
    if (ex || hi <= lo || !chunk_sz) return NULL;
    uint64_t span = hi - lo;
    size_t nc = (size_t)((span + chunk_sz - 1) / chunk_sz);
    vka_vp_chunk *ck = (vka_vp_chunk *)calloc(nc, sizeof *ck);
    if (!ck) return NULL;
    for (size_t i = 0; i < nc; i++) {
        ck[i].lo = lo + (uint64_t)i * chunk_sz;
        uint64_t c_hi = ck[i].lo + chunk_sz;
        ck[i].hi = c_hi < hi ? c_hi : hi;
    }
    if (t->npools == t->cpools) {
        size_t cap = t->cpools ? t->cpools * 2 : 8;
        vka_vp_pool *np = (vka_vp_pool *)realloc(t->pools, cap * sizeof *np);
        if (!np) { free(ck); return NULL; }
        t->pools = np; t->cpools = cap;
    }
    size_t at = t->npools;
    while (at > 0 && t->pools[at - 1].lo > lo) at--;
    if (at < t->npools && t->pools[at].lo < hi) { free(ck); return NULL; }
    memmove(&t->pools[at + 1], &t->pools[at], (t->npools - at) * sizeof *t->pools);
    t->pools[at] = (vka_vp_pool){.lo = lo, .hi = hi, .chunk_sz = chunk_sz, .nchunk = nc, .chunk = ck};
    t->npools++;
    return &t->pools[at];
}

static inline int vka_vp_retire_mem(vka_vp_pool *p, uint64_t mem_id) {
    if (!mem_id) return 1;
    for (size_t i = 0; i < p->nretired; i++) if (p->retired_mems[i] == mem_id) return 1;
    if (p->nretired == p->cretired) {
        size_t cap = p->cretired ? p->cretired * 2 : 16;
        uint64_t *nm = (uint64_t *)realloc(p->retired_mems, cap * sizeof *nm);
        if (!nm) return 0;
        p->retired_mems = nm; p->cretired = cap;
    }
    p->retired_mems[p->nretired++] = mem_id;
    return 1;
}

// Clear/split active vka_vp_map intervals overlapping [lo, hi). Returns 0 only on OOM during middle split or retire tracking.
static inline int vka_vp_maps_clear(vka_vp_pool *p, uint64_t lo, uint64_t hi) {
    size_t i = 0;
    while (i < p->nmaps && p->maps[i].hi <= lo) i++;
    while (i < p->nmaps && p->maps[i].lo < hi) {
        vka_vp_map *m = &p->maps[i];
        if (!vka_vp_retire_mem(p, m->mem_id)) return 0;
        if (m->lo < lo && m->hi > hi) {
            if (p->nmaps == p->cmaps) {
                size_t cap = p->cmaps ? p->cmaps * 2 : 64;
                vka_vp_map *nm = (vka_vp_map *)realloc(p->maps, cap * sizeof *nm);
                if (!nm) return 0;
                p->maps = nm; p->cmaps = cap;
                m = &p->maps[i];
            }
            uint64_t d = hi - m->lo;
            vka_vp_map right = {hi, m->hi, m->mem_id, m->mem_off + d, m->paddr ? m->paddr + d : 0, m->gen};
            m->hi = lo;
            memmove(&p->maps[i + 2], &p->maps[i + 1], (p->nmaps - i - 1) * sizeof *p->maps);
            p->maps[i + 1] = right;
            p->nmaps++;
            break;
        } else if (m->lo < lo) {
            m->hi = lo;
            i++;
        } else if (m->hi > hi) {
            uint64_t d = hi - m->lo;
            m->mem_off += d;
            if (m->paddr) m->paddr += d;
            m->lo = hi;
            break;
        } else {
            memmove(&p->maps[i], &p->maps[i + 1], (p->nmaps - i - 1) * sizeof *p->maps);
            p->nmaps--;
        }
    }
    return 1;
}

static inline int vka_vp_has_defer_overlap(const vka_vp_pool *p, uint64_t lo, uint64_t hi) {
    for (size_t i = 0; i < p->ndefers; i++) {
        if (p->defers[i].lo < hi && lo < p->defers[i].hi) return 1;
    }
    return 0;
}

static inline int vka_vp_maps_insert(vka_vp_pool *p, uint64_t lo, uint64_t hi, uint64_t mem_id, uint64_t mem_off, uint64_t paddr, uint64_t gen) {
    if (!vka_vp_maps_clear(p, lo, hi)) return 0;
    size_t i = 0;
    while (i < p->nmaps && p->maps[i].lo < lo) i++;
    int def_mid = vka_vp_has_defer_overlap(p, lo, hi);
    // Try coalescing left when neither interval is covered by a pending deferred unmap.
    if (!def_mid && i > 0 && p->maps[i - 1].hi == lo && p->maps[i - 1].mem_id == mem_id &&
        p->maps[i - 1].mem_off + (p->maps[i - 1].hi - p->maps[i - 1].lo) == mem_off &&
        p->maps[i - 1].paddr + (p->maps[i - 1].hi - p->maps[i - 1].lo) == paddr &&
        !vka_vp_has_defer_overlap(p, p->maps[i - 1].lo, p->maps[i - 1].hi)) {
        p->maps[i - 1].hi = hi;
        p->maps[i - 1].gen = gen;
        if (i < p->nmaps && p->maps[i].lo == hi && p->maps[i].mem_id == mem_id &&
            p->maps[i].mem_off == p->maps[i - 1].mem_off + (p->maps[i - 1].hi - p->maps[i - 1].lo) &&
            p->maps[i].paddr == p->maps[i - 1].paddr + (p->maps[i - 1].hi - p->maps[i - 1].lo) &&
            !vka_vp_has_defer_overlap(p, p->maps[i].lo, p->maps[i].hi)) {
            p->maps[i - 1].hi = p->maps[i].hi;
            memmove(&p->maps[i], &p->maps[i + 1], (p->nmaps - i - 1) * sizeof *p->maps);
            p->nmaps--;
        }
        return 1;
    }
    // Try coalescing right when neither interval is covered by a pending deferred unmap.
    if (!def_mid && i < p->nmaps && p->maps[i].lo == hi && p->maps[i].mem_id == mem_id &&
        p->maps[i].mem_off == mem_off + (hi - lo) &&
        p->maps[i].paddr == paddr + (hi - lo) &&
        !vka_vp_has_defer_overlap(p, p->maps[i].lo, p->maps[i].hi)) {
        p->maps[i].lo = lo;
        p->maps[i].mem_off = mem_off;
        p->maps[i].paddr = paddr;
        p->maps[i].gen = gen;
        return 1;
    }
    if (p->nmaps == p->cmaps) {
        size_t cap = p->cmaps ? p->cmaps * 2 : 64;
        vka_vp_map *nm = (vka_vp_map *)realloc(p->maps, cap * sizeof *nm);
        if (!nm) return 0;
        p->maps = nm; p->cmaps = cap;
    }
    memmove(&p->maps[i + 1], &p->maps[i], (p->nmaps - i) * sizeof *p->maps);
    p->maps[i] = (vka_vp_map){lo, hi, mem_id, mem_off, paddr, gen};
    p->nmaps++;
    return 1;
}

static inline void vka_vp_staging_free(vka_vp_pool *s) {
    free(s->maps);
    free(s->retired_mems);
    s->maps = NULL; s->nmaps = s->cmaps = 0;
    s->retired_mems = NULL; s->nretired = s->cretired = 0;
}

static inline void vka_vp_staging_commit(vka_vp_pool *dst, vka_vp_pool *src) {
    free(dst->maps);
    free(dst->retired_mems);
    dst->maps = src->maps;
    dst->nmaps = src->nmaps;
    dst->cmaps = src->cmaps;
    dst->retired_mems = src->retired_mems;
    dst->nretired = src->nretired;
    dst->cretired = src->cretired;
    dst->map_gen = src->map_gen;
}

static inline int vka_vp_maps_clone(const vka_vp_pool *src, vka_vp_pool *dst) {
    *dst = *src;
    dst->maps = NULL;
    dst->nmaps = 0;
    dst->cmaps = 0;
    dst->retired_mems = NULL;
    dst->nretired = 0;
    dst->cretired = 0;
    if (src->nmaps) {
        size_t cap = src->cmaps >= src->nmaps ? src->cmaps : src->nmaps;
        vka_vp_map *m = (vka_vp_map *)malloc(cap * sizeof *m);
        if (!m) return 0;
        memcpy(m, src->maps, src->nmaps * sizeof *m);
        dst->maps = m;
        dst->nmaps = src->nmaps;
        dst->cmaps = cap;
    }
    if (src->nretired) {
        size_t rcap = src->cretired >= src->nretired ? src->cretired : src->nretired;
        uint64_t *rm = (uint64_t *)malloc(rcap * sizeof *rm);
        if (!rm) {
            free(dst->maps);
            dst->maps = NULL; dst->nmaps = dst->cmaps = 0;
            return 0;
        }
        memcpy(rm, src->retired_mems, src->nretired * sizeof *rm);
        dst->retired_mems = rm;
        dst->nretired = src->nretired;
        dst->cretired = rcap;
    }
    return 1;
}

static inline void vka_vp_rollback_chunks(vka_vp_pool *p, size_t c0, size_t nspan, const uint8_t *created,
                                          const vka_vp_ops *ops, void *ctx) {
    if (!created) return;
    for (size_t i = 0; i < nspan; i++) {
        if (!created[i]) continue;
        vka_vp_chunk *ck = &p->chunk[c0 + i];
        uint64_t id = ck->buf_id;
        ck->buf_id = 0;
        ck->bda = 0;
        ck->align = 0;
        if (ops && ops->chunk_destroy && id) ops->chunk_destroy(ctx, ck->lo, ck->hi, id);
    }
}

static inline int vka_vp_map_range(vka_vp_pool *p, uint64_t vaddr, uint64_t size, uint64_t paddr,
                                   const vka_vp_phys_seg *psegs, size_t npsegs,
                                   const vka_vp_ops *ops, void *ctx) {
    if (!p || p->dropping || !ops || !ops->chunk_create || !ops->bind_emit || !size) return 0;
    if (vaddr < p->lo || vaddr > p->hi || size > p->hi - vaddr) return 0;
    if ((vaddr | size | paddr) & (VKA_VPOOL_PG - 1)) return 0;
    size_t c0 = (size_t)((vaddr - p->lo) / p->chunk_sz);
    size_t c1 = (size_t)((vaddr + size - 1 - p->lo) / p->chunk_sz);
    size_t nspan = c1 - c0 + 1;
    uint8_t created_stk[64];
    uint8_t *created = nspan <= sizeof(created_stk) ? created_stk : (uint8_t *)calloc(nspan, 1);
    if (!created) return 0;
    if (created == created_stk) memset(created_stk, 0, nspan);

    for (size_t ci = c0; ci <= c1; ci++) {
        vka_vp_chunk *ck = &p->chunk[ci];
        if (!ck->buf_id) {
            if (!ops->chunk_create(ctx, ck->lo, ck->hi, &ck->buf_id, &ck->bda, &ck->align) || !ck->buf_id) {
                ck->buf_id = 0; ck->bda = 0; ck->align = 0;
                vka_vp_rollback_chunks(p, c0, nspan, created, ops, ctx);
                if (created != created_stk) free(created);
                return 0;
            }
            created[ci - c0] = 1;
        }
    }
    // Pass 1: validate physical coverage and sparse alignment before mutating maps/segments.
    uint64_t cur = 0;
    size_t pi = 0, nslices = 0;
    while (cur < size) {
        uint64_t va = vaddr + cur, pa = paddr + cur;
        size_t ci = (size_t)((va - p->lo) / p->chunk_sz);
        const vka_vp_chunk *ck = &p->chunk[ci];
        while (pi < npsegs && psegs[pi].hi <= pa) pi++;
        if (pi >= npsegs || pa < psegs[pi].lo || !psegs[pi].mem_id) {
            vka_vp_rollback_chunks(p, c0, nspan, created, ops, ctx);
            if (created != created_stk) free(created);
            return 0;
        }
        uint64_t rem = size - cur;
        uint64_t ck_rem = ck->hi - va;
        uint64_t ps_rem = psegs[pi].hi - pa;
        uint64_t step = rem < ck_rem ? rem : ck_rem;
        if (ps_rem < step) step = ps_rem;
        uint64_t align = ck->align ? ck->align : VKA_VPOOL_PG;
        if (((va - ck->lo) | (pa - psegs[pi].lo) | step) & (align - 1)) {
            vka_vp_rollback_chunks(p, c0, nspan, created, ops, ctx);
            if (created != created_stk) free(created);
            return 0;
        }
        nslices++;
        cur += step;
    }
    // Pass 2: stage mapping intervals, reserve vseg capacity, and build bind records without mutating live state.
    vka_vp_pool staging;
    if (!vka_vp_maps_clone(p, &staging)) {
        vka_vp_rollback_chunks(p, c0, nspan, created, ops, ctx);
        if (created != created_stk) free(created);
        return 0;
    }
    if (ops->vseg_reserve && !ops->vseg_reserve(ctx, nslices + 2)) {
        vka_vp_staging_free(&staging);
        vka_vp_rollback_chunks(p, c0, nspan, created, ops, ctx);
        if (created != created_stk) free(created);
        return 0;
    }
    vka_vp_bind *binds = (vka_vp_bind *)calloc(nslices, sizeof *binds);
    if (!binds) {
        vka_vp_staging_free(&staging);
        vka_vp_rollback_chunks(p, c0, nspan, created, ops, ctx);
        if (created != created_stk) free(created);
        return 0;
    }
    cur = 0;
    pi = 0;
    uint64_t map_gen = ++staging.map_gen;
    for (size_t s = 0; s < nslices; s++) {
        uint64_t va = vaddr + cur, pa = paddr + cur;
        size_t ci = (size_t)((va - p->lo) / p->chunk_sz);
        const vka_vp_chunk *ck = &p->chunk[ci];
        while (pi < npsegs && psegs[pi].hi <= pa) pi++;
        uint64_t rem = size - cur;
        uint64_t ck_rem = ck->hi - va;
        uint64_t ps_rem = psegs[pi].hi - pa;
        uint64_t step = rem < ck_rem ? rem : ck_rem;
        if (ps_rem < step) step = ps_rem;
        binds[s] = (vka_vp_bind){ck->buf_id, va - ck->lo, step, psegs[pi].mem_id, pa - psegs[pi].lo, va};
        if (!vka_vp_maps_insert(&staging, va, va + step, psegs[pi].mem_id, pa - psegs[pi].lo, pa, map_gen)) {
            free(binds);
            vka_vp_staging_free(&staging);
            vka_vp_rollback_chunks(p, c0, nspan, created, ops, ctx);
            if (created != created_stk) free(created);
            return 0;
        }
        cur += step;
    }
    // Pass 3: emit and flush sparse binds with rollback if any slice or batch flush fails.
    for (size_t s = 0; s < nslices; s++) {
        if (!ops->bind_emit(ctx, &binds[s])) {
            if (ops->bind_cancel) ops->bind_cancel(ctx, s);
            free(binds);
            vka_vp_staging_free(&staging);
            vka_vp_rollback_chunks(p, c0, nspan, created, ops, ctx);
            if (created != created_stk) free(created);
            return 0;
        }
    }
    if (ops->bind_flush && !ops->bind_flush(ctx, binds, nslices)) {
        if (ops->bind_cancel) ops->bind_cancel(ctx, nslices);
        free(binds);
        vka_vp_staging_free(&staging);
        vka_vp_rollback_chunks(p, c0, nspan, created, ops, ctx);
        if (created != created_stk) free(created);
        return 0;
    }
    // Pass 4: infallible commit of p->maps, p->retired_mems, and virtual g_sg entries.
    vka_vp_staging_commit(p, &staging);
    if (ops->vseg_add) {
        for (size_t ci = c0; ci <= c1; ci++) {
            const vka_vp_chunk *ck = &p->chunk[ci];
            uint64_t u_lo = vaddr > ck->lo ? vaddr : ck->lo;
            uint64_t u_hi = (vaddr + size) < ck->hi ? (vaddr + size) : ck->hi;
            ops->vseg_add(ctx, u_lo, u_hi, ck->buf_id, ck->lo, ck->bda);
        }
    }
    free(binds);
    if (created != created_stk) free(created);
    return 1;
}

static inline int vka_vp_unmap_range(vka_vp_pool *p, uint64_t vaddr, uint64_t size,
                                     const vka_vp_ops *ops, void *ctx) {
    if (!p || p->dropping || !ops || !ops->bind_emit || !size) return 0;
    if (vaddr < p->lo || vaddr > p->hi || size > p->hi - vaddr) return 0;
    if ((vaddr | size) & (VKA_VPOOL_PG - 1)) return 0;
    uint64_t lo = vaddr, hi = vaddr + size;
    size_t c0 = (size_t)((lo - p->lo) / p->chunk_sz);
    size_t c1 = (size_t)((hi - 1 - p->lo) / p->chunk_sz);
    // Pass 1: validate chunk sparse alignment for every overlapping chunk before mutating maps or segments.
    size_t nbinds = 0;
    for (size_t ci = c0; ci <= c1; ci++) {
        const vka_vp_chunk *ck = &p->chunk[ci];
        uint64_t u_lo = lo > ck->lo ? lo : ck->lo;
        uint64_t u_hi = hi < ck->hi ? hi : ck->hi;
        uint64_t align = ck->align ? ck->align : VKA_VPOOL_PG;
        if (((u_lo - ck->lo) | (u_hi - u_lo)) & (align - 1)) return 0;
        if (ck->buf_id) nbinds++;
    }
    // Pass 2: stage cleared mapping table, reserve vseg capacity, and build unbind records.
    vka_vp_pool staging;
    if (!vka_vp_maps_clone(p, &staging)) return 0;
    if (!vka_vp_maps_clear(&staging, lo, hi)) {
        vka_vp_staging_free(&staging);
        return 0;
    }
    if (ops->vseg_reserve && !ops->vseg_reserve(ctx, 2)) {
        vka_vp_staging_free(&staging);
        return 0;
    }
    vka_vp_bind *binds = nbinds ? (vka_vp_bind *)calloc(nbinds, sizeof *binds) : NULL;
    if (nbinds && !binds) {
        vka_vp_staging_free(&staging);
        return 0;
    }
    size_t bi = 0;
    for (size_t ci = c0; ci <= c1; ci++) {
        const vka_vp_chunk *ck = &p->chunk[ci];
        if (!ck->buf_id) continue;
        uint64_t u_lo = lo > ck->lo ? lo : ck->lo;
        uint64_t u_hi = hi < ck->hi ? hi : ck->hi;
        binds[bi++] = (vka_vp_bind){ck->buf_id, u_lo - ck->lo, u_hi - u_lo, 0, 0, u_lo};
    }
    // Pass 3: emit and flush unbind ops with rollback on failure.
    for (size_t s = 0; s < nbinds; s++) {
        if (!ops->bind_emit(ctx, &binds[s])) {
            if (ops->bind_cancel) ops->bind_cancel(ctx, s);
            free(binds);
            vka_vp_staging_free(&staging);
            return 0;
        }
    }
    if (ops->bind_flush && !ops->bind_flush(ctx, binds, nbinds)) {
        if (ops->bind_cancel) ops->bind_cancel(ctx, nbinds);
        free(binds);
        vka_vp_staging_free(&staging);
        return 0;
    }
    // Pass 4: infallible commit of p->maps, p->retired_mems, and virtual g_sg removal.
    vka_vp_staging_commit(p, &staging);
    if (ops->vseg_del) ops->vseg_del(ctx, lo, hi);
    free(binds);
    return 1;
}

// Defer sparse unbinding and g_sg removal of [vaddr, vaddr + size) until `fence` completes on the GPU,
// matching nxnative's vunmap_defer semantics: the logical CPU page table is cleared immediately by the caller,
// while the sparse chunk binding, p->maps, and physical backing reference remain held until vka_vp_drain_defers.
static inline int vka_vp_defer_unmap(vka_vp_pool *p, uint64_t vaddr, uint64_t size, uint64_t fence) {
    if (!p || p->dropping || !size) return 0;
    if (vaddr < p->lo || vaddr > p->hi || size > p->hi - vaddr) return 0;
    if ((vaddr | size) & (VKA_VPOOL_PG - 1)) return 0;
    uint64_t lo = vaddr, hi = vaddr + size;
    size_t c0 = (size_t)((lo - p->lo) / p->chunk_sz);
    size_t c1 = (size_t)((hi - 1 - p->lo) / p->chunk_sz);
    for (size_t ci = c0; ci <= c1; ci++) {
        const vka_vp_chunk *ck = &p->chunk[ci];
        uint64_t u_lo = lo > ck->lo ? lo : ck->lo;
        uint64_t u_hi = hi < ck->hi ? hi : ck->hi;
        uint64_t align = ck->align ? ck->align : VKA_VPOOL_PG;
        if (((u_lo - ck->lo) | (u_hi - u_lo)) & (align - 1)) return 0;
    }
    size_t i0 = 0;
    while (i0 < p->nmaps && p->maps[i0].hi <= lo) i0++;
    size_t n_ov = 0;
    for (size_t i = i0; i < p->nmaps && p->maps[i].lo < hi; i++) n_ov++;
    size_t need = p->ndefers + (n_ov ? n_ov : 1);
    if (need > p->cdefers) {
        size_t cap = p->cdefers ? p->cdefers : 32;
        while (cap < need) cap *= 2;
        vka_vp_defer *nd = (vka_vp_defer *)realloc(p->defers, cap * sizeof *nd);
        if (!nd) return 0;
        p->defers = nd;
        p->cdefers = cap;
    }
    uint64_t gen = ++p->map_gen;
    if (!n_ov) {
        p->defers[p->ndefers++] = (vka_vp_defer){lo, hi, 0, 0, 0, gen, fence};
        return 1;
    }
    for (size_t i = i0; i < p->nmaps && p->maps[i].lo < hi; i++) {
        const vka_vp_map *m = &p->maps[i];
        uint64_t mlo = m->lo > lo ? m->lo : lo;
        uint64_t mhi = m->hi < hi ? m->hi : hi;
        uint64_t d_off = mlo - m->lo;
        uint64_t plo = m->paddr ? m->paddr + d_off : 0;
        uint64_t phi = plo ? plo + (mhi - mlo) : 0;
        p->defers[p->ndefers++] = (vka_vp_defer){mlo, mhi, plo, phi, m->mem_id, gen, fence};
    }
    return 1;
}

// Check whether mapping [vaddr, vaddr + size) -> [paddr, paddr + size) overwrites any currently live
// or deferred-unmapped virtual pages OR reuses physical backing still held by an uncompleted deferred unmap.
static inline int vka_vp_overwrites(const vka_vp_pool *p, uint64_t vaddr, uint64_t size, uint64_t paddr) {
    if (!p || !size) return 0;
    uint64_t vlo = vaddr, vhi = vaddr + size;
    size_t i = 0;
    while (i < p->nmaps && p->maps[i].hi <= vlo) i++;
    if (i < p->nmaps && p->maps[i].lo < vhi) return 1;
    uint64_t plo = paddr, phi = paddr ? paddr + size : 0;
    for (size_t d = 0; d < p->ndefers; d++) {
        if (p->defers[d].lo < vhi && vlo < p->defers[d].hi) return 1;
        if (plo && p->defers[d].plo && p->defers[d].plo < phi && plo < p->defers[d].phi) return 1;
    }
    return 0;
}

// Drain deferred unmaps whose GPU fence has completed (d.fence <= done_fence, or all != 0).
// Any subrange that was remapped after d.gen (m->gen > d.gen) or is still held by a newer uncompleted
// deferred unmap is left intact; all other subranges are unbound from sparse chunks and removed from g_sg.
static inline int vka_vp_drain_defers(vka_vp_pool *p, uint64_t done_fence, int all,
                                      const vka_vp_ops *ops, void *ctx) {
    if (!p || p->dropping || !p->ndefers) return 1;
    int ok = 1;
    size_t i = 0;
    while (i < p->ndefers) {
        vka_vp_defer d = p->defers[i];
        if (!all && d.fence > done_fence) {
            i++;
            continue;
        }
        memmove(&p->defers[i], &p->defers[i + 1], (p->ndefers - i - 1) * sizeof *p->defers);
        p->ndefers--;
        uint64_t cur = d.lo;
        while (cur < d.hi) {
            size_t mi = 0;
            while (mi < p->nmaps && p->maps[mi].hi <= cur) mi++;
            if (mi >= p->nmaps || p->maps[mi].lo >= d.hi) break;
            uint64_t mlo = p->maps[mi].lo > cur ? p->maps[mi].lo : cur;
            uint64_t mhi = p->maps[mi].hi < d.hi ? p->maps[mi].hi : d.hi;
            uint64_t mgen = p->maps[mi].gen;
            cur = mhi;
            if (mgen <= d.gen) {
                if (!vka_vp_unmap_range(p, mlo, mhi - mlo, ops, ctx)) ok = 0;
            }
        }
    }
    return ok;
}

static inline int vka_vp_pool_has_live(const vka_vp_tab *t, uint64_t lo, uint64_t hi) {
    const vka_vp_pool *p = vka_vp_find(t, lo);
    if (!p || p->lo != lo || p->hi != hi || p->dropping) return 0;
    if (p->nmaps || p->ndefers) return 1;
    for (size_t ci = 0; ci < p->nchunk; ci++) if (p->chunk[ci].buf_id) return 1;
    return 0;
}

// Detach every active virtual mapping referencing phys_mem_id, remove its virtual g_sg ranges,
// emit unbind ops (into ops->bind_emit, or collected for post-fence execution), and consume any
// retired reference left by a prior unmap/remap so the caller knows a sparse flush is required
// before vkFreeMemory.
static inline int vka_vp_detach_phys(vka_vp_tab *t, uint64_t phys_mem_id, const vka_vp_ops *ops, void *ctx) {
    if (!phys_mem_id) return 0;
    int touched = 0;
    for (size_t pi = 0; pi < t->npools; pi++) {
        vka_vp_pool *p = &t->pools[pi];
        size_t i = 0;
        while (i < p->nmaps) {
            if (p->maps[i].mem_id != phys_mem_id) { i++; continue; }
            touched = 1;
            uint64_t lo = p->maps[i].lo, hi = p->maps[i].hi;
            memmove(&p->maps[i], &p->maps[i + 1], (p->nmaps - i - 1) * sizeof *p->maps);
            p->nmaps--;
            if (ops && ops->vseg_del) ops->vseg_del(ctx, lo, hi);
            size_t c0 = (size_t)((lo - p->lo) / p->chunk_sz);
            size_t c1 = (size_t)((hi - 1 - p->lo) / p->chunk_sz);
            for (size_t ci = c0; ci <= c1; ci++) {
                const vka_vp_chunk *ck = &p->chunk[ci];
                if (!ck->buf_id) continue;
                uint64_t u_lo = lo > ck->lo ? lo : ck->lo;
                uint64_t u_hi = hi < ck->hi ? hi : ck->hi;
                vka_vp_bind b = {ck->buf_id, u_lo - ck->lo, u_hi - u_lo, 0, 0, u_lo};
                if (ops && ops->bind_emit) ops->bind_emit(ctx, &b);
            }
        }
        size_t di = 0;
        while (di < p->ndefers) {
            if (p->defers[di].mem_id != phys_mem_id) { di++; continue; }
            touched = 1;
            memmove(&p->defers[di], &p->defers[di + 1], (p->ndefers - di - 1) * sizeof *p->defers);
            p->ndefers--;
        }
        size_t ri = 0;
        while (ri < p->nretired) {
            if (p->retired_mems[ri] != phys_mem_id) { ri++; continue; }
            touched = 1;
            memmove(&p->retired_mems[ri], &p->retired_mems[ri + 1], (p->nretired - ri - 1) * sizeof *p->retired_mems);
            p->nretired--;
        }
    }
    return touched;
}

// Phase 1 of virtual pool teardown under g_pl: retire all active physical references, emit unbinds
// for every materialized chunk, remove virtual g_sg entries, and mark the pool as dropping while
// keeping it in t->pools until GPU + sparse completion finishes.
static inline int vka_vp_begin_drop(vka_vp_tab *t, uint64_t lo, uint64_t hi, const vka_vp_ops *ops, void *ctx) {
    vka_vp_pool *p = vka_vp_find(t, lo);
    if (!p || p->lo != lo || p->hi != hi || p->dropping) return 0;
    for (size_t i = 0; i < p->nmaps; i++) {
        if (!vka_vp_retire_mem(p, p->maps[i].mem_id)) return 0;
    }
    for (size_t i = 0; i < p->ndefers; i++) {
        if (!vka_vp_retire_mem(p, p->defers[i].mem_id)) return 0;
    }
    size_t nbinds = 0;
    for (size_t ci = 0; ci < p->nchunk; ci++) if (p->chunk[ci].buf_id) nbinds++;
    vka_vp_bind *binds = nbinds ? (vka_vp_bind *)calloc(nbinds, sizeof *binds) : NULL;
    if (nbinds && !binds) return 0;
    size_t bi = 0;
    for (size_t ci = 0; ci < p->nchunk; ci++) {
        const vka_vp_chunk *ck = &p->chunk[ci];
        if (!ck->buf_id) continue;
        binds[bi++] = (vka_vp_bind){ck->buf_id, 0, ck->hi - ck->lo, 0, 0, ck->lo};
    }
    if (ops && ops->bind_emit) {
        for (size_t s = 0; s < nbinds; s++) {
            if (!ops->bind_emit(ctx, &binds[s])) {
                if (ops->bind_cancel) ops->bind_cancel(ctx, s);
                free(binds);
                return 0;
            }
        }
    }
    if (ops && ops->bind_flush && !ops->bind_flush(ctx, binds, nbinds)) {
        if (ops->bind_cancel) ops->bind_cancel(ctx, nbinds);
        free(binds);
        return 0;
    }
    free(binds);
    p->nmaps = 0;
    p->ndefers = 0;
    if (ops && ops->vseg_del) ops->vseg_del(ctx, p->lo, p->hi);
    p->dropping = 1;
    return 1;
}

static inline int vka_vp_take_pool(vka_vp_tab *t, uint64_t lo, uint64_t hi, vka_vp_pool *out) {
    for (size_t i = 0; i < t->npools; i++) {
        if (t->pools[i].lo == lo && t->pools[i].hi == hi) {
            *out = t->pools[i];
            free(out->defers);
            out->defers = NULL;
            out->ndefers = out->cdefers = 0;
            free(out->retired_mems);
            out->retired_mems = NULL;
            out->nretired = out->cretired = 0;
            memmove(&t->pools[i], &t->pools[i + 1], (t->npools - i - 1) * sizeof *t->pools);
            t->npools--;
            return 1;
        }
    }
    return 0;
}

static inline int vka_vp_recheck_map(const void *snap_vp, const void *cur_vp,
                                     uint64_t snap_vgen, uint64_t cur_vgen, uint64_t vlen,
                                     uint64_t snap_pgen, uint64_t cur_pgen,
                                     uintptr_t snap_pmem, uintptr_t cur_pmem,
                                     uint64_t snap_psize, uint64_t cur_psize,
                                     uint64_t voff, uint64_t poff, uint64_t size) {
    if (!snap_vp || snap_vp != cur_vp || !snap_vgen || snap_vgen != cur_vgen) return 0;
    if (!snap_pgen || snap_pgen != cur_pgen || !snap_pmem || snap_pmem != cur_pmem || snap_psize != cur_psize) return 0;
    if (!size || voff > vlen || size > vlen - voff) return 0;
    if (poff > cur_psize || size > cur_psize - poff) return 0;
    return 1;
}

static inline void vka_vp_hang_fence_window(uint64_t want, uint64_t sem_at, uint64_t done, uint64_t queued,
                                            uint64_t *lo_out, uint64_t *hi_out) {
    uint64_t eff_at = sem_at >= done ? sem_at : done;
    uint64_t focus = want ? want : eff_at + 1;
    if (eff_at + 1 < focus) focus = eff_at + 1;
    uint64_t lo = focus > 3 ? focus - 3 : 1;
    uint64_t hi = want > eff_at + 1 ? want : eff_at + 1;
    if (queued > hi) hi = queued;
    if (hi > lo + 15) hi = lo + 15;
    if (lo_out) *lo_out = lo;
    if (hi_out) *hi_out = hi;
}

#endif
