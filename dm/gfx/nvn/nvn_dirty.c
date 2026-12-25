// Write-protect dirty-page tracking for guest memory: pool pages of packaged textures (CPU writes, GPU reads) are set read-only after upload, and as soon as the game writes it faults -> mark dirty, unprotect;
// before use, check the write generation of the covered pages and re-upload if newer than at upload time. NVN semantics: a texture descriptor points to pool memory, and the GPU reads the current content every time
// (measured: the game writes streamed assets into texture storage that is still being sampled, without re-registering).
// Signal handler constraint: the page-fault path uses only atomic operations and mprotect, no allocation, no locks.
#include "nvn_dirty.h"
#include "../../host/dm.h"
#include <stdatomic.h>
#include <errno.h>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __ANDROID__
#define DIRTY_BLOCK_KB 64
#else
#define DIRTY_BLOCK_KB 0
#endif

// Order of page state and mprotect: the side changing protection first sets the state to BUSY and sets the final state only after mprotect has landed; other threads wait when they see BUSY.
//   set read-only: NONE -> BUSY -> mprotect(read-only) -> PROT; unprotect: PROT -> BUSY -> mprotect(writable) -> NONE.
// Invariant: a page whose state is NONE is always writable, one whose state is PROT is always read-only. Setting read-only used to be "record PROT, then mprotect"; in between, another thread's unprotect-before-write
// (the movie decoder thread writing a frame into texture storage, a disk read into a guest buffer) could set the state back to NONE, then the mprotect landed => the page read-only with state NONE: a game thread writing it got only
// "re-execute" from the fault handler and spun forever; a host system call reading into it saw NONE in prep_write, skipped, and failed with EFAULT (reproduced by t_dirty_race).
// BUSY lasts at most one mprotect (plus a few atomic writes when setting read-only). The wait is capped at BUSY_WAIT_MS and reports red beyond it: in the fault handler it then returns "not our page" so the crash handler reports truthfully
enum { PG_NONE = 0, PG_PROT = 1, PG_BUSY = 2 };
enum { BUSY_WAIT_MS = 2000 };
// Tracked ranges = the memory pools (registered by MemoryPoolInitialize). After a pool is destroyed its live=0 slot is reused; the signal handler scans without locks.
// The table grows in blocks of 1,024 slots, up to 262,144; a block is never moved or freed, so the signal handler reads it without locks. A pool past the end goes untracked: its textures count
// as dirty and are re-uploaded at every use. The table was a fixed 256 slots (Zelda has about 300 pools at the title), then a fixed 4,096, and Breath of the Wild reaches 4,006 pools in its first
// shrine. The scans only cover slots in use, so the capacity itself costs nothing
enum { BLK_SHIFT = 10, BLK = 1 << BLK_SHIFT, NBLK = 256, MAX_RANGE = BLK * NBLK };
// Ranges are rounded to host pages (16 KB) but guest memory pools are only 4 KB aligned: adjacent pools share their first / last pages, so one address can fall in several registered ranges.
// So: "is this texture tracked" looks for a range that holds its whole span; a fault / host pre-write unprotects and stamps every range covering that page; pool destruction identifies its range by the pool's exact start mem.
// (Previously the first range containing the address was always taken: two SMBW ASTC 6x5 textures whose pool's first page is shared with a small preceding pool were judged untracked and re-uploaded on every use, about 6 MB per frame)
// born: the clock when the range was registered. A page's generation starts at 0 then, so a stamp taken before that (content checked in a pool this memory held before, or while
// it was in no pool) could not see a write made in between: the old pool's pages were made writable when it was destroyed, and the game wrote the next pool's data into them
// without a fault. A stamp older than born therefore counts as written (nvn_dirty_since_span, nvn_dirty_bounds_since). Atomic: a reader through a kept handle may read it while
// the slot is registered again; it then sees either value, and the next check, after the release store of live, sees the new one
typedef _Atomic uint8_t dirty_state_t;
typedef _Atomic uint64_t dirty_gen_t;
typedef struct { _Atomic uintptr_t base, end, mem; _Atomic(dirty_state_t *) state; _Atomic(dirty_gen_t *) gen; uint8_t *ever; _Atomic size_t cap; _Atomic int live, red; _Atomic uint64_t born, max_gen; } range_t;   // red: a write protection in it failed (logged once); max_gen: monotonic upper bound of gen[] (>= born)
static _Atomic(range_t *) g_blk[NBLK];
static inline range_t *rg(int i) { return &atomic_load_explicit(&g_blk[i >> BLK_SHIFT], memory_order_acquire)[i & (BLK - 1)]; }
static _Atomic int g_nr;
static uintptr_t g_pg, g_shift;
// Protection changes in blocks of this many bytes, aligned to it, less one (DM_DIRTY_BLOCK_KB; 0 = by the page). Android's GPU memory is mapped by the kernel driver, and such maps never merge
// again once mprotect has split them: page-by-page tracking left a mapping per page ever protected, and Mario Kart World reached the system's limit of 65,530 mappings a process
// (39,726 of them single pages of /kgsl-3d0), after which any allocation in the process fails. In blocks, splits only land on block boundaries. The cost is on the safe side: a write
// stamps the whole block, so a texture beside the written one may upload again, so it starts only under pressure: when DM_DIRTY_BLOCK_AT separate regions have been protected for the first time. Regions, not pages:
// a large texture is many pages and one split, and Donkey Kong Bananza passes 16,384 pages at its title with 4,000 textures. Games that never get there stay page by page, with no extra uploads
static _Atomic uintptr_t g_bmask;
static uintptr_t g_bwant; static uint64_t g_ever, g_block_at;   // the block mask to use; regions first protected (under g_slot_mu), and the count where blocks start
static _Atomic uint64_t g_now = 1;
static _Atomic uint64_t g_faults, g_preps;
static _Atomic uint64_t g_adds_total;
static _Atomic int g_live, g_live_peak;   // number of registered pools and peak (for the memory readout line)
void nvn_dirty_stat(int *live, int *peak, int *cap) { *live = atomic_load(&g_live); *peak = atomic_load(&g_live_peak); *cap = MAX_RANGE; }
static _Atomic int g_overflow_logged;
static pthread_mutex_t g_slot_mu = PTHREAD_MUTEX_INITIALIZER;   // Pool creation, retirement and protection serialize descriptor lifetime; the page-fault path does not touch this mutex
static _Atomic uint64_t g_mp_calls, g_mp_pages, g_mp_ticks;   // This module's mprotect: call count, pages covered, time spent (mach timebase, safe in the page-fault path too)
// Failed mprotect calls: counted, with the last one's errno, address, length and protection (nvn_dirty_mp_fail, nvn_dirty_debug). A page's state follows what mprotect did, not
// what was asked: a protection that failed leaves the page NONE (writable) and GEN_UNPROT, an unprotection that failed leaves it PROT. Until 2026-11-09 a failure was only counted
// and the pages were marked PROT anyway: a page left writable never faulted, every later CPU write into it was missed and its textures kept their first upload
// (docs/reference/memory.md "A failed write protection hid CPU writes")
static _Atomic uint64_t g_mp_fail; static _Atomic int g_mp_errno, g_mp_fail_prot; static _Atomic uintptr_t g_mp_fail_a; static _Atomic size_t g_mp_fail_n;
// 0 = done, else the errno. errno is put back as it was: this runs in the page-fault handler too, and the interrupted code may be reading it
static int mp(uintptr_t a, size_t len, int prot) {
    int saved = errno, err = 0;
    uint64_t t = plat_abs_time();
    if (mprotect((void *)a, len, prot)) {
        err = errno ? errno : -1;
        atomic_store(&g_mp_errno, err); atomic_store(&g_mp_fail_a, a); atomic_store(&g_mp_fail_n, len); atomic_store(&g_mp_fail_prot, prot); atomic_fetch_add(&g_mp_fail, 1);
    }
    atomic_fetch_add(&g_mp_ticks, plat_abs_time() - t); atomic_fetch_add(&g_mp_calls, 1); atomic_fetch_add(&g_mp_pages, len >> g_shift);
    errno = saved;
    return err;
}
// The generation of a page whose write protection failed: writable and never faulting, so no write to it can be seen. It is above every stamp, so each texture over it counts as
// written at every check (uploaded again, as an untracked texture is) until a later protection of the page succeeds and stamps it
#define GEN_UNPROT UINT64_MAX

static plat_timebase_t g_tb;   // obtained when the first pool is registered (the fault path only multiplies and divides)
static _Atomic int g_busy_red;
// Wait for this page to leave BUSY. Returns 1 = it has left; 0 = waited past the limit (reported red once). Usable in a signal handler: only atomic reads, mach_absolute_time and sched_yield
static int busy_wait_snap(uintptr_t rb, dirty_state_t *st, uintptr_t p) {
    uint64_t t0 = 0;
    for (unsigned n = 1; atomic_load(&st[p]) == PG_BUSY; n++) {
        if (n & 0x3ff) continue;
        uint64_t now = plat_abs_time(); if (!t0) t0 = now;
        if ((now - t0) * g_tb.numer / g_tb.denom > (uint64_t)BUSY_WAIT_MS * 1000000ull) {
            if (!atomic_exchange(&g_busy_red, 1)) LOG("[RED] dirty-page tracking: page %p stuck 'busy' for over %d ms (the thread changing its protection has not finished), no longer waiting", (void *)(rb + (p << g_shift)), BUSY_WAIT_MS);
            return 0; }
        sched_yield();
    }
    return 1;
}
static int busy_wait(range_t *r, uintptr_t p) {
    return busy_wait_snap(atomic_load_explicit(&r->base, memory_order_acquire), atomic_load_explicit(&r->state, memory_order_acquire), p);
}
static int live_at(int i) { return atomic_load_explicit(&rg(i)->live, memory_order_acquire); }
// The first registered range that holds all of [a, a+len) (used for a texture's tracking / protection / dirty check). The first, not any: host-page rounding can make
// several ranges hold one span, and only the one that was protected has its writes stamped. A scan of Mario Kart World's 5,000 pools per look is a large share of its
// submit thread's time, so each thread keeps its last SPAN_CACHE selections, each with the bounds that made every earlier live range fail that lookup: a hit must keep
// failing them too, so it is the scan's own answer. Registration and retirement bracket their changes with an odd epoch, which drops every thread's cached selections.
// Only descriptors are cached, never page generations or clean/dirty answers (nxnative a2c731e3)
static _Atomic uint64_t g_range_epoch;
typedef struct { range_t *r; uintptr_t base, end, start_ub, end_lb; uint64_t epoch; } span_cache_t;   // start_ub / end_lb: exclusive bounds from the earlier ranges
enum { SPAN_CACHE = 8, SPAN_CACHE_MASK = SPAN_CACHE - 1 };   // a power of two, so the insertion counter wraps
static range_t *find_span(uintptr_t a, size_t len) {
    static _Thread_local span_cache_t sc[SPAN_CACHE]; static _Thread_local unsigned next;
    uintptr_t e = a + len;
    uint64_t ep = atomic_load_explicit(&g_range_epoch, memory_order_acquire);
    if (!(ep & 1))
        for (unsigned k = 0; k < SPAN_CACHE; k++) {   // newest first: lookups come in runs over one pool
            const span_cache_t *c = &sc[(next - 1 - k) & SPAN_CACHE_MASK];
            if (!c->r || c->epoch != ep || a < c->base || e > c->end) continue;
            if (a >= c->start_ub || e <= c->end_lb) continue;   // an earlier range would hold this span
            if (atomic_load_explicit(&g_range_epoch, memory_order_acquire) == ep) return c->r;
        }
    uintptr_t start_ub = UINTPTR_MAX, end_lb = 0;
    int n = atomic_load(&g_nr);
    for (int i = 0; i < n; i++) {
        range_t *r = rg(i);
        if (!live_at(i)) continue;
        uintptr_t b = r->base, l = r->end;
        if (a < b) { if (b < start_ub) start_ub = b; continue; }   // later hits must keep starting before this range
        if (e > l) { if (l > end_lb) end_lb = l; continue; }       // and keep ending past this one
        if (!(ep & 1) && atomic_load_explicit(&g_range_epoch, memory_order_acquire) == ep)
            sc[next++ & SPAN_CACHE_MASK] = (span_cache_t){ r, b, l, start_ub, end_lb, ep };
        return r;
    }
    return NULL;
}
// Pages p..q widened to their blocks, within the range
static void block_bounds(const range_t *r, uintptr_t *p, uintptr_t *q) {
    uintptr_t a = (r->base + (*p << g_shift)) & ~g_bmask, b = (r->base + (*q << g_shift)) | g_bmask;
    if (a < r->base) a = r->base;
    if (b >= r->end) b = r->end - 1;
    *p = (a - r->base) >> g_shift; *q = (b - r->base) >> g_shift;
}
static void stamp_page_snap(dirty_gen_t *max_gen, dirty_gen_t *gn, uintptr_t p) {
    uint64_t g = atomic_fetch_add(&g_now, 1) + 1;
    // Raise max_gen before storing gn[p] so no reader can observe max_gen <= stamp while gn[p] > stamp.
    if (max_gen) {
        uint64_t cur = atomic_load_explicit(max_gen, memory_order_relaxed);
        while (g > cur && !atomic_compare_exchange_weak_explicit(max_gen, &cur, g, memory_order_acq_rel, memory_order_relaxed)) {}
    }
    atomic_store(&gn[p], g);
    // Publish completion after the generation: a checker may have cached "clean" using the incremented clock before the generation store. Both fault and host-write paths
    // must invalidate that cached clock, as the page stays writable until the next upload protects it again.
    atomic_fetch_add(&g_now, 1);
}
static void stamp_page(range_t *r, uintptr_t p) {
    stamp_page_snap(&r->max_gen, atomic_load_explicit(&r->gen, memory_order_acquire), p);
}
// The caller has already changed the state from PROT to BUSY. 0 = done; else the errno: the page is still read-only, so it stays PROT (NONE is always writable) and the caller
// reports it as not released (a fault on it then reaches the crash handler, which says what it is, instead of re-executing the write forever)
static int unprotect_page_snap(uintptr_t rb, dirty_state_t *st, dirty_gen_t *gn, dirty_gen_t *max_gen, uintptr_t p) {
    if (mp(rb + (p << g_shift), g_pg, PROT_READ | PROT_WRITE)) { atomic_store(&st[p], PG_PROT); return 1; }
    stamp_page_snap(max_gen, gn, p);
    atomic_store(&st[p], PG_NONE);
    return 0;
}
// Unprotect one page of a range: if protected, unprotect and stamp it; if another thread is changing its protection, wait for it to finish and look again -- if the other side was setting read-only, the page is PROT after the wait and still has to be unprotected
// (an unprotect-before-write never reaches the fault handler, so it must be done here). Returns 1 = this page is managed by this module; 0 = it is not, the wait on BUSY timed out, or it could not be made writable
static int release_page_snap(uintptr_t rb, dirty_state_t *st_arr, dirty_gen_t *gn_arr, dirty_gen_t *max_gen, uintptr_t p, _Atomic uint64_t *count) {
    for (;;) {
        uint8_t st = PG_PROT;
        if (atomic_compare_exchange_strong(&st_arr[p], &st, PG_BUSY)) { if (unprotect_page_snap(rb, st_arr, gn_arr, max_gen, p)) return 0; if (count) atomic_fetch_add(count, 1); return 1; }
        if (st != PG_BUSY) return atomic_load(&gn_arr[p]) != 0;   // already NONE: just unprotected by another thread (the fault happened before the unprotect) -> re-execute; pages never protected are not ours
        if (!busy_wait_snap(rb, st_arr, p)) return 0;
    }
}
static int release_page(range_t *r, uintptr_t p, _Atomic uint64_t *count) {
    return release_page_snap(atomic_load_explicit(&r->base, memory_order_acquire),
                             atomic_load_explicit(&r->state, memory_order_acquire),
                             atomic_load_explicit(&r->gen, memory_order_acquire), &r->max_gen, p, count);
}
static int r3_prep = 1;  // immutable after dirty_init, including in the fault handler
static void release_pages(range_t *r, uintptr_t p, uintptr_t q, _Atomic uint64_t *count);
// A write fault releases the run of protected pages around the faulting page (up to g_frun pages each way, DM_DIRTY_FAULT_RUN_KB, default 1024), in one mprotect, not
// the page alone. Placed GPU memory is mapped by the kernel driver (/dev/kgsl-3d0), and its maps never merge again once split: a page made writable in the middle of a
// read-only stretch left two more maps. Kirby and the Forgotten Land overwrites hundreds of MiB of protected texture storage when it loads an area (60,864 write faults
// in about 10 s, 2026-11-13); page by page that passed vm.max_map_count (65,530) between two looks of the maps budget (vka_mem.c maps_tick, every 5 s), and from then on
// every mmap, mprotect and thread creation in the process failed with ENOMEM: an unprotect failed and the write crashed the game, placed maps failed, MapMemory stopped
// the host, Java could not start a thread. A whole run is one protection call's stretch (one texture's pages, nvn_dirty_protect), so releasing it splits nothing; the
// cap bounds what a write next to many textures stamps. The textures over the run upload again at their next use, as the pages the game is overwriting would anyway
static uintptr_t g_frun = 256;
static void fault_run(range_t *r, uintptr_t *p, uintptr_t *q) {
    size_t np = (r->end - r->base) >> g_shift; uintptr_t s = *p, e = *q;
    while (s > 0 && *p - s < g_frun && atomic_load(&r->state[s - 1]) == PG_PROT) s--;
    while (e + 1 < np && e - *q < g_frun && atomic_load(&r->state[e + 1]) == PG_PROT) e++;
    *p = s; *q = e;
}
static int on_fault(void *addr, int is_write, void *uc) {
    (void)uc;
    if (!is_write) return 0;
    uintptr_t a = (uintptr_t)addr; int ours = 0, n = atomic_load(&g_nr);
    for (int i = 0; i < n; i++)   // Every range sharing the page must be released: releasing only one leaves the other range's state at "protected", and later writes no longer fault and are missed
        { range_t *r = rg(i); if (live_at(i) && a >= r->base && a < r->end) {
            uintptr_t f = (a - r->base) >> g_shift, p = f, q = f;
            if (atomic_load(&r->state[f]) == PG_PROT) {   // (a page this range never protected releases nothing around it)
                if (g_bmask) block_bounds(r, &p, &q);
                fault_run(r, &p, &q);
                release_pages(r, p, q, &g_faults);   // (the faulting page among them, in one mprotect with its run)
            }
            ours |= release_page(r, f, &g_faults); } }   // its state now: NONE (released above or by another thread) claims it; still PROT tries the page alone
    return ours;
}
// Unprotect pages p..q of a range with one mprotect per run of protected pages (a host write over a whole texture, e.g. WriteTexels, used to make one system call per 16 KB page:
// Link's Awakening, about 275 a frame). Pages another thread is changing are handled one by one after the run so far is finished, so no BUSY page is held while waiting
static void release_pages_snap(uintptr_t rb, dirty_state_t *st_arr, dirty_gen_t *gn_arr, dirty_gen_t *max_gen, uintptr_t p, uintptr_t q, _Atomic uint64_t *count) {
    uintptr_t run = 0; int open = 0;
    for (uintptr_t i = p; i <= q + 1; i++) {
        // An already writable page needs no exclusive cache line. Keep the BUSY wait and CAS retry semantics.
        uint8_t st = i <= q && r3_prep ? atomic_load(&st_arr[i]) : PG_PROT;
        int took = i <= q && st == PG_PROT && atomic_compare_exchange_strong(&st_arr[i], &st, PG_BUSY);
        if (took) { if (!open) { run = i; open = 1; } continue; }
        if (open) {
            if (mp(rb + (run << g_shift), (i - run) << g_shift, PROT_READ | PROT_WRITE)) {
                // Linux changes protection mapping by mapping, so part of the run may have become writable: page by page, each page's state as it ends up
                for (uintptr_t k = run; k < i; k++) {
                    if (mp(rb + (k << g_shift), g_pg, PROT_READ | PROT_WRITE)) { atomic_store(&st_arr[k], PG_PROT); continue; }   // still read-only: the write faults and is reported
                    stamp_page_snap(max_gen, gn_arr, k); atomic_store(&st_arr[k], PG_NONE); if (count) atomic_fetch_add(count, 1);
                }
            } else {
                for (uintptr_t k = run; k < i; k++) { stamp_page_snap(max_gen, gn_arr, k); atomic_store(&st_arr[k], PG_NONE); }
                if (count) atomic_fetch_add(count, i - run);
            }
            open = 0;
        }
        if (i <= q && st == PG_BUSY) release_page_snap(rb, st_arr, gn_arr, max_gen, i, count);   // another thread is changing it: wait, then unprotect it if it ended up protected
    }
}
static void release_pages(range_t *r, uintptr_t p, uintptr_t q, _Atomic uint64_t *count) {
    release_pages_snap(atomic_load_explicit(&r->base, memory_order_acquire),
                       atomic_load_explicit(&r->state, memory_order_acquire),
                       atomic_load_explicit(&r->gen, memory_order_acquire), &r->max_gen, p, q, count);
}
// R3/R4. Cache just a window with a single unambiguous owner or a gap. Snapshot
// (base, end, cap, state, gen) under g_range_epoch validation so concurrent slot
// retirement and reuse cannot tear bounds, underflow q, or index past state/gen.
// Shared pages still go through every matching range in registration order.
static inline void prep_release_snap(uintptr_t rb, uintptr_t re, size_t cap, dirty_state_t *st, dirty_gen_t *gn, dirty_gen_t *max_gen, uintptr_t a, uintptr_t e) {
    if (!st || !gn || re <= rb) return;
    uintptr_t lo = a > rb ? a : rb, hi = e < re ? e : re;
    if (hi <= lo) return;
    uintptr_t p = (lo - rb) >> g_shift, q = (hi - 1 - rb) >> g_shift;
    uintptr_t bm = atomic_load_explicit(&g_bmask, memory_order_relaxed);
    if (bm) {
        uintptr_t ba = (rb + (p << g_shift)) & ~bm, bb = (rb + (q << g_shift)) | bm;
        if (ba < rb) ba = rb;
        if (bb >= re) bb = re - 1;
        p = (ba - rb) >> g_shift; q = (bb - rb) >> g_shift;
    }
    if (q >= cap) return;
    release_pages_snap(rb, st, gn, max_gen, p, q, &g_preps);
}
static void prep_write(void *addr, size_t len) {
    typedef struct { uintptr_t lo, hi; range_t *owner; uint64_t epoch; } prep_window;
    static _Thread_local prep_window cached;
    uintptr_t a = (uintptr_t)addr, e = a + len;
    if (!len || e <= a) return;
    uint64_t ep = atomic_load_explicit(&g_range_epoch, memory_order_acquire);
    int cacheable = r3_prep && !(ep & 1);
    if (cacheable && cached.epoch == ep && cached.lo <= a && e <= cached.hi &&
        atomic_load_explicit(&g_range_epoch, memory_order_acquire) == ep) {
        int ok = 1;
        if (cached.owner) {
            range_t *r = cached.owner;
            uintptr_t rb = atomic_load_explicit(&r->base, memory_order_acquire);
            uintptr_t re = atomic_load_explicit(&r->end, memory_order_acquire);
            size_t cap = atomic_load_explicit(&r->cap, memory_order_acquire);
            dirty_state_t *st = atomic_load_explicit(&r->state, memory_order_acquire);
            dirty_gen_t *gn = atomic_load_explicit(&r->gen, memory_order_acquire);
            if (atomic_load_explicit(&g_range_epoch, memory_order_acquire) == ep)
                prep_release_snap(rb, re, cap, st, gn, &r->max_gen, a, e);
            else
                ok = 0;
        }
        if (ok && atomic_load_explicit(&g_range_epoch, memory_order_acquire) == ep) return;
        cacheable = 0;
    }
    int n = atomic_load_explicit(&g_nr, memory_order_acquire);
    uintptr_t low = 0, high = UINTPTR_MAX;
    range_t *owner = NULL;
    for (int i = 0; i < n; i++) {
        range_t *r = rg(i);
        uintptr_t rb = 0, re = 0; size_t cap = 0; dirty_state_t *st = NULL; dirty_gen_t *gn = NULL;
        for (;;) {
            uint64_t ep_i = atomic_load_explicit(&g_range_epoch, memory_order_acquire);
            if (!live_at(i)) { r = NULL; break; }
            rb = atomic_load_explicit(&r->base, memory_order_acquire);
            re = atomic_load_explicit(&r->end, memory_order_acquire);
            cap = atomic_load_explicit(&r->cap, memory_order_acquire);
            st = atomic_load_explicit(&r->state, memory_order_acquire);
            gn = atomic_load_explicit(&r->gen, memory_order_acquire);
            if (atomic_load_explicit(&g_range_epoch, memory_order_acquire) == ep_i) break;
            cacheable = 0;
        }
        if (!r || re <= rb) continue;
        if (re <= a) { if (re > low) low = re; continue; }
        if (rb >= e) { if (rb < high) high = rb; continue; }
        if (owner || a < rb || e > re) cacheable = 0;
        owner = r;
        if (rb > low) low = rb;
        if (re < high) high = re;
        prep_release_snap(rb, re, cap, st, gn, &r->max_gen, a, e);
    }
    if (cacheable && atomic_load_explicit(&g_range_epoch, memory_order_acquire) == ep)
        cached = (prep_window){low, high, owner, ep};
}

// For the crash report (a write fault no hook claimed): every range, live or retired, that covers the address, with the page's state, generation and whether it was ever
// protected. A read-only page that no live range holds as PROT is a protection nobody owns (Kirby, 2026-11-13: writes into placed pool memory left r--s)
static void explain(void *addr) {
    uintptr_t a = (uintptr_t)addr; int n = atomic_load(&g_nr), k = 0;
    for (int i = 0; i < n; i++) {
        range_t *r = rg(i);
        if (a < r->base || a >= r->end) continue;
        uintptr_t p = (a - r->base) >> g_shift; uint64_t g = r->gen ? atomic_load(&r->gen[p]) : 0;
        fprintf(stderr, "[dm] fault dirty: range %d %s pool %#lx (%#lx-%#lx): page state %d (0 none, 1 protected, 2 busy), generation %llu (clock %llu), ever protected %d\n",
                i, live_at(i) ? "live" : "retired", (unsigned long)r->mem, (unsigned long)r->base, (unsigned long)r->end, r->state ? atomic_load(&r->state[p]) : -1,
                (unsigned long long)g, (unsigned long long)atomic_load(&g_now), r->ever ? r->ever[p] : -1);
        if (++k >= 8) break;
    }
    fprintf(stderr, "[dm] fault dirty: %d ranges cover it; blocks of %zu KiB; mprotect failures %llu, the last errno %d (%s) on %#lx+%#zx to prot %d\n", k, g_bmask ? (size_t)(g_bmask + 1) >> 10 : 0,
            (unsigned long long)atomic_load(&g_mp_fail), atomic_load(&g_mp_errno), strerror(atomic_load(&g_mp_errno) > 0 ? atomic_load(&g_mp_errno) : 0),
            (unsigned long)atomic_load(&g_mp_fail_a), atomic_load(&g_mp_fail_n), atomic_load(&g_mp_fail_prot));
}
// Page geometry, the timebase and the hooks (page fault, host pre-write, crash explanation) are set when the host loads, on one thread before main: every pool registration,
// fault and host pre-write sees them complete. They were set by the first nvn_dirty_add_range behind a plain flag, published before the geometry and the hooks and with no lock:
// a pool registered on another thread at that moment could get zero geometry or return before the hooks existed, and a host write into guest memory (hle_fs.c reading a file on a
// game thread) read crash.c's hook table while it grew (upstream PR #2225). With no pool registered the hooks scan an empty table, so a game that never makes one pays nothing for them
__attribute__((constructor)) static void dirty_init(void) {
    g_pg = (uintptr_t)getpagesize(); g_shift = __builtin_ctzl(g_pg); plat_timebase(&g_tb);
    dm_fault_explain_register(explain); dm_fault_hook_register(on_fault); dm_guest_write_prep_register(prep_write);
}
// The switches are read at the first registration, not at load: the launcher's settings may reach the environment after the host library is loaded
static void dirty_env(void) {
    const char *opt = getenv("DM_ASTRA_R3_PREP");
    if (opt && !atoi(opt)) r3_prep = 0;
    const char *e = getenv("DM_DIRTY_BLOCK_KB"); size_t kb = e ? strtoul(e, NULL, 0) : DIRTY_BLOCK_KB; size_t b = kb << 10;   // a power of two of at least a page, else by the page
    g_bwant = b > g_pg && !(b & (b - 1)) ? b - 1 : 0;
    e = getenv("DM_DIRTY_BLOCK_AT"); g_block_at = e ? strtoull(e, NULL, 0) : 8192;
    if (!g_block_at) g_bmask = g_bwant;
    e = getenv("DM_DIRTY_FAULT_RUN_KB"); { size_t kb2 = e ? strtoul(e, NULL, 0) : 1024; g_frun = (kb2 << 10) >> g_shift; }
}
void nvn_dirty_add_range(const void *mem, size_t size) {
    static pthread_once_t env_once = PTHREAD_ONCE_INIT;
    pthread_once(&env_once, dirty_env);   // before the range is published (the release store of live), so a fault in it sees the block settings
    atomic_fetch_add(&g_adds_total, 1);
    pthread_mutex_lock(&g_slot_mu);
    int n = atomic_load(&g_nr);
    int slot = -1;
    for (int i = 0; i < n; i++) if (!live_at(i)) { slot = i; break; }
    if (slot < 0) {
        if (n >= MAX_RANGE) {
            int expected = 0;
            if (atomic_compare_exchange_strong(&g_overflow_logged, &expected, 1)) LOG("[RED] dirty-page tracking ranges are full (%d), pool %p not tracked", MAX_RANGE, mem);
            pthread_mutex_unlock(&g_slot_mu); return;
        }
        slot = n;
        if (!atomic_load_explicit(&g_blk[n >> BLK_SHIFT], memory_order_acquire)) {   // published before g_nr counts the slot (the scans read g_nr first)
            range_t *b = calloc(BLK, sizeof *b); if (!b) die("dirty-page tracking range table allocation failed (block %d)", n >> BLK_SHIFT);
            atomic_store_explicit(&g_blk[n >> BLK_SHIFT], b, memory_order_release);
        }
    }
    atomic_fetch_add(&g_range_epoch, 1);   // odd while the registry changes: find_span's cached selections are dropped
    { int lv = atomic_fetch_add(&g_live, 1) + 1, pk = atomic_load(&g_live_peak); while (lv > pk && !atomic_compare_exchange_weak(&g_live_peak, &pk, lv)) {} }
    range_t *r = rg(slot);
    uintptr_t base = (uintptr_t)mem & ~(g_pg - 1), end = ((uintptr_t)mem + size + g_pg - 1) & ~(g_pg - 1);
    size_t np = (end - base) >> g_shift;
    dirty_state_t *state = atomic_load_explicit(&r->state, memory_order_relaxed);
    dirty_gen_t *gen = atomic_load_explicit(&r->gen, memory_order_relaxed);
    uint8_t *ever = r->ever;
    size_t cap = atomic_load_explicit(&r->cap, memory_order_relaxed);
    if (cap < np) {
        state = calloc(np, 1); gen = calloc(np, sizeof *gen); ever = calloc(np, 1);
        if (!state || !gen || !ever) die("dirty-page table allocation failed (%zu pages)", np);
        // The old array is not freed: the signal handler may still have a very brief stale reader; leak = 9 bytes per page.
        cap = np;
    } else {
        for (size_t k = 0; k < np; k++) {
            atomic_store_explicit(&state[k], 0, memory_order_relaxed);
            atomic_store_explicit(&gen[k], 0, memory_order_relaxed);
        }
        memset(ever, 0, np);
    }
    atomic_store_explicit(&r->state, state, memory_order_release);
    atomic_store_explicit(&r->gen, gen, memory_order_release);
    r->ever = ever;
    atomic_store_explicit(&r->cap, cap, memory_order_release);
    atomic_store_explicit(&r->base, base, memory_order_release);
    atomic_store_explicit(&r->end, end, memory_order_release);
    atomic_store_explicit(&r->mem, (uintptr_t)mem, memory_order_relaxed);
    atomic_store_explicit(&r->red, 0, memory_order_relaxed);
    uint64_t born = atomic_fetch_add(&g_now, 1) + 1;
    atomic_store_explicit(&r->born, born, memory_order_release);
    atomic_store_explicit(&r->max_gen, born, memory_order_release);
    atomic_fetch_add(&g_now, 1);   // published by the release store of live below; stamps taken from now on are past it
    if (slot == n) atomic_store_explicit(&g_nr, n + 1, memory_order_release);
    atomic_store_explicit(&r->live, 1, memory_order_release);
    atomic_fetch_add_explicit(&g_range_epoch, 1, memory_order_release);
    pthread_mutex_unlock(&g_slot_mu);
}
// Pool destruction: first restore still-protected pages to writable (the pool memory may be reused for something else once returned to the game), then mark invalid
void nvn_dirty_remove_range(const void *mem) {
    pthread_mutex_lock(&g_slot_mu);
    range_t *r = NULL; int n = atomic_load(&g_nr);
    for (int i = 0; i < n && !r; i++) if (live_at(i) && rg(i)->mem == (uintptr_t)mem) r = rg(i);   // Match by the pool's exact start: an adjacent pool sharing a page may have the same rounded base
    if (r) { atomic_fetch_add(&g_range_epoch, 1); prep_write((void *)r->base, r->end - r->base); atomic_store_explicit(&r->live, 0, memory_order_release); atomic_fetch_sub(&g_live, 1); atomic_fetch_add(&g_range_epoch, 1); }
    pthread_mutex_unlock(&g_slot_mu);
}
int nvn_dirty_tracked(const void *addr, size_t len) {
    return find_span((uintptr_t)addr, len) != NULL;
}
// The tracked range holding [addr, addr+len), as a handle a caller keeps (packaged textures: the scan over every range ran twice per texture lookup). NULL = untracked
const void *nvn_dirty_span(const void *addr, size_t len) { return len ? find_span((uintptr_t)addr, len) : NULL; }
// Set read-only: mark the pages BUSY first and mark them PROT only after mprotect has landed (for the order and the invariant see the state notes at the top of the file)
void nvn_dirty_protect(const void *addr, size_t len) {
    // Keep this descriptor live through the last mprotect. Retirement restores
    // RW under this same mutex; it must not finish between lookup and PG_BUSY.
    pthread_mutex_lock(&g_slot_mu);
    range_t *r = len ? find_span((uintptr_t)addr, len) : NULL;
    if (!r) { pthread_mutex_unlock(&g_slot_mu); return; }
    uintptr_t a = (uintptr_t)addr, p = (a - r->base) >> g_shift, q = (a + len - 1 - r->base) >> g_shift;
    if (g_bmask) block_bounds(r, &p, &q);
    // Consecutive pages are merged into one mprotect (per-page calls reach thousands per frame on the first upload of large textures; character select page startup frame 5: 4888 calls).
    // Pages already PROT / BUSY break the consecutive run: do not protect again, and do not touch pages another thread is changing.
    // A BUSY page is waited out (the run so far is protected first, so none of ours is BUSY meanwhile) and looked at again: an unprotect in progress leaves the page writable
    // with a generation the caller's stamp may cover, so skipped, its later writes never faulted and the texture stayed stale (MacNativeGames a166602)
    // A run whose mprotect fails is not protected (vm.max_map_count reached: ENOMEM; see the note at mp). Linux may have made part of it read-only before failing, so the run is
    // made writable again, and its pages stay NONE with GEN_UNPROT: the textures over them count as written at every check instead of keeping their first upload. The clock
    // moves, so the next check runs (vka_tex_prepare scans only when it moved). A page that cannot be made writable again either stays PROT (GEN_UNPROT too): NONE would
    // break the invariant, and its first write faults into unprotect_page. A later protection of such a page that succeeds stamps it (one more upload, then tracked as any
    // other). The failure is logged once per range, after the mutex is let go (a log line takes stderr's lock)
    uintptr_t run = 0, fa = 0; size_t fn = 0; int open = 0, fresh = 0, nfail = 0, ferr = 0, nstuck = 0;
    for (uintptr_t i = p; i <= q + 1; i++) {
        uint8_t st = PG_NONE;
        int took = i <= q && atomic_compare_exchange_strong(&r->state[i], &st, PG_BUSY);
        if (took && !r->ever[i]) { r->ever[i] = 1; if (!fresh) { fresh = 1; if (++g_ever == g_block_at && g_bwant && g_bmask != g_bwant) { g_bmask = g_bwant; LOG("dirty-page tracking: %llu regions protected so far, from now on in blocks of %zu KiB", (unsigned long long)g_ever, (size_t)((g_bwant + 1) >> 10)); } } }
        else fresh = 0;
        if (took && !open) { run = i; open = 1; }
        if (!took && open) {
            uintptr_t ra = r->base + (run << g_shift); size_t rn = (i - run) << g_shift; int err = mp(ra, rn, PROT_READ);
            if (!err) { for (uintptr_t k = run; k < i; k++) { if (atomic_load(&r->gen[k]) == GEN_UNPROT) stamp_page(r, k); atomic_store(&r->state[k], PG_PROT); } }
            else {
                int rerr = mp(ra, rn, PROT_READ | PROT_WRITE);
                atomic_store_explicit(&r->max_gen, GEN_UNPROT, memory_order_release);
                for (uintptr_t k = run; k < i; k++) {
                    int w = !rerr || !mp(r->base + (k << g_shift), g_pg, PROT_READ | PROT_WRITE);
                    atomic_store(&r->gen[k], GEN_UNPROT); atomic_store(&r->state[k], w ? PG_NONE : PG_PROT); nstuck += !w;
                }
                atomic_fetch_add(&g_now, 1);
                if (!nfail++) { fa = ra; fn = rn; ferr = err; }
            }
            open = 0;
        }
        if (!took && i <= q && st == PG_BUSY && busy_wait(r, i)) i--;   // this page again
    }
    int red = nfail && !atomic_exchange(&r->red, 1); uintptr_t rb = r->base, re = r->end, rm = r->mem;
    pthread_mutex_unlock(&g_slot_mu);
    if (red) {
        long maps = -1, maxc = -1;
#if defined(__linux__)
        {   // the process's mappings and their limit: each protection splits a mapping, and past vm.max_map_count mprotect answers ENOMEM
            FILE *f = fopen("/proc/self/maps", "re"); if (f) { int c; maps = 0; while ((c = getc(f)) != EOF) maps += c == '\n'; fclose(f); }
            f = fopen("/proc/sys/vm/max_map_count", "re"); if (f) { if (fscanf(f, "%ld", &maxc) != 1) maxc = -1; fclose(f); }
        }
#endif
        LOG("[RED] dirty-page tracking: mprotect(read-only) of %#lx+%#zx failed (errno %d: %s; %d runs in this call, %llu mprotect failures so far) in pool %#lx (range %#lx-%#lx); "
            "process mappings %ld, vm.max_map_count %ld: those pages stay writable and their textures upload again at every check%s",
            (unsigned long)fa, fn, ferr, strerror(ferr > 0 ? ferr : 0), nfail, (unsigned long long)atomic_load(&g_mp_fail), (unsigned long)rm, (unsigned long)rb, (unsigned long)re, maps, maxc,
            nstuck ? "; some could not be made writable again and stay protected (their first write faults and unprotects them)" : "");
    }
}
// A swap of guest pages under the tracker (the Vulkan replay placing a pool whose textures it already tracks, vka_mem.c place): the swap reads the range's protections,
// copies the pages and puts the protections back on the new ones, so a page this module protected or unprotected meanwhile would come out with the wrong protection for
// its state (read-only and NONE: a writer spins forever; writable and PROT: its writes are missed). So the swap holds the tracker: every protected page of the range is
// released first, as a host write would (stamped: its textures upload again), and g_slot_mu stays held, so nvn_dirty_protect waits until the swap ends. With no page of
// the range protected, the fault and pre-write paths change nothing there. The holder must not wait for anything that waits on nvn_dirty_protect's callers
// Coarser blocks from now on (the Vulkan replay's memory maps budget, vka_mem.c maps_tick): a power of two of at least a page; the block size only grows. Blocks start at
// once whatever DM_DIRTY_BLOCK_AT says. A boundary of the coarser block is also one of every finer block, so no split made before lies where the new blocks would not
// have made one: from here on new splits land only on the coarse boundaries. Pages already protected stay as they are; the next protection or release of a block takes
// the whole coarse block. Returns the block size in force (0 = by the page: the tracker has not started)
size_t nvn_dirty_block_at_least(size_t bytes) {
    pthread_mutex_lock(&g_slot_mu);
    size_t cur = g_bmask ? (size_t)g_bmask + 1 : 0;
    if (g_pg && bytes > cur && bytes > g_pg && !(bytes & (bytes - 1))) {
        g_bwant = bytes - 1; atomic_store(&g_bmask, (uintptr_t)(bytes - 1)); cur = bytes;
        LOG("dirty-page tracking: in blocks of %zu KiB from now on (%llu regions protected so far)", bytes >> 10, (unsigned long long)g_ever);
    }
    pthread_mutex_unlock(&g_slot_mu);
    return cur;
}
size_t nvn_dirty_block_bytes(void) { uintptr_t m = atomic_load(&g_bmask); return m ? (size_t)m + 1 : 0; }
void nvn_dirty_hold(const void *addr, size_t len) { pthread_mutex_lock(&g_slot_mu); if (g_pg) prep_write((void *)addr, len); }
void nvn_dirty_unhold(void) { pthread_mutex_unlock(&g_slot_mu); }
void nvn_dirty_release_all(void) {
    pthread_mutex_lock(&g_slot_mu);
    int n = atomic_load(&g_nr);
    for (int i = 0; i < n; i++) {
        if (!live_at(i)) continue;
        range_t *r = rg(i);
        size_t np = (r->end - r->base) >> g_shift;
        if (np > 0) release_pages(r, 0, np - 1, NULL);
    }
    pthread_mutex_unlock(&g_slot_mu);
}
uint64_t nvn_dirty_now(void) { return atomic_load(&g_now); }
const void *nvn_dirty_span_born(const void *addr, size_t len, uint64_t *born_out) {
    if (born_out) *born_out = 0;
    if (!len) return NULL;
    range_t *r = find_span((uintptr_t)addr, len);
    if (!r || !atomic_load_explicit(&r->live, memory_order_acquire)) return NULL;
    uint64_t b = atomic_load_explicit(&r->born, memory_order_acquire);
    uintptr_t a = (uintptr_t)addr;
    if (!atomic_load_explicit(&r->live, memory_order_acquire) ||
        a < atomic_load_explicit(&r->base, memory_order_acquire) ||
        a + len > atomic_load_explicit(&r->end, memory_order_acquire)) return NULL;
    if (born_out) *born_out = b;
    return r;
}
int nvn_dirty_span_clean(const void *span, uint64_t expect_born, uint64_t stamp) {
    if (!span || !expect_born) return 0;
    const range_t *r = (const range_t *)span;
    if (!atomic_load_explicit(&r->live, memory_order_acquire)) return 0;
    uint64_t born = atomic_load_explicit(&r->born, memory_order_acquire);
    if (born != expect_born || stamp < born) return 0;
    uint64_t mg = atomic_load_explicit(&r->max_gen, memory_order_acquire);
    if (mg == GEN_UNPROT || mg > stamp) return 0;
    if (!atomic_load_explicit(&r->live, memory_order_acquire) ||
        atomic_load_explicit(&r->born, memory_order_acquire) != expect_born) return 0;
    return 1;
}
int nvn_dirty_since_span(const void *span, const void *addr, size_t len, uint64_t stamp) {
    if (!len) return 0;
    range_t *r = (range_t *)span; uintptr_t a0 = (uintptr_t)addr;   // the kept handle still holds the span (a slot reused by another pool over the same memory holds it too, and a stamp older than that pool's registration then counts as written: born): no scan
    if (!r || !atomic_load_explicit(&r->live, memory_order_acquire) || a0 < r->base || a0 + len > r->end) r = find_span(a0, len);
    if (!r) return 1;   // When untracked, conservatively treat as dirty: better to upload more than to show stale content
    if (stamp < atomic_load_explicit(&r->born, memory_order_relaxed)) return 1;   // checked before this pool was registered over the memory: what was written there in between left no generation (born)
    uint64_t mg = atomic_load_explicit(&r->max_gen, memory_order_acquire);
    if (mg != GEN_UNPROT && mg <= stamp) return 0;   // O(1) clean-range fast-skip: max_gen is raised before any gen[i] store and initialized to born
    uintptr_t a = (uintptr_t)addr, p = (a - r->base) >> g_shift, q = (a + len - 1 - r->base) >> g_shift;
    for (uintptr_t i = p; i <= q; i++) if (atomic_load(&r->gen[i]) > stamp) return 1;   // The generation of the last write before upload is <= the stamp; any later write must be > the stamp
    return 0;
}
// The written part of [addr, addr+len) since stamp, by pages: [*lo, *hi) as offsets from addr (clipped to the span). 0 = nothing written; untracked = all of it
int nvn_dirty_bounds_since(const void *span, const void *addr, size_t len, uint64_t stamp, size_t *lo, size_t *hi) {
    *lo = 0; *hi = len;
    if (!len) return 0;
    range_t *r = (range_t *)span; uintptr_t a = (uintptr_t)addr;
    if (!r || !atomic_load_explicit(&r->live, memory_order_acquire) || a < r->base || a + len > r->end) r = find_span(a, len);
    if (!r) return 1;
    if (stamp < atomic_load_explicit(&r->born, memory_order_relaxed)) return 1;   // all of it: checked before this pool was registered over the memory (born)
    uint64_t mg = atomic_load_explicit(&r->max_gen, memory_order_acquire);
    if (mg != GEN_UNPROT && mg <= stamp) return 0;
    uintptr_t p = (a - r->base) >> g_shift, q = (a + len - 1 - r->base) >> g_shift, f = UINTPTR_MAX, l = 0;
    for (uintptr_t i = p; i <= q; i++) if (atomic_load(&r->gen[i]) > stamp) { if (f == UINTPTR_MAX) f = i; l = i; }
    if (f == UINTPTR_MAX) return 0;
    uintptr_t b0 = r->base + (f << g_shift), b1 = r->base + ((l + 1) << g_shift);
    *lo = b0 > a ? b0 - a : 0; *hi = b1 - a < len ? b1 - a : len;
    return 1;
}
void nvn_dirty_debug(const void *span, const void *addr, size_t len, uint64_t stamp, char *out, size_t n) {   // diagnostics (DM_VK_NANSCAN): the kept range, the range now, page states and generations
    range_t *k = (range_t *)span, *r = find_span((uintptr_t)addr, len);
    int live = k && atomic_load(&k->live), np = 0, nn = 0, nb = 0, nl = 0; uint64_t mg = 0;
    if (r) { uintptr_t a = (uintptr_t)addr, p = (a - r->base) >> g_shift, q = (a + len - 1 - r->base) >> g_shift;
        for (uintptr_t i = p; i <= q; i++) { uint8_t st = atomic_load(&r->state[i]); np += st == PG_PROT; nn += st == PG_NONE; nb += st == PG_BUSY; uint64_t g = atomic_load(&r->gen[i]); if (g > mg) mg = g; nl++; } }
    int nu = 0; if (r) { uintptr_t a = (uintptr_t)addr, p = (a - r->base) >> g_shift, q = (a + len - 1 - r->base) >> g_shift; for (uintptr_t i = p; i <= q; i++) nu += atomic_load(&r->gen[i]) == GEN_UNPROT; }
    size_t o0 = (size_t)snprintf(out, n, "mprotect failures %llu (errno %d, last %#lx+%#zx prot %d); %d pages whose protection failed; ", (unsigned long long)atomic_load(&g_mp_fail), atomic_load(&g_mp_errno),
                                 (unsigned long)atomic_load(&g_mp_fail_a), (size_t)atomic_load(&g_mp_fail_n), atomic_load(&g_mp_fail_prot), nu);
    if (o0 >= n) return;
    out += o0; n -= o0;
    snprintf(out, n, "kept range %p (%s, %#lx-%#lx), range now %p (%#lx-%#lx, base mem %#lx); %d pages: %d protected, %d writable, %d busy; newest page generation %llu, stamp %llu, clock %llu",
             span, live ? "live" : "dead", k ? (unsigned long)k->base : 0ul, k ? (unsigned long)k->end : 0ul, (void *)r, r ? (unsigned long)r->base : 0ul, r ? (unsigned long)r->end : 0ul, r ? (unsigned long)r->mem : 0ul,
             nl, np, nn, nb, (unsigned long long)mg, (unsigned long long)stamp, (unsigned long long)atomic_load(&g_now));
}
int nvn_dirty_since(const void *addr, size_t len, uint64_t stamp) { return nvn_dirty_since_span(NULL, addr, len, stamp); }
void nvn_dirty_slot_stats(int *live, int *used_slots, uint64_t *adds_total) {
    int n = atomic_load(&g_nr), active = 0;
    for (int i = 0; i < n; i++) active += live_at(i) != 0;
    *live = active; *used_slots = n; *adds_total = atomic_load(&g_adds_total);
}
void nvn_dirty_stats(uint64_t *faults, uint64_t *preps) { *faults = atomic_load(&g_faults); *preps = atomic_load(&g_preps); }
void nvn_dirty_mp_fail(uint64_t *fails, int *err) { *fails = atomic_load(&g_mp_fail); *err = atomic_load(&g_mp_errno); }
void nvn_dirty_mp_stats(uint64_t *calls, uint64_t *pages, uint64_t *ns) {
    static plat_timebase_t tb; if (!tb.denom) plat_timebase(&tb);
    *calls = atomic_load(&g_mp_calls); *pages = atomic_load(&g_mp_pages); *ns = atomic_load(&g_mp_ticks) * tb.numer / tb.denom;
}
