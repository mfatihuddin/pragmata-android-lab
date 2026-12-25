// NVN memory pools as placed Vulkan memory (android/PORTING.md "NVN ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ Vulkan replay", Guest memory).
// Guest RAM stays anonymous memory, committed when touched. Only what the GPU can reach becomes Vulkan memory: when the GPU is first given an address in a memory pool (mtl_pool_need; see Pools
// below), its pages are swapped for one VkDeviceMemory of the guest type (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT | HOST_CACHED on the Adreno 840) mapped with VK_EXT_map_memory_placed at the pool's
// own address, with the bytes the pages held; finalizing the pool (mtl_pool_del) swaps anonymous memory back in, with the bytes and the protection. Driver memory is committed
// when it is allocated, so placing the whole 9 GiB heap of Donkey Kong Bananza (the earlier design: 1 GiB chunks of every opened region) made the low-memory killer end the game.
// Each placed range is a segment: one VkDeviceMemory, one VkBuffer over it, its device address. A pool is normally one segment; parts of a pool another pool's segment already covers
// are shared (counted), and a pool the driver cannot allocate in one piece is split at maxMemoryAllocationSize. Lookups (vka_addr, vka_addr_run) answer for one segment.
// The swap. A pool's pages may hold data (the game fills storage before it makes the pool) and other threads may touch them meanwhile, so neither copy may lose a write or show
// a reader zeros: placing, the range is made read-only, the new memory is mapped where the driver likes and filled from the range, unmapped, then mapped placed over the range in one
// mmap (readers see the old pages or the new ones, both with the bytes); giving back, the bytes go to fresh anonymous pages elsewhere (zero pages skipped, so they stay uncommitted)
// and those are moved over the range with mremap. A thread that writes during a swap faults, waits in the fault hook (or, for the host's own writes, in the pre-write hook) and retries
// Locks. g_pl (a mutex) is held by whoever changes the segment table: placing (mtl_pool_need, or mtl_pool_add under DM_VK_PLACE_LAZY=0), dropping references (mtl_pool_del, vka_mem_release); one placement at a time.
// g_rw (a reader-writer lock) guards the table against the lookups (vka_addr, vka_addr_run, vka_mem_chunks: the replay thread and the game's NVN calls); its write side is
// taken only for the table's own edits (an insert, a reference count, a removal), never across the work of a placement. A placement's Vulkan allocation, copy, placed map
// and prefault take about 0.7 ms a MiB on the Adreno 840, and they ran under the write lock: every lookup that missed its cache meanwhile waited (DKB's level load places
// pools of 100-500 MiB; the replay thread stood 300-500 ms in one submission, the game waited that long on its GPU fences with 3-4 ms of GPU work, and its render thread
// that long in its own NVN calls). A lookup misses no segment by this: a pool's range is not in the table until its placement ends, and no command can use the pool before
// mtl_pool_need returns. DM_VK_MEM_LOCK_WHOLE=1 holds the write lock across a placement as before (diagnostic A/B)
#if defined(__ANDROID__)
#include "vka.h"
#include "../nvn/nvn_mtl.h"
#include "../nvn/nvn_dirty.h"
#include "vka_place.h"
#include "vka_gmem.h"
#include "vka_lowram.h"
#include "../../host/dm.h"
#include <errno.h>
#include <stddef.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#ifndef MADV_COLD
#define MADV_COLD 20
#endif
#include <sys/syscall.h>
#include <stdarg.h>
#include <unistd.h>
#include <time.h>
#include <fcntl.h>
#include "vka_mapbudget.h"
#include "vka_rsslog.h"
#include "vka_fd_alias.h"
#include "vka_placefail.h"
#include "vka_fileback.h"
#include "vka_vpool.h"
#include "vka_gmem_direct.h"
#include "../../host/plat/plat_guestmap.h"
#ifndef DM_GAME_PLACE_COALESCE_PCT
#define DM_GAME_PLACE_COALESCE_PCT -1   // (the replay tools: no game profile)
#endif

__attribute__((weak)) int dm_codec_video_overlaps(uintptr_t lo, uintptr_t hi);
static void fb_placed(uintptr_t lo, uintptr_t hi);           // File-backed pools (below): a placement took [lo, hi) from the file
static void fb_gone(uintptr_t lo, uintptr_t hi, int back);   // a pool's range finalized (back 1: its pieces go back to anonymous memory) or released (0: dropped)
static int fb_unplace_want(uintptr_t lo, size_t n, uint32_t band, uint32_t avail_mib);
static int fb_unplace_prepare(uintptr_t lo, uintptr_t hi, uint64_t now, int64_t *out_off, int *out_fd);
static int fb_unplace_commit(uintptr_t lo, uintptr_t hi, uint64_t off, uint64_t nz_bytes, uint64_t now);
static void fb_unplace_abort(uint64_t off, size_t n, int count_fail);
static vka_gmem_direct_state g_direct;
static VkBuffer g_direct_buf;
static _Atomic int g_direct_ready;
static int direct_mirror_bind(uint64_t addr, uint64_t size, VkDeviceMemory mem, uint64_t mem_off, int is_vpool);
typedef struct { uintptr_t lo, hi; VkDeviceMemory mem; VkBuffer buf; VkDeviceSize boff; VkDeviceAddress bda; int refs, fd_alias; uint8_t cpu_mapped, discard_ok; } seg_t;
static void unplace(const seg_t *sp, int vu_ok, int pre_waited, uint64_t pre_fence, int allow_spill);
static seg_t *g_sg; static int g_nsg, g_sgcap;   // sorted by lo, disjoint
// Bumped (under g_rw for writing) whenever a segment comes or goes: the replay's per-thread lookup cache (vka_addr, vka_addr_run) holds while it stands
static _Atomic uint64_t g_sg_gen = 1;
uint64_t vka_mem_gen(void) { return atomic_load_explicit(&g_sg_gen, memory_order_acquire); }   // (vka_draw.c gmem_map: the table is kept while it stands)
static pthread_rwlock_t g_rw = PTHREAD_RWLOCK_INITIALIZER;
static pthread_mutex_t g_pl = PTHREAD_MUTEX_INITIALIZER;   // table changes and placements, one at a time (see Locks above)
static int lock_whole(void) { static int v = -1; if (v < 0) { v = VKA_ENV("DM_VK_MEM_LOCK_WHOLE", 0) != 0; if (v) VLOG("DM_VK_MEM_LOCK_WHOLE=1: placements hold the segment table's write lock (lookups wait for them)"); } return v; }
// Attribution ([longframe], vka_perf.c): time in placements and give-backs (any thread), and lookups that waited for the table's lock (the replay thread's and the others')
static _Atomic uint64_t g_place_ns, g_place_bytes, g_place_n, g_give_ns, g_lkw_rec_ns, g_lkw_oth_ns;
void vka_mem_waits(uint64_t *place_ns, uint64_t *place_bytes, uint64_t *place_n, uint64_t *give_ns, uint64_t *wait_rec_ns, uint64_t *wait_other_ns) {
    *place_ns = atomic_load(&g_place_ns); *place_bytes = atomic_load(&g_place_bytes); *place_n = atomic_load(&g_place_n); *give_ns = atomic_load(&g_give_ns);
    *wait_rec_ns = atomic_load(&g_lkw_rec_ns); *wait_other_ns = atomic_load(&g_lkw_oth_ns);
}
static uint64_t g_placed_bytes, g_placed_peak, g_placed_logged;
static vkplace g_pfail;   // placements made and failed (vka_placefail.h; under g_pl: place() runs with it held)
static _Atomic int g_maps_n = -1, g_maps_max;   // the process's memory maps at the last count (maps_tick, below) and vm.max_map_count

static int placed_on(void) { static int v = -1; if (v < 0) { const char *e = getenv("DM_VK_PLACED"); v = !(e && !strcmp(e, "0")); if (!v) VLOG("DM_VK_PLACED=0: memory pools stay anonymous memory (the GPU sees none)"); } return v; }
static uintptr_t pg_align(void) { return V.placed_align > 4096 ? (uintptr_t)V.placed_align : 4096; }

static int sg_find(uintptr_t a) {   // the last segment with lo <= a, or -1; caller holds g_rw
    int lo = 0, hi = g_nsg - 1, hit = -1;
    while (lo <= hi) { int m = (lo + hi) / 2; if (g_sg[m].lo <= a) { hit = m; lo = m + 1; } else hi = m - 1; }
    return hit;
}
static int sg_reserve(int extra) {   // caller holds g_rw for writing; 1 = capacity available
    if (extra <= 0 || g_nsg + extra <= g_sgcap) return 1;
    int nc = g_sgcap ? g_sgcap : 64;
    while (nc < g_nsg + extra) nc *= 2;
    seg_t *ns = realloc(g_sg, (size_t)nc * sizeof *g_sg);
    if (!ns) return 0;
    g_sg = ns; g_sgcap = nc; return 1;
}
static void sg_insert(const seg_t *s) {   // caller holds g_rw for writing
    atomic_fetch_add(&g_sg_gen, 1);
    if (g_nsg == g_sgcap) { g_sgcap = g_sgcap ? g_sgcap * 2 : 64; g_sg = realloc(g_sg, (size_t)g_sgcap * sizeof *g_sg); }
    int i = sg_find(s->lo) + 1; memmove(&g_sg[i + 1], &g_sg[i], (size_t)(g_nsg - i) * sizeof *g_sg); g_sg[i] = *s; g_nsg++;
}

// ---------- Swaps and the threads that meet them ----------
// The range being swapped (lo < hi while one runs) and the last few finished ones with their end times. Read in the fault handler: atomics, clock_gettime and sched_yield only.
// A fault taken during a swap can reach the hook just after the swap ended; a fault in a range that finished less than RECENT_NS ago is retried. The cost of a wrong claim
// (a page another hook owns, a real bad access) is at most RECENT_NS of retrying before that hook or the crash report sees it
enum { NRECENT = 8 };
static const uint64_t RECENT_NS = 50000000ull;
static _Atomic uintptr_t g_sw_lo, g_sw_hi;
static struct { _Atomic uintptr_t lo, hi; _Atomic uint64_t end; } g_recent[NRECENT];
static _Atomic unsigned g_nrecent;
static pthread_mutex_t g_swmu = PTHREAD_MUTEX_INITIALIZER;   // one swap at a time
static uint64_t mono_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }
static int in_swap(uintptr_t a, uintptr_t b) { uintptr_t lo = atomic_load(&g_sw_lo), hi = atomic_load(&g_sw_hi); return lo < hi && a < hi && b > lo; }
// A read fault on the cooperating copy thread cannot wait for its own completion.
static _Atomic long g_flow_tid;
static _Atomic long g_sw_owner;   // the thread that runs the swap (gettid), 0 when none
// A fault the swap's own thread takes in its range is not a writer to hold back: nothing would end the swap, and the thread (with g_pl, the dirty tracker's hold and the swap's
// lock) would spin here for ever while every other thread that needs them stops too. It goes to the next hook and, unhandled, is a crash with a backtrace
static int swap_fault(void *addr, int is_write, void *uc) {
    (void)is_write; (void)uc; uintptr_t a = (uintptr_t)addr;
    if (in_swap(a, a + 1)) { long tid = (long)gettid(); if (atomic_load(&g_sw_owner) == tid || atomic_load(&g_flow_tid) == tid) return 0; while (in_swap(a, a + 1)) sched_yield(); return 1; }
    uint64_t t = mono_ns();
    for (int i = 0; i < NRECENT; i++) { uint64_t e = atomic_load(&g_recent[i].end); if (e && t - e < RECENT_NS && a >= atomic_load(&g_recent[i].lo) && a < atomic_load(&g_recent[i].hi)) return 1; }
    return 0;
}
static void swap_prep(void *addr, size_t len) { uintptr_t a = (uintptr_t)addr; if (atomic_load(&g_sw_owner) == (long)gettid()) return; while (len && in_swap(a, a + len)) sched_yield(); }
static uint64_t g_sw_reads;   // g_snap_reads at the swap's start (under g_swmu)
static void swap_nomark_begin(void);
// The swap's hooks go in before nvn_dirty's (hooks run in the order they were registered): mtl_pool_add registers them, and hle_nvn.c tracks a pool only after mtl_pool_add.
// A pool is no longer placed at mtl_pool_add (DM_VK_PLACE_LAZY), so the first swap can come long after the tracker's hooks
// The last swaps for the crash report (fault_explain): range, end time and the function that ran it (under g_swmu; read without a lock by the crash report only)
enum { NHIST = 64 };
static struct { uintptr_t lo, hi; uint64_t end; void *by; } g_swhist[NHIST]; static unsigned g_nswhist; static void *g_sw_by;
static void fault_explain(void *addr);
static void swap_hooks_once(void) { dm_fault_hook_register(swap_fault); dm_guest_write_prep_register(swap_prep); dm_fault_explain_register(fault_explain); }
static void swap_hooks(void) { static pthread_once_t o = PTHREAD_ONCE_INIT; pthread_once(&o, swap_hooks_once); }   // (every caller returns after they are in)
static __attribute__((noinline)) void swap_begin(uintptr_t lo, uintptr_t hi) {
    swap_hooks();
    pthread_mutex_lock(&g_swmu); atomic_store(&g_sw_hi, 0); atomic_store(&g_sw_lo, lo); atomic_store(&g_sw_owner, (long)gettid()); atomic_store(&g_sw_hi, hi);
    g_sw_by = __builtin_return_address(0);
    swap_nomark_begin();
}
static void swap_nomark_end(uintptr_t lo, uintptr_t hi, int exact);
static void swap_end_ok(int exact) { swap_nomark_end(atomic_load(&g_sw_lo), atomic_load(&g_sw_hi), exact); }
static void swap_end(void) {
    unsigned k = atomic_fetch_add(&g_nrecent, 1) % NRECENT;
    atomic_store(&g_recent[k].end, 0); atomic_store(&g_recent[k].lo, atomic_load(&g_sw_lo)); atomic_store(&g_recent[k].hi, atomic_load(&g_sw_hi)); atomic_store(&g_recent[k].end, mono_ns());
    { unsigned h = g_nswhist++ % NHIST; g_swhist[h].lo = atomic_load(&g_sw_lo); g_swhist[h].hi = atomic_load(&g_sw_hi); g_swhist[h].end = mono_ns(); g_swhist[h].by = g_sw_by; }
    atomic_store(&g_sw_hi, 0); atomic_store(&g_sw_lo, 0); atomic_store(&g_sw_owner, 0);
    pthread_mutex_unlock(&g_swmu);
}
// For the crash report: the placed segment holding the address, and the recorded swaps over it (newest first), each with the function that ran it as an offset in this
// library (llvm-addr2line on libnxhost_<title ID>.so names it). Read without locks: the process is ending
#include <dlfcn.h>
static void fault_explain(void *addr) {
    uintptr_t a = (uintptr_t)addr; int k = sg_find(a);
    if (k >= 0 && a < g_sg[k].hi) fprintf(stderr, "[dm] fault placed: segment %#lx-%#lx (%.1f MiB), %d references%s; %d segments\n", (unsigned long)g_sg[k].lo, (unsigned long)g_sg[k].hi,
                                          (g_sg[k].hi - g_sg[k].lo) / 1048576.0, g_sg[k].refs, g_sg[k].fd_alias ? ", exported alias" : "", g_nsg);
    else fprintf(stderr, "[dm] fault placed: in no placed segment (%d segments)\n", g_nsg);
    uint64_t now = mono_ns(); unsigned n = g_nswhist, shown = 0;
    for (unsigned i = 0; i < NHIST && i < n; i++) {
        unsigned h = (n - 1 - i) % NHIST;
        if (a < g_swhist[h].lo || a >= g_swhist[h].hi) continue;
        Dl_info di; uintptr_t off = 0; if (g_swhist[h].by && dladdr(g_swhist[h].by, &di) && di.dli_fbase) off = (uintptr_t)g_swhist[h].by - (uintptr_t)di.dli_fbase;
        fprintf(stderr, "[dm] fault placed: swap %u of the last %u over it: %#lx-%#lx, %.1f s ago, run from libnxhost+%#lx\n", i + 1, n < NHIST ? n : NHIST,
                (unsigned long)g_swhist[h].lo, (unsigned long)g_swhist[h].hi, (now - g_swhist[h].end) / 1e9, (unsigned long)off);
        if (++shown >= 6) break;
    }
    if (!shown) fprintf(stderr, "[dm] fault placed: none of the last %u swaps (of %u) covered it\n", n < NHIST ? n : NHIST, n);
}

// The protection of [lo, hi) page by page as /proc/self/maps has it: runs of one protection, -1 for unmapped. 0 = could not read it.
// The text is generated from the first mapping on, and the process has thousands (the dirty tracker's write protections split the pools' mappings): one read took
// 1-5 ms, which was 75 % of all placement time on the phone (2026-11-03, `placed memory: 2048 placements: ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¦ protections read 7525 ms (5691 lines ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¦ a read)`), and the
// game's loading threads place hundreds of small pools in one go (231 pools of 7.9 MB took 1,281 ms on DKB's StageScene threads while its main thread waited: a 1.7 s
// frame). The kernel's PROCMAP_QUERY ioctl would answer per address, but SELinux refuses it to apps (EACCES).
// So the text is read once into a snapshot of the guest address space's runs, and a read answers from it while no protection in its range changed since. Changes are
// seen where they are made: this library's mmap, munmap, mprotect and mremap (defined below over the system calls, so every caller in the host binds to them) mark the
// 256 KiB blocks (PBLK_SHIFT) they touch with a new generation after the call. A range any of whose blocks changed after the snapshot began is read again (the whole text,
// once). Nothing else maps into the guest block (it is one reservation the kernel never places other mappings in). A swap (place / unplace) is the one exception: its calls
// and the Vulkan driver's placed map (made and taken down by the driver's own mmap, which this library does not see) leave the range with the protections it had, so the swap
// makes them through sw_* (the system calls, unmarked) and marks its range at its end only when the end state may differ from what a snapshot holds (swap_end_ok).
// Hits (answers from a snapshot that was not read again for them) are checked against the text: the first 16, then every 64th; a difference turns the snapshot off for
// the run ([RED], with the range and the first run that differs). DM_VK_MAPS_CACHE=0: the text each time
typedef struct { uintptr_t lo, hi; int prot; } prun;
enum { MAXRUN = 64, MAXRUN_ = MAXRUN, PBLK_SHIFT = 18 };
static _Atomic uint64_t g_pgen = 1;
static _Atomic uint64_t g_struct_gen = 1;   // bumped on structural guest-block changes (mmap/munmap/mremap/failed mprotect/swap fallback)
static _Atomic(_Atomic uint64_t *) g_pblk; static uintptr_t g_pg_lo, g_pg_hi, g_mp_pg;   // the guest block's generation per 256 KiB block (allocated at the first read)
// Lock-free async-signal-safe mprotect delta ring so nvn_dirty_remove_range/on_fault
// update the snapshot in place instead of forcing repeated full /proc/self/maps reads.
enum { MP_RING = 8192, MP_RING_MASK = MP_RING - 1 };
typedef struct {
    _Atomic uint64_t seq;   // odd = writing (ticket*2+1), even = published (ticket*2+2)
    _Atomic uintptr_t lo, hi;
    _Atomic int prot;
    _Atomic uint8_t conc;   // nonzero if another guest mprotect was in flight concurrently
} mp_delta_t;
static mp_delta_t g_mp_ring[MP_RING];
static _Atomic uint64_t g_mp_head;
static _Atomic uint64_t g_mp_inflight;
static _Atomic uint64_t g_mp_enter;
// Snapshot reads begun and ended (+1 each: odd while one runs)
static _Atomic uint64_t g_snap_reads;
static void prot_mark_kind(uintptr_t a, size_t n, int structural) {   // async-signal-safe (the dirty tracker unprotects in its fault handler): atomics only
    _Atomic uint64_t *b = atomic_load_explicit(&g_pblk, memory_order_acquire);
    if (!b || !n) return;
    uintptr_t a_end = a + n;
    if (a_end < a) a_end = UINTPTR_MAX;
    uintptr_t lo = a > g_pg_lo ? a : g_pg_lo, hi = a_end < g_pg_hi ? a_end : g_pg_hi;
    if (lo >= hi) return;
    if (structural) atomic_fetch_add_explicit(&g_struct_gen, 1, memory_order_acq_rel);
    uint64_t g = atomic_fetch_add_explicit(&g_pgen, 1, memory_order_acq_rel) + 1;
    for (uintptr_t x = lo; x < hi; x = ((x >> PBLK_SHIFT) + 1) << PBLK_SHIFT) {   // the block's generation only rises: a thread that took an older one and stores late must not hide a newer change
        _Atomic uint64_t *e = &b[(x - g_pg_lo) >> PBLK_SHIFT]; uint64_t o = atomic_load_explicit(e, memory_order_relaxed);
        while (o < g && !atomic_compare_exchange_weak_explicit(e, &o, g, memory_order_release, memory_order_relaxed)) {}
    }
}
static void prot_mark(uintptr_t a, size_t n) { prot_mark_kind(a, n, 1); }
// The swap's own memory calls (under g_swmu): the system calls without the mark. A failed one (a protection not put back, a range not mapped) sets g_sw_fail, and the swap
// marks its range at its end
static int g_sw_fail;
static long sw_mprotect(uintptr_t a, size_t n, int prot) { long r = syscall(__NR_mprotect, a, n, prot); if (r) g_sw_fail = 1; return r; }
// Anonymous pages over [a, a + n) of the guest block with the block's flags and name (plat_guestmap.h): they merge with their neighbours. Without MAP_NORESERVE the map had
// VM_ACCOUNT and no VM_NORESERVE, so every give-back left a mapping of its own for the process's life
static void *sw_mmap_fixed(uintptr_t a, size_t n) { long r = syscall(__NR_mmap, a, n, PROT_READ | PROT_WRITE, PLAT_GUEST_MAP | MAP_FIXED, -1, 0); if (r == -1 || r != (long)a) { g_sw_fail = 1; return MAP_FAILED; } plat_mem_name_guest((void *)r, n); return (void *)r; }
static int prot_runs_text(uintptr_t lo, uintptr_t hi, prun *out, int max);
#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif
// Before a swap maps its range again where the driver may have taken it down (unplace; place after a failed placed map): the range is reserved with MAP_FIXED_NOREPLACE,
// which the caller's fixed map then replaces. A free range takes the reservation. An occupied one (EEXIST):
// - freed = the Vulkan memory was freed (unplace): only the driver's reservation may be there, all of the range and PROT_NONE (a driver that keeps the range after an unmap
//   with VK_MEMORY_UNMAP_RESERVE_BIT_EXT). Anything else (a mapping with access, a part unmapped: another thread's mmap(NULL), the driver's or libc's, which this library
//   does not see, given all or part of the hole) is [RED]. The text read costs 1-5 ms, under g_swmu, and a driver that keeps its reservations (Turnip) answers EEXIST
//   on every give-back (some 200 pools at a level's end: up to a second). So the driver is learned (g_resv): when the first RESV_LEARN freed give-backs all find the
//   whole range PROT_NONE, the driver keeps its reservations, no hole can open, and the rest of the run takes the msync shortcut below; a probe that finds the range
//   free (the driver took it down: the Adreno driver), or a [RED] after a free while learning, keeps the text check for the run. Decided once, logged with the reservation's line of the text. The check does not
//   look at the line's name (whether Turnip's reservation is unnamed is not known here; the logged line shows it), so another PROT_NONE mapping filling the whole hole
//   (a scudo or ART reservation) would pass
// - not freed (place's failure path, the remap experiment): the range may still hold the old pages or the driver's map; all of it mapped (msync answers ENOMEM for any
//   unmapped page) is taken as that, a part unmapped is [RED].
// The fixed map then replaces what is there (the guest's range), but not silently. (The window itself stays open, see unplace)
static int maps_line(FILE *f, char *ln, int n, int *err);
static void maps_line_of(uintptr_t a, char *out, int n) {   // the line of the text that holds a, or ""
    out[0] = 0; FILE *f = fopen("/proc/self/maps", "re"); if (!f) return;
    char ln[512]; int err = 0;
    while (maps_line(f, ln, sizeof ln, &err)) { unsigned long x, y; if (sscanf(ln, "%lx-%lx", &x, &y) == 2 && a >= x && a < y) { snprintf(out, (size_t)n, "%s", ln); break; } }
    fclose(f); char *nl = strchr(out, '\n'); if (nl) *nl = 0;
}
enum { RESV_LEARN = 4 };
static int g_resv = -1, g_resv_n;   // the driver after a free: -1 not known yet, 0 takes the range down, 1 keeps its reservation (under g_swmu)
static void sw_hole_check(uintptr_t lo, size_t n, int freed, const char *what) {
    const int freed_in = freed;   // the caller's: the Vulkan memory was freed (freed is cleared below once the driver is known to keep its reservations)
    long r = syscall(__NR_mmap, lo, n, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0);
    if (r == (long)lo) {
        if (freed && g_resv < 0) { g_resv = 0; VLOG("placed memory: the driver's vkFreeMemory takes a pool's range down: each give-back checks the range against the text when it finds it occupied"); }
        return;
    }
    if (r != -1) { syscall(__NR_munmap, r, n); return; }   // a kernel before 4.17 took the flag as a hint
    if (freed && g_resv == 1) freed = 0;   // the driver keeps its reservations: no hole after a free
    if (errno != EEXIST || (!freed && !msync((void *)lo, n, MS_ASYNC))) return;
    prun pr[MAXRUN]; int k = prot_runs_text(lo, lo + n, pr, MAXRUN), i = 0;
    while (i < k && pr[i].prot == (freed ? PROT_NONE : pr[i].prot) && pr[i].prot >= 0) i++;   // the first piece that is not the expected mapping
    if (k && i == k) {
        if (freed && g_resv < 0 && k == 1 && ++g_resv_n >= RESV_LEARN) {
            char ln[512]; maps_line_of(lo, ln, sizeof ln); g_resv = 1;
            VLOG("placed memory: the driver keeps a pool's range reserved after vkFreeMemory (%d give-backs; its line: %s): no hole can open, the range is no longer checked against the text", RESV_LEARN, ln);
        }
        return;
    }
    g_sw_fail = 1;
    // An intruder after a free, seen while still learning the driver: the run keeps the text check (a later run of whole-range reservations must not turn it off).
    // Only a give-back after vkFreeMemory whose text read gave the range's pieces (k > 0) counts: the not-freed paths (place's failure path, a give-back whose wait
    // failed, DM_VK_UNPLACE_REMAP) and a failed text read say nothing about what the driver leaves after a free
    if (freed_in && k > 0 && g_resv < 0) {
        g_resv = 0; VLOG("placed memory: another mapping was found in a pool's range after vkFreeMemory while learning the driver: each give-back keeps checking the range against the text");
    }
    static _Atomic int nr; if (atomic_fetch_add(&nr, 1) < 8)
        VRED("%s %#lx+%#zx: the range is not as the driver left it (another mapping took all or part of it while it was not mapped; first odd piece %#lx-%#lx prot %d, %d pieces): the guest's pages replace it",
             what, (unsigned long)lo, n, i < k ? (unsigned long)pr[i].lo : 0ul, i < k ? (unsigned long)pr[i].hi : 0ul, i < k ? pr[i].prot : -2, k);
}
static void swap_nomark_begin(void) { g_sw_reads = atomic_load(&g_snap_reads); g_sw_fail = 0; }
// exact = the swap knows the range's protections and put them all back. Marked otherwise, when a call failed, or when a snapshot read ran during any part of the swap
// (it may hold the swap's passing read-only state): one began or ended meanwhile (the count moved), or one runs now (odd: it began before the swap and is still reading)
static void swap_nomark_end(uintptr_t lo, uintptr_t hi, int exact) {
    uint64_t r = atomic_load(&g_snap_reads);
    if (!exact || g_sw_fail || r != g_sw_reads || (r & 1)) prot_mark(lo, hi - lo);
}
// The memory calls of this library: the system call, then the mark (after it, so a snapshot read meanwhile is older than the mark)
// (A failed MAP_FIXED mmap or MREMAP_FIXED mremap may have unmapped its target already: marked too)
void *mmap(void *a, size_t n, int prot, int fl, int fd, off_t off) {
    long r = syscall(__NR_mmap, a, n, prot, fl, fd, off);
    if (r == -1) { if (fl & MAP_FIXED) prot_mark((uintptr_t)a, n); return MAP_FAILED; }
    prot_mark((uintptr_t)r, n); return (void *)r;
}
void *mmap64(void *a, size_t n, int prot, int fl, int fd, off64_t off) { return mmap(a, n, prot, fl, fd, (off_t)off); }
int munmap(void *a, size_t n) { long r = syscall(__NR_munmap, a, n); prot_mark((uintptr_t)a, n); return (int)r; }
int mprotect(void *a, size_t n, int prot) {
    uintptr_t ua = (uintptr_t)a;
    int in_guest = n && atomic_load_explicit(&g_pblk, memory_order_acquire) != NULL &&
                   ua + n > ua && ua < g_pg_hi && ua + n > g_pg_lo;
    uint64_t enter_seq = in_guest ? atomic_fetch_add_explicit(&g_mp_enter, 1, memory_order_acq_rel) + 1 : 0;
    uint64_t prev_infl = in_guest ? atomic_fetch_add_explicit(&g_mp_inflight, 1, memory_order_acq_rel) : 0;
    long r = syscall(__NR_mprotect, a, n, prot);
    if (in_guest) {
        if (r == 0) {
            uintptr_t pg = g_mp_pg;
            uintptr_t lo = ua & ~(pg - 1);
            uintptr_t hi = (ua + n + pg - 1) & ~(pg - 1);
            if (lo < g_pg_lo) lo = g_pg_lo;
            if (hi < ua || hi > g_pg_hi) hi = g_pg_hi;
            if (lo < hi) {
                uint64_t ticket = atomic_fetch_add_explicit(&g_mp_head, 1, memory_order_acq_rel);
                uint8_t conc = (prev_infl > 0 || atomic_load_explicit(&g_mp_enter, memory_order_acquire) != enter_seq) ? 1 : 0;
                mp_delta_t *e = &g_mp_ring[ticket & MP_RING_MASK];
                atomic_store_explicit(&e->seq, ticket * 2 + 1, memory_order_release);
                atomic_store_explicit(&e->lo, lo, memory_order_relaxed);
                atomic_store_explicit(&e->hi, hi, memory_order_relaxed);
                atomic_store_explicit(&e->prot, prot & (PROT_READ | PROT_WRITE | PROT_EXEC), memory_order_relaxed);
                atomic_store_explicit(&e->conc, conc, memory_order_relaxed);
                atomic_store_explicit(&e->seq, ticket * 2 + 2, memory_order_release);
                prot_mark_kind(lo, hi - lo, 0);
            }
        } else {
            prot_mark_kind(ua, n, 1);
        }
        atomic_fetch_sub_explicit(&g_mp_inflight, 1, memory_order_acq_rel);
    } else {
        prot_mark_kind(ua, n, 1);
    }
    return (int)r;
}
void *mremap(void *a, size_t n, size_t nn, int fl, ...) {
    void *to = NULL; if (fl & MREMAP_FIXED) { va_list ap; va_start(ap, fl); to = va_arg(ap, void *); va_end(ap); }
    long r = syscall(__NR_mremap, a, n, nn, fl, to); prot_mark((uintptr_t)a, n);
    if (r == -1) { if (to) prot_mark((uintptr_t)to, nn); return MAP_FAILED; }
    prot_mark((uintptr_t)r, nn); return (void *)r;
}
static int prot_runs_text(uintptr_t lo, uintptr_t hi, prun *out, int max);
static _Atomic uint64_t g_maps_lines;   // lines of /proc/self/maps read (placement phases, below)
static struct { prun *r; int n, cap; uint64_t gen, struct_gen, mp_tail; int ok, off, can_patch; } g_snap;   // under g_snapmu
static pthread_mutex_t g_snapmu = PTHREAD_MUTEX_INITIALIZER;
// One line of /proc/self/maps into ln (a line longer than ln: its start, the rest skipped); 0 at the end or on an error (*err)
static int maps_line(FILE *f, char *ln, int n, int *err) {
    if (!fgets(ln, n, f)) { *err = ferror(f) != 0; return 0; }
    if (!strchr(ln, '\n')) { int c; while ((c = getc(f)) != EOF && c != '\n') {} if (ferror(f)) { *err = 1; return 0; } }
    return 1;
}
// Android /proc/self/maps normally starts with two lowercase hex addresses
// and four permission characters. Avoid a formatted scan per VMA while
// holding g_snapmu. Keep prot_runs_text's independent sscanf verification.
static inline int snap_hex(const char **cursor, char sep, unsigned long *value) {
    const char *p = *cursor;
    unsigned long v = 0;
    while (*p != sep) {
        unsigned d = (unsigned char)*p - (unsigned)'0';
        if (d > 9) {
            d = (unsigned char)*p - (unsigned)'a';
            if (d > 5) return 0;
            d += 10;
        }
        if ((size_t)(p - *cursor) >= 2 * sizeof v) return 0;
        v = (v << 4) | d;
        ++p;
    }
    if (p == *cursor) return 0;
    *cursor = p + 1;
    *value = v;
    return 1;
}
static inline int snap_fields(const char *line, unsigned long *lo, unsigned long *hi, int *prot) {
    const char *p = line;
    char pm[8] = {0};
    if (!snap_hex(&p, '-', lo) || !snap_hex(&p, ' ', hi) ||
        (p[0] != 'r' && p[0] != '-') || (p[1] != 'w' && p[1] != '-') ||
        (p[2] != 'x' && p[2] != '-') || (p[3] != 's' && p[3] != 'p') || p[4] != ' ') {
        if (sscanf(line, "%lx-%lx %7s", lo, hi, pm) != 3) return 0;
        p = pm;
    }
    *prot = (p[0] == 'r' ? PROT_READ : 0) | (p[1] == 'w' ? PROT_WRITE : 0) | (p[2] == 'x' ? PROT_EXEC : 0);
    return 1;
}
static int snap_read(void) {   // the guest block's runs from the text; caller holds g_snapmu. 0 = no snapshot (none is used until a read succeeds)
    g_snap.ok = 0;
    if (!atomic_load(&g_pblk)) {
        uint8_t *gb; size_t gs; void svc_guest_range(uint8_t **base, size_t *size); svc_guest_range(&gb, &gs);
        if (!gb || !gs) return 0;
        g_mp_pg = (uintptr_t)getpagesize();
        g_pg_lo = (uintptr_t)gb & ~(((uintptr_t)1 << PBLK_SHIFT) - 1); g_pg_hi = (uintptr_t)gb + gs;
        _Atomic uint64_t *b = calloc(((g_pg_hi - g_pg_lo) >> PBLK_SHIFT) + 1, sizeof *b); if (!b) return 0;
        atomic_store_explicit(&g_pblk, b, memory_order_release);
    }
    atomic_fetch_add(&g_snap_reads, 1);
    uint64_t infl0 = atomic_load_explicit(&g_mp_inflight, memory_order_acquire);
    uint64_t enter0 = atomic_load_explicit(&g_mp_enter, memory_order_acquire);
    uint64_t s0 = atomic_load_explicit(&g_struct_gen, memory_order_acquire);
    uint64_t g0 = atomic_load_explicit(&g_pgen, memory_order_acquire);
    uint64_t mp0 = atomic_load_explicit(&g_mp_head, memory_order_acquire);
    uint64_t infl1 = atomic_load_explicit(&g_mp_inflight, memory_order_acquire);
    uint64_t enter1 = atomic_load_explicit(&g_mp_enter, memory_order_acquire);
    FILE *f = fopen("/proc/self/maps", "re"); if (!f) { atomic_fetch_add(&g_snap_reads, 1); return 0; }
    static char snap_io[65536];
    setvbuf(f, snap_io, _IOFBF, sizeof snap_io);   // Bionic BUFSIZ is 1 KiB; avoid ~1500 seq_read syscalls under g_snapmu
    char ln[512]; int err = 0, ok = 1; g_snap.n = 0;
    while (maps_line(f, ln, sizeof ln, &err)) {
        unsigned long a, b; int p;
        if (!snap_fields(ln, &a, &b, &p) || b <= g_pg_lo) continue;
        if (a >= g_pg_hi) break;
        if (g_snap.n && g_snap.r[g_snap.n - 1].prot == p && g_snap.r[g_snap.n - 1].hi == a) { g_snap.r[g_snap.n - 1].hi = b; continue; }
        if (g_snap.n == g_snap.cap) { int nc = g_snap.cap ? 2 * g_snap.cap : 4096; prun *nr = realloc(g_snap.r, (size_t)nc * sizeof *nr); if (!nr) { ok = 0; break; } g_snap.r = nr; g_snap.cap = nc; }
        g_snap.r[g_snap.n++] = (prun){a, b, p};
    }
    fclose(f);
    atomic_fetch_add(&g_snap_reads, 1);
    if (!ok || err) { g_snap.n = 0; return 0; }   // a truncated snapshot would answer "unmapped" for the rest (and the copy would zero those bytes)
    // A mark of generation g <= g0 took its number before g0 was loaded, after its call (prot_mark runs after the system call; the fetch_add and this acquire load are
    // ordered on g_pgen), so the text read after the load already shows that change: only marks above g0 make the snapshot stale. (With g0 itself the bound, the mark
    // that took g0 made every snapshot read right after it stale: a second read for nothing.)
    g_snap.gen = g0 + 1; g_snap.struct_gen = s0; g_snap.mp_tail = mp0; g_snap.can_patch = (infl0 == 0 && infl1 == 0 && enter0 == enter1); g_snap.ok = 1;
    return 1;
}
// Apply one successful guest-block mprotect([lo, hi), prot) to g_snap.r[] under g_snapmu.
// Returns 0 on unexpected hole or OOM so caller falls back to full snap_read().
static int snap_apply_one(uintptr_t lo, uintptr_t hi, int prot) {
    if (lo >= hi) return 1;
    int a = 0, z = g_snap.n;
    while (a < z) { int m = (a + z) / 2; if (g_snap.r[m].hi <= lo) a = m + 1; else z = m; }
    if (a >= g_snap.n || g_snap.r[a].lo > lo) return 0;
    int i0 = a, i1 = a;
    while (g_snap.r[i1].hi < hi) {
        if (i1 + 1 >= g_snap.n || g_snap.r[i1 + 1].lo != g_snap.r[i1].hi) return 0;
        i1++;
    }
    if (i0 == i1 && g_snap.r[i0].prot == prot) return 1;   // already matches (e.g. idempotent replay)
    prun rep[3]; int nrep = 0;
    if (g_snap.r[i0].lo < lo) rep[nrep++] = (prun){g_snap.r[i0].lo, lo, g_snap.r[i0].prot};
    if (nrep && rep[nrep - 1].prot == prot) rep[nrep - 1].hi = hi;
    else rep[nrep++] = (prun){lo, hi, prot};
    if (g_snap.r[i1].hi > hi) {
        if (rep[nrep - 1].prot == g_snap.r[i1].prot) rep[nrep - 1].hi = g_snap.r[i1].hi;
        else rep[nrep++] = (prun){hi, g_snap.r[i1].hi, g_snap.r[i1].prot};
    }
    if (i0 > 0 && g_snap.r[i0 - 1].hi == rep[0].lo && g_snap.r[i0 - 1].prot == rep[0].prot) {
        rep[0].lo = g_snap.r[i0 - 1].lo;
        i0--;
    }
    if (i1 + 1 < g_snap.n && rep[nrep - 1].hi == g_snap.r[i1 + 1].lo && rep[nrep - 1].prot == g_snap.r[i1 + 1].prot) {
        rep[nrep - 1].hi = g_snap.r[i1 + 1].hi;
        i1++;
    }
    int old_cnt = i1 - i0 + 1;
    int new_n = g_snap.n - old_cnt + nrep;
    if (new_n > g_snap.cap) {
        int nc = g_snap.cap ? g_snap.cap : 4096;
        while (nc < new_n) nc *= 2;
        prun *nr = realloc(g_snap.r, (size_t)nc * sizeof *nr);
        if (!nr) return 0;
        g_snap.r = nr; g_snap.cap = nc;
    }
    int tail = g_snap.n - (i1 + 1);
    if (tail > 0 && nrep != old_cnt) memmove(&g_snap.r[i0 + nrep], &g_snap.r[i1 + 1], (size_t)tail * sizeof *g_snap.r);
    memcpy(&g_snap.r[i0], rep, (size_t)nrep * sizeof *g_snap.r);
    g_snap.n = new_n;
    return 1;
}
// Replay pending mprotect deltas onto g_snap under g_snapmu. Returns 1 if snapshot is up to date, 0 to fall back to snap_read().
static uint64_t g_pf_ovf, g_pf_struct, g_pf_conc, g_pf_infl, g_pf_other;
static int snap_apply_ring(void) {
    if (!g_snap.ok) return 0;
    if (!g_snap.can_patch) { g_pf_infl++; return 0; }
    if (atomic_load_explicit(&g_struct_gen, memory_order_acquire) != g_snap.struct_gen) { g_pf_struct++; return 0; }
    uint64_t g_before = atomic_load_explicit(&g_pgen, memory_order_acquire);
    uint64_t cur_head = atomic_load_explicit(&g_mp_head, memory_order_acquire);
    if (cur_head < g_snap.mp_tail) { g_pf_other++; return 0; }
    uint64_t count = cur_head - g_snap.mp_tail;
    if (count > MP_RING) { g_pf_ovf++; return 0; }
    static struct { uintptr_t lo, hi; int prot; uint8_t conc; } batch[MP_RING];
    int nconc = 0;
    for (uint64_t k = 0; k < count; k++) {
        uint64_t t = g_snap.mp_tail + k;
        const mp_delta_t *e = &g_mp_ring[t & MP_RING_MASK];
        uint64_t seq = atomic_load_explicit(&e->seq, memory_order_acquire);
        for (int spin = 0; spin < 256 && seq == t * 2 + 1; spin++)
            seq = atomic_load_explicit(&e->seq, memory_order_acquire);
        if (seq != t * 2 + 2) { g_pf_ovf++; return 0; }
        uintptr_t lo = atomic_load_explicit(&e->lo, memory_order_relaxed);
        uintptr_t hi = atomic_load_explicit(&e->hi, memory_order_relaxed);
        int prot = atomic_load_explicit(&e->prot, memory_order_relaxed);
        uint8_t conc = atomic_load_explicit(&e->conc, memory_order_relaxed);
        atomic_thread_fence(memory_order_acquire);
        if (atomic_load_explicit(&e->seq, memory_order_acquire) != t * 2 + 2) { g_pf_ovf++; return 0; }
        batch[k].lo = lo; batch[k].hi = hi; batch[k].prot = prot; batch[k].conc = conc;
        if (conc) nconc++;
    }
    if (atomic_load_explicit(&g_struct_gen, memory_order_acquire) != g_snap.struct_gen) { g_pf_struct++; return 0; }
    if (nconc > 0) {
        if (nconc > 32 || atomic_load_explicit(&g_mp_inflight, memory_order_acquire) != 0 ||
            atomic_load_explicit(&g_mp_head, memory_order_acquire) != cur_head) { g_pf_conc++; return 0; }
        for (uint64_t i = 0; i < count; i++) {
            if (!batch[i].conc) continue;
            for (uint64_t j = 0; j < count; j++) {
                if (i != j && batch[i].lo < batch[j].hi && batch[j].lo < batch[i].hi) { g_pf_conc++; return 0; }
            }
        }
    }
    for (uint64_t k = 0; k < count; k++) {
        if (!snap_apply_one(batch[k].lo, batch[k].hi, batch[k].prot)) { g_snap.ok = 0; g_pf_other++; return 0; }
    }
    if (atomic_load_explicit(&g_struct_gen, memory_order_acquire) != g_snap.struct_gen) { g_snap.ok = 0; g_pf_struct++; return 0; }
    g_snap.mp_tail = cur_head;
    if (g_before + 1 > g_snap.gen) g_snap.gen = g_before + 1;
    return 1;
}
static int snap_valid(uintptr_t lo, uintptr_t hi) {   // no block of [lo, hi) changed since the snapshot began (marked g_snap.gen or later)
    _Atomic uint64_t *b = atomic_load_explicit(&g_pblk, memory_order_acquire);
    if (!g_snap.ok || !b || lo < g_pg_lo || hi > g_pg_hi) return 0;
    for (uintptr_t x = lo; x < hi; x = ((x >> PBLK_SHIFT) + 1) << PBLK_SHIFT) if (atomic_load_explicit(&b[(x - g_pg_lo) >> PBLK_SHIFT], memory_order_acquire) >= g_snap.gen) return 0;
    return 1;
}
static int snap_runs(uintptr_t lo, uintptr_t hi, prun *out, int max) {   // [lo, hi) from the snapshot; 0 = more than max runs
    int a = 0, z = g_snap.n;   // the first run ending after lo
    while (a < z) { int m = (a + z) / 2; if (g_snap.r[m].hi <= lo) a = m + 1; else z = m; }
    int n = 0; uintptr_t at = lo;
    for (int i = a; i < g_snap.n && at < hi; i++) {
        const prun *r = &g_snap.r[i]; if (r->lo >= hi) break;
        if (r->lo > at) { if (n == max) return 0; out[n++] = (prun){at, r->lo, -1}; at = r->lo; }
        uintptr_t e = r->hi < hi ? r->hi : hi;
        if (n && out[n - 1].prot == r->prot && out[n - 1].hi == at) out[n - 1].hi = e; else { if (n == max) return 0; out[n++] = (prun){at, e, r->prot}; }
        at = e;
    }
    if (at < hi) { if (n == max) return 0; out[n++] = (prun){at, hi, -1}; }
    return n;
}
static int prot_runs(uintptr_t lo, uintptr_t hi, prun *out, int max) {
    if (!VKA_ENV("DM_VK_MAPS_CACHE", 1)) return prot_runs_text(lo, hi, out, max);
    pthread_mutex_lock(&g_snapmu);
    static uint64_t nuse, nread, nhit, npatch; static int nfail;
    if (g_snap.off) { pthread_mutex_unlock(&g_snapmu); return prot_runs_text(lo, hi, out, max); }
    int hit = 1;
    if (!snap_valid(lo, hi)) {
        if (snap_apply_ring() && snap_valid(lo, hi)) {
            npatch++;
        } else {
            int rd = snap_read();
            if (rd) nfail = 0;
            else if (++nfail >= 8) { g_snap.off = 1; VRED("placed memory: the protections snapshot could not be read 8 times in a row: read from the text from now on"); }   // (else every answer reads the text twice)
            if (rd && !snap_valid(lo, hi) && snap_apply_ring()) npatch++;
            if (!rd || !snap_valid(lo, hi)) { pthread_mutex_unlock(&g_snapmu); return prot_runs_text(lo, hi, out, max); }
            nread++; hit = 0;
        }
    }
    int n = snap_runs(lo, hi, out, max); nuse++;
    // The check against the text, on hits only (a fresh read cannot be stale): the first 16, then every 256th. A difference is looked at up to 3 more times, 50 us apart:
    // another thread's call can be in the text before its mark (nvn_dirty's mprotect, then prot_mark); a later look finds it marked (snap_valid fails), which is no fault
    if (hit && (++nhit <= 16 || !(nhit & 255))) {
        prun o2[MAXRUN_]; int n2 = 0, d = 0, differs = 0;
        for (int pass = 0; pass < 4; pass++) {
            if (pass) { struct timespec ts = {0, 50000}; nanosleep(&ts, NULL); }
            n2 = prot_runs_text(lo, hi, o2, MAXRUN_);
            d = 0; while (d < n && d < n2 && out[d].lo == o2[d].lo && out[d].hi == o2[d].hi && out[d].prot == o2[d].prot) d++;   // the first run that differs (by field: prun has padding)
            differs = n2 && (d < n || d < n2);
            if (!differs || !snap_valid(lo, hi)) break;
        }
        if (differs && !snap_valid(lo, hi)) { memcpy(out, o2, (size_t)n2 * sizeof *out); n = n2; }   // changed meanwhile: the text's answer
        else if (differs) {
            g_snap.off = 1;
            VRED("placed memory: the protections snapshot of %#lx-%#lx (%d runs) differs from /proc/self/maps (%d runs) from run %d on: snapshot %#lx-%#lx prot %d, text %#lx-%#lx prot %d; read from the text from now on",
                 (unsigned long)lo, (unsigned long)hi, n, n2, d, d < n ? (unsigned long)out[d].lo : 0ul, d < n ? (unsigned long)out[d].hi : 0ul, d < n ? out[d].prot : -2,
                 d < n2 ? (unsigned long)o2[d].lo : 0ul, d < n2 ? (unsigned long)o2[d].hi : 0ul, d < n2 ? o2[d].prot : -2);
            memcpy(out, o2, (size_t)n2 * sizeof *out); n = n2;
        }
    }
    if (nuse == 64 || !(nuse & 511)) VLOG("placed memory: protections from the snapshot, %llu reads of the text for %llu answers (%llu hits, %llu patched; fb ovf=%llu struct=%llu conc=%llu infl=%llu other=%llu)", (unsigned long long)nread, (unsigned long long)nuse, (unsigned long long)nhit, (unsigned long long)npatch, (unsigned long long)g_pf_ovf, (unsigned long long)g_pf_struct, (unsigned long long)g_pf_conc, (unsigned long long)g_pf_infl, (unsigned long long)g_pf_other);
    pthread_mutex_unlock(&g_snapmu);
    return n;
}
static int prot_runs_text(uintptr_t lo, uintptr_t hi, prun *out, int max) {
    FILE *f = fopen("/proc/self/maps", "re"); if (!f) return 0;
    char text_io[16384];
    setvbuf(f, text_io, _IOFBF, sizeof text_io);
    char ln[512]; int n = 0, err = 0; uintptr_t at = lo; uint64_t lines = 0;
    while (at < hi && maps_line(f, ln, sizeof ln, &err)) {
        lines++;
        unsigned long a, b; char pm[8];
        if (sscanf(ln, "%lx-%lx %7s", &a, &b, pm) != 3 || b <= at) continue;
        if (a >= hi) break;
        if (a > at) { if (n == max) break; out[n++] = (prun){at, a, -1}; at = a; }
        int p = (pm[0] == 'r' ? PROT_READ : 0) | (pm[1] == 'w' ? PROT_WRITE : 0) | (pm[2] == 'x' ? PROT_EXEC : 0);
        uintptr_t e = b < hi ? b : hi;
        if (n && out[n - 1].prot == p && out[n - 1].hi == at) out[n - 1].hi = e; else { if (n == max) break; out[n++] = (prun){at, e, p}; }
        at = e;
    }
    if (lines) atomic_fetch_add_explicit(&g_maps_lines, lines, memory_order_relaxed);
    fclose(f);
    if (err) return 0;
    if (at < hi && n < max) out[n++] = (prun){at, hi, -1};
    return at >= hi || (n && out[n - 1].hi == hi) ? n : 0;
}

// The swap's protection changes (sw_mprotect: unmarked, failures noted). A swap maps its whole range read-write, so it leaves the range as a snapshot has it only when every
// run was mapped (no -1 run, which the new map fills) and the runs were read at all (prot_known)
static void prot_apply(const prun *r, int n) { for (int i = 0; i < n; i++) if (r[i].prot >= 0 && r[i].prot != (PROT_READ | PROT_WRITE)) sw_mprotect(r[i].lo, r[i].hi - r[i].lo, r[i].prot); }
static void prot_readonly(const prun *r, int n) { for (int i = 0; i < n; i++) if (r[i].prot >= 0 && (r[i].prot & PROT_WRITE)) sw_mprotect(r[i].lo, r[i].hi - r[i].lo, r[i].prot & ~PROT_WRITE); }
// Place and unplace read the runs before swap_begin and put them back at the end, so a protection the dirty tracker (nvn_dirty.c) changed in the range in between would be
// undone (a page it unprotected made read-only again: state NONE, read-only, a writer spins; one it protected made writable: its writes missed). Placing, the tracker is
// held over the range (nvn_dirty_hold: its protected pages released, none protected until the swap ends), since a pool is placed when the GPU first gets an address in it
// (mtl_pool_need), and its textures may be tracked by then. Unplace swaps only segments no pool references, and hle_nvn.c removes a pool's tracked range before
// mtl_pool_del (unplace waits for fences, so it may not hold the tracker: the replay thread protects pages). Open (narrow): vka_mem_release over a live pool (a game
// error, [RED] there) and the guest's permission SVCs on pool memory
static int prot_known(prun *r, int *n, uintptr_t lo, uintptr_t hi) {   // 1 = the runs were read and all are mapped; with none read, [lo, hi) read-write is assumed (0)
    if (!*n) { r[0] = (prun){lo, hi, PROT_READ | PROT_WRITE}; *n = 1; return 0; }
    for (int i = 0; i < *n; i++) if (r[i].prot < 0) return 0;
    return 1;
}

// ---------- Placing and giving back ----------
static VkBufferUsageFlags seg_usage(void) {
    return VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
           VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
           VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT | (V.bda ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0);
}
static VkBuffer seg_buffer(VkDeviceSize n) {
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n, .usage = seg_usage()};
    VkBuffer b = VK_NULL_HANDLE; VkResult r = vk.vkCreateBuffer(V.dev, &bi, NULL, &b);
    return r ? VK_NULL_HANDLE : b;
}
static void unmap_placed(VkDeviceMemory m) { VkMemoryUnmapInfoKHR ui = {VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR, .flags = V.unmap_reserve ? VK_MEMORY_UNMAP_RESERVE_BIT_EXT : 0, .memory = m}; vk.vkUnmapMemory2KHR(V.dev, &ui); }
// Diagnostic for the maps outside the guest block (issue #265: on Qualcomm's driver its /dev/kgsl maps there grew to 16,700, about what placed memory holds in bytes,
// several times its segments in count): whether the driver keeps the CPU map of a memory (the one a placement or a join copies through, made where the driver likes)
// after vkUnmapMemory. Its first page still mapped (msync answers 0, ENOMEM when nothing is mapped there) counts as kept. Counted, never changed: a map the driver keeps
// is the driver's to reuse. Reported in the maps thread's line ("CPU maps kept after vkUnmapMemory K of N")
static _Atomic uint64_t g_um_n, g_um_kept;
static void unmap_note(const void *p) { if (!p) return; atomic_fetch_add(&g_um_n, 1); if (!msync((void *)((uintptr_t)p & ~(uintptr_t)4095), 4096, MS_ASYNC)) atomic_fetch_add(&g_um_kept, 1); }
// TIDEPOOL uses the existing FLOW worker only during the synchronous
// read-only swap. The owner joins before unmapping or touching protections.
static int tidepool_copy(uint8_t *dst, uintptr_t lo, uintptr_t hi,
                         const prun *r, int n, size_t *help, uint64_t last_slow);
static void copy_readable(uint8_t *to, uintptr_t lo, const prun *r, int n) {   // the readable runs of [lo, ...) into to; the rest zero
    for (int i = 0; i < n; i++) { uint8_t *d = to + (r[i].lo - lo); size_t k = r[i].hi - r[i].lo; if (r[i].prot >= 0 && (r[i].prot & PROT_READ)) memcpy(d, (const void *)r[i].lo, k); else memset(d, 0, k); }
}

// Every page of a new placed map is faulted in at once, while the map is still one mapping. The Adreno 840's kernel driver (kgsl) fills a page of its mapping on the first
// touch, and in a mapping that mprotect has split it takes the page at the touch's distance from the start of that piece, not from the start of the allocation: after the dirty
// tracker had write-protected a texture's pages (nvn_dirty.c; each protection splits the mapping), the first touch of a page past such a split read and wrote the allocation's
// first pages instead of its own. The game's writes went to the wrong memory, the GPU read zeros where the CPU had written, and the CPU read another texture's bytes: Donkey Kong
// Bananza's textures uploaded with blocks of other textures (ASTC 5x4 storage holding 8x8 blocks, which the Adreno decodes to NaN: black cores with white bloom on lamps, rocks
// and signs; magenta and wrong colours elsewhere). A page already in the page table keeps its page through any split, so none is left to be filled later (measured with
// DM_VK_NANSCAN's placed memory test, vka_tex.c ptest). The driver's memory is committed when allocated, so this commits nothing more
// No log line here: it runs inside the swap, with the dirty tracker held (nvn_dirty_hold), and a log line takes stderr's lock, which another thread may hold while it waits
// for the tracker: the game thread's frame statistics hold it while their arguments are read (the texture counts wait for the replay's texture lock), and the replay thread
// holds that lock while it waits for the tracker (nvn_dirty_protect). Pokemon Pokopia stopped there, every thread and the log with it. prefault_line logs after the swap
static uint64_t g_pf_ns, g_pf_bytes; static int g_pf_nlog, g_pf_refused;
static void prefault_line(void) {
    static int nr; if (g_pf_refused && !nr++) VLOG("placed memory: MADV_POPULATE_READ refused (errno %d): pages touched one by one", g_pf_refused);
    if (g_pf_nlog < 4 || !(g_pf_nlog & 255)) VLOG("placed memory: %.1f MiB faulted in so far, %.1f ms", g_pf_bytes / 1048576.0, g_pf_ns / 1e6); }   // (caller holds g_pl)
static void prefault(uintptr_t lo, uintptr_t hi) {
    uint64_t t0 = mono_ns();
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
    if (madvise((void *)lo, hi - lo, MADV_POPULATE_READ)) { g_pf_refused = errno ? errno : -1;
        for (uintptr_t a = lo; a < hi; a += 4096) (void)*(volatile const uint8_t *)a; }
    g_pf_ns += mono_ns() - t0; g_pf_bytes += hi - lo; g_pf_nlog++;
}

// The exported alias's GPU coherence, once at the first exported-alias placement (logged): vka_fd_probe checks only that the CPU sees the same bytes through the driver's
// map and the host's alias. Here the GPU fills a 64 KiB exported buffer and the CPU reads it through an alias, then the CPU writes through the alias and the GPU copies
// it into a host-visible buffer of the guest kind. A count under 16384 on either side means the alias does not see the GPU's writes (or the GPU the CPU's) without more:
// Kirby and the Forgotten Land on the Adreno 740's system driver never builds its title background (954 pipelines and 11 compute on Turnip at the title, 140 and 0
// there), as if a value the GPU writes and the game polls for never arrives (2026-11-13; open)
static void fd_alias_gpu_probe(void) {
    static int done; if (done) return; done = 1;
    const size_t n = 65536, nw = n / 4; vka_fd_memory ex; VkResult r = vka_fd_create(&vk, V.pd, V.dev, &V.memp, n, V.bda, &ex);
    if (r) { VLOG("exported alias GPU probe: no allocation (%d)", r); return; }
    volatile uint32_t *al = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_SHARED, ex.fd, 0);
    VkBuffer sb = VK_NULL_HANDLE; VkDeviceMemory sm = VK_NULL_HANDLE; volatile uint32_t *sp = NULL; VkCommandPool cp = VK_NULL_HANDLE; VkCommandBuffer cb = VK_NULL_HANDLE; VkFence fe = VK_NULL_HANDLE;
    int gpu_seen = -1, drv_seen = -1, cpu_seen = -1;
    if (al == MAP_FAILED) { VLOG("exported alias GPU probe: alias mmap failed (errno %d)", errno); vka_fd_destroy(&vk, V.dev, &ex); return; }
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n, .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    r = vk.vkCreateBuffer(V.dev, &bi, NULL, &sb);
    VkMemoryRequirements mr = {0}; if (!r) vk.vkGetBufferMemoryRequirements(V.dev, sb, &mr);
    uint32_t t = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = t};
    if (!r && t == UINT32_MAX) r = VK_ERROR_FEATURE_NOT_PRESENT;
    if (!r) r = vk.vkAllocateMemory(V.dev, &ai, NULL, &sm);
    if (!r) r = vk.vkBindBufferMemory(V.dev, sb, sm, 0);
    void *spv = NULL; if (!r) r = vk.vkMapMemory(V.dev, sm, 0, VK_WHOLE_SIZE, 0, &spv); sp = spv;
    VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = V.qf};
    if (!r) r = vk.vkCreateCommandPool(V.dev, &pi, NULL, &cp);
    VkCommandBufferAllocateInfo ca = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    if (!r) r = vk.vkAllocateCommandBuffers(V.dev, &ca, &cb);
    VkFenceCreateInfo fi = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (!r) r = vk.vkCreateFence(V.dev, &fi, NULL, &fe);
    for (int pass = 0; pass < 2 && !r; pass++) {   // 0: the GPU fills, the CPU reads through the alias; 1: the CPU writes through the alias, the GPU copies
        if (pass == 0) for (size_t i = 0; i < nw; i++) al[i] = 0;
        else for (size_t i = 0; i < nw; i++) { al[i] = (uint32_t)i ^ 0x3c3c5a5au; sp[i] = 0; }
        VkCommandBufferBeginInfo cbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
        vk.vkResetCommandBuffer(cb, 0); vk.vkBeginCommandBuffer(cb, &cbi);
        if (pass == 0) vk.vkCmdFillBuffer(cb, ex.buf, 0, n, 0xa5a5a5a5u);
        else { VkBufferCopy c = {0, 0, n}; vk.vkCmdCopyBuffer(cb, ex.buf, sb, 1, &c); }
        VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT};
        vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        vk.vkEndCommandBuffer(cb);
        VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
        vk.vkResetFences(V.dev, 1, &fe);
        pthread_mutex_lock(&V.qmu); r = vk.vkQueueSubmit(V.q, 1, &si, fe); pthread_mutex_unlock(&V.qmu);
        if (!r) r = vk.vkWaitForFences(V.dev, 1, &fe, VK_TRUE, 2000000000ull);
        if (r) break;
        if (pass == 0) { gpu_seen = drv_seen = 0; const volatile uint32_t *dm = ex.mapped; for (size_t i = 0; i < nw; i++) { gpu_seen += al[i] == 0xa5a5a5a5u; drv_seen += dm[i] == 0xa5a5a5a5u; } }
        else { cpu_seen = 0; for (size_t i = 0; i < nw; i++) cpu_seen += sp[i] == ((uint32_t)i ^ 0x3c3c5a5au); }
    }
    if (r) VLOG("exported alias GPU probe: failed (%d)", r);
    else if (gpu_seen == (int)nw && cpu_seen == (int)nw) VLOG("exported alias GPU probe: coherent both ways (the GPU's writes seen through the alias, the CPU's through the alias seen by the GPU; %zu words)", nw);
    else VRED("exported alias GPU probe: NOT coherent: the GPU's writes seen through the alias in %d of %zu words (through the driver's own map %d), the CPU's writes through the alias seen by the GPU in %d",
              gpu_seen, nw, drv_seen, cpu_seen);
    if (fe) vk.vkDestroyFence(V.dev, fe, NULL);
    if (sb) vk.vkDestroyBuffer(V.dev, sb, NULL);
    if (sm) vk.vkFreeMemory(V.dev, sm, NULL);
    munmap((void *)al, n); vka_fd_destroy(&vk, V.dev, &ex);   // (the pool and its command buffer stay: one of each for the run)
}
// Place [lo, hi) (no segment overlaps it; caller holds g_pl, and g_rw for writing only under DM_VK_MEM_LOCK_WHOLE). 1 = placed, 0 = failed with the range as it was; *grow = the size the driver wants when it is larger than the range
// Where a placement's time goes (logged every 256 placements): buffer and allocation, the protections read, the copy, the maps, the prefault, the protections put back
static uint64_t g_ph[6], g_ph_n;
static __thread uint64_t t_place_bytes, t_pend_ns;   // this thread's bytes placed and time in pend_wait (mtl_pool_add's attribution: other threads place while it waits)
typedef struct { uint64_t end; int confirmed; } stream_hint;
static stream_hint stream_next(size_t n, int mode, uint64_t ns, uint64_t end, stream_hint prev) {
    if (n != (4u << 20) || (mode != 1 && mode != 3) || ns < 2500000)
        return (stream_hint){0};
    // Require two consecutive slow copies before predicting another.
    return (stream_hint){end, prev.end && end - ns - prev.end <= 8000000};
}
static int place(uintptr_t lo, uintptr_t hi, VkDeviceSize *grow, uint8_t discard_ok) {
    // Caller holds g_pl. Consume the hint even on a failed or ineligible placement.
    // It carries only a timestamp, never a guest address or a mapping.
    static stream_hint stream;
    const stream_hint previous = stream;
    stream = (stream_hint){0};
    VkDeviceSize n = hi - lo; seg_t s = {lo, hi, .refs = 1, .cpu_mapped = 1, .discard_ok = discard_ok}; VkResult r; uint64_t p0 = mono_ns(), p1, p2, p3, p4, p5;
    vka_fd_memory exported = {.fd = -1};
    if (V.fd_alias) {
        fd_alias_gpu_probe();
        r = vka_fd_create(&vk, V.pd, V.dev, &V.memp, n, V.bda, &exported);
        if (r) { VRED("pool memory %#lx+%#llx: exported allocation %d", (unsigned long)lo, (unsigned long long)n, r); return 0; }
        s.buf = exported.buf; s.mem = exported.mem; s.fd_alias = 1;
    } else {
        if (!(s.buf = seg_buffer(n))) { VRED("pool memory %#lx+%#llx: vkCreateBuffer failed", (unsigned long)lo, (unsigned long long)n); return 0; }
        VkMemoryRequirements mr; vk.vkGetBufferMemoryRequirements(V.dev, s.buf, &mr);
        if (V.guest_type == UINT32_MAX || !(mr.memoryTypeBits >> V.guest_type & 1)) {
            VRED("pool memory %#lx+%#llx: the buffer takes types %#x, not the guest type %u", (unsigned long)lo, (unsigned long long)n, mr.memoryTypeBits, V.guest_type);
            vk.vkDestroyBuffer(V.dev, s.buf, NULL); return 0;
        }
        if (mr.size > n && !V.placed_range) { if (grow) *grow = mr.size; vk.vkDestroyBuffer(V.dev, s.buf, NULL); return 0; }   // a whole-memory map would cover bytes past the range
        VkMemoryAllocateFlagsInfo af = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = V.bda ? &af : NULL, .allocationSize = mr.size, .memoryTypeIndex = V.guest_type};
        if ((r = vk.vkAllocateMemory(V.dev, &ai, NULL, &s.mem))) {
            if (n <= V.max_alloc || !V.max_alloc) VRED("pool memory %#lx+%#llx: vkAllocateMemory %d (%.2f GiB placed so far)", (unsigned long)lo, (unsigned long long)n, r, g_placed_bytes / 1073741824.0);
            vk.vkDestroyBuffer(V.dev, s.buf, NULL); return 0;
        }
        vk.vkBindBufferMemory(V.dev, s.buf, s.mem, 0);
    }
    const int tide = !s.fd_alias && (V.memp.memoryTypes[V.guest_type].propertyFlags &
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) && VKA_ENV("DM_VK_ASTRA_TIDEPOOL", 1) == 1;
    int copy_mode = 0;   // 0 original, 1 dispatched, 2 fast serial, 3 entire burst pool dispatched
    size_t help = 0;
    uint64_t copy_ns = 0, copy_end = 0;
    p1 = mono_ns(); g_ph[0] += p1 - p0;
    nvn_dirty_hold((const void *)lo, n);   // (see the note above prot_known; released after swap_end)
    prun pr[MAXRUN]; int npr = prot_runs(lo, hi, pr, MAXRUN), exact = prot_known(pr, &npr, lo, hi);
    p2 = mono_ns(); g_ph[1] += p2 - p1; p1 = p2;
    void *p = NULL, *q_placed = NULL; int ok = 0, replaced = 0;   // (q_placed: where the driver says it mapped, for the log: p is the plain map taken down before it)
    swap_begin(lo, hi);
    prot_readonly(pr, npr);   // writers wait in the fault hook from here
    if ((s.fd_alias ? (p = exported.mapped, 0) : vk.vkMapMemory(V.dev, s.mem, 0, VK_WHOLE_SIZE, 0, &p)) == 0 && p) {
        uint64_t start = mono_ns();
        if (tide && exact) copy_mode = tidepool_copy(p, lo, hi, pr, npr, &help, previous.confirmed ? previous.end : 0);
        if (!copy_mode) copy_readable(p, lo, pr, npr);
        copy_end = mono_ns();
        copy_ns = copy_end - start;
        p3 = mono_ns(); g_ph[2] += p3 - p2; p2 = p3;
        replaced = 1;   // (from here the range's pages are replaced: the placed map, or anonymous pages with the bytes after a failed one)
        if (s.fd_alias) {
            void *q = (void *)syscall(__NR_mmap, lo, (size_t)n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, exported.fd, 0);
            ok = q == (void *)lo; r = ok ? VK_SUCCESS : VK_ERROR_MEMORY_MAP_FAILED;
            if (!ok) { sw_hole_check(lo, n, 0, "exported pool memory"); if (sw_mmap_fixed(lo, n) != MAP_FAILED) memcpy((void *)lo, p, n); }
        } else {
            vk.vkUnmapMemory(V.dev, s.mem); unmap_note(p);
            VkMemoryMapPlacedInfoEXT pi = {VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT, .pPlacedAddress = (void *)lo};
            VkMemoryMapInfoKHR mi = {VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, .pNext = &pi, .flags = VK_MEMORY_MAP_PLACED_BIT_EXT, .memory = s.mem, .offset = 0, .size = V.placed_range ? n : VK_WHOLE_SIZE};
            void *q = NULL;
            r = vk.vkMapMemory2KHR(V.dev, &mi, &q); q_placed = q;
            if (!r && q == (void *)lo) ok = 1;   // (the driver's own mmap: not marked, see swap_end_ok below)
            else {   // the range may be gone now: put anonymous pages back with the bytes, which the memory still holds
                if (!r) unmap_placed(s.mem);
                sw_hole_check(lo, n, 0, "pool memory");
                void *a = sw_mmap_fixed(lo, n);
                if (a != MAP_FAILED && !vk.vkMapMemory(V.dev, s.mem, 0, VK_WHOLE_SIZE, 0, &p)) { memcpy((void *)lo, p, n); vk.vkUnmapMemory(V.dev, s.mem); }
            }
        }
    }
    if (exported.fd >= 0) close(exported.fd);
    static int pf = -1; if (pf < 0) { const char *e = getenv("DM_VK_PREFAULT"); pf = !(e && !strcmp(e, "0")); if (!pf) VLOG("DM_VK_PREFAULT=0: placed maps are not faulted in (a diagnostic: DM_VK_NANSCAN's placed memory test shows whether the driver needs it)"); }
    p3 = mono_ns();
    if (ok && pf) prefault(lo, hi);   // before any mprotect splits the mapping (see prefault)
    p4 = mono_ns();
    if (!ok) { for (int i = 0; i < npr; i++) if (pr[i].prot >= 0) sw_mprotect(pr[i].lo, pr[i].hi - pr[i].lo, pr[i].prot); }
    else prot_apply(pr, npr);   // the placed map is read-write: the protections the range had
    swap_end_ok(ok && exact);   // (marked if it failed, a call failed, the runs were not all known or a snapshot was read meanwhile)
    swap_end();
    nvn_dirty_unhold();
    if (ok && pf) prefault_line();
    // Under g_pl, outside the dirty tracker and swap. Sample serial and
    // parallel copies separately from allocation and driver map overhead.
    if (!s.fd_alias && copy_ns && n >= (2u << 20) && n <= (8u << 20)) {
        static uint64_t calls, bytes, helped, wall, split, slow, fast;
        static uint64_t bursts, burst_wall, burst_help;
        ++calls; bytes += n; helped += help; wall += copy_ns; split += (copy_mode == 1 || copy_mode == 3);
        if (copy_mode == 3) { ++bursts; burst_wall += copy_ns; burst_help += help; }
        fast += (copy_mode == 2);
        if (copy_ns >= 10000000) ++slow;
        if (calls == 1 || !(calls & 127))
            VLOG("ASTRA TIDEPOOL mode=%d calls=%llu shared=%llu fast=%llu MiB=%.1f helper=%.1f copy_ms=%.2f over10ms=%llu STREAM pools=%llu ms=%.2f helper_MiB=%.1f",
                 tide, (unsigned long long)calls, (unsigned long long)split, (unsigned long long)fast,
                 bytes / 1048576.0, helped / 1048576.0, wall / 1e6, (unsigned long long)slow,
                 (unsigned long long)bursts, burst_wall / 1e6, burst_help / 1048576.0);
    }
    if (replaced) fb_placed(lo, hi);   // (a file-backed piece under it: its pages were replaced with its bytes; its file range is punched)
    p5 = mono_ns();
    g_ph[3] += p3 - p2; g_ph[4] += p4 - p3; g_ph[5] += p5 - p4;
    if (!(++g_ph_n & 255)) VLOG("placed memory: %llu placements: allocation %.0f ms, protections read %.0f ms (%.0f lines of /proc/self/maps a read), copy %.0f ms, maps %.0f ms, prefault %.0f ms, protections back %.0f ms; %d memory maps of %d at the last count",
                               (unsigned long long)g_ph_n, g_ph[0] / 1e6, g_ph[1] / 1e6, (double)atomic_load_explicit(&g_maps_lines, memory_order_relaxed) / g_ph_n, g_ph[2] / 1e6, g_ph[3] / 1e6, g_ph[4] / 1e6, g_ph[5] / 1e6, atomic_load(&g_maps_n), atomic_load(&g_maps_max));
    if (vkplace_note(&g_pfail, ok, ok ? 0 : r))
        VRED("placed maps do not work on this driver: %u placements failed in a row (the last: %d%s), none has worked, so the GPU sees none of the game's memory and nothing is drawn; the extension is advertised, a map is refused. Another GPU driver (Settings > GPU driver) may map it (docs/reference/memory.md \"A driver that advertises placed maps and refuses them\")",
             g_pfail.row, g_pfail.result, g_pfail.result == VK_ERROR_MEMORY_MAP_FAILED ? ", VK_ERROR_MEMORY_MAP_FAILED" : "");
    if (!ok) { VRED("pool memory %#lx+%#llx: placed map %d, the driver mapped it at %p", (unsigned long)lo, (unsigned long long)n, r, s.fd_alias ? p : q_placed); if (s.fd_alias) vk.vkUnmapMemory(V.dev, s.mem); vk.vkDestroyBuffer(V.dev, s.buf, NULL); vk.vkFreeMemory(V.dev, s.mem, NULL); return 0; }
    if (V.bda) { VkBufferDeviceAddressInfo bai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = s.buf}; s.bda = vk.vkGetBufferDeviceAddress(V.dev, &bai); }
    if (g_direct.active && !direct_mirror_bind((uint64_t)lo, (uint64_t)n, s.mem, 0, 0)) {
        vks_flush_wait();
        if (!direct_mirror_bind((uint64_t)lo, (uint64_t)n, s.mem, 0, 0)) {
            VRED("DM_VK_GMEM_DIRECT: mirror bind %#lx+%#llx failed after flush: unwinding placement safely", (unsigned long)lo, (unsigned long long)n);
            s.discard_ok = 0;   // unwind must always preserve original bytes
            unplace(&s, 1, 1, 0, 0);
            return 0;
        }
    }
    if (!lock_whole()) pthread_rwlock_wrlock(&g_rw);
    sg_insert(&s);
    g_placed_bytes += n; if (g_placed_bytes > g_placed_peak) g_placed_peak = g_placed_bytes; t_place_bytes += n;
    if (!lock_whole()) pthread_rwlock_unlock(&g_rw);
    vka_mem_grew(n);   // (its log line outside the table's lock: no log line under a lock another logging thread may wait for)
    stream = stream_next(n, copy_mode, copy_ns, copy_end, previous);
    return 1;
}

// Segments taken out of the table, to be given back once the lock is dropped
typedef struct { VkBuffer buf; VkDeviceSize at, n; } vp_unbind;
typedef struct { seg_t *s; int n, cap; vp_unbind *vu; int nvu, cvu, vp_flush, vu_oom; } segvec;
static void vp_detach_phys(VkDeviceMemory mem, segvec *v);
static int vp_uses_phys(VkDeviceMemory mem);
static void direct_queue_segvec_unbind(uint64_t addr, uint64_t size, segvec *v);
// Ranges detached and not yet given back (unplace_all runs without g_pl). A placement over one of them (a pool sharing an alignment granule with a finalized one, the
// grow path) would put new memory there that the pending give-back then copies from, unmaps and frees (the free takes the new placed range down). cover waits until the
// give-backs over its range end (pend_wait). It drops g_pl while it waits (a give-back waits for fences: other placements must not stall behind it) and cover looks at
// the table again afterwards. Lock order g_pl, g_rw, g_pendmu
static struct { uintptr_t lo, hi; } *g_pend; static int g_npend, g_pendcap;
static pthread_mutex_t g_pendmu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_pendcv = PTHREAD_COND_INITIALIZER;
static int pend_overlaps(uintptr_t lo, uintptr_t hi) { for (int i = 0; i < g_npend; i++) if (g_pend[i].lo < hi && lo < g_pend[i].hi) return 1; return 0; }   // under g_pendmu
// Caller holds g_pl (and g_rw for writing under DM_VK_MEM_LOCK_WHOLE); 1 = it waited, with both dropped meanwhile and taken again: the table may have changed
static int pend_wait(uintptr_t lo, uintptr_t hi) {
    pthread_mutex_lock(&g_pendmu); int busy = pend_overlaps(lo, hi); pthread_mutex_unlock(&g_pendmu);
    if (!busy) return 0;
    uint64_t t0 = mono_ns();
    if (lock_whole()) pthread_rwlock_unlock(&g_rw);
    pthread_mutex_unlock(&g_pl);
    pthread_mutex_lock(&g_pendmu); while (pend_overlaps(lo, hi)) pthread_cond_wait(&g_pendcv, &g_pendmu); pthread_mutex_unlock(&g_pendmu);
    pthread_mutex_lock(&g_pl);
    if (lock_whole()) pthread_rwlock_wrlock(&g_rw);
    uint64_t dt = mono_ns() - t0; t_pend_ns += dt;
    static int nl; if (nl++ < 8) VLOG("pool memory %#lx+%#lx: waited %.1f ms for the give-back of an overlapping segment before placing", (unsigned long)lo, (unsigned long)(hi - lo), dt / 1e6);
    return 1;
}
static void pend_done(uintptr_t lo, uintptr_t hi) {
    pthread_mutex_lock(&g_pendmu);
    for (int i = 0; i < g_npend; i++) if (g_pend[i].lo == lo && g_pend[i].hi == hi) { g_pend[i] = g_pend[--g_npend]; break; }
    pthread_cond_broadcast(&g_pendcv); pthread_mutex_unlock(&g_pendmu);
}
static void detach(int i, segvec *v) {   // caller holds g_pl, and g_rw for writing
    seg_t s = g_sg[i];
    pthread_mutex_lock(&g_pendmu);
    if (g_npend == g_pendcap) { g_pendcap = g_pendcap ? 2 * g_pendcap : 16; g_pend = realloc(g_pend, (size_t)g_pendcap * sizeof *g_pend); }
    g_pend[g_npend].lo = s.lo; g_pend[g_npend++].hi = s.hi;
    pthread_mutex_unlock(&g_pendmu);
    if (v->n == v->cap) { v->cap = v->cap ? v->cap * 2 : 8; v->s = realloc(v->s, (size_t)v->cap * sizeof *v->s); }
    v->s[v->n++] = s; g_placed_bytes -= s.hi - s.lo;
    atomic_fetch_add(&g_sg_gen, 1);
    memmove(&g_sg[i], &g_sg[i + 1], (size_t)(g_nsg - i - 1) * sizeof *g_sg); g_nsg--;
    if (s.cpu_mapped && s.mem) {
        vp_detach_phys(s.mem, v);
        if (g_direct.active) direct_queue_segvec_unbind((uint64_t)s.lo, (uint64_t)(s.hi - s.lo), v);
    }
}
// Give a detached segment back: anonymous memory with its bytes and protection over its range. Called without g_rw (a submission being recorded may hold it while its fence
// is reserved). The Vulkan memory is freed before the anonymous pages move in: the Adreno driver's vkFreeMemory takes the placed range down even after an unmap with
// VK_MEMORY_UNMAP_RESERVE_BIT_EXT, so freeing it later (once the GPU was past it) unmapped the game's heap pages there and the next access faulted (DKB, after its
// accessibility screen). So the GPU is waited for first; the game finalizes a pool only once its GPU work is done, so the wait is short. It comes before the range turns
// read-only: the completion thread writes events and counter reports into pools, and one that faults on this range would wait for the swap while the swap waits for it.
// Memory the GPU is not known to be done with (the wait ran into the hang time, or a GPU hang was declared) is never freed: it stays allocated (leaked) behind the anonymous pages,
// since a free under work the GPU still runs faults the GPU (freed anyway after 2 s before, on the way to a system restart on the phone)
_Atomic uint32_t vka_seg_gen;   // bumped whenever a segment's buffer is destroyed: views made over segment buffers (vka_tbuf.c) are made again
static void seg_free(const seg_t *s, int waited, uint64_t fence) {
    atomic_fetch_add(&vka_seg_gen, 1);
    if (waited) { if (s->fd_alias) vk.vkUnmapMemory(V.dev, s->mem); vk.vkDestroyBuffer(V.dev, s->buf, NULL); vk.vkFreeMemory(V.dev, s->mem, NULL); return; }
    static _Atomic int nk; if (atomic_fetch_add(&nk, 1) < 8) VRED("giving back pool memory %#lx+%#zx: the GPU is not known to be done with it (fence %llu%s): its Vulkan memory is kept, not freed",
                                                               (unsigned long)s->lo, (size_t)(s->hi - s->lo), (unsigned long long)fence, vka_hung() ? ", GPU hang" : " not reached in the hang time");
}
// The caller walks complete 4 KiB pages in readable protection runs.
static inline int unplace_page_has_data(const uint64_t *page) {
    if (page[0]) return 1;
    for (size_t i = 0; i < 512; i += 8) {
        if (page[i] | page[i + 1] | page[i + 2] | page[i + 3] |
            page[i + 4] | page[i + 5] | page[i + 6] | page[i + 7]) return 1;
    }
    return 0;
}
// NIGHT. Source protected by the same swap and fence as the scalar path.
// Bound lookahead to 256 KiB. Only committed, nonzero runs get the hint.
// If the kernel refuses or partially populates, the copy still faults normally.
static void unplace_copy_run(uint8_t *dst, uintptr_t base, uintptr_t lo, uintptr_t hi,
                             uint8_t *bm, size_t npages, size_t *nz, int *dense) {
    for (uintptr_t a = lo; a < hi;) {
        if (!unplace_page_has_data((const uint64_t *)a)) { a += 4096; continue; }
        uintptr_t start = a;
        do {
            size_t p = (a - base) >> 12;
            if (bm && p < npages) bm[p >> 3] |= (uint8_t)(1u << (p & 7));
            ++*nz;
            a += 4096;
        } while (*dense && a < hi && a - start < 262144 && unplace_page_has_data((const uint64_t *)a));
        size_t len = a - start;
        if (*dense && len >= 65536) {
#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif
            if (madvise(dst + (start - base), len, MADV_POPULATE_WRITE)) *dense = 0;
        }
        memcpy(dst + (start - base), (const void *)start, len);
        // If probing stopped at an empty page it has already been checked.
        if (*dense && a < hi && len < 262144) a += 4096;
    }
}
// The spill already has a fresh, fully allocated, unlinked file extent and
// an untouched MAP_SHARED fallback. A store into each mapped page can fault
// once per 4 KiB. For a span with up to 16 contiguous non-zero runs (both
// 100% dense and partial/tail-zero pools like 3.7/4.0 MiB), let buffered
// pwrite fill only the non-zero runs into the page cache while keeping
// zero pages completely sparse. No change to file reservation, writeback
// hints, COW view or GPU retirement order. Return -1 on any short/error
// write (bm and *nz untouched) so unplace_copy_run overwrites every live page.
static int unplace_dense_spill(int fd, int64_t off, uintptr_t base, size_t n,
                               uint8_t *bm, size_t *nz) {
    if (fd < 0 || off < 0 || !bm || n < (1u << 20) || n > (4u << 20) ||
        ((base | n | (uint64_t)off) & 4095u) || (uint64_t)off > INT64_MAX - n) return 0;
    size_t pages = n >> 12;
    uint16_t run_p0[16], run_p1[16];
    size_t nruns = 0, nz_cnt = 0;
    for (size_t i = 0; i < pages; ) {
        if (!unplace_page_has_data((const uint64_t *)(base + i * 4096u))) { ++i; continue; }
        if (nruns == 16) return 0;
        size_t p0 = i;
        while (i < pages && unplace_page_has_data((const uint64_t *)(base + i * 4096u))) ++i;
        run_p0[nruns] = (uint16_t)p0;
        run_p1[nruns] = (uint16_t)i;
        nruns++;
        nz_cnt += i - p0;
    }
    if (nz_cnt == 0) { *nz = 0; return 1; }
    for (size_t r = 0; r < nruns; ++r) {
        size_t roff = (size_t)run_p0[r] << 12;
        size_t rlen = (size_t)(run_p1[r] - run_p0[r]) << 12;
        if (pwrite(fd, (const void *)(base + roff), rlen, (off_t)(off + (int64_t)roff)) != (ssize_t)rlen)
            return -1;
    }
    for (size_t r = 0; r < nruns; ++r)
        for (size_t p = run_p0[r]; p < run_p1[r]; ++p)
            bm[p >> 3] |= (uint8_t)(1u << (p & 7u));
    *nz = nz_cnt;
    return 1;
}

// REEF runs only inside FLOW's fenced anonymous snapshot. Every slice
// begins on a bitmap byte boundary. Inspect complete readable 4 KiB pages.
// Preserve the one-load fast path for ordinary dense data. Reduce the rest
// 256 bytes at a time with independent vector accumulators (NEON on AArch64).
typedef uint64_t reef_pair __attribute__((vector_size(16),may_alias));
static inline int reef_live(const uint64_t *p) {
    if (p[0]) return 1;
    const reef_pair *q = (const reef_pair *)p;
    for (unsigned i = 0; i < 256; i += 16) {
        reef_pair a = q[i] | q[i+1] | q[i+2] | q[i+3];
        reef_pair b = q[i+4] | q[i+5] | q[i+6] | q[i+7];
        reef_pair c = q[i+8] | q[i+9] | q[i+10] | q[i+11];
        reef_pair d = q[i+12] | q[i+13] | q[i+14] | q[i+15];
        reef_pair x = (a | b) | (c | d);
        if (x[0] | x[1]) return 1;
    }
    return 0;
}
// At most 64 pages per mask (NIGHT's 256 KiB lookahead). Set bits are
// the only pages copied, and the only ones eligible for populate-write.
static size_t reef_slice(uint8_t *dst, uintptr_t src, size_t len, uint8_t *bm, int *dense) {
    size_t nz = 0;
    for (size_t i = 0; i < len; i += 262144) {
        unsigned count = len - i >= 262144 ? 64 : (unsigned)((len - i) >> 12);
        uint64_t mask = 0;
        for (unsigned p = 0; p < count; ++p)
            mask |= (uint64_t)reef_live((const uint64_t *)(src + i + p * 4096u)) << p;
        if (!mask) continue;
        nz += (size_t)__builtin_popcountll(mask);
        if (bm) {
            for (unsigned bit = 0; bit < count; bit += 8)
                bm[(i >> 15) + (bit >> 3)] |= (uint8_t)(mask >> bit);
        }
        while (mask) {
            unsigned first = (unsigned)__builtin_ctzll(mask);
            uint64_t rest = ~(mask >> first);
            unsigned pages = rest ? (unsigned)__builtin_ctzll(rest) : 64;
            size_t off = i + first * 4096u, bytes = pages * 4096u;
            if (*dense && pages >= 16 && madvise(dst + off, bytes, MADV_POPULATE_WRITE)) *dense = 0;
            memcpy(dst + off, (const void *)(src + off), bytes);
            unsigned end = first + pages;
            mask = end < 64 ? mask & (~(uint64_t)0 << end) : 0;
        }
    }
    return nz;
}

// FLOW: one sleeping helper, one synchronous owner under g_swmu. Only the owner
// manages protection, fences, Vulkan lifetime, mappings and file accounting.
// Each slice starts on a bitmap byte boundary. The last slice owns the tail.
// No second staging allocation and no driver, guest or allocator calls on the helper.
typedef struct {
    uint8_t *dst, *bm;
    uintptr_t base;
    size_t bytes, next, nz;
    int reef, placing;
} flow_job;
enum { FLOW_SLICE = 512 * 1024 };
static struct {
    pthread_mutex_t mu;
    pthread_cond_t work, idle;
    flow_job *job;
    int busy;
    _Atomic int ready;
} g_flow = {.mu = PTHREAD_MUTEX_INITIALIZER, .work = PTHREAD_COND_INITIALIZER,
            .idle = PTHREAD_COND_INITIALIZER};

static size_t flow_slice(const flow_job *j, size_t pos, int *dense) {
    size_t len = j->bytes - pos, nz = 0;
    if (len > FLOW_SLICE) len = FLOW_SLICE;
    if (j->placing) {
        memcpy(j->dst + pos, (const void *)(j->base + pos), len);
        return 0;
    }
    if (j->reef)
        return reef_slice(j->dst + pos, j->base + pos, len, j->bm ? j->bm + (pos >> 15) : NULL, dense);
    unplace_copy_run(j->dst, j->base, j->base + pos, j->base + pos + len,
                     j->bm, j->bytes >> 12, &nz, dense);
    return nz;
}

static void *flow_main(void *arg) {
    (void)arg;
    pthread_setname_np(pthread_self(), "vk-giveback");
    atomic_store(&g_flow_tid, (long)gettid());
    pthread_mutex_lock(&g_flow.mu);
    atomic_store(&g_flow.ready, 1);
    for (;;) {
        while (!g_flow.job || g_flow.job->next >= g_flow.job->bytes)
            pthread_cond_wait(&g_flow.work, &g_flow.mu);
        flow_job *j = g_flow.job;
        int dense = 1;
        g_flow.busy = 1;
        do {
            size_t pos = j->next;
            j->next += FLOW_SLICE;
            pthread_mutex_unlock(&g_flow.mu);
            size_t nz = flow_slice(j, pos, &dense);
            pthread_mutex_lock(&g_flow.mu);
            // In placement mode nz counts worker bytes, not live pages.
            if (j->placing) j->nz += j->bytes - pos < FLOW_SLICE ? j->bytes - pos : FLOW_SLICE;
            else j->nz += nz;
        } while (j->next < j->bytes);
        g_flow.busy = 0;
        pthread_cond_signal(&g_flow.idle);
    }
    return NULL;
}

static void flow_start(void) {
    if (VKA_ENV("DM_VK_UNPLACE_FLOW", 1) != 1) return;
    pthread_attr_t attr;
    if (pthread_attr_init(&attr)) return;
    pthread_t th;
    int ok = !pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED) &&
             !pthread_attr_setstacksize(&attr, 256 * 1024) &&
             !pthread_create(&th, &attr, flow_main, NULL);
    pthread_attr_destroy(&attr);
    VLOG("DM_VK_UNPLACE_FLOW=1 helper created=%d (anonymous give-back, restart)", ok);
}

// The caller owns g_swmu and keeps both mappings stable until idle.
static void flow_dispatch(flow_job *job) {
    int dense = 1;
    pthread_mutex_lock(&g_flow.mu);
    g_flow.job = job;
    pthread_cond_signal(&g_flow.work);
    // A late wake cannot stall the owner. It can finish every unclaimed slice itself.
    while (job->next < job->bytes) {
        size_t pos = job->next;
        job->next += FLOW_SLICE;
        pthread_mutex_unlock(&g_flow.mu);
        size_t local = flow_slice(job, pos, &dense);
        pthread_mutex_lock(&g_flow.mu);
        job->nz += local;
    }
    while (g_flow.busy) pthread_cond_wait(&g_flow.idle, &g_flow.mu);
    g_flow.job = NULL;
    pthread_mutex_unlock(&g_flow.mu);
}

static int tidepool_copy(uint8_t *dst, uintptr_t lo, uintptr_t hi,
                         const prun *r, int n, size_t *help, uint64_t last_slow) {
    if (hi <= lo || hi - lo < (2u << 20) || hi - lo > (8u << 20) ||
        ((lo | hi | (uintptr_t)dst) & 4095) || !atomic_load(&g_flow.ready)) return 0;
    // Never look through a gap, an unknown protection or a write-only run.
    // Leave mixed ranges on the original per-run copy/zero path.
    uintptr_t at = lo;
    for (int i = 0; i < n; ++i) {
        if (r[i].lo != at || r[i].hi <= at || r[i].hi > hi ||
            r[i].prot < 0 || !(r[i].prot & PROT_READ)) return 0;
        at = r[i].hi;
    }
    if (at != hi) return 0;
    // STREAM: in a burst of slow 4 MiB placements, let both threads claim
    // all eight slices immediately. No work on a subsequent pool is queued.
    uint64_t t0 = mono_ns();
    int burst = hi - lo == (4u << 20) && last_slow && t0 - last_slow <= 8000000;
    if (!burst) {
        // Keep the serial pilot on isolated or warm copies.
        memcpy(dst, (const void *)lo, FLOW_SLICE);
        if (mono_ns() - t0 < 350000) {
            memcpy(dst + FLOW_SLICE, (const void *)(lo + FLOW_SLICE), hi - lo - FLOW_SLICE);
            return 2;
        }
    }
    flow_job j = {.dst = dst, .base = lo, .bytes = hi - lo, .next = burst ? 0 : FLOW_SLICE, .placing = 1};
    flow_dispatch(&j);
    *help = j.nz;
    return burst ? 3 : 1;
}

static int flow_copy(uint8_t *dst, uintptr_t base, size_t bytes, uint8_t *bm, size_t *nz) {
    if (bytes < (2u << 20) || (bytes & 4095) || !atomic_load(&g_flow.ready)) return 0;
    // Empty pools are common during startup. Consume zero pages without waking
    // the helper. Round the first live offset down to one bitmap byte so two
    // slices never OR into the same byte, even after an odd-length empty prefix.
    size_t pos0 = 0;
    int reef = VKA_ENV("DM_VK_ASTRA_REEF", 1) == 1;
    if (reef) {
        while (pos0 < bytes && !reef_live((const uint64_t *)(base + pos0))) pos0 += 4096;
    } else {
        while (pos0 < bytes && !unplace_page_has_data((const uint64_t *)(base + pos0))) pos0 += 4096;
    }
    if (pos0 == bytes) { *nz = 0; return 1; }
    pos0 &= ~(size_t)(8 * 4096 - 1);
    flow_job j = {.dst = dst, .bm = bm, .base = base, .bytes = bytes, .next = pos0, .reef = reef};
    flow_dispatch(&j);
    *nz = j.nz;
    return 1;
}
static pthread_mutex_t g_unplace_hist_mu = PTHREAD_MUTEX_INITIALIZER;
static vkfb_reuse g_unplace_hist;
static void unplace(const seg_t *sp, int vu_ok, int pre_waited, uint64_t pre_fence, int allow_spill) {
    uint64_t t0 = mono_ns();
    seg_t s = *sp; size_t n = s.hi - s.lo;
    uint64_t fence = pre_waited >= 0 ? pre_fence : vka_fence_last();
    int waited = pre_waited >= 0 ? pre_waited : (vka_wait_done(fence, vka_hang_ns()) && !vka_hung());
    prun pr[MAXRUN]; int npr = prot_runs(s.lo, s.hi, pr, MAXRUN), exact = prot_known(pr, &npr, s.lo, s.hi);
    uint64_t prot_end = allow_spill ? mono_ns() : 0;
    int can_free = waited && vu_ok;
    // FUSION: opt in only. CPU_NO_ACCESS constrains accesses while the pool is live.
    // Fence retirement and a snapshot of other pools do not prove that the guest
    // backing bytes can be destroyed on finalization.
    int discard = s.discard_ok && exact && can_free && !VKA_ENV("DM_VK_UNPLACE_REMAP", 0) &&
                  VKA_ENV("DM_VK_UNPLACE_DISCARD_GPU_ONLY", 0) == 1;
    if (discard) {
        swap_begin(s.lo, s.hi);
        prot_readonly(pr, npr);
        if (!s.fd_alias) {
            unmap_placed(s.mem);
            seg_free(&s, can_free, fence);
            sw_hole_check(s.lo, n, 1, "discarding GPU-only pool memory");
        }
        void *dst = sw_mmap_fixed(s.lo, n);
        if (dst == MAP_FAILED)
            VRED_ONCE("discarding GPU-only pool memory %#lx+%#zx: fixed map failed (errno %d)", (unsigned long)s.lo, n, errno);
        if (s.fd_alias) seg_free(&s, can_free, fence);
            swap_end_ok(dst != MAP_FAILED && exact);
        swap_end();
        uint64_t left = vka_mem_placed_bytes(NULL);
        static _Atomic uint64_t g_disc_n, g_disc_b;
        uint64_t dn = atomic_fetch_add(&g_disc_n, 1) + 1;
        uint64_t db = atomic_fetch_add(&g_disc_b, (uint64_t)n) + (uint64_t)n;
        if (dn <= 8 || !(dn & 63))
            VLOG("pool memory %#lx+%#zx finalized GPU-only pool discarded to demand-zero (0.0/%.1f MiB copied, %.1f ms, %.0f MiB total discarded, %.2f GiB placed)",
                 (unsigned long)s.lo, n, n / 1048576.0, (mono_ns() - t0) / 1e6, db / 1048576.0, left / 1073741824.0);
        return;
    }
    // Hardened lossless file-backed spill for finalized pools (DM_VK_UNPLACE_FILEBACK):
    // pre-reserves table capacity and sparse file blocks via fallocate under g_pl -> g_fbmu,
    // pre-maps MAP_SHARED at a private VA BEFORE releasing Vulkan, copies only non-zero
    // readable pages, requests asynchronous writeback (latency depends on storage),
    // and atomically moves the mapping with mremap(MREMAP_FIXED). All-zero pools exit early
    // to demand-zero anonymous (0 flash writes); any failure falls back to exact anonymous copy.
    uint32_t band = vka_ram_band_snapshot();
    uint32_t avail_mib = vka_tex_avail_mib();
    int hot_range = 0;
    if (allow_spill && n >= (1u << 20)) {
        pthread_mutex_lock(&g_unplace_hist_mu);
        hot_range = vkfb_is_recent(&g_unplace_hist, s.lo, s.hi, t0);
        pthread_mutex_unlock(&g_unplace_hist_mu);
    }
    int try_fb = allow_spill && exact && can_free && !s.fd_alias && !hot_range &&
                 !VKA_ENV("DM_VK_UNPLACE_REMAP", 0) && VKA_ENV("DM_VK_UNPLACE_MREMAP", 1) &&
                 VKA_ENV("DM_VK_RAM_NEXT", 1) &&
                 fb_unplace_want(s.lo, n, band, avail_mib) &&
                 &dm_codec_video_overlaps && !dm_codec_video_overlaps(s.lo, s.hi);
    for (int k = 0; try_fb && k < npr; ++k)
        if (pr[k].prot < 0 || !(pr[k].prot & PROT_READ)) try_fb = 0;
    int dense = exact && can_free && !s.fd_alias && n >= (1u << 20) &&
                VKA_ENV("DM_VK_UNPLACE_DENSE", 1);
    // Query video ownership before taking either swap or placement locks.
    int flow = dense && allow_spill && n >= (2u << 20) && npr == 1 &&
               pr[0].lo == s.lo && pr[0].hi == s.hi && (pr[0].prot & PROT_READ) &&
               atomic_load(&g_flow.ready) && !VKA_ENV("DM_VK_UNPLACE_REMAP", 0) &&
               VKA_ENV("DM_VK_UNPLACE_MREMAP", 1) && (try_fb ||
               (&dm_codec_video_overlaps && !dm_codec_video_overlaps(s.lo, s.hi)));
    int held_pl = 0, fb_active = 0, fb_moved = 0, fb_abort = 0, fb_fd = -1;
    int64_t fb_off = -1;
    if (try_fb) {
        pthread_mutex_lock(&g_pl);
        if (fb_unplace_prepare(s.lo, s.hi, mono_ns(), &fb_off, &fb_fd)) {
            held_pl = 1;
            fb_active = 1;
        } else {
            pthread_mutex_unlock(&g_pl);
        }
    }
    swap_begin(s.lo, s.hi);
    prot_readonly(pr, npr);
    uint8_t *t = MAP_FAILED;
    if (fb_active) {
        t = (uint8_t *)vkfb_mmap(NULL, n, MAP_SHARED, fb_fd, (uint64_t)fb_off);
        if (t == MAP_FAILED) {
            fb_active = 0;
            fb_abort = 1;
        }
    }
    if (t == MAP_FAILED) {
        // Use PLAT_GUEST_MAP (MAP_NORESERVE) so mremap(MREMAP_FIXED) merges seamlessly with neighbouring guest VMAs.
        long tr = syscall(__NR_mmap, NULL, n, PROT_READ | PROT_WRITE, PLAT_GUEST_MAP, -1, 0);
        t = tr == -1 ? MAP_FAILED : (uint8_t *)tr;
    }
    size_t npages = (n + 4095) >> 12, nz_pages = 0;
    uint8_t bm_local[128];   // One bit per page for segments up to 4 MiB.
    size_t bm_bytes = (npages + 7) >> 3;
    uint8_t *bm = NULL;
    if (t != MAP_FAILED && bm_bytes) {
        if (bm_bytes <= sizeof bm_local) bm = memset(bm_local, 0, bm_bytes);
        else bm = calloc(bm_bytes, 1);
    }
    int spill_bulk = 0;
    uint64_t spill_start = fb_active ? mono_ns() : 0;
    if (fb_active && dense && !g_sw_fail && npr == 1 &&
        pr[0].lo == s.lo && pr[0].hi == s.hi && (pr[0].prot & PROT_READ))
        spill_bulk = unplace_dense_spill(fb_fd, fb_off, s.lo, n, bm, &nz_pages);
    dense = dense && !fb_active;
    uint64_t copy_start = flow ? mono_ns() : 0;
    int copied = flow && !held_pl && !fb_active && !g_sw_fail && t != MAP_FAILED &&
                 flow_copy(t, s.lo, n, bm, &nz_pages);
    uint64_t flow_ns = copied ? mono_ns() - copy_start : 0;
    if (!copied && spill_bulk != 1 && t != MAP_FAILED)
        for (int k = 0; k < npr; k++) {
            if (pr[k].prot < 0 || !(pr[k].prot & PROT_READ)) continue;
            unplace_copy_run(t, s.lo, pr[k].lo, pr[k].hi, bm, npages, &nz_pages, &dense);
        }
    uint64_t spill_copy_ns = fb_active ? mono_ns() - spill_start : 0;
    // Zero-page fast exit: an all-zero pool needs zero flash blocks and zero RAM as demand-zero anonymous.
    if (fb_active && nz_pages == 0) {
        syscall(__NR_munmap, t, n);
        fb_active = 0;
        long tr = syscall(__NR_mmap, NULL, n, PROT_READ | PROT_WRITE, PLAT_GUEST_MAP, -1, 0);
        t = tr == -1 ? MAP_FAILED : (uint8_t *)tr;
    }
    if (fb_active && nz_pages > 0) {
        // The guest gets a private snapshot. Subsequent writes are COW, never unmetered file writes.
        // If the second view fails, retain the source for the ordinary bitmap copy below.
        uint8_t *view = vkfb_mmap(NULL, n, MAP_PRIVATE, fb_fd, (uint64_t)fb_off);
        if (view == MAP_FAILED || syscall(__NR_mprotect, view, n, PROT_READ)) {
            if (view != MAP_FAILED) syscall(__NR_munmap, view, n);
            fb_abort = 1;
        }
        else { syscall(__NR_munmap, t, n); t = view; }
        (void)sync_file_range(fb_fd, (off64_t)fb_off, (off64_t)n, SYNC_FILE_RANGE_WRITE);
    }
    if (!s.fd_alias) unmap_placed(s.mem);   // the exported alias is replaced below before its independent driver map is freed
    // DM_VK_UNPLACE_REMAP=1 (experiment, off): map the memory again where the driver likes, so that the address the driver keeps is outside the guest range, then move the
    // pages in before the free (no hole, if the driver's free takes down only its last map). Checked after the free: a range the free took down anyway is [RED]
    void *elsewhere = NULL;
    if (!s.fd_alias && can_free && !fb_active && t != MAP_FAILED && VKA_ENV("DM_VK_UNPLACE_REMAP", 0) && (vk.vkMapMemory(V.dev, s.mem, 0, VK_WHOLE_SIZE, 0, &elsewhere) || !elsewhere)) elsewhere = NULL;
    if (!s.fd_alias && !elsewhere) seg_free(&s, can_free, fence);
    uint64_t release_end = copied ? mono_ns() : 0;
    // Open: from the driver's vkFreeMemory, which takes the range down (above), to this mremap the guest range has a hole, and another thread's mmap(NULL) (the driver's,
    // libc's malloc: calls this library does not see) could be given part of it. The window is the few microseconds between the two calls, and it cannot be closed here:
    // anything mapped into the range before the free (a reservation, these pages) is taken down by the free, and the free cannot wait until after (the bug above). What
    // is done: sw_hole_check reserves the range and says so ([RED]) when another mapping took part of it, which the mremap then replaces. A driver that keeps the range
    // reserved after an unmap with VK_MEMORY_UNMAP_RESERVE_BIT_EXT, as the extension specifies (the application owns the range from the unmap on), has no hole: the
    // mremap replaces that reservation. DM_VK_UNPLACE_REMAP is the experiment for a driver that does not (not yet tried on the phone)
    if (!s.fd_alias && t != MAP_FAILED) sw_hole_check(s.lo, n, can_free && !elsewhere, "giving back pool memory");
    if (t == MAP_FAILED) {
        if (fb_active) { fb_active = 0; fb_abort = 1; }
        VRED_ONCE("giving back pool memory %#lx+%#zx: no anonymous pages with its bytes: they are lost", (unsigned long)s.lo, n);
        sw_mmap_fixed(s.lo, n);
    } else {
        // Move t's PTEs directly over [s.lo, s.lo+n) in one atomic mremap: untouched zero pages stay demand-zero with zero second memcpy / page-fault storm.
        int moved = 0;
        if (!(fb_active && fb_abort) && VKA_ENV("DM_VK_UNPLACE_MREMAP", 1)) {
            long mr = syscall(__NR_mremap, t, n, n, MREMAP_MAYMOVE | MREMAP_FIXED, (void *)s.lo);
            if (mr == (long)s.lo) {
                if (fb_active) fb_moved = 1;
                else plat_mem_name_guest((void *)s.lo, n);
                moved = 1;
            }
        }
        if (!moved) {
            if (fb_active) { fb_active = 0; fb_abort = 1; }
            void *dst = sw_mmap_fixed(s.lo, n);
            if (dst == MAP_FAILED) {
                VRED_ONCE("giving back pool memory %#lx+%#zx: fixed map failed (errno %d)", (unsigned long)s.lo, n, errno);
            } else if (bm) {
                // Copy only non-zero page runs so zero pages stay uncommitted demand-zero in dst
                uint8_t *d = (uint8_t *)dst;
                size_t p = 0;
                while (p < npages) {
                    if (!(p & 7) && !bm[p >> 3]) { p += 8; continue; }
                    if (!(bm[p >> 3] & (1u << (p & 7)))) { p++; continue; }
                    size_t p0 = p++;
                    while (p < npages && (bm[p >> 3] & (1u << (p & 7)))) p++;
                    size_t off = p0 << 12, len = (p - p0) << 12;
                    if (off + len > n) len = n - off;
                    memcpy(d + off, t + off, len);
                }
            } else {
                memcpy(dst, t, n);
            }
            syscall(__NR_munmap, t, n);
        }
        if (bm != bm_local) free(bm);
    }
    if (s.fd_alias) seg_free(&s, can_free, fence);
    if (elsewhere) {
        vk.vkUnmapMemory(V.dev, s.mem); seg_free(&s, can_free, fence);
        if (msync((void *)s.lo, n, MS_ASYNC)) {   // the free took the range down after all: the bytes are lost
            static int nr; if (nr++ < 4) VRED("DM_VK_UNPLACE_REMAP: the driver's vkFreeMemory took down pool memory %#lx+%#zx after the anonymous pages moved in: the experiment fails on this driver (the bytes are lost)", (unsigned long)s.lo, n);
            sw_mmap_fixed(s.lo, n);
        } else { static int nl; if (!nl++) VLOG("DM_VK_UNPLACE_REMAP: pool memory %#lx+%#zx freed after the anonymous pages moved in, and the range stayed mapped", (unsigned long)s.lo, n); }
    }
    if (!fb_moved) {
        for (int k = 0; k < npr; k++) if (pr[k].prot >= 0 && pr[k].prot != (PROT_READ | PROT_WRITE)) sw_mprotect(pr[k].lo, pr[k].hi - pr[k].lo, pr[k].prot);
    }
    uint64_t restore_end = copied ? mono_ns() : 0;
    if (t != MAP_FAILED && nz_pages > 0 && n >= (1u << 20)) {
        int recent = 0;
        if (exact && can_free && !g_sw_fail && !s.fd_alias && !elsewhere &&
            VKA_ENV("DM_VK_RAM_NEXT", 1) && VKA_ENV("DM_VK_UNPLACE_REUSE", 1)) {
            pthread_mutex_lock(&g_unplace_hist_mu);
            recent = vkfb_warm_again(&g_unplace_hist, s.lo, s.hi, mono_ns(), band);
            pthread_mutex_unlock(&g_unplace_hist_mu);
        }
        if (fb_moved || !recent) (void)madvise((void *)s.lo, n, MADV_COLD);
    }
    if (held_pl) {
        if (fb_moved) {
            if (!fb_unplace_commit(s.lo, s.hi, (uint64_t)fb_off, (uint64_t)nz_pages * 4096ull, t0)) {
                // Defensive recovery (unreachable after vkfb_reserve under g_pl): convert back to anonymous before unlocking g_pl.
                vkfb_run rr[MAXRUN]; int nrr = 0;
                for (int k = 0; k < npr; k++) if (pr[k].prot >= 0 && (pr[k].prot & PROT_READ)) rr[nrr++] = (vkfb_run){pr[k].lo, pr[k].hi};
                prot_readonly(pr, npr);
                uint64_t c2 = 0; int l2 = 0;
                int r2 = vkfb_to_anon(fb_fd, (uint64_t)fb_off, s.lo, n, rr, nrr, &c2, &l2);
                if (!r2 || l2) plat_mem_name_guest((void *)s.lo, n);
                prot_apply(pr, npr);
                g_sw_fail = 1;
                if (!r2 || l2) fb_unplace_abort((uint64_t)fb_off, n, 0);
                fb_moved = 0;
            }
        } else if (fb_off >= 0) {
            fb_unplace_abort((uint64_t)fb_off, n, fb_abort && nz_pages > 0);
        }
    }
    if (fb_moved) for (int k = 0; k < npr; ++k) if (pr[k].prot != PROT_READ) sw_mprotect(pr[k].lo, pr[k].hi - pr[k].lo, pr[k].prot);
    swap_end_ok(t != MAP_FAILED && exact);
    swap_end();
    if (held_pl) pthread_mutex_unlock(&g_pl);
    uint64_t left = vka_mem_placed_bytes(NULL);
    uint64_t segment_end = mono_ns();
    double ms = (segment_end - t0) / 1e6;
    static int nlog, nslow;
    if (copied) {
        static _Atomic unsigned batches;
        unsigned id = atomic_fetch_add_explicit(&batches, 1, memory_order_relaxed) + 1;
        // Report only after swap_end. These disjoint wall times exclude the
        // batch's earlier worker drain, fence wait and sparse unbind.
        if (id <= 3 || !(id & 63) || (flow_ns >= 5000000 && id <= 256) ||
            (ms >= 5.0 && !(id & 7))) {
            VLOG("ASTRA REEF mode=%d FLOW #%u pages=%zu nonzero=%zu scan+copy=%.3f ms segment=%.3f ms"
                 " prot=%.3f setup=%.3f release=%.3f restore=%.3f tail=%.3f ms",
                 VKA_ENV("DM_VK_ASTRA_REEF", 1) == 1, id, npages, nz_pages, flow_ns / 1e6, ms,
                 (prot_end - t0) / 1e6, (copy_start - prot_end) / 1e6,
                 (release_end - copy_start - flow_ns) / 1e6, (restore_end - release_end) / 1e6,
                 (segment_end - restore_end) / 1e6);
        }
    }
    if (fb_moved) {
        static _Atomic unsigned nspill;
        unsigned id = atomic_fetch_add_explicit(&nspill, 1u, memory_order_relaxed);
        if (id < 8 || !(id & 63))
            VLOG("pool memory %#lx+%#zx given back as file-backed memory (%.1f/%.1f MiB non-zero, %.1f ms, %.2f GiB placed) ASTRA BULK=%d copy=%.3f ms",
                 (unsigned long)s.lo, n, nz_pages / 256.0, npages / 256.0, ms, left / 1073741824.0, spill_bulk, spill_copy_ns / 1e6);
    } else if (nlog < 8 || (ms >= 5.0 && nslow < 32)) {
        if (nlog < 8) nlog++; else nslow++;
        VLOG("pool memory %#lx+%#zx given back as anonymous memory (%.1f/%.1f MiB non-zero, %.1f ms, %.2f GiB placed)",
             (unsigned long)s.lo, n, nz_pages / 256.0, npages / 256.0, ms, left / 1073741824.0);
    }
}
typedef struct {
    uint64_t detached, drained, retired, restore;
    int piped;
    const char *reason;
} give_times;

static void unplace_all(segvec *v, int allow_spill, give_times *times) {
    if (times) times->detached = mono_ns();
    vka_worker_drain();
    if (times) times->drained = mono_ns();
    int vu_ok = !v->vu_oom;
    uint64_t fence = 0; int waited = -1;
    if (v->nvu > 0 || v->vp_flush || v->vu_oom) {
        fence = vka_fence_last();
        // Limit early submission to a detached pool with a real, queued GPU fence.
        // Both worker drains, CPU retirement and sparse completion precede release.
        const char *reason = NULL;
        if (!times || !allow_spill) reason = "other";
        else if (v->vu_oom) reason = "oom";
        else if (!v->nvu) reason = "flush";
        else if (!fence || !V.tl || V.tl_host) reason = "timeline";
        else if (!VKA_ENV("DM_VK_GIVEBACK_PIPE", 1)) reason = "off";
        // Virtual aliases can be remapped independently. Keep their full serial path.
        for (int i = 0; !reason && i < v->nvu; i++)
            if (v->vu[i].buf != g_direct_buf) reason = "virtual";
        int direct = !reason;
        if (direct && fence != vka_fence_queued()) reason = "not-queued";
        if (!reason && vka_gate_pending()) reason = "gate";
        uint64_t sval = 0;
        int submission = 0;
        vks_buf_req *reqs = NULL;
        if (!v->vu_oom && v->nvu > 0) {
            reqs = calloc((size_t)v->nvu, sizeof *reqs);
            if (reqs) {
                for (int i = 0; i < v->nvu; i++)
                    reqs[i] = (vks_buf_req){.buf = v->vu[i].buf, .at = v->vu[i].at, .n = v->vu[i].n, .mem = VK_NULL_HANDLE, .mem_off = 0};
                if (!reason) submission = vks_buf_unbind_submit(reqs, (uint32_t)v->nvu, fence, &sval, &reason);
            } else reason = "requests-oom";
        }
        waited = vka_wait_done(fence, vka_hang_ns()) && !vka_hung();
        if (times) { times->retired = mono_ns(); times->piped = submission; times->reason = reason; }
        if (submission) vu_ok = waited && submission > 0 && vks_wait_val(sval);
        else {
            int queued = waited && !v->vu_oom;
            if (queued && v->nvu > 0) queued = reqs && vks_buf_bind_batch(reqs, (uint32_t)v->nvu);
            vu_ok = queued && (direct ? vks_giveback_flush_wait() : vks_flush_wait());
        }
        free(reqs);
        if (!vu_ok) { static _Atomic int nr; if (atomic_fetch_add(&nr, 1) < 8) VRED("virtual pool unbind before freeing physical memory did not finish%s: keeping physical allocations", vka_hung() ? " (GPU hang)" : ""); }
    } else if (v->n > 0) {
        // Wait once for the entire batch of detached segments (already removed from g_sg before vka_worker_drain)
        fence = vka_fence_last();
        waited = vka_wait_done(fence, vka_hang_ns()) && !vka_hung();
    }
    if (times) {
        times->restore = mono_ns();
        if (!times->retired) times->retired = times->restore;
    }
    for (int i = 0; i < v->n; i++) { unplace(&v->s[i], vu_ok, waited, fence, allow_spill); pend_done(v->s[i].lo, v->s[i].hi); }
    free(v->vu); free(v->s); *v = (segvec){0};
}

// The segments one pool holds references on (by start)
typedef struct { uintptr_t *lo; int n, cap; } seglist;
static void sl_add(seglist *l, uintptr_t lo) { if (l->n == l->cap) { l->cap = l->cap ? l->cap * 2 : 2; l->lo = realloc(l->lo, (size_t)l->cap * sizeof *l->lo); } l->lo[l->n++] = lo; }
static int sl_has(const seglist *l, uintptr_t lo) { for (int i = 0; i < l->n; i++) if (l->lo[i] == lo) return 1; return 0; }
static int place_ref(uintptr_t lo, uintptr_t hi, VkDeviceSize *grow, seglist *l, uint8_t discard_ok) { if (!place(lo, hi, grow, discard_ok)) return 0; sl_add(l, lo); return 1; }
// Make [lo, hi) GPU-visible: segments over what no segment covers yet, references on the ones that do, all listed in l. 0 = some part is not placed. Caller holds g_pl
// (so the table changes under no one else here: it is read without g_rw, and written under it), except while pend_wait waits: then the step starts again at a.
// A segment l lists already (a pool placed by parts holds its earlier parts there) takes no second reference
static int cover(uintptr_t lo, uintptr_t hi, seglist *l, uint8_t gpu_only) {
    int ok = 1;
    for (uintptr_t a = lo; a < hi;) {
        int k = sg_find(a);
        if (k >= 0 && a < g_sg[k].hi) {
            if (!sl_has(l, g_sg[k].lo)) { if (!lock_whole()) pthread_rwlock_wrlock(&g_rw); g_sg[k].refs++; if (!gpu_only) g_sg[k].discard_ok = 0; if (!lock_whole()) pthread_rwlock_unlock(&g_rw); sl_add(l, g_sg[k].lo); }
            a = g_sg[k].hi; continue;
        }
        uintptr_t e = k + 1 < g_nsg && g_sg[k + 1].lo < hi ? g_sg[k + 1].lo : hi;   // the gap up to the next segment
        VkDeviceSize grow = 0;
        if (pend_wait(a, e)) continue;
        uint8_t seg_disc = (uint8_t)(gpu_only && a == lo && e == hi);
        if (place_ref(a, e, &grow, l, seg_disc)) { a = e; continue; }
        if (grow) {   // the driver wants more than the gap: take the bytes after it too, when nothing placed is there
            uintptr_t g = a + ((grow + pg_align() - 1) & ~(VkDeviceSize)(pg_align() - 1));
            if (k + 1 >= g_nsg || g_sg[k + 1].lo >= g) { if (pend_wait(a, g)) continue; if (place_ref(a, g, NULL, l, 0)) { a = g; continue; } }
            VRED("pool memory %#lx+%#lx: the driver wants %llu bytes, which would overlap placed memory: not placed", (unsigned long)a, (unsigned long)(e - a), (unsigned long long)grow);
            ok = 0; a = e; continue;
        }
        uintptr_t piece = V.max_alloc ? (uintptr_t)V.max_alloc & ~(pg_align() - 1) : 0;
        if (piece && e - a > piece) {   // larger than one allocation can be: pieces of maxMemoryAllocationSize (a lookup answers within one piece)
            VLOG("pool memory %#lx+%#lx is larger than one allocation: placed in pieces of %lu MiB", (unsigned long)a, (unsigned long)(e - a), (unsigned long)(piece >> 20));
            for (uintptr_t b = a; b < e; b += piece) ok &= place_ref(b, b + piece < e ? b + piece : e, NULL, l, 0);
            a = e; continue;
        }
        ok = 0; a = e;
    }
    return ok;
}
// Drop a pool's references; segments no pool needs any more are given back. Caller holds g_pl and g_rw for writing
static void uncover(seglist *l, segvec *v) {
    for (int j = 0; j < l->n; j++) { int k = sg_find(l->lo[j]); if (k >= 0 && g_sg[k].lo == l->lo[j] && --g_sg[k].refs <= 0) detach(k, v); }
    free(l->lo); *l = (seglist){0};
}

// Without placed maps (an emulator's driver), host memory the GPU sees: one allocation of the guest type mapped wherever the driver maps it, entered as a segment at that address.
// For the selftest only (a game's pools must sit at their own addresses); it stays for the process's life
void *vka_mem_mapped(size_t n) {
    if (!vka_init()) return NULL;
    seg_t s = {.refs = 1 << 30, .cpu_mapped = 1}; void *p = NULL; VkMemoryRequirements mr;
    if (!(s.buf = seg_buffer(n))) return NULL;
    vk.vkGetBufferMemoryRequirements(V.dev, s.buf, &mr);
    VkMemoryAllocateFlagsInfo af = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = V.bda ? &af : NULL, .allocationSize = mr.size, .memoryTypeIndex = V.guest_type};
    if (V.guest_type == UINT32_MAX || !(mr.memoryTypeBits >> V.guest_type & 1) || vk.vkAllocateMemory(V.dev, &ai, NULL, &s.mem) || vk.vkBindBufferMemory(V.dev, s.buf, s.mem, 0)
        || vk.vkMapMemory(V.dev, s.mem, 0, VK_WHOLE_SIZE, 0, &p)) { vk.vkDestroyBuffer(V.dev, s.buf, NULL); if (s.mem) vk.vkFreeMemory(V.dev, s.mem, NULL); return NULL; }
    memset(p, 0, n);
    s.lo = (uintptr_t)p; s.hi = s.lo + n;
    if (V.bda) { VkBufferDeviceAddressInfo bdi = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = s.buf}; s.bda = vk.vkGetBufferDeviceAddress(V.dev, &bdi); }
    pthread_mutex_lock(&g_pl); pthread_rwlock_wrlock(&g_rw); sg_insert(&s); pthread_rwlock_unlock(&g_rw); pthread_mutex_unlock(&g_pl);
    return p;
}

// The host gives [lo, hi) back (heap shrink, UnmapPhysicalMemory). Pools live there are a game error: their segments are given back first (logged), then the host's own release runs
static void lazy_release_note(uintptr_t lo, uintptr_t hi);
int vka_mem_release(uintptr_t lo, uintptr_t hi) {
    if (!vka_ok() || hi <= lo) return 0;
    segvec v = {0};
    pthread_mutex_lock(&g_pl); pthread_rwlock_wrlock(&g_rw);
    int k = sg_find(lo); if (k < 0 || g_sg[k].hi <= lo) k++;
    while (k < g_nsg && g_sg[k].lo < hi) {
        if (!g_sg[k].cpu_mapped) { k++; continue; }
        static _Atomic int nred; if (atomic_fetch_add(&nred, 1) < 8) VRED("guest memory %#lx+%#lx is given back under live pool memory %#lx+%#lx: that memory leaves the GPU", (unsigned long)lo, (unsigned long)(hi - lo), (unsigned long)g_sg[k].lo, (unsigned long)(g_sg[k].hi - g_sg[k].lo));
        g_sg[k].discard_ok = 0;   // partial guest release must never discard bytes outside [lo, hi)
        detach(k, &v);
    }
    pthread_rwlock_unlock(&g_rw); pthread_mutex_unlock(&g_pl);
    unplace_all(&v, 0, NULL);
    lazy_release_note(lo, hi);   // pools not placed yet (DM_VK_PLACE_LAZY) over the range: their storage leaves the guest too
    fb_gone(lo, hi, 0);          // file-backed pieces there: dropped (the host maps fresh pages over the range next)
    return 0;
}

// The segments this thread found, by address block (the draws look up their vertex and uniform buffers, ~10 lookups a draw): valid while g_sg_gen stands.
// A segment is unplaced only after the last fence reserved has completed (unplace), so one still in a cache that the generation has not caught yet is not freed under
// a submission that uses it
enum { NLC = 1024 };   // direct-mapped by 64 KiB block of the address: the level's ~8,000 draws read buffers in ~1,000 segments
typedef struct { uint64_t gen; seg_t s[NLC]; } lcache;
static __thread lcache *t_lc;
// The recording thread's cache outside TLS: a __thread variable of a dlopen'ed library is reached through the dynamic TLS descriptor resolver at every access, and the
// lookups run ~10 times a draw (profile p2: the lookup 8 % of the replay thread, the resolver in it). The first thread that records a submission (vka_mem_rec_thread) owns it
// for the life of the process; any other thread keeps its own TLS cache, so the global one is only ever touched by its owner (DM_VK_LC_GLOBAL=0: TLS for every thread)
static lcache g_rlc; static _Atomic(void *) g_rlc_tp;
void vka_mem_rec_thread(void) {
    void *tp = __builtin_thread_pointer(), *none = NULL;
    if (!atomic_load_explicit(&g_rlc_tp, memory_order_relaxed) && VKA_ENV("DM_VK_LC_GLOBAL", 1)) atomic_compare_exchange_strong(&g_rlc_tp, &none, tp);
}
static const seg_t *lookup(uintptr_t a, seg_t *tmp) {   // the segment holding a, or NULL
    lcache *c;
    if (__builtin_thread_pointer() == atomic_load_explicit(&g_rlc_tp, memory_order_relaxed)) c = &g_rlc;
    else { c = t_lc; if (!c) c = t_lc = calloc(1, sizeof *c); }
    uint64_t gen = atomic_load_explicit(&g_sg_gen, memory_order_acquire);
    seg_t *e = c ? &c->s[(a >> 16) & (NLC - 1)] : NULL;
    if (e && c->gen == gen && a >= e->lo && a < e->hi) return e;
    if (pthread_rwlock_tryrdlock(&g_rw)) {   // contended: a table edit (or, under DM_VK_MEM_LOCK_WHOLE, a placement) holds it
        uint64_t t0 = mono_ns(); pthread_rwlock_rdlock(&g_rw);
        atomic_fetch_add_explicit(c == &g_rlc ? &g_lkw_rec_ns : &g_lkw_oth_ns, mono_ns() - t0, memory_order_relaxed);
    }
    gen = atomic_load_explicit(&g_sg_gen, memory_order_relaxed);
    int i = sg_find(a); const seg_t *r = NULL;
    if (i >= 0 && a < g_sg[i].hi) {
        *tmp = g_sg[i]; r = tmp;
        if (c) { if (c->gen != gen) { memset(c->s, 0, sizeof c->s); c->gen = gen; } *e = g_sg[i]; }
    }
    pthread_rwlock_unlock(&g_rw);
    return r;
}
int vka_addr(uint64_t addr, uint64_t len, VkBuffer *buf, VkDeviceSize *off, VkDeviceAddress *bda) {
    seg_t tmp; const seg_t *g = lookup((uintptr_t)addr, &tmp);
    int ok = g && addr + len <= g->hi;
    if (ok) { if (buf) *buf = g->buf; if (off) *off = g->boff + (addr - g->lo); if (bda) *bda = g->bda ? g->bda + (addr - g->lo) : 0; }
    return ok;
}

// Diagnostics (DM_VK_NANSCAN): the segment holding addr and its neighbours
void vka_mem_describe(uint64_t addr, char *out, size_t n) {
    pthread_rwlock_rdlock(&g_rw);
    int i = sg_find((uintptr_t)addr); size_t o = 0;
    o += (size_t)snprintf(out + o, n - o, "%d segments; ", g_nsg);
    for (int k = i - 1; k <= i + 1 && o < n; k++) if (k >= 0 && k < g_nsg)
        o += (size_t)snprintf(out + o, n - o, "%s[%#lx-%#lx refs %d mem %#llx] ", k == i ? "*" : "", (unsigned long)g_sg[k].lo, (unsigned long)g_sg[k].hi, g_sg[k].refs, (unsigned long long)(uintptr_t)g_sg[k].mem);
    pthread_rwlock_unlock(&g_rw);
}
uint64_t vka_addr_run(uint64_t addr, uint64_t len, VkBuffer *buf, VkDeviceSize *off) {
    seg_t tmp; const seg_t *g = lookup((uintptr_t)addr, &tmp); uint64_t n = 0;
    if (g) { n = g->hi - addr; if (n > len) n = len; *buf = g->buf; *off = g->boff + (addr - g->lo); }
    return n;
}

uint64_t nvn_sparse_run(uint64_t addr, uint64_t len, uint64_t *physical);
uint64_t vka_gpu_addr_run(uint64_t addr, uint64_t len, VkBuffer *buf, VkDeviceSize *off) {
    uint64_t run = vka_addr_run(addr, len, buf, off);
    if (run || !len) return run;
    uint64_t physical;
    uint64_t mapped = nvn_sparse_run(addr, len, &physical);
    if (!mapped) return 0;
    mtl_pool_need((const void *)(uintptr_t)physical, mapped, "a buffer in an NVN virtual pool");
    run = vka_addr_run(physical, mapped, buf, off);
    static _Atomic int logged;
    if (!atomic_exchange(&logged, 1)) VLOG("virtual pool buffer %#llx resolves to %#llx (%llu of %llu bytes placed)",
                                           (unsigned long long)addr, (unsigned long long)physical, (unsigned long long)run, (unsigned long long)mapped);
    return run;
}
int vka_gpu_addr(uint64_t addr, uint64_t len, VkBuffer *buf, VkDeviceSize *off) {
    return len != 0 && vka_gpu_addr_run(addr, len, buf, off) == len;
}

// Raw global memory's sink (dmsh_abi.h DMSH_GMEM_MAP_*, entry 0's words 6 and 7; vk_android_spv.py gmem_sink): the device address of a buffer of its own that the library's
// branchless helpers load from and store to when an address lies in no pool, so such an access touches no guest memory (the translator's helpers skipped it in a branch).
// The buffer is 16 KiB, the sink the 8 KiB-aligned address in it. Made once; 0 without buffer device addresses or when it could not be made (logged)
uint64_t vka_mem_sink(void) {
    static uint64_t bda; static int tried;
    if (tried || !V.bda) return bda;
    tried = 1;
    VkBuffer b; VkDeviceMemory mem; VkMemoryRequirements mr;
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 2 * VKA_GMEM_SINK_ALIGN, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
    if (vk.vkCreateBuffer(V.dev, &bi, NULL, &b)) { VRED("raw global memory sink: vkCreateBuffer failed"); return 0; }
    vk.vkGetBufferMemoryRequirements(V.dev, b, &mr);
    uint32_t t = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    if (t == UINT32_MAX) t = vka_mem_type(mr.memoryTypeBits, 0, 0);
    VkMemoryAllocateFlagsInfo af = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &af, .allocationSize = mr.size, .memoryTypeIndex = t};
    if (t == UINT32_MAX || vk.vkAllocateMemory(V.dev, &ai, NULL, &mem)) { VRED("raw global memory sink: no memory"); vk.vkDestroyBuffer(V.dev, b, NULL); return 0; }
    vk.vkBindBufferMemory(V.dev, b, mem, 0);
    VkBufferDeviceAddressInfo bdi = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = b};
    bda = vka_gmem_sink_at(vk.vkGetBufferDeviceAddress(V.dev, &bdi));   // 8 KiB aligned inside the buffer: its low word never reads as a hint (vka_gmem.h)
    return bda;   // (kept for the process's life)
}

// The placed segments in address order (raw global memory's table, vka_draw.c gmem_map): at most max, the count returned
int vka_mem_chunks(uint64_t *lo, uint64_t *hi, uint64_t *bda, int max) {
    pthread_rwlock_rdlock(&g_rw);
    int n = 0; for (int i = 0; i < g_nsg && n < max; i++) if (g_sg[i].bda) { lo[n] = g_sg[i].lo; hi[n] = g_sg[i].hi; bda[n] = g_sg[i].bda; n++; }
    if (n == max && n < g_nsg) VRED_ONCE("more than %d placed segments: raw global memory sees the first %d", max, max);
    pthread_rwlock_unlock(&g_rw);
    return n;
}

// ---------- Pools ----------
// A pool becomes placed memory when the GPU is first given an address in it (mtl_pool_need: a buffer made on it, its buffer address, a texture's address, a linear texture,
// whose GPU content is copied back into the storage), not when the game makes it. Until then it stays anonymous guest memory, committed page by page as the CPU writes it:
// the replay reads textures from guest memory on the CPU (uploads into images of their own), and NVN hands the GPU no other address of a pool. Mario Kart World 1.8.0 makes
// 4,641 MiB of pools before its first frame, of which 765 MiB hold anything that is not zero: a 2.37 GiB texture heap that holds 349 MiB of textures and no buffer,
// 1,183 MiB of physical pools (GPU_NO_ACCESS) that only back virtual pools, 371 MiB of CPU_NO_ACCESS texture pools; placed at Initialize, all of it was committed
// (docs/reference/memory.md "Placed pools commit what the game only reserved"). DM_VK_PLACE_LAZY=0 places every pool at Initialize, as before.
// Large pools are placed by parts (vka_place.h): a pool of at least DM_VK_PLACE_PART_MB (1024; 0 = whole pools, as before) becomes placed memory granule by granule
// (DM_VK_PLACE_GRANULE_MB, 16, counted from the pool's start): the granules the GPU is given an address in, not the whole pool. Pokemon Pokopia makes a 3.4 GiB pool
// before its first frame and gives the GPU a buffer 38 MiB into it: placed whole, its 3.4 GiB of driver memory (committed when allocated) and the rest made the low-memory
// killer end the game before its first frame. NVN gives the GPU an address only by a buffer, a texture or the pool's own address (which places the rest of the pool),
// so a granule no buffer or texture lies in is one the GPU is never sent to. A range given to the GPU across a granule placed earlier and one placed now lies in two
// segments, and lookups over the whole range would fail there (vka_addr: index buffers, indirect arguments, storage buffers): the segments are joined into one at the
// replay's next submission (Joining parts, below)
typedef struct { uintptr_t mem; uint64_t size; seglist segs; int lazy, part; uint64_t id, pbytes; uint32_t nparts, nspan; uint64_t *gmap; uint8_t gpu_only; } pool_ent;   // gmap: a pool placed by parts, one bit a granule placed (under g_pmu)   // lazy: 1 not (wholly) placed yet, 2 being placed (mtl_pool_need); part: placed by parts (pbytes placed so far, in nparts placements); id: unique (two pools may share a start); gpu_only: CPU_NO_ACCESS or PHYSICAL >= 1 MiB aligned pool
static pool_ent *g_pool; static int g_npool, g_poolcap;
static pthread_mutex_t g_pmu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_lzcv = PTHREAD_COND_INITIALIZER;   // g_lzcv: a placement by mtl_pool_need ended
static _Atomic int g_nlazy; static uint64_t g_lazy_bytes, g_pool_id;   // pools not (wholly) placed yet and their bytes not placed (g_lazy_bytes, g_pool_id under g_pmu)
static _Atomic uint64_t g_lzgen = 1;   // bumped when a pool not placed yet comes (mtl_pool_add): mtl_pool_need's per-thread record of ranges with nothing left to place holds while it stands
static int lazy_on(void) { static int v = -1; if (v < 0) { v = VKA_ENV("DM_VK_PLACE_LAZY", 1) != 0; if (!v) VLOG("DM_VK_PLACE_LAZY=0: every memory pool is placed when it is made"); } return v; }
// The default is 1024, or the profile's low_ram_place_part_mb on a low-RAM device (vka_lowram.h)
static uint64_t part_min(void) {
    static int64_t v = -1;
    if (v < 0) {
        int lr = vka_low_ram_place_part_mb();
        v = (int64_t)VKA_ENV("DM_VK_PLACE_PART_MB", lr ? lr : 1024) << 20; if (v < 0) v = 0;
        if (!v) VLOG("DM_VK_PLACE_PART_MB=0: every memory pool is placed whole");
        else if (lr && v == (int64_t)lr << 20) VLOG("memory pools of %d MiB or more are placed by parts (the profile's low_ram_place_part_mb on a low-RAM device)", lr);
    }
    return (uint64_t)v;
}
static uint64_t part_gran(void) {
    static int64_t v = -1;
    if (v < 0) { int64_t m = VKA_ENV("DM_VK_PLACE_GRANULE_MB", 16); if (m < 1) m = 1; v = m << 20; uintptr_t al = pg_align(); v = (v + (int64_t)al - 1) & ~(int64_t)(al - 1); }
    return (uint64_t)v;
}
static int can_place(uint64_t size) { return size && vka_ok() && placed_on() && (V.placed || V.fd_alias); }
// Place [mem, mem+size) (page aligned out): its segments into *l (which may list some already: they take no second reference). Caller holds g_pl. *lg: the placed total
// crossed a 256 MiB step since the last line (*tot). *mine: the bytes this call placed
static int place_pool(uintptr_t mem, uint64_t size, seglist *l, int *lg, uint64_t *tot, uint64_t *mine_out, uint8_t gpu_only) {
    uintptr_t al = pg_align(), lo = mem & ~(al - 1), hi = (mem + size + al - 1) & ~(al - 1);
    uint8_t disc_ok = (uint8_t)(gpu_only && lo == mem && hi == mem + size && size >= (1u << 20));
    if (lock_whole()) pthread_rwlock_wrlock(&g_rw);
    // The placement's own time and bytes: from here (not the wait for another placement), less the time cover waited for give-backs (pend_wait, which lets other
    // placements run: their bytes are theirs)
    uint64_t b0 = t_place_bytes, tw = mono_ns(); t_pend_ns = 0;
    int placed = cover(lo, hi, l, disc_ok); *tot = g_placed_bytes;
    uint64_t mine = t_place_bytes - b0, waitns = t_pend_ns;
    if (*tot >= g_placed_logged + (256ull << 20) || *tot + (256ull << 20) <= g_placed_logged) { g_placed_logged = *tot; *lg = 1; }
    if (lock_whole()) pthread_rwlock_unlock(&g_rw);
    if (mine) { atomic_fetch_add(&g_place_bytes, mine); atomic_fetch_add(&g_place_n, 1); }
    atomic_fetch_add(&g_place_ns, mono_ns() - tw - waitns);
    if (mine_out) *mine_out = mine;
    return placed;
}
static void placed_line(uint64_t tot) {
    pthread_mutex_lock(&g_pmu); int n = g_npool, nl = atomic_load(&g_nlazy), np = 0; uint64_t lb = g_lazy_bytes;
    for (int i = 0; i < g_npool; i++) if (g_pool[i].lazy && g_pool[i].pbytes) np++;
    pthread_mutex_unlock(&g_pmu);
    VLOG("%.2f GiB of memory pools is placed Vulkan memory (%d pools whole, %d by parts; %d pools, %.2f GiB not placed: no GPU address taken in them yet)", tot / 1073741824.0, n - nl, np, nl, lb / 1073741824.0);
}
static void maps_start(void);
static void rss_start(void);
void mtl_pool_add_ex(const void *mem, uint64_t size, int gpu_only) {
    vka_init(); swap_hooks(); maps_start(); rss_start();
    uintptr_t al = pg_align();
    uint8_t go = (uint8_t)(gpu_only && size >= (1u << 20) && (((uintptr_t)mem | (uintptr_t)size) & (al - 1)) == 0);
    int placed = 0, lg = 0, lazy = 0, part = 0; uint64_t t0 = mono_ns(), tot = 0; seglist l = {0};
    if (can_place(size) && lazy_on()) {
        lazy = 1; part = vkp_by_parts(size, part_min(), part_gran());
        if (!go) {
            // A lazy CPU-visible pool overlapping an existing GPU-only segment must clear discard_ok
            // immediately, before the earlier pool can finalize and discard shared pages.
            uintptr_t alo = (uintptr_t)mem & ~(al - 1), ahi = ((uintptr_t)mem + size + al - 1) & ~(al - 1);
            pthread_mutex_lock(&g_pl); pthread_rwlock_wrlock(&g_rw);
            int k = sg_find(alo); if (k < 0 || g_sg[k].hi <= alo) k++;
            while (k < g_nsg && g_sg[k].lo < ahi) { g_sg[k].discard_ok = 0; k++; }
            pthread_rwlock_unlock(&g_rw); pthread_mutex_unlock(&g_pl);
        }
    }
    else if (can_place(size)) { pthread_mutex_lock(&g_pl); placed = place_pool((uintptr_t)mem, size, &l, &lg, &tot, NULL, go); pthread_mutex_unlock(&g_pl); }
    else placed = vka_addr((uintptr_t)mem, size, NULL, NULL, NULL);   // the selftest's mapped allocation
    pthread_mutex_lock(&g_pmu);
    if (g_npool == g_poolcap) { g_poolcap = g_poolcap ? g_poolcap * 2 : 64; g_pool = realloc(g_pool, (size_t)g_poolcap * sizeof *g_pool); }
    g_pool[g_npool++] = (pool_ent){(uintptr_t)mem, size, l, lazy, part, ++g_pool_id, 0, 0, 0, part ? calloc((size_t)(size / part_gran() / 64 + 1), 8) : NULL, go};
    if (lazy) { atomic_fetch_add(&g_nlazy, 1); g_lazy_bytes += size; atomic_fetch_add(&g_lzgen, 1); }
    static int nlog; int first = nlog++ < 8;
    pthread_mutex_unlock(&g_pmu);
    if (lazy) {
        static _Atomic int once, oncep;
        if (!atomic_exchange(&once, 1)) VLOG("memory pool %p+%#llx: placed when the GPU is first given an address in it (DM_VK_PLACE_LAZY)", mem, (unsigned long long)size);
        if (part && !atomic_exchange(&oncep, 1)) VLOG("memory pool %p+%#llx: placed by parts of %llu MiB, those the GPU is given an address in (pools of %llu MiB and more; DM_VK_PLACE_PART_MB, DM_VK_PLACE_GRANULE_MB)",
                                                      mem, (unsigned long long)size, (unsigned long long)(part_gran() >> 20), (unsigned long long)(part_min() >> 20));
        return;
    }
    VkDeviceAddress bda = 0; vka_addr((uintptr_t)mem, 1, NULL, NULL, &bda);
    if (!placed) { static _Atomic int nred; if (size && atomic_fetch_add(&nred, 1) < 8) VRED("memory pool %p+%#llx is not in placed memory: the GPU does not see it", mem, (unsigned long long)size); }
    else if (first) VLOG("memory pool %p+%#llx placed at device address %#llx (%.1f ms)", mem, (unsigned long long)size, (unsigned long long)bda, (mono_ns() - t0) / 1e6);
    if (lg) placed_line(tot);
}
void mtl_pool_add(const void *mem, uint64_t size) { mtl_pool_add_ex(mem, size, 0); }
// The GPU is given [addr, addr+len) (why: by what): every pool not placed yet that overlaps it is placed now, whole (its other addresses follow from this one), or, for a
// pool placed by parts, the granules [addr, addr+len) touches. Returns once they are placed, also when another thread is placing one of them
// Ranges a thread asked for with nothing left to place (no pool not placed yet overlaps them, or the parts they touch are placed), while g_lzgen stands (direct-mapped by
// 64 KiB block): the asks that keep missing one placed segment (a buffer past its pool's end, one across two segments, a buffer of a sparse virtual pool) skip the scan of every pool
enum { NNEG = 64, NDONE = 8 };
// [a, e) of pool p (placed by parts) lies in granules all placed already: nothing to place, and no wait for a placement of another part (caller holds g_pmu)
static int parts_placed(const pool_ent *p, uintptr_t a, uintptr_t e) {
    if (!p->gmap) return 0;
    uint64_t g = part_gran(), s = a > p->mem ? a - p->mem : 0, t = (e < p->mem + p->size ? e : p->mem + p->size) - p->mem;
    if (t <= s) return 1;
    for (uint64_t k = s / g; k <= (t - 1) / g; k++) if (!(p->gmap[k >> 6] >> (k & 63) & 1)) return 0;
    return 1;
}
static void parts_mark(pool_ent *p, uintptr_t lo, uintptr_t hi) {   // caller holds g_pmu
    if (!p->gmap || hi <= lo) return;
    uint64_t g = part_gran();
    for (uint64_t k = (lo - p->mem) / g; k <= (hi - 1 - p->mem) / g; k++) p->gmap[k >> 6] |= 1ull << (k & 63);
}
// Joining parts. A range the GPU is given across a part placed earlier and one placed now lies in two segments (two VkDeviceMemory, two VkBuffers, device addresses
// that do not follow on), and lookups that need it in one piece fail: an index buffer or indirect arguments skip the draw, a storage buffer is cut at the first
// segment's end. Pokemon Pokopia's 3.4 GiB pool met it about once a run, and four draws a frame skipped for an index buffer in it 168 s in were a Pokemon with missing
// textures (v0.2.6). So the ask that makes such a range (mtl_pool_need) queues its segments to be joined: one new allocation over all of them, mapped placed over their
// range with their bytes, and the old ones freed. The join cannot be made where the ask is: the GPU may still read or write the old memory (a write after the copy
// would be lost, a CPU write after the swap unseen by work recorded before it), and the replay thread may be recording commands that name the old buffers. So it is
// made on the replay thread at the start of a submission (vka_mem_join_due from vka_rp_sub_begin), where nothing recorded is held back (every part, submission and
// upload batch was handed to the queue: commits are synchronous, the upload batch is flushed first) and the queue is waited idle. The game reaches the new range
// only by the buffer it just made, and its commands that name it come in a later submission, which begins with the join. Every cache of segment handles or device
// addresses (the lookup caches, raw global memory's table, the descriptor memo) is keyed by the table's generation, which the join bumps.
// Not taken: VK_EXT_map_memory_placed maps one allocation at one address, so a segment cannot grow in place; a sparse buffer over the whole pool (one VkBuffer, its
// parts bound granule by granule) needs sparseResidencyBuffer and queue binds ordered with the replay, which the drivers in use do not all have; copying the range into
// scratch for each draw would need render passes broken for the copy and still leave storage buffers written across the parts.
// Cost: a wait for the queue once per submission that has joins to make (they are rare: the parts are 16 MiB granules and most buffers are small), and for a moment the
// joined bytes twice (the new allocation before the old ones are freed): at most DM_VK_PLACE_JOIN_MB (256) a join; a larger run stays in parts ([RED], as before;
// 0 = no joins). Only segments the pool alone holds are joined (a segment shared with another pool keeps its own memory). Pools placed whole after parts are not
// joined either (a whole-pool ask: every range across the parts' ends; their bytes would be the whole pool twice)
enum { NJOIN = 32 };
static struct { uint64_t id; uintptr_t a, e; const char *why; } g_join[NJOIN];   // the asks across parts, by pool (under g_pmu)
static int g_njoin; static _Atomic int g_join_n;   // (g_join_n: the count, read without the lock by vka_mem_join_due)
static uint64_t join_cap(void) { static int64_t v = -1; if (v < 0) { v = (int64_t)VKA_ENV("DM_VK_PLACE_JOIN_MB", 256) << 20; if (v < 0) v = 0; if (!v) VLOG("DM_VK_PLACE_JOIN_MB=0: parts of a pool that a range given to the GPU lies across are not joined"); } return (uint64_t)v; }
static int join_queue(uint64_t id, uintptr_t a, uintptr_t e, const char *why) {   // caller holds g_pmu; 0 = not queued
    for (int j = 0; j < g_njoin; j++) if (g_join[j].id == id && g_join[j].a == a && g_join[j].e == e) return 1;   // (queued already)
    if (!join_cap() || g_njoin == NJOIN) return 0;
    g_join[g_njoin++] = (typeof(g_join[0])){id, a, e, why}; atomic_store(&g_join_n, g_njoin);
    return 1;
}
typedef struct { uint64_t gen; uintptr_t a, e; int join; } negent;   // join, 1 = the recorded ask was a joining one (vka_place.h vkp_neg_hit)
static __thread negent t_neg[NNEG];
// [a, e) lies in parts of pool *p that were all placed by earlier asks (a buffer made over two parts that two other buffers placed): no placement, but it may lie across
// two of them as well. Called without the locks
static void join_placed(const pool_ent *p, uintptr_t a, uintptr_t e, const char *why) {
    uintptr_t sa = a > p->mem ? a : p->mem, se = e < p->mem + p->size ? e : p->mem + p->size;
    if (se <= sa || vka_addr(sa, se - sa, NULL, NULL, NULL)) return;
    pthread_mutex_lock(&g_pmu); int q = join_queue(p->id, sa, se, why); pthread_mutex_unlock(&g_pmu);
    static _Atomic int n; int k = atomic_fetch_add(&n, 1);
    if (q && (k < 4 || !(k & 63))) VLOG("memory pool %#lx+%#llx (placed by parts): the GPU is given %#lx+%#lx (%s) across parts placed earlier: they are joined into one at the replay's next submission",
                                        (unsigned long)p->mem, (unsigned long long)p->size, (unsigned long)a, (unsigned long)(e - a), why);
    else if (!q && k < 8) VRED("memory pool %#lx+%#llx (placed by parts): the GPU is given %#lx+%#lx (%s) across parts placed earlier, which are not joined (%s): lookups over the whole range fail (draws that need it in one piece are skipped)",
                               (unsigned long)p->mem, (unsigned long long)p->size, (unsigned long)a, (unsigned long)(e - a), why, join_cap() ? "more than 32 joins waiting" : "DM_VK_PLACE_JOIN_MB=0");
}
// Placed for the GPU, joined only for one that needs the range in one piece. A texture's own storage is never looked up in one piece
// (vka_tex.c reads it on the CPU through staging; raw global memory finds each address's segment on its own; a linear texture's write-back and a buffer texture ask for
// themselves, hle_nvn.c), so its ask places the parts and queues no join: Kirby and the Forgotten Land's 1.4 GiB shader-code pool grew one segment to 352 MiB by
// joins for textures, each join longer than the last (17 to 84 ms of a frame), until one more was past DM_VK_PLACE_JOIN_MB and refused ([RED] ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¦ which are not joined).
// A command that names an address in the range still asks with join (mtl_pool_need), and joins its own range then
static void pool_need(const void *addr, uint64_t len, const char *why, int join);
void mtl_pool_need(const void *addr, uint64_t len, const char *why) { pool_need(addr, len, why, 1); }
void mtl_pool_place(const void *addr, uint64_t len, const char *why) { pool_need(addr, len, why, 0); }
static void pool_need(const void *addr, uint64_t len, const char *why, int join) {
    if (!atomic_load_explicit(&g_nlazy, memory_order_relaxed)) return;
    uintptr_t a = (uintptr_t)addr, e = a + (len ? len : 1);
    if (e < a) e = UINTPTR_MAX;
    if (vka_addr(a, e - a, NULL, NULL, NULL)) return;   // placed already (the common case: one lookup, cached per thread)
    negent *ng = &t_neg[(a >> 16) & (NNEG - 1)];
    uint64_t gen = atomic_load_explicit(&g_lzgen, memory_order_acquire);
    if (vkp_neg_hit(ng->gen, ng->a, ng->e, ng->join, gen, a, e, join)) return;   // a record left by mtl_pool_place does not answer a joining ask
    uint64_t done[NDONE]; int ndone = 0;   // pools placed by parts this call has placed its part of (each is still not wholly placed: the scan skips it)
    for (;;) {
        pthread_mutex_lock(&g_pmu);
        int k = -1, busy = 0; pool_ent cp = {0};   // cp: a pool whose parts [a, e) lies in are all placed (one segment, or a join to queue)
        for (int i = 0; i < g_npool; i++) if (g_pool[i].lazy && g_pool[i].mem < e && a < g_pool[i].mem + (g_pool[i].size ? g_pool[i].size : 1)) {
            int skip = 0; for (int j = 0; j < ndone; j++) if (done[j] == g_pool[i].id) skip = 1;
            if (skip) continue;
            if (parts_placed(&g_pool[i], a, e)) { if (!cp.id && g_pool[i].lazy == 1) cp = g_pool[i]; continue; }
            if (g_pool[i].lazy == 2) busy = 1; else { k = i; break; }
        }
        if (k < 0 && busy) { pthread_cond_wait(&g_lzcv, &g_pmu); pthread_mutex_unlock(&g_pmu); continue; }
        if (k < 0) { *ng = (negent){gen, a, e, join}; pthread_mutex_unlock(&g_pmu); if (cp.id && join) join_placed(&cp, a, e, why); return; }   // (gen read before the scan: a pool added since bumped it)
        if (ndone == NDONE) { pthread_mutex_unlock(&g_pmu); static _Atomic int nr; if (!atomic_fetch_add(&nr, 1)) VRED("the GPU is given %#lx+%#lx across more than %d memory pools placed by parts: the rest is not placed", (unsigned long)a, (unsigned long)(e - a), NDONE); return; }
        pool_ent pe = g_pool[k]; g_pool[k].lazy = 2;
        pthread_mutex_unlock(&g_pmu);
        uint64_t plo = pe.mem, phi = pe.mem + pe.size;
        int whole = !(pe.part && vkp_part(pe.mem, pe.size, a, e, part_gran(), &plo, &phi));
        seglist l = pe.segs; int lg = 0, span = 0, joinq = 0; uint64_t tot = 0, t0 = mono_ns(), mine = 0;   // (l: the parts it holds already)
        uintptr_t sa = a > pe.mem ? a : pe.mem, se = e < pe.mem + pe.size ? e : pe.mem + pe.size;   // the ask in the pool
        if (whole && pe.part) VLOG("memory pool %#lx+%#llx (placed by parts): placing the rest of it whole (%.0f MiB) for %#lx+%#lx (%s)", (unsigned long)pe.mem, (unsigned long long)pe.size,
                                   (pe.size - pe.pbytes) / 1048576.0, (unsigned long)a, (unsigned long)(e - a), why);   // (before: it takes seconds for a pool of GiB)
        pthread_mutex_lock(&g_pl);
        int placed = place_pool(plo, phi - plo, &l, &lg, &tot, &mine, pe.gpu_only);
        if (placed && !whole && join) span = !vka_addr(sa, se - sa, NULL, NULL, NULL);   // (an ask that only places has nothing to report)
        pthread_mutex_unlock(&g_pl);
        pthread_mutex_lock(&g_pmu);   // (mtl_pool_del waits while the pool is being placed: it is still in the table)
        uint32_t nparts = 0, nspan = 0;
        for (int i = 0; i < g_npool; i++) if (g_pool[i].id == pe.id) {
            pool_ent *p = &g_pool[i]; p->segs = l;
            if (whole && (placed || !pe.part)) { g_lazy_bytes -= pe.size - (pe.pbytes < pe.size ? pe.pbytes : pe.size); p->lazy = 0; atomic_fetch_sub(&g_nlazy, 1); }
            else {   // a part, or a whole placement of a pool placed by parts that failed: it stays not wholly placed, what was placed counted
                uint64_t m = mine < pe.size - p->pbytes ? mine : pe.size - p->pbytes; p->pbytes += m; g_lazy_bytes -= m; p->lazy = 1;
                if (placed && !whole) parts_mark(p, plo, phi);
            }
            if (mine) p->nparts++;
            if (span) { p->nspan++; joinq = join_queue(pe.id, sa, se, why); }
            nparts = p->nparts; nspan = span ? p->nspan : 0;
            break;
        }
        if ((!whole || pe.part) && ndone < NDONE) done[ndone++] = pe.id;
        pthread_cond_broadcast(&g_lzcv);
        static int nlog; int first = nlog++ < 8 || (whole && (pe.pbytes || pe.part));   // (a pool placed by parts placed whole: always said, with the ask that did it)
        pthread_mutex_unlock(&g_pmu);
        if (!placed) { static _Atomic int nred; if (atomic_fetch_add(&nred, 1) < 8) VRED("memory pool %#lx+%#llx is not in placed memory: the GPU does not see it", (unsigned long)pe.mem, (unsigned long long)pe.size); }
        else if (whole && pe.pbytes) VLOG("memory pool %#lx+%#llx placed whole after %u parts (%.0f MiB) when the GPU was given %#lx+%#lx (%s; %.1f ms): ranges across the parts' ends lie in two segments",
                                         (unsigned long)pe.mem, (unsigned long long)pe.size, nparts, pe.pbytes / 1048576.0, (unsigned long)a, (unsigned long)(e - a), why, (mono_ns() - t0) / 1e6);
        else if (whole && first) VLOG("memory pool %#lx+%#llx placed when the GPU was given %#lx+%#lx (%s; %.1f ms)", (unsigned long)pe.mem, (unsigned long long)pe.size, (unsigned long)a, (unsigned long)(e - a), why, (mono_ns() - t0) / 1e6);
        else if (!whole && mine && (nparts <= 8 || !(nparts & 63)))
            VLOG("memory pool %#lx+%#llx: part %u, %#llx+%#llx (%.0f MiB), placed when the GPU was given %#lx+%#lx (%s; %.1f ms; %.0f MiB of the pool placed)", (unsigned long)pe.mem, (unsigned long long)pe.size, nparts,
                 (unsigned long long)plo, (unsigned long long)(phi - plo), mine / 1048576.0, (unsigned long)a, (unsigned long)(e - a), why, (mono_ns() - t0) / 1e6, (pe.pbytes + mine) / 1048576.0);
        if (span && joinq && (nspan <= 4 || !(nspan & 63))) VLOG("memory pool %#lx+%#llx (placed by parts): the GPU is given %#lx+%#lx (%s) across two of its parts: they are joined into one at the replay's next submission (%u so far)",
                                                               (unsigned long)pe.mem, (unsigned long long)pe.size, (unsigned long)a, (unsigned long)(e - a), why, nspan);
        else if (span && !joinq) { static _Atomic int nr; if (atomic_fetch_add(&nr, 1) < 8) VRED("memory pool %#lx+%#llx (placed by parts): the GPU is given %#lx+%#lx (%s) across two of its parts, which are not joined (%s): lookups over the whole range fail (draws that need it in one piece are skipped)",
                                     (unsigned long)pe.mem, (unsigned long long)pe.size, (unsigned long)a, (unsigned long)(e - a), why, join_cap() ? "more than 32 joins waiting" : "DM_VK_PLACE_JOIN_MB=0"); }
        if (lg) placed_line(tot);
    }
}
static void lazy_release_note(uintptr_t lo, uintptr_t hi) {
    pthread_mutex_lock(&g_pmu);   // pools not placed yet (DM_VK_PLACE_LAZY) over the range: their storage leaves the guest too
    for (int i = 0; i < g_npool; i++) if (g_pool[i].lazy && g_pool[i].mem < hi && lo < g_pool[i].mem + g_pool[i].size) {
        static _Atomic int nred; if (atomic_fetch_add(&nred, 1) < 8) VRED("guest memory %#lx+%#lx is given back under live pool memory %#lx+%#llx (not placed): its textures read zeros there", (unsigned long)lo, (unsigned long)(hi - lo), (unsigned long)g_pool[i].mem, (unsigned long long)g_pool[i].size);
    }
    pthread_mutex_unlock(&g_pmu);
}
void mtl_pool_del(const void *mem) {
    uint64_t before_worker = mono_ns();
    vka_worker_drain();
    uint64_t after_worker = mono_ns();
    pool_ent e = {0};
    int overlap_live = 0;
    pthread_mutex_lock(&g_pmu);
    for (int i = 0; i < g_npool; i++) if (g_pool[i].mem == (uintptr_t)mem) {
        if (g_pool[i].lazy == 2) { pthread_cond_wait(&g_lzcv, &g_pmu); i = -1; continue; }   // being placed (mtl_pool_need): its segments are given back below once it is
        e = g_pool[i]; g_pool[i] = g_pool[--g_npool];
        if (e.lazy == 1) { atomic_fetch_sub(&g_nlazy, 1); g_lazy_bytes -= e.size - (e.pbytes < e.size ? e.pbytes : e.size); }   // (a pool placed by parts: its parts are in segs)
        break;
    }
    if (e.size) {
        uintptr_t elo = e.mem, ehi = e.mem + e.size;
        for (int i = 0; i < g_npool; i++) {
            if (g_pool[i].mem < ehi && elo < g_pool[i].mem + g_pool[i].size) { overlap_live = 1; break; }
        }
    }
    pthread_mutex_unlock(&g_pmu);
    free(e.gmap);
    if (!e.segs.n) { free(e.segs.lo); fb_gone((uintptr_t)mem, (uintptr_t)mem + e.size, 1); return; }
    segvec v = {0}; uint64_t t0 = mono_ns();
    pthread_mutex_lock(&g_pl); pthread_rwlock_wrlock(&g_rw); uncover(&e.segs, &v); pthread_rwlock_unlock(&g_rw); pthread_mutex_unlock(&g_pl);
    if (overlap_live) for (int i = 0; i < v.n; i++) v.s[i].discard_ok = 0;
    give_times phases = {0};
    int segments = v.n;
    unplace_all(&v, 1, &phases);
    uint64_t t1 = mono_ns();
    atomic_fetch_add(&g_give_ns, t1 - t0);
    fb_gone((uintptr_t)mem, (uintptr_t)mem + e.size, 1);
    // One completed pool deletion, not necessarily on the rendering thread.
    if (t1 - before_worker >= 20000000ull) {
        static _Atomic unsigned slow_batches;
        unsigned id = atomic_fetch_add_explicit(&slow_batches, 1u, memory_order_relaxed);
        if (id < 32 || !(id & 63) || t1 - before_worker >= 40000000ull)
            VLOG("ASTRA GIVE: segments=%d ms total=%.2f detach=%.2f worker=%.2f fence=%.2f sparse=%.2f restore=%.2f pipe=%d preworker=%.2f lookup=%.2f pool=%#lx reason=%s",
                 segments, (t1 - t0) / 1e6, (phases.detached - t0) / 1e6,
                 (phases.drained - phases.detached) / 1e6, (phases.retired - phases.drained) / 1e6,
                 (phases.restore - phases.retired) / 1e6, (t1 - phases.restore) / 1e6, phases.piped,
                 (after_worker - before_worker) / 1e6, (t0 - after_worker) / 1e6, (unsigned long)mem,
                 phases.reason ? phases.reason : "no-unbind");
    }
}
// Joining parts (see above). Segments k0..k1 (end to end, held by this pool alone: l) into one: a new allocation of the guest type mapped placed over their range with
// their bytes. Caller holds g_pl, on the replay thread at a submission's start with the queue idle (vka_mem_join_due). 1 = joined, 0 = not (the parts as they were)
static void join_finish(seg_t *sp, seg_t *old, int cnt, seglist *l);
static int join(int k0, int k1, seglist *l) {
    uintptr_t lo = g_sg[k0].lo, hi = g_sg[k1].hi; size_t n = hi - lo; int cnt = k1 - k0 + 1;
    uint8_t all_discard = 1;
    for (int k = k0; k <= k1; k++) {
        if (!g_sg[k].cpu_mapped || vp_uses_phys(g_sg[k].mem)) return 0;
        all_discard &= g_sg[k].discard_ok;
    }
    seg_t s = {lo, hi, .refs = 1, .cpu_mapped = 1, .discard_ok = all_discard}; VkMemoryRequirements mr; VkResult r; void *p = NULL;
    if (!(s.buf = seg_buffer(n))) return 0;
    vk.vkGetBufferMemoryRequirements(V.dev, s.buf, &mr);
    VkMemoryAllocateFlagsInfo af = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = V.bda ? &af : NULL, .allocationSize = mr.size, .memoryTypeIndex = V.guest_type};
    if (V.guest_type == UINT32_MAX || !(mr.memoryTypeBits >> V.guest_type & 1) || (mr.size > n && !V.placed_range) || (r = vk.vkAllocateMemory(V.dev, &ai, NULL, &s.mem))) {
        VRED("joining pool memory %#lx+%#zx: no allocation for it (%.2f GiB placed): its %d parts stay apart", (unsigned long)lo, n, g_placed_bytes / 1073741824.0, cnt);
        vk.vkDestroyBuffer(V.dev, s.buf, NULL); return 0;
    }
    vk.vkBindBufferMemory(V.dev, s.buf, s.mem, 0);
    if (vk.vkMapMemory(V.dev, s.mem, 0, VK_WHOLE_SIZE, 0, &p) || !p) { VRED("joining pool memory %#lx+%#zx: vkMapMemory failed", (unsigned long)lo, n); vk.vkDestroyBuffer(V.dev, s.buf, NULL); vk.vkFreeMemory(V.dev, s.mem, NULL); return 0; }
    seg_t *old = malloc((size_t)cnt * sizeof *old); if (!old) { vk.vkUnmapMemory(V.dev, s.mem); vk.vkDestroyBuffer(V.dev, s.buf, NULL); vk.vkFreeMemory(V.dev, s.mem, NULL); return 0; }
    memcpy(old, &g_sg[k0], (size_t)cnt * sizeof *old);
    nvn_dirty_hold((const void *)lo, n);   // (as place: no protection of the tracker's in the range until the swap ends)
    prun pr[MAXRUN]; int npr = prot_runs(lo, hi, pr, MAXRUN);
    if (!prot_known(pr, &npr, lo, hi)) {   // every page is placed memory, so every run is mapped: runs not known are not copied blind (a page with no access would fault here)
        nvn_dirty_unhold(); free(old); vk.vkUnmapMemory(V.dev, s.mem); vk.vkDestroyBuffer(V.dev, s.buf, NULL); vk.vkFreeMemory(V.dev, s.mem, NULL);
        VRED("joining pool memory %#lx+%#zx: its protections could not be read: its %d parts stay apart", (unsigned long)lo, n, cnt); return 0;
    }
    // Out of the table first: a lookup meanwhile misses (and a CPU access waits in the swap's fault hook) rather than taking a buffer about to be freed
    pthread_rwlock_wrlock(&g_rw);
    atomic_fetch_add(&g_sg_gen, 1);
    memmove(&g_sg[k0], &g_sg[k1 + 1], (size_t)(g_nsg - k1 - 1) * sizeof *g_sg); g_nsg -= cnt;
    pthread_rwlock_unlock(&g_rw);
    swap_begin(lo, hi);
    prot_readonly(pr, npr);   // writers wait in the fault hook from here
    for (int i = 0; i < npr; i++) if (!(pr[i].prot & PROT_READ)) sw_mprotect(pr[i].lo, pr[i].hi - pr[i].lo, PROT_READ);   // (a page with no access: its bytes are the GPU's too)
    memcpy(p, (const void *)lo, n);
    vk.vkUnmapMemory(V.dev, s.mem); unmap_note(p);
    // The old memory freed before the new is mapped over its range: the Adreno driver's vkFreeMemory takes the placed range down even after an unmap with
    // VK_MEMORY_UNMAP_RESERVE_BIT_EXT (unplace), so freed later it would take the new map down. The queue is idle: nothing on the GPU uses it
    atomic_fetch_add(&vka_seg_gen, 1);   // (views over the old buffers are made again, vka_tbuf.c)
    int gd_free = 1;
    if (g_direct.active) {
        // Explicit UNBIND + flush before BIND (matching 0004+0005 KGSL VBO unbind discipline before freeing old BOs)
        gd_free = direct_mirror_bind((uint64_t)lo, (uint64_t)n, VK_NULL_HANDLE, 0, 0) && vks_flush_wait();
        if (gd_free) gd_free = direct_mirror_bind((uint64_t)lo, (uint64_t)n, s.mem, 0, 0) && vks_flush_wait();
        if (!gd_free) VRED_ONCE("DM_VK_GMEM_DIRECT: join unbind/rebind %#lx+%#zx failed: keeping old allocations", (unsigned long)lo, n);
    }
    for (int i = 0; i < cnt; i++) { unmap_placed(old[i].mem); if (gd_free) { vk.vkDestroyBuffer(V.dev, old[i].buf, NULL); vk.vkFreeMemory(V.dev, old[i].mem, NULL); } }
    sw_hole_check(lo, n, 1, "joining pool memory");
    int ok = 0;
    for (int t = 0; t < 2 && !ok; t++) {
        VkMemoryMapPlacedInfoEXT pi = {VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT, .pPlacedAddress = (void *)lo};
        VkMemoryMapInfoKHR mi = {VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, .pNext = &pi, .flags = VK_MEMORY_MAP_PLACED_BIT_EXT, .memory = s.mem, .offset = 0, .size = V.placed_range ? n : VK_WHOLE_SIZE};
        void *q = NULL;
        if (!(r = vk.vkMapMemory2KHR(V.dev, &mi, &q)) && q == (void *)lo) ok = 1;
        else if (!r) unmap_placed(s.mem);
    }
    // The parts are freed and the bytes are only in the new memory: without its map the CPU would lose them (as compact)
    if (!ok) die("joining pool memory %#lx+%#zx: the placed map failed (%d) after its parts were freed", (unsigned long)lo, n, r);
    prefault(lo, hi);   // before any protection splits it (see prefault)
    prot_apply(pr, npr);
    swap_end_ok(0);   // (the read-only pass over pages with no access is not in a snapshot: marked)
    swap_end();
    nvn_dirty_unhold();
    prefault_line();
    join_finish(&s, old, cnt, l);
    return 1;
}
// The table and the pools' lists after a join: the new segment in, every pool that referenced a part referencing it instead (caller holds g_pl; frees old)
static void join_finish(seg_t *sp, seg_t *old, int cnt, seglist *l) {
    seg_t s = *sp; uintptr_t lo = s.lo;
    if (V.bda) { VkBufferDeviceAddressInfo bai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = s.buf}; s.bda = vk.vkGetBufferDeviceAddress(V.dev, &bai); }
    pthread_mutex_lock(&g_pmu);
    int nrefs = 0;
    for (int p = 0; p < g_npool; p++) {
        seglist *sl = &g_pool[p].segs;
        int hit = 0, w = 0;
        for (int j = 0; j < sl->n; j++) {
            int gone = 0;
            for (int i = 0; i < cnt; i++) if (sl->lo[j] == old[i].lo) { gone = 1; hit = 1; break; }
            if (!gone) sl->lo[w++] = sl->lo[j];
        }
        sl->n = w;
        if (hit) { sl_add(sl, lo); nrefs++; }
    }
    pthread_mutex_unlock(&g_pmu);
    s.refs = nrefs > 0 ? nrefs : 1;
    pthread_rwlock_wrlock(&g_rw); sg_insert(&s); pthread_rwlock_unlock(&g_rw);   // (the placed bytes are the same)
    if (l) {
        int w = 0; for (int j = 0; j < l->n; j++) { int gone = 0; for (int i = 0; i < cnt; i++) if (l->lo[j] == old[i].lo) gone = 1; if (!gone) l->lo[w++] = l->lo[j]; }
        l->n = w; sl_add(l, lo);
    }
    free(old);
}
// Joining parts on a driver without placed maps (the exported alias, vka_fd_alias.h: the host maps the memory's fd at the guest address itself): one new exported
// allocation over the range, the bytes copied into its driver map, its fd mapped over the range (MAP_FIXED replaces the parts' own maps), then the parts freed (their
// driver maps live elsewhere, so freeing them takes nothing in the guest range down). The swap as in join. Before this, a range the GPU is given across two parts of a
// pool placed by parts stayed apart on such a driver: Kirby and the Forgotten Land on the Adreno 740's system driver skipped the draws of textures in its 1.4 GiB pool
// that lie across a 16 MiB part's end (missing background textures; `which are not joined (a part is an exported alias)`, 2026-11-13)
static int join_alias(int k0, int k1, seglist *l) {
    uintptr_t lo = g_sg[k0].lo, hi = g_sg[k1].hi; size_t n = hi - lo; int cnt = k1 - k0 + 1;
    for (int k = k0; k <= k1; k++) if (!g_sg[k].cpu_mapped || vp_uses_phys(g_sg[k].mem)) return 0;
    vka_fd_memory ex; VkResult r = vka_fd_create(&vk, V.pd, V.dev, &V.memp, n, V.bda, &ex);
    if (r) { VRED("joining pool memory %#lx+%#zx (exported alias): no allocation for it (%d; %.2f GiB placed): its %d parts stay apart", (unsigned long)lo, n, r, g_placed_bytes / 1073741824.0, cnt); return 0; }
    seg_t s = {lo, hi, .mem = ex.mem, .buf = ex.buf, .refs = 1, .fd_alias = 1, .cpu_mapped = 1};
    seg_t *old = malloc((size_t)cnt * sizeof *old); if (!old) { vka_fd_destroy(&vk, V.dev, &ex); return 0; }
    memcpy(old, &g_sg[k0], (size_t)cnt * sizeof *old);
    nvn_dirty_hold((const void *)lo, n);
    prun pr[MAXRUN]; int npr = prot_runs(lo, hi, pr, MAXRUN);
    if (!prot_known(pr, &npr, lo, hi)) {
        nvn_dirty_unhold(); free(old); vka_fd_destroy(&vk, V.dev, &ex);
        VRED("joining pool memory %#lx+%#zx (exported alias): its protections could not be read: its %d parts stay apart", (unsigned long)lo, n, cnt); return 0;
    }
    pthread_rwlock_wrlock(&g_rw);
    atomic_fetch_add(&g_sg_gen, 1);
    memmove(&g_sg[k0], &g_sg[k1 + 1], (size_t)(g_nsg - k1 - 1) * sizeof *g_sg); g_nsg -= cnt;
    pthread_rwlock_unlock(&g_rw);
    swap_begin(lo, hi);
    prot_readonly(pr, npr);   // writers wait in the fault hook from here
    for (int i = 0; i < npr; i++) if (!(pr[i].prot & PROT_READ)) sw_mprotect(pr[i].lo, pr[i].hi - pr[i].lo, PROT_READ);
    memcpy(ex.mapped, (const void *)lo, n);
    void *q = (void *)syscall(__NR_mmap, lo, n, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, ex.fd, 0);
    // A failed MAP_FIXED may have taken the parts' maps down already, and the bytes are in the new memory only: as join, the host stops rather than lose them
    if (q != (void *)lo) die("joining pool memory %#lx+%#zx (exported alias): the map of the new memory over the range failed (errno %d)", (unsigned long)lo, n, errno);
    close(ex.fd);
    int gd_free = 1;
    if (g_direct.active) {
        gd_free = direct_mirror_bind((uint64_t)lo, (uint64_t)n, VK_NULL_HANDLE, 0, 0) && vks_flush_wait();
        if (gd_free) gd_free = direct_mirror_bind((uint64_t)lo, (uint64_t)n, s.mem, 0, 0) && vks_flush_wait();
        if (!gd_free) VRED_ONCE("DM_VK_GMEM_DIRECT: join_alias unbind/rebind %#lx+%#zx failed: keeping old allocations", (unsigned long)lo, n);
    }
    for (int i = 0; i < cnt; i++) seg_free(&old[i], gd_free, 0);   // (the queue is idle: vka_mem_join_due)
    prefault(lo, hi);
    prot_apply(pr, npr);
    swap_end_ok(0);
    swap_end();
    nvn_dirty_unhold();
    prefault_line();
    join_finish(&s, old, cnt, l);
    return 1;
}
// Contiguous segments are joined only under memory-map pressure: the process's maps at the last count (maps_tick) at DM_VK_COALESCE_PCT (default 40, the share where
// the dirty tracker starts coarsening) of vm.max_map_count or more; 0 = always, as before. A join saves one map a segment and costs a copy of all its bytes on the
// replay thread with the queue idle: Kirby and the Forgotten Land places its 1.4 GiB pool in 16 MiB parts as the player walks, and joining them (up to 256 MiB, 32 a
// submission) held the frame 100-700 ms at the same two spots of the first path at 7 % of the limit (130,000-770,000 page faults on the replay thread, 2026-11-13).
// Ocarina of Time's thousands of small pools, which the joins are for, pass the share long before the 75 % budget. Not counted yet (the first count, DM_VK_MAPS=0): no joins.
// A game's profile sets its own share (place_coalesce_pct): Orbitals finalizes pools and makes new ones on the same storage all through its gameplay; joined, the
// segment under them lives on for the pools that share it and a new pool finds its addresses placed, where apart each finalize gives its segment back (waiting for the
// GPU) and the new pool is placed again (copying its bytes): about 1.3 placements a frame, 17.1 fps against 18.1 with the joins always (2026-11-15)
static int coalesce_pressure(void) {
    int pct = VKA_ENV("DM_VK_COALESCE_PCT", DM_GAME_PLACE_COALESCE_PCT >= 0 ? DM_GAME_PLACE_COALESCE_PCT : 40); if (pct <= 0) return 1;
    int n = atomic_load(&g_maps_n), mx = atomic_load(&g_maps_max);
    return n > 0 && mx > 0 && (int64_t)n * 100 >= (int64_t)mx * pct;
}
static int contiguous_segs_due(void) {
    if (!coalesce_pressure()) return 0;
    if (pthread_mutex_trylock(&g_pl)) return 0;
    uint64_t cap = join_cap();
    int due = 0;
    for (int i = 0; i < g_nsg - 1; i++) {
        if (g_sg[i].cpu_mapped && g_sg[i + 1].cpu_mapped && g_sg[i].hi == g_sg[i + 1].lo
            && !g_sg[i].fd_alias && !g_sg[i + 1].fd_alias
            && !vp_uses_phys(g_sg[i].mem) && !vp_uses_phys(g_sg[i + 1].mem)
            && (g_sg[i + 1].hi - g_sg[i].lo) <= cap
            && (!V.max_alloc || (g_sg[i + 1].hi - g_sg[i].lo) <= V.max_alloc)) {
            due = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g_pl);
    return due;
}
// The time vka_mem_join_due waited for the queue (the upload batch's flush and vka_queue_idle; cumulative ns, the replay thread's): the pace cost line puts it apart
// from the joins' scan and work (vka_exec_begin_parts times the whole call)
static uint64_t g_join_idle_ns;
void vka_mem_join_stats(uint64_t *idle_ns) { *idle_ns = g_join_idle_ns; }
// At the start of a submission (vka_rp_sub_begin, the replay thread; nothing recorded is held back there): the joins the asks queued (Joining parts). The queue is
// waited idle once for all of them. A pool being placed (lazy 2) keeps its joins for the next submission; one finalized or placed whole since drops them
void vka_mem_join_due(void) {
    int has_join = atomic_load_explicit(&g_join_n, memory_order_relaxed);
    int has_contig = contiguous_segs_due();
    if (!has_join && !has_contig) return;
    if (has_join) {
        pthread_mutex_lock(&g_pmu);
        int any = 0;
        for (int j = 0; j < g_njoin && !any; j++) for (int i = 0; i < g_npool; i++) if (g_pool[i].id == g_join[j].id && g_pool[i].lazy == 1) { any = 1; break; }
        if (!any) {   // all for pools gone, placed whole, or being placed: drop the first two kinds
            int w = 0; for (int j = 0; j < g_njoin; j++) { int keep = 0; for (int i = 0; i < g_npool; i++) if (g_pool[i].id == g_join[j].id && g_pool[i].lazy == 2) keep = 1; if (keep) g_join[w++] = g_join[j]; }
            g_njoin = w; atomic_store(&g_join_n, w);
            pthread_mutex_unlock(&g_pmu);
            if (!has_contig) return;
        } else {
            pthread_mutex_unlock(&g_pmu);
        }
    }
    uint64_t t0 = mono_ns();
    vka_up_flush();   // an open upload batch to the queue: it may name a part's buffer
    int idle = vka_queue_idle(); g_join_idle_ns += mono_ns() - t0;
    if (!idle) return;   // (a GPU hang, or not idle in the hang time: tried again at the next submission)
    uint64_t t1 = mono_ns();
    for (;;) {
        pthread_mutex_lock(&g_pmu);
        int r = -1, pi = -1;
        for (int j = 0; j < g_njoin && r < 0;) {
            int k = -1; for (int i = 0; i < g_npool; i++) if (g_pool[i].id == g_join[j].id) { k = i; break; }
            if (k < 0 || !g_pool[k].lazy) { g_join[j] = g_join[--g_njoin]; continue; }   // finalized, or placed whole since
            if (g_pool[k].lazy == 1) { r = j; pi = k; } else j++;
        }
        if (r < 0) { atomic_store(&g_join_n, g_njoin); pthread_mutex_unlock(&g_pmu); break; }
        typeof(g_join[0]) q = g_join[r]; g_join[r] = g_join[--g_njoin]; atomic_store(&g_join_n, g_njoin);
        pool_ent pe = g_pool[pi]; g_pool[pi].lazy = 2;   // (as a placement: mtl_pool_need and mtl_pool_del wait for it)
        pthread_mutex_unlock(&g_pmu);
        seglist l = pe.segs; uintptr_t jlo = 0, jhi = 0; int k0 = 0, k1 = 0, c, done = 0, shared = 0, across = 0, alias = 0; uint64_t tj = mono_ns();
        pthread_mutex_lock(&g_pl);
        _Static_assert(sizeof(uintptr_t) == 8 && offsetof(seg_t, lo) == 0 && offsetof(seg_t, hi) == 8, "vkp_join reads a segment's bounds as two uint64_t");
        c = vkp_join(g_sg, sizeof *g_sg, g_nsg, q.a, q.e, &k0, &k1);
        if (c > 1) {
            jlo = g_sg[k0].lo; jhi = g_sg[k1].hi;
            int nalias = 0; for (int k = k0; k <= k1; k++) { nalias += g_sg[k].fd_alias; if (g_sg[k].refs != 1 || !sl_has(&l, g_sg[k].lo)) shared = 1; }
            alias = nalias && nalias != c;   // (placed and exported-alias parts mixed: not joined)
            int fits = jhi - jlo <= join_cap() && (!V.max_alloc || jhi - jlo <= V.max_alloc);
            // A part shared with another pool is joined as the contiguous joins do (join with no list: every pool that references the parts takes the new segment),
            // since the range is one the GPU is given now. These were left to the contiguous joins at each submission's start, which ran whatever the memory-map count
            // and are now kept for map pressure (DM_VK_COALESCE_PCT): without this, Kirby and the Forgotten Land's textures in a shader-code pool that lie across a
            // part shared with another pool were skipped (missing textures, `which are not joined (a part is shared with another pool)`, 2026-11-13)
            if (!alias && fits) { seglist *lp = shared ? NULL : &l; done = nalias ? join_alias(k0, k1, lp) : join(k0, k1, lp); across = done && shared; }
        }
        pthread_mutex_unlock(&g_pl);
        pthread_mutex_lock(&g_pmu);
        for (int i = 0; i < g_npool; i++) if (g_pool[i].id == pe.id) { if (!across) g_pool[i].segs = l; g_pool[i].lazy = 1; break; }   // (a join across pools updated every pool's list itself)
        pthread_cond_broadcast(&g_lzcv);
        pthread_mutex_unlock(&g_pmu);
        static uint64_t nj; static _Atomic int nred;
        if (done) { if (++nj <= 16 || !(nj & 63)) VLOG("memory pool %#lx+%#llx: %d parts joined into one%s, %#lx+%#lx, for %#lx+%#lx (%s; queue idle %.1f ms, join %.1f ms; %llu joins)", (unsigned long)pe.mem, (unsigned long long)pe.size, c,
                                                      across ? " with the other pools that share them" : "", (unsigned long)jlo, (unsigned long)(jhi - jlo), (unsigned long)q.a, (unsigned long)(q.e - q.a), q.why, (t1 - t0) / 1e6, (mono_ns() - tj) / 1e6, (unsigned long long)nj); }
        else if (c > 1 && atomic_fetch_add(&nred, 1) < 8)
            VRED("memory pool %#lx+%#llx: %#lx+%#lx (%s) lies across %d of its parts, %#lx+%#lx, which are not joined (%s): lookups over the whole range fail (draws that need it in one piece are skipped)",
                 (unsigned long)pe.mem, (unsigned long long)pe.size, (unsigned long)q.a, (unsigned long)(q.e - q.a), q.why, c, (unsigned long)jlo, (unsigned long)(jhi - jlo),
                 alias ? "placed and exported-alias parts mixed" : jhi - jlo > join_cap() ? "more than DM_VK_PLACE_JOIN_MB" : (V.max_alloc && jhi - jlo > V.max_alloc) ? "more than one allocation can be" : "the join failed");
    }
    if (contiguous_segs_due()) {
        pthread_mutex_lock(&g_pl);
        for (int it = 0; it < 32 && g_nsg > 1; it++) {
            int k0 = -1, k1 = -1;
            for (int i = 0; i < g_nsg - 1; i++) {
                if (g_sg[i].cpu_mapped && g_sg[i + 1].cpu_mapped && g_sg[i].hi == g_sg[i + 1].lo && !g_sg[i].fd_alias && !g_sg[i + 1].fd_alias
                    && !vp_uses_phys(g_sg[i].mem) && !vp_uses_phys(g_sg[i + 1].mem)
                    && (g_sg[i + 1].hi - g_sg[i].lo) <= join_cap()
                    && (!V.max_alloc || (g_sg[i + 1].hi - g_sg[i].lo) <= V.max_alloc)) {
                    k0 = i; k1 = i + 1;
                    while (k1 + 1 < g_nsg && g_sg[k1 + 1].cpu_mapped && g_sg[k1].hi == g_sg[k1 + 1].lo && !g_sg[k1 + 1].fd_alias
                           && !vp_uses_phys(g_sg[k1 + 1].mem)
                           && (g_sg[k1 + 1].hi - g_sg[k0].lo) <= join_cap()
                           && (!V.max_alloc || (g_sg[k1 + 1].hi - g_sg[k0].lo) <= V.max_alloc)
                           && (k1 + 1 - k0 < 32)) {
                        k1++;
                    }
                    break;
                }
            }
            if (k0 < 0) break;
            uintptr_t clo = g_sg[k0].lo, chi = g_sg[k1].hi; int ccnt = k1 - k0 + 1;
            if (!join(k0, k1, NULL)) break;
            static uint64_t n_cjoin;
            if (++n_cjoin <= 16 || !(n_cjoin & 63))
                VLOG("placed memory coalesced: %d contiguous segments joined into one %#lx+%#lx (total: %llu)", ccnt, (unsigned long)clo, (unsigned long)(chi - clo), (unsigned long long)n_cjoin);
        }
        pthread_mutex_unlock(&g_pl);
    }
}
// The live memory pools (the frame capture's regions, vka_capture.c): at most max of them, the count returned
int vka_pools(uint64_t *lo, uint64_t *size, int max) {
    pthread_mutex_lock(&g_pmu);
    int n = g_npool; for (int i = 0; i < n && i < max; i++) { lo[i] = g_pool[i].mem; size[i] = g_pool[i].size; }
    pthread_mutex_unlock(&g_pmu);
    return n;
}
int vka_pool_bda(uint64_t addr, VkDeviceAddress *bda) { VkDeviceAddress b = 0; if (!vka_addr(addr, 1, NULL, NULL, &b) || !b) return 0; *bda = b; return 1; }
void mtl_alias_drop_pool(const void *pool) { vka_tex_drop_pool(pool); }

// ---------- Virtual pools (vmode == 2 sparse buffer aliasing) ----------
static vka_vp_tab g_vptab;
#include "vka_stride_guard.inc"
typedef struct { vka_vp_bind *b; size_t n, cap; } vp_bind_vec;
static int vp_uses_phys(VkDeviceMemory mem) {   // caller holds g_pl
    if (!mem) return 0;
    uint64_t id = (uint64_t)(uintptr_t)mem;
    for (size_t i = 0; i < g_vptab.npools; i++) {
        const vka_vp_pool *p = &g_vptab.pools[i];
        for (size_t j = 0; j < p->nmaps; j++) if (p->maps[j].mem_id == id) return 1;
    }
    return 0;
}
static uint64_t vp_chunk_sz(void) {
    static uint64_t sz;
    if (!sz) sz = vka_vp_choose_chunk(V.max_buf, V.props.limits.sparseAddressSpaceSize, (uint64_t)VKA_ENV("DM_VK_VPOOL_CHUNK_MB", 512));
    return sz;
}
static int vpool_on(void) {
    static int v = -1;
    if (v < 0) {
        if (!vka_init()) { v = 0; return 0; }
        int env = VKA_ENV("DM_VK_VPOOL", 1) != 0;
        v = env && V.sparse_buf && V.sparse_aliased && V.bda && V.placed && V.guest_type != UINT32_MAX;
        VLOG("virtual pool sparse aliasing: %s (%llu MiB chunks)", v ? "on (DM_VK_VPOOL)" : !env ? "off (DM_VK_VPOOL=0)"
             : !V.sparse_buf ? "off: no sparse residency buffers" : !V.sparse_aliased ? "off: no sparseResidencyAliased"
             : "off: no BDA / placed maps / guest memory type", (unsigned long long)(vp_chunk_sz() >> 20));
        if (!v && env) VRED("virtual pool sparse aliasing disabled: driver lacks sparseResidencyBuffer/sparseResidencyAliased/BDA/placed-maps");
    }
    return v;
}
static void vp_vseg_del(void *ctx, uint64_t lo, uint64_t hi) {   // caller holds g_pl and g_rw for writing
    (void)ctx;
    int k = sg_find((uintptr_t)lo); if (k < 0 || g_sg[k].hi <= (uintptr_t)lo) k++;
    while (k < g_nsg && g_sg[k].lo < (uintptr_t)hi) {
        if (g_sg[k].cpu_mapped) { k++; continue; }
        atomic_fetch_add(&g_sg_gen, 1);
        if (g_sg[k].lo < (uintptr_t)lo && g_sg[k].hi > (uintptr_t)hi) {
            if (g_nsg == g_sgcap) { g_sgcap = g_sgcap ? g_sgcap * 2 : 64; g_sg = realloc(g_sg, (size_t)g_sgcap * sizeof *g_sg); }
            seg_t right = g_sg[k]; VkDeviceSize d = (uintptr_t)hi - g_sg[k].lo;
            right.lo = (uintptr_t)hi; right.boff += d; if (right.bda) right.bda += d;
            memmove(&g_sg[k + 2], &g_sg[k + 1], (size_t)(g_nsg - k - 1) * sizeof *g_sg);
            g_sg[k + 1] = right;
            g_sg[k].hi = (uintptr_t)lo;
            g_nsg++;
            break;
        } else if (g_sg[k].lo < (uintptr_t)lo) {
            g_sg[k].hi = (uintptr_t)lo; k++;
        } else if (g_sg[k].hi > (uintptr_t)hi) {
            VkDeviceSize d = (uintptr_t)hi - g_sg[k].lo;
            g_sg[k].lo = (uintptr_t)hi; g_sg[k].boff += d; if (g_sg[k].bda) g_sg[k].bda += d;
            break;
        } else {
            memmove(&g_sg[k], &g_sg[k + 1], (size_t)(g_nsg - k - 1) * sizeof *g_sg); g_nsg--;
        }
    }
}
static void vp_vseg_add(void *ctx, uint64_t lo, uint64_t hi, uint64_t buf_id, uint64_t chunk_lo, uint64_t chunk_bda) {   // caller holds g_pl and g_rw for writing
    VkBuffer buf = (VkBuffer)(uintptr_t)buf_id;
    int ov = sg_find((uintptr_t)lo); if (ov < 0 || g_sg[ov].hi <= (uintptr_t)lo) ov++;
    for (int j = ov; j < g_nsg && g_sg[j].lo < (uintptr_t)hi; j++) {
        if (g_sg[j].cpu_mapped) {
            VRED("virtual pool segment %#llx+%#llx overlaps placed physical RAM", (unsigned long long)lo, (unsigned long long)(hi - lo)); return;
        }
        if (g_sg[j].buf != buf) {
            vp_vseg_del(ctx, lo, hi);
            break;
        }
    }
    int first = sg_find((uintptr_t)lo > 0 ? (uintptr_t)lo - 1 : 0);
    if (first < 0 || g_sg[first].hi < (uintptr_t)lo) first++;
    if (first < g_nsg && g_sg[first].hi == (uintptr_t)lo && (g_sg[first].cpu_mapped || g_sg[first].buf != buf)) first++;
    if (first < g_nsg && !g_sg[first].cpu_mapped && g_sg[first].buf == buf && g_sg[first].lo <= (uintptr_t)hi) {
        int last = first;
        uintptr_t mlo = (uintptr_t)lo, mhi = (uintptr_t)hi;
        while (last < g_nsg && !g_sg[last].cpu_mapped && g_sg[last].buf == buf && g_sg[last].lo <= (uintptr_t)hi) {
            if (g_sg[last].lo < mlo) mlo = g_sg[last].lo;
            if (g_sg[last].hi > mhi) mhi = g_sg[last].hi;
            last++;
        }
        atomic_fetch_add(&g_sg_gen, 1);
        g_sg[first].lo = mlo;
        g_sg[first].hi = mhi;
        g_sg[first].boff = mlo - (uintptr_t)chunk_lo;
        g_sg[first].bda = chunk_bda ? chunk_bda + (mlo - (uintptr_t)chunk_lo) : 0;
        if (last > first + 1) {
            memmove(&g_sg[first + 1], &g_sg[last], (size_t)(g_nsg - last) * sizeof *g_sg);
            g_nsg -= last - (first + 1);
        }
        return;
    }
    seg_t s = {.lo = (uintptr_t)lo, .hi = (uintptr_t)hi, .buf = buf, .boff = lo - chunk_lo, .bda = chunk_bda ? chunk_bda + (lo - chunk_lo) : 0, .refs = 1, .cpu_mapped = 0};
    sg_insert(&s);
}
static int vp_chunk_create(void *ctx, uint64_t lo, uint64_t hi, uint64_t *buf_id, uint64_t *bda, uint64_t *align) {
    (void)ctx; VkDeviceSize n = hi - lo;
    if (!vks_va_take(n)) { VRED("virtual pool chunk %#llx+%#llx: sparse VA space exhausted (%llu MiB free)", (unsigned long long)lo, (unsigned long long)n, (unsigned long long)(vks_va_free() >> 20)); return 0; }
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n, .usage = seg_usage(),
                             .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT};
    VkBuffer b = VK_NULL_HANDLE; VkResult r = vk.vkCreateBuffer(V.dev, &bi, NULL, &b);
    if (r || !b) { vks_va_give(n); VRED("virtual pool chunk %#llx+%#llx: vkCreateBuffer %d", (unsigned long long)lo, (unsigned long long)n, r); return 0; }
    VkMemoryRequirements mr = {0}; vk.vkGetBufferMemoryRequirements(V.dev, b, &mr);
    if (V.guest_type == UINT32_MAX || !((mr.memoryTypeBits >> V.guest_type) & 1) || (mr.alignment && (mr.alignment & (mr.alignment - 1)))) {
        VRED("virtual pool chunk %#llx+%#llx: incompatible memory requirements (bits %#x guest_type %u align %llu)",
             (unsigned long long)lo, (unsigned long long)n, mr.memoryTypeBits, V.guest_type, (unsigned long long)mr.alignment);
        vk.vkDestroyBuffer(V.dev, b, NULL); vks_va_give(n); return 0;
    }
    if (mr.alignment > VKA_VPOOL_PG) VRED_ONCE("virtual pool chunk alignment %llu > 4096: sub-page mappings will fail safely", (unsigned long long)mr.alignment);
    VkBufferDeviceAddressInfo bai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = b};
    VkDeviceAddress addr = vk.vkGetBufferDeviceAddress(V.dev, &bai);
    *buf_id = (uint64_t)(uintptr_t)b; *bda = (uint64_t)addr; *align = mr.alignment ? mr.alignment : VKA_VPOOL_PG;
    return 1;
}
static void vp_chunk_destroy(void *ctx, uint64_t lo, uint64_t hi, uint64_t buf_id) {
    (void)ctx;
    if (!buf_id) return;
    vks_buf_forget((VkBuffer)(uintptr_t)buf_id);
    vk.vkDestroyBuffer(V.dev, (VkBuffer)(uintptr_t)buf_id, NULL);
    vks_va_give(hi - lo);
}
static int vp_vseg_reserve(void *ctx, size_t extra) {
    (void)ctx;
    return sg_reserve((int)extra);
}
static int vp_collect_bind(void *ctx, const vka_vp_bind *b) {
    vp_bind_vec *bv = ctx;
    if (bv->n == bv->cap) { size_t c = bv->cap ? bv->cap * 2 : 16; vka_vp_bind *p = realloc(bv->b, c * sizeof *p); if (!p) return 0; bv->b = p; bv->cap = c; }
    bv->b[bv->n++] = *b;
    return 1;
}
static int vp_bind_flush(void *ctx, const vka_vp_bind *binds, size_t nbinds) {
    (void)ctx;
    if (!nbinds) return 1;
    size_t max_reqs = g_direct.active ? nbinds * 2 : nbinds;
    vks_buf_req *reqs = calloc(max_reqs, sizeof *reqs);
    if (!reqs) return 0;
    size_t nr = 0;
    for (size_t i = 0; i < nbinds; i++) {
        reqs[nr++] = (vks_buf_req){
            .buf = (VkBuffer)(uintptr_t)binds[i].buf_id,
            .at = binds[i].chunk_off,
            .n = binds[i].size,
            .mem = (VkDeviceMemory)(uintptr_t)binds[i].mem_id,
            .mem_off = binds[i].mem_off,
        };
        if (g_direct.active && binds[i].vaddr && binds[i].size) {
            uint64_t va = binds[i].vaddr, sz = binds[i].size;
            uint64_t al = g_direct.align ? g_direct.align : VKA_GMEM_DIRECT_MIN_PG;
            if (va >= g_direct.va_lo && sz <= g_direct.va_hi - va &&
                ((va | sz | (binds[i].mem_id ? binds[i].mem_off : 0)) & (al - 1)) == 0) {
                reqs[nr++] = (vks_buf_req){
                    .buf = g_direct_buf,
                    .at = va - g_direct.va_lo,
                    .n = sz,
                    .mem = (VkDeviceMemory)(uintptr_t)binds[i].mem_id,
                    .mem_off = binds[i].mem_id ? binds[i].mem_off : 0,
                };
                if (binds[i].mem_id) g_direct.vp_binds++; else g_direct.vp_unbinds++;
            } else {
                g_direct.degraded = 1;
                if (va < g_direct.va_lo || sz > g_direct.va_hi - va) g_direct.rej_oob++; else g_direct.rej_align++;
                VRED_ONCE("DM_VK_GMEM_DIRECT: vpool %s %#llx+%#llx outside/unaligned for [%#llx, %#llx) align %llu",
                          binds[i].mem_id ? "bind" : "unbind", (unsigned long long)va, (unsigned long long)sz,
                          (unsigned long long)g_direct.va_lo, (unsigned long long)g_direct.va_hi, (unsigned long long)al);
                if (binds[i].mem_id) { free(reqs); return 0; }   // refuse partial VPOOL map invisible to g_direct_buf
            }
        }
    }
    int ok = vks_buf_bind_batch(reqs, (uint32_t)nr);
    free(reqs);
    return ok;
}
static int vp_segvec_bind(void *ctx, const vka_vp_bind *b) {
    segvec *v = ctx;
    if (v->nvu == v->cvu) { int c = v->cvu ? v->cvu * 2 : 16; vp_unbind *p = realloc(v->vu, (size_t)c * sizeof *p); if (!p) { v->vu_oom = 1; return 0; } v->vu = p; v->cvu = c; }
    v->vu[v->nvu++] = (vp_unbind){(VkBuffer)(uintptr_t)b->buf_id, b->chunk_off, b->size};
    if (g_direct.active && b->vaddr && b->size) direct_queue_segvec_unbind(b->vaddr, b->size, v);
    return 1;
}
static void vp_detach_phys(VkDeviceMemory mem, segvec *v) {   // caller holds g_pl and g_rw for writing
    static const vka_vp_ops ops = {.bind_emit = vp_segvec_bind, .vseg_del = vp_vseg_del};
    if (vka_vp_detach_phys(&g_vptab, (uint64_t)(uintptr_t)mem, &ops, v)) {
        // Defer queuing v->vu[] until unplace_all() has drained the worker and waited for GPU fence completion.
        v->vp_flush = 1;
    }
}
int mtl_vpool_map(uint64_t vpool_lo, uint64_t vpool_hi, uint64_t vaddr, uint64_t size, uint64_t paddr) {
    if (!size) return 1;
    if (!vpool_on()) return 0;
    vp_bind_vec bv = {0};
    vka_vp_phys_seg *ps = NULL; size_t nps = 0, cps = 0;
    pthread_mutex_lock(&g_pl);
    vka_vp_pool *p = vka_vp_ensure_pool(&g_vptab, vpool_lo, vpool_hi, vp_chunk_sz());
    if (!p || vaddr < p->lo || vaddr > p->hi || size > p->hi - vaddr) { pthread_mutex_unlock(&g_pl); return 0; }
    pthread_rwlock_wrlock(&g_rw);
    int k = sg_find((uintptr_t)paddr);
    int ps_oom = 0;
    for (uint64_t cur = paddr; cur < paddr + size && k >= 0 && k < g_nsg;) {
        if (!g_sg[k].cpu_mapped || !g_sg[k].mem || g_sg[k].hi <= (uintptr_t)cur) { k++; continue; }
        if (g_sg[k].lo >= (uintptr_t)(paddr + size)) break;
        if (nps == cps) { size_t c = cps ? cps * 2 : 8; vka_vp_phys_seg *np = realloc(ps, c * sizeof *np); if (!np) { ps_oom = 1; break; } ps = np; cps = c; }
        ps[nps++] = (vka_vp_phys_seg){g_sg[k].lo, g_sg[k].hi, (uint64_t)(uintptr_t)g_sg[k].mem};
        cur = g_sg[k].hi; k++;
    }
    static const vka_vp_ops ops = {
        .chunk_create = vp_chunk_create,
        .chunk_destroy = vp_chunk_destroy,
        .bind_emit = vp_collect_bind,
        .bind_flush = vp_bind_flush,
        .vseg_reserve = vp_vseg_reserve,
        .vseg_add = vp_vseg_add,
        .vseg_del = vp_vseg_del,
    };
    int ok = !ps_oom && vka_vp_map_range(p, vaddr, size, paddr, ps, nps, &ops, &bv);
    pthread_rwlock_unlock(&g_rw);
    free(ps);
    if (!ok) VRED("virtual pool map %#llx+%#llx -> phys %#llx: failed (%zu physical segs found)", (unsigned long long)vaddr, (unsigned long long)size, (unsigned long long)paddr, nps);
    pthread_mutex_unlock(&g_pl);
    free(bv.b);
    return ok;
}
int mtl_vpool_unmap(uint64_t vpool_lo, uint64_t vpool_hi, uint64_t vaddr, uint64_t size) {
    if (!size) return 1;
    if (!vka_ok()) return 0;
    if (vaddr < vpool_lo || vaddr > vpool_hi || size > vpool_hi - vaddr || ((vaddr | size) & (VKA_VPOOL_PG - 1))) return 0;
    vp_bind_vec bv = {0};
    int ok = 1;
    pthread_mutex_lock(&g_pl);
    vka_vp_pool *p = vka_vp_find(&g_vptab, vpool_lo);
    if (p) {
        static const vka_vp_ops ops = {
            .bind_emit = vp_collect_bind,
            .bind_flush = vp_bind_flush,
            .vseg_reserve = vp_vseg_reserve,
            .vseg_del = vp_vseg_del,
        };
        pthread_rwlock_wrlock(&g_rw);
        ok = vka_vp_unmap_range(p, vaddr, size, &ops, &bv);
        pthread_rwlock_unlock(&g_rw);
        if (!ok) VRED("virtual pool unmap %#llx+%#llx: failed", (unsigned long long)vaddr, (unsigned long long)size);
    }
    pthread_mutex_unlock(&g_pl);
    free(bv.b);
    return ok;
}
int mtl_vpool_unmap_defer(uint64_t vpool_lo, uint64_t vpool_hi, uint64_t vaddr, uint64_t size, uint64_t fence) {
    if (!size) return 1;
    if (!vka_ok()) return 0;
    if (vaddr < vpool_lo || vaddr > vpool_hi || size > vpool_hi - vaddr || ((vaddr | size) & (VKA_VPOOL_PG - 1))) return 0;
    int ok = 1;
    pthread_mutex_lock(&g_pl);
    vka_vp_pool *p = vka_vp_find(&g_vptab, vpool_lo);
    if (p && p->lo == vpool_lo && p->hi == vpool_hi) {
        ok = vka_vp_defer_unmap(p, vaddr, size, fence);
        if (!ok) VRED("virtual pool defer unmap %#llx+%#llx: failed", (unsigned long long)vaddr, (unsigned long long)size);
    }
    pthread_mutex_unlock(&g_pl);
    return ok;
}
void mtl_vpool_drain(uint64_t vpool_lo, uint64_t vpool_hi, uint64_t done_fence, int all) {
    if (!vka_ok()) return;
    vp_bind_vec bv = {0};
    pthread_mutex_lock(&g_pl);
    vka_vp_pool *p = vka_vp_find(&g_vptab, vpool_lo);
    if (p && p->lo == vpool_lo && p->hi == vpool_hi && p->ndefers) {
        static const vka_vp_ops ops = {
            .bind_emit = vp_collect_bind,
            .bind_flush = vp_bind_flush,
            .vseg_reserve = vp_vseg_reserve,
            .vseg_del = vp_vseg_del,
        };
        pthread_rwlock_wrlock(&g_rw);
        int ok = vka_vp_drain_defers(p, done_fence, all, &ops, &bv);
        pthread_rwlock_unlock(&g_rw);
        if (!ok) VRED("virtual pool drain %#llx+%#llx (done=%llu): failed", (unsigned long long)vpool_lo, (unsigned long long)(vpool_hi - vpool_lo), (unsigned long long)done_fence);
    }
    pthread_mutex_unlock(&g_pl);
    free(bv.b);
}
int mtl_vpool_overwrites(uint64_t vpool_lo, uint64_t vpool_hi, uint64_t vaddr, uint64_t size, uint64_t paddr) {
    if (!size || !vka_ok()) return 0;
    pthread_mutex_lock(&g_pl);
    const vka_vp_pool *p = vka_vp_find(&g_vptab, vpool_lo);
    int over = p && p->lo == vpool_lo && p->hi == vpool_hi ? vka_vp_overwrites(p, vaddr, size, paddr) : 0;
    pthread_mutex_unlock(&g_pl);
    return over;
}
void mtl_vpool_drop(uint64_t vpool_lo, uint64_t vpool_hi) {
    if (!vka_ok()) return;
    vka_worker_drain();
    pthread_mutex_lock(&g_pl);
    int has_live = vka_vp_pool_has_live(&g_vptab, vpool_lo, vpool_hi);
    pthread_mutex_unlock(&g_pl);
    int gpu = 1;
    if (has_live) {
        uint64_t fence = vka_fence_last();
        gpu = vka_wait_done(fence, vka_hang_ns()) && !vka_hung();
    }
    vp_bind_vec bv = {0};
    static const vka_vp_ops drop_ops = {
        .bind_emit = vp_collect_bind,
        .bind_flush = vp_bind_flush,
        .vseg_del = vp_vseg_del,
    };
    pthread_mutex_lock(&g_pl);
    pthread_rwlock_wrlock(&g_rw);
    int begun = vka_vp_begin_drop(&g_vptab, vpool_lo, vpool_hi, &drop_ops, &bv);
    pthread_rwlock_unlock(&g_rw);
    pthread_mutex_unlock(&g_pl);
    free(bv.b);
    if (!begun) return;
    uint64_t fence = vka_fence_last();
    if (fence > vka_done()) gpu = vka_wait_done(fence, vka_hang_ns()) && !vka_hung();
    int flush_ok = gpu && vks_flush_wait();
    if (!flush_ok) {
        VRED("virtual pool %#llx+%#llx drop: GPU/sparse work did not finish%s: keeping chunk VkBuffers", (unsigned long long)vpool_lo, (unsigned long long)(vpool_hi - vpool_lo), vka_hung() ? " (GPU hang)" : "");
        return;
    }
    vka_vp_pool dropped = {0};
    pthread_mutex_lock(&g_pl);
    int have = vka_vp_take_pool(&g_vptab, vpool_lo, vpool_hi, &dropped);
    pthread_mutex_unlock(&g_pl);
    if (!have) return;
    for (size_t i = 0; i < dropped.nchunk; i++) if (dropped.chunk[i].buf_id) {
        vks_buf_forget((VkBuffer)(uintptr_t)dropped.chunk[i].buf_id);
        vk.vkDestroyBuffer(V.dev, (VkBuffer)(uintptr_t)dropped.chunk[i].buf_id, NULL);
        vks_va_give(dropped.chunk[i].hi - dropped.chunk[i].lo);
    }
    free(dropped.maps); free(dropped.chunk);
}
// ---------- Hardware-SMMU direct virtual addressing window (DM_VK_GMEM_DIRECT) ----------
static int direct_emit_bind(void *ctx, uint32_t ci, uint64_t coff, uint64_t size, uint64_t mem_id, uint64_t mem_off) {
    (void)ctx; (void)ci;
    return vks_buf_bind(g_direct_buf, coff, size, (VkDeviceMemory)(uintptr_t)mem_id, mem_off);
}
static int direct_mirror_bind(uint64_t addr, uint64_t size, VkDeviceMemory mem, uint64_t mem_off, int is_vpool) {
    if (!g_direct.active || !size) return 1;
    int ok = vka_gmem_direct_split(&g_direct, addr, size, (uint64_t)(uintptr_t)mem, mem_off, direct_emit_bind, NULL);
    if (ok) {
        if (is_vpool) { if (mem) g_direct.vp_binds++; else g_direct.vp_unbinds++; }
        else { if (mem) g_direct.binds++; else g_direct.unbinds++; }
    } else {
        g_direct.degraded = 1;
        VRED_ONCE("DM_VK_GMEM_DIRECT: %s %#llx+%#llx failed (oob=%llu align=%llu fail=%llu; window [%#llx, %#llx))",
                  mem ? "bind" : "unbind", (unsigned long long)addr, (unsigned long long)size,
                  (unsigned long long)g_direct.rej_oob, (unsigned long long)g_direct.rej_align, (unsigned long long)g_direct.bind_fail,
                  (unsigned long long)g_direct.va_lo, (unsigned long long)g_direct.va_hi);
    }
    return ok;
}
static void direct_queue_segvec_unbind(uint64_t addr, uint64_t size, segvec *v) {
    if (!g_direct.active || !size) return;
    uint64_t al = g_direct.align ? g_direct.align : VKA_GMEM_DIRECT_MIN_PG;
    if (addr < g_direct.va_lo || size > g_direct.va_hi - addr || ((addr | size) & (al - 1)) != 0) {
        g_direct.degraded = 1;
        if (addr < g_direct.va_lo || size > g_direct.va_hi - addr) g_direct.rej_oob++; else g_direct.rej_align++;
        VRED_ONCE("DM_VK_GMEM_DIRECT: detach unbind %#llx+%#llx outside/unaligned for [%#llx, %#llx)",
                  (unsigned long long)addr, (unsigned long long)size,
                  (unsigned long long)g_direct.va_lo, (unsigned long long)g_direct.va_hi);
        return;
    }
    if (v->nvu == v->cvu) {
        int c = v->cvu ? v->cvu * 2 : 16;
        vp_unbind *p = realloc(v->vu, (size_t)c * sizeof *p);
        if (!p) { v->vu_oom = 1; return; }
        v->vu = p; v->cvu = c;
    }
    v->vu[v->nvu++] = (vp_unbind){g_direct_buf, addr - g_direct.va_lo, size};
    v->vp_flush = 1;
    g_direct.unbinds++;
}
void vka_mem_direct_init(void) {
    static pthread_once_t flow_once = PTHREAD_ONCE_INIT;
    pthread_once(&flow_once, flow_start);
    if (atomic_load_explicit(&g_direct_ready, memory_order_acquire) != 0) return;
    pthread_mutex_lock(&g_pl);
    if (atomic_load_explicit(&g_direct_ready, memory_order_relaxed) != 0) { pthread_mutex_unlock(&g_pl); return; }
    if (!VKA_ENV("DM_VK_GMEM_DIRECT", 1)) {
        VLOG("DM_VK_GMEM_DIRECT=0: hardware-SMMU direct virtual addressing disabled");
        atomic_store_explicit(&g_direct_ready, -1, memory_order_release);
        pthread_mutex_unlock(&g_pl);
        return;
    }
    if (!V.bda || !V.sparse_buf || !V.sparse_aliased || V.guest_type == UINT32_MAX || !vks_on()) {
        VLOG("DM_VK_GMEM_DIRECT: inactive (bda=%d sparse_buf=%d aliased=%d vks=%d)", V.bda, V.sparse_buf, V.sparse_aliased, vks_on());
        atomic_store_explicit(&g_direct_ready, -1, memory_order_release);
        pthread_mutex_unlock(&g_pl);
        return;
    }
    extern void svc_guest_range(uint8_t **base, size_t *size) __attribute__((weak));
    uint8_t *gb = NULL; size_t gs = 0;
    if (svc_guest_range) svc_guest_range(&gb, &gs);
    if (!gb || !gs) {
        VLOG("DM_VK_GMEM_DIRECT: inactive (no svc_guest_range)");
        atomic_store_explicit(&g_direct_ready, -1, memory_order_release);
        pthread_mutex_unlock(&g_pl);
        return;
    }
    uint64_t vp_lo = 0, vp_hi = 0;
    vka_vp_calc_window((uint64_t)(uintptr_t)gb, (uint64_t)gs, &vp_lo, &vp_hi);
    uint64_t va_lim = V.props.limits.sparseAddressSpaceSize;
    int env_gb = VKA_ENV("DM_VK_GMEM_DIRECT_GB", (int)VKA_GMEM_DIRECT_DEFAULT_GB);
    uint64_t max_win = env_gb > 0 ? ((uint64_t)env_gb << 30) : ((uint64_t)VKA_GMEM_DIRECT_DEFAULT_GB << 30);
    if (va_lim <= VKA_GMEM_DIRECT_SPARE_VA) {
        VLOG("DM_VK_GMEM_DIRECT: inactive (sparseAddressSpaceSize %llu MiB too small)", (unsigned long long)(va_lim >> 20));
        atomic_store_explicit(&g_direct_ready, -1, memory_order_release);
        pthread_mutex_unlock(&g_pl);
        return;
    }
    if (max_win > va_lim - VKA_GMEM_DIRECT_SPARE_VA) max_win = va_lim - VKA_GMEM_DIRECT_SPARE_VA;
    uint64_t va_lo = 0, va_hi = 0;
    if (!vka_gmem_direct_calc_window((uint64_t)(uintptr_t)gb, (uint64_t)gs, vp_lo, max_win, VKA_GMEM_DIRECT_GRAN, &va_lo, &va_hi)) {
        VLOG("DM_VK_GMEM_DIRECT: inactive (guest AS %#llx+%#llx + VPOOL does not fit in %llu GiB window)",
             (unsigned long long)(uintptr_t)gb, (unsigned long long)gs, (unsigned long long)(max_win >> 30));
        atomic_store_explicit(&g_direct_ready, -1, memory_order_release);
        pthread_mutex_unlock(&g_pl);
        return;
    }
    if (g_nsg > 0) {
        VLOG("DM_VK_GMEM_DIRECT: inactive (%d segments already placed before init)", g_nsg);
        atomic_store_explicit(&g_direct_ready, -1, memory_order_release);
        pthread_mutex_unlock(&g_pl);
        return;
    }
    uint64_t win_bytes = va_hi - va_lo;
    if (!vks_va_take(win_bytes)) {
        VLOG("DM_VK_GMEM_DIRECT: inactive (sparse VA reservation %llu GiB refused; %llu MiB free)",
             (unsigned long long)(win_bytes >> 30), (unsigned long long)(vks_va_free() >> 20));
        atomic_store_explicit(&g_direct_ready, -1, memory_order_release);
        pthread_mutex_unlock(&g_pl);
        return;
    }
    VkBufferCreateInfo bi = {
        VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = win_bytes,
        .usage = seg_usage(),
        .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    VkResult r = vk.vkCreateBuffer(V.dev, &bi, NULL, &buf);
    if (r || !buf) {
        VLOG("DM_VK_GMEM_DIRECT: inactive (single-VBO vkCreateBuffer %llu GiB returned %d; falling back to classic gmem_map)",
             (unsigned long long)(win_bytes >> 30), r);
        vks_va_give(win_bytes);
        atomic_store_explicit(&g_direct_ready, -1, memory_order_release);
        pthread_mutex_unlock(&g_pl);
        return;
    }
    VkMemoryRequirements mr = {0};
    vk.vkGetBufferMemoryRequirements(V.dev, buf, &mr);
    uint64_t align = mr.alignment ? mr.alignment : VKA_GMEM_DIRECT_MIN_PG;
    VkBufferDeviceAddressInfo bai = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buf};
    VkDeviceAddress bda = vk.vkGetBufferDeviceAddress(V.dev, &bai);
    int req_ok = ((mr.memoryTypeBits >> V.guest_type) & 1) && align <= VKA_GMEM_DIRECT_MIN_PG &&
                 (align & (align - 1)) == 0 && bda != 0 && (bda & (align - 1)) == 0;
    if (!req_ok) {
        VLOG("DM_VK_GMEM_DIRECT: inactive (incompatible VBO reqs: bits=%#x guest=%u align=%llu bda=%#llx)",
             mr.memoryTypeBits, V.guest_type, (unsigned long long)align, (unsigned long long)bda);
        vk.vkDestroyBuffer(V.dev, buf, NULL);
        vks_va_give(win_bytes);
        atomic_store_explicit(&g_direct_ready, -1, memory_order_release);
        pthread_mutex_unlock(&g_pl);
        return;
    }
    // 2-page hardware self-test at offset 0 and offset win_bytes - 4096 (verifies 64-bit >4 GiB KGSL target_offset).
    VkMemoryAllocateInfo tai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = align, .memoryTypeIndex = V.guest_type};
    VkDeviceMemory tmem = VK_NULL_HANDLE;
    int test_ok = 0;
    if (!vk.vkAllocateMemory(V.dev, &tai, NULL, &tmem) && tmem) {
        vks_buf_req b2[2] = {
            {.buf = buf, .at = 0, .n = align, .mem = tmem, .mem_off = 0},
            {.buf = buf, .at = win_bytes - align, .n = align, .mem = tmem, .mem_off = 0},
        };
        vks_buf_req u2[2] = {
            {.buf = buf, .at = 0, .n = align, .mem = VK_NULL_HANDLE, .mem_off = 0},
            {.buf = buf, .at = win_bytes - align, .n = align, .mem = VK_NULL_HANDLE, .mem_off = 0},
        };
        if (vks_buf_bind_batch(b2, 2) && vks_flush_wait() &&
            vks_buf_bind_batch(u2, 2) && vks_flush_wait() &&
            vks_buf_bind_batch(b2, 2) && vks_flush_wait() &&
            vks_buf_bind_batch(u2, 2) && vks_flush_wait())
            test_ok = 1;
        if (test_ok) vk.vkFreeMemory(V.dev, tmem, NULL);
    }
    if (!test_ok) {
        VLOG("DM_VK_GMEM_DIRECT: inactive (2-page high/low sparse bind self-test failed on %llu GiB VBO; falling back to classic gmem_map)",
             (unsigned long long)(win_bytes >> 30));
        vks_buf_forget(buf);
        vk.vkDestroyBuffer(V.dev, buf, NULL);
        vks_va_give(win_bytes);
        atomic_store_explicit(&g_direct_ready, -1, memory_order_release);
        pthread_mutex_unlock(&g_pl);
        return;
    }
    g_direct = (vka_gmem_direct_state){
        .va_lo = va_lo, .va_hi = va_hi, .bda_base = (uint64_t)bda, .delta = (uint64_t)bda - va_lo,
        .chunk_sz = win_bytes, .align = align, .nchunks = 1, .active = 1,
    };
    g_direct_buf = buf;
    atomic_store_explicit(&g_direct_ready, 1, memory_order_release);
    pthread_mutex_unlock(&g_pl);
    VLOG("DM_VK_GMEM_DIRECT: active single-VBO window [%#llx, %#llx) (%llu GiB) -> BDA %#llx (delta %#llx, align %llu, spare VA %llu GiB; 2-page high/low self-test PASS)",
         (unsigned long long)va_lo, (unsigned long long)va_hi, (unsigned long long)(win_bytes >> 30),
         (unsigned long long)bda, (unsigned long long)g_direct.delta, (unsigned long long)align,
         (unsigned long long)(vks_va_free() >> 30));
}
int vka_mem_direct_active(void) {
    return atomic_load_explicit(&g_direct_ready, memory_order_acquire) == 1;
}
int vka_mem_direct_info(uint64_t *va_lo, uint64_t *va_hi, uint64_t *delta) {
    if (atomic_load_explicit(&g_direct_ready, memory_order_acquire) != 1) return 0;
    if (va_lo) *va_lo = g_direct.va_lo;
    if (va_hi) *va_hi = g_direct.va_hi;
    if (delta) *delta = g_direct.delta;
    return 1;
}
int vka_mem_direct_window(uint64_t *va_lo, uint64_t *va_hi) {
    return vka_mem_direct_info(va_lo, va_hi, NULL);
}
int mtl_addr(uint64_t addr, uint64_t len, void **buf, uint64_t *off) {
    VkBuffer b; VkDeviceSize o;
    if (!vka_addr(addr, len, &b, &o, NULL)) { if (off) *off = 0; return 0; }
    if (buf) *buf = (void *)b; if (off) *off = o; return 1;
}
uint64_t vka_mem_placed_nolock(void) { return g_placed_bytes; }
uint64_t vka_mem_placed_bytes(uint64_t *peak) { pthread_rwlock_rdlock(&g_rw); uint64_t n = g_placed_bytes; if (peak) *peak = g_placed_peak; pthread_rwlock_unlock(&g_rw); return n; }

// ---------- The process's memory maps ----------
// Linux lets a process have vm.max_map_count mappings (65,530); past it every mmap, mprotect or munmap that needs one more fails with ENOMEM, in any thread: the alias
// region's MapPhysicalMemory (hle_svc.c: FATAL SVC 0x2c mprotect ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¦ errno=12), scudo, the garbage collector. The dirty-page tracker's write protections split placed
// memory, and the GPU driver's mappings (kgsl) never merge again: each split stays until the segment goes. Blocks (nvn_dirty.c, DM_DIRTY_BLOCK_KB) bound the splits
// to a placed pool's bytes / 64 KiB, which is still more than the limit for a game with gigabytes of placed texture pools that it writes over a long session (Mario Kart
// World: 34-36k maps at its title, the limit after about seven minutes of racing). So a thread reads the count every DM_VK_MAPS_PERIOD_S seconds (5), with the pieces of
// each placed segment (vka_mapbudget.h vkmb_line), and
// - makes the tracker coarser as the count climbs (vkmb_block: blocks from 40 % of the limit, 4 times larger at 50, 60 and 70 %): new splits land on fewer boundaries;
// - past DM_VK_MAPS_BUDGET percent (75) makes the CPU map of the segments with the most pieces again in one piece (compact), down to 55 %. That is a swap like a
//   placement's: the tracker is held over the segment (its protected pages released and stamped: their textures upload again), the CPU map is taken down and the
//   same memory mapped placed again at the same address, faulted in before any protection splits it (see prefault), the range's other protections put back. The
//   memory, its buffer and its GPU address stay: the GPU does not see it. Threads that touch the range meanwhile wait in the swap's fault hook. At most every 20 s
//   and DM_VK_MAPS_COMPACT_N segments (8) a round. DM_VK_MAPS_COMPACT=0 turns it off; DM_VK_MAPS=0 the whole thread.
// Open: between the unmap and the placed map (microseconds) a system call that reads or writes the range (not through the host's pre-write hook) fails with EFAULT
// instead of waiting, as during a give-back (unplace)
typedef struct { long total, guest, placed, out_kgsl, adj_same, adj_touch; } mscan;   // adj_*: neighbours inside the guest block that touch (end = start) / that touch and have the same permissions and name (the kernel would have merged them but for their flags or offsets)
static uint64_t *g_ms_lo, *g_ms_hi; static int *g_ms_pc, *g_ms_fa, g_ms_cap;   // the segments as the scan saw them, their pieces, exported alias or not (the maps thread's own)
static vkmb_hist g_ms_ghist;   // the maps inside the guest block by (name, permissions, size), with g_ms_hist (the maps thread's own)
static vkmb_hist g_ms_hist;   // the maps outside the guest block by (name, permissions, size), when DM_VK_MAPS_HIST is on (the maps thread's own)
static int maps_scan(mscan *o, int nseg, uintptr_t glo, uintptr_t ghi, vkmb_hist *hist, vkmb_hist *ghist) {
    memset(o, 0, sizeof *o); if (nseg) memset(g_ms_pc, 0, (size_t)nseg * sizeof *g_ms_pc);
    if (hist) vkmb_hist_reset(hist);
    if (ghist) vkmb_hist_reset(ghist);
    uint64_t pv_hi = 0; char pv_perms[5] = ""; char pv_name[VKMB_NAME] = "";   // the previous map of the guest block
    int fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC); if (fd < 0) return 0;
    static char b[131072]; size_t have = 0; ssize_t k = 0;
    for (;;) {
        if (have == sizeof b) { k = -1; break; }   // a line longer than the buffer: not the maps' text
        if ((k = read(fd, b + have, sizeof b - have)) <= 0) break;
        have += (size_t)k; size_t s = 0;
        for (size_t i = 0; i < have; i++) if (b[i] == '\n') {
            uint64_t a; int kg;
            if (vkmb_line(b + s, i - s, &a, &kg)) {
                o->total++;
                if (a >= glo && a < ghi) { o->guest++; int g = vkmb_seg(g_ms_lo, g_ms_hi, nseg, a); if (g >= 0) { o->placed++; g_ms_pc[g]++; }
                    if (ghist) {
                        vkmb_hist_add(ghist, b + s, i - s);
                        uint64_t lo, hi; char pm[5]; const char *nm; size_t nl; char key[VKMB_NAME];
                        if (vkmb_fields(b + s, i - s, &lo, &hi, pm, &nm, &nl)) {
                            vkmb_norm(nm, nl, key);
                            if (pv_hi == lo) { o->adj_touch++; if (!strcmp(pm, pv_perms) && !strcmp(key, pv_name)) o->adj_same++; }
                            pv_hi = hi; memcpy(pv_perms, pm, 5); memcpy(pv_name, key, VKMB_NAME);
                        }
                    } }
                else { o->out_kgsl += kg; if (hist) vkmb_hist_add(hist, b + s, i - s); }
            }
            s = i + 1;
        }
        memmove(b, b + s, have - s); have -= s;
    }
    close(fd);
    return k == 0;
}
// One segment's CPU map made again in one piece (see above). Caller holds g_pl. 1 = done, 0 = the segment is no longer there as the scan saw it
static int compact(uintptr_t lo, uintptr_t hi) {
    int k = sg_find(lo); if (k < 0 || g_sg[k].lo != lo || g_sg[k].hi != hi) return 0;   // given back (or placed again) since the scan
    // An exported alias (vka_fd_alias.h) is the host's own mmap of the memory's fd, and the driver's map of it lives elsewhere: unmap_placed would take that map
    // down and a placed map is not what the alias is (on a driver without placed maps it lands elsewhere and the host stops). The maps thread never picks one
    if (g_sg[k].fd_alias || !g_sg[k].cpu_mapped) return 0;
    VkDeviceMemory mem = g_sg[k].mem; size_t n = hi - lo;
    nvn_dirty_hold((const void *)lo, n);   // (as place: no protection of the tracker's in the range until the swap ends)
    prun pr[MAXRUN]; int npr = prot_runs(lo, hi, pr, MAXRUN), exact = prot_known(pr, &npr, lo, hi);
    swap_begin(lo, hi);
    unmap_placed(mem);   // (the bytes stay in the memory: nothing to copy, and a write before this is not lost)
    sw_hole_check(lo, n, 0, "compacting pool memory");
    int ok = 0; VkResult r = VK_SUCCESS;
    for (int t = 0; t < 2 && !ok; t++) {
        VkMemoryMapPlacedInfoEXT pi = {VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT, .pPlacedAddress = (void *)lo};
        VkMemoryMapInfoKHR mi = {VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR, .pNext = &pi, .flags = VK_MEMORY_MAP_PLACED_BIT_EXT, .memory = mem, .offset = 0, .size = V.placed_range ? n : VK_WHOLE_SIZE};
        void *q = NULL;
        if (!(r = vk.vkMapMemory2KHR(V.dev, &mi, &q)) && q == (void *)lo) ok = 1;
        else if (!r) unmap_placed(mem);
    }
    // The memory was mapped at this address before; without its map the GPU and the CPU would see different bytes (the segment's lookups still name it)
    if (!ok) die("compacting pool memory %#lx+%#zx: the placed map at the same address failed (%d)", (unsigned long)lo, n, r);
    prefault(lo, hi);   // before any protection splits it (see prefault)
    prot_apply(pr, npr);
    swap_end_ok(exact);
    swap_end();
    nvn_dirty_unhold();
    return 1;
}
// The largest groups of maps outside the guest block (vka_mapbudget.h vkmb_hist), from DM_VK_MAPS_HIST percent of vm.max_map_count (40, the share where the dirty
// tracker starts coarsening; 0 off): when the count climbs past it, at each further 10 % step, and every 30 s while it stays over. The count falls and climbs again
// in cycles, so each climb past the share gets its own lines
static void maps_hist_log(const mscan *m, int pct, int step, int hist_pct, uint64_t now) {
    static int armed = 1, last_step = -1; static uint64_t last_ns;
    if (hist_pct <= 0) return;
    if (pct < hist_pct) { armed = 1; last_step = -1; return; }
    if (!armed && step <= last_step && now - last_ns < 30000000000ull) return;
    const vkmb_hist *h = &g_ms_hist; int idx[10], n = vkmb_hist_top(h, idx, 10), groups = 0;
    for (int i = 0; i < VKMB_HCAP; i++) groups += h->e[i].used;
    VLOG("memory maps outside the guest block: %ld of %ld in all (%d %% of the limit), %.0f MiB, in %d groups of (name, permissions, size)%s; the largest by maps (DM_VK_MAPS_HIST):",
         m->total - m->guest, m->total, pct, h->bytes / 1048576.0, groups, h->dropped ? ", some not sorted: the table is full" : "");
    for (int j = 0; j < n; j++) {
        const vkmb_hent *e = &h->e[idx[j]];
        VLOG("  maps outside #%d: %ld maps (%.1f %%), %.1f MiB: %s %s %s", j + 1, e->n, h->lines ? e->n * 100.0 / h->lines : 0.0, e->bytes / 1048576.0,
             e->perms, vkmb_bucket_name[e->bucket], e->name);
    }
    if (h->dropped) VLOG("  maps outside: %ld maps not sorted (more than %d groups)", h->dropped, VKMB_HCAP);
    {   // the guest block's own: what its maps are (a split from a protection, a fixed map of another flag set, a kgsl piece) and how many neighbours touch
        const vkmb_hist *g = &g_ms_ghist; int gi[10], gn = vkmb_hist_top(g, gi, 10);
        VLOG("memory maps inside the guest block: %ld, %.0f MiB; %ld touch the map before them, %ld of those with the same permissions and name (the kernel merges such neighbours unless their flags or file offsets differ); the largest by maps:",
             m->guest, g->bytes / 1048576.0, m->adj_touch, m->adj_same);
        for (int j = 0; j < gn; j++) {
            const vkmb_hent *e = &g->e[gi[j]];
            VLOG("  maps inside #%d: %ld maps (%.1f %%), %.1f MiB: %s %s %s", j + 1, e->n, g->lines ? e->n * 100.0 / g->lines : 0.0, e->bytes / 1048576.0, e->perms, vkmb_bucket_name[e->bucket], e->name);
        }
        if (g->dropped) VLOG("  maps inside: %ld maps not sorted (more than %d groups)", g->dropped, VKMB_HCAP);
    }
    void vka_pso_builds_log(void); vka_pso_builds_log();   // the compiles running now (the driver's compiler is the suspect for the scudo secondary maps)
    armed = 0; last_step = step; last_ns = now;
}
static void maps_tick(int *line_due) {
    static uint64_t last_compact_ns, last_line_ns; static int last_step = -1, last_pct = -1, nred_read, nred_cover;
    int mx = 0; plat_maps_count(&mx);   // (vm.max_map_count, read once)
    uint8_t *gb; size_t gs; void svc_guest_range(uint8_t **base, size_t *size); svc_guest_range(&gb, &gs);
    pthread_rwlock_rdlock(&g_rw);
    int nseg = g_nsg;
    if (nseg > g_ms_cap) { int c = nseg + nseg / 2 + 64; g_ms_lo = realloc(g_ms_lo, (size_t)c * 8); g_ms_hi = realloc(g_ms_hi, (size_t)c * 8); g_ms_pc = realloc(g_ms_pc, (size_t)c * sizeof *g_ms_pc); g_ms_fa = realloc(g_ms_fa, (size_t)c * sizeof *g_ms_fa); g_ms_cap = c; }
    for (int i = 0; i < nseg; i++) { g_ms_lo[i] = g_sg[i].lo; g_ms_hi[i] = g_sg[i].hi; g_ms_fa[i] = g_sg[i].fd_alias || !g_sg[i].cpu_mapped; }
    pthread_rwlock_unlock(&g_rw);
    int hist_pct = VKA_ENV("DM_VK_MAPS_HIST", 40);
    int need_hist = hist_pct > 0 && (last_pct < 0 || last_pct >= hist_pct - 5);
    mscan m; uint64_t t0 = mono_ns();
    if (!maps_scan(&m, nseg, (uintptr_t)gb, (uintptr_t)gb + gs, need_hist ? &g_ms_hist : NULL, need_hist ? &g_ms_ghist : NULL) || !m.total) { if (!nred_read++) VRED("memory maps: /proc/self/maps could not be read: the maps budget is off"); return; }
    double scan_ms = (mono_ns() - t0) / 1e6;
    atomic_store(&g_maps_n, (int)m.total); atomic_store(&g_maps_max, mx);
    int pct = (int)(m.total * 100 / mx), step = pct / 10, act = 0;
    last_pct = pct;
    size_t want = vkmb_block(m.total, mx, 64 << 10), had = nvn_dirty_block_bytes();
    if (want > had) { nvn_dirty_block_at_least(want); act = 1; }
    long shed = vkmb_shed(m.total, mx, VKA_ENV("DM_VK_MAPS_BUDGET", VKMB_BUDGET_PCT), VKMB_TARGET_PCT);
    int npieced = 0; long inseg = 0; for (int i = 0; i < nseg; i++) if (g_ms_pc[i] > 1) { npieced++; inseg += g_ms_pc[i] - 1; }
    if (shed > 0 && VKA_ENV("DM_VK_MAPS_COMPACT", 1) && mono_ns() - last_compact_ns >= 20000000000ull) {
        int maxn = VKA_ENV("DM_VK_MAPS_COMPACT_N", 8); if (maxn < 1) maxn = 1; if (maxn > 256) maxn = 256;
        int idx[256]; long covered = 0, shed_done = 0; int k = vkmb_pick(g_ms_pc, g_ms_fa, nseg, shed, idx, maxn, &covered), done = 0;
        uint64_t c0 = mono_ns(), bytes = 0;
        for (int j = 0; j < k; j++) {
            pthread_mutex_lock(&g_pl);
            if (compact((uintptr_t)g_ms_lo[idx[j]], (uintptr_t)g_ms_hi[idx[j]])) { done++; shed_done += g_ms_pc[idx[j]] - 1; bytes += g_ms_hi[idx[j]] - g_ms_lo[idx[j]]; }
            pthread_mutex_unlock(&g_pl);
        }
        last_compact_ns = mono_ns(); act = 1;
        VLOG("memory maps: %ld of %d (%d %%), over the budget: %d placed segments (%.0f MiB) made one piece each again, about %ld maps fewer, %.1f ms (their textures upload again)",
             m.total, mx, pct, done, bytes / 1048576.0, shed_done, (mono_ns() - c0) / 1e6);
        if (covered < shed && nred_cover < 4) { nred_cover++;
            VRED("memory maps: %ld of %d, %ld over the target: placed memory's pieces cover only %ld of them (%ld maps in placed memory, %ld more in the guest block, %ld outside it)",
                 m.total, mx, shed, covered, m.placed, m.guest - m.placed, m.total - m.guest); }
        if (covered < shed && (m.guest - m.placed) > 2000) {
            nvn_dirty_release_all();
            act = 1;
            VLOG("memory maps: released dirty tracking protections across all pools to merge %ld guest anonymous maps", m.guest - m.placed);
        }
    }
    uint64_t now = mono_ns();
    if (*line_due || act || step != last_step || now - last_line_ns >= 60000000000ull) {
        VLOG("memory maps: %ld of %d (vm.max_map_count, %d %%): placed memory %ld in %d segments (%d split, %ld pieces more than one each), guest block anonymous %ld, outside the guest block %ld (%ld of them kgsl); dirty tracking by %s%zu KiB; read in %.1f ms (DM_VK_MAPS); the driver's CPU maps kept after vkUnmapMemory %llu of %llu",
             m.total, mx, pct, m.placed, nseg, npieced, inseg, m.guest - m.placed, m.total - m.guest, m.out_kgsl,
             nvn_dirty_block_bytes() ? "blocks of " : "pages of ", nvn_dirty_block_bytes() ? nvn_dirty_block_bytes() >> 10 : (size_t)getpagesize() >> 10, scan_ms,
             (unsigned long long)atomic_load(&g_um_kept), (unsigned long long)atomic_load(&g_um_n));
        void vka_hostmem_log(void); vka_hostmem_log();   // the live Vulkan objects and the heap beside the maps (vka_hostmem.c): who holds the scudo blocks and kgsl maps
        last_line_ns = now; last_step = step; *line_due = 0;
    }
    if (need_hist) maps_hist_log(&m, pct, step, hist_pct, now);
}
static void *maps_main(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "vk-maps");
    int line_due = 1;
    for (;;) {
        int s = VKA_ENV("DM_VK_MAPS_PERIOD_S", 5); if (s < 1) s = 1;
        sleep((unsigned)s);
        maps_tick(&line_due);
    }
    return NULL;
}
static void maps_start_once(void) {
    if (!VKA_ENV("DM_VK_MAPS", 1)) { VLOG("DM_VK_MAPS=0: the memory maps are not counted (no budget for the dirty tracker, no compaction)"); return; }
    pthread_t th; if (pthread_create(&th, NULL, maps_main, NULL)) { VRED("memory maps: the counting thread did not start"); return; }
    pthread_detach(th);
}
static void maps_start(void) { static pthread_once_t o = PTHREAD_ONCE_INIT; pthread_once(&o, maps_start_once); }

// The `[mem] rss:` line (vka_rsslog.h; docs/reference/memory.md "A per-category RSS line"): where the process's RAM is, by category, every DM_MEM_RSSLOG seconds (60; 0 off)
// and at the first frame the game presents. Its own thread, never the render thread: /proc/self/smaps costs tens of ms with tens of thousands of maps and holds the
// address space's lock for each read, so it is read once a minute, in one pass of 128 KiB reads with no allocation
static void rss_slurp(const char *path, char *b, size_t n) {
    b[0] = 0; int fd = open(path, O_RDONLY | O_CLOEXEC); if (fd < 0) return;
    size_t have = 0; ssize_t k; while (have + 1 < n && (k = read(fd, b + have, n - 1 - have)) > 0) have += (size_t)k;
    close(fd); b[have] = 0;
}
static void rss_log(const char *why, int full_smaps) {
    static char buf[131072], roll[4096], mi[4096], line[1536];
    uint64_t t0 = mono_ns();
    if (!full_smaps) {
        // Periodic diagnostic reads O(1) kernel counters from /proc/self/status + /proc/meminfo
        // (< 0.5 ms, zero mmap_lock) instead of /proc/self/smaps or smaps_rollup (which still
        // walk 18k+ VMA page tables under mmap_read_lock for 70-188 ms on Linux 6.6 Android).
        rss_slurp("/proc/self/status", roll, sizeof roll);
        rss_slurp("/proc/meminfo", mi, sizeof mi);
        double ms = (mono_ns() - t0) / 1e6;
        uint64_t st = vkrs_kb(mi, "SwapTotal"), sf = vkrs_kb(mi, "SwapFree");
        LOG("[mem] rss: total %.0f MiB (anon %.0f, file %.0f, shmem %.0f, in swap %.0f); MemAvailable %.0f of %.0f MiB, swap in use %.0f of %.0f MiB (zram); read in %.1f ms (%s status, DM_MEM_RSSLOG_FULL=1 for full smaps)",
            vkrs_kb(roll, "VmRSS") / 1024.0, vkrs_kb(roll, "RssAnon") / 1024.0,
            vkrs_kb(roll, "RssFile") / 1024.0, vkrs_kb(roll, "RssShmem") / 1024.0,
            vkrs_kb(roll, "VmSwap") / 1024.0,
            vkrs_kb(mi, "MemAvailable") / 1024.0, vkrs_kb(mi, "MemTotal") / 1024.0,
            (st > sf ? st - sf : 0) / 1024.0, st / 1024.0, ms, why);
        return;
    }
    uint8_t *gb; size_t gs; void svc_guest_range(uint8_t **base, size_t *size); svc_guest_range(&gb, &gs);
    vkrs_t st; vkrs_init(&st);
    int fd = open("/proc/self/smaps", O_RDONLY | O_CLOEXEC); if (fd < 0) return;
    size_t have = 0; ssize_t k;
    for (;;) {
        if (have == sizeof buf) have = 0;   // a line longer than the buffer is not smaps' text: dropped
        if ((k = read(fd, buf + have, sizeof buf - have)) <= 0) break;
        have += (size_t)k; size_t s = 0;
        for (size_t i = 0; i < have; i++) if (buf[i] == '\n') { vkrs_line(&st, (uint64_t)(uintptr_t)gb, (uint64_t)(uintptr_t)gb + gs, buf + s, i - s); s = i + 1; }
        memmove(buf, buf + s, have - s); have -= s;
    }
    close(fd);
    double ms = (mono_ns() - t0) / 1e6;
    rss_slurp("/proc/self/smaps_rollup", roll, sizeof roll); rss_slurp("/proc/meminfo", mi, sizeof mi);
    vkrs_format(line, sizeof line, &st, roll, mi);
    LOG("[mem] rss: %s; read in %.0f ms (%s, DM_MEM_RSSLOG)", line, ms, why);
}
static void *rss_main(void *arg) {
    (void)arg; pthread_setname_np(pthread_self(), "vk-rss");
    const char *e = getenv("DM_MEM_RSSLOG"); int period = e && *e ? atoi(e) : 60;
    if (period <= 0) return NULL;
    int full = VKA_ENV("DM_MEM_RSSLOG_FULL", 0) != 0;
    uint64_t vka_frame(void); int first = 0; uint64_t last = mono_ns();
    for (;;) {
        sleep(1);
        uint64_t now = mono_ns();
        if (!first && vka_frame() > 0) { first = 1; last = now; rss_log("first frame", 1); }
        else if (now - last >= (uint64_t)period * 1000000000ull) { last = now; rss_log("periodic", full); }
    }
    return NULL;
}
static void rss_start_once(void) { pthread_t th; if (!pthread_create(&th, NULL, rss_main, NULL)) pthread_detach(th); }
static void rss_start(void) { static pthread_once_t o = PTHREAD_ONCE_INIT; pthread_once(&o, rss_start_once); }

// The hook hle_svc.c calls when it gives guest memory back (weak no-op there for the Apple builds; its region and open hooks stay the weak no-ops)
int dm_gfx_guest_release(uintptr_t lo, uintptr_t hi) { return vka_mem_release(lo, hi); }
// A guest code address as module and offset (log lines; vka_draw.c's dispatch census): 0 = in no module
int vka_mod_off(uint64_t addr, const char **name, uint64_t *off) {
    module_t *m = addr ? module_of((const void *)(uintptr_t)addr) : NULL;
    if (!m) return 0;
    *name = m->name; *off = addr - (uint64_t)(uintptr_t)m->base; return 1;
}
// ---------- File-backed pools (DM_MEM_FILEBACK; vka_fileback.h) ----------
// From Anka Native (EddizEge's MIT fork, v0.2.2; NOTICE.md). DM_MEM_FILEBACK (read once; default 1 with the shader kind, every game; 0 turns it off; the launcher's
// per-game "RAM saver (uses storage)" sets DM_MEM_FILEBACK_KINDS=shader,texture): a memory pool of the kinds DM_MEM_FILEBACK_KINDS names (default "shader";
// "shader,texture" adds the large ones) becomes, at
// nvnMemoryPoolInitialize (hle_nvn.c, after mtl_pool_add), a MAP_SHARED mapping of an unlinked sparse file in TMPDIR (the app's cache folder) instead of private anonymous
// memory, by the swap the placements use: the range read-only (writers wait in the fault hook and the pre-write hook), the pages that hold data copied into the file's
// mapping elsewhere, that mapping moved over the range with mremap, the protections put back. Why: a pool the GPU is not given is written once and read rarely on the CPU
// (the host hashes shader code, vka_tex.c reads texture storage to make its images), and as anonymous memory under pressure it sits in zram, which keeps ~0.6-0.7 of each
// byte in RAM; as clean file pages the kernel drops it and reads it back from flash when touched. Only pools the GPU has not been given: one placed later (mtl_pool_need)
// has its pages replaced by the placed map as any pool's (the bytes copied first), and that part of the file is punched out (fb_placed). At nvnMemoryPoolFinalize
// (mtl_pool_del) except for bounded whole shader pieces kept in place, what is still the file's goes back to anonymous memory with its bytes (the file's data extents) and the file range is punched; a release of guest memory
// under it (vka_mem_release) drops it (the host maps fresh pages there next). Kinds: shader = NVN_MEMORY_POOL_FLAGS_SHADER_CODE; texture = any other pool of
// DM_MEM_FILEBACK_MB (64) MiB or more that is neither virtual, physical nor compressible (a game's large texture pools: each area load writes what it streams into them to
// flash, so only when chosen). The shader kind needs a shader-code pool that stays unplaced: hle_nvn.c "Shader-code pools" (DM_VK_PLACE_SHADER_POOLS=0, the default)
// places one only for a command that hands the GPU data in it, not for the program addresses the game takes; with DM_VK_PLACE_SHADER_POOLS=1 its address places it and
// punches it out of the file at once, so the kind is off then (the copy and the flash writes would be for nothing). Shader code is written once per load and read on the
// CPU only (keys_hash), so its flash writes are about the game's shader code a boot. A failure
// leaves the range anonymous with its bytes ([RED] line), never half moved. Logged: each pool moved and given back (the first 8, then every 64th), the MiB moved and read
// back, the file's blocks on disk, the process's write_bytes since the first move (all of its writes to storage, not only these), the failures
static pthread_mutex_t g_fbmu = PTHREAD_MUTEX_INITIALIZER;   // the table and the file's size; lock order g_pl, then g_fbmu (never held across a swap)
static vkfb_tab g_fb; static _Atomic int g_fb_n;            // pieces still mapped from the file (g_fb_n: their count, read without the lock)
static int g_fb_fd = -2, g_fb_pm = -2, g_fb_err; static uint64_t g_fb_next;
static struct { uint64_t pools, moved, back, cut, fails, back_fails, gone, kept, reused, hit_bytes, spill_pools, spill_bytes, spill_fails; int64_t wb0; } g_fbs;
static vkfb_spill_budget g_spill_budget;
static uint64_t fb_mem_total_bytes(void) {
    FILE *f = fopen("/proc/meminfo", "re"); if (!f) return 0;
    char ln[128]; uint64_t kb = 0;
    while (fgets(ln, sizeof ln, f)) { unsigned long long v = 0; if (sscanf(ln, "MemTotal: %llu kB", &v) == 1) { kb = (uint64_t)v; break; } }
    fclose(f);
    return kb << 10;
}
static uint64_t fb_env_u64(const char *name, uint64_t def, uint64_t maxv) {
    const char *e = getenv(name);
    if (!e || !*e) return def;
    char *end = NULL;
    unsigned long long v = strtoull(e, &end, 10);
    if (!end || end == e || *end) return def;
    return (uint64_t)v > maxv ? maxv : (uint64_t)v;
}
static pthread_once_t g_fb_once=PTHREAD_ONCE_INIT;
static int g_fb_kinds, g_keep, g_rotate, g_fb_quarantine, g_unplace_spill;
static uint64_t g_spill_live_cap, g_spill_rate_cap, g_spill_session_cap;
static uint32_t g_spill_min_band;
static void fb_init_once(void) {
    int v=0;
    const char *e = getenv("DM_MEM_FILEBACK"), *k = getenv("DM_MEM_FILEBACK_KINDS");
    int on = e && *e ? atoi(e) > 0 : 1; v = 0;   // (default on: shader, plus lossless texture pools on <=12 GiB devices)
    if (on) {
        uint64_t mt = (!k || !*k) ? fb_mem_total_bytes() : 0;
        const char *ks = (k && *k) ? k : (mt && mt <= (12ull << 30) ? "shader,texture" : "shader");
        v = (strstr(ks, "shader") ? 1 : 0) | (strstr(ks, "texture") ? 2 : 0);
        if ((v & 1) && !nvn_shader_pools_deferred()) { v &= ~1; VLOG("file-backed pools: shader kind off: DM_VK_PLACE_SHADER_POOLS=1 places shader-code pools for their address"); }
        if (v) VLOG("file-backed pools (DM_MEM_FILEBACK): %s%s%s (DM_MEM_FILEBACK_KINDS=%s), an unlinked file in %s", v & 1 ? "shader-code pools" : "", v == 3 ? " and " : "",
             v & 2 ? "texture pools (lossless page-cache backing, zero mip drop)" : "", ks, getenv("TMPDIR") ? getenv("TMPDIR") : "(no TMPDIR: off)");
        if (!v && !strstr(ks, "shader") && !strstr(ks, "texture")) VRED("DM_MEM_FILEBACK_KINDS=%s names no kind (shader, texture): file-backed pools stay off", ks);
    }
    g_fb_kinds=v;
    const char *keep=getenv("DM_MEM_FILEBACK_KEEP_ON_FINALIZE"), *rot=getenv("DM_VK_RAM_NEXT_FB_ROTATE");
    const char *sp=getenv("DM_VK_UNPLACE_FILEBACK");
    g_keep=(v&1) && (!keep || !strcmp(keep,"1"));
    g_rotate=(!rot || !strcmp(rot,"1"));
    g_unplace_spill = on && (!sp || !strcmp(sp, "1"));
    g_spill_live_cap = fb_env_u64("DM_VK_UNPLACE_FILEBACK_MB", 192, 16384) << 20;
    g_spill_rate_cap = fb_env_u64("DM_VK_UNPLACE_FILEBACK_RATE_MB", 96, 16384) << 20;
    g_spill_session_cap = fb_env_u64("DM_VK_UNPLACE_FILEBACK_SESSION_MB", 768, 65536) << 20;
    g_spill_min_band = (uint32_t)fb_env_u64("DM_VK_UNPLACE_FILEBACK_MIN_BAND", 2, 3);
    if (!g_spill_live_cap || !g_spill_rate_cap || !g_spill_session_cap) g_unplace_spill = 0;
    VLOG("ASTRA RAM: KEEP_ON_FINALIZE=%d FB_ROTATE=%d UNPLACE_REUSE=%d spill=%d (live=%lluMiB rate=%lluMiB/60s session=%lluMiB min_band=%u) forced_finalized_drop=0",
         g_keep, g_rotate, VKA_ENV("DM_VK_UNPLACE_REUSE", 1), g_unplace_spill,
         (unsigned long long)(g_spill_live_cap >> 20), (unsigned long long)(g_spill_rate_cap >> 20),
         (unsigned long long)(g_spill_session_cap >> 20), g_spill_min_band);
}
static int fb_kinds(void) { pthread_once(&g_fb_once,fb_init_once); return g_fb_kinds; }
static int64_t proc_write_bytes(void) {   // /proc/self/io write_bytes, -1 unknown
    FILE *f = fopen("/proc/self/io", "re"); if (!f) return -1;
    char ln[128]; long long v = -1; while (fgets(ln, sizeof ln, f)) if (sscanf(ln, "write_bytes: %lld", &v) == 1) break;
    fclose(f); return v;
}
static int fb_open_locked(void) {   // caller holds g_fbmu
    if (g_fb_fd == -2) {
        const char *dir = getenv("TMPDIR"); g_fb_fd = dir && *dir ? vkfb_open(dir, &g_fb_err) : (g_fb_err = ENOENT, -1);
        g_fb_pm = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC); g_fbs.wb0 = proc_write_bytes();
        if (g_fb_fd < 0) VRED("file-backed pools: no unlinked file in TMPDIR %s (%s): pools stay anonymous memory", dir ? dir : "(unset)", strerror(g_fb_err));
        else VLOG("file-backed pools: unlinked file in %s (descriptor %d)%s", dir, g_fb_fd, g_fb_pm < 0 ? "; /proc/self/pagemap not readable: every readable page of a pool is looked at (zero pages still skipped)" : "");
    }
    return g_fb_fd;
}
static void fb_line(char *b, size_t n) {   // (caller holds g_fbmu) the state for the log lines
    int64_t d = g_fb_fd >= 0 ? vkfb_disk(g_fb_fd) : -1, wb = proc_write_bytes();
    snprintf(b, n, "%d pieces, %.1f MiB file-backed; moved %.1f MiB in %llu pools, read back %.1f MiB, %.1f MiB cut by placements or releases; file blocks %.1f MiB (reserved at each move, written or not); process write_bytes %.1f MiB since the first; %llu failures; kept %llu reused %llu (%.1f MiB ranges); spilled %llu (%.1f MiB, live %.1f MiB)",
             g_fb.n, vkfb_tab_bytes(&g_fb) / 1048576.0, g_fbs.moved / 1048576.0, (unsigned long long)g_fbs.pools, g_fbs.back / 1048576.0, g_fbs.cut / 1048576.0, d >= 0 ? d / 1048576.0 : -1.0,
             wb >= 0 && g_fbs.wb0 >= 0 ? (wb - g_fbs.wb0) / 1048576.0 : -1.0, (unsigned long long)(g_fbs.fails + g_fbs.back_fails + g_fbs.spill_fails),
             (unsigned long long)g_fbs.kept, (unsigned long long)g_fbs.reused, g_fbs.hit_bytes / 1048576.0,
             (unsigned long long)g_fbs.spill_pools, g_fbs.spill_bytes / 1048576.0, vkfb_spilled_bytes(&g_fb) / 1048576.0);
}
static int fb_unplace_want(uintptr_t lo, size_t n, uint32_t band, uint32_t avail_mib) {
    pthread_once(&g_fb_once, fb_init_once);
    if (!g_unplace_spill) return 0; // Quarantine is checked under g_fbmu in prepare.
    if (n < (1u << 20) || n > (4u << 20) || ((lo | n) & (VKFB_PG - 1))) return 0;
    if (band < g_spill_min_band && !(g_spill_min_band <= 1 && avail_mib > 0 && avail_mib < 1536)) return 0;
    return 1;
}
// Caller holds g_pl. Reserves g_fb table capacity and sparse file blocks BEFORE Vulkan is released.
static int fb_unplace_prepare(uintptr_t lo, uintptr_t hi, uint64_t now, int64_t *out_off, int *out_fd) {
    *out_off = -1; *out_fd = -1;
    if (hi <= lo) return 0;
    uint64_t n = (uint64_t)(hi - lo);
    pthread_mutex_lock(&g_fbmu);
    if (!g_unplace_spill || g_fb_quarantine || fb_open_locked() < 0 ||
        vkfb_has_overlap(&g_fb, lo, hi) ||
        !vkfb_spill_can(&g_spill_budget, now, n, vkfb_spilled_bytes(&g_fb),
                        g_spill_live_cap, g_spill_rate_cap, 60000000000ull, g_spill_session_cap) ||
        !vkfb_reserve(&g_fb)) {
        pthread_mutex_unlock(&g_fbmu);
        return 0;
    }
    int64_t off = vkfb_alloc(g_fb_fd, &g_fb_next, n);
    if (off < 0) {
        g_fbs.spill_fails++;
        pthread_mutex_unlock(&g_fbmu);
        return 0;
    }
    // Bound even a failed move. Serialize accounting by reservation time, not by fence start.
    vkfb_spill_charge(&g_spill_budget, now, n, 60000000000ull);
    *out_off = off;
    *out_fd = g_fb_fd;
    pthread_mutex_unlock(&g_fbmu);
    return 1;
}
// Caller holds g_pl. Publishes the successfully mremap'd file-backed piece into g_fb.
static int fb_unplace_commit(uintptr_t lo, uintptr_t hi, uint64_t off, uint64_t nz_bytes, uint64_t now) {
    pthread_mutex_lock(&g_fbmu);
    int ok = !g_fb_quarantine && vkfb_insert(&g_fb, (vkfb_piece){.lo = lo, .hi = hi, .off = off, .stamp = now, .shader = 0, .retained = 0, .spilled = 1});
    if (ok) {
        g_fbs.spill_pools++;
        g_fbs.spill_bytes += nz_bytes;
        atomic_store(&g_fb_n, g_fb.n);
    } else {
        g_fb_quarantine = 1;
        g_fbs.spill_fails++;
    }
    pthread_mutex_unlock(&g_fbmu);
    return ok;
}
// Caller holds g_pl. Punches a reserved range that was aborted, fell back, or proved all-zero.
static void fb_unplace_abort(uint64_t off, size_t n, int count_fail) {
    pthread_mutex_lock(&g_fbmu);
    if (g_fb_fd >= 0 && n) vkfb_punch(g_fb_fd, off, (uint64_t)n);
    if (count_fail) g_fbs.spill_fails++;
    pthread_mutex_unlock(&g_fbmu);
}
int dm_gfx_fileback_line(char *b, size_t n) {   // hle_nvn.c shp_report: the totals line (0: no pool was moved and none failed)
    pthread_mutex_lock(&g_fbmu);
    int any = g_fbs.pools || g_fbs.fails || g_fbs.spill_pools || g_fbs.spill_fails; if (any) fb_line(b, n);
    pthread_mutex_unlock(&g_fbmu);
    return any;
}
// The readable runs of a range (vka_fileback.h's copies): 0 = a run is not mapped or the runs were not read (not moved then)
static int fb_runs(uintptr_t lo, uintptr_t hi, prun *pr, int *npr, vkfb_run *rr, int *nrr) {
    *npr = prot_runs(lo, hi, pr, MAXRUN); *nrr = 0;
    if (!prot_known(pr, npr, lo, hi)) return 0;
    for (int i = 0; i < *npr; i++) if (pr[i].prot & PROT_READ) rr[(*nrr)++] = (vkfb_run){pr[i].lo, pr[i].hi};
    return 1;
}
void dm_gfx_pool_fileback(const void *mem, uint64_t size, int kind) {   // hle_nvn.c nvnMemoryPoolInitialize, after mtl_pool_add; kind 1 shader code, 2 other
    int k = fb_kinds(); if (!(k & kind) || !size) return;
    if (kind == 2) { static int64_t mb = -1; if (mb < 0) { const char *e = getenv("DM_MEM_FILEBACK_MB"); mb = e && *e ? atoll(e) : 64; } if (size < (uint64_t)mb << 20) return; }
    uintptr_t lo = (uintptr_t)mem, hi = lo + size; const char *what = kind == 1 ? "shader code" : "texture";
    if ((lo | size) & (VKFB_PG - 1)) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VLOG("file-backed pools: pool %#lx+%#llx is not page aligned: stays anonymous", (unsigned long)lo, (unsigned long long)size); return; }
    uint64_t t0 = mono_ns();
    if (hi<=lo) return;
    pthread_mutex_lock(&g_pl);   // no placement over it meanwhile
    // A detached segment is still owned by its give-back. Never touch it
    // and never wait on a fence from the pool initialization path.
    pthread_mutex_lock(&g_pendmu); int pending=pend_overlaps(lo,hi); pthread_mutex_unlock(&g_pendmu);
    if(pending) { pthread_mutex_unlock(&g_pl); return; }
    int si = sg_find(hi - 1), placed = si >= 0 && g_sg[si].hi > lo;   // (the last segment starting below hi: segments are disjoint and sorted)
    pthread_mutex_lock(&g_fbmu);
    int over = 0; for (int i = 0; i < g_fb.n; i++) over |= g_fb.p[i].lo < hi && lo < g_fb.p[i].hi;
    if (!g_fb_quarantine && over && !placed && kind==1) {
        vkfb_piece *p=vkfb_exact(&g_fb,lo,hi);
        if(p && (g_keep && p->shader && p->retained && !p->spilled)) {
            p->shader=1; p->retained=0; p->spilled=0; p->stamp=t0; ++g_fbs.reused; g_fbs.hit_bytes+=size;
            uint64_t hits=g_fbs.reused, bytes=g_fbs.hit_bytes;
            pthread_mutex_unlock(&g_fbmu); pthread_mutex_unlock(&g_pl);
            if(hits<=4 || !(hits&63)) VLOG("ASTRA RAM: reused %llu shader ranges (%.1f MiB), no backing copy",
                (unsigned long long)hits,bytes/1048576.0);
            return;
        }
    }
    if (g_fb_quarantine || (!placed && !over && !vkfb_reserve(&g_fb))) {
        ++g_fbs.fails; pthread_mutex_unlock(&g_fbmu); pthread_mutex_unlock(&g_pl); return;
    }
    (void)fb_open_locked();
    int64_t off = g_fb_fd < 0 || placed || over ? -1 : vkfb_alloc(g_fb_fd, &g_fb_next, size);
    if (off<0 && g_fb_fd>=0 && !placed && !over) ++g_fbs.fails;
    pthread_mutex_unlock(&g_fbmu);
    if (off < 0) {
        pthread_mutex_unlock(&g_pl);
        if (g_fb_fd >= 0 && (placed || over)) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VLOG("file-backed pools: pool %#lx+%#llx (%s) %s: stays as it is", (unsigned long)lo, (unsigned long long)size, what,
                                                                                     placed ? "is placed memory already" : "overlaps a file-backed piece"); }
        else if (g_fb_fd >= 0) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("file-backed pools: pool %#lx+%#llx (%s): the file did not grow (%s): stays anonymous memory", (unsigned long)lo, (unsigned long long)size, what, strerror((int)-off)); }
        return;
    }
    nvn_dirty_hold(mem, size);   // (as place: the tracker's protections must not change under the swap)
    prun pr[MAXRUN]; vkfb_run rr[MAXRUN]; int npr, nrr, r = -EFAULT, lost = 0; uint64_t copied = 0;
    int known = fb_runs(lo, hi, pr, &npr, rr, &nrr), exact = known;
    if (known) {
        swap_begin(lo, hi);
        prot_readonly(pr, npr);   // writers wait in the fault hook from here
        r = vkfb_to_file(g_fb_fd, (uint64_t)off, lo, size, rr, nrr, g_fb_pm, &copied, &lost);
        if (lost) plat_mem_name_guest((void *)lo, size);   // (mapped again as anonymous memory from the copy)
        if (!r || lost) prot_apply(pr, npr);   // the new mapping is read-write: the protections the range had
        else for (int i = 0; i < npr; i++) sw_mprotect(pr[i].lo, pr[i].hi - pr[i].lo, pr[i].prot);   // not moved: the old pages, their protections back
        swap_end_ok(exact && !lost);
        swap_end();
    }
    int mapped_failed = r!=0;
    nvn_dirty_unhold();
    // Keep g_pl through publication. No placement or release can race the
    // gap between the successful mremap and the mapping's table entry.
    char st[400];
    pthread_mutex_lock(&g_fbmu);
    if (!r && !vkfb_insert(&g_fb,(vkfb_piece){.lo=lo,.hi=hi,.off=(uint64_t)off,.shader=kind==1,.stamp=t0})) r = -ENOMEM;   // (not in the table: it would never go back; a table that cannot grow is a failure, the pool is moved back below)
    int nlog = 0; if (!r) { g_fbs.pools++; g_fbs.moved += copied; atomic_store(&g_fb_n, g_fb.n); nlog = g_fbs.pools <= 8 || !(g_fbs.pools & 63); } else g_fbs.fails++;
    if(!mapped_failed && r) g_fb_quarantine=1;
    if (mapped_failed) vkfb_punch(g_fb_fd, (uint64_t)off, size);
    fb_line(st, sizeof st);
    pthread_mutex_unlock(&g_fbmu);
    if (r == -ENOMEM && known && !mapped_failed) {   // unreachable after reservation, defensive recovery
        swap_begin(lo, hi); prot_readonly(pr, npr); uint64_t c2; int l2;
        int r2 = vkfb_to_anon(g_fb_fd, (uint64_t)off, lo, size, rr, nrr, &c2, &l2); if (!r2 || l2) plat_mem_name_guest((void *)lo, size); prot_apply(pr, npr); swap_end_ok(0); swap_end(); pthread_mutex_unlock(&g_pl);
        if (!r2 || l2) { pthread_mutex_lock(&g_fbmu); vkfb_punch(g_fb_fd, (uint64_t)off, size); pthread_mutex_unlock(&g_fbmu); }
        VRED("file-backed pools: pool %#lx+%#llx (%s): no room in the table: %s", (unsigned long)lo, (unsigned long long)size, what, !r2 || l2 ? "moved back to anonymous memory" : "STAYS FILE-BACKED, not in the table");
        return;
    }
    pthread_mutex_unlock(&g_pl);
    if (r) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8)
        VRED("file-backed pools: pool %#lx+%#llx (%s) not moved: %s%s; it stays anonymous memory with its bytes. %s", (unsigned long)lo, (unsigned long long)size, what,
             known ? strerror(-r) : "its protections were not read or a page of it is not mapped", lost ? " (the range was taken down by the failed mremap and mapped again from the copy)" : "", st); }
    else if (nlog) VLOG("file-backed pools: pool %#lx+%.1f MiB (%s): %.1f MiB of data moved to the file (%.1f ms); %s", (unsigned long)lo, size / 1048576.0, what, copied / 1048576.0, (mono_ns() - t0) / 1e6, st);
    if (!r) sync_file_range(g_fb_fd, off, (off64_t)size, SYNC_FILE_RANGE_WRITE);   // its dirty pages start to go to flash now (no wait), so they are clean, and droppable, sooner
}
// A placement replaced [lo, hi) (caller holds g_pl): file-backed pieces there are no longer mapped; their file ranges are punched (the bytes went into the placed memory)
static void fb_placed(uintptr_t lo, uintptr_t hi) {
    if (!atomic_load_explicit(&g_fb_n, memory_order_relaxed)) return;
    pthread_mutex_lock(&g_fbmu);
    vkfb_piece small[16], *cut=small;
    if(g_fb.n>16) { vkfb_piece *p=malloc((size_t)g_fb.n*sizeof *p); if(p) cut=p; }
    int cap=cut==small ? 16 : g_fb.n;
    int k=vkfb_cut(&g_fb,lo,hi,cut,cap);
    for (int i = 0; i < k && i < cap; i++) { vkfb_punch(g_fb_fd, cut[i].off, cut[i].hi - cut[i].lo); g_fbs.cut += cut[i].hi - cut[i].lo; }
    if (cut!=small) free(cut);
    if(k<0) {
        // A middle cut required an allocation after a placement already
        // replaced the VA. Forget the whole overlapping entry without
        // punching either surviving side and stop new conversions. Those
        // file pages stay valid until process teardown; no stale offset
        // may ever become eligible for reuse or readback.
        g_fb_quarantine=1;
        for(int j=0;j<g_fb.n;j++) if(g_fb.p[j].lo<hi && lo<g_fb.p[j].hi) {
            memmove(g_fb.p+j,g_fb.p+j+1,(size_t)(g_fb.n-j-1)*sizeof *g_fb.p);
            g_fb.n--; --j;
        }
    }
    int bad = k < 0 || k > cap; atomic_store(&g_fb_n, g_fb.n);
    pthread_mutex_unlock(&g_fbmu);
    if (bad) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VRED("file-backed pools: placement %#lx-%#lx over %d pieces (or the table could not grow): some file ranges are not punched (disk space only)", (unsigned long)lo, (unsigned long)hi, k); }
    else if (k) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VLOG("file-backed pools: placement %#lx-%#lx took %d file-backed piece%s (punched out of the file)", (unsigned long)lo, (unsigned long)hi, k, k == 1 ? "" : "s"); }
}
// [lo, hi) finalized (back: its pieces go back to anonymous memory, with their bytes) or released by the host (back 0: dropped, the host maps fresh pages there)
static void fb_gone(uintptr_t lo, uintptr_t hi, int back) {
    if (hi<=lo) return;
    uint64_t t0=mono_ns();
    if(!back) {
        // A host release removes guest ownership. As with placement, invalidate
        // the entry even on scratch allocation failure, never recycle offsets.
        pthread_mutex_lock(&g_pl); fb_placed(lo,hi); pthread_mutex_unlock(&g_pl);
        return;
    }
    pthread_mutex_lock(&g_pl);
    if(!atomic_load_explicit(&g_fb_n,memory_order_relaxed)) { pthread_mutex_unlock(&g_pl); return; }
    pthread_mutex_lock(&g_fbmu);
    if(!g_fb_quarantine && g_keep && vkfb_keep(&g_fb,lo,hi,256ull<<20,t0)) {
        ++g_fbs.kept;
        pthread_mutex_unlock(&g_fbmu); pthread_mutex_unlock(&g_pl); return;
    }
    int overlaps=0;
    for(int i=0;i<g_fb.n;i++) if(!g_fb.p[i].spilled && g_fb.p[i].lo<hi && g_fb.p[i].hi>lo) ++overlaps;
    if(!overlaps || !vkfb_room(&g_fb,2)) {
        pthread_mutex_unlock(&g_fbmu); pthread_mutex_unlock(&g_pl); return;
    }
    int cap=overlaps; vkfb_piece single, *cut=cap==1 ? &single : malloc((size_t)cap*sizeof *cut);
    int k = cut ? vkfb_cut_ex(&g_fb, lo, hi, cut, cap, 1) : 0;
    if (k > cap) k = cap;
    atomic_store(&g_fb_n, g_fb.n);
    pthread_mutex_unlock(&g_fbmu);
    uint64_t rb = 0; int failed = 0, lostn = 0;
    for (int i = 0; back && i < k; i++) {
        uintptr_t a = cut[i].lo, e = cut[i].hi; prun pr[MAXRUN]; vkfb_run rr[MAXRUN]; int npr, nrr, l = 0, r = -EFAULT; uint64_t c = 0;
        int known = fb_runs(a, e, pr, &npr, rr, &nrr);
        if (known) {
            swap_begin(a, e); prot_readonly(pr, npr);
            r = vkfb_to_anon(g_fb_fd, cut[i].off, a, e - a, rr, nrr, &c, &l);
            if (!r || l) plat_mem_name_guest((void *)a, e - a);   // (named as the guest block again, as sw_mmap_fixed does: it merges with its neighbours)
            if (!r || l) prot_apply(pr, npr); else for (int j = 0; j < npr; j++) sw_mprotect(pr[j].lo, pr[j].hi - pr[j].lo, pr[j].prot);
            if ((!r || l) && (e - a) >= (1u << 20)) (void)madvise((void *)a, e - a, MADV_COLD);
            swap_end_ok(!r && !l); swap_end();
        }
        pthread_mutex_lock(&g_fbmu);
        if (!r || l) { vkfb_punch(g_fb_fd, cut[i].off, e - a); rb += c; lostn += l; }
        else { failed++; if(!vkfb_insert(&g_fb,cut[i])) g_fb_quarantine=1; atomic_store(&g_fb_n, g_fb.n); }   // still the file's: kept in the table (a later release or this range's next pool finds it)
        pthread_mutex_unlock(&g_fbmu);
    }
    pthread_mutex_unlock(&g_pl);
    if(cut!=&single) free(cut);
    if (k<=0) return;
    char st[400]; pthread_mutex_lock(&g_fbmu); g_fbs.back += rb; g_fbs.back_fails += (uint64_t)failed; g_fbs.gone++; uint64_t ng = g_fbs.gone; fb_line(st, sizeof st); pthread_mutex_unlock(&g_fbmu);
    if (failed) VRED("file-backed pools: %#lx-%#lx: %d of %d pieces did not go back to anonymous memory (a mapping or the protections failed): they stay file-backed with their bytes. %s", (unsigned long)lo, (unsigned long)hi, failed, k, st);
    else if (ng <= 8 || !(ng & 63) || lostn) VLOG("file-backed pools: %#lx-%#lx %s: %d piece%s, %.1f MiB read back (%.1f ms)%s; %s", (unsigned long)lo, (unsigned long)hi, back ? "finalized, back to anonymous memory" : "released (dropped)",
                                                  k, k == 1 ? "" : "s", rb / 1048576.0, (mono_ns() - t0) / 1e6, lostn ? " (a failed mremap took a range down: mapped again from the copy)" : "", st);
}
// CAND95-RAM-NEXT (FIX3): lossless cold-page hint on aged file-backed shader/texture pools.
// Uses gentle MADV_COLD ONLY (LRU demotion without forcing active pages out of page cache);
// POSIX_FADV_DONTNEED was removed after ULTIMAPRUEBA.log.txt showed repeated 128 MiB evictions
// driving synchronous flash readback major page faults (up to 46,504 major PF in one frame).
// Caller holds nvn_pool_use(1) (no pool finalized underneath) and no g_tmu/V.qmu locks.
uint64_t vka_mem_fileback_cold(uint64_t cur_frame, uint32_t band) {
    if (!cur_frame || !band || !atomic_load_explicit(&g_fb_n, memory_order_relaxed)) return 0;
    if (!VKA_ENV("DM_VK_RAM_NEXT", 1) || !VKA_ENV("DM_VK_RAM_NEXT_FB_COLD", 1)) return 0;
    uint64_t cd = band >= 3 ? 300ull : 600ull;
    uint64_t settle_min = 300ull;
    static uint64_t last_pools, settle_f, last_hint_f;
    static uintptr_t cursor;
    if (pthread_mutex_trylock(&g_fbmu) != 0) return 0;
    if (last_hint_f && cur_frame < last_hint_f + cd) { pthread_mutex_unlock(&g_fbmu); return 0; }
    int fd = g_fb_fd;
    if (fd < 0 || !g_fb.n) { pthread_mutex_unlock(&g_fbmu); return 0; }
    if (g_fbs.pools != last_pools) {
        last_pools = g_fbs.pools;
        settle_f = cur_frame;
        pthread_mutex_unlock(&g_fbmu);
        return 0;
    }
    if (settle_f && cur_frame < settle_f + settle_min) { pthread_mutex_unlock(&g_fbmu); return 0; }
    vkfb_piece snap[32]; int ns = 0;
    if (g_rotate) ns=vkfb_rotate(&g_fb,&cursor,mono_ns(),band>=3 ? 64ull<<20 : 32ull<<20,snap,32);
    else for (int i = 0; i < g_fb.n && ns < 32; i++) {
        if (g_fb.p[i].hi > g_fb.p[i].lo && g_fb.p[i].hi - g_fb.p[i].lo >= (1u << 20))
            snap[ns++] = g_fb.p[i];
    }
    last_hint_f = cur_frame;
    pthread_mutex_unlock(&g_fbmu);
    if (pthread_mutex_trylock(&g_pl)) return 0;
    uint64_t bytes = 0;
    for (int i = 0; i < ns; i++) {
        size_t len = (size_t)(snap[i].hi - snap[i].lo);
        // g_pl serializes all mapping mutations. Revalidate the snapshot
        // after taking it out of g_fbmu, including any reuse timestamp.
        for(int j=0;j<g_fb.n;j++) {
            const vkfb_piece *p=&g_fb.p[j];
            if(p->lo<=snap[i].lo && p->hi>=snap[i].hi && p->stamp==snap[i].stamp &&
               p->off+(snap[i].lo-p->lo)==snap[i].off) {
                if(!madvise((void *)snap[i].lo,len,MADV_COLD)) bytes+=len;
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_pl);
    if (bytes) {
        static _Atomic int nlog;
        if (atomic_fetch_add(&nlog, 1) < 8)
            VLOG("file-backed pools: RAM NEXT cold hint on %d piece(s) (%.1f MiB, band %u, cold-only)",
                 ns, bytes / 1048576.0, band);
    }
    return bytes;
}
#else
void vka_mem_direct_init(void) {}
int vka_mem_direct_active(void) { return 0; }
int vka_mem_direct_info(uint64_t *va_lo, uint64_t *va_hi, uint64_t *delta) { (void)va_lo; (void)va_hi; (void)delta; return 0; }
int vka_mem_direct_window(uint64_t *va_lo, uint64_t *va_hi) { (void)va_lo; (void)va_hi; return 0; }
uint64_t vka_mem_fileback_cold(uint64_t cur_frame, uint32_t band) { (void)cur_frame; (void)band; return 0; }
#endif
