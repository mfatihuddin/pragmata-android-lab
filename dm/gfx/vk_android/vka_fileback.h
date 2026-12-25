// From Anka Native (https://github.com/EddizEge/AnkaNative, v0.2.2), Copyright (c) 2026 EddizEge, MIT licence (LICENSE; credited in android/NOTICE.md)
// File-backed guest ranges (vka_mem.c "File-backed pools", DM_MEM_FILEBACK): the moves of one page-aligned range of guest memory between private anonymous pages and a
// MAP_SHARED mapping of an unlinked sparse file, and the file's bookkeeping. Plain C over the system calls, no Vulkan and no locks: vka_mem.c runs them inside its swap
// (the range read-only, writers held in the fault hook and the pre-write hook) and the Linux unit test (dm/host/tests/t_android_fileback.c) runs them the same way.
// Why: a pool the GPU is never given (a shader-code pool, a texture pool the host reads on the CPU) is written once and then read rarely; as anonymous memory under
// pressure it goes to zram, which keeps ~0.6-0.7 of it in RAM (foot/NEXT.md, 1.43:1). As clean file pages the kernel drops it outright and reads it back from flash.
// To the file: map the file's [off, off + n) shared elsewhere, copy the pages of the range that hold data (present or swapped in /proc/self/pagemap, readable, not all
// zero: an untouched page is never written; its block is reserved by vkfb_alloc, unwritten, so a later write cannot meet a full disk), then mremap that mapping over the range in one call (readers see the old pages or the new ones,
// both with the bytes). Back: the same with fresh anonymous pages, copying only the file's data extents (SEEK_DATA / SEEK_HOLE) that are not all zero, then the file's
// range is punched out. Pages of the range that are not readable (PROT_NONE) are not copied: they read zeros after the move, as vka_mem.c's place does with them.
// A failed mremap may have unmapped the range already (MREMAP_FIXED unmaps its target first): the range is then mapped again as anonymous memory and filled from the
// copy, so no byte is lost; the caller is told (*lost_map) and says so
#pragma once
#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#ifndef FALLOC_FL_KEEP_SIZE
#define FALLOC_FL_KEEP_SIZE 0x01
#endif
#ifndef FALLOC_FL_PUNCH_HOLE
#define FALLOC_FL_PUNCH_HOLE 0x02
#endif
#ifndef O_TMPFILE
#define O_TMPFILE (020000000 | O_DIRECTORY)
#endif
#ifndef SEEK_DATA
#define SEEK_DATA 3
#define SEEK_HOLE 4
#endif

enum { VKFB_PG = 4096 };
typedef struct { uintptr_t lo, hi; } vkfb_run;   // a readable run of the range

// An unlinked file in dir: O_TMPFILE, else a named one unlinked at once. -1 with *err set when neither works
static inline int vkfb_open(const char *dir, int *err) {
    int fd = open(dir, O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
    if (fd >= 0) return fd;
    char p[512]; snprintf(p, sizeof p, "%s/dm_fileback_XXXXXX", dir);
    fd = mkostemp(p, O_CLOEXEC);
    if (fd < 0) { *err = errno; return -1; }
    if(unlink(p)) { *err=errno; close(fd); return -1; }
    return fd;
}
// Room for n bytes at the file's end, its blocks reserved (fallocate: unwritten extents, no data written). A write through a MAP_SHARED mapping into a hole needs a block
// at fault time, and with the disk full that fault is SIGBUS in whichever thread wrote (the copy below, or the game filling its pool later): so the blocks are taken here,
// where a full disk is an error (the pool stays anonymous). *next: the file's size so far. Returns the offset, or -errno
static inline int64_t vkfb_alloc(int fd, uint64_t *next, uint64_t n) {
    if (!n || n > INT64_MAX - (VKFB_PG-1) || *next > INT64_MAX - n - (VKFB_PG-1)) return -EOVERFLOW;
    uint64_t off = *next, e = off + ((n + VKFB_PG - 1) & ~(uint64_t)(VKFB_PG - 1));
    if (fallocate(fd, 0, (off_t)off, (off_t)(e - off))) { int r = errno; if (ftruncate(fd, (off_t)off)) {} return -r; }   // (a partial reservation given back)
    *next = e; return (int64_t)off;
}
static inline int vkfb_punch(int fd, uint64_t off, uint64_t n) { return fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, (off_t)off, (off_t)n) ? -errno : 0; }
static inline int vkfb_zero_page(const void *p) { const uint64_t *w = (const uint64_t *)p; uint64_t o = 0; for (int i = 0; i < VKFB_PG / 8; i++) o |= w[i]; return !o; }
// Pages of [a, a + 4096 k) with data: pagemap bits 63 (present) or 62 (swapped). pm < 0, or a read that fails: every page counts (the zero check still skips empty ones)
static inline void vkfb_touched(int pm, uintptr_t a, size_t k, uint8_t *t) {
    uint64_t e[512];
    for (size_t i = 0; i < k;) {
        size_t m = k - i < 512 ? k - i : 512;
        ssize_t r = pm >= 0 ? pread(pm, e, m * 8, (off_t)((a / VKFB_PG + i) * 8)) : -1;
        for (size_t j = 0; j < m; j++) t[i + j] = r != (ssize_t)(m * 8) || (e[j] >> 62) != 0;
        i += m;
    }
}
// The raw system calls (vka_mem.c defines mmap / mremap over them for its protection snapshot: the swap's own calls are not marked)
static inline void *vkfb_mremap_to(void *from, size_t n, uintptr_t to) { long r = syscall(__NR_mremap, from, n, n, MREMAP_MAYMOVE | MREMAP_FIXED, to); return r == -1 ? MAP_FAILED : (void *)r; }
static inline void *vkfb_mmap(void *a, size_t n, int flags, int fd, uint64_t off) {
    long r = syscall(__NR_mmap, a, n, PROT_READ | PROT_WRITE, flags, fd, (off_t)off); return r == -1 ? MAP_FAILED : (void *)r; }
static inline int vkfb_mapped(uintptr_t lo, size_t n) { uintptr_t a = lo & ~(uintptr_t)(VKFB_PG - 1); return msync((void *)a, n + (lo - a), MS_ASYNC) == 0 || errno != ENOMEM; }   // (ENOMEM: a page of the range is not mapped)
// Moves the mapping t (n bytes) over [lo, lo + n). On a failed mremap that took the range down, anonymous pages with t's bytes go there (*lost_map = 1). 0 or -errno
static inline int vkfb_move(void *t, uintptr_t lo, size_t n, int *lost_map) {
    *lost_map = 0;
    if (vkfb_mremap_to(t, n, lo) != MAP_FAILED) return 0;
    int e = errno;
    if (!vkfb_mapped(lo, n)) {
        *lost_map = 1;
        if (vkfb_mmap((void *)lo, n, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) != (void *)lo) { int e2 = errno; munmap(t, n); return -e2; }
        memcpy((void *)lo, t, n);
    }
    munmap(t, n);
    return -e;
}
// The copies in the file's mapping t at [a, b) (offsets into the range) out of RAM while the range still holds its own pages: written to flash and waited for, then
// unmapped from t (MADV_DONTNEED on a shared file mapping drops only the page table entries; the page cache keeps the bytes) and dropped from the page cache, which
// takes only clean, unmapped pages (a page whose write failed stays dirty and stays). Reads of the range after the move fault them back from the file
enum { VKFB_DROP = 64 << 20 };
static inline void vkfb_drop(int fd, uint64_t off, uint8_t *t, uint64_t a, uint64_t b) {
    if (b <= a) return;
    sync_file_range(fd, (off64_t)(off + a), (off64_t)(b - a), SYNC_FILE_RANGE_WAIT_BEFORE | SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER);
    madvise(t + a, b - a, MADV_DONTNEED);
    posix_fadvise(fd, (off_t)(off + a), (off_t)(b - a), POSIX_FADV_DONTNEED);
}
// Anonymous [lo, lo + n) to the file's [off, off + n): runs: the readable runs of the range (the caller's protection read). *copied: bytes written into the file.
// 0 = the range is the file's now; else -errno and the range holds its bytes (anonymous, its old pages unless *lost_map)
// The copies go to flash and out of RAM every VKFB_DROP bytes of the range (vkfb_drop): held until the move, they doubled the pool's RAM for the length of the copy, and a
// 2.9 GB shader-code pool (Kirby and the Forgotten Land - Nintendo Switch 2 Edition) took the process from 5.7 GB to 7.4 GB, where Android's low-memory killer stopped it
static inline int vkfb_to_file(int fd, uint64_t off, uintptr_t lo, size_t n, const vkfb_run *runs, int nruns, int pm, uint64_t *copied, int *lost_map) {
    *copied = 0; *lost_map = 0;
    uint8_t *t = vkfb_mmap(NULL, n, MAP_SHARED, fd, off);
    if (t == MAP_FAILED) return -errno;
    uint8_t tb[512]; uint64_t from = 0, at = 0, held = 0;   // [from, at): copied since the last drop; held: bytes copied in it
    for (int i = 0; i < nruns; i++) {
        uintptr_t a = runs[i].lo < lo ? lo : runs[i].lo, e = runs[i].hi > lo + n ? lo + n : runs[i].hi;
        if (a < e && a - lo < from) { vkfb_drop(fd, off, t, from, at); from = at = a - lo; held = 0; }   // (runs out of order: what came before goes now)
        for (; a < e;) {
            size_t k = (e - a) / VKFB_PG < 512 ? (e - a) / VKFB_PG : 512; if (!k) break;
            vkfb_touched(pm, a, k, tb);
            for (size_t j = 0; j < k; j++) { const uint8_t *s = (const uint8_t *)(a + j * VKFB_PG); if (tb[j] && !vkfb_zero_page(s)) { memcpy(t + (a - lo) + j * VKFB_PG, s, VKFB_PG); *copied += VKFB_PG; held += VKFB_PG; } }
            a += k * VKFB_PG; at = a - lo;
            if (held >= VKFB_DROP) { vkfb_drop(fd, off, t, from, at); from = at; held = 0; }
        }
    }
    if (held) vkfb_drop(fd, off, t, from, at);
    return vkfb_move(t, lo, n, lost_map);
}
// The file's [off, off + n), mapped at [lo, lo + n), back to anonymous pages: the data extents' pages that are readable and not all zero. *copied: bytes copied.
// 0 = anonymous now (the file's range is still allocated: the caller punches it); else -errno and the range stays the file's (unless *lost_map: anonymous with the bytes)
static inline int vkfb_to_anon(int fd, uint64_t off, uintptr_t lo, size_t n, const vkfb_run *runs, int nruns, uint64_t *copied, int *lost_map) {
    *copied = 0; *lost_map = 0;
    uint8_t *t = vkfb_mmap(NULL, n, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (t == MAP_FAILED) return -errno;
    for (uint64_t o = off; o < off + n;) {
        off_t d = lseek(fd, (off_t)o, SEEK_DATA);
        if (d < 0 && errno != ENXIO) { int why=errno; munmap(t,n); return -why; }
        if (d < 0 || (uint64_t)d >= off + n) break;   // ENXIO: no data past o
        if ((uint64_t)d < o) { munmap(t,n); return -EIO; }
        off_t h = lseek(fd, d, SEEK_HOLE); uint64_t he = h < 0 || (uint64_t)h > off + n ? off + n : (uint64_t)h;
        if (h < 0 || he <= (uint64_t)d) { int why=h<0 ? errno : EIO; munmap(t,n); return -why; }
        for (uint64_t p = (uint64_t)d & ~(uint64_t)(VKFB_PG - 1); p < he; p += VKFB_PG) {
            uintptr_t a = lo + (p - off); int rd = 0;
            for (int i = 0; i < nruns && !rd; i++) rd = a >= runs[i].lo && a + VKFB_PG <= runs[i].hi;
            if (rd && !vkfb_zero_page((const void *)a)) { memcpy(t + (p - off), (const void *)a, VKFB_PG); *copied += VKFB_PG; }
        }
        o = he;
    }
    return vkfb_move(t, lo, n, lost_map);
}
// Bytes the file holds on disk (its allocated blocks); -1 unknown
static inline int64_t vkfb_disk(int fd) { struct stat s; return fstat(fd, &s) ? -1 : (int64_t)s.st_blocks * 512; }
// The pieces still mapped from the file, kept sorted by lo and disjoint. vkfb_cut takes [lo, hi) out of them (a placement or a release over it), writing the
// file ranges it frees to out (at most max; the count returned, -1 when the table could not grow)
typedef struct { uintptr_t lo, hi; uint64_t off; uint64_t stamp; unsigned shader, retained, spilled; } vkfb_piece;
typedef struct { vkfb_piece *p; int n, cap; } vkfb_tab;
// All mutation is serialized by g_pl in the host. Reserve before moving
// bytes or splitting a piece; ENOMEM must not orphan a valid mapping.
static inline int vkfb_room(vkfb_tab *t,int needed) {
    if (t->n+needed <= t->cap) return 1;
    if (t->cap >= 0x1000000) return 0;
    int c=t->cap ? t->cap*2 : 16;
    void *q=realloc(t->p,(size_t)c*sizeof *t->p);
    if (!q) return 0;
    t->p=q; t->cap=c; return 1;
}
static inline int vkfb_reserve(vkfb_tab *t) {return vkfb_room(t,1);}
static inline int vkfb_insert(vkfb_tab *t, vkfb_piece p) {
    if (p.hi<=p.lo || !vkfb_reserve(t)) return 0;
    int i=t->n; while(i && t->p[i-1].lo>p.lo) --i;
    if ((i && t->p[i-1].hi>p.lo) || (i<t->n && t->p[i].lo<p.hi)) return 0;
    memmove(t->p+i+1,t->p+i,(size_t)(t->n-i)*sizeof p);
    t->p[i]=p; ++t->n; return 1;
}
static inline int vkfb_tab_add(vkfb_tab *t, uintptr_t lo, uintptr_t hi, uint64_t off) {
    return vkfb_insert(t,(vkfb_piece){.lo=lo,.hi=hi,.off=off});
}
static inline vkfb_piece *vkfb_exact(vkfb_tab *t, uintptr_t lo, uintptr_t hi) {
    for(int i=0;i<t->n && t->p[i].lo<=lo;i++)
        if(t->p[i].lo==lo && t->p[i].hi==hi) return &t->p[i];
    return NULL;
}
static inline int vkfb_keep(vkfb_tab *t,uintptr_t lo,uintptr_t hi,uint64_t cap,uint64_t now) {
    vkfb_piece *p=vkfb_exact(t,lo,hi);
    if(!p || !p->shader || hi-lo>(8u<<20) || !cap) return 0;
    if(p->retained) return 1;
    uint64_t used=hi-lo;
    for(int i=0;i<t->n;i++) if(t->p[i].retained) used+=t->p[i].hi-t->p[i].lo;
    if(used>cap) return 0;
    p->retained=1; p->stamp=now; return 1;
}
// Position by guest address rather than a mutable array index. Limit both
// calls and bytes, and defer reused ranges through one settle period.
static inline int vkfb_rotate(const vkfb_tab *t,uintptr_t *cursor,uint64_t now,
                              uint64_t budget,vkfb_piece *out,int cap) {
    if(!t->n || !budget || cap<=0) return 0;
    int start=0,ns=0;
    while(start<t->n && t->p[start].hi<=*cursor) ++start;
    for(int j=0;j<t->n && ns<cap && budget;j++) {
        vkfb_piece p=t->p[(start+j)%t->n];
        uintptr_t at=(!j && *cursor>p.lo && *cursor<p.hi) ? *cursor:p.lo;
        *cursor=p.hi;
        if(p.hi-p.lo<(1u<<20) || (p.stamp && (now<p.stamp || now-p.stamp<10000000000ull))) continue;
        p.off+=at-p.lo; p.lo=at;
        if(p.hi-p.lo>budget) p.hi=p.lo+budget;
        budget-=p.hi-p.lo; *cursor=p.hi; out[ns++]=p;
    }
    return ns;
}
static inline int vkfb_cut_ex(vkfb_tab *t, uintptr_t lo, uintptr_t hi, vkfb_piece *out, int max, int skip_spilled) {
    if (hi<=lo) return 0;
    int k = 0;
    for (int i = 0; i < t->n; i++) {
        vkfb_piece p = t->p[i]; if (p.hi <= lo || p.lo >= hi) continue;
        if (skip_spilled && p.spilled) continue;
        uintptr_t a = p.lo > lo ? p.lo : lo, b = p.hi < hi ? p.hi : hi;
        if (k < max) { out[k]=p; out[k].lo=a; out[k].hi=b; out[k].off+=a-p.lo; }
        k++;
        if (p.lo<a || p.hi>b) { p.shader=0; }
        if (p.lo < a && p.hi > b) {   // a hole in the middle: two pieces
            if (!vkfb_reserve(t)) return -1;
            t->p[i].hi = a; t->p[i].shader=0;
            p.off+=b-p.lo; p.lo=b;
            if (!vkfb_insert(t,p)) return -1;
        } else if (p.lo < a) { t->p[i].hi = a; t->p[i].shader=0; }
        else if (p.hi > b) { t->p[i].shader=0; t->p[i].lo = b; t->p[i].off = p.off + (b - p.lo); }
        else { memmove(&t->p[i], &t->p[i + 1], (size_t)(t->n - i - 1) * sizeof *t->p); t->n--; i--; }
    }
    return k;
}
static inline int vkfb_cut(vkfb_tab *t, uintptr_t lo, uintptr_t hi, vkfb_piece *out, int max) {
    return vkfb_cut_ex(t, lo, hi, out, max, 0);
}
static inline uint64_t vkfb_tab_bytes(const vkfb_tab *t) { uint64_t b = 0; for (int i = 0; i < t->n; i++) b += t->p[i].hi - t->p[i].lo; return b; }
static inline uint64_t vkfb_spilled_bytes(const vkfb_tab *t) { uint64_t b = 0; for (int i = 0; i < t->n; i++) if (t->p[i].spilled) b += t->p[i].hi - t->p[i].lo; return b; }
static inline int vkfb_has_overlap(const vkfb_tab *t, uintptr_t lo, uintptr_t hi) {
    for (int i = 0; i < t->n && t->p[i].lo < hi; i++) if (t->p[i].hi > lo) return 1;
    return 0;
}

// Bounded write-rate and cumulative session-write guard for unplace spill.
// Live spilled bytes are always computed directly from vkfb_spilled_bytes()
// so partial cuts, splits, releases or promotions can never drift the cap.
typedef struct {
    uint64_t win_start_ns, win_written, session_written;
} vkfb_spill_budget;
static inline int vkfb_spill_can(vkfb_spill_budget *b, uint64_t now, uint64_t n,
                                 uint64_t live_spilled, uint64_t live_cap,
                                 uint64_t rate_cap, uint64_t window_ns, uint64_t session_cap) {
    if (!n || !live_cap || !rate_cap || !session_cap) return 0;
    if (n > live_cap || live_spilled > live_cap - n) return 0;
    if (n > session_cap || b->session_written > session_cap - n) return 0;
    if (!b->win_start_ns || now < b->win_start_ns || (window_ns && now - b->win_start_ns >= window_ns)) {
        b->win_start_ns = now;
        b->win_written = 0;
    }
    if (n > rate_cap || b->win_written > rate_cap - n) return 0;
    return 1;
}
static inline void vkfb_spill_charge(vkfb_spill_budget *b, uint64_t now, uint64_t written, uint64_t window_ns) {
    if (!written) return;
    if (!b->win_start_ns || now < b->win_start_ns || (window_ns && now - b->win_start_ns >= window_ns)) {
        b->win_start_ns = now;
        b->win_written = 0;
    }
    b->win_written += written;
    b->session_written += written;
}

// Advisory only. A second give-back of the same range in a short interval
// implies at least one intervening placement. Never pin or force page-in.
typedef struct {
    struct { uintptr_t lo,hi; uint64_t ns; } last[256];
    uint64_t epoch,used;
} vkfb_reuse;
static inline int vkfb_is_recent(const vkfb_reuse *h, uintptr_t lo, uintptr_t hi, uint64_t now) {
    if (hi <= lo || hi - lo > (8u << 20)) return 0;
    unsigned i = (unsigned)(((lo >> 22) ^ (lo >> 30) ^ (lo >> 18)) & 255u);
    return h->last[i].lo == lo && h->last[i].hi == hi && now >= h->last[i].ns &&
           now - h->last[i].ns < 8000000000ull;
}
static inline int vkfb_warm_again(vkfb_reuse *h,uintptr_t lo,uintptr_t hi,uint64_t now,unsigned band) {
    if(hi<=lo || hi-lo>(8u<<20)) return 0;
    unsigned i=(unsigned)(((lo>>22)^(lo>>30)^(lo>>18))&255u);
    int recent=h->last[i].lo==lo && h->last[i].hi==hi && now>=h->last[i].ns &&
               now-h->last[i].ns<8000000000ull;
    h->last[i].lo=lo; h->last[i].hi=hi; h->last[i].ns=now;
    if(!recent || band>=3) return 0;
    if(now-h->epoch>=1000000000ull){ h->epoch=now; h->used=0; }
    if(h->used+(hi-lo)>(band==2 ? 8u<<20 : 32u<<20)) return 0;
    h->used+=hi-lo;
    return 1;
}
