// Image memory: small images share configurable blocks instead of a VkDeviceMemory each (android/PORTING.md, NVN → Vulkan replay, Textures).
// Every image had a dedicated allocation of its own. Beside the placed pool segments (vka_mem.c) that runs into the device's maxMemoryAllocationCount: Mario Kart World's
// image allocations all failed from about 2,300 images on (beside 1,732 segments, "-2; 262 MiB in images", small images too), and Donkey Kong Bananza keeps about 7,200.
// The count problem is thousands of small images, so only an image under VKA_IMEM_MAX (4 MiB) whose memory requirements neither require nor prefer a dedicated allocation
// (VkMemoryDedicatedRequirements) takes space in a block of its memory type: exactly the 256-byte units its size needs, at its alignment (vka_extents.h). Larger
// images, the ones the driver wants dedicated, every image with DM_VK_IMGMEM=0, and an image whose block could not be allocated keep a dedicated allocation as before.
// Only optimal-tiling images live in the blocks, so bufferImageGranularity (which separates linear from optimal resources) does not apply between them.
// Memory overhead: block space no image uses is committed memory too (the "free in blocks" of the stats line), which matters to a game near the low-memory killer (Donkey Kong
// Bananza: 8.07 GB RSS, killed at about 9.2 GB); an earlier version rounded every image up to a power of two (a third more for mipped textures, up to half for 8-16 MiB ones).
// Lifetime: as before, an image's memory is given back in img_destroy, which runs once the GPU is done with the image (vka_after), after vkDestroyImage. A block with no image
// left is freed, except one empty block a memory type keeps for the next images. The block vkAllocateMemory runs outside the lock (other threads' allocations and frees go on).
// Large never-written GPU-content images instead alias one zeroed allocation per create info (vka_imem_bind_zero; vka_tex.c "Zero-shared images")
#if defined(__ANDROID__)
#include "vka.h"
#include "vka_extents.h"
#include "vka_residency.h"
#include "vka_zshare.h"
#include <stdlib.h>

// Allocation and eviction must use a single policy throughout the process.
static pthread_once_t residency_once = PTHREAD_ONCE_INIT;
static int residency_enabled, imem_fit, imem_pack;
static void residency_init(void) {
    const char *v = getenv("DM_VK_IMG_RESIDENCY_NEXT");
    residency_enabled = v && !strcmp(v, "1");
    const char *fit = getenv("DM_VK_IMGMEM_FIT");
    imem_fit = !fit || !*fit || !strcmp(fit, "1");
    const char *pack = getenv("DM_VK_IMGMEM_PACK");
    imem_pack = !pack || !*pack || !strcmp(pack, "1");
}
int vka_img_residency_next(void) {
    pthread_once(&residency_once, residency_init);
    return residency_enabled;
}
int vka_imem_pack_on(void) {
    pthread_once(&residency_once, residency_init);
    return imem_pack;
}

#define UNIT 256ull
#define VKA_IMEM_MAX (4ull << 20)            // images of at least 4 MiB keep their own allocation
#define VKA_IMEM_PACK_DED_MIN (1ull << 20)   // under DM_VK_IMGMEM_PACK=1: >=1 MiB images take dedicated allocations while allocation headroom allows (0% holes, instant vkFreeMemory)
#define VKA_IMEM_PACK_ALLOC_CAP 1024ull      // safety ceiling on live image VkDeviceMemory objects before >=1 MiB falls back to shared blocks
#define VKA_IMEM_PACK_TEX_BLK (4ull << 20)   // 4 MiB slabs for <1 MiB evictable storage textures (max item < 25% of block, 2x smaller blast radius than 8 MiB)
#define VKA_IMEM_PACK_GPU_BLK (2ull << 20)   // 2 MiB slabs for <1 MiB non-evictable GPU-written / ST_ZERO / storage / video images
enum { IMEM_CLS_TEX = 0, IMEM_CLS_GPU = 1 };
typedef struct iblock {
    struct iblock *next;
    VkDeviceMemory dm;
    uint64_t size;
    uint32_t type;
    int kind;
    uint32_t peak_used;
    vke_list free;
} iblock;
static iblock *g_blocks[VK_MAX_MEMORY_TYPES];
static pthread_mutex_t g_imu = PTHREAD_MUTEX_INITIALIZER;
// Stats (under g_imu): blocks, block_bytes, images in blocks (count, units' bytes, the images' own sizes), dedicated allocations (count, bytes), blocks freed, block allocations that failed
static struct { uint64_t blocks, block_bytes, runs, run_bytes, req_bytes, ded, ded_bytes, freed, fail; } S;

// Shared block size (DM_VK_IMGMEM_BLOCK_MB, restart, default 8 MiB, clamped 4..64 MiB): smaller blocks empty faster under LRU pruning and IMG_DRAIN and return real KGSL RAM instead of trapping fragmented slabs.
static uint64_t imem_block_bytes(void) {
    static _Atomic uint64_t cached;
    uint64_t v = atomic_load_explicit(&cached, memory_order_relaxed);
    if (v) return v;
    int mb = VKA_ENV("DM_VK_IMGMEM_BLOCK_MB", 8);
    if (mb < 4) mb = 4;
    if (mb > 64) mb = 64;
    v = (uint64_t)mb << 20;
    atomic_store_explicit(&cached, v, memory_order_relaxed);
    return v;
}

// Shared memory for the image (it fits a block): 1, or 0 (a dedicated allocation)
static int sharable(VkImage img, uint32_t type, const VkMemoryRequirements *mr) {
    uint64_t blk = imem_block_bytes();
    if (!VKA_ENV("DM_VK_IMGMEM", 1) || mr->size >= VKA_IMEM_MAX || mr->size > blk || mr->alignment > VKA_IMEM_MAX || type >= VK_MAX_MEMORY_TYPES || blk > V.max_alloc
        || !vk.vkGetImageMemoryRequirements2) return 0;
    VkMemoryDedicatedRequirements dr = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
    VkMemoryRequirements2 r2 = {VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &dr};
    VkImageMemoryRequirementsInfo2 ri = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, NULL, img};
    vk.vkGetImageMemoryRequirements2(V.dev, &ri, &r2);
    return !dr.prefersDedicatedAllocation && !dr.requiresDedicatedAllocation;
}
static VkResult dedicated_try(VkImage img, uint32_t type, const VkMemoryRequirements *mr, vka_imem *m, int *allocated) {   // as before: one allocation for the image
    VkMemoryDedicatedAllocateInfo dai = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .image = img};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &dai, .allocationSize = mr->size, .memoryTypeIndex = type};
    VkResult r;
    if ((r = vk.vkAllocateMemory(V.dev, &ai, NULL, &m->dm))) { m->dm = VK_NULL_HANDLE; return r; }
    if (allocated) *allocated = 1;
    if ((r = vk.vkBindImageMemory(V.dev, img, m->dm, 0))) { vk.vkFreeMemory(V.dev, m->dm, NULL); m->dm = VK_NULL_HANDLE; return r; }
    m->size = mr->size;
    pthread_mutex_lock(&g_imu); S.ded++; S.ded_bytes += mr->size; pthread_mutex_unlock(&g_imu);
    return VK_SUCCESS;
}
static VkResult dedicated(VkImage img, uint32_t type, const VkMemoryRequirements *mr, vka_imem *m) {
    return dedicated_try(img, type, mr, m, NULL);
}
static int take_from(iblock *b, uint32_t first, int blk_kind, uint32_t n, uint32_t al, const VkMemoryRequirements *mr, vka_imem *m) {   // n units of b (caller holds g_imu): 1, or 0 when they do not fit
    int was_empty = vke_empty(&b->free);
    int64_t u = vke_alloc_from(&b->free, n, al, first);
    if (u < 0) return 0;
    if (was_empty) { b->kind = blk_kind; b->peak_used = 0; }
    if (b->free.used > b->peak_used) b->peak_used = b->free.used;
    S.runs++; S.run_bytes += n * UNIT; S.req_bytes += mr->size;
    m->dm = b->dm; m->off = (uint64_t)u * UNIT; m->blk = b; m->units = n; m->size = mr->size;
    return 1;
}

static int take(iblock *b, int kind, uint32_t n, uint32_t al, const VkMemoryRequirements *mr, vka_imem *m) {
    return take_from(b, 0, kind > 0, n, al, mr, m);
}

// Pack into the most-occupied block that has enough free space so sparse older blocks drain naturally to 0 and return memory to KGSL.
static int take_legacy(uint32_t type, int kind, int split, uint32_t n, uint32_t al, const VkMemoryRequirements *mr, vka_imem *m) {
    iblock *best = NULL;
    uint32_t best_free = UINT32_MAX;
    for (iblock *b = g_blocks[type]; b; b = b->next) {
        if (!vktr_imem_blk_takes(split, b->kind, vke_empty(&b->free), kind)) continue;
        uint32_t fu = b->free.units - b->free.used;
        if (fu >= n && fu < best_free) { best = b; best_free = fu; }
    }
    if (best && take(best, kind, n, al, mr, m)) return 1;
    if (split) {
        for (iblock *b = g_blocks[type]; b; b = b->next)
            if (b != best && !vke_empty(&b->free) && vktr_imem_blk_takes(split, b->kind, 0, kind) && take(b, kind, n, al, mr, m)) return 1;
        for (iblock *b = g_blocks[type]; b; b = b->next)
            if (b != best && vke_empty(&b->free) && take(b, kind, n, al, mr, m)) return 1;
        return 0;
    }
    for (iblock *b = g_blocks[type]; b; b = b->next) if (b != best && take(b, kind, n, al, mr, m)) return 1;
    return 0;
}

// Under g_imu, choose a real aligned hole before touching an empty block.
// A nearly full block can have enough free units in total but no such hole.
// Preserve larger spans for later uploads. An exact fit needs no further
// search. Otherwise favour the fuller block for equal spans.
// No live binding moves. A failed split (extent metadata OOM) retries the
// original search, which can still use another span without growing metadata.
static int take_fullest(uint32_t type, int kind, int split, uint32_t n, uint32_t al, const VkMemoryRequirements *mr, vka_imem *m) {
    if (!imem_fit) return take_legacy(type, kind, split, n, al, mr, m);
    iblock *best = NULL, *empty = NULL;
    uint32_t first = 0, span = UINT32_MAX, slack = UINT32_MAX;
    for (iblock *b = g_blocks[type]; b; b = b->next) {
        vke_list *l = &b->free;
        if (vke_empty(l)) { if (!empty) empty = b; continue; }
        if (l->max_span < n || l->units - l->used < n || !vktr_imem_blk_takes(split, b->kind, 0, kind)) continue;
        uint32_t largest = 0;
        for (uint32_t i = 0; i < l->nf; ++i) {
            vke_ext e = l->f[i];
            if (e.n > largest) largest = e.n;
            if (e.n < n || e.n > span || (e.n == span && l->units - l->used >= slack)) continue;
            uint32_t pad = (0u - e.a) & (al - 1);
            if (pad > e.n - n) continue;
            best = b; first = i; span = e.n; slack = l->units - l->used;
            if (span == n) return take_from(best, first, kind > 0, n, al, mr, m);
        }
        // A complete scan gives an upper bound until a free. Allocations
        // can only split or shrink spans. Never cache a partial scan.
        l->max_span = largest;
    }
    if (!best) best = empty;
    if (!best) return 0;
    if (take_from(best, first, kind > 0, n, al, mr, m)) return 1;
    return take_legacy(type, kind, split, n, al, mr, m);
}

// DM_VK_IMGMEM_PACK=1 (restart, default 1):
// - >=1 MiB images (<4 MiB) use dedicated allocations while live image allocations stay well under
//   maxMemoryAllocationCount (1024 cap or maxMemoryAllocationCount/4): zero internal holes and
//   immediate vkFreeMemory return on eviction.
// - <1 MiB images split cleanly into 2 lifetime classes with adaptive block sizes:
//   evictable storage textures (kind 0) in 4 MiB blocks and non-evictable GPU/ST_ZERO/storage/video
//   images (kind > 0) in 2 MiB blocks, so non-evictable resources never pin texture slabs and
//   max_item < block/4 (textures) preserves dense packing.
// - Two-tier drain-preserving best-fit avoids re-seeding sparse draining blocks (<25% used after
//   reaching >=50% peak) while any active block fits, and consolidates serially into the fullest
//   draining block on fallback so emptier blocks finish draining to 0.
static int imem_pack_class(int kind, const VkMemoryRequirements *mr, uint64_t base_blk, uint64_t *blk_out) {
    if (mr->size >= VKA_IMEM_PACK_DED_MIN) {
        // Reached only when the allocation-count safety cap deferred dedicated promotion.
        *blk_out = base_blk;
        return kind > 0 ? IMEM_CLS_GPU : IMEM_CLS_TEX;
    }
    if (kind > 0) {
        uint64_t gblk = base_blk > VKA_IMEM_PACK_GPU_BLK ? VKA_IMEM_PACK_GPU_BLK : base_blk;
        *blk_out = mr->alignment <= gblk ? gblk : base_blk;
        return IMEM_CLS_GPU;
    }
    uint64_t tblk = base_blk > VKA_IMEM_PACK_TEX_BLK ? VKA_IMEM_PACK_TEX_BLK : base_blk;
    *blk_out = mr->alignment <= tblk ? tblk : base_blk;
    return IMEM_CLS_TEX;
}

static vkz_tab Z;

static unsigned pending_promotions; // g_imu, includes the allocation and bind window
static int imem_pack_ded_room(void) {
    uint64_t cap = VKA_IMEM_PACK_ALLOC_CAP;
    if (V.props.limits.maxMemoryAllocationCount) {
        uint64_t q = (uint64_t)V.props.limits.maxMemoryAllocationCount / 4ull;
        if (q < cap) cap = q;
    }
    pthread_mutex_lock(&g_imu);
    uint64_t cur = S.blocks + S.ded + (uint64_t)Z.n + pending_promotions;
    uint64_t limit = V.props.limits.maxMemoryAllocationCount;
    int room = cur < cap && (!limit || vka_device_memory_count() < limit / 4);
    if (room) ++pending_promotions;
    pthread_mutex_unlock(&g_imu);
    return room;
}

static int imem_block_draining(const iblock *b) {
    const vke_list *l = &b->free;
    return b->peak_used * 2u >= l->units && l->used * 4u < l->units;
}

static int take_legacy_pack(uint32_t type, int cls, uint64_t want_blk, int strict, uint32_t n, uint32_t al, const VkMemoryRequirements *mr, vka_imem *m) {
    for (iblock *b = g_blocks[type]; b; b = b->next) {
        if (vke_empty(&b->free)) continue;
        if (strict && b->kind != cls) continue;
        if (b->free.units - b->free.used >= n && take_from(b, 0, cls, n, al, mr, m)) return 1;
    }
    for (iblock *b = g_blocks[type]; b; b = b->next) {
        if (!vke_empty(&b->free)) continue;
        if ((strict && b->size != want_blk) || b->size < (uint64_t)n * UNIT || b->size < mr->alignment) continue;
        if (take_from(b, 0, cls, n, al, mr, m)) return 1;
    }
    return 0;
}

static int take_pack(uint32_t type, int cls, uint64_t want_blk, int strict, uint32_t n, uint32_t al, const VkMemoryRequirements *mr, vka_imem *m) {
    iblock *best = NULL, *drain = NULL, *empty = NULL;
    uint32_t first = 0, span = UINT32_MAX, slack = UINT32_MAX;
    uint32_t d_first = 0, d_span = UINT32_MAX, d_slack = UINT32_MAX;
    for (iblock *b = g_blocks[type]; b; b = b->next) {
        vke_list *l = &b->free;
        if (vke_empty(l)) {
            if ((!strict || b->size == want_blk) && b->size >= (uint64_t)n * UNIT && b->size >= mr->alignment && !empty) empty = b;
            continue;
        }
        if (l->max_span < n || l->units - l->used < n) continue;
        if (strict && b->kind != cls) continue;
        int dr = imem_block_draining(b);
        if (dr && best) continue;
        uint32_t largest = 0, b_slack = l->units - l->used;
        for (uint32_t i = 0; i < l->nf; ++i) {
            vke_ext e = l->f[i];
            if (e.n > largest) largest = e.n;
            if (e.n < n) continue;
            if (!dr) {
                if (e.n > span || (e.n == span && b_slack >= slack)) continue;
            } else {
                // Draining fallback: consolidate into the fullest draining block so the emptiest stay untouched to reach 0.
                if (b_slack > d_slack || (b_slack == d_slack && e.n >= d_span)) continue;
            }
            uint32_t pad = (0u - e.a) & (al - 1);
            if (pad > e.n - n) continue;
            if (!dr) {
                best = b; first = i; span = e.n; slack = b_slack;
                if (span == n) return take_from(best, first, cls, n, al, mr, m);
            } else {
                drain = b; d_first = i; d_span = e.n; d_slack = b_slack;
            }
        }
        l->max_span = largest;
    }
    if (best && take_from(best, first, cls, n, al, mr, m)) return 1;
    if (drain && take_from(drain, d_first, cls, n, al, mr, m)) return 1;
    if (empty && take_from(empty, 0, cls, n, al, mr, m)) return 1;
    if (best || drain || empty) return take_legacy_pack(type, cls, want_blk, strict, n, al, mr, m);
    return 0;
}

// The image's memory (type: the memory type the caller picked from mr's memoryTypeBits): space in a block, or a dedicated allocation as before; bound to the image.
// kind: 0 an uploadable storage texture, 1 a GPU-written / ST_ZERO / storage / video image (separated into distinct shared blocks when DM_VK_IMGMEM_PACK=1 or DM_VK_IMG_RESIDENCY_NEXT=1).
// VK_SUCCESS, or the Vulkan error with nothing allocated
VkResult vka_imem_bind_kind(VkImage img, uint32_t type, const VkMemoryRequirements *mr, int kind, vka_imem *m) {
    memset(m, 0, sizeof *m);
    if (vka_imem_pack_on() && (type >= VK_MAX_MEMORY_TYPES || !(mr->memoryTypeBits & (1u << type)) ||
        !mr->size || !mr->alignment || (mr->alignment & (mr->alignment - 1)))) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (!sharable(img, type, mr)) return dedicated(img, type, mr, m);
    uint64_t blk = imem_block_bytes();
    uint32_t n = (uint32_t)((mr->size + UNIT - 1) / UNIT), al = mr->alignment > UNIT ? (uint32_t)(mr->alignment / UNIT) : 1;
    if (al & (al - 1)) return dedicated(img, type, mr, m);   // (Vulkan alignments are powers of two)
    int split = vka_img_residency_next();
    if (imem_pack) {
        uint64_t want_blk = blk;
        int cls = imem_pack_class(kind, mr, blk, &want_blk);
        if (mr->size >= VKA_IMEM_PACK_DED_MIN && imem_pack_ded_room()) {
            int allocated = 0;
            VkResult dr = dedicated_try(img, type, mr, m, &allocated);
            pthread_mutex_lock(&g_imu); --pending_promotions; pthread_mutex_unlock(&g_imu);
            // Never issue another bind after a failed bind on this image.
            if (allocated || (dr != VK_ERROR_OUT_OF_DEVICE_MEMORY && dr != VK_ERROR_OUT_OF_HOST_MEMORY &&
                              dr != VK_ERROR_TOO_MANY_OBJECTS)) return dr;
            // Dedicated allocation hit OOM: try any existing shared-block hole without allocating another block.
            pthread_mutex_lock(&g_imu);
            int got = take_pack(type, cls, want_blk, 1, n, al, mr, m);
            if (!got) got = take_pack(type, cls, want_blk, 0, n, al, mr, m);
            pthread_mutex_unlock(&g_imu);
            if (!got) return dr;
        } else {
            pthread_mutex_lock(&g_imu);
            int got = take_pack(type, cls, want_blk, 1, n, al, mr, m);
            pthread_mutex_unlock(&g_imu);
            if (!got) {
                iblock *nb = calloc(1, sizeof *nb);
                VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = want_blk, .memoryTypeIndex = type};
                int ok = nb && vke_init(&nb->free, (uint32_t)(want_blk / UNIT)) && !vk.vkAllocateMemory(V.dev, &ai, NULL, &nb->dm);
                if (nb && !ok) nb->dm = VK_NULL_HANDLE;
                pthread_mutex_lock(&g_imu);
                got = take_pack(type, cls, want_blk, 1, n, al, mr, m);
                if (!got && ok) { nb->type = type; nb->size = want_blk; nb->kind = cls; nb->next = g_blocks[type]; g_blocks[type] = nb; S.blocks++; S.block_bytes += want_blk; got = take_from(nb, 0, cls, n, al, mr, m); nb = NULL; }
                if (!got) got = take_pack(type, cls, want_blk, 0, n, al, mr, m);   // graceful OOM fallback to any free shared block
                if (!ok) S.fail++;
                pthread_mutex_unlock(&g_imu);
                if (nb) { if (nb->dm) vk.vkFreeMemory(V.dev, nb->dm, NULL); vke_fini(&nb->free); free(nb); }
                if (!got) return dedicated(img, type, mr, m);
            }
        }
    } else {
        pthread_mutex_lock(&g_imu);
        int got = take_fullest(type, kind, split, n, al, mr, m);
        pthread_mutex_unlock(&g_imu);
        if (!got) {   // a new block, allocated without the lock; another thread may have added one meanwhile, which is tried first
            iblock *nb = calloc(1, sizeof *nb);
            VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = blk, .memoryTypeIndex = type};
            int ok = nb && vke_init(&nb->free, (uint32_t)(blk / UNIT)) && !vk.vkAllocateMemory(V.dev, &ai, NULL, &nb->dm);
            if (nb && !ok) nb->dm = VK_NULL_HANDLE;
            pthread_mutex_lock(&g_imu);
            got = take_fullest(type, kind, split, n, al, mr, m);
            if (!got && ok) { nb->type = type; nb->size = blk; nb->kind = kind > 0; nb->next = g_blocks[type]; g_blocks[type] = nb; S.blocks++; S.block_bytes += blk; got = take(nb, kind, n, al, mr, m); nb = NULL; }
            if (!got && split) got = take_fullest(type, kind, 0, n, al, mr, m);   // graceful OOM fallback to any free shared block
            if (!ok) S.fail++;
            pthread_mutex_unlock(&g_imu);
            if (nb) { if (nb->dm) vk.vkFreeMemory(V.dev, nb->dm, NULL); vke_fini(&nb->free); free(nb); }   // not needed (another thread's block had room) or not allocated
            if (!got) return dedicated(img, type, mr, m);   // the block could not be allocated: this image as before
        }
    }
    VkResult r;
    if ((r = vk.vkBindImageMemory(V.dev, img, m->dm, m->off))) { vka_imem_free(m); return r; }
    return VK_SUCCESS;
}
VkResult vka_imem_bind(VkImage img, uint32_t type, const VkMemoryRequirements *mr, vka_imem *m) {
    return vka_imem_bind_kind(img, type, mr, 1, m);
}

// Zero-shared memory (vka_zshare.h; vka_tex.c "Zero-shared images"): the image is bound at offset 0 of the allocation its key names, made (size mr->size, type) at the key's
// first image. *fresh: 1 when this call made it (the caller counts its bytes once). VK_SUCCESS, or the Vulkan error with nothing bound (the caller binds the image as before).
// An image the driver requires a dedicated allocation for is refused (VK_ERROR_FEATURE_NOT_PRESENT): a dedicated allocation names one image
VkResult vka_imem_bind_zero(VkImage img, uint32_t type, const VkMemoryRequirements *mr, const void *key, uint32_t klen, vka_imem *m, int *fresh) {
    memset(m, 0, sizeof *m); *fresh = 0;
    if (klen > VKZ_KEY) return VK_ERROR_FEATURE_NOT_PRESENT;
    if (vk.vkGetImageMemoryRequirements2) {
        VkMemoryDedicatedRequirements dr = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
        VkMemoryRequirements2 r2 = {VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2, &dr};
        VkImageMemoryRequirementsInfo2 ri = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2, NULL, img};
        vk.vkGetImageMemoryRequirements2(V.dev, &ri, &r2);
        if (dr.requiresDedicatedAllocation) return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    pthread_mutex_lock(&g_imu);
    int i = vkz_ref(&Z, key, klen);
    VkDeviceMemory dm = i >= 0 ? (VkDeviceMemory)(uintptr_t)Z.e[i].h : VK_NULL_HANDLE;
    pthread_mutex_unlock(&g_imu);
    VkResult r;
    if (i < 0) {   // the key's first image: its allocation (callers hold vka_tex.c's table lock, so no other image of the key comes meanwhile)
        VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr->size, .memoryTypeIndex = type};
        if ((r = vk.vkAllocateMemory(V.dev, &ai, NULL, &dm))) return r;
        if ((r = vk.vkBindImageMemory(V.dev, img, dm, 0))) { vk.vkFreeMemory(V.dev, dm, NULL); return r; }
        pthread_mutex_lock(&g_imu); int k = vkz_add(&Z, key, klen, (uint64_t)(uintptr_t)dm, mr->size); pthread_mutex_unlock(&g_imu);
        if (k < 0) {   // no alias slot, now owned and freed like a dedicated allocation
            m->dm = dm;
            if (vka_imem_pack_on()) {
                m->size = mr->size;
                pthread_mutex_lock(&g_imu); S.ded++; S.ded_bytes += mr->size; pthread_mutex_unlock(&g_imu);
            }
            return VK_SUCCESS;
        }
        *fresh = 1;
    } else if ((r = vk.vkBindImageMemory(V.dev, img, dm, 0))) {
        pthread_mutex_lock(&g_imu); vkz_unref(&Z, (uint64_t)(uintptr_t)dm); pthread_mutex_unlock(&g_imu);   // (not the last: the entry's other images hold it)
        return r;
    }
    m->dm = dm; m->size = mr->size; m->z = 1;
    return VK_SUCCESS;
}
uint64_t vka_imem_zbytes(void) { uint64_t b; pthread_mutex_lock(&g_imu); vkz_stats(&Z, NULL, NULL, &b, NULL); pthread_mutex_unlock(&g_imu); return b; }
uint64_t vka_imem_zbytes_nolock(void) { uint64_t b = 0; for (int i = 0; i < Z.n; i++) b += Z.e[i].size; return b; }   // (a log line's value, read without the lock)
void vka_imem_zowned(void) { pthread_mutex_lock(&g_imu); vkz_note_own(&Z); pthread_mutex_unlock(&g_imu); }

// The memory back (after vkDestroyImage of the image bound to it, once the GPU is done with it)
uint64_t vka_imem_allocation_size(const vka_imem *m) {
    // An image pin can keep an entire block alive through its final suballocation.
    return m->blk ? ((const iblock *)m->blk)->size : m->size;
}
uint32_t vka_imem_block_used(const vka_imem *m) {
    if (!m->blk) return 0;
    pthread_mutex_lock(&g_imu);
    uint32_t used = ((const iblock *)m->blk)->free.used;
    pthread_mutex_unlock(&g_imu);
    return used;
}
void vka_imem_free(vka_imem *m) {
    if (!m->dm) return;
    if (m->z) {   // a zero-shared allocation: freed with its last image
        pthread_mutex_lock(&g_imu); int last = vkz_unref(&Z, (uint64_t)(uintptr_t)m->dm); pthread_mutex_unlock(&g_imu);
        if (last < 0) VRED_ONCE("zero-shared image memory given back twice or never taken (left as it is)");
        if (last == 1) vk.vkFreeMemory(V.dev, m->dm, NULL);
        memset(m, 0, sizeof *m); return;
    }
    if (!m->blk) {
        vk.vkFreeMemory(V.dev, m->dm, NULL);
        if (m->size) { pthread_mutex_lock(&g_imu); S.ded--; S.ded_bytes -= m->size; pthread_mutex_unlock(&g_imu); }   // (size 0: an allocation made elsewhere, vka_framegen.c)
        memset(m, 0, sizeof *m); return;
    }
    iblock *b = m->blk, *gone = NULL;
    pthread_mutex_lock(&g_imu);
    int fr = vke_free(&b->free, (uint32_t)(m->off / UNIT), m->units);
    if (fr == -2) VRED_ONCE("image memory block: units %llu+%u given back twice or never given (left as they are)", (unsigned long long)(m->off / UNIT), m->units);
    else if (fr) { VRED_ONCE("image memory block: free extent list not grown, %u units lost to reuse until the block empties", m->units); b->free.used -= m->units; }   // still counted free: the block can be released
    if (fr != -2) { S.runs--; S.run_bytes -= m->units * UNIT; S.req_bytes -= m->size; }   // a bad free was never a run
    if (vke_empty(&b->free)) {   // freed unless it is the memory type's only empty block
        b->peak_used = 0;
        int empties = 0; for (iblock *x = g_blocks[b->type]; x; x = x->next) empties += vke_empty(&x->free);
        if (empties > 1) {
            for (iblock **p = &g_blocks[b->type]; *p; p = &(*p)->next) if (*p == b) { *p = b->next; break; }
            gone = b; S.blocks--; S.block_bytes -= b->size; S.freed++;
        }
    }
    pthread_mutex_unlock(&g_imu);
    if (gone) { vk.vkFreeMemory(V.dev, gone->dm, NULL); vke_fini(&gone->free); free(gone); }
    memset(m, 0, sizeof *m);
}

// Under memory pressure: release every completely empty shared block across all memory types (active images are untouched)
uint64_t vka_imem_trim_empty(void) {
    iblock *gone = NULL;
    uint64_t freed = 0;
    pthread_mutex_lock(&g_imu);
    for (uint32_t t = 0; t < VK_MAX_MEMORY_TYPES; t++) {
        for (iblock **p = &g_blocks[t]; *p; ) {
            iblock *b = *p;
            if (vke_empty(&b->free)) {
                *p = b->next;
                b->next = gone;
                gone = b;
                S.blocks--; S.block_bytes -= b->size; S.freed++; freed += b->size;
            } else p = &b->next;
        }
    }
    pthread_mutex_unlock(&g_imu);
    for (iblock *b = gone, *nx; b; b = nx) {
        nx = b->next;
        vk.vkFreeMemory(V.dev, b->dm, NULL);
        vke_fini(&b->free);
        free(b);
    }
    return freed;
}

// For the stats line: the blocks, the bytes the images in them take, what rounding to units and the blocks' free space leave unused, the dedicated allocations
void vka_imem_stats(char *o, size_t n) {
    pthread_once(&residency_once, residency_init);
    pthread_mutex_lock(&g_imu);
    unsigned empty = 0, two = 0, four = 0;
    for (uint32_t t = 0; t < VK_MAX_MEMORY_TYPES; t++)
        for (const iblock *b = g_blocks[t]; b; b = b->next) {
            empty += vke_empty(&b->free);
            two += b->size == VKA_IMEM_PACK_GPU_BLK;
            four += b->size == VKA_IMEM_PACK_TEX_BLK;
        }
    snprintf(o, n, "image memory: %llu blocks (%.0f MiB, %llu freed), used %.1f MiB by %llu images (wasted %.2f MiB rounding to units, %.1f MiB free in blocks), %llu dedicated (%.0f MiB), %u empty blocks, fit %d, pack %d",
             (unsigned long long)S.blocks, S.block_bytes / 1048576.0, (unsigned long long)S.freed, S.req_bytes / 1048576.0, (unsigned long long)S.runs,
             (S.run_bytes - S.req_bytes) / 1048576.0, (S.block_bytes - S.run_bytes) / 1048576.0, (unsigned long long)S.ded, S.ded_bytes / 1048576.0, empty, imem_fit, imem_pack);
    if (imem_pack && n) { size_t l = strlen(o);
        snprintf(o + l, n - l, "; 2MiB=%u 4MiB=%u reserved=%llu B", two, four, (unsigned long long)(S.block_bytes + S.ded_bytes)); }
    if (S.fail) { size_t l = strlen(o); snprintf(o + l, n - l, "; %llu block allocations failed", (unsigned long long)S.fail); }
    if (Z.made) { uint64_t zi, za, zb, zs; vkz_stats(&Z, &zi, &za, &zb, &zs); size_t l = strlen(o);
        snprintf(o + l, n - l, "; zero-shared: %llu images in %llu allocations (%.0f MiB, %.0f MiB saved), %llu made their own", (unsigned long long)zi, (unsigned long long)za, zb / 1048576.0, zs / 1048576.0, (unsigned long long)Z.owned); }
    pthread_mutex_unlock(&g_imu);
}
uint64_t vka_imem_allocations(void) { pthread_mutex_lock(&g_imu); uint64_t c = S.blocks + S.ded + (uint64_t)Z.n; pthread_mutex_unlock(&g_imu); return c; }
#endif
