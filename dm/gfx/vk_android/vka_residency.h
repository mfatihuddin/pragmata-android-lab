// Bounded texture-residency preferences. Eligibility and the measured cache limit stay with vka_tex.
#ifndef VKA_RESIDENCY_H
#define VKA_RESIDENCY_H
#include "vka_texlimit.h"

enum { VKTR_NORMAL, VKTR_WARM, VKTR_LOW, VKTR_EMERGENCY };
typedef struct { uint64_t avail; unsigned band; } vktr_pressure;
static inline void vktr_sample(vktr_pressure *p, uint64_t avail, double some, double full, double shrink, int over_heap) {
    uint64_t prev = p->avail;
    if (avail) p->avail = avail;
    int falling = avail && prev > avail && prev - avail >= 96 * VKTL_MIB && avail < 768 * VKTL_MIB;
    if (over_heap || some >= shrink || full >= 5.0 || falling || (avail && avail < 512 * VKTL_MIB)) {
        p->band = VKTR_EMERGENCY;
    } else if (p->band == VKTR_EMERGENCY && (!avail || avail < 576 * VKTL_MIB)) {
        return;
    } else if (avail && (avail < 640 * VKTL_MIB || (p->band >= VKTR_LOW && avail < 672 * VKTL_MIB))) {
        p->band = VKTR_LOW;
    } else if (avail && (avail < 768 * VKTL_MIB || (p->band >= VKTR_WARM && avail < 800 * VKTL_MIB))) {
        p->band = VKTR_WARM;
    } else if (avail) {
        p->band = VKTR_NORMAL;
    }
}
// The partial window is an eviction preference. Once above the measured limit it can always be reclaimed.
static inline uint64_t vktr_keep(unsigned band, int frames) {
    if (frames <= 0 || band >= VKTR_EMERGENCY) return 0;
    return (uint64_t)frames >> band;
}
// Allow the measured pressure reserve to absorb a small overshoot for one cooldown only.
static inline int vktr_cooldown(unsigned band, int frames, uint64_t over) {
    if (frames <= 0 || band >= VKTR_EMERGENCY || over > (64 * VKTL_MIB >> band)) return 0;
    return (frames >> band) ? (frames >> band) : 1;
}
// Non-emergency working-set window in frames (~1.0s normal/warm, ~0.5s low, 8 frames emergency).
static inline uint64_t vktr_ws_window(unsigned band) {
    if (band >= VKTR_EMERGENCY) return VKTL_WS_FRAMES;
    if (band == VKTR_LOW) return 16;
    return 30;
}

// ---------- CAND95-RAM-NEXT: PSI-less predictive pressure classifier ----------
// Extends vktr_pressure with EWMA trend, drop velocity and dwell hysteresis so
// devices where /proc/pressure/memory returns EACCES proactively keep healthy
// MemAvailable headroom (~1200-1500 MiB when the working set and Android allow)
// via lossless cold/scratch/arena/fileback reclaim instead of sleeping until < 768 MiB.
enum {
    VKTR_NEXT_TARGET_DEF_MB = 1536,
    VKTR_NEXT_TARGET_MIN_MB = 896,
    VKTR_NEXT_TARGET_MAX_MB = 2048,
    VKTR_NEXT_HYST_MB = 64,
    VKTR_NEXT_RECOVER_SAMPLES = 2,
};
typedef struct {
    uint64_t avail;
    uint64_t avail_ema;
    uint64_t refill_limit;
    unsigned band;
    unsigned recover_streak;
} vktr_pressure_next;

static inline uint64_t vktr_next_clamp_target(int target_mb) {
    if (target_mb < VKTR_NEXT_TARGET_MIN_MB) target_mb = VKTR_NEXT_TARGET_MIN_MB;
    if (target_mb > VKTR_NEXT_TARGET_MAX_MB) target_mb = VKTR_NEXT_TARGET_MAX_MB;
    return (uint64_t)target_mb * VKTL_MIB;
}

static inline void vktr_sample_next(vktr_pressure_next *p, uint64_t avail, double some, double full,
                                    double shrink, int over_heap, uint64_t target_bytes) {
    if (target_bytes < (uint64_t)VKTR_NEXT_TARGET_MIN_MB * VKTL_MIB)
        target_bytes = (uint64_t)VKTR_NEXT_TARGET_MIN_MB * VKTL_MIB;
    if (target_bytes > (uint64_t)VKTR_NEXT_TARGET_MAX_MB * VKTL_MIB)
        target_bytes = (uint64_t)VKTR_NEXT_TARGET_MAX_MB * VKTL_MIB;

    uint64_t prev = p->avail;
    uint64_t prev_ema = p->avail_ema;
    if (avail) {
        p->avail = avail;
        p->avail_ema = prev_ema ? (prev_ema * 3u + avail) / 4u : avail;
    }
    uint64_t drop = (avail && prev > avail) ? (prev - avail) : 0;
    uint64_t ema_drop = (avail && prev_ema > avail) ? (prev_ema - avail) : 0;

    uint64_t hyst = (uint64_t)VKTR_NEXT_HYST_MB * VKTL_MIB;
    uint64_t warm_enter = target_bytes;
    uint64_t warm_exit = target_bytes + hyst;
    uint64_t low_enter = target_bytes > 384 * VKTL_MIB ? target_bytes - 384 * VKTL_MIB : 896 * VKTL_MIB;
    if (low_enter < 896 * VKTL_MIB) low_enter = 896 * VKTL_MIB;
    if (low_enter >= warm_enter) low_enter = warm_enter > hyst ? warm_enter - hyst : warm_enter;
    uint64_t low_exit = low_enter + hyst;
    uint64_t emerg_enter = 704 * VKTL_MIB;
    uint64_t emerg_exit = 768 * VKTL_MIB;

    int psi_emerg = (some >= 0.0 && some >= shrink) || (full >= 0.0 && full >= 5.0);
    int psi_calm = (some < 0.0 || some < shrink * 0.5) && (full < 0.0 || full < 2.0);
    int falling = avail && prev > avail;
    int fast_emerg = falling && drop >= 96 * VKTL_MIB && avail < 768 * VKTL_MIB;
    int fast_low = falling && (drop >= 96 * VKTL_MIB || ema_drop >= 96 * VKTL_MIB) && avail < low_enter + 192 * VKTL_MIB;
    int fast_warm = falling && (drop >= 64 * VKTL_MIB || ema_drop >= 64 * VKTL_MIB) && avail < warm_enter + 256 * VKTL_MIB;

    unsigned want = VKTR_NORMAL;
    if (over_heap || psi_emerg || fast_emerg || (avail && avail < emerg_enter))
        want = VKTR_EMERGENCY;
    else if ((avail && avail < low_enter) || fast_low)
        want = VKTR_LOW;
    else if ((avail && avail < warm_enter) || fast_warm)
        want = VKTR_WARM;

    if (want > p->band) {
        p->band = want;
        p->recover_streak = 0;
        return;
    }
    if (want == p->band) {
        p->recover_streak = 0;
        return;
    }

    // Step down only past the exit hysteresis mark with no active drop.
    if (p->band == VKTR_EMERGENCY) {
        if (!over_heap && psi_calm && avail && avail >= emerg_exit && drop < 32 * VKTL_MIB) {
            p->band = want >= VKTR_LOW ? VKTR_LOW : (avail < low_exit ? VKTR_LOW : VKTR_WARM);
            p->recover_streak = 0;
        }
        return;
    }
    if (p->band == VKTR_LOW) {
        if (avail && avail >= low_exit && drop < 32 * VKTL_MIB) {
            if (++p->recover_streak >= VKTR_NEXT_RECOVER_SAMPLES) {
                p->band = VKTR_WARM;
                p->recover_streak = 0;
            }
        } else {
            p->recover_streak = 0;
        }
        return;
    }
    if (p->band == VKTR_WARM) {
        if (avail && avail >= warm_exit && drop < 32 * VKTL_MIB) {
            if (++p->recover_streak >= VKTR_NEXT_RECOVER_SAMPLES) {
                p->band = VKTR_NORMAL;
                p->recover_streak = 0;
            }
        } else {
            p->recover_streak = 0;
        }
    }
}

// Lossless cold-zone texture age threshold by pressure band (CAND99).
// Reclaims stale zone textures proactively while staying strictly above active camera-pan age.
static inline int vktr_next_cold_frames(unsigned band, int base_cold_frames) {
    if (base_cold_frames <= 0) return 0;
    int f = base_cold_frames;
    if (band == VKTR_WARM) f = 240;
    else if (band == VKTR_LOW) f = 120;
    else if (band >= VKTR_EMERGENCY) f = 60;
    return f < base_cold_frames ? f : base_cold_frames;
}

static inline int vktr_next_cold_cooldown(unsigned band) {
    if (band >= VKTR_EMERGENCY) return 8;
    if (band == VKTR_LOW) return 15;
    if (band == VKTR_WARM) return 30;
    return 120;
}

static inline int vktr_next_cold_batch(unsigned band, int base_batch) {
    if (base_batch <= 0) return 0;
    int cap = band >= VKTR_EMERGENCY ? base_batch : (band == VKTR_LOW ? 64 : 48);
    return cap < base_batch ? cap : base_batch;
}

// -1 means unset. Resolve a band's default after reading the cached environment override.
static inline uint64_t vktr_prune_budget_ns(int override_ms, int ram_next, unsigned band, int emergency, int alloc_failed) {
    if (alloc_failed) return 0;
    if (override_ms < 0)
        override_ms = ram_next && !emergency ? (band >= VKTR_LOW ? 4 : 2) : 0;
    return (uint64_t)override_ms * 1000000ull;
}

// Hard minimum victim age (frames) under RAM_NEXT (CAND99):
// Keeps a hard visual-integrity floor (never 9-frame camera-turn evictions: 120f WARM, 60f LOW,
// 45f soft EMERGENCY; 0 ONLY on real alloc_failed OOM) preventing darkening rebuild storms.
static inline uint64_t vktr_next_min_age(unsigned band, int ws_keep_frames, int alloc_failed) {
    if (alloc_failed) return 0;
    int base = ws_keep_frames > 0 ? ws_keep_frames : 300;
    if (band >= VKTR_EMERGENCY) return (uint64_t)(base < 45 ? base : 45);
    if (band == VKTR_LOW) return (uint64_t)(base < 60 ? base : 60);
    if (band == VKTR_WARM) return (uint64_t)(base < 120 ? base : 120);
    return (uint64_t)base;
}

// Working-set window (frames) under RAM_NEXT: keep full ~1.0s (30 frames) in NORMAL/WARM/LOW
// and 16 frames in soft EMERGENCY (instead of 8) so lighting/probe textures do not darken on turns.
static inline uint64_t vktr_next_ws_window(unsigned band) {
    return band >= VKTR_EMERGENCY ? 16 : 30;
}

// Prune cooldown under RAM_NEXT outside emergency: never collapse to 0 just because
// total_bytes > limit + 16 MiB (avoiding per-frame qsort + eviction storms).
static inline int vktr_next_prune_cooldown(unsigned band, int base_frames, int emergency) {
    if (emergency || band >= VKTR_EMERGENCY || base_frames <= 0) return 0;
    if (band == VKTR_LOW) {
        int half = base_frames / 2;
        return half >= 7 ? half : (base_frames < 7 ? base_frames : 7);
    }
    return base_frames;
}

// Effective pressure-limit gate under RAM_NEXT when PSI is unavailable (EACCES):
// NORMAL/WARM let lossless reclaim (cold textures, scratch, MEMU, fileback, M_PURGE) work while
// allowing the image cache limit to recover cleanly when returning to NORMAL.
// LOW/EMERGENCY engage the 1/8 reserve + return-limit ratchet.
static inline int vktr_next_limit_pressed(unsigned band, int avail_fb, int legacy_pressed) {
    if (!avail_fb) return legacy_pressed;
    return band >= VKTR_LOW;
}

// Keep optional image cache growth on hold across EMERGENCY/LOW/WARM until MemAvailable
// recovers to NORMAL (>= target + hysteresis). Never bounces the limit back up to 1024 MiB
// during LOW<->EMERGENCY transitions, and never lowers the working-set floor.
static inline uint64_t vktr_next_refill_hold(vktr_pressure_next *p, unsigned previous_band, int enabled,
                                              uint64_t limit, uint64_t previous_limit, const vktl_in *in) {
    if (!enabled || p->band == VKTR_NORMAL) {
        p->refill_limit = 0;
        return limit;
    }
    if (p->band >= VKTR_LOW) {
        uint64_t tight = limit;
        if (previous_limit && previous_limit < tight) tight = previous_limit;
        if (!p->refill_limit || tight < p->refill_limit) p->refill_limit = tight;
    } else if (previous_band >= VKTR_LOW && previous_limit) {
        uint64_t hold = previous_limit > in->img_bytes ? previous_limit : in->img_bytes;
        if (!p->refill_limit || hold < p->refill_limit) p->refill_limit = hold;
    }
    if (!p->refill_limit) return limit;
    uint64_t keep = vktl_keep_bytes(in->ws_bytes);
    uint64_t cap = p->refill_limit > keep ? p->refill_limit : keep;
    return limit < cap ? limit : cap;
}

enum { VKTR_HISTORY_SIZE = 4096, VKTR_HISTORY_FRAMES = 120, VKTR_GRACE_FRAMES = 30 };
// The serial is a texture Initialize, not a descriptor ID or Vulkan handle. Confirm the pool
// generation and backing address too. Records never own images, pools or mappings.
typedef struct { uint64_t serial, pool_gen; uintptr_t storage; } vktr_key;
typedef struct { vktr_key key; uint64_t evicted, rebuilt; unsigned repeats, cost; } vktr_record;
static inline vktr_record *vktr_slot(vktr_record *table, vktr_key key) {
    uint64_t hash = key.serial * UINT64_C(11400714819323198485);
    return &table[hash >> 52];
}
static inline int vktr_matches(const vktr_record *r, vktr_key k) {
    return k.serial && r->key.serial == k.serial && r->key.pool_gen == k.pool_gen && r->key.storage == k.storage;
}
static inline void vktr_evict(vktr_record *table, vktr_key key, uint64_t frame, uint64_t bytes) {
    if (!key.serial) return;
    vktr_record *r = vktr_slot(table, key);
    if (!vktr_matches(r, key) || !r->rebuilt || frame < r->rebuilt || frame - r->rebuilt > VKTR_HISTORY_FRAMES)
        *r = (vktr_record){.key = key};
    r->evicted = frame;
    r->cost = bytes >= 4 * VKTL_MIB ? 3 : bytes >= VKTL_MIB ? 2 : 1;
}
static inline void vktr_rebuild(vktr_record *table, vktr_key key, uint64_t frame) {
    vktr_record *r = vktr_slot(table, key);
    if (!vktr_matches(r, key) || !r->evicted || frame < r->evicted || frame - r->evicted > VKTR_HISTORY_FRAMES) return;
    if (r->repeats < 4) r->repeats++;
    r->evicted = 0;
    r->rebuilt = frame;
}
static inline uint64_t vktr_rank(vktr_record *table, vktr_key key, uint64_t last, uint64_t frame) {
    const vktr_record *r = vktr_slot(table, key);
    if (!vktr_matches(r, key) || !r->rebuilt || frame < r->rebuilt || frame - r->rebuilt > VKTR_HISTORY_FRAMES) return last;
    uint64_t bias = (uint64_t)r->repeats * r->cost * 4;
    if (frame - r->rebuilt < VKTR_GRACE_FRAMES) bias += VKTR_GRACE_FRAMES - (frame - r->rebuilt);
    return last + bias;
}
// Reuse history uses the same 192 KiB as the original table on ARM64. Four
// ways let a wave of evictions keep nearby identities without extra storage.
enum { VKTR_REUSE_WAYS = 4, VKTR_REUSE_FRAMES = 900, VKTR_REUSE_IDLE = 450 };
static inline vktr_record *vktr_reuse_bucket(vktr_record *table, vktr_key key) {
    uint64_t hash = key.serial * UINT64_C(11400714819323198485);
    return table + (hash >> 54) * VKTR_REUSE_WAYS;
}
static inline vktr_record *vktr_reuse_find(vktr_record *table, vktr_key key) {
    if (!key.serial) return NULL;
    vktr_record *bucket = vktr_reuse_bucket(table, key);
    for (unsigned i = 0; i < VKTR_REUSE_WAYS; i++)
        if (vktr_matches(&bucket[i], key)) return &bucket[i];
    return NULL;
}
static inline void vktr_reuse_evict(vktr_record *table, vktr_key key, uint64_t frame) {
    if (!key.serial) return;
    vktr_record *r = vktr_reuse_find(table, key);
    if (!r) {
        vktr_record *bucket = vktr_reuse_bucket(table, key);
        r = bucket;
        for (unsigned i = 1; i < VKTR_REUSE_WAYS; i++) {
            uint64_t age = bucket[i].evicted ? bucket[i].evicted : bucket[i].rebuilt;
            uint64_t oldest = r->evicted ? r->evicted : r->rebuilt;
            if (age < oldest) r = &bucket[i];
        }
        *r = (vktr_record){.key = key};
    } else if (!r->rebuilt || frame < r->rebuilt || frame - r->rebuilt > VKTR_REUSE_FRAMES) {
        r->rebuilt = 0;
        r->repeats = 0;
        r->cost = 0;
    }
    r->evicted = frame;
}
static inline int vktr_reuse_pending(const vktr_record *r, uint64_t frame) {
    return r && r->evicted && frame >= r->evicted && frame - r->evicted <= VKTR_REUSE_FRAMES;
}
static inline int vktr_reuse_rebuild(vktr_record *r, uint64_t frame, uint64_t elapsed_ns) {
    if (!vktr_reuse_pending(r, frame)) return 0;
    // Units of 64 us, capped at 6.144 ms to limit the effect of one stall.
    uint64_t cost = elapsed_ns / 64000;
    if (cost > 96) cost = 96;
    r->cost = r->repeats ? (r->cost + (unsigned)cost + 1) / 2 : (unsigned)cost;
    if (r->repeats < 4) r->repeats++;
    r->evicted = 0;
    r->rebuilt = frame;
    return 1;
}
static inline uint64_t vktr_reuse_bias(vktr_record *table, vktr_key key, uint64_t last, uint64_t frame) {
    const vktr_record *r = vktr_reuse_find(table, key);
    if (!r || r->evicted || !r->repeats || frame < r->rebuilt ||
        frame - r->rebuilt > VKTR_REUSE_FRAMES || frame < last || frame - last >= VKTR_REUSE_IDLE) return 0;
    uint64_t bias = (r->repeats >= 2 ? 120u + 48u * r->repeats : 72u + 24u * r->repeats) + r->cost;
    return bias * (VKTR_REUSE_IDLE - (frame - last)) / VKTR_REUSE_IDLE;
}

// ---------- ASTRA-RESIDENCY-NEXT (DM_VK_IMG_RESIDENCY_NEXT, default 1, restart) ----------
// Keeps reuse ranking, virtual-pool dense texture residency identity, bounded soft-emergency
// batching (strictly <= limit), expanded sparse-block draining and uploadable/GPU shared-block
// separation behind a single reversible switch whose OFF path matches the baseline verbatim.
enum {
    VKTR_DRAIN_MAX_CANDIDATES_BASE = 1024,
    VKTR_DRAIN_MAX_CANDIDATES_NEXT = 4096,
    VKTR_DRAIN_MAX_ITEMS_BASE = 24,
    VKTR_DRAIN_MAX_ITEMS_NEXT = 64,
    VKTR_SOFT_EMERG_BATCH_MAX_MB = 16,
};
static const uint64_t VKTR_DRAIN_SOFT_EMERG_NS = 2000000ull;

static inline int vktr_next_allow_vpool(int residency_next) {
    return residency_next != 0;
}

// Keep reuse-priority eviction ordering in soft emergency (band 3, !alloc_failed) so cold
// non-reused images are reclaimed before proven-reused ones without retaining extra bytes
// above limit_bytes. Real OOM (alloc_failed) falls back to raw LRU order.
static inline int vktr_next_rank_active(int residency_next, int base_rank, int reuse, int alloc_failed) {
    return base_rank || (residency_next && reuse && !alloc_failed);
}

// Proactive cold-zone reclaim skips proven-reused textures in soft band 3 too (bounded budget
// enforcement still runs immediately afterwards in vka_tex_prune_locked).
static inline int vktr_next_cold_skip_reused(int residency_next, unsigned rband) {
    return rband <= VKTR_LOW || residency_next != 0;
}

// When a non-OOM prune exhausts all eligible candidates while still over limit_bytes (dry),
// wait 6 frames before scanning again so 1-image/frame (0.1 MiB) age-outs batch into one
// descriptor update instead of stalling the GPU every frame. Real OOM bypasses immediately.
static inline int vktr_next_dry_cooldown(int residency_next, int alloc_failed) {
    return (residency_next && !alloc_failed) ? 6 : 0;
}

// In soft band 3 (!alloc_failed), target == limit_bytes with cooldown == 0 causes 1-2 image
// micro-prunes on every texture miss. Trim a small downward batch below limit_bytes (never
// above it, never below working set or floor) so descriptor rewrites stay batched.
static inline uint64_t vktr_next_soft_emerg_batch_target(int residency_next, uint64_t target,
                                                         uint64_t limit, uint64_t ws,
                                                         uint64_t total, int emergency,
                                                         int alloc_failed, int ram_next) {
    if (!residency_next || !ram_next || !emergency || alloc_failed || total <= limit || target != limit)
        return target;
    uint64_t margin = limit / 64;
    if (margin > (uint64_t)VKTR_SOFT_EMERG_BATCH_MAX_MB * VKTL_MIB)
        margin = (uint64_t)VKTR_SOFT_EMERG_BATCH_MAX_MB * VKTL_MIB;
    uint64_t floor_b = vktl_keep_bytes(ws);
    uint64_t batch = vktl_sub(limit, margin);
    if (batch < floor_b) batch = floor_b;
    return batch < target ? batch : target;
}

static inline int vktr_next_drain_eligible(int residency_next, int drain_on, int ram_next,
                                           int alloc_failed, uint64_t budget_ns, unsigned band,
                                           uint64_t total, uint64_t target) {
    if (!drain_on || !ram_next || alloc_failed || band < VKTR_LOW || total <= target) return 0;
    return residency_next ? 1 : (budget_ns != 0);
}

static inline int vktr_next_drain_max_candidates(int residency_next) {
    return residency_next ? VKTR_DRAIN_MAX_CANDIDATES_NEXT : VKTR_DRAIN_MAX_CANDIDATES_BASE;
}

static inline int vktr_next_drain_max_items(int residency_next) {
    return residency_next ? VKTR_DRAIN_MAX_ITEMS_NEXT : VKTR_DRAIN_MAX_ITEMS_BASE;
}

// Separate uploadable storage textures (kind 0) from GPU-written/ST_ZERO targets (kind 1) in
// shared blocks when split_on != 0 so long-lived render targets do not pin freed texture slabs.
// An empty block serves either kind; split_on == 0 preserves the single shared list.
static inline int vktr_imem_blk_takes(int split_on, int blk_kind, int blk_empty, int img_kind) {
    if (!split_on || blk_empty) return 1;
    return (blk_kind > 0) == (img_kind > 0);
}
// The urgent prune can already have returned empty blocks before the caller trims again.
static inline int vktr_retry_after_trim(int on, uint64_t before, uint64_t after, uint64_t returned) {
    return returned != 0 || (on && before != after);
}
#endif
