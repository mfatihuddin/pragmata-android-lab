/* PoolGen V2: universal conventional descriptor-set generations.
 * - Keeps the exact existing Set 1 layout (PSO-cache compatible with -fp0 / -fp0-vrs).
 * - Tracks ALL vka_img classes (normal, level children im->par, sparse im->rs, zero-shared, zold).
 * - Dead/destroyed views are replaced with g_null_view instead of blocking activation (0 unavailable slots).
 * - Accounts ONLY quarantined dead-image RAM (64 MiB normal / 16 MiB low-RAM cap), never live textures.
 * - Uses 2 mirror sets (136.5 MiB Turnip BO) + canonical g_set as a 3rd overflow generation (0 extra MiB)
 *   for same-CB binding bursts, with fail-closed drains and zero permanent fallback on transient exhaustion. */
enum {
    POOLGEN_COUNT = 2,
    POOLGEN_OVERFLOW_BIT = 1u << POOLGEN_COUNT,
    POOLGEN_MIRROR_MASK = (1u << POOLGEN_COUNT) - 1u,
    POOLGEN_SLOTS = 32768,
    POOLGEN_DESCRIPTOR_BYTES = 72,
    POOLGEN_LOW_MEM_MIB = 832,
    POOLGEN_CRIT_MEM_MIB = 640,
};
#define POOLGEN_TABLE_CAP (160ull << 20)
#define POOLGEN_DEAD_CAP (64ull << 20)
#define POOLGEN_DEAD_CAP_MID (32ull << 20)
#define POOLGEN_DEAD_CAP_LOW (16ull << 20)

typedef struct {
    uint32_t key;   // 1 + (binding << 20) + array index
    uint16_t prev, next;   // intrusive list on desired->poolgen_head (1-based index)
    uint8_t dirty, dirty_live, null_written, present, write_null;
    view_ent *desired, *resident[POOLGEN_COUNT];
} poolgen_slot;

static struct {
    VkDescriptorPool pool;
    VkDescriptorSet set[POOLGEN_COUNT];
    poolgen_slot *slots;
    uint16_t *pop_list;
    uint16_t *delta[POOLGEN_COUNT];
    uint32_t nd[POOLGEN_COUNT], nd_live[POOLGEN_COUNT], populated;
    uint64_t scrubbed_seq[POOLGEN_COUNT];
    uint64_t copies, null_writes, null_skips, publications, drains, fence_waits, overflow_binds, dead_scrubs, cur_busy_reap_skips;
    int on, saturated, current;
} PG;

static uint64_t poolgen_im_bytes(const vka_img *im) {
    if (!im || im->par) return 0;
    if (im->bytes) return im->bytes;
    return im->m.dm ? vka_imem_allocation_size(&im->m) : 0;
}

static void poolgen_pin_view(view_ent *v) {
    if (!v) return;
    if (++v->poolgen_refs == 1 && v->poolgen_im && v->poolgen_im->par)
        v->poolgen_im->par->poolgen_child_pins++;
}

static void poolgen_unref_view(view_ent *v) {
    if (!v || !v->poolgen_refs) return;
    if (--v->poolgen_refs == 0 && v->poolgen_im && v->poolgen_im->par)
        v->poolgen_im->par->poolgen_child_pins--;
}

static void poolgen_unlink_slot(poolgen_slot *s) {
    view_ent *v = s->desired;
    if (!v) return;
    if (s->prev) PG.slots[s->prev - 1].next = s->next;
    else v->poolgen_head = s->next;
    if (s->next) PG.slots[s->next - 1].prev = s->prev;
    s->prev = s->next = 0;
}

static void poolgen_link_slot(poolgen_slot *s, view_ent *v) {
    if (!v) return;
    uint16_t idx = (uint16_t)(s - PG.slots + 1);
    s->prev = 0;
    s->next = v->poolgen_head;
    if (s->next) PG.slots[s->next - 1].prev = idx;
    v->poolgen_head = idx;
}

static void poolgen_mark_dirty(poolgen_slot *s, unsigned k, int is_live) {
    uint8_t bit = (uint8_t)(1u << k);
    if (!is_live && s->write_null && !s->resident[k] && (s->null_written & bit)) {
        PG.null_skips++;
        return;
    }
    if (!(s->dirty & bit)) {
        s->dirty |= bit;
        PG.delta[k][PG.nd[k]++] = (uint16_t)(s - PG.slots);
    }
    if (is_live && !(s->dirty_live & bit)) {
        s->dirty_live |= bit;
        PG.nd_live[k]++;
    }
}

static void poolgen_set_desired_locked(poolgen_slot *s, view_ent *owner, uint8_t write_null) {
    if (s->desired == owner && s->write_null == write_null && s->present) return;
    poolgen_unlink_slot(s);
    poolgen_unref_view(s->desired);
    s->desired = owner;
    s->write_null = write_null;
    s->present = 1;
    if (owner) {
        poolgen_pin_view(owner);
        poolgen_link_slot(s, owner);
    }
    for (unsigned k = 0; k < POOLGEN_COUNT; k++) poolgen_mark_dirty(s, k, !write_null);
}

/* Called under g_poolgen_mu before destroying an unpinned view. Replaces any
 * referencing slot with g_null_view so mirrors never copy a destroyed handle. */
static void poolgen_forget_view(view_ent *v) {
    if (!PG.slots || !v) return;
    while (v->poolgen_head) {
        poolgen_slot *s = &PG.slots[v->poolgen_head - 1];
        poolgen_unlink_slot(s);
        poolgen_unref_view(s->desired);
        s->desired = NULL;
        s->write_null = 1;
        for (unsigned k = 0; k < POOLGEN_COUNT; k++) poolgen_mark_dirty(s, k, 0);
    }
}

static void poolgen_setup(const VkDescriptorPoolSize *sizes, uint32_t count) {
    if (!VKA_ENV("DM_VK_POOL_SET_GENERATIONS", 0) || V.db_on ||
        V.driver_id != VK_DRIVER_ID_MESA_TURNIP ||
        VKA_ENV("DM_VK_FSR4_DEFER_SUB", 0)) return;
    VkDescriptorPoolSize all[3];
    uint64_t descriptors = 0;
    for (uint32_t i = 0; i < count; i++) {
        all[i] = sizes[i];
        all[i].descriptorCount *= POOLGEN_COUNT;
        descriptors += all[i].descriptorCount;
    }
    if (descriptors * POOLGEN_DESCRIPTOR_BYTES > POOLGEN_TABLE_CAP) return;
    VkPhysicalDeviceDescriptorIndexingProperties dp = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES};
    VkPhysicalDeviceProperties2 props = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &dp};
    vk.vkGetPhysicalDeviceProperties2(V.pd, &props);
    if (descriptors + descriptors / POOLGEN_COUNT > dp.maxUpdateAfterBindDescriptorsInAllPools) return;
    VkDescriptorPoolCreateInfo pi = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT, .maxSets = POOLGEN_COUNT,
        .poolSizeCount = count, .pPoolSizes = all,
    };
    VkDescriptorSetLayout layouts[POOLGEN_COUNT] = {g_dsl, g_dsl};
    VkDescriptorSetAllocateInfo ai = {
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorSetCount = POOLGEN_COUNT,
        .pSetLayouts = layouts,
    };
    PG.slots = calloc(POOLGEN_SLOTS, sizeof(*PG.slots));
    PG.pop_list = calloc(POOLGEN_SLOTS / 2, sizeof(*PG.pop_list));
    for (unsigned i = 0; i < POOLGEN_COUNT; i++) PG.delta[i] = calloc(POOLGEN_SLOTS, sizeof(uint16_t));
    if (!PG.slots || !PG.pop_list || !PG.delta[0] || !PG.delta[1]) goto failed;
    if (vk.vkCreateDescriptorPool(V.dev, &pi, NULL, &PG.pool)) goto failed;
    ai.descriptorPool = PG.pool;
    if (vk.vkAllocateDescriptorSets(V.dev, &ai, PG.set)) goto failed;
    atomic_store_explicit(&g_poolgen_ever_on, 1, memory_order_release);
    PG.on = 1;
    PG.current = -1;
    VLOG("bindless sets v2: %d mirrors + canonical overflow, %.2f MiB descriptor reservation, %.0f MiB quarantine cap",
         POOLGEN_COUNT, (double)(descriptors * POOLGEN_DESCRIPTOR_BYTES) / (1 << 20),
         (double)POOLGEN_DEAD_CAP / (1 << 20));
    return;
failed:
    if (PG.pool) vk.vkDestroyDescriptorPool(V.dev, PG.pool, NULL);
    free(PG.slots);
    free(PG.pop_list);
    for (unsigned i = 0; i < POOLGEN_COUNT; i++) free(PG.delta[i]);
    memset(&PG, 0, sizeof PG);
    VLOG("bindless sets v2: generation allocation unavailable, using legacy set");
}

static poolgen_slot *poolgen_find(unsigned binding, unsigned id, int add) {
    uint32_t key = 1u + (binding << 20) + id;
    unsigned at = (key * 2654435761u) >> (32 - 15);
    for (;;) {
        poolgen_slot *s = &PG.slots[at];
        if (s->key == key) return s;
        if (!s->key) {
            if (!add || PG.populated == POOLGEN_SLOTS / 2) return NULL;
            s->key = key;
            PG.pop_list[PG.populated++] = (uint16_t)at;
            return s;
        }
        at = (at + 1u) % POOLGEN_SLOTS;
    }
}

static int poolgen_canonical_busy(void) {
    return PG.on && (vka_exec_poolgen_busy() & POOLGEN_OVERFLOW_BIT) != 0;
}

static void poolgen_write(unsigned binding, unsigned id, VkImageView view, vka_img *im) {
    if (!PG.on || PG.saturated) return;
    pthread_mutex_lock(&g_poolgen_mu);
    poolgen_slot *s = poolgen_find(binding, id, 1);
    if (!s) { PG.saturated = 1; goto out; }
    if (binding == 1) {
        // Samplers live for the device lifetime; always copy from g_set.
        poolgen_set_desired_locked(s, NULL, 0);
        for (unsigned k = 0; k < POOLGEN_COUNT; k++) poolgen_mark_dirty(s, k, 1);
        goto out;
    }
    view_ent *owner = NULL;
    if (view && view != g_null_view && im) {
        for (view_ent *v = VIEWS(im); v; v = v->next)
            if (v->v == view) { owner = v; break; }
    }
    if (owner && !owner->poolgen_dead) {
        poolgen_set_desired_locked(s, owner, 0);
    } else {
        // Null view or unowned/dead view: write g_null_view safely instead of blocking the entire table.
        poolgen_set_desired_locked(s, NULL, 1);
    }
out:
    pthread_mutex_unlock(&g_poolgen_mu);
}

static void poolgen_legacy_written(const VkWriteDescriptorSet *writes, unsigned count) {
    if (!PG.slots || PG.on) return;
    pthread_mutex_lock(&g_poolgen_mu);
    for (unsigned i = 0; i < count; i++) {
        for (unsigned j = 0; j < writes[i].descriptorCount; j++) {
            poolgen_slot *s = poolgen_find(writes[i].dstBinding, writes[i].dstArrayElement + j, 0);
            if (!s) continue;
            poolgen_unlink_slot(s);
            poolgen_unref_view(s->desired);
            s->desired = NULL;
            s->write_null = 1;
        }
    }
    pthread_mutex_unlock(&g_poolgen_mu);
}

static int poolgen_idle(void) {
    vka_enc_sync();
    if (!vka_queue_idle() || vka_hung()) {
        if (!vka_hung()) vka_render_failed("descriptor generation drain", VK_TIMEOUT);
        return 0;
    }
    vka_exec_poolgen_idle();
    PG.drains++;
    return 1;
}

/* Wait only for the oldest retired-candidate mirror's timeline fence instead of draining the whole GPU queue. */
static int poolgen_wait_mirror(unsigned candidate_mask) {
    uint64_t f = vka_exec_poolgen_min_fence(candidate_mask);
    if (!f) return 0;
    vka_enc_sync();
    if (!vka_wait_done(f, vka_hang_ns()) || vka_hung()) {
        if (!vka_hung()) vka_render_failed("descriptor generation fence wait", VK_TIMEOUT);
        return -1;
    }
    PG.fence_waits++;
    return 1;
}

static void poolgen_publish_ex(unsigned k, int count_pub) {
    enum { BATCH = 64 };
    VkCopyDescriptorSet copies[BATCH];
    VkWriteDescriptorSet writes[BATCH];
    VkDescriptorImageInfo infos[BATCH];
    unsigned nc = 0, nw = 0;
    pthread_mutex_lock(&g_poolgen_mu);
    unsigned nd = PG.nd[k];
    for (unsigned i = 0; i < nd; i++) {
        poolgen_slot *s = &PG.slots[PG.delta[k][i]];
        unsigned key = s->key - 1u, binding = key >> 20, id = key & ((1u << 20) - 1);
        // Drop any desired view that died since it was staged; emit g_null_view safely.
        if (s->desired && s->desired->poolgen_dead) {
            poolgen_unlink_slot(s);
            poolgen_unref_view(s->desired);
            s->desired = NULL;
            s->write_null = 1;
        }
        uint8_t kbit = (uint8_t)(1u << k);
        if (s->write_null && binding != 1) {
            if (s->resident[k] != NULL || !(s->null_written & kbit)) {
                infos[nw] = (VkDescriptorImageInfo){VK_NULL_HANDLE, g_null_view, VK_IMAGE_LAYOUT_GENERAL};
                writes[nw] = (VkWriteDescriptorSet){
                    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    .dstSet = PG.set[k], .dstBinding = binding, .dstArrayElement = id, .descriptorCount = 1,
                    .descriptorType = binding == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                    .pImageInfo = &infos[nw],
                };
                nw++;
                PG.null_writes++;
                if (nw == BATCH) {
                    vk.vkUpdateDescriptorSets(V.dev, nw, writes, 0, NULL);
                    nw = 0;
                }
                s->null_written |= kbit;
            } else {
                PG.null_skips++;
            }
            poolgen_unref_view(s->resident[k]);
            s->resident[k] = NULL;
        } else {
            if (nc && copies[nc - 1].srcBinding == binding &&
                copies[nc - 1].srcArrayElement + copies[nc - 1].descriptorCount == id) {
                copies[nc - 1].descriptorCount++;
            } else {
                copies[nc++] = (VkCopyDescriptorSet){
                    VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
                    .srcSet = g_set, .srcBinding = binding, .srcArrayElement = id,
                    .dstSet = PG.set[k], .dstBinding = binding, .dstArrayElement = id, .descriptorCount = 1,
                };
            }
            if (nc == BATCH) {
                vk.vkUpdateDescriptorSets(V.dev, 0, NULL, nc, copies);
                nc = 0;
            }
            s->null_written &= (uint8_t)~kbit;
            if (s->desired != s->resident[k]) {
                poolgen_pin_view(s->desired);
                poolgen_unref_view(s->resident[k]);
                s->resident[k] = s->desired;
            }
        }
        s->dirty &= (uint8_t)~kbit;
        s->dirty_live &= (uint8_t)~kbit;
    }
    if (nw) vk.vkUpdateDescriptorSets(V.dev, nw, writes, 0, NULL);
    if (nc) vk.vkUpdateDescriptorSets(V.dev, 0, NULL, nc, copies);
    PG.copies += nd;
    PG.nd[k] = 0;
    PG.nd_live[k] = 0;
    if (count_pub) PG.publications++;
    pthread_mutex_unlock(&g_poolgen_mu);
    if (count_pub) PG.current = (int)k;
}

/* Scrub dead quarantined references from any retired mirror k without draining the GPU. */
static void poolgen_scrub_dead_locked_release(unsigned free_mask) {
    if (!PG.on || !PG.slots || !atomic_load_explicit(&g_poolgen_dead_count, memory_order_acquire)) return;
    uint64_t dseq = atomic_load_explicit(&g_poolgen_dead_seq, memory_order_acquire);
    unsigned need_mask = 0;
    for (unsigned k = 0; k < POOLGEN_COUNT; k++) {
        if ((free_mask & (1u << k)) && PG.scrubbed_seq[k] != dseq) need_mask |= 1u << k;
    }
    if (!need_mask) return;
    unsigned touched = 0;
    pthread_mutex_lock(&g_poolgen_mu);
    for (unsigned p = 0; p < PG.populated; p++) {
        poolgen_slot *s = &PG.slots[PG.pop_list[p]];
        if (!s->key) continue;
        if (s->desired && s->desired->poolgen_dead) {
            poolgen_unlink_slot(s);
            poolgen_unref_view(s->desired);
            s->desired = NULL;
            s->write_null = 1;
            for (unsigned k = 0; k < POOLGEN_COUNT; k++) poolgen_mark_dirty(s, k, 0);
        }
        for (unsigned k = 0; k < POOLGEN_COUNT; k++) {
            if (!(need_mask & (1u << k))) continue;
            if (s->resident[k] && s->resident[k]->poolgen_dead) {
                poolgen_mark_dirty(s, k, 0);
                touched |= 1u << k;
            }
        }
    }
    pthread_mutex_unlock(&g_poolgen_mu);
    for (unsigned k = 0; k < POOLGEN_COUNT; k++) {
        if ((touched & (1u << k)) && PG.nd[k]) {
            poolgen_publish_ex(k, 0);
            PG.dead_scrubs++;
        }
        if (need_mask & (1u << k)) PG.scrubbed_seq[k] = dseq;
    }
}

static void poolgen_reap(void) {
    if (!PG.slots || vka_hung()) return;
    if (!PG.on && PG.pool && !(vka_exec_poolgen_busy() & POOLGEN_MIRROR_MASK)) {
        vk.vkDestroyDescriptorPool(V.dev, PG.pool, NULL);
        PG.pool = VK_NULL_HANDLE;
        pthread_mutex_lock(&g_poolgen_mu);
        for (unsigned p = 0; p < PG.populated; p++) {
            poolgen_slot *s = &PG.slots[PG.pop_list[p]];
            for (unsigned k = 0; k < POOLGEN_COUNT; k++) {
                poolgen_unref_view(s->resident[k]);
                s->resident[k] = NULL;
            }
            s->dirty = 0;
            s->dirty_live = 0;
            s->null_written = 0;
        }
        memset(PG.nd, 0, sizeof PG.nd);
        memset(PG.nd_live, 0, sizeof PG.nd_live);
        pthread_mutex_unlock(&g_poolgen_mu);
    }
    if (atomic_load_explicit(&g_poolgen_dead_count, memory_order_acquire)) {
        unsigned busy = vka_exec_poolgen_busy();
        unsigned free_mask = (~busy) & POOLGEN_MIRROR_MASK;
        if (free_mask) poolgen_scrub_dead_locked_release(free_mask);
        poolgen_collect_images();
        uint32_t avail = vka_tex_avail_mib();
        uint64_t cap = (avail && avail < POOLGEN_CRIT_MEM_MIB) ? POOLGEN_DEAD_CAP_LOW
                     : (avail && avail < POOLGEN_LOW_MEM_MIB)  ? POOLGEN_DEAD_CAP_MID
                     : POOLGEN_DEAD_CAP;
        if (atomic_load_explicit(&g_poolgen_dead_bytes, memory_order_acquire) > cap) {
            unsigned busy_now = vka_exec_poolgen_busy();
            unsigned cur_all = vka_exec_poolgen_current() & (POOLGEN_MIRROR_MASK | POOLGEN_OVERFLOW_BIT);
            unsigned sub_busy = (busy_now & POOLGEN_MIRROR_MASK) & ~cur_all;
            unsigned sub_ovf = (busy_now & POOLGEN_OVERFLOW_BIT) & ~cur_all;
            if (!sub_busy && !sub_ovf) {
                /* Only the still-open command buffer holds the mirror/overflow; vkQueueWaitIdle cannot release it. */
                PG.cur_busy_reap_skips++;
                return;
            }
            if (sub_busy) {
                int wr = poolgen_wait_mirror(sub_busy);
                if (wr < 0) return;
                if (wr > 0) {
                    free_mask = (~vka_exec_poolgen_busy()) & POOLGEN_MIRROR_MASK;
                    if (free_mask) poolgen_scrub_dead_locked_release(free_mask);
                    poolgen_collect_images();
                }
            }
            unsigned post_busy = vka_exec_poolgen_busy();
            if (atomic_load_explicit(&g_poolgen_dead_bytes, memory_order_acquire) > cap &&
                ((post_busy & (POOLGEN_MIRROR_MASK | POOLGEN_OVERFLOW_BIT)) & ~cur_all) &&
                poolgen_idle()) {
                free_mask = (~vka_exec_poolgen_busy()) & POOLGEN_MIRROR_MASK;
                if (free_mask) poolgen_scrub_dead_locked_release(free_mask);
                poolgen_collect_images();
            }
        }
    }
}

static VkDescriptorSet poolgen_bind(void) {
    if (vka_hung()) return VK_NULL_HANDLE;
    poolgen_reap();
    if (!PG.on) return g_set;
    if (PG.saturated) {
        if (!poolgen_idle()) return VK_NULL_HANDLE;
        PG.on = 0;
        VLOG("bindless sets v2: legacy fallback (catalog full), %llu publications, %llu copied slots, %llu drains, %.2f MiB peak quarantine",
             (unsigned long long)PG.publications, (unsigned long long)PG.copies,
             (unsigned long long)PG.drains, (double)g_poolgen_dead_peak / (1 << 20));
        poolgen_reap();
        return g_set;
    }
    int k = PG.current;
    unsigned cur_busy = vka_exec_poolgen_current() & POOLGEN_MIRROR_MASK;
    /* Keep the spare mirror for live writes once this CB uses a mirror.
     * Before that, dead-only updates can rotate to a free mirror to retire quarantine. */
    if (k >= 0 && !PG.nd_live[k]) {
        if (cur_busy || !PG.nd[k] || !atomic_load_explicit(&g_poolgen_dead_bytes, memory_order_acquire) ||
            (vka_exec_poolgen_busy() & POOLGEN_MIRROR_MASK) == POOLGEN_MIRROR_MASK) {
            vka_exec_poolgen_use((unsigned)k);
            return PG.set[k];
        }
    }
    // If both mirrors are already locked in the STILL-OPEN current command buffer, overflow cleanly without draining!
    if (cur_busy == POOLGEN_MIRROR_MASK) {
        vka_exec_poolgen_use(POOLGEN_COUNT);
        PG.overflow_binds++;
        return g_set;
    }
    unsigned busy = vka_exec_poolgen_busy() & POOLGEN_MIRROR_MASK;
    if (busy == POOLGEN_MIRROR_MASK) {
        int wr = poolgen_wait_mirror(POOLGEN_MIRROR_MASK & ~cur_busy);
        if (wr < 0) return VK_NULL_HANDLE;
        busy = vka_exec_poolgen_busy() & POOLGEN_MIRROR_MASK;
        if (busy == POOLGEN_MIRROR_MASK) {
            if (!poolgen_idle()) return VK_NULL_HANDLE;
            busy = vka_exec_poolgen_busy() & POOLGEN_MIRROR_MASK;
        }
    }
    if (busy == POOLGEN_MIRROR_MASK) {
        vka_exec_poolgen_use(POOLGEN_COUNT);
        PG.overflow_binds++;
        return g_set;
    }
    k = (busy & 1u) ? 1 : 0;
    poolgen_publish_ex((unsigned)k, 1);
    vka_exec_poolgen_use((unsigned)k);
    if (PG.publications <= 4 || !(PG.publications & (PG.publications - 1u))) {
        VLOG("bindless sets v2: pub #%llu mirror %d (%llu slots, %llu nulls, %llu null_skips, %llu drains, %llu fwaits, %llu cb_skips, %llu overflow, %.2f/%.2f MiB quarantine cur/peak)",
             (unsigned long long)PG.publications, k, (unsigned long long)PG.copies,
             (unsigned long long)PG.null_writes, (unsigned long long)PG.null_skips,
             (unsigned long long)PG.drains, (unsigned long long)PG.fence_waits,
             (unsigned long long)PG.cur_busy_reap_skips, (unsigned long long)PG.overflow_binds,
             (double)atomic_load_explicit(&g_poolgen_dead_bytes, memory_order_relaxed) / (1 << 20),
             (double)g_poolgen_dead_peak / (1 << 20));
    }
    return PG.set[k];
}
