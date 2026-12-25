// Caller has materialized the current descriptors. Resolve their exact VkDeviceMemory
// intervals under the same locks as placement. No pin, wait, remap or cache of mappings.
typedef struct { uint64_t id, off; } stride_header;
static int stride_piece(stride_header *h, int src, uint64_t id, uint64_t off, uint64_t n) {
    if (!id || !n || n > UINT64_MAX - off) return 0;
    if (src) { h->id = id; h->off = off; return n == 104; }
    return id != h->id || off >= h->off + 104 || off + n <= h->off;
}
static int stride_interval(stride_header *h, int src, uint64_t a, const VkDescriptorBufferInfo *b) {
    if (!b || !b->buffer || !a || !b->range || b->range > UINT64_MAX - a) return 0;
    int idx = sg_find((uintptr_t)a);
    if (idx < 0) return 0;
    const seg_t *s = g_sg + idx;
    if (s->buf != b->buffer || a < s->lo || a + b->range > s->hi ||
        b->offset < s->boff || b->offset - s->boff != a - s->lo) return 0;
    // Base low six bits can select bytes 0..60. +40 is the only atomic on this
    // binding. Require even that word to be in the same linear physical interval.
    if (src && b->range < 104) return 0;
    uint64_t n = src ? 104 : b->range;
    if (s->cpu_mapped)
        return stride_piece(h, src, (uint64_t)(uintptr_t)s->mem, b->offset, n);
    const vka_vp_pool *p = vka_vp_find(&g_vptab, a);
    if (!p || p->dropping || p->ndefers || p->nretired || a + n > p->hi) return 0;
    size_t l = 0, r = p->nmaps;
    while (l < r) {
        size_t mid = l + (r-l)/2;
        if (p->maps[mid].hi <= a) l = mid + 1; else r = mid;
    }
    // Bound CPU cost. A hole, split header, uncertain retirement or any
    // possible overlap leaves the already available COMPUTE pipeline in use.
    for (unsigned pieces = 0; n && l < p->nmaps && pieces < 32; ++l, ++pieces) {
        const vka_vp_map *m = &p->maps[l];
        if (m->lo > a || m->hi <= a || a - m->lo > UINT64_MAX - m->mem_off) return 0;
        uint64_t part = m->hi - a < n ? m->hi - a : n;
        if (!stride_piece(h, src, m->mem_id, m->mem_off + (a - m->lo), part)) return 0;
        a += part;
        n -= part;
    }
    return !n;
}
int vka_stride_safe(const VkWriteDescriptorSet *w, const uint64_t *ad, uint32_t n) {
    // Exact 5e69 signature. 5 = header, 6/7/9/10/11 = every other buffer
    // written, including atomics. 8 and the other CBUFs have no writes.
    const uint32_t need = 0xee0u;
    uint32_t have = 0, at[12] = {0};
    if (n != 14) return 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t j = w[i].dstBinding;
        if (j >= 12 || !(need & (1u << j))) continue;
        if ((have & (1u << j)) || w[i].descriptorCount != 1 || w[i].dstArrayElement ||
            w[i].descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || !w[i].pBufferInfo) return 0;
        have |= 1u << j;
        at[j] = i;
    }
    if (have != need || pthread_mutex_trylock(&g_pl)) return 0;
    if (pthread_rwlock_tryrdlock(&g_rw)) { pthread_mutex_unlock(&g_pl); return 0; }
    stride_header h = {0};
    int ok = 1;
    for (uint32_t j = 5; j <= 11 && ok; ++j) {
        if (j == 8) continue;
        uint32_t i = at[j];
        const VkDescriptorBufferInfo *b = w[i].pBufferInfo;
        if (j != 5 && !b->buffer && !ad[i]) continue; // explicit null descriptor
        ok = stride_interval(&h, j == 5, ad[i], b);
    }
    pthread_rwlock_unlock(&g_rw);
    pthread_mutex_unlock(&g_pl);
    return ok;
}
int vka_stride_safe_9afa(const VkWriteDescriptorSet *w, const uint64_t *ad, uint32_t n) {
    // Exact 9afa34b0c2072bfb signature. 5 = header (count +0, atomics +4/+36),
    // 6 and 7 = every writable SSBO. 8 and the CBUFs (0..4) have zero writes.
    const uint32_t need = 0xe0u;
    uint32_t have = 0, at[8] = {0};
    if (n != 9) return 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t j = w[i].dstBinding;
        if (j >= 8 || !(need & (1u << j))) continue;
        if ((have & (1u << j)) || w[i].descriptorCount != 1 || w[i].dstArrayElement ||
            w[i].descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER || !w[i].pBufferInfo) return 0;
        have |= 1u << j;
        at[j] = i;
    }
    if (have != need || pthread_mutex_trylock(&g_pl)) return 0;
    if (pthread_rwlock_tryrdlock(&g_rw)) { pthread_mutex_unlock(&g_pl); return 0; }
    stride_header h = {0};
    int ok = 1;
    for (uint32_t j = 5; j <= 7 && ok; ++j) {
        uint32_t i = at[j];
        const VkDescriptorBufferInfo *b = w[i].pBufferInfo;
        if (j != 5 && !b->buffer && !ad[i]) continue; // explicit null descriptor
        ok = stride_interval(&h, j == 5, ad[i], b);
    }
    pthread_rwlock_unlock(&g_rw);
    pthread_mutex_unlock(&g_pl);
    return ok;
}
