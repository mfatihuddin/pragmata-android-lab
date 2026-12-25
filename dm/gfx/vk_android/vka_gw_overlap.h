#ifndef VKA_GW_OVERLAP_H
#define VKA_GW_OVERLAP_H

#include <stdint.h>
#include <stdlib.h>

// The sorted image array belongs to vka_tex_prepare under g_tmu. Addresses and storage lengths are immutable
// while an image belongs to it. Cache only interval bounds, and leave ownership and upload eligibility to the caller.
enum { VKGO_BLOCK = 32 };
typedef struct { uint64_t end, prefix_end; } vkgo_block;
typedef struct {
    vkgo_block *blocks;
    size_t cap;
    int count;
    uint64_t generation;
} vkgo_index;

static int vkgo_build(vkgo_index *index, int count, uint64_t generation,
                      int (*read_end)(const void *, int, uint64_t *), const void *images) {
    if (count <= 0) return 0;
    if (index->count == count && index->generation == generation) return 1;
    index->count = 0;
    size_t blocks = 1 + (size_t)(count - 1) / VKGO_BLOCK;
    if (blocks > index->cap) {
        vkgo_block *new_blocks = realloc(index->blocks, blocks * sizeof(*new_blocks));
        if (!new_blocks) return 0;
        index->blocks = new_blocks;
        index->cap = blocks;
    }

    uint64_t prefix_end = 0;
    for (int first = 0; first < count; ) {
        int last = count - first > VKGO_BLOCK ? first + VKGO_BLOCK : count;
        uint64_t max_end = 0;
        for (int i = first; i < last; i++) {
            uint64_t end;
            if (!read_end(images, i, &end)) return 0;
            if (end > max_end) max_end = end;
        }
        if (max_end > prefix_end) prefix_end = max_end;
        index->blocks[first / VKGO_BLOCK] = (vkgo_block){max_end, prefix_end};
        first = last;
    }
    index->count = count;
    index->generation = generation;
    return 1;
}

// Start at the last image whose start is before the write's end. Continue backwards in the original
// order, skipping blocks that cannot overlap the write. A partial block may yield extra candidates.
static int vkgo_prev(const vkgo_index *index, int last, uint64_t write_start) {
    while (last >= 0) {
        int block = last / VKGO_BLOCK;
        const vkgo_block *b = &index->blocks[block];
        if (b->prefix_end <= write_start) return -1;
        if (b->end > write_start) return last;
        last = block * VKGO_BLOCK - 1;
    }
    return -1;
}

#endif
