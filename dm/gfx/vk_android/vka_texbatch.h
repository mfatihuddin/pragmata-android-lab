#pragma once
#include <stdint.h>

// Input is one prepare batch: one image info per write, in one contiguous array.
// Merge forward adjacent slots only. Overwrites retain their original order.
static inline uint32_t vktb_descriptor_runs(VkWriteDescriptorSet *writes, uint32_t count) {
    uint32_t out = 0;
    for (uint32_t i = 0; i < count; i++) {
        VkWriteDescriptorSet *next = &writes[i];
        VkWriteDescriptorSet *last = out ? &writes[out - 1] : NULL;
        if (last && last->dstSet == next->dstSet && last->dstBinding == next->dstBinding &&
            last->descriptorType == next->descriptorType &&
            (uint64_t)last->dstArrayElement + last->descriptorCount == next->dstArrayElement &&
            last->pImageInfo + last->descriptorCount == next->pImageInfo) {
            last->descriptorCount += next->descriptorCount;
        } else {
            writes[out++] = *next;
        }
    }
    return out;
}

static inline int vktb_small_dirty(uint64_t size, uint64_t lo, uint64_t hi) {
    return size >= (128u << 10) && lo < hi && hi <= size && hi - lo <= size / 2;
}
