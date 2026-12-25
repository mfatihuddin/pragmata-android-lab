// Temporary inverse lookup from a prune snapshot's live indices to texture IDs.
#ifndef VKA_PRUNE_IDS_H
#define VKA_PRUNE_IDS_H
#include <stdlib.h>
#include <string.h>

enum { VKPI_MAX_ENTRIES = 65536 };
typedef struct { int *head, *next; int capacity; } vkpi_index;
typedef int (*vkpi_image_at)(void *, int);

static inline int vkpi_build(vkpi_index *index, int images, int slots, vkpi_image_at image_at, void *ctx) {
    if (images <= 0 || slots <= 1 || images > VKPI_MAX_ENTRIES - slots) return 0;
    int need = images + slots;
    if (index->capacity < need) {
        // Round up to avoid repeated allocation when the live image count increases.
        int capacity = 1024;
        while (capacity < need) capacity *= 2;
        int *memory = realloc(index->head, (size_t)capacity * sizeof *memory);
        if (!memory) return 0;
        index->head = memory;
        index->capacity = capacity;
    }
    index->next = index->head + images;
    memset(index->head, 0, (size_t)images * sizeof *index->head);
    for (int id = slots - 1; id > 0; id--) {
        int i = image_at(ctx, id);
        if (i < 0 || i >= images) continue;
        index->next[id] = index->head[i];
        index->head[i] = id;
    }
    return 1;
}
#endif
