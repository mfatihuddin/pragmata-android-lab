// Live shader modules by handle, for the graphics pipeline library keys (vka_pso.c). The caller holds the map's lock.
#ifndef VKA_MODMAP_H
#define VKA_MODMAP_H
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct { uint8_t digest[32]; uint64_t legacy_handle; } vka_mod_id;
typedef struct { uint64_t handle; vka_mod_id id; size_t refs; int conflicted; } vka_modent;
typedef struct { vka_modent *e; size_t cap, n; } vka_modmap;

static inline size_t vka_modmap_slot(const vka_modmap *m, uint64_t handle) {
    size_t mask = m->cap - 1;
    size_t i = (size_t)((handle * 0x9E3779B97F4A7C15ull) >> 24) & mask;
    while (m->e[i].handle && m->e[i].handle != handle) i = (i + 1) & mask;
    return i;
}
static inline int vka_modmap_get(const vka_modmap *m, uint64_t handle, vka_mod_id *id) {
    if (!m->cap || !handle) return 0;
    const vka_modent *e = &m->e[vka_modmap_slot(m, handle)];
    if (!e->handle || e->conflicted) return 0;
    *id = e->id;
    return 1;
}
static inline int vka_modmap_add(vka_modmap *m, uint64_t handle, vka_mod_id id) {
    if (!handle) return 0;
    size_t i = m->cap ? vka_modmap_slot(m, handle) : 0;
    if (m->cap && m->e[i].handle) {
        vka_modent *e = &m->e[i];
        e->refs++;
        if (memcmp(&e->id, &id, sizeof id)) e->conflicted = 1;
        return !e->conflicted;
    }
    if (m->cap > SIZE_MAX / sizeof(vka_modent) / 2) return 0;
    if (m->n == m->cap / 2) {
        vka_modmap next = {.cap = m->cap ? m->cap * 2 : 256, .n = m->n};
        next.e = calloc(next.cap, sizeof *next.e);
        if (!next.e) return 0;
        for (size_t j = 0; j < m->cap; j++) if (m->e[j].handle) next.e[vka_modmap_slot(&next, m->e[j].handle)] = m->e[j];
        free(m->e); *m = next;
        i = vka_modmap_slot(m, handle);
    }
    m->e[i] = (vka_modent){.handle = handle, .id = id, .refs = 1}; m->n++;
    return 1;
}
static inline void vka_modmap_del(vka_modmap *m, uint64_t handle) {
    if (!m->cap || !handle) return;
    size_t i = vka_modmap_slot(m, handle), mask = m->cap - 1;
    if (!m->e[i].handle || --m->e[i].refs) return;
    m->e[i] = (vka_modent){0}; m->n--;
    // Reinsert the rest of the probe chain so lookups still reach entries past the hole.
    for (i = (i + 1) & mask; m->e[i].handle; i = (i + 1) & mask) {
        vka_modent e = m->e[i]; m->e[i] = (vka_modent){0};
        m->e[vka_modmap_slot(m, e.handle)] = e;
    }
}
#endif
