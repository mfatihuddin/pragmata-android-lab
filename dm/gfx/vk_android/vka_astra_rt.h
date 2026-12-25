// SPDX-License-Identifier: GPL-3.0-or-later
// Adapted from BananaNative #970. A recorded texture is a snapshot, not a stable pointer.
// Keep only numbers and view values. Never follow a pointer from an earlier command list.
#pragma once
static int view_same(const view_t *a, const view_t *b) {
    return a->set_levels == b->set_levels && a->set_layers == b->set_layers && a->set_format == b->set_format && (!a->set_levels || (a->base_level == b->base_level && a->nlevels == b->nlevels)) &&
           (!a->set_layers || (a->min_layer == b->min_layer && a->nlayers == b->nlayers)) && (!a->set_format || a->format == b->format);
}
static int rt_snapshot_same(const p_set_rt *a, int ha, const p_set_rt *b, int hb) {
    if (!ha || !hb) return !ha && !hb;
    if (a->n != b->n || a->depth != b->depth || !!a->has_dview != !!b->has_dview || (a->has_dview && !view_same(&a->dview, &b->dview))) return 0;
    for (int i = 0; i < a->n && i < 8; i++) {
        if (a->color[i] != b->color[i] || !!a->has_cview[i] != !!b->has_cview[i]) return 0;
        if (a->color[i] && a->has_cview[i] && !view_same(&a->cview[i], &b->cview[i])) return 0;
    }
    return 1;
}

typedef struct { uint64_t id; uintptr_t token; view_t view; int has; } astra_att;
typedef struct { int n, present; astra_att depth, colors[8]; } astra_rt;

static inline astra_att astra_save_att(const tex_t *t, const view_t *v, int has, int serial) {
    astra_att a = {0};
    a.token = (uintptr_t)t;
    a.has = !!has;
    if (has) a.view = *v;
    if (serial && t && t->magic == MAGIC('T','E','X',0)) a.id = t->serial;
    return a;
}
static inline void astra_save_rt(astra_rt *k, const p_set_rt *rt, int present, int serial) {
    k->present = present;
    if (!present) return;
    k->n = rt->n;
    k->depth = astra_save_att(rt->depth, &rt->dview, rt->has_dview, serial);
    for (int i=0; i<k->n && i<8; ++i)
        k->colors[i] = astra_save_att(rt->color[i], &rt->cview[i], rt->has_cview[i], serial);
}
static inline int astra_att_equal(const astra_att *a, const tex_t *t, const view_t *v, int has, int serial, int depth) {
    if (a->has != !!has) return 0;
    if (!serial) return a->token == (uintptr_t)t && (!has || (!depth && !t) || view_same(&a->view, v));
    if (!t || !a->token) return !t && !a->token;
    if (!a->id || t->magic != MAGIC('T','E','X',0) || t->serial != a->id) return 0;
    if (!has) return 1;
    const view_t *b = &a->view;
    return view_same(b, v) && b->set_target == v->set_target && (!v->set_target || b->target == v->target)
        && b->set_swizzle == v->set_swizzle && (!v->set_swizzle || !memcmp(b->swz, v->swz, 4))
        && b->set_dsmode == v->set_dsmode && (!v->set_dsmode || b->dsmode == v->dsmode);
}
static inline int astra_matches(const p_set_rt *rt, int present, const astra_rt *k, int serial) {
    if (!present || !k->present) return !present && !k->present;
    if (!rt || rt->n!=k->n || rt->n<0 || rt->n>8 ||
        !astra_att_equal(&k->depth,rt->depth,&rt->dview,rt->has_dview,serial,1)) return 0;
    for (int i=0;i<k->n;++i)
        if (!astra_att_equal(&k->colors[i],rt->color[i],&rt->cview[i],rt->has_cview[i],serial,0)) return 0;
    return 1;
}
static inline int astra_new_snapshot(const p_set_rt *rt,const astra_rt *k) {
    if (k->depth.token != (uintptr_t)rt->depth) return 1;
    for(int i=0;i<k->n && i<8;++i) if(k->colors[i].token != (uintptr_t)rt->color[i]) return 1;
    return 0;
}
