// ASTRA MATERIAL. Exact FIELDS outputs only. No changes to PFB, derivatives,
// alpha coverage, or the ABI. The offline proof in material.py checks that
// each diamond initializes its private words to bitwise +0, contains only
// guarded read-only loads and scalar address operations, and selects the
// same +0 on an invalid span. For positive unsigned K:
//     size >= K ? (valid ? word : 0) : 0
//   = (valid ? size : 0) >= K ? word : 0.
// In particular the new test cannot enable any formerly disabled load.
#ifndef VKA_ASTRA_MATERIAL_H
#define VKA_ASTRA_MATERIAL_H
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef struct {
    uint32_t at, boolean, cond, type, size, threshold, valid, zero, selects[4];
} astra_mat_guard;
typedef struct {
    uint64_t key;
    uint32_t words, first, count;
    uint8_t before[32], after[32];
} astra_mat_plan;
#include "vka_astra_material.inc"

static inline int astra_material(uint64_t key, uint32_t **module, size_t *bytes) {
    if (!module || !*module || !bytes || *bytes < 20) return 0;
    const uint32_t *in = *module;
    for (size_t j=0; j<sizeof astra_mat_plans/sizeof *astra_mat_plans; ++j) {
        const astra_mat_plan *r=&astra_mat_plans[j];
        if (r->key!=key || *bytes!=(size_t)r->words*4) continue;
        uint8_t digest[32];
        plat_sha256(in,*bytes,digest);
        if (memcmp(digest,r->before,32)) return 0;
        size_t n=sizeof astra_mat_guards/sizeof *astra_mat_guards;
        if (!r->count || r->first>n || r->count>n-r->first ||
            r->count>0x1fffffu || in[3]>0x3fffffu-2u*r->count ||
            (SIZE_MAX/4-r->words)/11<r->count) return 0;
        size_t total=r->words+11u*r->count;
        uint32_t *out=malloc(total*4);
        if (!out) return 0;
        uint32_t next=in[3];
        size_t cursor=0, added=0;
        for (size_t i=0; i<r->count; ++i) {
            const astra_mat_guard *g=&astra_mat_guards[r->first+i];
            size_t at=g->at;
            if (at<cursor || at<5 || at+7>r->words || in[at]!=(3u<<16|247) ||
                in[at+3]!=(4u<<16|250) || in[at+4]!=g->cond) goto bad;
            memcpy(out+cursor+added,in+cursor,(at-cursor)*4);
            uint32_t pred=next++, size=next++;
            uint32_t test[]={6u<<16|169,g->type,size,g->valid,g->size,g->zero,
                             5u<<16|174,g->boolean,pred,size,g->threshold};
            memcpy(out+at+added,test,sizeof test);
            added+=11;
            memcpy(out+at+added,in+at,7*4);
            out[at+added+4]=pred;
            cursor=at+7;
            for (unsigned k=0;k<4 && g->selects[k];++k) {
                size_t s=g->selects[k];
                if (s<cursor || s+6>r->words || in[s]!=(6u<<16|169) ||
                    in[s+1]!=g->type || in[s+3]!=g->valid || in[s+5]!=g->zero) goto bad;
                memcpy(out+cursor+added,in+cursor,(s-cursor)*4);
                // Preserve the result ID. Two OpNop keep source offsets stable.
                uint32_t copy[]={4u<<16|83,g->type,in[s+2],in[s+4],1u<<16,1u<<16};
                memcpy(out+s+added,copy,sizeof copy);
                cursor=s+6;
            }
        }
        memcpy(out+cursor+added,in+cursor,(r->words-cursor)*4);
        out[3]=next;
        plat_sha256(out,total*4,digest);
        if (memcmp(digest,r->after,32)) goto bad;
        free(*module); *module=out; *bytes=total*4;
        return (int)r->count;
bad:
        free(out);
        return 0;
    }
    return 0;
}
#endif
