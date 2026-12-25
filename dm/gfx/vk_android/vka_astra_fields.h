// Reorder existing, fully verified SPIR-V spans, without synthesizing a
// pointer, load, or shader constant. Only the post-PAC/post-MAT_DEFER base
// fragment modules in the offline proof are eligible. Their material size is
// a multiple of 16 even on uint32 wrap. Thus "size >= k" is identical for
// all thresholds in (16*j,16*j+16]. Reads under that same condition can
// share a block, allowing the driver to vectorize adjacent fields. Preserve
// the original span lookup, validity mask, alignment and all sparse holes.
#ifndef VKA_ASTRA_FIELDS_H
#define VKA_ASTRA_FIELDS_H
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef struct { uint32_t first, count; } astra_field_span;
typedef struct {
    uint64_t key;
    uint32_t words, removed, first, count;
    uint8_t before[32], after[32];
} astra_field_recipe;
#include "vka_astra_fields.inc"

static inline int astra_fields(uint64_t key, uint32_t **module, size_t *bytes) {
    if (!module || !*module || !bytes) return 0;
    for (size_t j=0; j<sizeof astra_fields_table/sizeof *astra_fields_table; j++) {
        const astra_field_recipe *r=&astra_fields_table[j];
        if (r->key!=key || *bytes!=(size_t)r->words*4) continue;
        uint8_t digest[32];
        plat_sha256(*module,*bytes,digest);
        if (memcmp(digest,r->before,32)) return 0;
        size_t n=sizeof astra_field_spans/sizeof *astra_field_spans;
        if (r->first>n || r->count>n-r->first || r->removed>r->words/13) return 0;
        size_t used=0, total=r->words-13*r->removed;
        uint32_t *out=malloc(total*4);
        if (!out) return 0;
        for (size_t k=0; k<r->count; k++) {
            astra_field_span s=astra_field_spans[r->first+k];
            if (s.first>r->words || s.count>r->words-s.first || s.count>total-used) {
                free(out); return 0;
            }
            memcpy(out+used,*module+s.first,(size_t)s.count*4);
            used+=s.count;
        }
        if (used!=total) { free(out); return 0; }
        plat_sha256(out,total*4,digest);
        if (memcmp(digest,r->after,32)) { free(out); return 0; }
        free(*module); *module=out; *bytes=total*4;
        return (int)r->removed;
    }
    return 0;
}
#endif
