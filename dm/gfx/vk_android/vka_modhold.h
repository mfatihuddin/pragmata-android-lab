// Pins cover the driver call, including background builds, under the shader lock.
#ifndef VKA_MODHOLD_H
#define VKA_MODHOLD_H
#include <assert.h>

static inline void vka_mh_pin(unsigned *pins) { ++*pins; }
static inline int vka_mh_unpin(unsigned *pins) {
    assert(*pins);
    return --*pins == 0;
}
#endif
