// A render pass's renderArea bound to viewport 0 intersected with the scissor (dm/gfx/vk_android/vka_rp_area.h, DM_VK_RP_AREA=2): the reach's clamping, flipped and
// negative viewports, NaN and infinities, empty reaches, the three-quarter rule, and which later draws fit the narrowed area
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include "../../gfx/vk_android/vka_rp_area.h"

static int fails;
#define CHECK(c, what) do { if (!(c)) { fails++; printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, what); } } while (0)

static vka_rpa_draw vp(float x, float y, float w, float h) {   // a viewport, the scissor left open as the games leave it
    vka_rpa_draw d = {1, {x, y, w, h}, 1, {0, 0, INT_MAX, INT_MAX}};
    return d;
}
static vka_rpa_draw sc(int32_t x, int32_t y, int32_t w, int32_t h) {   // a scissor alone (no viewport, or fragments that can spill past it)
    vka_rpa_draw d = {0, {0, 0, 0, 0}, 1, {x, y, w, h}};
    return d;
}
static int cut_is(vka_rpa_draw d, uint32_t fw, uint32_t fh, int want, uint32_t ww, uint32_t wh) {
    uint32_t aw = 7, ah = 7;
    int c = vka_rpa_cut(&d, fw, fh, &aw, &ah);
    return c == want && (!c || (aw == ww && ah == wh));
}

int main(void) {
    // ELDEN RING's dynamic resolution: 1152x648 inside 1920x1080, whichever way the viewport is flipped
    CHECK(cut_is(vp(0, 0, 1152, 648), 1920, 1080, 1, 1152, 648), "upper-left viewport");
    CHECK(cut_is(vp(0, 648, 1152, -648), 1920, 1080, 1, 1152, 648), "flipped viewport");
    CHECK(cut_is(vp(1152, 648, -1152, -648), 1920, 1080, 1, 1152, 648), "negative width and height");
    CHECK(cut_is(vp(0.5f, 0.5f, 1151.0f, 647.0f), 1920, 1080, 1, 1152, 648), "fractions: the covering pixels");
    CHECK(cut_is(vp(-100, -100, 1252, 748), 1920, 1080, 1, 1152, 648), "a viewport past the origin is clamped");
    // The scissor narrows a full viewport; a viewport with no scissor narrows alone
    { vka_rpa_draw d = vp(0, 0, 1920, 1080); d.sc[2] = 960; d.sc[3] = 540; CHECK(cut_is(d, 1920, 1080, 1, 960, 540), "a full viewport inside a small scissor"); }
    { vka_rpa_draw d = vp(0, 0, 1152, 648); d.has_sc = 0; CHECK(cut_is(d, 1920, 1080, 1, 1152, 648), "no scissor"); }
    // Shadow atlas tiles: the area keeps its origin, so it reaches the tile's far corner
    CHECK(cut_is(vp(2048, 0, 1024, 1024), 4096, 4096, 1, 3072, 1024), "a tile right of the origin");
    CHECK(cut_is(vp(2048, 2048, 2048, 2048), 4096, 4096, 0, 0, 0), "the far tile: the whole target");
    // Three quarters of the target at most
    CHECK(cut_is(vp(0, 0, 4096, 3072), 4096, 4096, 1, 4096, 3072), "exactly three quarters");
    CHECK(cut_is(vp(0, 0, 4096, 3073), 4096, 4096, 0, 0, 0), "just over three quarters");
    CHECK(cut_is(vp(0, 0, 1920, 1080), 1920, 1080, 0, 0, 0), "a full-target viewport");
    // Nothing bounds the draw, or it reaches nothing: the whole target
    CHECK(cut_is(sc(0, 0, INT_MAX, INT_MAX), 1920, 1080, 0, 0, 0), "an open scissor alone (points, lines, mesh, GS / TES)");
    CHECK(cut_is(sc(0, 0, 1152, 648), 1920, 1080, 1, 1152, 648), "a tight scissor still bounds them");
    { vka_rpa_draw d = sc(0, 0, 0, 0); d.has_sc = 0; CHECK(cut_is(d, 1920, 1080, 0, 0, 0), "no viewport, no scissor"); }
    CHECK(cut_is(sc(10, 10, 0, 100), 1920, 1080, 0, 0, 0), "an empty scissor");
    CHECK(cut_is(sc(10, 10, -50, 100), 1920, 1080, 0, 0, 0), "a negative scissor width");
    { vka_rpa_draw d = vp(0, 0, 1152, 648); d.sc[0] = 1500; d.sc[2] = 100; d.sc[3] = 100; CHECK(cut_is(d, 1920, 1080, 0, 0, 0), "viewport and scissor apart"); }
    CHECK(cut_is(sc(INT_MAX, INT_MAX, INT_MAX, INT_MAX), 1920, 1080, 0, 0, 0), "a scissor past the target (no int overflow)");
    CHECK(cut_is(sc(INT_MIN, INT_MIN, INT_MAX, INT_MAX), 1920, 1080, 0, 0, 0), "a scissor ending at -1");
    // Zero width or height is 1 as the draw sets it
    CHECK(cut_is(vp(10, 20, 0, 0), 1920, 1080, 1, 11, 21), "a zero-size viewport covers one pixel");
    // NaN and infinities: a NaN far edge reaches nothing, an infinite one the target's edge, huge finite floats clamp before becoming integers
    CHECK(cut_is(vp(NAN, 0, 1152, 648), 1920, 1080, 0, 0, 0), "NaN x");
    CHECK(cut_is(vp(0, 0, 1152, NAN), 1920, 1080, 0, 0, 0), "NaN height");
    CHECK(cut_is(vp(0, 0, INFINITY, 648), 1920, 1080, 1, 1920, 648), "infinite width: the target's width");
    CHECK(cut_is(vp(-INFINITY, 0, INFINITY, 648), 1920, 1080, 0, 0, 0), "-inf + inf is NaN: nothing");
    CHECK(cut_is(vp(-1e30f, -1e30f, 2e30f, 2e30f), 1920, 1080, 0, 0, 0), "a huge viewport: the whole target");
    { vka_rpa_draw d = vp(0, 0, 1e30f, 1e30f); d.sc[2] = 1152; d.sc[3] = 648; CHECK(cut_is(d, 1920, 1080, 1, 1152, 648), "a huge viewport inside a scissor"); }

    // Which later draws fit a 1152x648 area of a 1920x1080 target
    { const uint32_t W = 1920, H = 1080, AW = 1152, AH = 648;
      vka_rpa_draw d = vp(100, 100, 500, 300); CHECK(vka_rpa_fits(&d, W, H, AW, AH), "inside");
      d = vp(0, 648, 1152, -648); CHECK(vka_rpa_fits(&d, W, H, AW, AH), "the same viewport, flipped");
      d = vp(0, 0, 1153, 648); CHECK(!vka_rpa_fits(&d, W, H, AW, AH), "a pixel past the right");
      d = vp(0, 0, 1152, 649); CHECK(!vka_rpa_fits(&d, W, H, AW, AH), "a pixel past the bottom");
      d = vp(0, 0, 1152.0001f, 648); CHECK(!vka_rpa_fits(&d, W, H, AW, AH), "a fraction past the edge reaches the next pixel");
      d = vp(1152, 0, 0, 648); CHECK(!vka_rpa_fits(&d, W, H, AW, AH), "a zero-width viewport at the edge reaches the next pixel");
      d = vp(0, 0, 1920, 1080); CHECK(!vka_rpa_fits(&d, W, H, AW, AH), "a full-target draw");
      d = vp(0, 0, 1920, 1080); d.sc[2] = 1152; d.sc[3] = 648; CHECK(vka_rpa_fits(&d, W, H, AW, AH), "a full viewport inside a scissor");
      d = sc(0, 0, 1000, 600); CHECK(vka_rpa_fits(&d, W, H, AW, AH), "a scissor alone inside");
      d = sc(0, 0, INT_MAX, INT_MAX); CHECK(!vka_rpa_fits(&d, W, H, AW, AH), "an open scissor alone");
      d = vp(0, 0, 1152, 648); d.sc[0] = 1500; d.sc[2] = 100; d.sc[3] = 100; CHECK(!vka_rpa_fits(&d, W, H, AW, AH), "reaching nothing: the pass ends, so the scissor is not clamped empty");
      d = sc(10, 10, 0, 100); CHECK(!vka_rpa_fits(&d, W, H, AW, AH), "an empty scissor");
      d = vp(NAN, 0, 100, 100); CHECK(!vka_rpa_fits(&d, W, H, AW, AH), "NaN");
      d = vp(0, 0, 1e30f, 100); CHECK(!vka_rpa_fits(&d, W, H, AW, AH), "a viewport running past the target"); }

    if (!fails) printf("t_android_rp_area: ok\n");
    return fails != 0;
}
