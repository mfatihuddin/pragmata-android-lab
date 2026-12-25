// Color channel mask helpers for NVN -> Vulkan color clears (full-format vs masked pipeline vs no-op) and clear-rect clamping.
#ifndef VKA_COLORMASK_H
#define VKA_COLORMASK_H
#include <stdint.h>
#include <vulkan/vulkan_core.h>

enum { VKA_CCLR_NONE = 0, VKA_CCLR_FULL = 1, VKA_CCLR_MASKED = 2 };

// Logical RGBA channels present in a Vulkan color format (matches VkColorComponentFlagBits: R=1, G=2, B=4, A=8).
static inline uint32_t vka_colormask_of(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT:
    case VK_FORMAT_BC4_UNORM_BLOCK: case VK_FORMAT_BC4_SNORM_BLOCK:
        return VK_COLOR_COMPONENT_R_BIT;
    case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_BC5_UNORM_BLOCK: case VK_FORMAT_BC5_SNORM_BLOCK:
        return VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT;
    case VK_FORMAT_R32G32B32_SFLOAT: case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32_SINT:
    case VK_FORMAT_B5G6R5_UNORM_PACK16: case VK_FORMAT_R5G6B5_UNORM_PACK16:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK: case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
    case VK_FORMAT_BC6H_SFLOAT_BLOCK: case VK_FORMAT_BC6H_UFLOAT_BLOCK:
        return VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
    default:
        return VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }
}

static inline int vka_colorclear_mode(uint32_t req_mask, VkFormat f, uint32_t *eff_out) {
    uint32_t fmask = vka_colormask_of(f), eff = req_mask & fmask;
    if (eff_out) *eff_out = eff;
    if (!eff) return VKA_CCLR_NONE;
    return eff == fmask ? VKA_CCLR_FULL : VKA_CCLR_MASKED;
}

static inline int vka_clear_zero_mask(const uint32_t u[4], uint32_t eff_mask) {
    uint32_t m = ((eff_mask & 1u) ? u[0] : 0u) | ((eff_mask & 2u) ? u[1] : 0u) |
                 ((eff_mask & 4u) ? u[2] : 0u) | ((eff_mask & 8u) ? u[3] : 0u);
    return !m;
}

// Clamp [x0, x0+cw) x [y0, y0+ch) against [0, w) x [0, h). Returns 1 if non-empty, 0 if clipped away.
static inline int vka_clamp_clear_rect(int32_t x0, int32_t y0, int32_t cw, int32_t ch, uint32_t w, uint32_t h,
                                       int32_t *rx, int32_t *ry, uint32_t *rw, uint32_t *rh) {
    if (cw <= 0 || ch <= 0 || !w || !h) return 0;
    int64_t sx0 = x0 > 0 ? x0 : 0, sy0 = y0 > 0 ? y0 : 0;
    int64_t sx1 = (int64_t)x0 + cw, sy1 = (int64_t)y0 + ch;
    if (sx1 > (int64_t)w) sx1 = (int64_t)w;
    if (sy1 > (int64_t)h) sy1 = (int64_t)h;
    if (sx1 <= sx0 || sy1 <= sy0) return 0;
    *rx = (int32_t)sx0; *ry = (int32_t)sy0;
    *rw = (uint32_t)(sx1 - sx0); *rh = (uint32_t)(sy1 - sy0);
    return 1;
}
#endif
