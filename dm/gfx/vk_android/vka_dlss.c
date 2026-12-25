// NVN2's DLSS (OP_DLSS) on Vulkan: the network has no Vulkan counterpart, so the replay writes the evaluation's output texture with an upscaler of its own
// (vka_exec.c dlss_eval picks it, DM_VK_DLSS, live):
//   2 = FSR 1: the input colour tonemapped (c / (1 + max(c)), the colour is the scene's linear HDR) into a render-size work image, AMD's EASU to the output size,
//       AMD's RCAS, the tonemap undone. EASU's sampling position follows the frame's sub-pixel jitter (nvnDlssParametersSetJitterOffset; DM_VK_DLSS_UNJITTER,
//       default 1), so a still edge lands on the same output pixels every frame instead of crawling.
//   3 = Snapdragon GSR2 3-pass (the default; BSD-3-Clause shaders in gsr2/, LICENSE there): convert, activate (depth clip, luma history), upscale (history
//       accumulation: the temporal anti-aliasing DLSS did), then RCAS and the tonemap undone. DM_VK_GSR2_CLARITY 0..4 (default 2) picks the row c0..c4 of G_TUNES (c2 is m2),
//       from more history (steadier) to less ghosting; DM_VK_GSR2_TUNE (0..7, or 8..9 with quality fixes) forces a row; DM_VK_GSR2_QUALITY (0..3, default 0) enables temporal integration and detail fixes (1 selects q1, 3 selects CAND43 q0);
//       DM_VK_GSR2_VREJ / _VLO / _VK / _SFCAP / _MVNEAR / _BOXMOTW / _BSMOV override fields.
// The colour is read through the input texture's own view format (sfmt; vka_exec.c dlss_eval takes it from the texture, as an image may be shared by a texture and
// its sRGB twin), so an sRGB input arrives linear; RCAS sRGB-encodes for an sRGB output (enc), which the replay stores as its UNORM twin.
// Both end in a 1:1 blit of an RGBA16F work image into the output texture, whose alpha RCAS takes from the input colour (bilinear, where the output pixel lies in the
// input rectangle): NVN2's DLSS keeps the colour's alpha and games composite by it; the upscalers themselves keep colour only.
// DM_VK_DLSS_SHARP (0..100, default 15) is RCAS's strength; DM_VK_DLSS_JX / _JY and
// DM_VK_GSR2_MV are the jitter's and the motion vectors' signs. Every switch is read at every evaluation; DM_VK_GPUPROF lists the passes.
// 0 = not done (no push descriptors, a pipeline or work image failed, no depth or motion for GSR2, the output format cannot be blitted): the caller's bilinear blit
#if defined(__ANDROID__)
#include <stddef.h>
#include "vka.h"
#include "vka_dlss_fsr.h"
#include "vka_dlss_area.h"
#include "vka_dlss_rcas.h"
#include "gsr2/vka_gsr2_spv.h"
#include "gsr2/vka_gsr2_v5.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { P_PREP, P_EASU, P_RCAS, P_GCONV, P_GACT, P_GUP, P_COPY, P_COPY_DIRECT, P_GN_PREP, P_GN_UP, P_GN_UP_F16, P_COPY_AREA, P_PHASE, P_GRID, P_GRID_F16, P_COPY_RCAS, P_GRID_LDS, P_GRID_LDS_F16, NPIPE };
typedef struct { VkImage img; VkDeviceMemory mem; VkImageView view; uint32_t w, h; } wimg;
// GSR2's tunes: motion -> current weight, motion -> box shrink, history weight scale, 3-pass box tolerance, the motion ramp (lo, hi; hi <= lo = off), history
// weight scale on the ramp (-1 = hscale), anti-flicker fade and box shrink on the ramp, Catmull-Rom history (1 everywhere, 2 along the ramp), the cap of the
// still-pixel box size (upstream 20), velocity rejection (strength, threshold and slope in pixels of a 640x360 grid), the motion of the output pixel's render
// texel (1) in place of the bilinear one (0)
typedef struct { const char *name; float motw, boxmotw, hscale, boxtol3, mlo, mhi, hsmov, afmot, bsmov, hcr, sfcap, vrej, vlo, vk, mvnear; } g_tune;
static const g_tune G_TUNES[] = {
    {"m1", 0.05f, 0.12f, 1.25f, 0.03f, 2.0f, 8.0f, -1, 0, 0,     2, 20, 0,    0,     0,     0},
    {"r3", 0.03f, 0.02f, 1.25f, 0.03f, 0,    0,    -1, 0, 0,     0, 20, 0,    0,     0,     0},   // dev A/B only
    {"up", 0.05f, 0.05f, 1.0f,  0.05f, 0,    0,    -1, 0, 0,     0, 20, 0,    0,     0,     0},
    {"c0", 0.05f, 0.15f, 1.25f, 0.03f, 2.0f, 8.0f, -1, 0, 0.5f,  2, 12, 0,    0,     0,     1},   // the clarity steps, DM_VK_GSR2_CLARITY 0..4
    {"c1", 0.05f, 0.20f, 1.25f, 0.03f, 2.0f, 8.0f, -1, 0, 0.75f, 2, 8,  0.25f, 0.5f, 1,     1},
    {"m2", 0.05f, 0.30f, 1.25f, 0.03f, 2.0f, 8.0f, -1, 0, 1,     2, 4,  0.5f, 0.5f,  1,     1},   // c2, the default
    {"c3", 0.05f, 0.50f, 1.25f, 0.03f, 2.0f, 8.0f, -1, 0, 1,     2, 2,  0.9f, 0.5f,  1,     1},
    {"c4", 0.05f, 0.50f, 1.25f, 0.03f, 2.0f, 8.0f, -1, 0, 1,     2, 2,  1.0f, 0.75f, 0.75f, 1},
    {"q0", 0.05f, 0.08f, 1.25f, 0.00f, 1.0f, 4.0f, -1,    0, 0.25f, 2, 16, 0.35f, 1.0f, 0.75f, 0},   // CAND43 stability profile (DM_VK_GSR2_QUALITY=3 or TUNE=8)
    {"q1", 0.05f, 0.14f, 0.85f, 0.00f, 1.0f, 4.0f, 0.65f, 0, 0.35f, 2, 10, 0.35f, 1.0f, 0.75f, 0},   // CAND44 responsive sharp-detail profile (DM_VK_GSR2_QUALITY=1 or TUNE=9)
};
enum { G_NT = sizeof G_TUNES / sizeof G_TUNES[0], G_CLARITY0 = 3, G_QTUNE0 = 8, G_QTUNE1 = 9 };
enum { G_Q_DILATE_MV = 1u, G_Q_CURR_DEPTH = 2u, G_Q_LUMA_NEAR = 4u, G_Q_LANCZOS_HDR = 8u, G_Q_OOB_REJECT = 16u, G_Q_SILH_MV = 32u, G_Q_SHARP_UP = 64u,
       G_Q_CAND43 = 31u, G_Q_ALL = 127u, G_Q_HDR_HISTORY = 128u, G_Q_HCR_EDGES = 256u,
       G_Q_CLEAN_HDR = 512u, G_Q_FUSED = 1024u, G_Q_FUSED_SRGB = 2048u, G_N_NO_ALPHA = 4096u };
static float ovr(float v, float o) { return isnan(o) ? v : o; }
static struct {
    int state; VkDescriptorSetLayout dsl; VkPipelineLayout lay; VkPipeline p[NPIPE]; VkSampler ns, ls; int blit_ok; VkFormat blit_fmt;
    int packed_store, lnext, phase, grid, lds, lost; unsigned tried; float prev_jitter[2];
    wimg t, e, r, ycc, mda[2], mdc, luma[2], h[2];   // FSR 1: t (render size); both: e (scene colour), r (RCAS); GSR2: ycc, mda, mdc, luma (render size), h (history)
    int m, hc, lmode; uint64_t n; float lsig[20];
} D;

// Optional pipelines are lazy. Failure of one variant leaves the other
// independent and retains the matching V4 pipeline and descriptor layout.
static int gsr_optional(int k, const uint32_t *code, size_t bytes) {
    if (D.lost) return -1;
    if (D.p[k]) return 1;
    const unsigned bit = 1u << (k - P_PHASE);
    if (D.tried & bit) return 0;
    D.tried |= bit;
    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes, .pCode = code};
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r = vk.vkCreateShaderModule(V.dev, &mi, NULL, &m);
    if (!r) {
        VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"}, .layout = D.lay};
        r = vk.vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &ci, NULL, &D.p[k]);
        vk.vkDestroyShaderModule(V.dev, m, NULL);
    }
    if (!r) return 1;
    if (D.p[k]) vk.vkDestroyPipeline(V.dev, D.p[k], NULL);
    D.p[k] = VK_NULL_HANDLE;
    if (r == VK_ERROR_DEVICE_LOST) { D.lost = 1; VRED("GSR2 pipeline %d lost device", k); return -1; }
    VLOG("GSR2 optional pipeline %d unavailable (%d), using V4 for this stage", k, r);
    return 0;
}

// A Vulkan 1.3 storage image used by an Unknown-format shader must advertise
// write-without-format for the view format, in addition to the device feature.
static int packed_store_supported(void) {
    VkPhysicalDeviceFeatures f;
    vk.vkGetPhysicalDeviceFeatures(V.pd, &f);
    PFN_vkGetPhysicalDeviceFormatProperties2 get = (PFN_vkGetPhysicalDeviceFormatProperties2)
        vk.vkGetInstanceProcAddr(V.inst, "vkGetPhysicalDeviceFormatProperties2");
    VkFormatProperties3 p3 = {VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
    VkFormatProperties2 p2 = {VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &p3};
    if (get) get(V.pd, VK_FORMAT_B10G11R11_UFLOAT_PACK32, &p2);
    int storage = (p3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT) != 0;
    int unformatted = (p3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT) != 0;
    VLOG("GSR2-Next B10G11R11 storage: shaderWriteWithoutFormat=%u optimalStorage=%d optimalWriteWithoutFormat=%d",
         f.shaderStorageImageWriteWithoutFormat, storage, unformatted);
    return f.shaderStorageImageWriteWithoutFormat && storage && unformatted;
}

static int dl_ready(void) {
    if (D.state) return D.state > 0;
    D.state = -1;
    if (!V.push_desc) { VRED("DLSS stand-in: no push descriptors: the bilinear blit instead"); return 0; }
    VkDescriptorSetLayoutBinding b[6];
    for (uint32_t i = 0; i < 6; i++) b[i] = (VkDescriptorSetLayoutBinding){i, i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo dl = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, .bindingCount = 6, .pBindings = b};
    VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 128};
    VkResult r = vk.vkCreateDescriptorSetLayout(V.dev, &dl, NULL, &D.dsl);
    VkPipelineLayoutCreateInfo li = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &D.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pc};
    if (!r) r = vk.vkCreatePipelineLayout(V.dev, &li, NULL, &D.lay);
    VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST, .minFilter = VK_FILTER_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0.25f};
    if (!r) r = vk.vkCreateSampler(V.dev, &si, NULL, &D.ns);
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    if (!r) r = vk.vkCreateSampler(V.dev, &si, NULL, &D.ls);
    D.packed_store = packed_store_supported();
    const uint32_t *code[NPIPE] = {vka_dlss_prep, vka_dlss_easu, vka_dlss_rcas, vka_gsr2_convert, vka_gsr2_activate, vka_gsr2_upscale, vka_dlss_copy, vka_dlss_copy_direct,
                                   vka_gsr2_next_prep, vka_gsr2_next_upscale, vka_gsr2_next_upscale_f16, vka_dlss_copy_area};
    size_t size[NPIPE] = {sizeof vka_dlss_prep, sizeof vka_dlss_easu, sizeof vka_dlss_rcas, sizeof vka_gsr2_convert, sizeof vka_gsr2_activate, sizeof vka_gsr2_upscale, sizeof vka_dlss_copy, sizeof vka_dlss_copy_direct,
                          sizeof vka_gsr2_next_prep, sizeof vka_gsr2_next_upscale, sizeof vka_gsr2_next_upscale_f16, sizeof vka_dlss_copy_area};
    for (int k = 0; k < P_PHASE && !r; k++) {
        if ((k == P_GN_UP || k == P_COPY_DIRECT || k == P_COPY_AREA) && !D.packed_store) continue;
        VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size[k], .pCode = code[k]}; VkShaderModule m = VK_NULL_HANDLE;
        r = vk.vkCreateShaderModule(V.dev, &mi, NULL, &m);
        VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"}, .layout = D.lay};
        if (!r) r = vk.vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &ci, NULL, &D.p[k]);
        if (m) vk.vkDestroyShaderModule(V.dev, m, NULL);
        if (r && r != VK_ERROR_DEVICE_LOST && (k == P_GN_UP || k == P_COPY_DIRECT || k == P_COPY_AREA)) {
            if (k == P_COPY_AREA) { VLOG("FSR4 area unavailable (%d): keeping direct copy", r); }
            else VLOG("DLSS B10G11R11 direct pipeline %d unavailable (%d): using RGBA16F + blit fallback", k, r);
            if (D.p[k]) vk.vkDestroyPipeline(V.dev, D.p[k], NULL);
            D.p[k] = VK_NULL_HANDLE;
            if (k == P_GN_UP) D.packed_store = 0;
            r = VK_SUCCESS;
        }
    }
    if (r) { VRED("DLSS stand-in: pipelines %d: the bilinear blit instead", r); return 0; }
    VkFormatProperties fp; vk.vkGetPhysicalDeviceFormatProperties(V.pd, VK_FORMAT_R16G16B16A16_SFLOAT, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) || !(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT)) { VRED("DLSS stand-in: RGBA16F is no storage image / blit source here: the bilinear blit instead"); return 0; }
    VLOG("DLSS stand-in: FSR 1 and Snapdragon GSR2 3-pass pipelines ready (GSR2: BSD-3-Clause, dm/gfx/vk_android/gsr2/LICENSE)");
    D.state = 1; return 1;
}
static void wimg_free(void *p) { wimg *w = p; vk.vkDestroyImageView(V.dev, w->view, NULL); vk.vkDestroyImage(V.dev, w->img, NULL); vk.vkFreeMemory(V.dev, w->mem, NULL); free(p); }
// An RGBA16F work image of w x h (storage, sampled, blit source, clear target) in GENERAL; a new one is cleared to zeros (a history's first read has weight 0, and 0 * NaN
// is NaN). Returns 2 when it was made now (the history starts again), 1 when it was there, 0 on failure. The old one goes once the GPU is past it
static int wimg_get(VkCommandBuffer cb, wimg *w, uint32_t width, uint32_t height) {
    if (w->img && w->w == width && w->h == height) return 1;
    if (w->img) { wimg *o = malloc(sizeof *o); if (o) { *o = *w; vka_after(vka_fence_last(), wimg_free, o); } }
    memset(w, 0, sizeof *w);
    VkImageCreateInfo ci = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R16G16B16A16_SFLOAT, .extent = {width, height, 1}, .mipLevels = 1, .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    VkResult r = vk.vkCreateImage(V.dev, &ci, NULL, &w->img);
    VkMemoryRequirements mr = {0}; if (!r) vk.vkGetImageMemoryRequirements(V.dev, w->img, &mr);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)};
    if (!r && ai.memoryTypeIndex == UINT32_MAX) r = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    if (!r) r = vk.vkAllocateMemory(V.dev, &ai, NULL, &w->mem);
    if (!r) r = vk.vkBindImageMemory(V.dev, w->img, w->mem, 0);
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = w->img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R16G16B16A16_SFLOAT, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (!r) r = vk.vkCreateImageView(V.dev, &vi, NULL, &w->view);
    if (r) {
        VRED_ONCE("DLSS stand-in: work image %ux%u: %d", width, height, r);
        if (w->view) vk.vkDestroyImageView(V.dev, w->view, NULL);
        if (w->img) vk.vkDestroyImage(V.dev, w->img, NULL);
        if (w->mem) vk.vkFreeMemory(V.dev, w->mem, NULL);
        memset(w, 0, sizeof *w); return 0;
    }
    vka_img_barrier(cb, w->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    VkClearColorValue z = {{0, 0, 0, 0}}; VkImageSubresourceRange rg = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vk.vkCmdClearColorImage(cb, w->img, VK_IMAGE_LAYOUT_GENERAL, &z, 1, &rg);
    w->w = width; w->h = height; return 2;
}
// One compute pass: inputs in[0..3] (sampled, GENERAL; missing ones repeat in[0]) with samplers sm, outputs out[0..1] (storage; a missing second repeats the first)
static void dpass_layout(VkCommandBuffer cb, int pipe, const VkImageView in[4], const VkSampler sm[4], VkImageView o0, VkImageView o1, const void *pc, uint32_t w, uint32_t h, VkImageLayout alpha_layout) {
    VkDescriptorImageInfo ii[6]; VkWriteDescriptorSet wr[6];
    for (int i = 0; i < 6; i++) {
        ii[i] = i < 4 ? (VkDescriptorImageInfo){sm[i] ? sm[i] : D.ns, in[i] ? in[i] : in[0], i == 1 && in[i] ? alpha_layout : VK_IMAGE_LAYOUT_GENERAL} : (VkDescriptorImageInfo){VK_NULL_HANDLE, i == 4 || !o1 ? o0 : o1, VK_IMAGE_LAYOUT_GENERAL};
        wr[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = (uint32_t)i, .descriptorCount = 1,
                                       .descriptorType = i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ii[i]};
    }
    vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, D.p[pipe]);
    vk.vkCmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, D.lay, 0, 6, wr);
    vk.vkCmdPushConstants(cb, D.lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, 128, pc);
    vk.vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
}
static void dpass_nb(VkCommandBuffer cb, int pipe, const VkImageView in[4], const VkSampler sm[4], VkImageView o0, VkImageView o1, const void *pc, uint32_t w, uint32_t h) {
    dpass_layout(cb, pipe, in, sm, o0, o1, pc, w, h, VK_IMAGE_LAYOUT_GENERAL);
}
static void dpass(VkCommandBuffer cb, int pipe, const VkImageView in[4], const VkSampler sm[4], VkImageView o0, VkImageView o1, const void *pc, uint32_t w, uint32_t h) {
    dpass_nb(cb, pipe, in, sm, o0, o1, pc, w, h);
    vka_barrier(cb);
}
static void c2c_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT};
    vk.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}
static uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
// A sampled view of im in fmt (the texture's view format: an sRGB texture's view decodes, see vka_dlss_run), else in the image's own view format
static VkImageView src_view(vka_img *im, uint32_t lv, VkImageAspectFlags asp, VkFormat fmt) {
    if (im->samples > 1 || !(im->usage & VK_IMAGE_USAGE_SAMPLED_BIT)) return VK_NULL_HANDLE;
    return vka_view(im, fmt ? fmt : im->f.view ? im->f.view : im->f.vk, VK_IMAGE_VIEW_TYPE_2D, asp, lv, 1, 0, 1, NULL);
}
static int blit_dst_ok(vka_img *d) {
    if (D.blit_fmt != d->f.vk) {
        VkFormatProperties fp; vk.vkGetPhysicalDeviceFormatProperties(V.pd, d->f.vk, &fp); D.blit_fmt = d->f.vk; D.blit_ok = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0;
        if (!D.blit_ok) VRED("DLSS stand-in: the output's VkFormat %d is no blit destination: the bilinear blit instead", d->f.vk);
    }
    return D.blit_ok;
}

// Replay may record a speculative copy only when the normal path cannot
// allocate, retire, or initialize a work image or requery its format.
int vka_dlss_scale_alpha_cached(const vka_img *dst, uint32_t width, uint32_t height) {
    return D.state > 0 && !dst->f.kind && D.blit_fmt == dst->f.vk && D.blit_ok &&
           D.r.img && D.r.w == width && D.r.h == height;
}

// The scaling copy (fsr/dlss_copy.comp): the rectangle sx, sy, iw x ih of the colour view in (an image of tw x th) scaled bilinearly to ow x oh, sRGB-encoded when enc,
// through the RGBA16F work image r into d's rectangle dx, dy (level dl). For an input and an output texture that differ in sRGB, where a blit would move the encoded
// values as they are (vka_exec.c dlss_eval), and for FSR 3.1's linear result into an sRGB output (vka_fsr3.c). 0 = not done
static int scale_alpha_layout(VkCommandBuffer cb, VkImageView in, int sx, int sy, int iw, int ih, uint32_t tw, uint32_t th,
                         VkImageView alpha_in, float jx, float jy, int aw, int ah, uint32_t atw, uint32_t ath,
                         vka_img *d, uint32_t dl, int dx, int dy, int ow, int oh, int enc, VkImageLayout alpha_layout) {
    if (!in || !dl_ready() || d->f.kind || !blit_dst_ok(d) || !wimg_get(cb, &D.r, ow, oh)) return 0;
    vka_barrier(cb);
    // enc_pad: the shader's vec2 abase starts on an 8-byte boundary (offset 40), not right after enc (36); without it every alpha constant read one float late
    struct { float base[2], scale[2], rcp[2]; int32_t size[2], enc, enc_pad; float abase[2], ascale[2], arcp[2]; int32_t pad[16]; } pc = {
        {(float)sx, (float)sy}, {(float)iw / ow, (float)ih / oh}, {1.0f / tw, 1.0f / th}, {ow, oh}, enc, 0,
        {jx, jy}, {(float)aw / ow, (float)ah / oh}, {1.0f / atw, 1.0f / ath}, {0}};
    _Static_assert(sizeof pc == 128, "push constants");
    _Static_assert(offsetof(__typeof__(pc), abase) == 40, "dlss_copy.comp's push constant block (vec2 abase at offset 40)");
    { VkImageView v[4] = {in, alpha_in}; VkSampler sm[4] = {D.ls, D.ls}; dpass_layout(cb, P_COPY, v, sm, D.r.view, VK_NULL_HANDLE, &pc, ow, oh, alpha_layout); vka_barrier(cb); }
    VkImageBlit bl = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {ow, oh, 1}}, {VK_IMAGE_ASPECT_COLOR_BIT, dl, 0, 1}, {{dx, dy, 0}, {dx + ow, dy + oh, 1}}};
    vk.vkCmdBlitImage(cb, D.r.img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_NEAREST);
    vka_barrier(cb);
    return 1;
}
int vka_dlss_scale_alpha(VkCommandBuffer cb, VkImageView in, int sx, int sy, int iw, int ih, uint32_t tw, uint32_t th,
                         VkImageView alpha_in, float jx, float jy, int aw, int ah, uint32_t atw, uint32_t ath,
                         vka_img *d, uint32_t dl, int dx, int dy, int ow, int oh, int enc) {
    return scale_alpha_layout(cb, in, sx, sy, iw, ih, tw, th, alpha_in, jx, jy, aw, ah, atw, ath, d, dl, dx, dy, ow, oh, enc, VK_IMAGE_LAYOUT_GENERAL);
}
int vka_dlss_scale_alpha_direct(VkCommandBuffer cb, VkImageView in, int sx, int sy, int iw, int ih, uint32_t tw, uint32_t th,
                                VkImageView alpha_in, VkImageLayout alpha_layout, float jx, float jy, int aw, int ah, uint32_t atw, uint32_t ath,
                                vka_img *d, uint32_t dl, int dx, int dy, int ow, int oh, int enc, int tight) {
    if (in && VKA_ENV("DM_VK_FSR4_DIRECT_OUT", 1) && !enc && !d->f.kind &&
        d->f.vk == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
        (!d->f.view || d->f.view == VK_FORMAT_B10G11R11_UFLOAT_PACK32) &&
        dl == 0 && d->samples == 1 && d->depth == 1 && !d->par && !d->rs &&
        dx >= 0 && dy >= 0 && ow > 0 && oh > 0 &&
        (uint32_t)dx + (uint32_t)ow <= d->w && (uint32_t)dy + (uint32_t)oh <= d->h &&
        (d->usage & VK_IMAGE_USAGE_STORAGE_BIT) && dl_ready() && D.packed_store && D.p[P_COPY_DIRECT]) {
        VkImageView vout = vka_view(d, d->f.vk, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, NULL);
        if (vout) {
            if (tight && vk.vkCmdPipelineBarrier2) {
                VkMemoryBarrier2 mb = {
                    VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                };
                VkImageMemoryBarrier2 db = {
                    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    .srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = d->img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                };
                VkDependencyInfo dep = {
                    VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                    .memoryBarrierCount = 1, .pMemoryBarriers = &mb,
                    .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &db,
                };
                vk.vkCmdPipelineBarrier2(cb, &dep);
            } else {
                vka_barrier(cb);
            }
            struct { float base[2], scale[2], rcp[2]; int32_t size[2], dst_off[2]; float sharp; int32_t mode; int32_t pad[20]; } pc = {
                {(float)sx, (float)sy}, {(float)iw / ow, (float)ih / oh}, {1.0f / tw, 1.0f / th}, {ow, oh}, {dx, dy}, 0.0f, 0, {0}};
            _Static_assert(sizeof pc == 128, "direct copy push constants");
            _Static_assert(offsetof(__typeof__(pc), dst_off) == 32, "dlss_copy_direct.comp push constant dst_off offset");
            _Static_assert(offsetof(__typeof__(pc), sharp) == 40 && offsetof(__typeof__(pc), mode) == 44, "dlss_copy_rcas.comp push constant offsets");
            VkImageView v[4] = {in};
            VkSampler sm[4] = {D.ls};
            int copy = P_COPY_DIRECT;
            if (sx == 0 && sy == 0 && iw == 1920 && ih == 1080 && tw == 1920 && th == 1080 &&
                ((ow == 1536 && oh == 864) || (ow == 1280 && oh == 720))) {
                int area = D.p[P_COPY_AREA] && VKA_ENV("DM_VK_FSR4_AREA", 1) == 1;
                static _Thread_local int previous = -1;
                if (previous != area) {
                    VLOG("DM_VK_FSR4_AREA: %d (%dx%d -> %dx%d)", area, iw, ih, ow, oh);
                    previous = area;
                }
                if (area) copy = P_COPY_AREA;
            }
            int fsharp = VKA_ENV("DM_VK_FSR4_SHARP", 25);
            if (fsharp < 0) fsharp = 0;
            if (fsharp > 100) fsharp = 100;
            int rcas_active = 0;
            if (fsharp > 0) {
                int rcas_ok = gsr_optional(P_COPY_RCAS, vka_dlss_copy_rcas, sizeof vka_dlss_copy_rcas);
                if (rcas_ok < 0) return 0;
                if (rcas_ok > 0) {
                    pc.sharp = (float)fsharp / 100.0f;
                    pc.mode = (copy == P_COPY_AREA) ? (ow == 1536 ? 1 : 2) : 0;
                    copy = P_COPY_RCAS;
                    rcas_active = fsharp;
                }
            }
            {
                static _Thread_local int last_sharp = -1, last_mode = -1;
                if (last_sharp != rcas_active || last_mode != pc.mode) {
                    VLOG("ASTRA CLARITY: FSR4 RCAS sharp=%d mode=%d (%dx%d -> %dx%d)", rcas_active, pc.mode, iw, ih, ow, oh);
                    last_sharp = rcas_active;
                    last_mode = pc.mode;
                }
            }
            dpass_nb(cb, copy, v, sm, vout, VK_NULL_HANDLE, &pc, (uint32_t)ow, (uint32_t)oh);
            if (tight && vk.vkCmdPipelineBarrier2) {
                VkImageMemoryBarrier2 ib = {
                    VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .image = d->img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                };
                VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib};
                vk.vkCmdPipelineBarrier2(cb, &dep);
            } else {
                vka_barrier(cb);
            }
            return 2;
        }
    }
    return scale_alpha_layout(cb, in, sx, sy, iw, ih, tw, th, alpha_in, jx, jy, aw, ah, atw, ath, d, dl, dx, dy, ow, oh, enc, alpha_layout);
}
int vka_dlss_scale(VkCommandBuffer cb, VkImageView in, int sx, int sy, int iw, int ih, uint32_t tw, uint32_t th, vka_img *d, uint32_t dl, int dx, int dy, int ow, int oh, int enc) {
    return vka_dlss_scale_alpha(cb, in, sx, sy, iw, ih, tw, th, in, (float)sx, (float)sy, iw, ih, tw, th, d, dl, dx, dy, ow, oh, enc);
}
int vka_dlss_ready(void) { return dl_ready(); }

int vka_dlss_run(VkCommandBuffer cb, const p_dlss *o, int mode, vka_img *s, uint32_t sl, VkFormat sfmt, int sx, int sy, int iw, int ih, vka_img *d, uint32_t dl, int enc, int dx, int dy, int ow, int oh) {
    return vka_dlss_run_imgs(cb, o, mode, s, sl, sfmt, sx, sy, iw, ih, d, dl, enc, dx, dy, ow, oh, NULL, NULL);
}

int vka_dlss_run_imgs(VkCommandBuffer cb, const p_dlss *o, int mode, vka_img *s, uint32_t sl, VkFormat sfmt, int sx, int sy, int iw, int ih, vka_img *d, uint32_t dl, int enc, int dx, int dy, int ow, int oh, vka_img *di_arg, vka_img *mi_arg) {
    if (mode < 2 || mode > 3 || !dl_ready()) return 0;
    if (d->f.kind) { VRED_ONCE("DLSS stand-in: an integer or depth output (VkFormat %d): the bilinear path instead", d->f.vk); return 0; }
    if (!blit_dst_ok(d)) return 0;
    VkImageView cv = src_view(s, sl, VK_IMAGE_ASPECT_COLOR_BIT, sfmt);
    if (!cv) { VRED_ONCE("DLSS stand-in: no sampled view of the input colour (VkFormat %d): the bilinear blit instead", s->f.vk); return 0; }
    float sharp = VKA_ENVF("DM_VK_DLSS_SHARP", 15); sharp = sharp < 0 ? 0 : sharp > 100 ? 100 : sharp; sharp /= 100;
    float jsx = VKA_ENVF("DM_VK_DLSS_JX", 1), jsy = VKA_ENVF("DM_VK_DLSS_JY", 1);
    float jx = o->jitter[0] * jsx, jy = o->jitter[1] * jsy;
    uint32_t tw = s->w >> sl ? s->w >> sl : 1, th = s->h >> sl ? s->h >> sl : 1;
    int gsr2_fused = 0, skip_blit = 0, next_used = 0;
    const char *how = "";
    if (mode == 3) {
        const tex_t *dt = di_arg ? NULL : o->tex[DLSS_DEPTH], *mt = mi_arg ? NULL : o->tex[DLSS_MOTION];
        vka_img *di = di_arg ? di_arg : (dt ? vka_tex_get(dt, cb) : NULL);
        vka_img *mi = mi_arg ? mi_arg : (mt ? vka_tex_get(mt, cb) : NULL);
        uint32_t dlv = 0, mlv = 0;
        VkImageView dv = di && (di->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) && vka_img_lv(di, &dlv) ? src_view(di, dlv, VK_IMAGE_ASPECT_DEPTH_BIT, 0) : VK_NULL_HANDLE;
        VkImageView mv = mi && (mi->aspect & VK_IMAGE_ASPECT_COLOR_BIT) && vka_img_lv(mi, &mlv) ? src_view(mi, mlv, VK_IMAGE_ASPECT_COLOR_BIT, 0) : VK_NULL_HANDLE;
        if (!dv || !mv) { VRED_ONCE("DLSS stand-in: GSR2 without a sampled depth (%s) or motion (%s) image: FSR 1 instead", dv ? "ok" : "none", mv ? "ok" : "none"); mode = 2; }
        else {
            if (o->base[DLSS_DEPTH][0] || o->base[DLSS_DEPTH][1] || o->base[DLSS_MOTION][0] || o->base[DLSS_MOTION][1]) VRED_ONCE("DLSS stand-in: depth / motion rectangles away from the origin: read from the origin");
            int qmode = VKA_ENV("DM_VK_GSR2_QUALITY", 0);
            int clean_hdr = VKA_ENV("DM_VK_GSR2_CLEAN_HDR", 0) != 0;
            int fused = sharp == 0.0f && VKA_ENV("DM_VK_GSR2_FUSED", 0) != 0 &&
                        sx == 0 && sy == 0 && tw == (uint32_t)iw && th == (uint32_t)ih;
            int use_next = (qmode == 1 || qmode == 2 || clean_hdr != 0);
            const int packed = d->f.vk == VK_FORMAT_B10G11R11_UFLOAT_PACK32;
            int direct_out = use_next && fused && !enc && packed && D.packed_store && D.p[P_GN_UP] &&
                             d->img != s->img && d->samples == 1 &&
                             (d->usage & VK_IMAGE_USAGE_STORAGE_BIT) &&
                             dx == 0 && dy == 0 && dl == 0 && ow == (int)d->w && oh == (int)d->h;
            VkImageView vout = direct_out ? vka_view(d, d->f.vk, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, NULL) : VK_NULL_HANDLE;
            if (!vout) direct_out = 0;
            static int packed_fallback_logged;
            if (use_next && fused && packed && !direct_out && !packed_fallback_logged) {
                packed_fallback_logged = 1;
                VLOG("GSR2-Next B10G11R11: using RGBA16F + blit (packedStore=%d dstUsage=%#x, samples=%u)",
                     D.packed_store, d->usage, d->samples);
            }
            int f = 0, g;
            if (!(g = wimg_get(cb, &D.ycc, iw, ih))) return 0;
            if (!use_next && !(g = wimg_get(cb, &D.mdc, iw, ih))) return 0;
            for (int k = 0; k < 2; k++) {
                if (!(g = wimg_get(cb, &D.mda[k], iw, ih))) return 0; f |= g == 2;
                if (!use_next && !(g = wimg_get(cb, &D.luma[k], iw, ih))) return 0; f |= (!use_next && g == 2);
                if (!(g = wimg_get(cb, &D.h[k], ow, oh))) return 0; f |= g == 2;
            }
            if (!direct_out && ((!fused && !wimg_get(cb, &D.e, ow, oh)) || !wimg_get(cb, &D.r, ow, oh))) return 0;
            if (D.lmode != 3 || D.lnext != use_next) f = 1;   // a switch back into GSR2 or between Next/legacy starts the history again
            vka_barrier(cb);
            if (D.lmode != 3) VLOG("DLSS stand-in: GSR2 depth VkFormat %d %ux%u, motion VkFormat %d %ux%u, colour VkFormat %d %ux%u, mv scale %.1f %.1f, flags %#x",
                                    di->f.vk, di->w, di->h, mi->f.vk, mi->w, mi->h, s->f.vk, s->w, s->h, o->mv[0], o->mv[1], o->flags);
            // The tune: DM_VK_GSR2_TUNE when set (0..7, or 8..9 with quality fixes), else DM_VK_GSR2_QUALITY=1 picks q1, =3 picks q0 (CAND43), else DM_VK_GSR2_CLARITY (default 2 = m2).
            // DM_VK_GSR2_QUALITY (0..3, default 0): 0 = exact CAND41 path, 1 = q1 + upgraded detail/stability fixes, 2 = upgraded fixes only on active tune, 3 = CAND43 q0 + 0x1f fixes.
            uint32_t qflags = (qmode == 1 || qmode == 2) ? G_Q_ALL : (qmode == 3 ? G_Q_CAND43 : 0u);
            if (qflags) {
                if (VKA_ENV("DM_VK_GSR2_HDR_HISTORY", 0)) qflags |= G_Q_HDR_HISTORY;
                if (VKA_ENV("DM_VK_GSR2_HCR_EDGES", 0)) qflags |= G_Q_HCR_EDGES;
            }
            if (clean_hdr) qflags |= G_Q_CLEAN_HDR;
            if (fused) { qflags |= G_Q_FUSED; if (enc) qflags |= G_Q_FUSED_SRGB; }
            if (direct_out && !s->f.kind && d->f.vk == VK_FORMAT_B10G11R11_UFLOAT_PACK32) qflags |= G_N_NO_ALPHA;
            int ti = VKA_ENV("DM_VK_GSR2_TUNE", -1), cl = VKA_ENV("DM_VK_GSR2_CLARITY", 2); cl = cl < 0 ? 0 : cl > 4 ? 4 : cl;
            if (ti < 0 || ti >= G_NT || (ti >= G_QTUNE0 && !(qflags & G_Q_ALL))) ti = qmode == 1 ? G_QTUNE1 : (qmode == 3 ? G_QTUNE0 : (G_CLARITY0 + cl));
            g_tune T = G_TUNES[ti];
            T.vrej = ovr(T.vrej, VKA_ENVF("DM_VK_GSR2_VREJ", NAN)); T.vlo = ovr(T.vlo, VKA_ENVF("DM_VK_GSR2_VLO", NAN)); T.vk = ovr(T.vk, VKA_ENVF("DM_VK_GSR2_VK", NAN));
            T.sfcap = ovr(T.sfcap, VKA_ENVF("DM_VK_GSR2_SFCAP", NAN)); T.mvnear = ovr(T.mvnear, VKA_ENVF("DM_VK_GSR2_MVNEAR", NAN));
            T.boxmotw = ovr(T.boxmotw, VKA_ENVF("DM_VK_GSR2_BOXMOTW", NAN)); T.bsmov = ovr(T.bsmov, VKA_ENVF("DM_VK_GSR2_BSMOV", NAN));
            float sg = VKA_ENVF("DM_VK_GSR2_MV", 1), kfov = VKA_ENVF("DM_VK_GSR2_KFOV", 1), minlerp = VKA_ENVF("DM_VK_GSR2_MINLERP", 0.3f), hmin = VKA_ENVF("DM_VK_GSR2_HMIN", 0.1f);
            float hsmov = T.hsmov < 0 ? T.hscale : T.hsmov;
            float sig[20] = {sg, jsx, jsy, kfov, minlerp, hmin, (float)ti, sharp, (float)use_next, (float)cl, T.sfcap, T.vrej, T.vlo, T.vk, T.mvnear, T.boxmotw, T.bsmov, (float)qmode, (float)qflags, (float)(fused + direct_out)};
            if (memcmp(sig, D.lsig, sizeof sig) || D.lmode != 3) { memcpy(D.lsig, sig, sizeof sig);
                VLOG("DLSS stand-in: %s, tune %s (clarity %d; motw %.2f boxmotw %.2f bsmov %.2f hscale %.2f boxtol %.2f ramp %.0f..%.0f hcr %.0f sfcap %.0f vrej %.2f/%.2f/%.2f mvnear %.0f qmode %d qflags %#x clean %d fused %d direct %d), RCAS %.0f, "
                     "signs: motion %+.0f, jitter x %+.0f y %+.0f; Kfov %.2f, min lerp %.2f, hmin %.2f",
                     use_next ? "GSR2-Next 2-pass" : "GSR2 3-pass", T.name, cl, T.motw, T.boxmotw, T.bsmov, T.hscale, T.boxtol3, T.mlo, T.mhi, T.hcr, T.sfcap, T.vrej, T.vlo, T.vk, T.mvnear, qmode, qflags, clean_hdr, fused, direct_out, sharp * 100, sg, jsx, jsy, kfov, minlerp, hmin); }
            float mvs[2] = {(o->mv[0] ? o->mv[0] : 1.0f) / (float)iw * sg, (o->mv[1] ? o->mv[1] : 1.0f) / (float)ih * sg};
            float rst = (o->reset || f) ? 1.0f : 0.0f;
            struct { float rs[2], rr[2], mvs[2], kfov, reset; int32_t cbase[2]; float vrej, vlo, vk; uint32_t qflags; float phase[2], pad[16]; } pc3 = {{(float)iw, (float)ih}, {1.0f / iw, 1.0f / ih}, {mvs[0], mvs[1]}, kfov, rst, {sx, sy},
                T.vrej, T.vlo, T.vk, qflags, {0}, {0}};
            int m = D.m ^ 1;
            int cur = D.hc ^ 1; float area = (float)ow * oh / ((float)iw * ih), sr = area * area * area;
            struct { float rs[2], os[2], rr[2], orr[2], jit[2], scale[2], minlerp, reset; int32_t tm, tap9; float hmin, motw, boxtol, boxmotw, hscale, mlo, mrcp, hsmov, afmot, bsmov, hcr, mvnear; uint32_t qflags; float pad[3]; } pc1 = {
                {(float)iw, (float)ih}, {(float)ow, (float)oh}, {1.0f / iw, 1.0f / ih}, {1.0f / ow, 1.0f / oh}, {jx, jy}, {(float)ow / iw, sr < T.sfcap ? sr : T.sfcap}, minlerp, rst, 1, 1,
                hmin, T.motw, T.boxtol3, T.boxmotw, T.hscale, T.mlo, T.mhi > T.mlo ? 1.0f / (T.mhi - T.mlo) : 0.0f, hsmov, T.afmot, T.bsmov, T.hcr, T.mvnear, qflags, {0}};
            _Static_assert(sizeof pc1 == 128 && sizeof pc3 == 128, "push constants");
            _Static_assert(offsetof(__typeof__(pc3), qflags) == 52 && offsetof(__typeof__(pc1), qflags) == 112, "qflags offsets");
            _Static_assert(offsetof(__typeof__(pc3), phase) == 56, "render jitter delta");
            if (use_next) {
                int phase = 0, grid = 0, lds = 0;
                const int enabled = VKA_ENV("DM_VK_DLSS", 3) == 3;
                // Low-res, unjittered motion with reversed depth on the same render grid.
                if (enabled && VKA_ENV("DM_VK_GSR2_PHASE", 1) == 1 && (o->flags & 14u) == 10u &&
                    !dlv && !mlv && di->w == (uint32_t)iw && di->h == (uint32_t)ih &&
                    mi->w == (uint32_t)iw && mi->h == (uint32_t)ih &&
                    !o->base[DLSS_DEPTH][0] && !o->base[DLSS_DEPTH][1] &&
                    !o->base[DLSS_MOTION][0] && !o->base[DLSS_MOTION][1] &&
                    isfinite(jx) && isfinite(jy))
                    phase = gsr_optional(P_PHASE, vka_gsr2_v5_prep, sizeof vka_gsr2_v5_prep);
                if (phase < 0) return 0;
                if (enabled && fused && VKA_ENV("DM_VK_GSR2_GRID", 1) == 1) {
                    if (iw <= ow && ih <= oh && VKA_ENV("DM_VK_GSR2_LDS", 1) == 1) {
                        lds = direct_out ? gsr_optional(P_GRID_LDS, vka_gsr2_v5_upscale_lds, sizeof vka_gsr2_v5_upscale_lds)
                                         : gsr_optional(P_GRID_LDS_F16, vka_gsr2_v5_upscale_lds_f16, sizeof vka_gsr2_v5_upscale_lds_f16);
                        if (lds < 0) return 0;
                        grid = lds;
                    }
                    if (!grid) {
                        grid = direct_out ? gsr_optional(P_GRID, vka_gsr2_v5_upscale, sizeof vka_gsr2_v5_upscale)
                                          : gsr_optional(P_GRID_F16, vka_gsr2_v5_upscale_f16, sizeof vka_gsr2_v5_upscale_f16);
                    }
                }
                if (grid < 0) return 0;
                if (D.phase != phase) pc1.reset = pc3.reset = 1.0f;
                if (phase && !pc3.reset) {
                    pc3.phase[0] = D.prev_jitter[0] - jx;
                    pc3.phase[1] = D.prev_jitter[1] - jy;
                }
                if (D.lmode != 3 || !D.lnext || D.phase != phase || D.grid != grid || D.lds != lds)
                    VLOG("ASTRA GSR2 phase=%d grid=%d lds=%d direct=%d flags=%#x", phase, grid, lds, direct_out, o->flags);
                int up = lds ? (direct_out ? P_GRID_LDS : P_GRID_LDS_F16)
                             : (grid ? (direct_out ? P_GRID : P_GRID_F16) : (direct_out ? P_GN_UP : P_GN_UP_F16));
                { VkImageView in[4] = {dv, cv, mv, D.mda[m ^ 1].view}; VkSampler sm[4] = {D.ns, D.ns, D.ns, D.ns}; dpass_nb(cb, phase ? P_PHASE : P_GN_PREP, in, sm, D.ycc.view, D.mda[m].view, &pc3, iw, ih); }
                c2c_barrier(cb);
                D.m = m;
                VkImageView out_view = direct_out ? vout : (fused ? D.r.view : D.e.view);
                { VkImageView in[4] = {D.h[D.hc].view, D.mda[m].view, D.ycc.view, (fused && !(qflags & G_N_NO_ALPHA)) ? cv : D.ycc.view};
                  VkSampler sm[4] = {D.ls, D.ls, D.ns, (fused && !(qflags & G_N_NO_ALPHA)) ? D.ls : D.ns};
                  dpass_nb(cb, up, in, sm, D.h[cur].view, out_view, &pc1, ow, oh); }
                vka_barrier(cb);
                D.hc = cur;
                D.phase = phase; D.grid = grid; D.lds = lds;
                D.prev_jitter[0] = jx; D.prev_jitter[1] = jy;
                gsr2_fused = fused;
                skip_blit = direct_out;
                next_used = 1;
                how = direct_out ? "GSR2-Next 2-pass direct" : (fused ? "GSR2-Next 2-pass fused" : "GSR2-Next 2-pass + RCAS");
            } else {
                { VkImageView in[4] = {dv, cv, mv, dv}; VkSampler sm[4] = {D.ns, D.ns, D.ns, D.ns}; dpass(cb, P_GCONV, in, sm, D.ycc.view, D.mda[m].view, &pc3, iw, ih); }
                { VkImageView in[4] = {D.luma[m ^ 1].view, D.mda[m].view, D.ycc.view, D.mda[m ^ 1].view}; VkSampler sm[4] = {D.ns, D.ns, D.ns, D.ns}; dpass(cb, P_GACT, in, sm, D.mdc.view, D.luma[m].view, &pc3, iw, ih); }
                D.m = m;
                { VkImageView in[4] = {D.h[D.hc].view, D.mdc.view, D.ycc.view, fused ? cv : D.ycc.view}; VkSampler sm[4] = {D.ls, D.ls, D.ns, fused ? D.ls : D.ns}; dpass(cb, P_GUP, in, sm, D.h[cur].view, fused ? D.r.view : D.e.view, &pc1, ow, oh); }
                D.hc = cur;
                gsr2_fused = fused;
                how = fused ? "GSR2 3-pass fused" : "GSR2 3-pass + RCAS";
            }
        }
    }
    if (mode == 2) {
        if (!wimg_get(cb, &D.t, iw, ih) || !wimg_get(cb, &D.e, ow, oh) || !wimg_get(cb, &D.r, ow, oh)) return 0;
        vka_barrier(cb);
        float un = VKA_ENVF("DM_VK_DLSS_UNJITTER", 1);
        if (D.lmode != 2 || D.lsig[8] != un || D.lsig[7] != sharp || D.lsig[1] != jsx || D.lsig[2] != jsy) { D.lsig[8] = un; D.lsig[7] = sharp; D.lsig[1] = jsx; D.lsig[2] = jsy;
            VLOG("DLSS stand-in: FSR 1 (EASU + RCAS %.0f), un-jitter x%.2f (jitter signs x %+.0f y %+.0f)", sharp * 100, un, jsx, jsy); }
        struct { int32_t size[2], base[2], tm; int32_t pad[27]; } pp = {{iw, ih}, {sx, sy}, 1, {0}};
        { VkImageView in[4] = {cv}; VkSampler sm[4] = {D.ns}; dpass(cb, P_PREP, in, sm, D.t.view, VK_NULL_HANDLE, &pp, iw, ih); }
        // AMD's FsrEasuCon for the whole work image, its sampling position moved by the frame's jitter: the game drew the point that belongs at input position p at
        // p + jitter (GSR2 reads the colour at its output UV + jitter / render size the same way), so output pixel o reads (o + 0.5) * scale - 0.5 + jitter
        float sxr = (float)iw / ow, syr = (float)ih / oh, rw = 1.0f / iw, rh = 1.0f / ih;
        float easu[16] = {sxr, syr, 0.5f * sxr - 0.5f + jx * un, 0.5f * syr - 0.5f + jy * un, rw, rh, rw, -rh, -rw, 2 * rh, rw, 2 * rh, 0, 4 * rh, 0, 0};
        uint32_t pe[32] = {0}; for (int i = 0; i < 16; i++) pe[i] = fbits(easu[i]); pe[16] = (uint32_t)ow; pe[17] = (uint32_t)oh;
        { VkImageView in[4] = {D.t.view}; VkSampler sm[4] = {D.ls}; dpass(cb, P_EASU, in, sm, D.e.view, VK_NULL_HANDLE, pe, ow, oh); }
        how = "FSR 1 EASU + RCAS";
    }
    if (!gsr2_fused) {   // RCAS on the scene colour (tonemapped), the tonemap undone, sRGB-encoded for an sRGB output; the alpha is the input colour's, read bilinearly where the output pixel
        // lies in the input rectangle (plus the jitter, as EASU and GSR2 read the colour): NVN2's DLSS keeps the colour's alpha, and a game may composite its output by it
        // (Fast Fusion's main menu: the 3D layer drawn over the menu with SRC_ALPHA blending); the upscalers above keep colour only
        uint32_t rcas_pre = mode == 3 && sharp > 0.0f && VKA_ENV("DM_VK_DLSS_RCAS_PRE", 0) == 1;
        struct { uint32_t con0[4]; int32_t size[2], itm, enc; float abase[2], ascale[2], arcp[2]; int32_t pad[18]; } pr = {{fbits(sharp), rcas_pre, 0, 0}, {ow, oh}, 1, enc,
            {sx + jx, sy + jy}, {(float)iw / ow, (float)ih / oh}, {1.0f / tw, 1.0f / th}, {0}};
        _Static_assert(sizeof pr == 128, "push constants");
        VkImageView in[4] = {D.e.view, cv}; VkSampler sm[4] = {D.ns, D.ls}; dpass(cb, P_RCAS, in, sm, D.r.view, VK_NULL_HANDLE, &pr, ow, oh);
    }
    if (!skip_blit) {
        VkImageBlit bl = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {{0, 0, 0}, {ow, oh, 1}}, {VK_IMAGE_ASPECT_COLOR_BIT, dl, 0, 1}, {{dx, dy, 0}, {dx + ow, dy + oh, 1}}};
        vk.vkCmdBlitImage(cb, D.r.img, VK_IMAGE_LAYOUT_GENERAL, d->img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_NEAREST);
        vka_barrier(cb);
    }
    D.lnext = next_used;
    D.lmode = mode; D.n++;
    if (D.n == 1 || (!(D.n & (D.n - 1)) && D.n <= 4096) || D.n % 18000 == 0)
        VLOG("DLSS stand-in (%s): %dx%d → %dx%d, reset %u, jitter %.3f %.3f (%llu evaluations)", how, iw, ih, ow, oh, o->reset, o->jitter[0], o->jitter[1], (unsigned long long)D.n);
    return mode;
}
#endif
