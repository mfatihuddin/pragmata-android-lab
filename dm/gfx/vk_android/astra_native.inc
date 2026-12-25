// SPDX-License-Identifier: MIT
// Two push-descriptor pipelines, created only by replay. No per-frame driver
// objects. Present can only see a completed setup through a published M slot.
// Device lifetime matches the cut pipelines in this translation unit.
#include "astra_native_spv.h"
typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline p[2];
    VkSampler nearest;
    int state;
} astra_mv_pipe;
static astra_mv_pipe NP;
static int native_init(void) {
    if (NP.state) return NP.state > 0;
    NP.state = -1;
    if (!V.push_desc || !vk.vkCmdPushDescriptorSetKHR) return 0;
    VkFormatProperties fp;
    vk.vkGetPhysicalDeviceFormatProperties(V.pd, VK_FORMAT_R16G16_SFLOAT, &fp);
    if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) return 0;
    VkDescriptorSetLayoutBinding b[5];
    for (unsigned i = 0; i < 5; i++) b[i] = (VkDescriptorSetLayoutBinding){
        i, i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : i == 4 ?
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo d = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, .bindingCount = 5, .pBindings = b};
    VkResult r = vk.vkCreateDescriptorSetLayout(V.dev, &d, NULL, &NP.dsl);
    VkPushConstantRange pc = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo l = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
        .pSetLayouts = &NP.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pc};
    if (!r) r = vk.vkCreatePipelineLayout(V.dev, &l, NULL, &NP.layout);
    VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxAnisotropy = 1};
    if (!r) r = vk.vkCreateSampler(V.dev, &si, NULL, &NP.nearest);
    for (unsigned i = 0; !r && i < 2; i++) {
        VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = i ? sizeof astra_resolve_spv : sizeof astra_near_spv,
            .pCode = i ? astra_resolve_spv : astra_near_spv};
        VkShaderModule m = VK_NULL_HANDLE;
        r = vk.vkCreateShaderModule(V.dev, &mi, NULL, &m);
        VkComputePipelineCreateInfo ci = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                      .module = m, .pName = "main"}, .layout = NP.layout};
        if (!r) r = vk.vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &ci, NULL, &NP.p[i]);
        if (m) vk.vkDestroyShaderModule(V.dev, m, NULL);
    }
    if (r) {
        VRED("ASTRA native FG: pipeline setup failed %d, real frames only", r);
        for (unsigned i = 0; i < 2; i++) if (NP.p[i]) vk.vkDestroyPipeline(V.dev, NP.p[i], NULL);
        if (NP.nearest) vk.vkDestroySampler(V.dev, NP.nearest, NULL);
        if (NP.layout) vk.vkDestroyPipelineLayout(V.dev, NP.layout, NULL);
        if (NP.dsl) vk.vkDestroyDescriptorSetLayout(V.dev, NP.dsl, NULL);
        return 0;
    }
    NP.state = 1;
    return 1;
}
static void native_dispatch(VkCommandBuffer cb, VkSampler sampler, VkImageView a, VkImageView c,
                            VkImageView mv, VkImageView output, VkDescriptorBufferInfo *cut,
                            const void *pc, uint32_t w, uint32_t h) {
    VkDescriptorImageInfo im[4] = {{sampler,a,VK_IMAGE_LAYOUT_GENERAL},{sampler,c,VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE,mv,VK_IMAGE_LAYOUT_GENERAL},{VK_NULL_HANDLE,output,VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet wr[5];
    unsigned n = cut ? 5 : 3;
    for (unsigned i = 0; i < n; i++) wr[i] = (VkWriteDescriptorSet){VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstBinding = i, .descriptorCount = 1, .descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER :
        i == 4 ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        .pImageInfo = i < 4 ? im+i : NULL, .pBufferInfo = i == 4 ? cut : NULL};
    vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, NP.p[cut != NULL]);
    vk.vkCmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, NP.layout, 0, n, wr);
    vk.vkCmdPushConstants(cb, NP.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
    vk.vkCmdDispatch(cb, (w+7)/8, (h+7)/8, 1);
}
// Called after the K1 source copy restored both inputs to GENERAL. The
// published vectors describe this K1, consumed with the next K2 output.
void vka_astra_capture(VkCommandBuffer cb, VkImageView mv, VkImageView z, uint32_t w, uint32_t h,
                       float sx, float sy, uint64_t frame) {
    if (!cb || !mv || !z || !w || !h || !isfinite(sx) || !isfinite(sy) || !native_init()) return;
    pthread_mutex_lock(&g_mu);
    unsigned k = (unsigned)(g_dn % NS);
    if (duet_pins[k] || !D.next.pipe || D.frame != frame) { pthread_mutex_unlock(&g_mu); return; }
    M[k].ok = 0;
    pthread_mutex_unlock(&g_mu);
    oimg *dst = &M[k].mv;
    uint32_t drs_bw = 0, drs_bh = 0;
    int drs_on = nvn_dlss_drs_backing_size(&drs_bw, &drs_bh) && w <= drs_bw && h <= drs_bh;
    // Never retire a live image on a resolution change. In fixed mode, unmatched
    // dimensions stay on real frames. In DRS mode, M[k].mv is allocated once at
    // the session max extent (0 extra RAM) and reused for all smaller active steps
    // (near.comp, resolve.comp, and tile.comp clamp integer coords to active (w, h)).
    if (dst->im) {
        if (drs_on ? (w > dst->im->w || h > dst->im->h) : (dst->im->w != w || dst->im->h != h))
            return;
    } else {
        uint32_t alloc_w = drs_on ? drs_bw : w;
        uint32_t alloc_h = drs_on ? drs_bh : h;
        if (!oimg_new(dst, alloc_w, alloc_h, VK_FORMAT_R16G16_SFLOAT, 0xF6300000ull+k)) return;
        general(cb, dst->im->img);
    }
    struct { uint32_t w,h; float x,y; } pc = {w,h,sx,sy};
    vka_barrier(cb);
    native_dispatch(cb, NP.nearest, mv, z, dst->v, VK_NULL_HANDLE, NULL, &pc, w, h);
    vka_barrier(cb);
    pthread_mutex_lock(&g_mu);
    M[k].frame = vka_frame(); M[k].n = g_dn++; M[k].iw = w; M[k].ih = h;
    M[k].s[0] = M[k].s[1] = 1.0f; M[k].ok = 1;
    duet_capture(&D, frame, g_dn);
    pthread_mutex_unlock(&g_mu);
    static int logged;
    if (!logged) { logged = 1; VLOG("ASTRA native FG: reversed Z near motion %ux%u scale %.4f %.4f", w,h,sx,sy); }
}
