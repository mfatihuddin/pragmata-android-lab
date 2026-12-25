// Clean-room C Vulkan integration for AMD FSR 4.1.1 INT8 + Qualcomm Hexagon HTP (NPU)
// zero-copy upscaling in DM_VK_DLSS=5. A rejected evaluation returns to
// the replay's GSR2/FSR1 fallback if its command buffer is still valid.
#include "vka.h"
#include "astra_native.h"
#include "vka_fsr4_qnn.h"
#include "plat/plat.h"
#include "../nvn/dlss_scale.h"
#include <errno.h>
#include <float.h>
#include <math.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__ANDROID__) && defined(NX_FSR4_NPU)

enum {
    F4_UW = 1920u,
    F4_UH = 1080u,
    F4_DESC_COUNT = 128u,
    F4_CPU_SLOTS = 8u,
    F4_SCRATCH_BYTES = 20880256u,
    F4_SCRATCH_PLX_BYTES = 4096u,
    F4_CONST_BYTES = 2048u,
    F4_RETIRE_BYTES = 64u,
};

// Vela r5 X0-skip word splice for pass-01-npu.spv (pl, FNV-1a64 0x4d243005c298aaf8 -> 0x7ef375788ec58ecd).
// Skips the redundant 8.3 MB scratch X0 write when push_pre passes (in_addr | 1ull); HTP tensor output is bit-identical.
static const uint64_t k_pl_fnv = 0x4d243005c298aaf8ull;
static const uint64_t k_plx_fnv = 0x7ef375788ec58ecdull;
static const uint32_t k_plx_splice[] = {
    3u,1u,1u,3603u,10943u,0u,33u,0x50041u,595u,3581u,18u,694u,0x4003du,585u,3582u,3581u,0x50051u,578u,3583u,3582u,0u,0x500c7u,578u,3584u,3583u,605u,
    0x500aau,624u,3585u,3584u,602u,0x300f7u,3587u,0u,0x400fau,3585u,3586u,3587u,0x200f8u,3586u,10946u,0u,4u,0x200f9u,3587u,0x200f8u,3587u,10985u,0u,5u,
    0x500c7u,578u,3588u,1973u,663u,10988u,1u,1u,3588u,11013u,0u,16u,0x50051u,578u,3589u,1980u,0u,0x500c7u,578u,3590u,3589u,663u,0x60052u,585u,3591u,3590u,
    1980u,0u,11016u,1u,1u,3591u,11268u,0u,33u,0x50041u,595u,3592u,18u,694u,0x4003du,585u,3593u,3592u,0x50051u,578u,3594u,3593u,0u,0x500c7u,578u,3595u,
    3594u,605u,0x500aau,624u,3596u,3595u,602u,0x300f7u,3598u,0u,0x400fau,3596u,3597u,3598u,0x200f8u,3597u,11271u,0u,4u,0x200f9u,3598u,0x200f8u,3598u,
    11310u,0u,5u,0x500c7u,578u,3599u,2039u,663u,11313u,1u,1u,3599u,11338u,0u,16u,0x50051u,578u,3600u,2046u,0u,0x500c7u,578u,3601u,3600u,663u,0x60052u,585u,
    3602u,3601u,2046u,0u,11341u,1u,1u,3602u
};

static uint64_t fnv1a64(const void *data, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    const uint8_t *p = (const uint8_t *)data;
    for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * 0x100000001b3ull;
    return h;
}

static uint8_t *apply_plx_splice(const uint8_t *in_bytes, size_t in_sz, size_t *out_sz) {
    if ((in_sz & 3u) || fnv1a64(in_bytes, in_sz) != k_pl_fnv) return NULL;
    size_t nwords = in_sz / 4u, tn = sizeof k_plx_splice / sizeof k_plx_splice[0];
    const uint32_t *w = (const uint32_t *)in_bytes;
    uint32_t *o = malloc((nwords + tn) * sizeof(uint32_t));
    if (!o) return NULL;
    size_t pos = 0, out_n = 0;
    for (size_t i = 0; i < tn;) {
        if (i + 3u > tn) { free(o); return NULL; }
        size_t at = k_plx_splice[i], del = k_plx_splice[i + 1u], cnt = k_plx_splice[i + 2u];
        i += 3u;
        if (at < pos || at + del > nwords || i + cnt > tn) { free(o); return NULL; }
        if (at > pos) { memcpy(o + out_n, w + pos, (at - pos) * 4u); out_n += at - pos; }
        if (cnt) { memcpy(o + out_n, k_plx_splice + i, cnt * 4u); out_n += cnt; }
        pos = at + del;
        i += cnt;
    }
    if (pos < nwords) { memcpy(o + out_n, w + pos, (nwords - pos) * 4u); out_n += nwords - pos; }
    if (fnv1a64(o, out_n * 4u) != k_plx_fnv) { free(o); return NULL; }
    *out_sz = out_n * 4u;
    return (uint8_t *)o;
}

typedef struct {
    float inv_size[2];
    float scale[2];
    float inv_scale[2];
    float jitter[2];
    float mv_scale[2];
    float tex_size[2];
    float max_render_size[2];
    float motion_vector_jitter_cancellation[2];
    uint32_t width;
    uint32_t height;
    uint32_t reset;
    uint32_t width_lr;
    uint32_t height_lr;
    float pre_exposure;
    float previous_pre_exposure;
    uint32_t rcas_enabled;
    float rcas_sharpness;
    float padding;
} f4_consts;

#include "vka_astra_k2_multi.h"

typedef struct {
    uint32_t mips;
    uint32_t groups;
    uint32_t offset[2];
    float inverse_size[2];
    float pre_exposure;
    float pad;
} f4_spd;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(f4_consts) == 104, "f4_consts size");
_Static_assert(sizeof(f4_spd) == 32, "f4_spd size");
#endif

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceAddress addr;
    void *mapped;
    VkDeviceSize size;
} f4_buf;

typedef struct {
    VkImage img;
    VkDeviceMemory mem;
    VkImageView view;
} f4_img;

typedef struct {
    int ready, failed;
    VkPipeline p_exp, p_pre, p_k2;
    VkPipeline p_astra[ASTRA_DRS_MAX_STEPS];
    astra_k2_plan_t astra[ASTRA_DRS_MAX_STEPS];
    int n_astra;
    f4_buf init_buf;
} f4_preset;

typedef struct {
    int valid, preset, narrow, enc;
    uint64_t frame;
    uint64_t seq;
    uint32_t rw, rh;
    float jx, jy;
    VkFormat sfmt;
    f4_consts k;
} f4_pipe_meta;

static struct {
    int state;   // 0 uninitialized, 1 ready, -1 permanently unavailable
    int imgs_inited;
    int imgs_post_layout;
    int exp_out_sro;
    int blit_b10g11r11_ok;
    int next_slot, post_pending;
    int last_preset;
    int last_preset_slot[F4_CPU_SLOTS];
    uint32_t last_rw, last_rh, last_ow, last_oh;
    char dir[512];
    vka_fsr4_graph_spec spec;
    int skip_x0, plx_active;

    vka_fsr4_qnn *qnn;
    f4_buf zc_buf;

    VkSampler sampler;
    VkDescriptorSetLayout dsl[4];
    VkPipelineLayout pipe_lay;
    VkPhysicalDeviceDescriptorBufferPropertiesEXT db_props;
    VkDeviceSize dsl_sizes[3], dsl_offs[3], mut_stride;
    VkFence fence;
    VkSemaphore npu_sem;
    f4_buf retire_buf;
    int ev_ready, ev_mode_active;
    uint64_t npu_seq;
    uint32_t cpu_ring;
    uint64_t slot_retire_fence[2];
    uint64_t cpu_retire_fence[F4_CPU_SLOTS];
    f4_img color_copy[2];
    uint32_t color_copy_w[2], color_copy_h[2];
    VkFormat color_copy_fmt[2];
    int color_copy_inited[2];
    f4_pipe_meta pipe_meta[2];

    VkCommandPool defer_pool;
    VkCommandBuffer k2_cb[2];
    int post_worker_disabled, npu_worker_disabled;

    struct {
        int active;
        int slot, preset, timing, batch_bar, use_fast, tight, enc;
        uint32_t sl, dl;
        VkFormat sfmt;
        int sx, sy, iw, ih, dx, dy;
        uint32_t ow, oh, rw, rh;
        double t_frame0;
        p_dlss orig;
        vka_img *src, *dst, *depth, *motion;
    } defer;

    f4_buf desc_buf[F4_CPU_SLOTS][3];
    f4_buf const_buf[F4_CPU_SLOTS];
    f4_buf scratch_buf;

    f4_img img_hist, img_reproj, img_recurrent, img_out;
    f4_img img_exp_out, img_exp_at, img_exp_mip;

    f4_preset presets[2];

    uint64_t frame_idx;
    float prev_pre_exp;
    struct timespec last_ts;
    double htp_sum_ms, split_sum_ms, civac_sum_ms, tot_sum_ms;
    double async_join_sum_ms;
    uint64_t stat_n, timing_n, async_timing_n;
    uint64_t ev_frames, ev_pipe_frames, direct_out_frames;
} F;

typedef struct {
    VkPipeline pipeline;
    int slot, cpu_slot, narrow, batch_bar;
} f4_post_job;

// The helper only records into its own pool. QNN, the primary CB, and all
// resource and history updates stay on replay. At most one job is outstanding.
static struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_t thread;
    VkCommandPool pool;
    VkCommandBuffer cb;
    int pending, stop;
    VkResult result;
    f4_post_job job;
} f4_post = {.mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER};

static void stop_post_worker(void) {
    if (!f4_post.pool || f4_post.stop) return;
    pthread_mutex_lock(&f4_post.mu);
    f4_post.stop = 1;
    pthread_cond_signal(&f4_post.cv);
    pthread_mutex_unlock(&f4_post.mu);
    pthread_join(f4_post.thread, NULL);
}

enum f4_npu_state { F4_NPU_IDLE, F4_NPU_PREFIX, F4_NPU_INFER, F4_NPU_DONE, F4_NPU_FAILED, F4_NPU_POST };
enum f4_job_kind { F4_JOB_FENCE = 0, F4_JOB_EVENT = 1 };

typedef struct {
    enum f4_job_kind kind;
    int slot, preset, timing, pipe30;
    uint64_t seq;
    VkFence fence;
    VkSemaphore npu_sem;
    volatile uint32_t *retire_ptr;
    vka_fsr4_qnn *qnn;
    double started_ms;
} f4_npu_job;

typedef struct {
    enum f4_npu_state state;
    VkResult waited;
    double prefix_ms, htp_ms, civac_ms;
} f4_npu_result;

// FIFO worker queue across two tensor slots. In legacy F4_JOB_FENCE mode at most
// one job is queued; in CAND76 F4_JOB_EVENT (timeline-semaphore) mode up to two
// alternating slots may be queued in strict FIFO order without blocking replay.
static struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    pthread_cond_t done_cv;
    pthread_t thread;
    int running, slot;
    _Atomic int stop;
    uint32_t q_head, q_tail;
    f4_npu_job q[4];
    _Atomic int done_flag;
    _Atomic int qnn_failed;
    double ema_k1_us;
    uint64_t last_signaled;
    int htp_idle;
    f4_npu_result slots[2];
} f4_npu = {
    .mu = PTHREAD_MUTEX_INITIALIZER,
    .cv = PTHREAD_COND_INITIALIZER,
    .done_cv = PTHREAD_COND_INITIALIZER,
    .slot = -1,
};

static void signal_npu_sem(VkSemaphore sem, uint64_t val, uint64_t *last_sig) {
    if (!sem || !val || val <= *last_sig || !vk.vkSignalSemaphore || !V.dev || vka_hung()) return;
#if defined(__aarch64__)
    __asm__ volatile("dsb sy" : : : "memory");
#endif
    VkSemaphoreSignalInfo si = {VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, .semaphore = sem, .value = val};
    VkResult sr = vk.vkSignalSemaphore(V.dev, &si);
    if (sr != VK_SUCCESS) {
        VRED_ONCE("FSR4 NPU: vkSignalSemaphore(%llu) failed (%d)", (unsigned long long)val, sr);
        vka_render_failed("FSR4 NPU semaphore signal", sr);
    } else {
        *last_sig = val;
        // Called strictly AFTER vkSignalSemaphore returns so Turnip's synchronous
        // vk_device_flush() has already pushed any deferred CB2 into KGSL.
        vka_fsr4_sync_signaled(val);
    }
}

static void stop_npu_worker(void) {
    if (!f4_npu.running) {
        f4_npu.last_signaled = 0;
        memset(f4_npu.slots, 0, sizeof f4_npu.slots);
        return;
    }
    pthread_mutex_lock(&f4_npu.mu);
    atomic_store_explicit(&f4_npu.stop, 1, memory_order_release);
    pthread_cond_broadcast(&f4_npu.cv);
    pthread_cond_broadcast(&f4_npu.done_cv);
    pthread_mutex_unlock(&f4_npu.mu);
    pthread_join(f4_npu.thread, NULL);
    f4_npu.running = 0;
    atomic_store_explicit(&f4_npu.stop, 0, memory_order_release);
    f4_npu.slot = -1;
    f4_npu.q_head = f4_npu.q_tail = 0;
    f4_npu.ema_k1_us = 0.0;
    f4_npu.last_signaled = 0;
    f4_npu.htp_idle = 0;
    atomic_store_explicit(&f4_npu.done_flag, 0, memory_order_release);
    atomic_store_explicit(&f4_npu.qnn_failed, 0, memory_order_release);
    memset(f4_npu.slots, 0, sizeof f4_npu.slots);
}

static uint32_t round_up(uint32_t v, uint32_t m) { return (v + m - 1u) / m * m; }
static uint32_t div_up(uint32_t v, uint32_t d) { return (v + d - 1u) / d; }

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint8_t *load_file_bytes(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long len = ftell(f);
    if (len <= 0 || len > 64L * 1024L * 1024L || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    uint8_t *p = malloc((size_t)len);
    if (!p) { fclose(f); return NULL; }
    size_t got = fread(p, 1, (size_t)len, f);
    fclose(f);
    if (got != (size_t)len) { free(p); return NULL; }
    *out_sz = (size_t)len;
    return p;
}

static uint32_t mem_type_pick(uint32_t bits, VkMemoryPropertyFlags want) {
    uint32_t mt = vka_mem_type(bits, want, 0);
    if (mt != UINT32_MAX) return mt;
    for (uint32_t i = 0; i < V.memp.memoryTypeCount; i++) {
        if (bits & (1u << i)) return i;
    }
    return UINT32_MAX;
}

static int buf_make(VkDeviceSize sz, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, int bda, int map, f4_buf *out) {
    memset(out, 0, sizeof *out);
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sz, .usage = usage | (bda ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0), .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    if (vk.vkCreateBuffer(V.dev, &bi, NULL, &out->buf) != VK_SUCCESS) return 0;
    VkMemoryRequirements mr;
    vk.vkGetBufferMemoryRequirements(V.dev, out->buf, &mr);
    uint32_t mt = vka_mem_type(mr.memoryTypeBits, props, 0);
    if (mt == UINT32_MAX) { vk.vkDestroyBuffer(V.dev, out->buf, NULL); out->buf = VK_NULL_HANDLE; return 0; }
    VkMemoryAllocateFlagsInfo afi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = bda ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0};
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = bda ? &afi : NULL, .allocationSize = mr.size, .memoryTypeIndex = mt};
    if (vk.vkAllocateMemory(V.dev, &ai, NULL, &out->mem) != VK_SUCCESS ||
        vk.vkBindBufferMemory(V.dev, out->buf, out->mem, 0) != VK_SUCCESS) {
        if (out->mem) vk.vkFreeMemory(V.dev, out->mem, NULL);
        vk.vkDestroyBuffer(V.dev, out->buf, NULL);
        memset(out, 0, sizeof *out);
        return 0;
    }
    if (map && vk.vkMapMemory(V.dev, out->mem, 0, sz, 0, &out->mapped) != VK_SUCCESS) {
        vk.vkFreeMemory(V.dev, out->mem, NULL);
        vk.vkDestroyBuffer(V.dev, out->buf, NULL);
        memset(out, 0, sizeof *out);
        return 0;
    }
    if (bda) {
        VkBufferDeviceAddressInfo bdi = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = out->buf};
        out->addr = vk.vkGetBufferDeviceAddress(V.dev, &bdi);
    }
    out->size = sz;
    return 1;
}

static void buf_free(f4_buf *b) {
    if (!b->buf && !b->mem) return;
    if (b->mapped && b->mem) vk.vkUnmapMemory(V.dev, b->mem);
    if (b->buf) vk.vkDestroyBuffer(V.dev, b->buf, NULL);
    if (b->mem) vk.vkFreeMemory(V.dev, b->mem, NULL);
    memset(b, 0, sizeof *b);
}

static int img_make(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, f4_img *out) {
    memset(out, 0, sizeof *out);
    VkImageCreateInfo ici = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = fmt, .extent = {w, h, 1}, .mipLevels = 1,
                             .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage,
                             .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    if (vk.vkCreateImage(V.dev, &ici, NULL, &out->img) != VK_SUCCESS) return 0;
    VkMemoryRequirements mr;
    vk.vkGetImageMemoryRequirements(V.dev, out->img, &mr);
    uint32_t mt = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    if (mt == UINT32_MAX) { vk.vkDestroyImage(V.dev, out->img, NULL); out->img = VK_NULL_HANDLE; return 0; }
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = mt};
    if (vk.vkAllocateMemory(V.dev, &ai, NULL, &out->mem) != VK_SUCCESS ||
        vk.vkBindImageMemory(V.dev, out->img, out->mem, 0) != VK_SUCCESS) {
        if (out->mem) vk.vkFreeMemory(V.dev, out->mem, NULL);
        vk.vkDestroyImage(V.dev, out->img, NULL);
        memset(out, 0, sizeof *out);
        return 0;
    }
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = out->img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vk.vkCreateImageView(V.dev, &vi, NULL, &out->view) != VK_SUCCESS) {
        vk.vkFreeMemory(V.dev, out->mem, NULL);
        vk.vkDestroyImage(V.dev, out->img, NULL);
        memset(out, 0, sizeof *out);
        return 0;
    }
    return 1;
}

static void img_free(f4_img *im) {
    if (im->view) vk.vkDestroyImageView(V.dev, im->view, NULL);
    if (im->img) vk.vkDestroyImage(V.dev, im->img, NULL);
    if (im->mem) vk.vkFreeMemory(V.dev, im->mem, NULL);
    memset(im, 0, sizeof *im);
}

// Keep the original K2 available for other sizes, unsupported jitter and live A/B.
// Compare the exact loaded asset before enabling a specialization of its math.
static VkPipeline make_compute_pipe_ex(const char *path, int pin_w64, int try_plx, int *plx_out,
                                       const astra_k2_plan_t *specialize, int *lost) {
    if (plx_out) *plx_out = 0;
    size_t sz = 0;
    uint8_t *bytes = load_file_bytes(path, &sz);
    if (!bytes || (sz & 3u)) { free(bytes); VRED_ONCE("FSR4 NPU: cannot load SPIR-V %s", path); return VK_NULL_HANDLE; }
    if (specialize) {
        uint8_t digest[32] = {0};
        if (sz == 109368u) plat_sha256(bytes, sz, digest);
        free(bytes);
        if (memcmp(digest, astra_k2_sha, sizeof digest)) return VK_NULL_HANDLE;
        bytes = (uint8_t *)astra_k2_build(specialize, &sz);
        if (!bytes) return VK_NULL_HANDLE;
    }
    if (try_plx) {
        size_t psz = 0;
        uint8_t *patched = apply_plx_splice(bytes, sz, &psz);
        if (patched) {
            free(bytes);
            bytes = patched;
            sz = psz;
            if (plx_out) *plx_out = 1;
        }
    }

    PFN_vkCreateShaderModule raw_csm = (PFN_vkCreateShaderModule)vk.vkGetDeviceProcAddr(V.dev, "vkCreateShaderModule");
    PFN_vkDestroyShaderModule raw_dsm = (PFN_vkDestroyShaderModule)vk.vkGetDeviceProcAddr(V.dev, "vkDestroyShaderModule");
    if (!raw_csm) raw_csm = vk.vkCreateShaderModule;
    if (!raw_dsm) raw_dsm = vk.vkDestroyShaderModule;

    VkShaderModuleCreateInfo smi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = (const uint32_t *)bytes};
    VkShaderModule mod = VK_NULL_HANDLE;
    uint64_t fp = vka_fp_host(NULL);
    VkResult r = raw_csm(V.dev, &smi, NULL, &mod);
    vka_fp_back(fp);
    free(bytes);
    if (lost && r == VK_ERROR_DEVICE_LOST) *lost = 1;
    if (specialize && (r != VK_SUCCESS || !mod)) return VK_NULL_HANDLE;
    if (r != VK_SUCCESS || !mod) { VRED_ONCE("FSR4 NPU: vkCreateShaderModule(%s) %d", path, r); return VK_NULL_HANDLE; }

    int use_w64 = pin_w64 && (V.subgroup_req_stages & VK_SHADER_STAGE_COMPUTE_BIT) && V.subgroup_min <= 64u && V.subgroup_max >= 64u;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo w64 = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = 64u};
    VkComputePipelineCreateInfo ci = {
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
        .stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, use_w64 ? &w64 : NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", NULL},
        .layout = F.pipe_lay,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    r = vk.vkCreateComputePipelines(V.dev, VK_NULL_HANDLE, 1, &ci, NULL, &pipe);
    raw_dsm(V.dev, mod, NULL);
    if (lost && r == VK_ERROR_DEVICE_LOST) *lost = 1;
    if (specialize && r != VK_SUCCESS) {
        if (pipe) vk.vkDestroyPipeline(V.dev, pipe, NULL);
        return VK_NULL_HANDLE;
    }
    if (r != VK_SUCCESS) { VRED_ONCE("FSR4 NPU: vkCreateComputePipelines(%s) %d", path, r); return VK_NULL_HANDLE; }
    return pipe;
}

static VkPipeline make_compute_pipe(const char *path, int pin_w64, int try_plx, int *plx_out) {
    return make_compute_pipe_ex(path, pin_w64, try_plx, plx_out, NULL, NULL);
}

static VkPipeline astra_k2_pick(const f4_preset *p, const f4_consts *k) {
    VkPipeline chosen = VK_NULL_HANDLE;
    if (VKA_ENVF("DM_VK_ASTRA_K2", 1) == 1.0) {
        for (int i = 0; i < p->n_astra; i++) {
            if (p->p_astra[i] && astra_k2_eligible(&p->astra[i], k)) {
                chosen = p->p_astra[i];
                break;
            }
        }
    }
    int active = chosen != VK_NULL_HANDLE;
    static _Thread_local int previous = -1;
    static _Thread_local uint32_t prev_rw, prev_rh;
    static _Thread_local unsigned changes;
    if ((active != previous || k->width_lr != prev_rw || k->height_lr != prev_rh) && changes < 32u) {
        VLOG("DM_VK_ASTRA_K2: %d (%ux%u -> %ux%u, timeline)", active, k->width_lr, k->height_lr, k->width, k->height);
        previous = active;
        prev_rw = k->width_lr;
        prev_rh = k->height_lr;
        ++changes;
    }
    return active ? chosen : p->p_k2;
}

static void write_buf_desc(int slot, uint32_t idx, const f4_buf *b) {
    VkDescriptorAddressInfoEXT ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, .address = b->addr, .range = b->size};
    VkDescriptorGetInfoEXT di = {VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .data = {.pStorageBuffer = &ai}};
    VkDeviceSize off = F.dsl_offs[2] + (VkDeviceSize)idx * F.mut_stride;
    vk.vkGetDescriptorEXT(V.dev, &di, F.db_props.storageBufferDescriptorSize, (uint8_t *)F.desc_buf[slot][2].mapped + off);
}

static void write_img_desc(int slot, uint32_t idx, VkDescriptorType type, VkImageView view) {
    VkDescriptorImageInfo ii = {.imageView = view, .imageLayout = type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorGetInfoEXT di = {VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT, .type = type};
    size_t sz = type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ? F.db_props.sampledImageDescriptorSize : F.db_props.storageImageDescriptorSize;
    if (type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE) di.data.pSampledImage = &ii;
    else di.data.pStorageImage = &ii;
    VkDeviceSize off = F.dsl_offs[1] + (VkDeviceSize)idx * F.mut_stride;
    vk.vkGetDescriptorEXT(V.dev, &di, sz, (uint8_t *)F.desc_buf[slot][1].mapped + off);
}

static void img_bar2(VkCommandBuffer cb, VkImage img, VkImageAspectFlags asp, VkImageLayout old_l, VkImageLayout new_l,
                     VkPipelineStageFlags2 src_s, VkAccessFlags2 src_a, VkPipelineStageFlags2 dst_s, VkAccessFlags2 dst_a) {
    VkImageMemoryBarrier2 b = {
        VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
        .srcStageMask = src_s, .srcAccessMask = src_a,
        .dstStageMask = dst_s, .dstAccessMask = dst_a,
        .oldLayout = old_l, .newLayout = new_l,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = img,
        .subresourceRange = {asp, 0, 1, 0, 1},
    };
    VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vk.vkCmdPipelineBarrier2(cb, &dep);
}

static void mem_bar2(VkCommandBuffer cb, VkPipelineStageFlags2 src_s, VkAccessFlags2 src_a, VkPipelineStageFlags2 dst_s, VkAccessFlags2 dst_a) {
    VkMemoryBarrier2 b = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = src_s, .srcAccessMask = src_a, .dstStageMask = dst_s, .dstAccessMask = dst_a};
    VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &b};
    vk.vkCmdPipelineBarrier2(cb, &dep);
}

// Each QNN evaluation uses the input and output regions of one slot. Both
// ranges leave Vulkan before graphExecute and both return after it completes.
static void tensor_foreign_bar2(VkCommandBuffer cb, int slot, int narrow, int release) {
    VkBufferMemoryBarrier2 b[2];
    unsigned count = narrow ? 2u : 1u;
    for (unsigned i = 0; i < count; i++) {
        VkDeviceSize off = 0, sz = F.spec.ahb_bytes;
        if (narrow) {
            off = i == 0 ? (VkDeviceSize)slot * F.spec.in_slot_bytes
                         : (VkDeviceSize)2u * F.spec.in_slot_bytes + (VkDeviceSize)slot * F.spec.out_slot_bytes;
            sz = i == 0 ? F.spec.in_slot_bytes : F.spec.out_slot_bytes;
        }
        b[i] = (VkBufferMemoryBarrier2) {
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = release ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
            .srcAccessMask = release ? VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT : 0,
            .dstStageMask = release ? VK_PIPELINE_STAGE_2_NONE : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = release ? 0 : VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .srcQueueFamilyIndex = release ? V.qf : VK_QUEUE_FAMILY_FOREIGN_EXT,
            .dstQueueFamilyIndex = release ? VK_QUEUE_FAMILY_FOREIGN_EXT : V.qf,
            .buffer = F.zc_buf.buf,
            .offset = off,
            .size = sz,
        };
    }
    VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .bufferMemoryBarrierCount = count, .pBufferMemoryBarriers = b};
    vk.vkCmdPipelineBarrier2(cb, &dep);
}

static int ensure_preset(int preset, uint32_t rw, uint32_t rh) {
    f4_preset *p = &F.presets[preset];
    if (p->ready) return 1;
    if (p->failed) return 0;

    if (!vka_fsr4_qnn_load_preset(F.qnn, preset)) { p->failed = 1; return 0; }

    const char *sub = (preset == VKA_FSR4_PRESET_ULTRAPERF) ? "ultraperf" : "performance";
    char path[600];
    snprintf(path, sizeof path, "%s/1080/%s/initializers.bin", F.dir, sub);
    size_t isz = 0;
    uint8_t *ib = load_file_bytes(path, &isz);
    if (!ib || !buf_make(isz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1, 1, &p->init_buf)) {
        free(ib);
        VRED_ONCE("FSR4 NPU: initializers buffer failed (%s)", path);
        p->failed = 1;
        return 0;
    }
    memcpy(p->init_buf.mapped, ib, isz);
    free(ib);

    snprintf(path, sizeof path, "%s/1080/%s/pass-00.spv", F.dir, sub);
    p->p_exp = make_compute_pipe(path, 0, 0, NULL);
    snprintf(path, sizeof path, "%s/1080/%s/pass-01-npu.spv", F.dir, sub);
    int plx = 0;
    p->p_pre = make_compute_pipe(path, 1, F.skip_x0, &plx);
    snprintf(path, sizeof path, "%s/1080/%s/pass-28.spv", F.dir, sub);
    p->p_k2 = make_compute_pipe(path, 0, 0, NULL);
    int lost = 0;
    p->n_astra = 0;
    if (p->p_exp && p->p_pre && p->p_k2 && preset == VKA_FSR4_PRESET_ULTRAPERF &&
        (F.spec.id == VKA_FSR4_GRAPH_P26_1080 || F.spec.id == VKA_FSR4_GRAPH_P26_720) &&
        V.driver_id == VK_DRIVER_ID_MESA_TURNIP &&
        (V.props.deviceID & 0xffffff00u) == 0x44050000u) {
        astra_drs_cfg_t drs_cfg;
        int drs_on = nvn_dlss_drs_cfg(&drs_cfg);
        int nwant = drs_on ? drs_cfg.nsteps : 1;
        for (int i = 0; i < nwant && i < ASTRA_DRS_MAX_STEPS && !lost; i++) {
            uint32_t sw = drs_on ? drs_cfg.step_w[i] : rw;
            uint32_t sh = drs_on ? drs_cfg.step_h[i] : rh;
            astra_k2_plan_t plan;
            if (!astra_k2_plan(F.spec.uw, F.spec.uh, sw, sh, &plan)) continue;
            if (plan.pitch * plan.pitch * 16u > V.props.limits.maxComputeSharedMemorySize) continue;
            VkPipeline pipe = make_compute_pipe_ex(path, 0, 0, NULL, &plan, &lost);
            if (lost) {
                VRED_ONCE("FSR4 NPU: DEVICE_LOST compiling ASTRA K2");
            } else if (pipe) {
                p->astra[p->n_astra] = plan;
                p->p_astra[p->n_astra] = pipe;
                p->n_astra++;
            }
        }
        if (!lost && !p->n_astra) { VLOG("ASTRA K2 unavailable, using original P26"); }
    }
    if (lost || !p->p_exp || !p->p_pre || !p->p_k2) {
        for (int i = 0; i < p->n_astra; i++)
            if (p->p_astra[i]) vk.vkDestroyPipeline(V.dev, p->p_astra[i], NULL);
        p->n_astra = 0;
        memset(p->p_astra, 0, sizeof p->p_astra);
        if (p->p_exp) vk.vkDestroyPipeline(V.dev, p->p_exp, NULL);
        if (p->p_pre) vk.vkDestroyPipeline(V.dev, p->p_pre, NULL);
        if (p->p_k2) vk.vkDestroyPipeline(V.dev, p->p_k2, NULL);
        p->p_exp = p->p_pre = p->p_k2 = VK_NULL_HANDLE;
        buf_free(&p->init_buf);
        p->failed = 1;
        return 0;
    }

    F.plx_active = plx;
    p->ready = 1;
    VLOG("FSR4 NPU: Vulkan preset %s compiled (%d compute pipelines, astra_k2=%d, init=%zu B, plx_skip_x0=%d)",
         sub, 3 + p->n_astra, p->n_astra, isz, plx);
    return 1;
}

static int drain_event_slots(int wait_gpu);

static void f4_cleanup(void) {
    stop_npu_worker();
    if (F.defer.active) {
        if (F.defer.src) vka_tex_drop(F.defer.src);
        if (F.defer.dst) vka_tex_drop(F.defer.dst);
        if (F.defer.depth) vka_tex_drop(F.defer.depth);
        if (F.defer.motion) vka_tex_drop(F.defer.motion);
        memset(&F.defer, 0, sizeof F.defer);
    }
    if (F.defer_pool) {
        vk.vkDestroyCommandPool(V.dev, F.defer_pool, NULL);
        F.defer_pool = VK_NULL_HANDLE;
        F.k2_cb[0] = F.k2_cb[1] = VK_NULL_HANDLE;
    }
    if (f4_post.pool) {
        stop_post_worker();
        vk.vkDestroyCommandPool(V.dev, f4_post.pool, NULL);
        f4_post.pool = VK_NULL_HANDLE;
        f4_post.cb = VK_NULL_HANDLE;
    }
    for (int i = 0; i < 2; i++) {
        if (F.presets[i].p_exp) vk.vkDestroyPipeline(V.dev, F.presets[i].p_exp, NULL);
        if (F.presets[i].p_pre) vk.vkDestroyPipeline(V.dev, F.presets[i].p_pre, NULL);
        for (int j = 0; j < ASTRA_DRS_MAX_STEPS; j++)
            if (F.presets[i].p_astra[j]) vk.vkDestroyPipeline(V.dev, F.presets[i].p_astra[j], NULL);
        if (F.presets[i].p_k2) vk.vkDestroyPipeline(V.dev, F.presets[i].p_k2, NULL);
        buf_free(&F.presets[i].init_buf);
        memset(&F.presets[i], 0, sizeof F.presets[i]);
        img_free(&F.color_copy[i]);
        F.color_copy_w[i] = F.color_copy_h[i] = 0;
        F.color_copy_fmt[i] = VK_FORMAT_UNDEFINED;
        F.color_copy_inited[i] = 0;
        memset(&F.pipe_meta[i], 0, sizeof F.pipe_meta[i]);
        F.slot_retire_fence[i] = 0;
    }
    if (F.npu_sem && vk.vkDestroySemaphore) {
        vk.vkDestroySemaphore(V.dev, F.npu_sem, NULL);
        F.npu_sem = VK_NULL_HANDLE;
    }
    vka_exec_clear_fsr4_wait(VK_NULL_HANDLE);
    vka_fsr4_sync_reset();
    buf_free(&F.retire_buf);
    F.ev_ready = 0;
    F.ev_mode_active = 0;
    F.npu_seq = 0;
    f4_npu.last_signaled = 0;
    img_free(&F.img_hist);
    img_free(&F.img_reproj);
    img_free(&F.img_recurrent);
    img_free(&F.img_out);
    img_free(&F.img_exp_out);
    img_free(&F.img_exp_at);
    img_free(&F.img_exp_mip);
    for (unsigned s = 0; s < F4_CPU_SLOTS; s++) {
        for (int b = 0; b < 3; b++) buf_free(&F.desc_buf[s][b]);
        buf_free(&F.const_buf[s]);
        F.last_preset_slot[s] = -1;
        F.cpu_retire_fence[s] = 0;
    }
    F.imgs_inited = 0;
    F.imgs_post_layout = 0;
    F.exp_out_sro = 0;
    F.last_preset = -1;
    F.last_rw = F.last_rh = F.last_ow = F.last_oh = 0;
    buf_free(&F.scratch_buf);
    if (F.fence) { vk.vkDestroyFence(V.dev, F.fence, NULL); F.fence = VK_NULL_HANDLE; }
    if (F.pipe_lay) { vk.vkDestroyPipelineLayout(V.dev, F.pipe_lay, NULL); F.pipe_lay = VK_NULL_HANDLE; }
    for (int i = 0; i < 4; i++) {
        if (F.dsl[i]) { vk.vkDestroyDescriptorSetLayout(V.dev, F.dsl[i], NULL); F.dsl[i] = VK_NULL_HANDLE; }
    }
    if (F.sampler) { vk.vkDestroySampler(V.dev, F.sampler, NULL); F.sampler = VK_NULL_HANDLE; }
    buf_free(&F.zc_buf);
    if (F.qnn) { vka_fsr4_qnn_free(F.qnn); F.qnn = NULL; }
}

void vka_fsr4_deactivate(void) {
    if (F.defer.active) vka_exec_defer_flush();
    if (F.state != 1) return;
    int retired = 1;
    if (F.ev_mode_active) {
        retired = drain_event_slots(1);
    } else if (F.post_pending) {
        retired = vka_part_split_sync(F.fence);
    }
    if (!retired) {
        // The failed wait cannot establish that the submitted objects retired.
        stop_npu_worker();
        stop_post_worker();
        F.state = -1;
        return;
    }
    f4_cleanup();
    memset(&F, 0, sizeof F);
}

static void init_slot_constants(int s) {
    static const uint32_t k_div[17] = {2, 1, 2, 2, 4, 4, 4, 8, 8, 8, 4, 4, 2, 2, 1, 1, 1};
    uint32_t tensors[17][4];
    memset(tensors, 0, sizeof tensors);
    for (int i = 0; i < 17; i++) {
        tensors[i][0] = round_up(F.spec.uw, 8u) / k_div[i];
        tensors[i][1] = round_up(F.spec.uh, 8u) / k_div[i];
    }
    uint8_t *cm = (uint8_t *)F.const_buf[s].mapped;
    memset(cm, 0, F4_CONST_BYTES);
    memcpy(cm + 1024, tensors, sizeof tensors);

    write_img_desc(s, 12u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, F.img_hist.view);
    write_img_desc(s, 16u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, F.img_recurrent.view);
    write_img_desc(s, 29u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, F.img_exp_out.view);
    write_img_desc(s, 3u,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, F.img_reproj.view);

    write_img_desc(s, 72u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, F.img_reproj.view);
    write_img_desc(s, 80u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, F.img_exp_out.view);
    write_img_desc(s, 52u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, F.img_hist.view);
    write_img_desc(s, 53u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, F.img_out.view);
    write_img_desc(s, 57u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, F.img_recurrent.view);

    write_img_desc(s, 90u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, F.img_exp_at.view);
    write_img_desc(s, 91u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, F.img_exp_mip.view);
    write_img_desc(s, 92u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, F.img_exp_out.view);
}

static int f4_ready(int initial_preset, uint32_t ow, uint32_t oh, uint32_t input_w, uint32_t input_h) {
    if (F.state > 0) return ensure_preset(initial_preset, input_w, input_h);
    if (F.state < 0) return 0;

    if (!V.desc_buf || !V.mut_desc || !V.ext_ahb || !V.qf_foreign || !V.bda || !V.f16 || !V.int_dot || !V.sync2 ||
        !V.fsr4_shader_types ||
        !vk.vkCmdBindDescriptorBuffersEXT || !vk.vkCmdSetDescriptorBufferOffsetsEXT ||
        !vk.vkCmdBindDescriptorBufferEmbeddedSamplersEXT || !vk.vkGetDescriptorSetLayoutSizeEXT ||
        !vk.vkGetDescriptorSetLayoutBindingOffsetEXT || !vk.vkGetDescriptorEXT ||
        !vk.vkGetAndroidHardwareBufferPropertiesANDROID || !vk.vkCmdPipelineBarrier2) {
        VLOG("FSR4 NPU: Vulkan extensions/features unavailable (db=%d mut=%d ahb=%d foreign=%d bda=%d f16=%d dot=%d sync2=%d shader types=%d)",
             V.desc_buf, V.mut_desc, V.ext_ahb, V.qf_foreign, V.bda, V.f16, V.int_dot, V.sync2, V.fsr4_shader_types);
        F.state = -1;
        return 0;
    }
    F.last_preset = -1;

    const char *dir = getenv("DM_FSR4_DIR");
    if (!dir || !*dir) {
        VLOG("FSR4 NPU: DM_FSR4_DIR is not set; falling back to Snapdragon GSR2");
        F.state = -1;
        return 0;
    }
    snprintf(F.dir, sizeof F.dir, "%s", dir);

    char gstr[32] = "";
    int has_graph = vka_env_str("DM_VK_FSR4_GRAPH", gstr, sizeof gstr) && gstr[0];
    int graph_id = has_graph ? vka_fsr4_parse_graph(gstr)
                             : (dlss_scale_is_720_out(ow, oh) ? VKA_FSR4_GRAPH_P26_720 : VKA_FSR4_GRAPH_LEGACY_1080);
    F.spec = *vka_fsr4_graph_info(graph_id);
    F.skip_x0 = VKA_ENV("DM_VK_FSR4_SKIP_X0", 0) ? 1 : 0;
    F.plx_active = 0;

    char pwr[32] = "balanced";
    if (!vka_env_str("DM_VK_FSR4_POWER", pwr, sizeof pwr)) strcpy(pwr, "balanced");
    F.qnn = vka_fsr4_qnn_init(F.dir, initial_preset, F.spec.id, pwr);
    if (!F.qnn) { F.state = -1; return 0; }

    struct AHardwareBuffer *ahb = (struct AHardwareBuffer *)vka_fsr4_qnn_ahb(F.qnn);
    VkAndroidHardwareBufferPropertiesANDROID ap = {VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID};
    if (!ahb || vk.vkGetAndroidHardwareBufferPropertiesANDROID(V.dev, ahb, &ap) != VK_SUCCESS) {
        VRED_ONCE("FSR4 NPU: vkGetAndroidHardwareBufferPropertiesANDROID failed");
        f4_cleanup(); F.state = -1; return 0;
    }

    VkExternalMemoryBufferCreateInfo emb = {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO, .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID};
    VkBufferCreateInfo zbi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &emb, .size = F.spec.ahb_bytes,
                              .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                              .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    if (vk.vkCreateBuffer(V.dev, &zbi, NULL, &F.zc_buf.buf) != VK_SUCCESS) {
        VRED_ONCE("FSR4 NPU: zero-copy VkBuffer create failed");
        f4_cleanup(); F.state = -1; return 0;
    }
    VkMemoryRequirements mr;
    vk.vkGetBufferMemoryRequirements(V.dev, F.zc_buf.buf, &mr);
    uint32_t bits = ap.memoryTypeBits & mr.memoryTypeBits;
    uint32_t mt = mem_type_pick(bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryDedicatedAllocateInfo dai = {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, .buffer = F.zc_buf.buf};
    VkImportAndroidHardwareBufferInfoANDROID ia = {VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID, .pNext = &dai, .buffer = ahb};
    VkMemoryAllocateFlagsInfo afi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .pNext = &ia, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
    VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &afi, .allocationSize = ap.allocationSize, .memoryTypeIndex = mt};
    if (mt == UINT32_MAX || vk.vkAllocateMemory(V.dev, &mai, NULL, &F.zc_buf.mem) != VK_SUCCESS ||
        vk.vkBindBufferMemory(V.dev, F.zc_buf.buf, F.zc_buf.mem, 0) != VK_SUCCESS) {
        VRED_ONCE("FSR4 NPU: zero-copy AHB import/bind failed");
        f4_cleanup(); F.state = -1; return 0;
    }
    VkBufferDeviceAddressInfo bdi = {VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = F.zc_buf.buf};
    F.zc_buf.addr = vk.vkGetBufferDeviceAddress(V.dev, &bdi);
    if (!F.zc_buf.addr) {
        VRED_ONCE("FSR4 NPU: imported AHB has no buffer device address");
        f4_cleanup(); F.state = -1; return 0;
    }
    F.zc_buf.size = F.spec.ahb_bytes;

    VkSamplerCreateInfo si = {
        VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
        .magFilter = VK_FILTER_LINEAR, .minFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .maxAnisotropy = 16.0f, .compareOp = VK_COMPARE_OP_NEVER, .maxLod = FLT_MAX, .borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK,
    };
    if (vk.vkCreateSampler(V.dev, &si, NULL, &F.sampler) != VK_SUCCESS) {
        f4_cleanup(); F.state = -1; return 0;
    }

    static const VkDescriptorType mut_types[6] = {
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
    };
    const VkMutableDescriptorTypeListEXT mut_list = {6, mut_types};
    const VkDescriptorBindingFlags var_flag = VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;

    {
        VkDescriptorSetLayoutBinding b0 = {0, VK_DESCRIPTOR_TYPE_SAMPLER, F4_DESC_COUNT, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
        VkDescriptorSetLayoutBindingFlagsCreateInfo bf = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, .bindingCount = 1, .pBindingFlags = &var_flag};
        VkDescriptorSetLayoutCreateInfo dci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .pNext = &bf, .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, .bindingCount = 1, .pBindings = &b0};
        if (vk.vkCreateDescriptorSetLayout(V.dev, &dci, NULL, &F.dsl[0]) != VK_SUCCESS) { f4_cleanup(); F.state = -1; return 0; }
    }
    {
        VkDescriptorSetLayoutBinding bs[2] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
            {1, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, F4_DESC_COUNT, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        };
        VkDescriptorBindingFlags fls[2] = {0, var_flag};
        VkMutableDescriptorTypeListEXT lists[2] = {{0, NULL}, mut_list};
        VkMutableDescriptorTypeCreateInfoEXT mtc = {VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT, .mutableDescriptorTypeListCount = 2, .pMutableDescriptorTypeLists = lists};
        VkDescriptorSetLayoutBindingFlagsCreateInfo bf = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, .pNext = &mtc, .bindingCount = 2, .pBindingFlags = fls};
        VkDescriptorSetLayoutCreateInfo dci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .pNext = &bf, .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, .bindingCount = 2, .pBindings = bs};
        if (vk.vkCreateDescriptorSetLayout(V.dev, &dci, NULL, &F.dsl[1]) != VK_SUCCESS) { f4_cleanup(); F.state = -1; return 0; }
    }
    {
        VkDescriptorSetLayoutBinding b0 = {0, VK_DESCRIPTOR_TYPE_MUTABLE_EXT, F4_DESC_COUNT, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
        VkMutableDescriptorTypeCreateInfoEXT mtc = {VK_STRUCTURE_TYPE_MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT, .mutableDescriptorTypeListCount = 1, .pMutableDescriptorTypeLists = &mut_list};
        VkDescriptorSetLayoutBindingFlagsCreateInfo bf = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, .pNext = &mtc, .bindingCount = 1, .pBindingFlags = &var_flag};
        VkDescriptorSetLayoutCreateInfo dci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .pNext = &bf, .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, .bindingCount = 1, .pBindings = &b0};
        if (vk.vkCreateDescriptorSetLayout(V.dev, &dci, NULL, &F.dsl[2]) != VK_SUCCESS) { f4_cleanup(); F.state = -1; return 0; }
    }
    {
        VkDescriptorSetLayoutBinding b0 = {0, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, &F.sampler};
        VkDescriptorSetLayoutCreateInfo dci = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                               .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT | VK_DESCRIPTOR_SET_LAYOUT_CREATE_EMBEDDED_IMMUTABLE_SAMPLERS_BIT_EXT,
                                               .bindingCount = 1, .pBindings = &b0};
        if (vk.vkCreateDescriptorSetLayout(V.dev, &dci, NULL, &F.dsl[3]) != VK_SUCCESS) { f4_cleanup(); F.state = -1; return 0; }
    }
    {
        VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 24};
        VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 4, .pSetLayouts = F.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
        if (vk.vkCreatePipelineLayout(V.dev, &pli, NULL, &F.pipe_lay) != VK_SUCCESS) { f4_cleanup(); F.state = -1; return 0; }
    }

    F.db_props = (VkPhysicalDeviceDescriptorBufferPropertiesEXT){VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT};
    VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &F.db_props};
    vk.vkGetPhysicalDeviceProperties2(V.pd, &p2);
    static const uint32_t db_bind[3] = {0, 1, 0};
    for (int i = 0; i < 3; i++) {
        vk.vkGetDescriptorSetLayoutSizeEXT(V.dev, F.dsl[i], &F.dsl_sizes[i]);
        vk.vkGetDescriptorSetLayoutBindingOffsetEXT(V.dev, F.dsl[i], db_bind[i], &F.dsl_offs[i]);
    }
    VkDeviceSize m = F.db_props.uniformBufferDescriptorSize;
    if (F.db_props.storageBufferDescriptorSize > m) m = F.db_props.storageBufferDescriptorSize;
    if (F.db_props.sampledImageDescriptorSize > m) m = F.db_props.sampledImageDescriptorSize;
    if (F.db_props.storageImageDescriptorSize > m) m = F.db_props.storageImageDescriptorSize;
    if (F.db_props.uniformTexelBufferDescriptorSize > m) m = F.db_props.uniformTexelBufferDescriptorSize;
    if (F.db_props.storageTexelBufferDescriptorSize > m) m = F.db_props.storageTexelBufferDescriptorSize;
    F.mut_stride = m;

    const VkMemoryPropertyFlags hvc = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (unsigned s = 0; s < F4_CPU_SLOTS; s++) {
        for (int b = 0; b < 3; b++) {
            VkBufferUsageFlags u = b == 0 ? VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT : VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT;
            if (!buf_make(F.dsl_sizes[b], u, hvc, 1, 1, &F.desc_buf[s][b])) { f4_cleanup(); F.state = -1; return 0; }
            memset(F.desc_buf[s][b].mapped, 0, F.dsl_sizes[b]);
        }
        if (!buf_make(F4_CONST_BYTES, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hvc, 1, 1, &F.const_buf[s])) {
            f4_cleanup(); F.state = -1; return 0;
        }
        F.last_preset_slot[s] = -1;
        F.cpu_retire_fence[s] = 0;
    }
    if (!ensure_preset(initial_preset, input_w, input_h)) { f4_cleanup(); F.state = -1; return 0; }

    VkDeviceSize scratch_sz = F.plx_active ? F4_SCRATCH_PLX_BYTES : F4_SCRATCH_BYTES;
    if (!buf_make(scratch_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, 0, &F.scratch_buf)) {
        f4_cleanup(); F.state = -1; return 0;
    }
    for (unsigned s = 0; s < F4_CPU_SLOTS; s++) {
        write_buf_desc((int)s, 11u, &F.scratch_buf);
        write_buf_desc((int)s, 62u, &F.scratch_buf);
    }

    VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vk.vkCreateFence(V.dev, &fci, NULL, &F.fence) != VK_SUCCESS) { f4_cleanup(); F.state = -1; return 0; }

    // Non-blocking host-signaled timeline semaphore handshake resources (Vulkan 1.2 core,
    // wait-before-signal; zero VkEvent -> compliant with VUID-vkSetEvent-event-09543 and
    // zero KGSL CP_WAIT_REG_MEM watchdog burn). Degrades cleanly to P26 fence path if unavailable.
    F.ev_ready = 0;
    if (vk.vkCreateSemaphore && vk.vkDestroySemaphore && vk.vkSignalSemaphore && vk.vkCmdFillBuffer) {
        if (buf_make(F4_RETIRE_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     hvc, 0, 1, &F.retire_buf)) {
            memset(F.retire_buf.mapped, 0, F4_RETIRE_BYTES);
            VkSemaphoreTypeCreateInfo tci = {
                VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
                .initialValue = 0u,
            };
            VkSemaphoreCreateInfo sci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &tci};
            if (vk.vkCreateSemaphore(V.dev, &sci, NULL, &F.npu_sem) == VK_SUCCESS) {
                F.npu_seq = 0;
                f4_npu.last_signaled = 0;
                vka_fsr4_sync_reset();
                F.ev_ready = 1;
            } else {
                F.npu_sem = VK_NULL_HANDLE;
                buf_free(&F.retire_buf);
            }
        }
    }

    const VkImageUsageFlags rw = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (!img_make(F.spec.uw, F.spec.uh, VK_FORMAT_R16G16B16A16_SFLOAT, rw, &F.img_hist) ||
        !img_make(F.spec.uw, F.spec.uh, VK_FORMAT_R16G16B16A16_SFLOAT, rw, &F.img_reproj) ||
        !img_make(F.spec.uw, F.spec.uh, VK_FORMAT_R8G8B8A8_UNORM, rw, &F.img_recurrent) ||
        !img_make(F.spec.uw, F.spec.uh, VK_FORMAT_R16G16B16A16_SFLOAT, rw, &F.img_out) ||
        !img_make(2u, 1u, VK_FORMAT_R32_SFLOAT, rw, &F.img_exp_out) ||
        !img_make(1u, 1u, VK_FORMAT_R32_UINT, rw, &F.img_exp_at) ||
        !img_make(div_up(F.spec.uw, 16u), div_up(F.spec.uh, 16u), VK_FORMAT_R32_SFLOAT, rw, &F.img_exp_mip)) {
        f4_cleanup(); F.state = -1; return 0;
    }

    for (unsigned s = 0; s < F4_CPU_SLOTS; s++) init_slot_constants((int)s);

    VkFormatProperties fp_src, fp_dst;
    vk.vkGetPhysicalDeviceFormatProperties(V.pd, VK_FORMAT_R16G16B16A16_SFLOAT, &fp_src);
    vk.vkGetPhysicalDeviceFormatProperties(V.pd, VK_FORMAT_B10G11R11_UFLOAT_PACK32, &fp_dst);
    F.blit_b10g11r11_ok =
        ((fp_src.optimalTilingFeatures & (VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) ==
         (VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) &&
        ((fp_dst.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0);

    F.state = 1;
    VLOG("FSR4 NPU: ready (graph=%s %ux%u, zc=0x%llx, scratch=%llu B, plx=%d, desc_buf, qf_foreign=%d, fast_blit_ok=%d, tl_sync=%d)",
         F.spec.tag, F.spec.uw, F.spec.uh, (unsigned long long)F.zc_buf.addr, (unsigned long long)scratch_sz,
         F.plx_active, V.qf_foreign, F.blit_b10g11r11_ok, F.ev_ready);
    return 1;
}

static void bind_descs(VkCommandBuffer cb, int slot) {
    VkDescriptorBufferBindingInfoEXT b[3];
    for (int i = 0; i < 3; i++) {
        b[i] = (VkDescriptorBufferBindingInfoEXT){
            VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT,
            .address = F.desc_buf[slot][i].addr,
            .usage = i == 0 ? VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT : VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT,
        };
    }
    vk.vkCmdBindDescriptorBuffersEXT(cb, 3, b);
    static const uint32_t idx[3] = {0, 1, 2};
    static const VkDeviceSize offs[3] = {0, 0, 0};
    vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, F.pipe_lay, 0, 3, idx, offs);
    vk.vkCmdBindDescriptorBufferEmbeddedSamplersEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, F.pipe_lay, 3);
}

static void f4_set_internal_layout(VkCommandBuffer cb, int want_post, int batch_bar) {
    if (F.imgs_post_layout == want_post) return;
    if (batch_bar) {
        VkImageMemoryBarrier2 bs[3];
        memset(bs, 0, sizeof bs);
        for (int i = 0; i < 3; i++) {
            bs[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            bs[i].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            bs[i].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            bs[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bs[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bs[i].subresourceRange = (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        }
        bs[0].image = F.img_hist.img;
        bs[1].image = F.img_recurrent.img;
        bs[2].image = F.img_reproj.img;
        if (want_post) {
            bs[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bs[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bs[0].srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            bs[0].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            bs[1].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bs[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bs[1].srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            bs[1].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            bs[2].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            bs[2].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bs[2].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            bs[2].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        } else {
            bs[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            bs[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bs[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            bs[0].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            bs[1].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            bs[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bs[1].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            bs[1].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            bs[2].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            bs[2].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            bs[2].srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            bs[2].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        }
        VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 3u, .pImageMemoryBarriers = bs};
        vk.vkCmdPipelineBarrier2(cb, &dep);
    } else if (want_post) {
        img_bar2(cb, F.img_hist.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        img_bar2(cb, F.img_recurrent.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        img_bar2(cb, F.img_reproj.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    } else {
        img_bar2(cb, F.img_hist.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        img_bar2(cb, F.img_recurrent.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        img_bar2(cb, F.img_reproj.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    }
    F.imgs_post_layout = want_post;
}

static void record_f4_post(VkCommandBuffer cb, const f4_post_job *job) {
    int slot = job->slot;
    int cs = job->cpu_slot;
    tensor_foreign_bar2(cb, slot, job->narrow, 0);
    f4_set_internal_layout(cb, 1, job->batch_bar);

    bind_descs(cb, cs);
    VkDeviceAddress out_addr = F.zc_buf.addr + (VkDeviceSize)2u * F.spec.in_slot_bytes + (VkDeviceSize)slot * F.spec.out_slot_bytes;
    VkDeviceAddress const_addr = F.const_buf[cs].addr;
    uint32_t push_k2[6] = {(uint32_t)const_addr, (uint32_t)(const_addr >> 32), 51u, 63u, (uint32_t)out_addr, (uint32_t)(out_addr >> 32)};
    vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, job->pipeline);
    vk.vkCmdPushConstants(cb, F.pipe_lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, push_k2);
    vk.vkCmdDispatch(cb, div_up(F.spec.uw, 32u), div_up(F.spec.uh, 32u), 1u);
}

static void *post_worker_main(void *unused) {
    (void)unused;
    pthread_setname_np(pthread_self(), "vk-fsr4-post");
    pthread_mutex_lock(&f4_post.mu);
    for (;;) {
        while (!f4_post.pending && !f4_post.stop)
            pthread_cond_wait(&f4_post.cv, &f4_post.mu);
        if (f4_post.stop) break;
        f4_post_job job = f4_post.job;
        VkCommandBuffer cb = f4_post.cb;
        pthread_mutex_unlock(&f4_post.mu);

        VkCommandBufferInheritanceInfo inh = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
        VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, .pInheritanceInfo = &inh};
        VkResult result = vk.vkBeginCommandBuffer(cb, &begin);
        if (result == VK_SUCCESS) {
            record_f4_post(cb, &job);
            result = vk.vkEndCommandBuffer(cb);
        }

        pthread_mutex_lock(&f4_post.mu);
        f4_post.result = result;
        f4_post.pending = 0;
        pthread_cond_signal(&f4_post.cv);
    }
    pthread_mutex_unlock(&f4_post.mu);
    return NULL;
}

static int start_post_job(const f4_post_job *job) {
    if (F.post_worker_disabled || !VKA_ENV("DM_VK_FSR4_POST_OVERLAP", 0)) return 0;
    if (!f4_post.pool) {
        VkCommandPoolCreateInfo pool = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = V.qf};
        if (!vk.vkCmdExecuteCommands || vk.vkCreateCommandPool(V.dev, &pool, NULL, &f4_post.pool) != VK_SUCCESS) {
            f4_post.pool = VK_NULL_HANDLE;
            F.post_worker_disabled = 1;
            return 0;
        }
        VkCommandBufferAllocateInfo alloc = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = f4_post.pool, .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY, .commandBufferCount = 1};
        f4_post.stop = 0;
        if (vk.vkAllocateCommandBuffers(V.dev, &alloc, &f4_post.cb) != VK_SUCCESS ||
            pthread_create(&f4_post.thread, NULL, post_worker_main, NULL)) {
            vk.vkDestroyCommandPool(V.dev, f4_post.pool, NULL);
            f4_post.pool = VK_NULL_HANDLE;
            f4_post.cb = VK_NULL_HANDLE;
            F.post_worker_disabled = 1;
            return 0;
        }
    }
    // The successful pre-QNN split drained earlier queue work. The secondary
    // from the preceding evaluation can now be implicitly reset by Begin.
    pthread_mutex_lock(&f4_post.mu);
    f4_post.job = *job;
    f4_post.pending = 1;
    pthread_cond_signal(&f4_post.cv);
    pthread_mutex_unlock(&f4_post.mu);
    return 1;
}

static int finish_post_job(void) {
    pthread_mutex_lock(&f4_post.mu);
    while (f4_post.pending)
        pthread_cond_wait(&f4_post.cv, &f4_post.mu);
    VkResult result = f4_post.result;
    pthread_mutex_unlock(&f4_post.mu);
    if (result == VK_SUCCESS) return 1;
    F.post_worker_disabled = 1;
    VLOG("FSR4 NPU: post recording returned %d, using inline recording", result);
    return 0;
}

static int qnn_and_record_post(VkCommandBuffer cb, int preset, const f4_post_job *job,
                              double *htp_ms, double *civac_ms, int *used_secondary) {
    int started = start_post_job(job);
    int qnn_ok = vka_fsr4_qnn_exec(F.qnn, preset, job->slot, htp_ms, civac_ms, 0);
    int recorded = started && finish_post_job();
    *used_secondary = 0;
    if (!qnn_ok) return 0;
    if (recorded) {
        // Only attach the recorded acquire and K2 after QNN and output CIVAC.
        vk.vkCmdExecuteCommands(cb, 1, &f4_post.cb);
        vka_dyn_invalidate();
        *used_secondary = 1;
    } else record_f4_post(cb, job);
    return 1;
}

static void *npu_worker_main(void *unused) {
    (void)unused;
    pthread_setname_np(pthread_self(), "vk-fsr4-npu");
    vka_fsr4_qnn *last_qnn = NULL;
    pthread_mutex_lock(&f4_npu.mu);
    for (;;) {
        while (!atomic_load_explicit(&f4_npu.stop, memory_order_acquire) && f4_npu.q_head == f4_npu.q_tail) {
            if (last_qnn && !f4_npu.htp_idle && VKA_ENV("DM_VK_FSR4_POWER_IDLE", 1)) {
                struct timespec dl;
                clock_gettime(CLOCK_REALTIME, &dl);
                int idle_ms = VKA_ENV("DM_VK_FSR4_POWER_IDLE_MS", 2000);
                if (idle_ms < 200) idle_ms = 200;
                uint64_t add_ns = (uint64_t)idle_ms * 1000000ull;
                dl.tv_sec += (time_t)(add_ns / 1000000000ull);
                dl.tv_nsec += (long)(add_ns % 1000000000ull);
                if (dl.tv_nsec >= 1000000000L) { dl.tv_sec++; dl.tv_nsec -= 1000000000L; }
                int rc = pthread_cond_timedwait(&f4_npu.cv, &f4_npu.mu, &dl);
                if (rc == ETIMEDOUT && !atomic_load_explicit(&f4_npu.stop, memory_order_acquire) && f4_npu.q_head == f4_npu.q_tail) {
                    vka_fsr4_qnn *iq = last_qnn;
                    pthread_mutex_unlock(&f4_npu.mu);
                    int prc = vka_fsr4_qnn_set_power(iq, "idle");
                    pthread_mutex_lock(&f4_npu.mu);
                    if (prc == 0) f4_npu.htp_idle = 1;
                }
            } else {
                pthread_cond_wait(&f4_npu.cv, &f4_npu.mu);
            }
        }
        if (atomic_load_explicit(&f4_npu.stop, memory_order_acquire)) {
            // Never signal timeline semaphores for unexecuted jobs (clean shutdown
            // drains all active jobs BEFORE stopping; fatal shutdown must not release
            // K2 onto unready/stale output tensors).
            while (f4_npu.q_head != f4_npu.q_tail) {
                f4_npu_job rem = f4_npu.q[f4_npu.q_head & 3u];
                f4_npu.q_head++;
                f4_npu.slots[rem.slot] = (f4_npu_result){.state = F4_NPU_FAILED, .waited = VK_ERROR_DEVICE_LOST};
            }
            atomic_store_explicit(&f4_npu.done_flag, 1, memory_order_release);
            pthread_cond_broadcast(&f4_npu.done_cv);
            break;
        }
        f4_npu_job job = f4_npu.q[f4_npu.q_head & 3u];
        f4_npu.q_head++;
        int was_idle = f4_npu.htp_idle;
        double ema_us = f4_npu.ema_k1_us;
        uint64_t last_sig = f4_npu.last_signaled;
        pthread_mutex_unlock(&f4_npu.mu);

        if (job.qnn) last_qnn = job.qnn;
        // Restore active HTP power profile BEFORE waiting for K1 so RPC latency overlaps GPU work.
        int restored_ok = 1;
        if (was_idle && job.qnn) {
            restored_ok = (vka_fsr4_qnn_set_power(job.qnn, NULL) == 0);
            if (restored_ok) {
                pthread_mutex_lock(&f4_npu.mu);
                f4_npu.htp_idle = 0;
                pthread_mutex_unlock(&f4_npu.mu);
            }
        }
        (void)restored_ok;

        f4_npu_result result = {0};
        int ok = 0;

        if (job.kind == F4_JOB_FENCE) {
            result.waited = vk.vkWaitForFences(V.dev, 1, &job.fence, VK_TRUE, vka_hang_ns());
            if (job.timing) result.prefix_ms = now_ms() - job.started_ms;
            if (!result.waited && !vka_hung()) {
                pthread_mutex_lock(&f4_npu.mu);
                f4_npu.slots[job.slot].state = F4_NPU_INFER;
                pthread_mutex_unlock(&f4_npu.mu);
                ok = vka_fsr4_qnn_exec(job.qnn, job.preset, job.slot, &result.htp_ms, job.timing ? &result.civac_ms : NULL, job.pipe30);
            }
            result.state = ok ? F4_NPU_DONE : F4_NPU_FAILED;
            pthread_mutex_lock(&f4_npu.mu);
            f4_npu.slots[job.slot] = result;
            atomic_store_explicit(&f4_npu.done_flag, 1, memory_order_release);
            pthread_cond_broadcast(&f4_npu.done_cv);
            pthread_cond_signal(&f4_npu.cv);
        } else {
            // Timeline-semaphore non-blocking path: wait on GPU retire_buf[slot] == (uint32_t)seq
            // using conservative asymmetric EMA sleep (capped 2.5 ms to prevent oversleep on load drops).
            int gpu_ready = 0;
            uint32_t seq32 = (uint32_t)job.seq;
            uint64_t hang_ms = vka_hang_ns() / 1000000ull;
            if (hang_ms < 200ull) hang_ms = 200ull;
            double w0 = now_ms();
            if (job.retire_ptr) {
                uint32_t cur = __atomic_load_n(&job.retire_ptr[job.slot], __ATOMIC_ACQUIRE);
                if ((int32_t)(cur - seq32) >= 0) {
                    gpu_ready = 1;
                } else {
                    if (ema_us >= 400.0 && !atomic_load_explicit(&f4_npu.stop, memory_order_acquire) && !vka_hung()) {
                        int64_t sleep_us = (int64_t)(ema_us * 0.50);
                        if (sleep_us < 100) sleep_us = 100;
                        if (sleep_us > 2500) sleep_us = 2500;
                        struct timespec st = {0, (long)(sleep_us * 1000LL)};
                        clock_nanosleep(CLOCK_MONOTONIC, 0, &st, NULL);
                    }
                    double spin_t0 = now_ms();
                    // In tl-pipe (pipe30 > 0), output is consumed by Frame N+1 (~20-30 ms later):
                    // keep the conservative 2.5 ms EMA cap intact (no oversleep on load drops),
                    // skip premature sched_yield() spin, and poll at 400 us instead of 100 us.
                    long poll_ns = job.pipe30 > 0 ? 400000L : 100000L;
                    for (;;) {
                        if (atomic_load_explicit(&f4_npu.stop, memory_order_acquire) || vka_hung()) break;
                        cur = __atomic_load_n(&job.retire_ptr[job.slot], __ATOMIC_ACQUIRE);
                        if ((int32_t)(cur - seq32) >= 0) {
                            gpu_ready = 1;
                            break;
                        }
                        double now = now_ms();
                        if ((now - w0) >= (double)hang_ms) break;
                        if (job.pipe30 == 0 && (now - spin_t0) < 0.15) {
                            sched_yield();
                        } else {
                            struct timespec st = {0, poll_ns};
                            clock_nanosleep(CLOCK_MONOTONIC, 0, &st, NULL);
                        }
                    }
                }
            }
            double w_ms = now_ms() - w0;
            if (job.timing) result.prefix_ms = now_ms() - job.started_ms;
            if (gpu_ready && !atomic_load_explicit(&f4_npu.stop, memory_order_acquire) && !vka_hung()) {
                double w_us = w_ms * 1000.0;
                if (w_us >= 50.0 && w_us <= 35000.0) {
                    // Asymmetric EMA: fast downward decay prevents oversleep when scene load drops.
                    if (ema_us <= 0.0) ema_us = w_us;
                    else if (w_us < ema_us) ema_us = 0.50 * ema_us + 0.50 * w_us;
                    else ema_us = 0.85 * ema_us + 0.15 * w_us;
                }
                pthread_mutex_lock(&f4_npu.mu);
                f4_npu.slots[job.slot].state = F4_NPU_INFER;
                f4_npu.ema_k1_us = ema_us;
                pthread_mutex_unlock(&f4_npu.mu);
                ok = vka_fsr4_qnn_exec(job.qnn, job.preset, job.slot, &result.htp_ms, job.timing ? &result.civac_ms : NULL, job.pipe30);
                if (!ok) {
                    // Valid K1 handoff followed by QNN failure: zero + cache-clean the output tensor
                    // before signaling so any already-submitted CB2 sees deterministic zeros, then
                    // fall back permanently to Snapdragon GSR2 on the next frame.
                    vka_fsr4_qnn_zero_out(job.qnn, job.slot);
                    atomic_store_explicit(&f4_npu.qnn_failed, 1, memory_order_release);
                }
                // Signal ONLY after a positive K1 handoff (success or deterministic zeroed fallback).
                signal_npu_sem(job.npu_sem, job.seq, &last_sig);
            } else {
                // K1 marker was NEVER observed (prefix timeout, device hung, or aborted stop):
                // NEVER signal CB2 onto unready/stale output. Declare device failure on timeout.
                int stopped = atomic_load_explicit(&f4_npu.stop, memory_order_acquire);
                result.waited = vka_hung() ? VK_ERROR_DEVICE_LOST : VK_TIMEOUT;
                if (!stopped && !vka_hung()) {
                    VRED_ONCE("FSR4 NPU: K1 prefix retire marker timed out after %.1f ms (slot=%d seq=%llu)",
                              w_ms, job.slot, (unsigned long long)job.seq);
                    atomic_store_explicit(&f4_npu.qnn_failed, 1, memory_order_release);
                    vka_render_failed("FSR4 NPU K1 prefix timeout", VK_ERROR_DEVICE_LOST);
                }
            }
            result.state = ok ? F4_NPU_DONE : F4_NPU_FAILED;
            pthread_mutex_lock(&f4_npu.mu);
            if (last_sig > f4_npu.last_signaled) f4_npu.last_signaled = last_sig;
            f4_npu.slots[job.slot] = result;
            atomic_store_explicit(&f4_npu.done_flag, 1, memory_order_release);
            pthread_cond_broadcast(&f4_npu.done_cv);
        }
    }
    pthread_mutex_unlock(&f4_npu.mu);
    return NULL;
}

static int npu_ensure_worker(void) {
    if (F.npu_worker_disabled) return 0;
    if (f4_npu.running) return 1;
    pthread_attr_t attr;
    if (pthread_attr_init(&attr)) {
        F.npu_worker_disabled = 1;
        return 0;
    }
    // Bound the additional host stack reservation for the vendor call.
    int err = pthread_attr_setstacksize(&attr, 2u << 20);
    if (!err) err = pthread_create(&f4_npu.thread, &attr, npu_worker_main, NULL);
    pthread_attr_destroy(&attr);
    if (err) {
        F.npu_worker_disabled = 1;
        VLOG("FSR4 NPU: worker startup failed (%d), using synchronous FSR4", err);
        return 0;
    }
    f4_npu.running = 1;
    return 1;
}

static int npu_worker_ready(int slot) {
    if (!VKA_ENV("DM_VK_FSR4_ASYNC", 0) || !npu_ensure_worker()) return 0;
    // Only replay posts jobs and moves IDLE/POST. A previous call joined its job.
    return f4_npu.slot < 0 && f4_npu.slots[slot].state == F4_NPU_IDLE;
}

static void npu_launch(int preset, int slot, int timing, double started_ms) {
    pthread_mutex_lock(&f4_npu.mu);
    atomic_store_explicit(&f4_npu.done_flag, 0, memory_order_release);
    f4_npu.slot = slot;
    f4_npu.slots[slot].state = F4_NPU_PREFIX;
    f4_npu.q[f4_npu.q_tail & 3u] = (f4_npu_job){
        .kind = F4_JOB_FENCE, .slot = slot, .preset = preset, .timing = timing,
        .fence = F.fence, .qnn = F.qnn, .started_ms = started_ms,
    };
    f4_npu.q_tail++;
    pthread_cond_signal(&f4_npu.cv);
    pthread_mutex_unlock(&f4_npu.mu);
}

static void npu_enqueue_event(int preset, int slot, uint64_t seq, int timing, double started_ms, int pipe30) {
    pthread_mutex_lock(&f4_npu.mu);
    f4_npu.slots[slot].state = F4_NPU_PREFIX;
    f4_npu.q[f4_npu.q_tail & 3u] = (f4_npu_job){
        .kind = F4_JOB_EVENT, .slot = slot, .preset = preset, .timing = timing, .pipe30 = pipe30,
        .seq = seq, .npu_sem = F.npu_sem,
        .retire_ptr = (volatile uint32_t *)F.retire_buf.mapped,
        .qnn = F.qnn, .started_ms = started_ms,
    };
    f4_npu.q_tail++;
    pthread_cond_signal(&f4_npu.cv);
    pthread_mutex_unlock(&f4_npu.mu);
}

static int npu_wait_slot(int slot, f4_npu_result *out) {
    pthread_mutex_lock(&f4_npu.mu);
    while ((f4_npu.slots[slot].state == F4_NPU_PREFIX || f4_npu.slots[slot].state == F4_NPU_INFER) &&
           !atomic_load_explicit(&f4_npu.stop, memory_order_acquire) && !vka_hung()) {
        pthread_cond_wait(&f4_npu.done_cv, &f4_npu.mu);
    }
    f4_npu_result res = f4_npu.slots[slot];
    int had_result = (res.state == F4_NPU_DONE || res.state == F4_NPU_FAILED);
    f4_npu.slots[slot].state = F4_NPU_IDLE;
    pthread_mutex_unlock(&f4_npu.mu);
    if (out) *out = res;
    return had_result;
}

static int drain_event_slots(int wait_gpu) {
    // CRITICAL (CAND76B): Never clear CB2's armed timeline wait and never clear slot
    // retirement bookkeeping until GPU completion is PROVEN!
    // 1) Join both NPU slots first so every submitted CB1 finishes K1 -> QNN -> vkSignalSemaphore.
    for (int s = 0; s < 2; s++) {
        (void)npu_wait_slot(s, NULL);
    }
    if (vka_hung()) return 0;

    // 2) Distinguish already-submitted fences (<= submitted) from the currently open
    //    unsubmitted replay submission (> submitted) or an open CB2 holding an armed wait.
    uint64_t submitted = vka_exec_submitted_fence();
    uint64_t max_submitted = 0;
    int has_open = vka_exec_has_fsr4_wait();
    for (int s = 0; s < 2; s++) {
        uint64_t rf = F.slot_retire_fence[s];
        if (!rf) continue;
        if (rf > submitted) has_open = 1;
        else if (rf > max_submitted) max_submitted = rf;
    }
    for (unsigned cs = 0; cs < F4_CPU_SLOTS; cs++) {
        uint64_t rf = F.cpu_retire_fence[cs];
        if (!rf) continue;
        if (rf > submitted) has_open = 1;
        else if (rf > max_submitted) max_submitted = rf;
    }

    if (wait_gpu) {
        if (has_open) {
            // Seal and submit the open CB (preserving its armed timeline wait and any gate),
            // wait on a real submitted VkFence, and reopen g_cb cleanly. Queue FIFO order
            // proves all prior submitted work (<= max_submitted) retired as well.
            if (!vka_exec_has_open_cb() || !vka_part_fsr4_flush_open(F.fence)) return 0;
        } else if (max_submitted > 0) {
            if (!vka_exec_wait_retired(max_submitted)) return 0;
        }
        if (vka_hung()) return 0;
    }

    // 3) Retirement is now PROVEN: safe to clear slot bookkeeping and mode flags.
    for (int s = 0; s < 2; s++) {
        F.slot_retire_fence[s] = 0;
        F.pipe_meta[s].valid = 0;
    }
    for (unsigned cs = 0; cs < F4_CPU_SLOTS; cs++) {
        F.cpu_retire_fence[cs] = 0;
    }
    F.ev_mode_active = 0;
    F.post_pending = 0;
    return !vka_hung();
}

// A pipelined submission records K2 and K1 before either slot has a fence.
// Never wrap around to the first reservation, even under ring pressure.
static int pick_cpu_slot_except(int reserved) {
    uint64_t submitted = vka_exec_submitted_fence();
    uint64_t done = vka_done();
    for (unsigned tries = 0; tries < F4_CPU_SLOTS; tries++) {
        int cs = (int)((F.cpu_ring + tries) & (F4_CPU_SLOTS - 1u));
        if (cs == reserved) continue;
        uint64_t rf = F.cpu_retire_fence[cs];
        if (!rf || (rf <= submitted && done >= rf)) {
            F.cpu_retire_fence[cs] = 0;
            F.cpu_ring = (uint32_t)(cs + 1);
            return cs;
        }
    }
    if (vka_hung()) return -1;
    int cs = (int)(F.cpu_ring & (F4_CPU_SLOTS - 1u));
    if (cs == reserved) cs = (cs + 1) & (F4_CPU_SLOTS - 1u);
    uint64_t rf = F.cpu_retire_fence[cs];
    if (rf > submitted) {
        // All 8 CPU slots belong to the current open submission: flush open CB safely!
        for (int s = 0; s < 2; s++) (void)npu_wait_slot(s, NULL);
        if (vka_hung() || !vka_exec_has_open_cb() || !vka_part_fsr4_flush_open(F.fence)) return -1;
        for (unsigned i = 0; i < F4_CPU_SLOTS; i++) {
            if (F.cpu_retire_fence[i] > submitted) F.cpu_retire_fence[i] = 0;
        }
        F.cpu_ring = (uint32_t)(cs + 1);
        return cs;
    }
    if (!vka_exec_wait_retired(rf)) {
        // Retirement timed out or device lost: NEVER overwrite an unretired slot!
        return -1;
    }
    F.cpu_retire_fence[cs] = 0;
    F.cpu_ring = (uint32_t)(cs + 1);
    return cs;
}

static int pick_cpu_slot(void) { return pick_cpu_slot_except(-1); }

static int ensure_color_copy(int slot, VkFormat fmt, uint32_t w, uint32_t h) {
    uint32_t drs_bw = 0, drs_bh = 0;
    int drs_on = nvn_dlss_drs_backing_size(&drs_bw, &drs_bh) && w <= drs_bw && h <= drs_bh;
    if (F.color_copy[slot].img && F.color_copy_fmt[slot] == fmt) {
        if (drs_on ? (w <= F.color_copy_w[slot] && h <= F.color_copy_h[slot])
                   : (F.color_copy_w[slot] == w && F.color_copy_h[slot] == h))
            return 1;
    }
    uint32_t alloc_w = drs_on ? drs_bw : w;
    uint32_t alloc_h = drs_on ? drs_bh : h;
    // Wait for PROVEN GPU retirement before replacing an owned color_copy image.
    uint64_t rf = F.slot_retire_fence[slot];
    if (rf) {
        if (vka_hung()) return 0;
        uint64_t submitted = vka_exec_submitted_fence();
        if (rf > submitted) {
            for (int s = 0; s < 2; s++) (void)npu_wait_slot(s, NULL);
            if (vka_hung() || !vka_exec_has_open_cb() || !vka_part_fsr4_flush_open(F.fence)) return 0;
        } else if (!vka_exec_wait_retired(rf)) {
            return 0;
        }
    }
    img_free(&F.color_copy[slot]);
    F.color_copy_w[slot] = F.color_copy_h[slot] = 0;
    F.color_copy_fmt[slot] = VK_FORMAT_UNDEFINED;
    F.color_copy_inited[slot] = 0;
    const VkImageUsageFlags u = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!img_make(alloc_w, alloc_h, fmt, u, &F.color_copy[slot])) return 0;
    F.color_copy_w[slot] = alloc_w;
    F.color_copy_h[slot] = alloc_h;
    F.color_copy_fmt[slot] = fmt;
    return 1;
}

static f4_npu_result npu_join(int slot) {
    pthread_mutex_lock(&f4_npu.mu);
    while (f4_npu.slots[slot].state == F4_NPU_PREFIX || f4_npu.slots[slot].state == F4_NPU_INFER)
        pthread_cond_wait(&f4_npu.done_cv, &f4_npu.mu);
    f4_npu_result result = f4_npu.slots[slot];
    f4_npu.slots[slot].state = result.state == F4_NPU_DONE ? F4_NPU_POST : F4_NPU_IDLE;
    f4_npu.slot = -1;
    atomic_store_explicit(&f4_npu.done_flag, 0, memory_order_release);
    pthread_mutex_unlock(&f4_npu.mu);
    return result;
}

static void npu_prefix_retired(int slot) {
    // Called only after a successful prefix fence wait with no worker job active.
    f4_npu.slots[slot ^ 1].state = F4_NPU_IDLE;
    F.post_pending = 0;
}

// No command recorded here changes the host's replay state or publishes a
// texture write. A failed QNN evaluation can discard the unsent suffix.
static void restore_f4_inputs(VkCommandBuffer cb, const vka_img *src, const vka_img *depth, const vka_img *motion, int batch_bar) {
    const vka_img *inputs[3] = {src, depth, motion};
    if (batch_bar) {
        VkImageMemoryBarrier2 bs[3];
        for (unsigned i = 0; i < 3; i++) {
            const vka_img *im = inputs[i];
            bs[i] = (VkImageMemoryBarrier2){
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = im->img, .subresourceRange = {im->aspect, 0, 1, 0, 1},
            };
        }
        VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 3, .pImageMemoryBarriers = bs};
        vk.vkCmdPipelineBarrier2(cb, &dep);
        return;
    }
    for (unsigned i = 0; i < 3; i++) {
        const vka_img *im = inputs[i];
        img_bar2(cb, im->img, im->aspect, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    }
}

// The existing FAST_BLIT path, shared by the inline and speculative tails.
static void record_f4_fast_blit(VkCommandBuffer cb, const vka_img *dst, const NVNcopyRegion *d, uint32_t ow, uint32_t oh) {
    img_bar2(cb, F.img_out.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    img_bar2(cb, dst->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageBlit bl = {
        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        {{0, 0, 0}, {(int32_t)F.spec.uw, (int32_t)F.spec.uh, 1}},
        {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        {{d->xoffset, d->yoffset, 0}, {d->xoffset + (int32_t)ow, d->yoffset + (int32_t)oh, 1}},
    };
    vk.vkCmdBlitImage(cb, F.img_out.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_LINEAR);
    img_bar2(cb, F.img_out.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    img_bar2(cb, dst->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
             VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
             VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

static int record_f4_reference(VkCommandBuffer cb, VkImageView vcol, float jx, float jy, uint32_t rw, uint32_t rh,
                               uint32_t atw, uint32_t ath, vka_img *dst, const NVNcopyRegion *d, int enc) {
    return vka_dlss_scale_alpha(cb, F.img_out.view, 0, 0, (int)F.spec.uw, (int)F.spec.uh, F.spec.uw, F.spec.uh,
                                vcol, jx, jy, (int)rw, (int)rh, atw, ath,
                                dst, 0, d->xoffset, d->yoffset, d->width, d->height, enc);
}

// Returns 2 for direct B10G11R11 storage write, 1 for RGBA16F + blit fallback, 0 on error.
static int record_f4_output(VkCommandBuffer cb, VkImageView vcol, VkImageLayout alpha_layout, float jx, float jy, uint32_t rw, uint32_t rh,
                            uint32_t atw, uint32_t ath, vka_img *dst, const NVNcopyRegion *d, int enc, int tight) {
    return vka_dlss_scale_alpha_direct(cb, F.img_out.view, 0, 0, (int)F.spec.uw, (int)F.spec.uh, F.spec.uw, F.spec.uh,
                                       vcol, alpha_layout, jx, jy, (int)rw, (int)rh, atw, ath,
                                       dst, 0, d->xoffset, d->yoffset, d->width, d->height, enc, tight);
}

// Warmup passthrough for the single initial frame of pipelined mode (avoids a black frame).
static int record_f4_passthrough(VkCommandBuffer cb, VkImageView vcol, uint32_t rw, uint32_t rh,
                                 vka_img *dst, const NVNcopyRegion *d, int enc, int tight) {
    return vka_dlss_scale_alpha_direct(cb, vcol, 0, 0, (int)rw, (int)rh, rw, rh,
                                       vcol, VK_IMAGE_LAYOUT_GENERAL, 0.f, 0.f, (int)rw, (int)rh, rw, rh,
                                       dst, 0, d->xoffset, d->yoffset, d->width, d->height, enc, tight);
}

static void f4_prepare_cpu_slot(int cs, int preset, const f4_preset *P, const f4_consts *k, const f4_spd *spd,
                                VkImageView vmv, VkImageView vdep, VkImageView vcol) {
    if (!VKA_ENV("DM_VK_FSR4_CACHE_DESCRIPTORS", 1)) {
        init_slot_constants(cs);
        F.last_preset_slot[cs] = -1;
    }
    if (F.last_preset_slot[cs] != preset) {
        write_buf_desc(cs, 30u, &P->init_buf);
        F.last_preset_slot[cs] = preset;
    }
    uint8_t *cm = (uint8_t *)F.const_buf[cs].mapped;
    memcpy(cm, k, sizeof *k);
    if (spd) memcpy(cm + 512, spd, sizeof *spd);
    write_img_desc(cs, 13u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, vmv);
    write_img_desc(cs, 14u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, vdep);
    write_img_desc(cs, 15u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, vcol);
    write_img_desc(cs, 66u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, vcol);
    write_img_desc(cs, 93u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, vcol);
}

static void f4_prepare_k2_cpu_slot(int cs, int preset, const f4_preset *P, const f4_consts *k, VkImageView vcol_k2) {
    if (!VKA_ENV("DM_VK_FSR4_CACHE_DESCRIPTORS", 1)) {
        init_slot_constants(cs);
        F.last_preset_slot[cs] = -1;
    }
    if (F.last_preset_slot[cs] != preset) {
        write_buf_desc(cs, 30u, &P->init_buf);
        F.last_preset_slot[cs] = preset;
    }
    memcpy(F.const_buf[cs].mapped, k, sizeof *k);
    write_img_desc(cs, 66u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, vcol_k2);
}

static void f4_prep_pre_barriers(VkCommandBuffer cb, const vka_img *src, const vka_img *depth, const vka_img *motion,
                                 int first_imgs, int size_changed, int tight, int batch_bar) {
    const VkAccessFlags2 rwa = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    if (!tight) vka_barrier(cb);

    if (first_imgs) {
        VkClearColorValue zclr;
        memset(&zclr, 0, sizeof zclr);
        VkImageSubresourceRange rng = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImage all_clr[7] = {F.img_hist.img, F.img_reproj.img, F.img_recurrent.img, F.img_out.img,
                              F.img_exp_out.img, F.img_exp_at.img, F.img_exp_mip.img};
        for (int i = 0; i < 7; i++) {
            img_bar2(cb, all_clr[i], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vk.vkCmdClearColorImage(cb, all_clr[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zclr, 1, &rng);
        }
        img_bar2(cb, F.img_hist.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        img_bar2(cb, F.img_recurrent.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        img_bar2(cb, F.img_reproj.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, rwa);
        img_bar2(cb, F.img_exp_out.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, rwa);
        img_bar2(cb, F.img_exp_at.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, rwa);
        img_bar2(cb, F.img_exp_mip.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, rwa);
        img_bar2(cb, F.img_out.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                 VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        vk.vkCmdFillBuffer(cb, F.scratch_buf.buf, 0, VK_WHOLE_SIZE, 0u);
        mem_bar2(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        F.imgs_inited = 1;
        F.imgs_post_layout = 0;
        F.exp_out_sro = 0;
    } else if (!size_changed && tight && batch_bar) {
        // Steady-state super-batched pre-K1 barrier: combines scratch, exp_*, history, reproj,
        // and src/depth/motion transitions into a single vkCmdPipelineBarrier2 call.
        VkBufferMemoryBarrier2 scratch = {
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = rwa,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = rwa,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = F.scratch_buf.buf, .size = VK_WHOLE_SIZE,
        };
        VkImageMemoryBarrier2 ib[9];
        unsigned nb = 0;
        ib[nb++] = (VkImageMemoryBarrier2){
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = rwa,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = rwa,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = F.img_exp_at.img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        ib[nb++] = (VkImageMemoryBarrier2){
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = rwa,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = rwa,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = F.img_exp_mip.img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        ib[nb++] = (VkImageMemoryBarrier2){
            VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .srcAccessMask = F.exp_out_sro ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : rwa,
            .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = rwa,
            .oldLayout = F.exp_out_sro ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = F.img_exp_out.img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        F.exp_out_sro = 0;
        if (F.imgs_post_layout) {
            ib[nb++] = (VkImageMemoryBarrier2){
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = F.img_hist.img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            ib[nb++] = (VkImageMemoryBarrier2){
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = F.img_recurrent.img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            ib[nb++] = (VkImageMemoryBarrier2){
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = F.img_reproj.img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            F.imgs_post_layout = 0;
        } else {
            ib[nb++] = (VkImageMemoryBarrier2){
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = F.img_reproj.img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
        }
        const vka_img *ins[3] = {src, depth, motion};
        for (unsigned i = 0; i < 3; i++) {
            ib[nb++] = (VkImageMemoryBarrier2){
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = ins[i]->img, .subresourceRange = {ins[i]->aspect, 0, 1, 0, 1},
            };
        }
        VkDependencyInfo dep = {
            VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .bufferMemoryBarrierCount = F.plx_active ? 0u : 1u,
            .pBufferMemoryBarriers = F.plx_active ? NULL : &scratch,
            .imageMemoryBarrierCount = nb,
            .pImageMemoryBarriers = ib,
        };
        vk.vkCmdPipelineBarrier2(cb, &dep);
        return;
    } else {
        if (tight) {
            if (!F.plx_active) {
                VkBufferMemoryBarrier2 scratch = {
                    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                    .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = rwa,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = rwa,
                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                    .buffer = F.scratch_buf.buf, .size = VK_WHOLE_SIZE,
                };
                VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .bufferMemoryBarrierCount = 1, .pBufferMemoryBarriers = &scratch};
                vk.vkCmdPipelineBarrier2(cb, &dep);
            }
            img_bar2(cb, F.img_exp_at.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, rwa, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, rwa);
            img_bar2(cb, F.img_exp_mip.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, rwa, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, rwa);
        }
        if (F.exp_out_sro) {
            img_bar2(cb, F.img_exp_out.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, rwa);
            F.exp_out_sro = 0;
        }
        VkImage history[] = {F.img_hist.img, F.img_recurrent.img};
        for (unsigned i = 0; i < 2; i++) {
            VkImageLayout layout = F.imgs_post_layout ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            VkAccessFlags2 access = F.imgs_post_layout ? VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            if (size_changed) {
                VkClearColorValue zero = {0};
                VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                img_bar2(cb, history[i], VK_IMAGE_ASPECT_COLOR_BIT, layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         stage, access, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                vk.vkCmdClearColorImage(cb, history[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &range);
                layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                stage = VK_PIPELINE_STAGE_2_CLEAR_BIT;
                access = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            }
            if (layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                img_bar2(cb, history[i], VK_IMAGE_ASPECT_COLOR_BIT, layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         stage, access, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            }
        }
        if (F.imgs_post_layout) {
            img_bar2(cb, F.img_reproj.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            F.imgs_post_layout = 0;
        } else {
            img_bar2(cb, F.img_reproj.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
    }

    if (batch_bar) {
        const vka_img *ins[3] = {src, depth, motion};
        VkImageMemoryBarrier2 ib[3];
        for (unsigned i = 0; i < 3; i++) {
            ib[i] = (VkImageMemoryBarrier2){
                VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_GENERAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = ins[i]->img, .subresourceRange = {ins[i]->aspect, 0, 1, 0, 1},
            };
        }
        VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 3, .pImageMemoryBarriers = ib};
        vk.vkCmdPipelineBarrier2(cb, &dep);
    } else {
        img_bar2(cb, src->img, src->aspect, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        img_bar2(cb, depth->img, depth->aspect, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        img_bar2(cb, motion->img, motion->aspect, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    }
}

static void f4_record_spd_k1(VkCommandBuffer cb, const f4_preset *P, int slot, int cs, uint32_t rw, uint32_t rh) {
    bind_descs(cb, cs);

    VkDeviceAddress spd_addr = F.const_buf[cs].addr + 512u;
    uint32_t push_exp[4] = {(uint32_t)spd_addr, (uint32_t)(spd_addr >> 32), 90u, 93u};
    vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P->p_exp);
    vk.vkCmdPushConstants(cb, F.pipe_lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, push_exp);
    vk.vkCmdDispatch(cb, div_up(rw, 64u), div_up(rh, 64u), 1u);
    img_bar2(cb, F.img_exp_out.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
             VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    F.exp_out_sro = 1;

    VkDeviceAddress const_addr = F.const_buf[cs].addr;
    VkDeviceAddress in_addr = (F.zc_buf.addr + (VkDeviceSize)slot * F.spec.in_slot_bytes) | (F.plx_active ? 1ull : 0ull);
    uint32_t push_pre[6] = {(uint32_t)const_addr, (uint32_t)(const_addr >> 32), 0u, 12u, (uint32_t)in_addr, (uint32_t)(in_addr >> 32)};
    vk.vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P->p_pre);
    vk.vkCmdPushConstants(cb, F.pipe_lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, 24, push_pre);
    vk.vkCmdDispatch(cb, div_up(F.spec.uw, 16u), div_up(F.spec.uh, 16u), 1u);
}

static void f4_emit_k1_release_signal(VkCommandBuffer cb, int slot, uint32_t seq, int narrow_bar) {
    // 1) Clean Adreno UCHE for K1's tensor writes into sysmem before publishing seq.
    //    On Turnip, HOST_READ forces TU_ACCESS_SYSMEM_READ -> TU_CMD_FLAG_ALL_CLEAN.
    VkBufferMemoryBarrier2 bb = {
        VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT,
        .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = F.zc_buf.buf,
        .offset = (VkDeviceSize)slot * F.spec.in_slot_bytes,
        .size = F.spec.in_slot_bytes,
    };
    VkDependencyInfo dep1 = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .bufferMemoryBarrierCount = 1, .pBufferMemoryBarriers = &bb};
    vk.vkCmdPipelineBarrier2(cb, &dep1);
    tensor_foreign_bar2(cb, slot, narrow_bar, 1);
    // 2) Publish monotonic sequence number to HOST_COHERENT retire_buf[slot].
    vk.vkCmdFillBuffer(cb, F.retire_buf.buf, (VkDeviceSize)slot * 4u, 4u, seq);
    // 3) Flush FillBuffer write to HOST_READ so NPU worker sees seq strictly after tensor data lands in RAM.
    VkBufferMemoryBarrier2 rb = {
        VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
        .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = F.retire_buf.buf,
        .offset = (VkDeviceSize)slot * 4u,
        .size = 4u,
    };
    VkDependencyInfo dep2 = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .bufferMemoryBarrierCount = 1, .pBufferMemoryBarriers = &rb};
    vk.vkCmdPipelineBarrier2(cb, &dep2);
}

static void f4_emit_host_write_inval(VkCommandBuffer cb) {
    // Runs strictly AFTER vkQueueSubmit's wait on host-signaled F.npu_sem >= seq.
    // A plain VkMemoryBarrier2 (HOST_WRITE -> COMPUTE SHADER_STORAGE R/W) is 100%
    // Vulkan 1.2/1.3 spec-legal (no VkEvent -> zero VUID-vkSetEvent-event-09543)
    // and maps on Turnip (tu_cmd_buffer.cc:5788,5986) to TU_ACCESS_SYSMEM_WRITE ->
    // TU_CMD_FLAG_ALL_INVALIDATE, invalidating Adreno UCHE before K2 reads HTP output.
    VkMemoryBarrier2 mb = {
        VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
        .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
    };
    VkDependencyInfo dep = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vk.vkCmdPipelineBarrier2(cb, &dep);
}

static void f4_copy_src_to_slot(VkCommandBuffer cb, const vka_img *src, const vka_img *depth, const vka_img *motion,
                                int slot, uint32_t rw, uint32_t rh) {
    VkImageMemoryBarrier2 pre[2] = {
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = src->img, .subresourceRange = {src->aspect, 0, 1, 0, 1}},
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = F.color_copy_inited[slot] ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_2_NONE,
         .srcAccessMask = F.color_copy_inited[slot] ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT : 0,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .oldLayout = F.color_copy_inited[slot] ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
         .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = F.color_copy[slot].img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
    };
    VkDependencyInfo dep_pre = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 2, .pImageMemoryBarriers = pre};
    vk.vkCmdPipelineBarrier2(cb, &dep_pre);

    VkImageCopy region = {
        .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffset = {0, 0, 0},
        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffset = {0, 0, 0},
        .extent = {rw, rh, 1u},
    };
    vk.vkCmdCopyImage(cb, src->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      F.color_copy[slot].img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    F.color_copy_inited[slot] = 1;

    VkImageMemoryBarrier2 post[4] = {
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = F.color_copy[slot].img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = src->img, .subresourceRange = {src->aspect, 0, 1, 0, 1}},
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = depth->img, .subresourceRange = {depth->aspect, 0, 1, 0, 1}},
        {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = motion->img, .subresourceRange = {motion->aspect, 0, 1, 0, 1}},
    };
    VkDependencyInfo dep_post = {VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 4, .pImageMemoryBarriers = post};
    vk.vkCmdPipelineBarrier2(cb, &dep_post);
}

static int ensure_defer_pool(void) {
    if (F.defer_pool && F.k2_cb[0] && F.k2_cb[1]) return 1;
    VkCommandPoolCreateInfo pi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = V.qf};
    if (vk.vkCreateCommandPool(V.dev, &pi, NULL, &F.defer_pool) != VK_SUCCESS) {
        F.defer_pool = VK_NULL_HANDLE;
        return 0;
    }
    VkCommandBufferAllocateInfo ai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = F.defer_pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 2};
    if (vk.vkAllocateCommandBuffers(V.dev, &ai, F.k2_cb) != VK_SUCCESS) {
        vk.vkDestroyCommandPool(V.dev, F.defer_pool, NULL);
        F.defer_pool = VK_NULL_HANDLE;
        F.k2_cb[0] = F.k2_cb[1] = VK_NULL_HANDLE;
        return 0;
    }
    return 1;
}

int vka_fsr4_defer_pending(void) { return F.defer.active; }
int vka_fsr4_defer_ready(void) { return F.defer.active && atomic_load_explicit(&f4_npu.done_flag, memory_order_acquire); }

enum {
    F4_POST_SYNC = 0,
    F4_POST_WORKER = 1,
    F4_POST_DEFER = 2,
    F4_POST_EV_SYNC = 3,
    F4_POST_EV_PIPE = 4,
    F4_POST_OVERLAP = 5,
};

static void f4_log_stats(int preset, int slot, uint32_t rw, uint32_t rh, uint32_t ow, uint32_t oh, int enc,
                         int timing, int has_npu_sample, double htp_ms, double split_ms, double civac_ms, double join_ms,
                         double t_frame0, int post_mode, int output_recorded, int out_mode, int batch_bar) {
    if (has_npu_sample) {
        F.htp_sum_ms += htp_ms;
        if (timing) {
            F.split_sum_ms += split_ms;
            F.civac_sum_ms += civac_ms;
            F.timing_n++;
        }
    }
    if (timing && (post_mode == F4_POST_WORKER || post_mode == F4_POST_DEFER ||
                   post_mode == F4_POST_EV_SYNC || post_mode == F4_POST_EV_PIPE)) {
        F.async_join_sum_ms += join_ms;
        F.async_timing_n++;
    }
    F.tot_sum_ms += now_ms() - t_frame0;
    F.stat_n++;
    if (F.frame_idx == 1u || VKA_ENV("DM_VK_FSR4_LOG", 0) || (F.frame_idx % 120u) == 0u) {
        static const char *const post_names[] = {"sync", "npu-worker", "npu-defer", "tl-sync", "tl-pipe", "overlap"};
        const char *blit_s = out_mode == 2 ? "direct" : (out_mode == 1 ? "fast" : "copy");
        char detail[280] = "";
        if (timing && F.timing_n > 0)
            snprintf(detail, sizeof detail, " [split=%.2f civac=%.2f blit=%s]",
                     F.split_sum_ms / (double)F.timing_n, F.civac_sum_ms / (double)F.timing_n, blit_s);
        else
            snprintf(detail, sizeof detail, " [blit=%s]", blit_s);
        size_t detail_len = strlen(detail);
        if (post_mode != F4_POST_SYNC && F.async_timing_n > 0 && timing)
            snprintf(detail + detail_len, sizeof detail - detail_len, " [post=%s join=%.2f out=%s]",
                     post_names[post_mode], F.async_join_sum_ms / (double)F.async_timing_n,
                     out_mode == 2 ? "direct" : (output_recorded ? "prepared" : "inline"));
        else if (post_mode != F4_POST_SYNC)
            snprintf(detail + detail_len, sizeof detail - detail_len, " [post=%s]", post_names[post_mode]);
        detail_len = strlen(detail);
        snprintf(detail + detail_len, sizeof detail - detail_len, " [graph=%s x0=%s ct=%d ci=%d co=%d bb=%d%s]",
                 F.spec.tag, F.plx_active ? "skip" : "full", VKA_ENV("DM_VK_FSR4_CIVAC_THREADS", 1),
                 VKA_ENV("DM_VK_FSR4_CIVAC_IN", 1) ? 1 : 0,
                 VKA_ENV("DM_VK_FSR4_CIVAC_OUT", 1) ? 1 : 0, batch_bar ? 1 : 0,
                 dlss_scale_fsr4_is_native_1to1(F.spec.uw, F.spec.uh, ow, oh) ? " native=1:1" : "");
        double htp_avg = F.timing_n ? (F.htp_sum_ms / (double)F.timing_n) : (F.stat_n ? F.htp_sum_ms / (double)F.stat_n : 0.0);
        VLOG("FSR4 NPU inference: %ux%u -> internal %ux%u -> output %ux%u preset=%s slot=%d htp=%.2f ms (avg %.2f ms, total=%.2f ms)%s%s",
             rw, rh, F.spec.uw, F.spec.uh, ow, oh, preset == VKA_FSR4_PRESET_ULTRAPERF ? "ultraperf" : "perf",
             slot, htp_ms, htp_avg, F.tot_sum_ms / (double)F.stat_n,
             enc ? " (sRGB-encoded)" : "", detail);
    }
}

int vka_fsr4_defer_complete(VkCommandBuffer fb_cb, VkCommandBuffer *out_cb, int *used_fb, int *npu_ok_out) {
    *out_cb = VK_NULL_HANDLE;
    *used_fb = 0;
    if (npu_ok_out) *npu_ok_out = 0;
    if (!F.defer.active) return 1;

    __typeof__(F.defer) df = F.defer;
    memset(&F.defer, 0, sizeof F.defer);

    double join_start = df.timing ? now_ms() : 0.0;
    f4_npu_result result = npu_join(df.slot);
    double join_ms = df.timing ? (now_ms() - join_start) : 0.0;

    if (vka_hung() || !vka_part_fsr4_retire(F.fence, result.waited)) {
        if (df.src) vka_tex_drop(df.src);
        if (df.dst) vka_tex_drop(df.dst);
        if (df.depth) vka_tex_drop(df.depth);
        if (df.motion) vka_tex_drop(df.motion);
        VRED_ONCE("FSR4 NPU: deferred prefix wait or fence reset failed");
        stop_npu_worker();
        stop_post_worker();
        F.state = -1;
        return 0;
    }

    npu_prefix_retired(df.slot);
    int qnn_ok = result.state == F4_NPU_DONE;
    if (npu_ok_out) *npu_ok_out = qnn_ok;

    if (qnn_ok) {
        F.last_preset = df.preset;
        F.last_rw = df.rw;
        F.last_rh = df.rh;
        F.last_ow = df.ow;
        F.last_oh = df.oh;
        F.next_slot = df.slot ^ 1;
        F.post_pending = 1;
        F.frame_idx++;
        f4_log_stats(df.preset, df.slot, df.rw, df.rh, df.ow, df.oh, df.enc,
                     df.timing, 1, result.htp_ms, result.prefix_ms, result.civac_ms, join_ms,
                     df.t_frame0, F4_POST_DEFER, 1, df.use_fast ? 1 : 0, df.batch_bar);
        if (df.src) vka_tex_drop(df.src);
        if (df.dst) vka_tex_drop(df.dst);
        if (df.depth) vka_tex_drop(df.depth);
        if (df.motion) vka_tex_drop(df.motion);
        *out_cb = F.k2_cb[df.slot];
        return 1;
    }

    // QNN failed: never submit K2; record same-frame GSR2/FSR1/blit fallback into fb_cb (owned by vka_exec).
    VkResult r = vk.vkResetCommandBuffer(fb_cb, 0);
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (!r) r = vk.vkBeginCommandBuffer(fb_cb, &bi);
    if (r) {
        if (df.src) vka_tex_drop(df.src);
        if (df.dst) vka_tex_drop(df.dst);
        if (df.depth) vka_tex_drop(df.depth);
        if (df.motion) vka_tex_drop(df.motion);
        f4_cleanup();
        F.state = -1;
        return 0;
    }
    restore_f4_inputs(fb_cb, df.src, df.depth, df.motion, df.batch_bar);
    p_dlss fresh = df.orig;
    memset(fresh.tex, 0, sizeof fresh.tex);
    fresh.reset = 1;
    int rendered = vka_dlss_run_imgs(fb_cb, &fresh, 3, df.src, df.sl, df.sfmt, df.sx, df.sy, df.iw, df.ih,
                                     df.dst, df.dl, df.enc, df.dx, df.dy, (int)df.ow, (int)df.oh, df.depth, df.motion);
    if (!rendered) {
        VkImageBlit bl = {
            {VK_IMAGE_ASPECT_COLOR_BIT, df.sl, 0, 1}, {{df.sx, df.sy, 0}, {df.sx + df.iw, df.sy + df.ih, 1}},
            {VK_IMAGE_ASPECT_COLOR_BIT, df.dl, 0, 1}, {{df.dx, df.dy, 0}, {df.dx + (int)df.ow, df.dy + (int)df.oh, 1}},
        };
        vk.vkCmdBlitImage(fb_cb, df.src->img, VK_IMAGE_LAYOUT_GENERAL, df.dst->img, VK_IMAGE_LAYOUT_GENERAL, 1, &bl, VK_FILTER_LINEAR);
    } else {
        VLOG("FSR4 NPU deferred fallback: rendered with %s", rendered == 3 ? "Snapdragon GSR2" : "FSR 1");
    }
    vka_barrier(fb_cb);
    r = vk.vkEndCommandBuffer(fb_cb);
    if (df.src) vka_tex_drop(df.src);
    if (df.dst) vka_tex_drop(df.dst);
    if (df.depth) vka_tex_drop(df.depth);
    if (df.motion) vka_tex_drop(df.motion);
    f4_cleanup();
    F.state = -1;
    if (r) return 0;
    *out_cb = fb_cb;
    *used_fb = 1;
    return 1;
}

// The graph size describes the QNN tensors. LSFG operates on the actual
// output after K2 and the final copy. Source geometry was validated above
// the call site by dlss_scale_fsr4_input_valid using the applied profile.
static int duet_eligible_size(duet_size z, int hd) {
    astra_drs_cfg_t drs_cfg;
    if (nvn_dlss_drs_cfg(&drs_cfg)) {
        if (z.graph == VKA_FSR4_GRAPH_P26_720 && drs_cfg.graph == 3)
            return astra_drs_input_valid(&drs_cfg, z.rw, z.rh, z.ow, z.oh);
        if (hd && z.graph == VKA_FSR4_GRAPH_P26_1080 && drs_cfg.graph == 1)
            return astra_drs_input_valid(&drs_cfg, z.rw, z.rh, z.ow, z.oh);
        return 0;
    }
    if (dlss_scale_is_720_out(z.ow, z.oh))
        return ((z.rw == DLSS_SCALE_720_BASE_W && z.rh == DLSS_SCALE_720_BASE_H) ||
                vision_input(nvn_dlss_render_scale(), z.rw, z.rh, z.ow, z.oh)) &&
               (z.graph == VKA_FSR4_GRAPH_P26_720 || (hd && z.graph == VKA_FSR4_GRAPH_P26_1080));
    return hd && z.graph == VKA_FSR4_GRAPH_P26_1080 && dlss_scale_is_864_out(z.ow, z.oh) &&
           ((z.rw == DLSS_SCALE_BASE_W && z.rh == DLSS_SCALE_BASE_H) ||
            dlss_scale_reduced_input(nvn_dlss_render_scale(), z.rw, z.rh) ||
            vision_input(nvn_dlss_render_scale(), z.rw, z.rh, z.ow, z.oh));
}

int vka_dlss_fsr4(VkCommandBuffer *cbp, vka_img *src, VkFormat sfmt, vka_img *dst, int enc, vka_img *depth, vka_img *motion, const p_dlss_t2t *o, float pre_exposure) {
    return vka_dlss_fsr4_ex(cbp, NULL, src, 0, sfmt, dst, 0, enc, depth, motion, o, pre_exposure);
}

// Only one unconsumed K1 release can exist. A cut cannot merely clear its
// metadata: return the exact FOREIGN range after the host signal, before K1
// reuses it. The usual K2 path performs this acquire in record_f4_post.
static void pulse_reclaim(VkCommandBuffer cb, int slot, int narrow) {
    f4_emit_host_write_inval(cb);
    tensor_foreign_bar2(cb, slot, narrow, 0);
}

int vka_dlss_fsr4_ex(VkCommandBuffer *cbp, const p_dlss *orig, vka_img *src, uint32_t sl, VkFormat sfmt, vka_img *dst, uint32_t dl, int enc, vka_img *depth, vka_img *motion, const p_dlss_t2t *o, float pre_exposure) {
    if (F.defer.active) vka_exec_defer_flush();
    if (atomic_load_explicit(&f4_npu.qnn_failed, memory_order_acquire)) {
        VRED_ONCE("FSR4 NPU: async QNN execution failed, falling back to Snapdragon GSR2");
        if (drain_event_slots(1)) {
            f4_cleanup();
        } else {
            stop_npu_worker();
            stop_post_worker();
        }
        F.state = -1;
        return 0;
    }
    if (!cbp || !*cbp || !src || !dst || !depth || !motion || src == dst) return 0;
    const p_copy_t2t *c = &o->c;
    const NVNcopyRegion *s = &c->sr, *d = &c->dr;
    uint32_t rw = (uint32_t)s->width, rh = (uint32_t)s->height, ow = (uint32_t)d->width, oh = (uint32_t)d->height;
    int strict_fmt = 0;
    const int applied_scale = nvn_dlss_render_scale();
    astra_drs_cfg_t drs_cfg;
    const int drs_on = nvn_dlss_drs_cfg(&drs_cfg);
    if (!dlss_scale_fsr4_input_valid_drs(rw, rh, ow, oh, applied_scale, drs_on ? &drs_cfg : NULL, &strict_fmt)) return 0;
    VkFormat color_fmt = sfmt ? sfmt : src->f.view ? src->f.view : src->f.vk;
    if (strict_fmt) {
        if (color_fmt != VK_FORMAT_B10G11R11_UFLOAT_PACK32 || dst->f.vk != VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
            depth->f.vk != VK_FORMAT_D32_SFLOAT_S8_UINT || motion->f.vk != VK_FORMAT_R16G16_SFLOAT ||
            motion->aspect != VK_IMAGE_ASPECT_COLOR_BIT || motion->samples != 1 ||
            depth->base || motion->base || s->zoffset || d->zoffset || s->depth != 1 || d->depth != 1) return 0;
    }
    if (s->xoffset || s->yoffset || rw != src->w || rh != src->h || depth->w != rw || depth->h != rh || motion->w != rw || motion->h != rh ||
        rw < 320u || rh < 180u || rw > F4_UW || rh > F4_UH ||
        src->aspect != VK_IMAGE_ASPECT_COLOR_BIT || dst->aspect != VK_IMAGE_ASPECT_COLOR_BIT || !(depth->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) ||
        src->samples != 1 || dst->samples != 1 || depth->samples != 1 || src->base || dst->base ||
        d->xoffset < 0 || d->yoffset < 0 || (uint32_t)d->xoffset + ow > dst->w || (uint32_t)d->yoffset + oh > dst->h ||
        !(dst->usage & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) {
        return 0;
    }

    const int preset = VKA_FSR4_PRESET_ULTRAPERF;

    int want_fast = VKA_ENV("DM_VK_FSR4_FAST_BLIT", 0) && !enc && !dst->f.kind &&
                    dst->f.vk == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && !dst->par && !dst->rs;
    if (!want_fast && !vka_dlss_ready()) return 0;
    if (!f4_ready(preset, ow, oh, rw, rh)) return 0;
    if (rw > F.spec.uw || rh > F.spec.uh) return 0;
    // Reject a mismatched active graph even if the launch environment requested P26-720 or P26-1080.
    if (drs_on) {
        int want_graph = drs_cfg.graph == 3 ? VKA_FSR4_GRAPH_P26_720 : VKA_FSR4_GRAPH_P26_1080;
        if (F.spec.id != want_graph) return 0;
    } else {
        if ((applied_scale == VISION_720_FLUID || applied_scale == VISION_720_TURBO ||
             applied_scale == VISION_720_EXTREME || applied_scale == VISION_720_ULTRA ||
             applied_scale == VISION_720_ULTRALIGHT || applied_scale == VISION_720_MIN) &&
            vision_input(applied_scale, rw, rh, ow, oh) &&
            F.spec.id != VKA_FSR4_GRAPH_P26_720) return 0;
        if ((applied_scale == VISION_864_FLUID || applied_scale == VISION_864_TURBO ||
             applied_scale == VISION_864_EXTREME || applied_scale == VISION_864_ULTRA) &&
            vision_input(applied_scale, rw, rh, ow, oh) &&
            F.spec.id != VKA_FSR4_GRAPH_P26_1080) return 0;
        if (vision_input(applied_scale, rw, rh, ow, oh) &&
            F.spec.id != VKA_FSR4_GRAPH_P26_1080 &&
            !(F.spec.id == VKA_FSR4_GRAPH_P26_720 && dlss_scale_is_720_out(ow, oh))) return 0;
    }
    int use_fast = want_fast && F.blit_b10g11r11_ok;
    if (want_fast && !use_fast && !vka_dlss_ready()) return 0;
    int tight = VKA_ENV("DM_VK_FSR4_TIGHT_BARRIERS", 1);
    int timing = VKA_ENV("DM_VK_FSR4_SPLIT_TIMING", 1);
    int batch_bar = VKA_ENV("DM_VK_FSR4_BATCH_BAR", 0);
    int narrow_bar = VKA_ENV("DM_VK_FSR4_NARROW_BAR", 0);

    VkImageView vcol = vka_view(src, color_fmt, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, NULL);
    VkImageView vdep = vka_view(depth, depth->f.vk, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1, NULL);
    VkImageView vmv = vka_view(motion, motion->f.vk, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1, NULL);
    if (!vcol || !vdep || !vmv) return 0;

    f4_preset *P = &F.presets[preset];
    int slot = F.next_slot;

    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    float dt_ms = F.last_ts.tv_sec ? (float)((now.tv_sec - F.last_ts.tv_sec) * 1e3 + (now.tv_nsec - F.last_ts.tv_nsec) / 1e6) : 1000.f / 30.f;
    F.last_ts = now;
    if (drs_on) {
        extern double mtl_gpu_ms(uint64_t f);
        uint64_t rframe = vka_exec_replay_frame();
        uint64_t gpu_frame = rframe >= 8u ? (rframe - 8u) : 0u;
        double gpu_ms = gpu_frame ? mtl_gpu_ms(gpu_frame) : -1.0;
        uint64_t now_ns_u64 = (uint64_t)now.tv_sec * 1000000000ull + (uint64_t)now.tv_nsec;
        nvn_dlss_drs_observe(now_ns_u64, rframe, gpu_frame, gpu_ms, vka_pso_made_count(),
                             o->reset || dt_ms > 250.f, rw, rh);
    }
    int first_imgs = !F.imgs_inited;
    int out_changed = (F.last_ow && (F.last_ow != ow || F.last_oh != oh));
    int in_changed = (F.last_rw && (F.last_rw != rw || F.last_rh != rh));
    // Under DRS, internal (rw, rh) scales within the same fixed upscaled graph
    // (1280x720 / 1920x1080) and fixed output (ow, oh). Keep FSR4's upscaled
    // history tensors, auto-exposure, and tl-pipe continuous across DRS steps
    // to eliminate the 2-frame history-wipe + raw passthrough flash.
    int size_changed = out_changed || (in_changed && !drs_on);
    int reset = first_imgs || size_changed || o->reset || (F.last_preset >= 0 && F.last_preset != preset) ||
                dt_ms > 250.f || VKA_ENV("DM_VK_FSR4_RESET", 0);
    float pe = (isfinite(pre_exposure) && pre_exposure > 0.f) ? pre_exposure : 1.f;
    float jx = o->jitter[0] * (float)VKA_ENVF("DM_VK_FSR4_JX", 1.0);
    float jy = o->jitter[1] * (float)VKA_ENVF("DM_VK_FSR4_JY", 1.0);
    float mv0 = o->mv[0] != 0.0f ? o->mv[0] : 1.0f;
    float mv1 = o->mv[1] != 0.0f ? o->mv[1] : 1.0f;
    float mx = mv0 * (float)VKA_ENVF("DM_VK_FSR4_MX", 1.0) / (float)rw;
    float my = mv1 * (float)VKA_ENVF("DM_VK_FSR4_MY", 1.0) / (float)rh;

    f4_consts k;
    memset(&k, 0, sizeof k);
    k.inv_size[0] = 1.f / (float)F.spec.uw; k.inv_size[1] = 1.f / (float)F.spec.uh;
    k.scale[0] = (float)F.spec.uw / (float)rw; k.scale[1] = (float)F.spec.uh / (float)rh;
    k.inv_scale[0] = 1.f / k.scale[0]; k.inv_scale[1] = 1.f / k.scale[1];
    k.jitter[0] = jx; k.jitter[1] = jy;
    k.mv_scale[0] = mx; k.mv_scale[1] = my;
    k.tex_size[0] = (float)F.spec.uw; k.tex_size[1] = (float)F.spec.uh;
    k.max_render_size[0] = (float)rw; k.max_render_size[1] = (float)rh;
    k.width = F.spec.uw; k.height = F.spec.uh;
    k.reset = reset ? 1u : 0u;
    k.width_lr = rw; k.height_lr = rh;
    k.pre_exposure = pe;
    k.previous_pre_exposure = (first_imgs || reset || F.prev_pre_exp <= 0.f) ? pe : F.prev_pre_exp;
    F.prev_pre_exp = pe;

    uint32_t mips = 0;
    for (uint32_t sz = rw > rh ? rw : rh; sz > 1u; sz >>= 1u) mips++;
    if (mips > 12u) mips = 12u;
    f4_spd spd = {mips, div_up(rw, 64u) * div_up(rh, 64u), {0, 0}, {1.f / (float)rw, 1.f / (float)rh}, pe, 0.f};

    // Timeline-semaphore non-blocking GPU/NPU architecture (CAND76, Second Pass):
    // Eliminates replay-thread stalls in npu_join by decoupling K1->NPU (retire_buf seq)
    // and NPU->K2 (host-signaled timeline semaphore F.npu_sem + plain HOST_WRITE barrier).
    // Requires vka_part_fsr4_can_kick() so K1 (CB1) and K2 (CB2) can never share one CB.
    int want_ev = F.ev_ready && VKA_ENV("DM_VK_FSR4_EVENT_SYNC", 1) &&
                  !VKA_ENV("DM_VK_FSR4_DEFER_SUB", 0) &&
                  !VKA_ENV("DM_VK_FSR4_EARLY_PREFIX", 0) &&
                  !VKA_ENV("DM_VK_FSR4_POST_OVERLAP", 0) &&
                  vka_part_fsr4_can_kick() &&
                  npu_ensure_worker();

    if (want_ev) {
        double t_frame0 = now_ms();
        VkCommandBuffer cb = *cbp;
        vka_gbar_settle(cb);
        int enc_was = vka_enc_on();
        vka_enc_stop();

        int ev_batch = 1; // Always batch pre/post barriers in timeline-sync mode.
        // PULSE is independently persisted by the launcher. Older title environment
        // files explicitly force DM_VK_FSR4_PIPELINED=0 after user overrides.
        uint64_t frame = vka_exec_replay_frame();
        int prev = slot ^ 1;
        f4_pipe_meta *prior = &F.pipe_meta[prev];
        int requested = VKA_ENV("DM_VK_ASTRA_PULSE", 1) == 1;
        // Only opt LSFG into the existing timeline path when the previous
        // 3D output can carry a corresponding motion snapshot to present.
        int fg = vka_fg_enabled();
        int dm_fps_cap_get(void);
        duet_size dims = {(uint32_t)F.spec.id, rw, rh, ow, oh};
        int duet = fg && requested && vka_duet_enabled() && dm_fps_cap_get() == 30 &&
                   duet_eligible_size(dims, VKA_ENV("DM_VK_ASTRA_DUET_HD", 1) == 1) &&
                   motion && motion->f.vk == VK_FORMAT_R16G16_SFLOAT &&
                   vka_fgui_cut() && !vka_fgui_layer() && VKA_ENV("DM_LSFG_ADAPTIVE", 1);
        int want_pipe = requested && (!fg || duet) && !enc &&
                        !sl && !dl && (src->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
                        dst->f.vk == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
                        !first_imgs && !reset && !size_changed && !F.pipe_meta[slot].valid &&
                        !vka_exec_has_fsr4_wait() &&
                        VKA_ENV("DM_VK_FSR4_CIVAC_IN", 1) && VKA_ENV("DM_VK_FSR4_CIVAC_OUT", 1);
        if (want_pipe && prior->valid &&
            (prior->frame + 1 != frame || prior->seq != F.npu_seq ||
             (!drs_on && (prior->rw != rw || prior->rh != rh)) || prior->sfmt != color_fmt ||
             prior->preset != preset || prior->narrow != narrow_bar ||
             !F.color_copy_inited[prev] || !F.color_copy[prev].view))
            want_pipe = 0;
        if (want_pipe && !ensure_color_copy(slot, color_fmt, rw, rh)) want_pipe = 0;
        int floor_hd = VKA_ENV("DM_VK_ASTRA_FLOOR_HD", 1) == 1;
        int floor_graph = F.spec.id == VKA_FSR4_GRAPH_P26_720 ||
                          (floor_hd && F.spec.id == VKA_FSR4_GRAPH_P26_1080);
        int floor_kind = (want_pipe && floor_graph && (!fg || floor_hd)) ? (fg ? 2 : 1) : 0;
        vka_astra_floor_event(floor_kind);
        if (!want_pipe) {
            for (int i = 0; i < 2; ++i) {
                if (!F.pipe_meta[i].valid) continue;
                (void)npu_wait_slot(i, NULL);
                if (!vka_hung()) pulse_reclaim(cb, i, F.pipe_meta[i].narrow);
                F.pipe_meta[i].valid = 0;
            }
        }
        static _Thread_local int last_pipe = -1;
        static _Thread_local unsigned logged;
        if (want_pipe != last_pipe && logged < 32) {
            VLOG("ASTRA PULSE requested=%d active=%d reset=%d pending=%d", requested, want_pipe, reset, prior->valid);
            ++logged;
            last_pipe = want_pipe;
        }

        // Wait only on our own tensor slot (Frame N-2, already retired in steady state).
        double t_j0 = timing ? now_ms() : 0.0;
        f4_npu_result prev_res = {0};
        int has_prev_res = npu_wait_slot(slot, &prev_res);
        double join_ms = timing ? (now_ms() - t_j0) : 0.0;
        if (atomic_load_explicit(&f4_npu.qnn_failed, memory_order_acquire) || vka_hung()) {
            if (enc_was) vka_enc_start(cb);
            if (drain_event_slots(1)) {
                f4_cleanup();
            } else {
                stop_npu_worker();
                stop_post_worker();
            }
            F.state = -1;
            return 0;
        }

        uint64_t seq = ++F.npu_seq;
        int out_mode = 0;
        int post_mode = want_pipe ? F4_POST_EV_PIPE : F4_POST_EV_SYNC;

        if (want_pipe) {
            int had_prev = F.pipe_meta[prev].valid;
            int cs_post = had_prev ? pick_cpu_slot() : -1;
            int cs_pre = had_prev && cs_post < 0 ? -1 : pick_cpu_slot_except(cs_post);
            if (cs_pre < 0) {
                if (enc_was) vka_enc_start(cb);
                stop_npu_worker();
                stop_post_worker();
                F.state = -1;
                return 0;
            }
            if (had_prev) {
                const f4_pipe_meta *pm = &F.pipe_meta[prev];
                f4_prepare_k2_cpu_slot(cs_post, pm->preset, &F.presets[pm->preset], &pm->k, F.color_copy[prev].view);
                // Bind wait on prev's timeline value (from Frame N-1) to exact cb.
                vka_exec_set_fsr4_wait(cb, F.npu_sem, pm->seq);
                f4_emit_host_write_inval(cb);
                const f4_post_job job_post = {
                    .pipeline = astra_k2_pick(&F.presets[pm->preset], &pm->k),
                    .slot = prev, .cpu_slot = cs_post, .narrow = pm->narrow, .batch_bar = ev_batch,
                };
                record_f4_post(cb, &job_post);
                F.pipe_meta[prev].valid = 0; // acquire consumed even if output fails
                if (use_fast) {
                    record_f4_fast_blit(cb, dst, d, ow, oh);
                    out_mode = 1;
                } else {
                    int orv = record_f4_output(cb, F.color_copy[prev].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, pm->jx, pm->jy, pm->rw, pm->rh, F.color_copy_w[prev], F.color_copy_h[prev], dst, d, pm->enc, tight);
                    if (!orv) {
                        uint64_t cf = vka_exec_cur_fence();
                        F.slot_retire_fence[prev] = cf;
                        F.cpu_retire_fence[cs_post] = cf;
                        F.ev_mode_active = 1;
                        if (enc_was) vka_enc_start(cb);
                        return 0;
                    }
                    out_mode = orv == 2 ? 2 : 0;
                }
            }

            f4_prep_pre_barriers(cb, src, depth, motion, first_imgs, size_changed, tight, ev_batch);
            f4_prepare_cpu_slot(cs_pre, preset, P, &k, &spd, vmv, vdep, vcol);
            f4_record_spd_k1(cb, P, slot, cs_pre, rw, rh);
            f4_emit_k1_release_signal(cb, slot, (uint32_t)seq, narrow_bar);

            double t_kick0 = timing ? now_ms() : 0.0;
            vka_fsr4_part part;
            int kicked = vka_part_split_fsr4_kick(&part);
            if (kicked <= 0 || !vka_part_fsr4_record(&part)) {
                VRED_ONCE("FSR4 NPU: tl-pipe prefix kick or continuation failed (%d)", kicked);
                vka_exec_clear_fsr4_wait(cb);
                stop_npu_worker();
                stop_post_worker();
                *cbp = VK_NULL_HANDLE;
                F.state = -1;
                return 0;
            }
            *cbp = part.next;
            cb = part.next;
            int cap30 = dm_fps_cap_get() == 30;
            int coast_hd = VKA_ENV("DM_VK_ASTRA_COAST_HD", 1) == 1 &&
                           (F.spec.id == VKA_FSR4_GRAPH_P26_720 || F.spec.id == VKA_FSR4_GRAPH_P26_1080);
            int npu_mode = !cap30 ? 0 : ((!fg && F.spec.id == VKA_FSR4_GRAPH_P26_720) ? 1 : (coast_hd ? 2 : 0));
            npu_enqueue_event(preset, slot, seq, timing, t_kick0, npu_mode);
            f4_copy_src_to_slot(cb, src, depth, motion, slot, rw, rh);

            F.pipe_meta[slot] = (f4_pipe_meta){
                .valid = 1, .frame = frame, .preset = preset, .narrow = narrow_bar, .enc = enc,
                .seq = seq, .rw = rw, .rh = rh, .jx = jx, .jy = jy, .sfmt = color_fmt, .k = k,
            };
            uint64_t cur_f = vka_exec_cur_fence();
            F.slot_retire_fence[slot] = cur_f;
            F.cpu_retire_fence[cs_pre] = cur_f;
            if (had_prev) {
                F.slot_retire_fence[prev] = cur_f;
                F.cpu_retire_fence[cs_post] = cur_f;
            }
            F.last_preset = preset;
            F.last_rw = rw;
            F.last_rh = rh;
            F.last_ow = ow;
            F.last_oh = oh;
            F.next_slot = slot ^ 1;
            F.post_pending = 1;
            F.ev_mode_active = 1;

            if (!had_prev) {
                int prv = record_f4_passthrough(cb, vcol, rw, rh, dst, d, enc, tight);
                if (!prv) {
                    if (enc_was) vka_enc_start(cb);
                    return 0;
                }
                out_mode = prv == 2 ? 2 : 0;
            }
            if (duet) {
                vka_duet_output(frame, seq, had_prev ? prior->seq : 0, dims);
                // Only non-jittered low-resolution motion with inverted depth.
                if (vka_astra_native() && orig && (orig->flags & 14u) == 10u)
                    vka_astra_capture(cb, vmv, vdep, rw, rh, mx * rw, my * rh, frame);
            }
        } else {
            // Tier 1 (Default ON, +0 frames latency):
            // CB1: SPD + K1 + UCHE HOST_READ clean + FOREIGN rel + FillBuffer(seq32) + HOST_READ -> kick!
            // CB2: waits on host-signaled F.npu_sem >= seq at vkQueueSubmit -> HOST_WRITE UCHE inval ->
            //      FOREIGN acq -> K2 -> P_COPY_DIRECT (B10G11R11). Zero VkEvent, zero replay stall.
            int cs = pick_cpu_slot();
            if (cs < 0) {
                if (enc_was) vka_enc_start(cb);
                stop_npu_worker();
                stop_post_worker();
                F.state = -1;
                return 0;
            }
            f4_prepare_cpu_slot(cs, preset, P, &k, &spd, vmv, vdep, vcol);
            f4_prep_pre_barriers(cb, src, depth, motion, first_imgs, size_changed, tight, ev_batch);
            f4_record_spd_k1(cb, P, slot, cs, rw, rh);
            f4_emit_k1_release_signal(cb, slot, (uint32_t)seq, narrow_bar);

            double t_kick0 = timing ? now_ms() : 0.0;
            vka_fsr4_part part;
            int kicked = vka_part_split_fsr4_kick(&part);
            if (kicked <= 0 || !vka_part_fsr4_record(&part)) {
                VRED_ONCE("FSR4 NPU: tl-sync prefix kick or continuation failed (%d)", kicked);
                vka_exec_clear_fsr4_wait(cb);
                stop_npu_worker();
                stop_post_worker();
                *cbp = VK_NULL_HANDLE;
                F.state = -1;
                return 0;
            }
            *cbp = part.next;
            cb = part.next;
            npu_enqueue_event(preset, slot, seq, timing, t_kick0, 0);
            // Bind wait on host-signaled F.npu_sem >= seq to exact CB2!
            vka_exec_set_fsr4_wait(cb, F.npu_sem, seq);

            f4_emit_host_write_inval(cb);
            const f4_post_job job_ev = {
                .pipeline = astra_k2_pick(P, &k), .slot = slot, .cpu_slot = cs,
                .narrow = narrow_bar, .batch_bar = ev_batch,
            };
            record_f4_post(cb, &job_ev);
            restore_f4_inputs(cb, src, depth, motion, ev_batch);
            if (!tight) vka_barrier(cb);

            uint64_t cur_f = vka_exec_cur_fence();
            F.slot_retire_fence[slot] = cur_f;
            F.cpu_retire_fence[cs] = cur_f;
            F.last_preset = preset;
            F.last_rw = rw;
            F.last_rh = rh;
            F.last_ow = ow;
            F.last_oh = oh;
            F.next_slot = slot ^ 1;
            F.post_pending = 1;
            F.ev_mode_active = 1;

            if (use_fast) {
                record_f4_fast_blit(cb, dst, d, ow, oh);
                out_mode = 1;
            } else {
                int orv = record_f4_output(cb, vcol, VK_IMAGE_LAYOUT_GENERAL, jx, jy, rw, rh, rw, rh, dst, d, enc, tight);
                if (!orv) {
                    if (enc_was) vka_enc_start(cb);
                    return 0;
                }
                out_mode = orv == 2 ? 2 : 0;
            }
            if (!tight) vka_barrier(cb);
        }

        F.frame_idx++;
        if (enc_was) vka_enc_start(cb);
        f4_log_stats(preset, slot, rw, rh, ow, oh, enc, timing,
                     has_prev_res && prev_res.state == F4_NPU_DONE,
                     prev_res.htp_ms, prev_res.prefix_ms, prev_res.civac_ms, join_ms,
                     t_frame0, post_mode, 1, out_mode, ev_batch);
        return 1;
    }

    // Legacy P26 path (DM_VK_FSR4_EVENT_SYNC=0 or fallback): drain any prior event-mode slots first.
    if (F.ev_mode_active) {
        int pending[2] = { F.pipe_meta[0].valid, F.pipe_meta[1].valid };
        if (!drain_event_slots(1)) {
            stop_npu_worker();
            stop_post_worker();
            F.state = -1;
            return 0;
        }
        if (pending[0] || pending[1]) {
            int was = vka_enc_on();
            vka_enc_stop();
            for (int i = 0; i < 2; ++i)
                if (pending[i]) pulse_reclaim(*cbp, i, F.pipe_meta[i].narrow);
            if (was) vka_enc_start(*cbp);
        }
    }

    if (VKA_ENV("DM_VK_FSR4_EARLY_PREFIX", 0)) {
        vka_part_split_fsr4_early();
        if (!*cbp) {
            stop_npu_worker();
            stop_post_worker();
            F.state = -1;
            return 0;
        }
    }
    f4_prepare_cpu_slot(slot, preset, P, &k, &spd, vmv, vdep, vcol);

    double t_frame0 = now_ms();
    VkCommandBuffer cb = *cbp;
    vka_gbar_settle(cb);
    int enc_was = vka_enc_on();
    vka_enc_stop();
    f4_prep_pre_barriers(cb, src, depth, motion, first_imgs, size_changed, tight, batch_bar);
    f4_record_spd_k1(cb, P, slot, slot, rw, rh);
    tensor_foreign_bar2(cb, slot, narrow_bar, 1);

    const f4_post_job job = {.pipeline = P->p_k2, .slot = slot, .cpu_slot = slot, .narrow = narrow_bar, .batch_bar = batch_bar};
    double split_ms = 0.0, htp_ms = 0.0, civac_ms = 0.0, join_ms = 0.0;
    int used_secondary = 0, qnn_ok = 0, output_recorded = 0, out_mode = use_fast ? 1 : 0;
    vka_fsr4_part part;
    int use_worker = npu_worker_ready(slot);
    double t_split0 = timing ? now_ms() : 0.0;
    int async = use_worker ? vka_part_split_fsr4_async(F.fence, &part) : 0;
    if (async > 0) {
        int can_defer = orig && vka_worker_on() && VKA_ENV("DM_VK_FSR4_DEFER_SUB", 0) && !vka_exec_defer_active() && tight &&
                        (use_fast || (VKA_ENV("DM_VK_FSR4_ASYNC_COPY", 0) && !VKA_ENV("DM_VK_XP_TS", 0) && vka_dlss_scale_alpha_cached(dst, ow, oh))) &&
                        ensure_defer_pool();
        npu_launch(preset, slot, timing, t_split0);
        if (can_defer) {
            VkCommandBuffer k2cb = F.k2_cb[slot];
            VkResult kr = vk.vkResetCommandBuffer(k2cb, 0);
            VkCommandBufferBeginInfo kbi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            if (!kr) kr = vk.vkBeginCommandBuffer(k2cb, &kbi);
            int rec_k2 = 0;
            if (!kr) {
                record_f4_post(k2cb, &job);
                restore_f4_inputs(k2cb, src, depth, motion, batch_bar);
                if (use_fast) {
                    record_f4_fast_blit(k2cb, dst, d, ow, oh);
                    rec_k2 = 1;
                } else {
                    rec_k2 = record_f4_reference(k2cb, vcol, jx, jy, rw, rh, rw, rh, dst, d, enc);
                }
                vka_barrier(k2cb);
                kr = vk.vkEndCommandBuffer(k2cb);
            }
            if (!kr && rec_k2 && vka_part_fsr4_record(&part)) {
                *cbp = part.next;
                F.defer.active = 1;
                F.defer.slot = slot;
                F.defer.preset = preset;
                F.defer.timing = timing;
                F.defer.batch_bar = batch_bar;
                F.defer.use_fast = use_fast;
                F.defer.tight = tight;
                F.defer.enc = enc;
                F.defer.sl = sl;
                F.defer.dl = dl;
                F.defer.sfmt = sfmt;
                F.defer.sx = s->xoffset;
                F.defer.sy = s->yoffset;
                F.defer.iw = (int)rw;
                F.defer.ih = (int)rh;
                F.defer.dx = d->xoffset;
                F.defer.dy = d->yoffset;
                F.defer.ow = ow;
                F.defer.oh = oh;
                F.defer.rw = rw;
                F.defer.rh = rh;
                F.defer.t_frame0 = t_frame0;
                F.defer.orig = *orig;
                memset(F.defer.orig.tex, 0, sizeof F.defer.orig.tex);
                F.defer.src = vka_tex_ref(src);
                F.defer.dst = vka_tex_ref(dst);
                F.defer.depth = vka_tex_ref(depth);
                F.defer.motion = vka_tex_ref(motion);
                if (enc_was) vka_enc_start(*cbp);
                return 1;
            }
            f4_npu_result res_fail = npu_join(slot);
            (void)vka_part_fsr4_retire(F.fence, res_fail.waited);
            async = -1;
        } else {
            int recorded = vka_part_fsr4_record(&part);
            if (recorded) *cbp = part.next;
            cb = *cbp;
            if (recorded) {
                record_f4_post(cb, &job);
                restore_f4_inputs(cb, src, depth, motion, batch_bar);
                if (use_fast && tight) {
                    record_f4_fast_blit(cb, dst, d, ow, oh);
                    output_recorded = 1;
                    out_mode = 1;
                } else if (!use_fast && tight && VKA_ENV("DM_VK_FSR4_ASYNC_COPY", 0) &&
                           !VKA_ENV("DM_VK_XP_TS", 0) && vka_dlss_scale_alpha_cached(dst, ow, oh)) {
                    int orv = record_f4_output(cb, vcol, VK_IMAGE_LAYOUT_GENERAL, jx, jy, rw, rh, rw, rh, dst, d, enc, tight);
                    output_recorded = orv != 0;
                    if (orv == 2) out_mode = 2;
                }
            }
            double join_start = timing ? now_ms() : 0.0;
            f4_npu_result result = npu_join(slot);
            if (timing) join_ms = now_ms() - join_start;
            if (!recorded || !vka_part_fsr4_retire(F.fence, result.waited) || vka_hung()) {
                async = -1;
            } else {
                npu_prefix_retired(slot);
                qnn_ok = result.state == F4_NPU_DONE;
                if (!qnn_ok && !vka_part_fsr4_cancel(&part)) async = -1;
                split_ms = result.prefix_ms;
                htp_ms = result.htp_ms;
                civac_ms = result.civac_ms;
            }
        }
    } else if (!async) {
        if (!vka_part_split_sync(F.fence)) {
            async = -1;
        } else {
            split_ms = timing ? now_ms() - t_split0 : 0.0;
            npu_prefix_retired(slot);
            cb = *cbp;
            qnn_ok = qnn_and_record_post(cb, preset, &job, &htp_ms, timing ? &civac_ms : NULL, &used_secondary);
        }
    }
    if (async < 0) {
        VRED_ONCE("FSR4 NPU: prefix or continuation failed");
        stop_npu_worker();
        stop_post_worker();
        *cbp = VK_NULL_HANDLE;
        F.state = -1;
        return 0;
    }
    if (!qnn_ok) {
        restore_f4_inputs(cb, src, depth, motion, batch_bar);
        if (enc_was) vka_enc_start(cb);
        f4_cleanup();
        F.state = -1;
        return 0;
    }
    F.last_preset = preset;
    F.last_rw = rw; F.last_rh = rh;
    F.last_ow = ow; F.last_oh = oh;
    F.next_slot = slot ^ 1;
    F.post_pending = 1;
    if (!async) restore_f4_inputs(cb, src, depth, motion, batch_bar);

    if (!tight) vka_barrier(cb);
    if (!output_recorded && use_fast) {
        record_f4_fast_blit(cb, dst, d, ow, oh);
        out_mode = 1;
    } else if (!output_recorded) {
        int orv = record_f4_output(cb, vcol, VK_IMAGE_LAYOUT_GENERAL, jx, jy, rw, rh, rw, rh, dst, d, enc, tight);
        if (!orv) {
            if (enc_was) vka_enc_start(cb);
            return 0;
        }
        out_mode = orv == 2 ? 2 : 0;
    }
    F.frame_idx++;
    if (!tight) vka_barrier(cb);
    if (enc_was) vka_enc_start(cb);
    f4_log_stats(preset, slot, rw, rh, ow, oh, enc, timing, 1, htp_ms, split_ms, civac_ms, join_ms,
                 t_frame0, async ? F4_POST_WORKER : (used_secondary ? F4_POST_OVERLAP : F4_POST_SYNC),
                 output_recorded, out_mode, batch_bar);
    return 1;
}

#else
void vka_fsr4_deactivate(void) {}
int vka_fsr4_defer_pending(void) { return 0; }
int vka_fsr4_defer_ready(void) { return 0; }
int vka_fsr4_defer_complete(VkCommandBuffer fb_cb, VkCommandBuffer *out_cb, int *used_fb, int *npu_ok_out) {
    (void)fb_cb; *out_cb = VK_NULL_HANDLE; *used_fb = 0; if (npu_ok_out) *npu_ok_out = 0; return 1;
}
int vka_dlss_fsr4_ex(VkCommandBuffer *cbp, const p_dlss *orig, vka_img *src, uint32_t sl, VkFormat sfmt, vka_img *dst, uint32_t dl, int enc, vka_img *depth, vka_img *motion, const p_dlss_t2t *o, float pre_exposure) {
    (void)orig; (void)sl; (void)dl;
    return vka_dlss_fsr4(cbp, src, sfmt, dst, enc, depth, motion, o, pre_exposure);
}

int vka_dlss_fsr4(VkCommandBuffer *cbp, vka_img *src, VkFormat sfmt, vka_img *dst, int enc, vka_img *depth, vka_img *motion, const p_dlss_t2t *o, float pre_exposure) {
    (void)cbp; (void)src; (void)sfmt; (void)dst; (void)enc; (void)depth; (void)motion; (void)o; (void)pre_exposure;
    static _Atomic int noted;
    if (!atomic_exchange(&noted, 1)) VLOG("FSR4 NPU: not in this build (NX_FSR4_NPU=OFF); falling back to Snapdragon GSR2");
    return 0;
}

#endif
