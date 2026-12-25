// Clean-room C implementation of Qualcomm QNN HTP v79 runtime management and zero-copy
// AHardwareBuffer/dmabuf shared tensor binding for FSR 4.1.1 INT8 neural passes.
#include "vka.h"
#include "vka_fsr4_qnn.h"
#include <string.h>

#define F4_ALIGN16K(n) (((n) + VKA_FSR4_SLOT_ALIGN - 1u) & ~(VKA_FSR4_SLOT_ALIGN - 1u))
#define F4_SPEC(id_, tag_, path_, uw_, uh_, ih_, iw_, oh_, ow_) \
    { (id_), (tag_), (path_), (uw_), (uh_), (ih_), (iw_), (oh_), (ow_), \
      (1u * (ih_) * (iw_) * 32u), (1u * (oh_) * (ow_) * 32u), \
      F4_ALIGN16K(1u * (ih_) * (iw_) * 32u), F4_ALIGN16K(1u * (oh_) * (ow_) * 32u), \
      2u * F4_ALIGN16K(1u * (ih_) * (iw_) * 32u) + 2u * F4_ALIGN16K(1u * (oh_) * (ow_) * 32u) }

static const vka_fsr4_graph_spec k_graphs[VKA_FSR4_GRAPH_COUNT] = {
    F4_SPEC(VKA_FSR4_GRAPH_LEGACY_1080, "p21-1080", "v79/nf4up_k1h.bin",         1920u, 1080u, 540u, 480u, 540u, 480u),
    F4_SPEC(VKA_FSR4_GRAPH_P26_1080,    "p26-1080", "v79/p26/nf4up_k1h.bin",     1920u, 1080u, 540u, 480u, 540u, 480u),
    F4_SPEC(VKA_FSR4_GRAPH_P26_900,     "p26-900",  "v79/p26/nf4up_k1h_450.bin", 1600u,  900u, 450u, 480u, 450u, 400u),
    F4_SPEC(VKA_FSR4_GRAPH_P26_720,     "p26-720",  "v79/p26/nf4up_k1h_360.bin", 1280u,  720u, 360u, 480u, 360u, 320u),
};

const vka_fsr4_graph_spec *vka_fsr4_graph_info(int graph_id) {
    if (graph_id < 0 || graph_id >= VKA_FSR4_GRAPH_COUNT) graph_id = VKA_FSR4_GRAPH_LEGACY_1080;
    return &k_graphs[graph_id];
}

int vka_fsr4_parse_graph(const char *val) {
    if (!val || !*val) return VKA_FSR4_GRAPH_LEGACY_1080;
    if (!strcmp(val, "0") || !strcmp(val, "legacy") || !strcmp(val, "p21")) return VKA_FSR4_GRAPH_LEGACY_1080;
    if (!strcmp(val, "1") || !strcmp(val, "1080") || !strcmp(val, "p26-1080")) return VKA_FSR4_GRAPH_P26_1080;
    if (!strcmp(val, "2") || !strcmp(val, "900") || !strcmp(val, "p26-900")) return VKA_FSR4_GRAPH_P26_900;
    if (!strcmp(val, "3") || !strcmp(val, "720") || !strcmp(val, "p26-720")) return VKA_FSR4_GRAPH_P26_720;
    return VKA_FSR4_GRAPH_LEGACY_1080;
}

#if defined(__ANDROID__) && defined(NX_FSR4_NPU)

#include <android/hardware_buffer.h>
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

typedef int (*pfn_remote_handle_control)(uint32_t req, void *data, uint32_t len);
typedef Qnn_ErrorHandle_t (*pfn_qnn_get_providers)(const QnnInterface_t ***list, uint32_t *n);
typedef Qnn_ErrorHandle_t (*pfn_qnn_sys_get_providers)(const QnnSystemInterface_t ***list, uint32_t *n);

typedef struct {
    int ready;
    Qnn_ContextHandle_t ctx;
    Qnn_GraphHandle_t graph;
    Qnn_Tensor_t in_t[2], out_t[2];
    Qnn_MemHandle_t in_mh[2], out_mh[2];
    char *names[4];
    uint32_t *dims[4];
    uint8_t *dyns[4];
    void *qextra[4];
} qnn_preset;

typedef struct {
    int enabled, active, blocked;
    unsigned warm, n, slow, windows;
    unsigned coast, stable, mode, hd_trips, bad_wins;
    double ms, limit;
} breeze_state;

struct vka_fsr4_qnn {
    breeze_state breeze;
    pthread_mutex_t mu;
    char dir[512];
    char power_mode[32];
    char cur_power_mode[32];
    vka_fsr4_graph_spec spec;
    int bus_max;
    void *lib_cdsp, *lib_sys, *lib_htp;
    const QnnSystemInterface_ImplV1_11_t *S;
    const QnnInterface_ImplV2_36_t *Q;
    Qnn_LogHandle_t logger;
    Qnn_BackendHandle_t backend;
    Qnn_DeviceHandle_t device;
    const QnnHtpDevice_PerfInfrastructure_t *perf;
    uint32_t power_id;
    int has_power_id;
    int allow_sleep;
    AHardwareBuffer *ahb;
    int dmabuf_fd;
    uint8_t *mapped;
    size_t dline;
    // Persistent 1-helper worker for 2-thread parallel dc civac (DM_VK_FSR4_CIVAC_THREADS=2).
    pthread_mutex_t cmu;
    pthread_cond_t ccv, cdone;
    pthread_t cth;
    int cstarted, cfailed, cbusy, cquit;
    const uint8_t *cptr;
    size_t clen;
    qnn_preset presets[2];
};

static double mono_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static size_t query_dcache_line(void) {
#if defined(__aarch64__)
    uint64_t ctr = 0;
    __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
    size_t sz = (size_t)4u << ((ctr >> 16) & 0xfu);
    return sz >= 16u ? sz : 64u;
#else
    return 64u;
#endif
}

static void civac_range(const void *ptr, size_t bytes, size_t line) {
#if defined(__aarch64__)
    if (!ptr || !bytes) return;
    uintptr_t p = (uintptr_t)ptr & ~(uintptr_t)(line - 1);
    uintptr_t end = ((uintptr_t)ptr + bytes + line - 1) & ~(uintptr_t)(line - 1);
    uintptr_t step4 = line * 4u;
    if (VKA_ENV("DM_VK_FSR4_CIVAC_UNROLL", 1)) {
        for (; p < end && end - p >= step4; p += step4) {
            uintptr_t p1 = p + line, p2 = p + line * 2u, p3 = p + line * 3u;
            __asm__ volatile("dc civac, %0\n\tdc civac, %1\n\tdc civac, %2\n\tdc civac, %3"
                             : : "r"(p), "r"(p1), "r"(p2), "r"(p3) : "memory");
        }
    }
    for (; p < end; p += line) __asm__ volatile("dc civac, %0" : : "r"(p) : "memory");
    __asm__ volatile("dsb sy" : : : "memory");
#else
    (void)ptr; (void)bytes; (void)line;
#endif
}

static void *civac_worker_main(void *arg) {
    vka_fsr4_qnn *q = (vka_fsr4_qnn *)arg;
    pthread_setname_np(pthread_self(), "vk-fsr4-civac");
    pthread_mutex_lock(&q->cmu);
    for (;;) {
        while (!q->cbusy && !q->cquit) pthread_cond_wait(&q->ccv, &q->cmu);
        if (q->cquit) break;
        const uint8_t *p = q->cptr;
        size_t l = q->clen;
        pthread_mutex_unlock(&q->cmu);
        civac_range(p, l, q->dline);
        pthread_mutex_lock(&q->cmu);
        q->cbusy = 0;
        pthread_cond_signal(&q->cdone);
    }
    pthread_mutex_unlock(&q->cmu);
    return NULL;
}

static void stop_civac_pool(vka_fsr4_qnn *q) {
    if (!q->cstarted) return;
    pthread_mutex_lock(&q->cmu);
    q->cquit = 1;
    pthread_cond_signal(&q->ccv);
    pthread_mutex_unlock(&q->cmu);
    pthread_join(q->cth, NULL);
    q->cstarted = 0;
    q->cquit = 0;
    q->cbusy = 0;
}

static void civac_exec(vka_fsr4_qnn *q, const uint8_t *ptr, size_t bytes) {
    if (!ptr || !bytes) return;
    int threads = VKA_ENV("DM_VK_FSR4_CIVAC_THREADS", 1);
    if (threads >= 2 && bytes >= 262144u && !q->cfailed) {
        if (!q->cstarted) {
            pthread_attr_t attr;
            int err = pthread_attr_init(&attr);
            if (!err) {
                pthread_attr_setstacksize(&attr, 512u << 10);
                err = pthread_create(&q->cth, &attr, civac_worker_main, q);
                pthread_attr_destroy(&attr);
            }
            if (err) {
                q->cfailed = 1;
            } else {
                q->cstarted = 1;
            }
        }
        if (q->cstarted) {
            size_t half = (bytes / 2u) & ~(q->dline - 1u);
            if (half >= q->dline && bytes > half) {
                pthread_mutex_lock(&q->cmu);
                q->cptr = ptr + half;
                q->clen = bytes - half;
                q->cbusy = 1;
                pthread_cond_signal(&q->ccv);
                pthread_mutex_unlock(&q->cmu);
                civac_range(ptr, half, q->dline);
                pthread_mutex_lock(&q->cmu);
                while (q->cbusy) pthread_cond_wait(&q->cdone, &q->cmu);
                pthread_mutex_unlock(&q->cmu);
                return;
            }
        }
    }
    civac_range(ptr, bytes, q->dline);
}

static void qnn_log_cb(const char *fmt, uint32_t level, uint64_t ts, va_list args) {
    (void)ts;
    if (!fmt) return;
    const char *env = getenv("DM_VK_FSR4_LOG");
    int verbose = env && atoi(env);
    if (level > QNN_LOG_LEVEL_WARN && !verbose) return;
    char msg[512];
    vsnprintf(msg, sizeof msg, fmt, args);
    size_t n = strlen(msg);
    while (n > 0 && (msg[n - 1] == '\n' || msg[n - 1] == '\r')) msg[--n] = 0;
    if (level <= QNN_LOG_LEVEL_ERROR) VRED("QNN: %s", msg);
    else VLOG("QNN: %s", msg);
}

static void ensure_adsp_path(const char *fsr4_dir) {
    char adsp[600];
    snprintf(adsp, sizeof adsp, "%s/adsp", fsr4_dir);
    const char *cur = getenv("ADSP_LIBRARY_PATH");
    if (cur && strstr(cur, adsp)) return;
    char next[1024];
    if (cur && *cur) snprintf(next, sizeof next, "%s;%s", adsp, cur);
    else snprintf(next, sizeof next, "%s;/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp", adsp);
    setenv("ADSP_LIBRARY_PATH", next, 1);
}

static void request_unsigned_pd(vka_fsr4_qnn *q) {
    q->lib_cdsp = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!q->lib_cdsp) return;
    pfn_remote_handle_control ctl = (pfn_remote_handle_control)dlsym(q->lib_cdsp, "remote_handle_control");
    if (!ctl) return;
    struct {
        uint32_t domain;
        uint32_t enable;
    } req = {3u, 1u};
    int rc = ctl(4u, &req, (uint32_t)sizeof req);
    if (rc != 0) VLOG("FSR4 NPU: remote_handle_control unsigned PD returned %d (continuing)", rc);
}

static int extract_ahb_dmabuf(vka_fsr4_qnn *q, uint64_t min_bytes) {
    int sv[2] = {-1, -1};
    if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) != 0) return -1;
    int s = AHardwareBuffer_sendHandleToUnixSocket(q->ahb, sv[0]);
    if (s != 0) { close(sv[0]); close(sv[1]); return -1; }
    char payload[256], cbuf[CMSG_SPACE(sizeof(int) * 16)];
    struct iovec iov = {payload, sizeof payload};
    struct msghdr msg;
    memset(&msg, 0, sizeof msg);
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof cbuf;
    ssize_t nr = recvmsg(sv[1], &msg, MSG_CMSG_CLOEXEC);
    close(sv[0]);
    close(sv[1]);
    if (nr < 0) return -1;
    int out_fd = -1, matches = 0;
    for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm; cm = CMSG_NXTHDR(&msg, cm)) {
        if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS) {
            int n = (int)((cm->cmsg_len - CMSG_LEN(0)) / sizeof(int));
            int *fds = (int *)CMSG_DATA(cm);
            for (int i = 0; i < n; i++) {
                off_t sz = fds[i] >= 0 ? lseek(fds[i], 0, SEEK_END) : -1;
                if (fds[i] >= 0 && sz >= 0) lseek(fds[i], 0, SEEK_SET);
                if (fds[i] >= 0 && sz >= (off_t)min_bytes) {
                    matches++;
                    if (out_fd < 0) { out_fd = fds[i]; continue; }
                }
                if (fds[i] >= 0) close(fds[i]);
            }
        }
    }
    if (matches != 1 || (msg.msg_flags & (MSG_CTRUNC | MSG_TRUNC))) {
        if (out_fd >= 0) close(out_fd);
        return -1;
    }
    return out_fd;
}

static int apply_power_vote(vka_fsr4_qnn *q, const char *mode, int relax) {
    const char *eff = (mode && *mode) ? mode : q->power_mode;
    if (!q->has_power_id) {
        const QnnHtpDevice_Infrastructure_t *infra = NULL;
        if (!q->Q->deviceGetInfrastructure || q->Q->deviceGetInfrastructure(&infra) != QNN_SUCCESS_CODE || !infra || infra->infraType != QNN_HTP_DEVICE_INFRA_TYPE_PERF)
            return -1;
        q->perf = &infra->perfInfra;
        if (!q->perf->createPowerConfigId || !q->perf->setPowerConfig) return -1;
        if (q->perf->createPowerConfigId(0, 0, &q->power_id) != QNN_SUCCESS_CODE) return -1;
        q->has_power_id = 1;
    } else {
        if (!q->perf || !q->perf->setPowerConfig) return -1;
        if (q->breeze.active == relax && q->cur_power_mode[0] && !strcmp(q->cur_power_mode, eff)) return 0;
    }

    uint32_t dcvs_mode = QNN_HTP_POWERMODE_PERF;
    uint32_t dcvs_en = 1u;
    uint32_t core_min = QNN_HTP_VCORNER_TURBO, core_tgt = QNN_HTP_VCORNER_TURBO, core_max = QNN_HTP_VCORNER_TURBO;
    uint32_t bus_min = QNN_HTP_VCORNER_TURBO, bus_tgt = QNN_HTP_VCORNER_TURBO, bus_max = QNN_HTP_VCORNER_TURBO;
    uint32_t hmx_min = QNN_HTP_EXP_VCORNER_TUR, hmx_tgt = QNN_HTP_EXP_VCORNER_TUR, hmx_max = QNN_HTP_EXP_VCORNER_TUR;
    uint32_t hmx_perf = QNN_HTP_CLK_PERF_HIGH;
    uint32_t hmx_timeout_us = 300000u;
    int allow_sleep = 0;
    uint32_t sleep_lat = 100u;
    uint32_t rpc_poll = 9999u;
    int apply_bus_max = 1;

    if (!strcmp(eff, "idle")) {
        dcvs_mode = QNN_HTP_POWERMODE_POWER_SAVER;
        dcvs_en = 0u;
        core_min = core_tgt = core_max = QNN_HTP_VCORNER_DISABLE;
        bus_min = bus_tgt = bus_max = QNN_HTP_VCORNER_DISABLE;
        hmx_min = hmx_tgt = hmx_max = QNN_HTP_EXP_VCORNER_DISABLE;
        hmx_perf = QNN_HTP_CLK_PERF_LOW;
        hmx_timeout_us = 250u;
        allow_sleep = 1;
        sleep_lat = 500u;
        rpc_poll = 0u;
        apply_bus_max = 0;
    } else if (!strcmp(eff, "async_eco")) {
        dcvs_mode = QNN_HTP_POWERMODE_POWER_SAVER;
        core_min = bus_min = QNN_HTP_VCORNER_SVS2;
        core_tgt = bus_tgt = QNN_HTP_VCORNER_SVS;
        core_max = bus_max = QNN_HTP_VCORNER_NOM;
        hmx_min = QNN_HTP_EXP_VCORNER_LOW_SVS;
        hmx_tgt = hmx_max = QNN_HTP_EXP_VCORNER_SVS;
        hmx_perf = QNN_HTP_CLK_PERF_LOW;
        hmx_timeout_us = 250u;
        allow_sleep = 1;
        sleep_lat = 500u;
        rpc_poll = 0u;
        apply_bus_max = 0;
    } else if (!strcmp(eff, "async_mid")) {
        dcvs_mode = QNN_HTP_POWERMODE_POWER_SAVER;
        core_min = bus_min = QNN_HTP_VCORNER_SVS2;
        core_tgt = bus_tgt = QNN_HTP_VCORNER_NOM;
        core_max = bus_max = QNN_HTP_VCORNER_NOM;
        hmx_min = QNN_HTP_EXP_VCORNER_LOW_SVS;
        hmx_tgt = hmx_max = QNN_HTP_EXP_VCORNER_NOM;
        hmx_perf = QNN_HTP_CLK_PERF_LOW;
        hmx_timeout_us = 500u;
        allow_sleep = 1;
        sleep_lat = 200u;
        rpc_poll = 0u;
        apply_bus_max = 0;
    } else if (!strcmp(eff, "burst")) {
        core_min = core_tgt = core_max = QNN_HTP_VCORNER_MAX;
        bus_min = bus_tgt = bus_max = QNN_HTP_VCORNER_MAX;
        hmx_min = hmx_tgt = hmx_max = QNN_HTP_EXP_VCORNER_MAX;
    } else if (!strcmp(eff, "balanced") || !strcmp(eff, "nom")) {
        core_min = core_tgt = core_max = QNN_HTP_VCORNER_NOM;
        bus_min = bus_tgt = bus_max = QNN_HTP_VCORNER_NOM;
        hmx_min = hmx_tgt = hmx_max = QNN_HTP_EXP_VCORNER_NOM;
        allow_sleep = 1;
        sleep_lat = 1000u;
        rpc_poll = 0u;
    } else if (!strcmp(eff, "low")) {
        core_min = core_tgt = core_max = QNN_HTP_VCORNER_SVS;
        bus_min = bus_tgt = bus_max = QNN_HTP_VCORNER_SVS;
        hmx_min = hmx_tgt = hmx_max = QNN_HTP_EXP_VCORNER_SVS;
        allow_sleep = 1;
        sleep_lat = 1000u;
        rpc_poll = 0u;
    }
    q->bus_max = VKA_ENV("DM_VK_FSR4_BUS_MAX", 0) ? 1 : 0;
    if (apply_bus_max && q->bus_max) {
        // Vela v0.15.7 optimization: boost bus rail without raising core voltage (-0.36..-0.41 ms HTP latency).
        if (core_tgt == QNN_HTP_VCORNER_TURBO) {
            bus_min = bus_tgt = bus_max = QNN_HTP_VCORNER_MAX;
            allow_sleep = 0;
            sleep_lat = 100u;
            rpc_poll = 9999u;
        } else if (core_tgt == QNN_HTP_VCORNER_NOM) {
            bus_min = bus_tgt = bus_max = QNN_HTP_VCORNER_TURBO;
            sleep_lat = 100u;
        }
    }
    if (relax == 2) {
        // COAST leaves the REEF Turbo sleep, bus and HMX settings untouched (only rpc_poll=0).
        rpc_poll = 0;
    } else if (relax) {
        // Preserve all active voltage corners and the Turbo wake latency.
        allow_sleep = 1;
        rpc_poll = 0;
        hmx_timeout_us = 2000;
    }
    QnnHtpPerfInfrastructure_PowerConfig_t dcvs, lat, poll, hmx, hmx_to;
    memset(&dcvs, 0, sizeof dcvs);
    dcvs.option = QNN_HTP_POWER_OPT_DCVS_V3;
    dcvs.dcvsV3Config.contextId = q->power_id;
    dcvs.dcvsV3Config.setDcvsEnable = 1;
    dcvs.dcvsV3Config.dcvsEnable = dcvs_en;
    dcvs.dcvsV3Config.powerMode = dcvs_mode;
    dcvs.dcvsV3Config.setSleepLatency = 1;
    dcvs.dcvsV3Config.sleepLatency = sleep_lat;
    dcvs.dcvsV3Config.setSleepDisable = 1;
    dcvs.dcvsV3Config.sleepDisable = allow_sleep ? 0u : 1u;
    dcvs.dcvsV3Config.setBusParams = 1;
    dcvs.dcvsV3Config.busVoltageCornerMin = bus_min;
    dcvs.dcvsV3Config.busVoltageCornerTarget = bus_tgt;
    dcvs.dcvsV3Config.busVoltageCornerMax = bus_max;
    dcvs.dcvsV3Config.setCoreParams = 1;
    dcvs.dcvsV3Config.coreVoltageCornerMin = core_min;
    dcvs.dcvsV3Config.coreVoltageCornerTarget = core_tgt;
    dcvs.dcvsV3Config.coreVoltageCornerMax = core_max;

    memset(&lat, 0, sizeof lat);
    lat.option = QNN_HTP_POWER_OPT_RPC_CONTROL_LATENCY;
    lat.rpcControlLatencyConfig = sleep_lat;

    memset(&poll, 0, sizeof poll);
    poll.option = QNN_HTP_POWER_OPT_RPC_POLLING_TIME;
    poll.rpcPollingTimeConfig = rpc_poll;

    memset(&hmx, 0, sizeof hmx);
    hmx.option = QNN_HTP_POWER_OPT_HMX_V2;
    hmx.hmxV2Config.hmxPickDefault = 0;
    hmx.hmxV2Config.hmxVoltageCornerMin = hmx_min;
    hmx.hmxV2Config.hmxVoltageCornerTarget = hmx_tgt;
    hmx.hmxV2Config.hmxVoltageCornerMax = hmx_max;
    hmx.hmxV2Config.hmxPerfMode = hmx_perf;

    memset(&hmx_to, 0, sizeof hmx_to);
    hmx_to.option = QNN_HTP_POWER_OPT_HMX_TIMEOUT_INTERVAL_US;
    hmx_to.hmxTimeoutIntervalUsConfig = hmx_timeout_us;

    Qnn_ErrorHandle_t rc = 1;
    if (hmx_timeout_us > 0u) {
        const QnnHtpPerfInfrastructure_PowerConfig_t *cfgs5[] = {&dcvs, &lat, &poll, &hmx, &hmx_to, NULL};
        rc = q->perf->setPowerConfig(q->power_id, cfgs5);
        if (relax && rc != QNN_SUCCESS_CODE) return -1;
    }
    if (rc != QNN_SUCCESS_CODE) {
        const QnnHtpPerfInfrastructure_PowerConfig_t *cfgs4[] = {&dcvs, &lat, &poll, &hmx, NULL};
        rc = q->perf->setPowerConfig(q->power_id, cfgs4);
    }
    if (rc != QNN_SUCCESS_CODE) {
        const QnnHtpPerfInfrastructure_PowerConfig_t *cfgs3[] = {&dcvs, &lat, &poll, NULL};
        rc = q->perf->setPowerConfig(q->power_id, cfgs3);
    }
    if (rc != QNN_SUCCESS_CODE) {
        VRED_ONCE("FSR4 NPU: HTP setPowerConfig(%s) failed rc=0x%llx", eff, (unsigned long long)rc);
        return -1;
    }
    q->allow_sleep = allow_sleep;
    q->breeze.active = relax;
    if (!relax) {
        q->breeze.warm = q->breeze.n = q->breeze.slow = 0;
        q->breeze.ms = 0;
        q->breeze.stable = 0;
        q->breeze.bad_wins = 0;
        q->breeze.windows = 0;
    }
    snprintf(q->cur_power_mode, sizeof q->cur_power_mode, "%s", eff);
    return 0;
}

static int apply_power_profile(vka_fsr4_qnn *q, const char *mode) {
    return apply_power_vote(q, mode, 0);
}

// BREEZE/COAST is local to a QNN instance, protected by q->mu. Only real PULSE
// submissions tagged by the producer can qualify (pipe30=1: P26-720 BREEZE->COAST;
// pipe30=2: P26-1080 or DUET COAST-only rpc_poll=0 with sleep=off). No power RPC per frame.
// Keep the original pre-inference restore after an idle timeout.
static void breeze_before(vka_fsr4_qnn *q, int pipe30) {
    breeze_state *b = &q->breeze;
    if (!b->enabled) return;
    int allow_mode = (pipe30 == 1 && q->spec.id == VKA_FSR4_GRAPH_P26_720 && VKA_ENV("DM_VK_ASTRA_BREEZE", 1) == 1) ||
                     (pipe30 == 2 && (q->spec.id == VKA_FSR4_GRAPH_P26_720 || q->spec.id == VKA_FSR4_GRAPH_P26_1080) &&
                      VKA_ENV("DM_VK_ASTRA_COAST_HD", 1) == 1);
    int mode_changed = allow_mode && b->mode && b->mode != (unsigned)pipe30;
    if (!allow_mode || mode_changed || b->blocked || strcmp(q->cur_power_mode, "turbo")) {
        b->warm = b->n = b->slow = 0;
        b->ms = 0;
        if (!allow_mode || mode_changed) {
            b->stable = b->bad_wins = b->windows = 0;
        }
        if (mode_changed) {
            // A latency cooldown belongs to its mode. Backend failures stay terminal.
            if (b->coast == 1u) b->blocked = 0;
            b->mode = (unsigned)pipe30;
            b->coast = 0;
        }
        if (b->active) {
            if (apply_power_profile(q, NULL)) {
                // The backend refused the restore. Avoid repeated RPCs in
                // the frame loop. Invalidate the cache for the next idle cycle.
                q->cur_power_mode[0] = 0;
                b->enabled = 0;
                VRED_ONCE("ASTRA BREEZE: Turbo restore rejected, power state unknown");
            } else VLOG("ASTRA BREEZE: REEF Turbo restored");
        }
        return;
    }
    if (!b->mode) b->mode = (unsigned)pipe30;
    if (b->active || b->warm < 120) return;
    int vote = (pipe30 == 2 || b->coast == 2) ? 2 : 1;
    if (apply_power_vote(q, NULL, vote)) {
        b->blocked = 1;
        b->coast = 0;
        q->cur_power_mode[0] = 0; // the rejected request may have partially applied
        int rc = apply_power_profile(q, NULL);
        VLOG("ASTRA BREEZE: power request rejected, REEF restore rc=%d", rc);
        return;
    }
    if (pipe30 == 2) VLOG("ASTRA COAST HD: Turbo rpc_poll=0 sleep=off hmx_timeout_us=300000 (%s)", q->spec.tag);
    else if (vote == 2) VLOG("ASTRA COAST: Turbo rpc_poll=0 sleep=off hmx_timeout_us=300000");
    else VLOG("ASTRA BREEZE: P26-720 tl-pipe Turbo sleep=on rpc_poll=0 hmx_timeout_us=2000");
}
// COAST: latency trips in BREEZE transition to COAST; COAST HD uses bounded
// exponential cooldown (600/1200/2400/4800 clean Turbo jobs + 120 calibration)
// with trip decay after 128 clean active windows so transient scene-load spikes
// never permanently lock the session into rpc_poll=9999.
// Rejects and graph failures are always terminal.
static void coast_trip(breeze_state *b, int latency, int hd) {
    b->blocked = 1;
    b->bad_wins = 0;
    if (hd) {
        if (latency && b->active == 2 && VKA_ENV("DM_VK_ASTRA_COAST_HD", 1) == 1) {
            if (b->hd_trips < 4u) b->hd_trips++;
            b->coast = 1u;
        } else {
            b->coast = 0u;
        }
    } else {
        b->coast = latency && b->active == 1 && VKA_ENV("DM_VK_ASTRA_COAST", 1) ? 1u : 0u;
    }
    b->stable = 0;
}
static unsigned coast_hd_cooldown(const breeze_state *b) {
    unsigned shift = b->hd_trips > 0u ? (b->hd_trips - 1u) : 0u;
    if (shift > 3u) shift = 3u;
    return 600u << shift;   // 600, 1200, 2400, 4800 clean Turbo jobs
}
static void breeze_after(vka_fsr4_qnn *q, int pipe30, double dt, int ok) {
    breeze_state *b = &q->breeze;
    if (!b->enabled) return;
    int hd = (pipe30 == 2);
    int is1080 = q->spec.id == VKA_FSR4_GRAPH_P26_1080;
    int allow_mode = (pipe30 == 1 && q->spec.id == VKA_FSR4_GRAPH_P26_720 && VKA_ENV("DM_VK_ASTRA_BREEZE", 1) == 1) ||
                     (hd && (q->spec.id == VKA_FSR4_GRAPH_P26_720 || is1080) && VKA_ENV("DM_VK_ASTRA_COAST_HD", 1) == 1);
    // Do not try further power savings after a failed graph, even at startup.
    if (!ok) { coast_trip(b, 0, hd); return; }
    if (!allow_mode) return;
    double spike_thr = hd ? (is1080 ? 14.0 : 10.0) : 6.0;
    double max_base = (hd && is1080) ? 4.20 : (hd ? 2.00 : 1.80);
    double slow_thr = hd ? (is1080 ? 6.00 : 4.00) : 2.50;
    double turbo_stable_thr = (hd && is1080) ? 5.00 : (hd ? 2.80 : 2.50);
    if (b->blocked && b->coast == 1) {
        unsigned need_stable = hd ? coast_hd_cooldown(b) : 600u;
        if ((int)b->mode != pipe30 || b->active || strcmp(q->cur_power_mode, "turbo") || !(dt > 0 && dt < turbo_stable_thr)) {
            b->stable = 0;
        } else if (++b->stable >= need_stable) {
            b->coast = 2;
            b->blocked = 0;
            b->windows = 0;
            b->bad_wins = 0;
            if (hd) VLOG("ASTRA COAST HD: stable Turbo (%u jobs), begin fresh 120-job calibration (trips=%u, %s)",
                         need_stable, b->hd_trips, q->spec.tag);
            else VLOG("ASTRA COAST: stable Turbo, begin fresh 120-job calibration");
        }
        return;
    }
    if (b->blocked || strcmp(q->cur_power_mode, "turbo")) return;
    if (!(dt > 0.0) || dt >= spike_thr) {
        if (b->active) {
            coast_trip(b, dt >= spike_thr, hd);
            VLOG("ASTRA %s: latency guard %.3f ms, restoring before next inference", hd ? "COAST HD" : "BREEZE", dt);
        }
        b->warm = 0;
        b->n = b->slow = 0;
        b->bad_wins = 0;
        b->ms = 0;
        return;
    }
    if (!b->active) {
        b->ms += dt;
        if (++b->warm == 120) {
            double mean = b->ms / 120;
            b->ms = 0;
            if (mean > max_base) { b->warm = 0; return; }
            if (hd && is1080) {
                b->limit = mean + 1.25;
                if (b->limit < 4.00) b->limit = 4.00;
                if (b->limit > 5.50) b->limit = 5.50;
            } else if (hd) {
                b->limit = mean + 1.00;
                if (b->limit < 2.50) b->limit = 2.50;
                if (b->limit > 3.50) b->limit = 3.50;
            } else {
                b->limit = mean + 0.60;
                if (b->limit < 1.70) b->limit = 1.70;
                if (b->limit > 2.10) b->limit = 2.10;
            }
            VLOG("ASTRA %s: baseline %.3f ms, limit %.3f ms (%s)", hd ? "COAST HD" : "BREEZE", mean, b->limit, q->spec.tag);
        }
        return;
    }
    b->ms += dt;
    ++b->n;
    if (dt > slow_thr) ++b->slow;
    unsigned slow_cap = hd ? 6u : 4u;
    if (b->slow >= slow_cap || b->n == 32) {
        double mean = b->ms / b->n;
        if (b->slow >= slow_cap || mean > b->limit) {
            if (hd) b->windows = 0;
            unsigned need_bad = hd ? 2u : 1u;
            if (++b->bad_wins >= need_bad) {
                coast_trip(b, 1, hd);
                VLOG("ASTRA %s: latency guard n=%u mean=%.3f ms slow=%u, restoring before next inference",
                     hd ? "COAST HD" : "BREEZE", b->n, mean, b->slow);
            }
        } else {
            b->bad_wins = 0;
            ++b->windows;
            if (hd && !(b->windows % 128u) && b->hd_trips) --b->hd_trips;
            if (b->windows == 1u || !(b->windows % 128u)) {
                VLOG("ASTRA %s: active window mean=%.3f ms slow=%u (%s)", hd ? "COAST HD" : "BREEZE", mean, b->slow, q->spec.tag);
            }
        }
        b->n = b->slow = 0;
        b->ms = 0;
    }
}

static uint8_t *read_bin_file(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long len = ftell(f);
    if (len <= 0 || len > 128L * 1024L * 1024L || fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    uint8_t *buf = malloc((size_t)len);
    if (!buf) { fclose(f); return NULL; }
    size_t got = fread(buf, 1, (size_t)len, f);
    fclose(f);
    if (got != (size_t)len) { free(buf); return NULL; }
    *out_sz = (size_t)len;
    return buf;
}

static void tensor_fields(const Qnn_Tensor_t *t, uint32_t *rank, uint32_t **dims, uint32_t *dtype, const char **name, uint8_t **dyn, Qnn_QuantizeParams_t **qp) {
    if (t->version == QNN_TENSOR_VERSION_2) {
        if (rank) *rank = t->v2.rank;
        if (dims) *dims = t->v2.dimensions;
        if (dtype) *dtype = t->v2.dataType;
        if (name) *name = t->v2.name;
        if (dyn) *dyn = t->v2.isDynamicDimensions;
        if (qp) *qp = (Qnn_QuantizeParams_t *)&t->v2.quantizeParams;
    } else {
        if (rank) *rank = t->v1.rank;
        if (dims) *dims = t->v1.dimensions;
        if (dtype) *dtype = t->v1.dataType;
        if (name) *name = t->v1.name;
        if (dyn) *dyn = NULL;
        if (qp) *qp = (Qnn_QuantizeParams_t *)&t->v1.quantizeParams;
    }
}

static int clone_tensor(const Qnn_Tensor_t *src, Qnn_Tensor_t *dst, char **name_out, uint32_t **dims_out, uint8_t **dyn_out, void **qextra_out) {
    *dst = *src;
    uint32_t rank = 0, dtype = 0;
    uint32_t *sdims = NULL;
    uint8_t *sdyn = NULL;
    const char *sname = NULL;
    Qnn_QuantizeParams_t *sqp = NULL;
    tensor_fields(src, &rank, &sdims, &dtype, &sname, &sdyn, &sqp);
    (void)dtype;
    if (rank > 8) return 0;

    char *nc = sname ? strdup(sname) : strdup("");
    uint32_t *dc = (rank && sdims) ? malloc(rank * sizeof(uint32_t)) : NULL;
    uint8_t *dyc = (rank && sdyn) ? malloc(rank) : NULL;
    if (!nc || (rank && sdims && !dc) || (rank && sdyn && !dyc)) {
        free(nc); free(dc); free(dyc);
        return 0;
    }
    if (dc) memcpy(dc, sdims, rank * sizeof(uint32_t));
    if (dyc) memcpy(dyc, sdyn, rank);

    void *qx = NULL;
    Qnn_QuantizeParams_t qp = *sqp;
    if (qp.encodingDefinition == QNN_DEFINITION_DEFINED && qp.quantizationEncoding == QNN_QUANT_ENC_AXIS_SCALE_OFFSET &&
        qp.axisScaleOffsetEncoding.numScaleOffsets && qp.axisScaleOffsetEncoding.scaleOffset) {
        size_t bytes = qp.axisScaleOffsetEncoding.numScaleOffsets * sizeof(Qnn_ScaleOffset_t);
        qx = malloc(bytes);
        if (!qx) { free(nc); free(dc); free(dyc); return 0; }
        memcpy(qx, qp.axisScaleOffsetEncoding.scaleOffset, bytes);
        qp.axisScaleOffsetEncoding.scaleOffset = (Qnn_ScaleOffset_t *)qx;
    }

    if (dst->version == QNN_TENSOR_VERSION_2) {
        dst->v2.name = nc;
        dst->v2.dimensions = dc;
        dst->v2.isDynamicDimensions = dyc;
        dst->v2.quantizeParams = qp;
    } else {
        dst->v1.name = nc;
        dst->v1.dimensions = dc;
        dst->v1.quantizeParams = qp;
    }
    *name_out = nc;
    *dims_out = dc;
    *dyn_out = dyc;
    *qextra_out = qx;
    return 1;
}

static void preset_unload(vka_fsr4_qnn *q, int idx) {
    qnn_preset *p = &q->presets[idx];
    for (int s = 0; s < 2; s++) {
        if (p->in_mh[s]) { if (q->Q && q->Q->memDeRegister) q->Q->memDeRegister(&p->in_mh[s], 1); p->in_mh[s] = NULL; }
        if (p->out_mh[s]) { if (q->Q && q->Q->memDeRegister) q->Q->memDeRegister(&p->out_mh[s], 1); p->out_mh[s] = NULL; }
    }
    if (p->ctx) { if (q->Q && q->Q->contextFree) q->Q->contextFree(p->ctx, NULL); p->ctx = NULL; }
    for (int k = 0; k < 4; k++) {
        free(p->names[k]); p->names[k] = NULL;
        free(p->dims[k]); p->dims[k] = NULL;
        free(p->dyns[k]); p->dyns[k] = NULL;
        free(p->qextra[k]); p->qextra[k] = NULL;
    }
    p->graph = NULL;
    p->ready = 0;
}

static int matches_tensor(const Qnn_Tensor_t *t, const char *want_name, uint32_t want_h, uint32_t want_w) {
    if (t->version != QNN_TENSOR_VERSION_1 && t->version != QNN_TENSOR_VERSION_2) return 0;
    uint32_t rank, dtype, *dims;
    uint8_t *dyn;
    const char *name;
    Qnn_QuantizeParams_t *qp;
    tensor_fields(t, &rank, &dims, &dtype, &name, &dyn, &qp);
    const uint32_t shape[4] = {1u, want_h, want_w, 32u};
    uint32_t format = t->version == QNN_TENSOR_VERSION_2 ? t->v2.dataFormat : t->v1.dataFormat;
    return format == QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER && rank == 4 && dims && !memcmp(dims, shape, sizeof shape) &&
           dtype == QNN_DATATYPE_UFIXED_POINT_8 && name && !strcmp(name, want_name) &&
           qp->encodingDefinition == QNN_DEFINITION_DEFINED &&
           qp->quantizationEncoding == QNN_QUANT_ENC_SCALE_OFFSET &&
           qp->scaleOffsetEncoding.scale == 1.0f && qp->scaleOffsetEncoding.offset == -128 &&
           (!dyn || !(dyn[0] || dyn[1] || dyn[2] || dyn[3]));
}

static int load_preset_locked(vka_fsr4_qnn *q, int preset) {
    if (preset < 0 || preset > 1) return 0;
    qnn_preset *p = &q->presets[preset];
    if (p->ready) return 1;

    const char *file = (preset == VKA_FSR4_PRESET_ULTRAPERF) ? q->spec.rel_path : "v79/nf4_k1h.bin";
    char path[600];
    snprintf(path, sizeof path, "%s/%s", q->dir, file);
    size_t bin_sz = 0;
    uint8_t *bin = read_bin_file(path, &bin_sz);
    if (!bin) {
        VRED_ONCE("FSR4 NPU: cannot read graph binary %s", path);
        return 0;
    }

    QnnSystemContext_Handle_t sys_ctx = NULL;
    if (q->S->systemContextCreate(&sys_ctx) != QNN_SUCCESS_CODE || !sys_ctx) {
        free(bin);
        return 0;
    }

    const QnnSystemContext_BinaryInfo_t *bi = NULL;
    Qnn_ContextBinarySize_t bi_sz = 0;
    if (q->S->systemContextGetBinaryInfo(sys_ctx, bin, (uint64_t)bin_sz, &bi, &bi_sz) != QNN_SUCCESS_CODE || !bi) {
        q->S->systemContextFree(sys_ctx);
        free(bin);
        return 0;
    }

    uint32_t ngraphs = 0;
    QnnSystemContext_GraphInfo_t *graphs = NULL;
    if (bi->version == 1) { ngraphs = bi->contextBinaryInfoV1.numGraphs; graphs = bi->contextBinaryInfoV1.graphs; }
    else if (bi->version == 2) { ngraphs = bi->contextBinaryInfoV2.numGraphs; graphs = bi->contextBinaryInfoV2.graphs; }
    else if (bi->version == 3) { ngraphs = bi->contextBinaryInfoV3.numGraphs; graphs = bi->contextBinaryInfoV3.graphs; }
    if (ngraphs != 1 || !graphs) {
        q->S->systemContextFree(sys_ctx);
        free(bin);
        return 0;
    }

    const char *gname = NULL;
    uint32_t nin = 0, nout = 0;
    Qnn_Tensor_t *gin = NULL, *gout = NULL;
    if (graphs[0].version == 1) {
        gname = graphs[0].graphInfoV1.graphName;
        nin = graphs[0].graphInfoV1.numGraphInputs; gin = graphs[0].graphInfoV1.graphInputs;
        nout = graphs[0].graphInfoV1.numGraphOutputs; gout = graphs[0].graphInfoV1.graphOutputs;
    } else if (graphs[0].version == 2) {
        gname = graphs[0].graphInfoV2.graphName;
        nin = graphs[0].graphInfoV2.numGraphInputs; gin = graphs[0].graphInfoV2.graphInputs;
        nout = graphs[0].graphInfoV2.numGraphOutputs; gout = graphs[0].graphInfoV2.graphOutputs;
    } else if (graphs[0].version == 3) {
        gname = graphs[0].graphInfoV3.graphName;
        nin = graphs[0].graphInfoV3.numGraphInputs; gin = graphs[0].graphInfoV3.graphInputs;
        nout = graphs[0].graphInfoV3.numGraphOutputs; gout = graphs[0].graphInfoV3.graphOutputs;
    }
    if (!gname || strcmp(gname, "k1h_a") || nin != 1 || nout != 1 || !gin || !gout ||
        !matches_tensor(gin, "x", q->spec.in_h, q->spec.in_w) || !matches_tensor(gout, "k1", q->spec.out_h, q->spec.out_w)) {
        VRED_ONCE("FSR4 NPU: graph %s does not match expected layout (in=%ux%u out=%ux%u)",
                  file, q->spec.in_h, q->spec.in_w, q->spec.out_h, q->spec.out_w);
        q->S->systemContextFree(sys_ctx);
        free(bin);
        return 0;
    }

    char gname_copy[256];
    snprintf(gname_copy, sizeof gname_copy, "%s", gname);

    for (int s = 0; s < 2; s++) {
        if (!clone_tensor(&gin[0], &p->in_t[s], &p->names[s], &p->dims[s], &p->dyns[s], &p->qextra[s]) ||
            !clone_tensor(&gout[0], &p->out_t[s], &p->names[2 + s], &p->dims[2 + s], &p->dyns[2 + s], &p->qextra[2 + s])) {
            q->S->systemContextFree(sys_ctx);
            free(bin);
            preset_unload(q, preset);
            return 0;
        }
    }
    q->S->systemContextFree(sys_ctx);

    Qnn_ErrorHandle_t ce = q->Q->contextCreateFromBinary(q->backend, q->device, NULL, bin, (uint64_t)bin_sz, &p->ctx, NULL);
    free(bin);
    if (ce != QNN_SUCCESS_CODE || !p->ctx) {
        VRED_ONCE("FSR4 NPU: contextCreateFromBinary(%s) failed rc=0x%llx", file, (unsigned long long)ce);
        preset_unload(q, preset);
        return 0;
    }
    if (q->Q->graphRetrieve(p->ctx, gname_copy, &p->graph) != QNN_SUCCESS_CODE || !p->graph) {
        VRED_ONCE("FSR4 NPU: graphRetrieve(%s) failed", gname_copy);
        preset_unload(q, preset);
        return 0;
    }

    for (int s = 0; s < 2; s++) {
        uint64_t off_in = (uint64_t)s * q->spec.in_slot_bytes;
        uint64_t off_out = 2ull * q->spec.in_slot_bytes + (uint64_t)s * q->spec.out_slot_bytes;
        Qnn_Tensor_t *ts[2] = {&p->in_t[s], &p->out_t[s]};
        Qnn_MemHandle_t *mhs[2] = {&p->in_mh[s], &p->out_mh[s]};
        uint64_t offs[2] = {off_in, off_out};

        for (int io = 0; io < 2; io++) {
            uint32_t rank = 0, dtype = 0;
            uint32_t *dims = NULL;
            tensor_fields(ts[io], &rank, &dims, &dtype, NULL, NULL, NULL);
            QnnMemHtp_Descriptor_t hd;
            memset(&hd, 0, sizeof hd);
            hd.type = QNN_HTP_MEM_SHARED_BUFFER;
            hd.size = q->spec.ahb_bytes;
            hd.sharedBufferConfig.fd = q->dmabuf_fd;
            hd.sharedBufferConfig.offset = offs[io];

            Qnn_MemDescriptor_t md;
            memset(&md, 0, sizeof md);
            md.memShape.numDim = rank;
            md.memShape.dimSize = dims;
            md.dataType = dtype;
            md.memType = QNN_MEM_TYPE_CUSTOM;
            md.customInfo = &hd;

            Qnn_ErrorHandle_t mr = q->Q->memRegister(p->ctx, &md, 1, mhs[io]);
            if (mr != QNN_SUCCESS_CODE || !*mhs[io]) {
                VRED_ONCE("FSR4 NPU: memRegister(%s slot=%d io=%d) failed rc=0x%llx", file, s, io, (unsigned long long)mr);
                preset_unload(q, preset);
                return 0;
            }
            if (ts[io]->version == QNN_TENSOR_VERSION_2) {
                ts[io]->v2.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
                ts[io]->v2.memHandle = *mhs[io];
            } else {
                ts[io]->v1.memType = QNN_TENSORMEMTYPE_MEMHANDLE;
                ts[io]->v1.memHandle = *mhs[io];
            }
        }
    }

    p->ready = 1;
    VLOG("FSR4 NPU: loaded HTP v79 graph %s (%s)", file, gname_copy);
    return 1;
}

vka_fsr4_qnn *vka_fsr4_qnn_init(const char *fsr4_dir, int preset, int graph_id, const char *power_mode) {
    if (!fsr4_dir || !*fsr4_dir) return NULL;
    vka_fsr4_qnn *q = calloc(1, sizeof *q);
    if (!q) return NULL;
    pthread_mutex_init(&q->mu, NULL);
    pthread_mutex_init(&q->cmu, NULL);
    pthread_cond_init(&q->ccv, NULL);
    pthread_cond_init(&q->cdone, NULL);
    q->dmabuf_fd = -1;
    q->dline = query_dcache_line();
    q->spec = *vka_fsr4_graph_info(graph_id);
    snprintf(q->dir, sizeof q->dir, "%s", fsr4_dir);
    snprintf(q->power_mode, sizeof q->power_mode, "%s", (power_mode && *power_mode) ? power_mode : "turbo");

    int is720 = q->spec.id == VKA_FSR4_GRAPH_P26_720;
    int is1080 = q->spec.id == VKA_FSR4_GRAPH_P26_1080;
    int turbo = !strcmp(q->power_mode, "turbo");
    q->breeze.enabled = turbo && (
        (is720 && VKA_ENV("DM_VK_ASTRA_BREEZE", 1) == 1) ||
        ((is720 || is1080) && VKA_ENV("DM_VK_ASTRA_COAST_HD", 1) == 1)
    );
    ensure_adsp_path(fsr4_dir);
    request_unsigned_pd(q);

    AHardwareBuffer_Desc desc;
    memset(&desc, 0, sizeof desc);
    desc.width = q->spec.ahb_bytes;
    desc.height = 1;
    desc.layers = 1;
    desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
    desc.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN | AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
    if (!AHardwareBuffer_isSupported(&desc) || AHardwareBuffer_allocate(&desc, &q->ahb) != 0 || !q->ahb) {
        VRED_ONCE("FSR4 NPU: AHardwareBuffer_allocate(%u B) failed", q->spec.ahb_bytes);
        vka_fsr4_qnn_free(q);
        return NULL;
    }

    q->dmabuf_fd = extract_ahb_dmabuf(q, q->spec.ahb_bytes);
    if (q->dmabuf_fd < 0) {
        VRED_ONCE("FSR4 NPU: failed to extract AHardwareBuffer dmabuf fd");
        vka_fsr4_qnn_free(q);
        return NULL;
    }
    void *mp = mmap(NULL, q->spec.ahb_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, q->dmabuf_fd, 0);
    if (mp == MAP_FAILED) {
        VRED_ONCE("FSR4 NPU: mmap dmabuf failed errno=%d", errno);
        vka_fsr4_qnn_free(q);
        return NULL;
    }
    q->mapped = (uint8_t *)mp;
    memset(q->mapped, 0, q->spec.ahb_bytes);
    civac_range(q->mapped, q->spec.ahb_bytes, q->dline);

    q->lib_sys = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    if (!q->lib_sys) {
        VRED_ONCE("FSR4 NPU: dlopen libQnnSystem.so failed: %s", dlerror());
        vka_fsr4_qnn_free(q);
        return NULL;
    }
    q->lib_htp = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    if (!q->lib_htp) {
        VRED_ONCE("FSR4 NPU: dlopen libQnnHtp.so failed: %s", dlerror());
        vka_fsr4_qnn_free(q);
        return NULL;
    }

    pfn_qnn_sys_get_providers sys_gp = (pfn_qnn_sys_get_providers)dlsym(q->lib_sys, "QnnSystemInterface_getProviders");
    pfn_qnn_get_providers qnn_gp = (pfn_qnn_get_providers)dlsym(q->lib_htp, "QnnInterface_getProviders");
    const QnnSystemInterface_t **slist = NULL;
    const QnnInterface_t **qlist = NULL;
    uint32_t nsys = 0, nqnn = 0;
    if (!sys_gp || !qnn_gp || sys_gp(&slist, &nsys) != QNN_SUCCESS_CODE || qnn_gp(&qlist, &nqnn) != QNN_SUCCESS_CODE) {
        VRED_ONCE("FSR4 NPU: QNN provider discovery failed");
        vka_fsr4_qnn_free(q);
        return NULL;
    }

    for (uint32_t i = 0; i < nsys; i++) {
        if (slist[i] && slist[i]->systemApiVersion.major == 1 && slist[i]->systemApiVersion.minor >= 11) {
            q->S = &slist[i]->v1_11;
            break;
        }
    }
    for (uint32_t i = 0; i < nqnn; i++) {
        if (qlist[i] && qlist[i]->apiVersion.coreApiVersion.major == 2 && qlist[i]->apiVersion.coreApiVersion.minor >= 36) {
            q->Q = &qlist[i]->v2_36;
            break;
        }
    }
    if (!q->S || !q->Q || !q->S->systemContextCreate || !q->S->systemContextGetBinaryInfo || !q->S->systemContextFree ||
        !q->Q->backendCreate || !q->Q->backendFree || !q->Q->deviceCreate || !q->Q->deviceFree ||
        !q->Q->contextCreateFromBinary || !q->Q->contextFree ||
        !q->Q->graphRetrieve || !q->Q->graphExecute || !q->Q->memRegister || !q->Q->memDeRegister) {
        VRED_ONCE("FSR4 NPU: QNN Core 2.36+/System 1.11+ or required functions unavailable");
        vka_fsr4_qnn_free(q);
        return NULL;
    }

    if (q->Q->logCreate) {
        uint32_t qll = VKA_ENV("DM_VK_FSR4_LOG", 0) ? QNN_LOG_LEVEL_INFO : QNN_LOG_LEVEL_WARN;
        q->Q->logCreate(qnn_log_cb, qll, &q->logger);
    }
    if (q->Q->backendCreate(q->logger, NULL, &q->backend) != QNN_SUCCESS_CODE || !q->backend) {
        VRED_ONCE("FSR4 NPU: backendCreate failed");
        vka_fsr4_qnn_free(q);
        return NULL;
    }

    QnnHtpDevice_CustomConfig_t pd_cfg;
    memset(&pd_cfg, 0, sizeof pd_cfg);
    pd_cfg.option = QNN_HTP_DEVICE_CONFIG_OPTION_SIGNEDPD;
    pd_cfg.useSignedProcessDomain.deviceId = 0;
    pd_cfg.useSignedProcessDomain.useSignedProcessDomain = false;
    QnnDevice_Config_t dev_cfg;
    memset(&dev_cfg, 0, sizeof dev_cfg);
    dev_cfg.option = QNN_DEVICE_CONFIG_OPTION_CUSTOM;
    dev_cfg.customConfig = &pd_cfg;
    const QnnDevice_Config_t *dev_cfgs[] = {&dev_cfg, NULL};
    Qnn_ErrorHandle_t de = q->Q->deviceCreate(q->logger, dev_cfgs, &q->device);
    if (de != QNN_SUCCESS_CODE || !q->device) {
        VRED_ONCE("FSR4 NPU: deviceCreate failed rc=0x%llx", (unsigned long long)de);
        vka_fsr4_qnn_free(q);
        return NULL;
    }

    const int init_civac = 1;
    if (apply_power_profile(q, q->power_mode) == 0)
        VLOG("FSR4 NPU: HTP v79 initialized (graph=%s, power=%s, busmax=%d, sleep=%s, civac=%d, ahb=%u B, dmabuf=%d)",
             q->spec.tag, q->power_mode, q->bus_max, q->allow_sleep ? "on" : "off", init_civac, q->spec.ahb_bytes, q->dmabuf_fd);
    else
        VLOG("FSR4 NPU: HTP v79 initialized without perf vote (graph=%s, civac=%d, ahb=%u B, dmabuf=%d)",
             q->spec.tag, init_civac, q->spec.ahb_bytes, q->dmabuf_fd);

    if (!load_preset_locked(q, preset)) {
        vka_fsr4_qnn_free(q);
        return NULL;
    }
    return q;
}

int vka_fsr4_qnn_load_preset(vka_fsr4_qnn *q, int preset) {
    if (!q) return 0;
    pthread_mutex_lock(&q->mu);
    int ok = load_preset_locked(q, preset);
    pthread_mutex_unlock(&q->mu);
    return ok;
}

void *vka_fsr4_qnn_ahb(const vka_fsr4_qnn *q) { return q ? q->ahb : NULL; }
int vka_fsr4_qnn_dmabuf_fd(const vka_fsr4_qnn *q) { return q ? q->dmabuf_fd : -1; }

int vka_fsr4_qnn_exec(vka_fsr4_qnn *q, int preset, int slot, double *out_ms, double *out_civac_ms, int pipe30) {
    if (!q || preset < 0 || preset > 1 || (slot != 0 && slot != 1)) return 0;
    pthread_mutex_lock(&q->mu);
    qnn_preset *p = &q->presets[preset];
    if (!p->ready && !load_preset_locked(q, preset)) {
        pthread_mutex_unlock(&q->mu);
        return 0;
    }
    // Ensure synchronous callers (e.g. after switching away from the worker path)
    // never execute QNN stuck in the idle SVS2/POWER_SAVER vote.
    if (q->cur_power_mode[0] && !strcmp(q->cur_power_mode, "idle")) {
        (void)apply_power_profile(q, NULL);
    }
    breeze_before(q, pipe30);
    uint64_t off_in = (uint64_t)slot * q->spec.in_slot_bytes;
    uint64_t off_out = 2ull * q->spec.in_slot_bytes + (uint64_t)slot * q->spec.out_slot_bytes;
    // QNN reads and writes the same DMA-BUF storage. Both input and output dc civac
    // default to 1 (safe coherence baseline); DM_VK_FSR4_CIVAC_IN/OUT=0 allow live A/B.
    int do_cin = VKA_ENV("DM_VK_FSR4_CIVAC_IN", 1) != 0;
    int do_cout = VKA_ENV("DM_VK_FSR4_CIVAC_OUT", 1) != 0;
    double tc0 = out_civac_ms ? mono_ms() : 0.0;
    if (do_cin) civac_exec(q, q->mapped + off_in, q->spec.in_bytes);
    double t0 = mono_ms();
    Qnn_ErrorHandle_t qe = q->Q->graphExecute(p->graph, &p->in_t[slot], 1, &p->out_t[slot], 1, NULL, NULL);
    double tc1 = mono_ms(), dt = tc1 - t0;
    if (do_cout) {
        civac_exec(q, q->mapped + off_out, q->spec.out_bytes);
    } else {
#if defined(__aarch64__)
        __asm__ volatile("dsb sy" : : : "memory");
#endif
    }
    double civac_ms = out_civac_ms ? (t0 - tc0) + (mono_ms() - tc1) : 0.0;
    breeze_after(q, pipe30, dt, qe == QNN_SUCCESS_CODE);
    pthread_mutex_unlock(&q->mu);
    if (out_ms) *out_ms = dt;
    if (out_civac_ms) *out_civac_ms = civac_ms;
    if (qe != QNN_SUCCESS_CODE) {
        VRED_ONCE("FSR4 NPU: QnnGraph_execute failed rc=0x%llx", (unsigned long long)qe);
        return 0;
    }
    return 1;
}

int vka_fsr4_qnn_set_power(vka_fsr4_qnn *q, const char *mode) {
    if (!q) return -1;
    pthread_mutex_lock(&q->mu);
    int rc = apply_power_profile(q, mode);
    pthread_mutex_unlock(&q->mu);
    return rc;
}

void vka_fsr4_qnn_zero_out(vka_fsr4_qnn *q, int slot) {
    if (!q || (slot != 0 && slot != 1) || !q->mapped) return;
    pthread_mutex_lock(&q->mu);
    if (q->mapped) {
        uint64_t off_out = 2ull * q->spec.in_slot_bytes + (uint64_t)slot * q->spec.out_slot_bytes;
        memset(q->mapped + off_out, 0, q->spec.out_bytes);
        civac_exec(q, q->mapped + off_out, q->spec.out_bytes);
    }
    pthread_mutex_unlock(&q->mu);
}

void vka_fsr4_qnn_free(vka_fsr4_qnn *q) {
    if (!q) return;
    pthread_mutex_lock(&q->mu);
    for (int i = 0; i < 2; i++) {
        if (q->presets[i].ready || q->presets[i].ctx) preset_unload(q, i);
    }
    if (q->has_power_id && q->perf) {
        QnnHtpPerfInfrastructure_PowerConfig_t dcvs, hmx;
        memset(&dcvs, 0, sizeof dcvs);
        dcvs.option = QNN_HTP_POWER_OPT_DCVS_V3;
        dcvs.dcvsV3Config.contextId = q->power_id;
        dcvs.dcvsV3Config.setDcvsEnable = 1;
        dcvs.dcvsV3Config.setSleepLatency = 1;
        dcvs.dcvsV3Config.setSleepDisable = 1;
        dcvs.dcvsV3Config.setBusParams = 1;
        dcvs.dcvsV3Config.busVoltageCornerMin = QNN_HTP_VCORNER_DISABLE;
        dcvs.dcvsV3Config.busVoltageCornerTarget = QNN_HTP_VCORNER_DISABLE;
        dcvs.dcvsV3Config.busVoltageCornerMax = QNN_HTP_VCORNER_DISABLE;
        dcvs.dcvsV3Config.setCoreParams = 1;
        dcvs.dcvsV3Config.coreVoltageCornerMin = QNN_HTP_VCORNER_DISABLE;
        dcvs.dcvsV3Config.coreVoltageCornerTarget = QNN_HTP_VCORNER_DISABLE;
        dcvs.dcvsV3Config.coreVoltageCornerMax = QNN_HTP_VCORNER_DISABLE;
        memset(&hmx, 0, sizeof hmx);
        hmx.option = QNN_HTP_POWER_OPT_HMX_V2;
        hmx.hmxV2Config.hmxVoltageCornerMin = QNN_HTP_EXP_VCORNER_DISABLE;
        hmx.hmxV2Config.hmxVoltageCornerTarget = QNN_HTP_EXP_VCORNER_DISABLE;
        hmx.hmxV2Config.hmxVoltageCornerMax = QNN_HTP_EXP_VCORNER_DISABLE;
        const QnnHtpPerfInfrastructure_PowerConfig_t *cfgs[] = {&dcvs, &hmx, NULL};
        if (q->perf->setPowerConfig) q->perf->setPowerConfig(q->power_id, cfgs);
        if (q->perf->destroyPowerConfigId) q->perf->destroyPowerConfigId(q->power_id);
        q->has_power_id = 0;
    }
    if (q->device && q->Q && q->Q->deviceFree) q->Q->deviceFree(q->device);
    if (q->backend && q->Q && q->Q->backendFree) q->Q->backendFree(q->backend);
    if (q->logger && q->Q && q->Q->logFree) q->Q->logFree(q->logger);
    stop_civac_pool(q);
    if (q->mapped) { munmap(q->mapped, q->spec.ahb_bytes); q->mapped = NULL; }
    if (q->dmabuf_fd >= 0) { close(q->dmabuf_fd); q->dmabuf_fd = -1; }
    if (q->ahb) { AHardwareBuffer_release(q->ahb); q->ahb = NULL; }
    if (q->lib_htp) dlclose(q->lib_htp);
    if (q->lib_sys) dlclose(q->lib_sys);
    if (q->lib_cdsp) dlclose(q->lib_cdsp);
    pthread_mutex_unlock(&q->mu);
    pthread_cond_destroy(&q->cdone);
    pthread_cond_destroy(&q->ccv);
    pthread_mutex_destroy(&q->cmu);
    pthread_mutex_destroy(&q->mu);
    free(q);
}

#else

vka_fsr4_qnn *vka_fsr4_qnn_init(const char *fsr4_dir, int preset, int graph_id, const char *power_mode) { (void)fsr4_dir; (void)preset; (void)graph_id; (void)power_mode; return NULL; }
int vka_fsr4_qnn_load_preset(vka_fsr4_qnn *q, int preset) { (void)q; (void)preset; return 0; }
void *vka_fsr4_qnn_ahb(const vka_fsr4_qnn *q) { (void)q; return NULL; }
int vka_fsr4_qnn_dmabuf_fd(const vka_fsr4_qnn *q) { (void)q; return -1; }
int vka_fsr4_qnn_exec(vka_fsr4_qnn *q, int preset, int slot, double *out_ms, double *out_civac_ms, int pipe30) { (void)q; (void)preset; (void)slot; (void)out_ms; (void)out_civac_ms; (void)pipe30; return 0; }
int vka_fsr4_qnn_set_power(vka_fsr4_qnn *q, const char *mode) { (void)q; (void)mode; return -1; }
void vka_fsr4_qnn_zero_out(vka_fsr4_qnn *q, int slot) { (void)q; (void)slot; }
void vka_fsr4_qnn_free(vka_fsr4_qnn *q) { (void)q; }

#endif
