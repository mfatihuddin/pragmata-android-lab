// H.264 for the movie and video codec decoders (hle_movie_avc.h) on Android: the phone's AMediaCodec "video/avc" decoder, ByteBuffer output asked as NV12 (COLOR_FormatYUV420SemiPlanar),
// copied out through the output format's stride, slice height and crop (av_android.h). The interface is the one hle_movie_avc.c gives on VideoToolbox: SPS / PPS from Configure
// (csd-0 / csd-1, Annex B or length-prefixed) or the avcC box, or from the stream; one access unit per mavc_decode; pictures in presentation order from mavc_take, all of them with flush.
// MediaCodec reorders by itself and its pictures come in presentation order, so no reorder queue is needed: a picture is handed out as soon as the decoder gives it. The decoder is
// asynchronous inside: mavc_decode waits briefly for a picture while none is held, and a flush sends end-of-stream and drains. A new SPS / PPS makes a new decoder, as on Apple
#include "../dm.h"
#include "../hle_movie_avc.h"
#include "../android/av_android.h"
#include <media/NdkMediaCodec.h>
#include <media/NdkMediaFormat.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

#define QMAX 16
#define PENDING_MAX 8   // packets in the decoder without a picture out before mavc_decode waits for one
#define AVC_WARM_TTL_NS 5000000000ull   // 5 s idle TTL for the single warm recycled codec slot
struct mavc {
    uint8_t sps[512], pps[512]; int nsps, npps, dirty;
    AMediaCodec *c; int cw, chh; char name[64];
    nx_yuv_layout L; int bt709, full;
    struct { uint8_t *nv12; int w, h; int64_t pts; } q[QMAX]; int nq;
    uint8_t *nv12_pool[2]; size_t nv12_pool_sz; int nv12_pool_n;
    int pending, eos_sent, eos_done, low_mem_active, visit_ready;
    size_t input_cap_min, max_in_cap;
    uint8_t *au; size_t aucap;
    int red, red_fmt, rgba;
    _Atomic int cancel;
};

typedef struct {
    AMediaCodec *c;
    uint8_t sps[512], pps[512];
    int nsps, npps, cw, chh, low_mem, bt709, full;
    size_t max_in_cap;
    nx_yuv_layout L;
    char name[64];
    int stopped;
    uint64_t parked_ns;
} avc_warm_slot;

static pthread_mutex_t g_avc_warm_mu = PTHREAD_MUTEX_INITIALIZER;
static avc_warm_slot g_avc_warm;
static _Atomic int g_avc_live;
static _Atomic int g_avc_warm_has;
static _Atomic uint64_t g_avc_warm_ts;

static int avc_reuse_on(void) {
    const char *e = getenv("DM_CODEC_H264_REUSE");
    return !(e && e[0] == '0' && e[1] == 0);
}
static uint64_t avc_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}
static void avc_warm_reap(int force) {
    if (!atomic_load_explicit(&g_avc_warm_has, memory_order_acquire)) return;
    if (!force) {
        uint64_t ts = atomic_load_explicit(&g_avc_warm_ts, memory_order_relaxed);
        uint64_t now = avc_now_ns();
        if (atomic_load_explicit(&g_avc_live, memory_order_relaxed) > 0 && now >= ts && now - ts < AVC_WARM_TTL_NS) return;
    }
    AMediaCodec *old = NULL; int stopped = 0;
    pthread_mutex_lock(&g_avc_warm_mu);
    if (g_avc_warm.c) {
        uint64_t now = avc_now_ns();
        if (force || atomic_load_explicit(&g_avc_live, memory_order_relaxed) <= 0 ||
            now < g_avc_warm.parked_ns || now - g_avc_warm.parked_ns >= AVC_WARM_TTL_NS) {
            old = g_avc_warm.c; stopped = g_avc_warm.stopped;
            memset(&g_avc_warm, 0, sizeof g_avc_warm);
            atomic_store_explicit(&g_avc_warm_has, 0, memory_order_release);
        }
    }
    pthread_mutex_unlock(&g_avc_warm_mu);
    if (old) { if (!stopped) AMediaCodec_stop(old); AMediaCodec_delete(old); }
}
void mavc_reap_idle(void) { avc_warm_reap(1); }
void mavc_cancel(mavc *a, int cancel) { if (a && (!cancel || avc_reuse_on())) atomic_store_explicit(&a->cancel, cancel ? 1 : 0, memory_order_release); }

static uint8_t *nv12_pool_take(mavc *a, size_t sz) {
    if (a->nv12_pool_n > 0 && a->nv12_pool_sz == sz) return a->nv12_pool[--a->nv12_pool_n];
    return malloc(sz);
}
static void nv12_pool_put(mavc *a, uint8_t *p, size_t sz) {
    if (!p) return;
    if (a->nv12_pool_sz != sz) {
        for (int i = 0; i < a->nv12_pool_n; i++) free(a->nv12_pool[i]);
        a->nv12_pool_n = 0; a->nv12_pool_sz = sz;
    }
    if (a->nv12_pool_n < 2) a->nv12_pool[a->nv12_pool_n++] = p;
    else free(p);
}
static void nv12_pool_clear(mavc *a) {
    for (int i = 0; i < a->nv12_pool_n; i++) free(a->nv12_pool[i]);
    a->nv12_pool_n = 0; a->nv12_pool_sz = 0;
}

mavc *mavc_new(void) {
    mavc *a = calloc(1, sizeof *a);
    if (!a) die("movie: AVC decoder allocation failed");
    atomic_fetch_add_explicit(&g_avc_live, 1, memory_order_relaxed);
    return a;
}
static void close_codec(mavc *a) { if (a->c) { AMediaCodec_stop(a->c); AMediaCodec_delete(a->c); a->c = NULL; } a->pending = a->eos_sent = a->eos_done = 0; a->max_in_cap = 0; }
// Called only by the owner, after the packet worker has stopped using this object.
// At reset the caller still counts as a live decoder. Finalize already removed it.
static int avc_park(mavc *a, int stopped) {
    if (!avc_reuse_on() || !a->c || a->dirty || a->red || a->red_fmt ||
        a->nsps <= 0 || a->npps <= 0 || a->cw <= 0 || a->chh <= 0) return 0;
    if (stopped) {
        const char *e = getenv("DM_CODEC_H264_RECYCLE_RESET");
        if ((e && !strcmp(e, "0")) || atomic_load_explicit(&g_avc_live, memory_order_acquire) < 2)
            return 0;
        // Stop releases active buffers and invalidates all input/output indices, even before first output.
        if (AMediaCodec_stop(a->c) != AMEDIA_OK) {
            AMediaCodec_delete(a->c); a->c = NULL;
            return 0;
        }
    } else if (AMediaCodec_flush(a->c) != AMEDIA_OK) return 0;
    uint64_t now = avc_now_ns();
    AMediaCodec *evicted = NULL; int evicted_stopped = 0;
    int parked_ok = 0;
    pthread_mutex_lock(&g_avc_warm_mu);
    if (atomic_load_explicit(&g_avc_live, memory_order_acquire) > stopped) {
        evicted = g_avc_warm.c; evicted_stopped = g_avc_warm.stopped;
        memset(&g_avc_warm, 0, sizeof g_avc_warm);
        g_avc_warm.c = a->c; g_avc_warm.stopped = stopped;
        memcpy(g_avc_warm.sps, a->sps, (size_t)a->nsps); g_avc_warm.nsps = a->nsps;
        memcpy(g_avc_warm.pps, a->pps, (size_t)a->npps); g_avc_warm.npps = a->npps;
        g_avc_warm.cw = a->cw; g_avc_warm.chh = a->chh;
        g_avc_warm.low_mem = a->low_mem_active;
        g_avc_warm.bt709 = a->bt709; g_avc_warm.full = a->full;
        g_avc_warm.max_in_cap = a->max_in_cap;
        g_avc_warm.L = a->L;
        snprintf(g_avc_warm.name, sizeof g_avc_warm.name, "%s", a->name);
        g_avc_warm.parked_ns = now;
        atomic_store_explicit(&g_avc_warm_ts, now, memory_order_relaxed);
        atomic_store_explicit(&g_avc_warm_has, 1, memory_order_release);
        a->c = NULL;
        parked_ok = 1;
    }
    pthread_mutex_unlock(&g_avc_warm_mu);
    if (evicted) { if (!evicted_stopped) AMediaCodec_stop(evicted); AMediaCodec_delete(evicted); }
    if (!parked_ok && stopped) { AMediaCodec_delete(a->c); a->c = NULL; }
    return parked_ok;
}
void mavc_drop(mavc *a) {
    a->visit_ready = 0;
    for (int i = 0; i < a->nq; i++) free(a->q[i].nv12);
    a->nq = 0;
    nv12_pool_clear(a);
    if (atomic_load_explicit(&a->cancel, memory_order_acquire)) {
        if (!avc_park(a, 1)) close_codec(a);
        a->max_in_cap = 0;
    }
    else if (a->c && (a->pending || a->eos_sent)) AMediaCodec_flush(a->c);   // the decoder's own pictures belong to the old position too; csd given at configure is sent again by MediaCodec
    a->pending = a->eos_sent = a->eos_done = 0;
}
void mavc_free(mavc *a) {
    if (!a) return;
    int live_after = atomic_fetch_sub_explicit(&g_avc_live, 1, memory_order_acq_rel) - 1;
    for (int i = 0; i < a->nq; i++) free(a->q[i].nv12);
    a->nq = 0;
    nv12_pool_clear(a);
    if (live_after <= 0 || !avc_park(a, 0)) close_codec(a);
    if (live_after <= 0) avc_warm_reap(1);
    free(a->au);
    free(a);
}
int mavc_queued(const mavc *a) { return a->nq; }
void mavc_set_rgba(mavc *a) { if (a) a->rgba = 1; }   // converted at mavc_take: the decoder stays as it is

static void keep_ps(mavc *a, const uint8_t *nal, size_t n) {
    int t = nal[0] & 31; uint8_t *dst = t == 7 ? a->sps : a->pps; int *dn = t == 7 ? &a->nsps : &a->npps;
    if (n > sizeof a->sps) { if (!a->red++) LOG("[RED] movie: AVC parameter set of %zu bytes, too long", n); return; }
    if ((size_t)*dn == n && !memcmp(dst, nal, n)) return;
    memcpy(dst, nal, n); *dn = (int)n; a->dirty = 1;
}
// NAL units of p: Annex B start codes, or else 4-byte lengths (as hle_movie_avc.c's each_nal)
static size_t next_sc(const uint8_t *p, size_t n, size_t i) { for (; i + 3 <= n; i++) if (!p[i] && !p[i + 1] && p[i + 2] == 1) return i; return n; }
static void each_nal(const uint8_t *p, size_t n, void (*fn)(void *, const uint8_t *, size_t), void *ctx) {
    size_t s = next_sc(p, n, 0);
    if (s < n && s <= 1) {
        while (s < n) {
            size_t b = s + 3, e = next_sc(p, n, b), end = e;
            while (end > b && !p[end - 1]) end--;
            if (end > b) fn(ctx, p + b, end - b);
            s = e;
        }
    } else for (size_t i = 0; i + 4 <= n;) {
        size_t len = (size_t)p[i] << 24 | (size_t)p[i + 1] << 16 | (size_t)p[i + 2] << 8 | p[i + 3]; i += 4;
        if (!len || len > n - i) break;
        fn(ctx, p + i, len); i += len;
    }
}
static void ps_only(void *ctx, const uint8_t *nal, size_t n) { int t = nal[0] & 31; if (t == 7 || t == 8) keep_ps(ctx, nal, n); }
void mavc_param_sets(mavc *a, const uint8_t *p, size_t n) { each_nal(p, n, ps_only, a); }
void mavc_avcc(mavc *a, const uint8_t *p, size_t n) {
    if (n < 7 || p[0] != 1) { if (!a->red++) LOG("[RED] movie: unrecognized avcC record (%zu bytes, version %d)", n, n ? p[0] : -1); return; }
    size_t i = 5;
    for (int set = 0; set < 2 && i < n; set++) {
        int cnt = set ? p[i] : p[i] & 31; i++;
        for (int k = 0; k < cnt && i + 2 <= n; k++) { size_t len = (size_t)p[i] << 8 | p[i + 1]; i += 2; if (len > n - i) return; if (len) keep_ps(a, p + i, len); i += len; }
    }
}

static int open_codec(mavc *a) {
    close_codec(a);
    if (atomic_load_explicit(&a->cancel, memory_order_acquire)) return 0;
    if (!a->nsps || !a->npps) { if (!a->red++) LOG("[RED] movie: AVC has no SPS / PPS, no pictures"); return 0; }
    int w = 1920, h = 1080; if (!avc_sps_size(a->sps, (size_t)a->nsps, &w, &h) && !a->red++) LOG("[RED] movie: AVC SPS size not readable, configuring 1920×1080");
    const char *lme = getenv("DM_MOVIE_AVC_LOW_MEM");
    int low_mem = !(lme && *lme == '0');
    int profile = a->nsps > 1 ? a->sps[1] : 0;
    // Baseline profile (66) has zero B-frames: requesting Android API 30+ "low-latency" minimizes
    // Qualcomm C2 HAL DPB/DMA-BUF output pools when 4-5 1024x1024 decoders run concurrently.
    // Keep MAX_INPUT_SIZE at full def_in (>= 1 MiB, 1.5 MiB for 1024x1024) so large IDR frames never force mid-stream reopens.
    int try_ll = low_mem && profile == 66;
    size_t def_in = (size_t)w * (size_t)h * 3 / 2;
    if (def_in < (1u << 20)) def_in = 1u << 20;
    size_t max_in = a->input_cap_min > def_in ? a->input_cap_min : def_in;
    if (max_in > (size_t)INT32_MAX) max_in = (size_t)INT32_MAX;
    uint8_t csd[2][4 + 512]; static const uint8_t sc[4] = {0, 0, 0, 1};
    memcpy(csd[0], sc, 4); memcpy(csd[0] + 4, a->sps, (size_t)a->nsps); memcpy(csd[1], sc, 4); memcpy(csd[1] + 4, a->pps, (size_t)a->npps);
    // Try the single short-TTL warm recycled codec slot before allocating a fresh C2 HAL session.
    if (avc_reuse_on() && atomic_load_explicit(&g_avc_warm_has, memory_order_acquire)) {
        avc_warm_slot parked = {0};
        pthread_mutex_lock(&g_avc_warm_mu);
        if (g_avc_warm.c) {
            parked = g_avc_warm;
            memset(&g_avc_warm, 0, sizeof g_avc_warm);
            atomic_store_explicit(&g_avc_warm_has, 0, memory_order_release);
        }
        pthread_mutex_unlock(&g_avc_warm_mu);
        if (parked.c) {
            uint64_t now = avc_now_ns();
            int fresh = now >= parked.parked_ns && now - parked.parked_ns < AVC_WARM_TTL_NS;
            if (fresh && parked.cw == w && parked.chh == h && parked.low_mem == try_ll) {
                // Always re-submit CSD, even if cancelled before the first output format.
                media_status_t rst = parked.stopped ? AMEDIA_OK : AMediaCodec_stop(parked.c);
                AMediaFormat *f = rst == AMEDIA_OK ? AMediaFormat_new() : NULL;
                if (!f) rst = AMEDIA_ERROR_UNKNOWN;
                if (f) {
                    AMediaFormat_setString(f, AMEDIAFORMAT_KEY_MIME, "video/avc");
                    AMediaFormat_setInt32(f, AMEDIAFORMAT_KEY_WIDTH, w); AMediaFormat_setInt32(f, AMEDIAFORMAT_KEY_HEIGHT, h);
                    AMediaFormat_setInt32(f, AMEDIAFORMAT_KEY_COLOR_FORMAT, 21);
                    AMediaFormat_setInt32(f, AMEDIAFORMAT_KEY_MAX_INPUT_SIZE, (int32_t)max_in);
                    if (try_ll) AMediaFormat_setInt32(f, "low-latency", 1);
                    AMediaFormat_setBuffer(f, "csd-0", csd[0], 4 + (size_t)a->nsps);
                    AMediaFormat_setBuffer(f, "csd-1", csd[1], 4 + (size_t)a->npps);
                    rst = AMediaCodec_configure(parked.c, f, NULL, NULL, 0);
                    AMediaFormat_delete(f);
                    if (rst == AMEDIA_OK) rst = AMediaCodec_start(parked.c);
                }
                if (rst == AMEDIA_OK) {
                    a->c = parked.c; a->cw = w; a->chh = h;
                    a->low_mem_active = try_ll; a->max_in_cap = max_in;
                    a->L = (nx_yuv_layout){NXYUV_NV12, w, h, 0, 0, w, h}; a->bt709 = h >= 720; a->full = 0;
                    snprintf(a->name, sizeof a->name, "%s", parked.name);
                    a->pending = a->eos_sent = a->eos_done = 0; a->dirty = 0;
                    static _Atomic uint64_t g_reuse_reconf;
                    uint64_t rn = atomic_fetch_add_explicit(&g_reuse_reconf, 1, memory_order_relaxed) + 1;
                    if (rn <= 8 || !(rn & 31))
                        LOG("[movie] AVC: reused warm %s %d×%d, profile %d (reconfigure #%llu)", a->name, w, h, profile, (unsigned long long)rn);
                    return 1;
                }
                AMediaCodec_delete(parked.c);
            } else {
                if (!parked.stopped) AMediaCodec_stop(parked.c);
                AMediaCodec_delete(parked.c);
            }
        }
    }
    media_status_t st = AMEDIA_ERROR_UNKNOWN;
    int used_ll = 0;
    for (int attempt = 0; attempt < (try_ll ? 2 : 1); attempt++) {
        int ll = try_ll && attempt == 0;
        a->c = AMediaCodec_createDecoderByType("video/avc");
        if (!a->c) { if (!a->red++) LOG("[RED] movie: the phone has no H.264 decoder (video/avc), no pictures"); return 0; }
        AMediaFormat *f = AMediaFormat_new();
        if (!f) { AMediaCodec_delete(a->c); a->c = NULL; return 0; }
        AMediaFormat_setString(f, AMEDIAFORMAT_KEY_MIME, "video/avc");
        AMediaFormat_setInt32(f, AMEDIAFORMAT_KEY_WIDTH, w); AMediaFormat_setInt32(f, AMEDIAFORMAT_KEY_HEIGHT, h);
        AMediaFormat_setInt32(f, AMEDIAFORMAT_KEY_COLOR_FORMAT, 21);   // COLOR_FormatYUV420SemiPlanar: NV12 in the ByteBuffer, which Codec2 converts to when asked
        AMediaFormat_setInt32(f, AMEDIAFORMAT_KEY_MAX_INPUT_SIZE, (int32_t)max_in);
        if (ll) AMediaFormat_setInt32(f, "low-latency", 1);
        AMediaFormat_setBuffer(f, "csd-0", csd[0], 4 + (size_t)a->nsps); AMediaFormat_setBuffer(f, "csd-1", csd[1], 4 + (size_t)a->npps);
        st = AMediaCodec_configure(a->c, f, NULL, NULL, 0);
        AMediaFormat_delete(f);
        if (st == AMEDIA_OK) st = AMediaCodec_start(a->c);
        if (st == AMEDIA_OK) { used_ll = ll; break; }
        AMediaCodec_delete(a->c); a->c = NULL;
    }
    if (st != AMEDIA_OK) { if (!a->red++) LOG("[RED] movie: AMediaCodec refuses the AVC configuration (%d, %d×%d), no pictures", (int)st, w, h); return 0; }
    a->low_mem_active = used_ll;
    a->max_in_cap = max_in;
    char *name = NULL; AMediaCodec_getName(a->c, &name); snprintf(a->name, sizeof a->name, "%s", name ? name : "AMediaCodec"); if (name) AMediaCodec_releaseName(a->c, name);
    a->cw = w; a->chh = h;
    a->L = (nx_yuv_layout){NXYUV_NV12, w, h, 0, 0, w, h}; a->bt709 = h >= 720; a->full = 0;
    LOG("[movie] AVC: %s decoding %d×%d, profile %d%s", a->name, w, h, profile, used_ll ? " (low-latency)" : "");
    a->dirty = 0; return 1;
}
static void out_format(mavc *a) {
    AMediaFormat *f = AMediaCodec_getOutputFormat(a->c); int32_t v, w = a->cw, h = a->chh, stride, slice, cf = 21;
    AMediaFormat_getInt32(f, AMEDIAFORMAT_KEY_WIDTH, &w); AMediaFormat_getInt32(f, AMEDIAFORMAT_KEY_HEIGHT, &h);
    AMediaFormat_getInt32(f, AMEDIAFORMAT_KEY_COLOR_FORMAT, &cf);
    if (!AMediaFormat_getInt32(f, AMEDIAFORMAT_KEY_STRIDE, &stride) || stride < w) stride = w;
    if (!AMediaFormat_getInt32(f, AMEDIAFORMAT_KEY_SLICE_HEIGHT, &slice) || slice < h) slice = h;
    int32_t l = 0, t = 0, r = w - 1, b = h - 1;
    if (!AMediaFormat_getRect(f, AMEDIAFORMAT_KEY_DISPLAY_CROP, &l, &t, &r, &b)) {
        AMediaFormat_getInt32(f, "crop-left", &l); AMediaFormat_getInt32(f, "crop-top", &t); AMediaFormat_getInt32(f, "crop-right", &r); AMediaFormat_getInt32(f, "crop-bottom", &b);
    }
    if (l < 0 || t < 0 || r < l || b < t || r >= stride || b >= slice) { l = t = 0; r = w - 1; b = h - 1; }
    a->L = (nx_yuv_layout){nx_yuv_kind(cf), stride, slice, l, t, r - l + 1, b - t + 1};
    a->bt709 = a->L.ch >= 720; if (AMediaFormat_getInt32(f, AMEDIAFORMAT_KEY_COLOR_STANDARD, &v)) a->bt709 = v == 1;   // COLOR_STANDARD_BT709
    a->full = AMediaFormat_getInt32(f, AMEDIAFORMAT_KEY_COLOR_RANGE, &v) && v == 1;      // COLOR_RANGE_FULL
    AMediaFormat_delete(f);
    if (a->L.kind == NXYUV_NONE && !a->red_fmt++) LOG("[RED] movie: %s outputs colour format %#x, which the host cannot read: no pictures", a->name, cf);
    LOG("[movie] AVC output: %d×%d (crop %d,%d %d×%d), stride %d, slice height %d, colour format %#x, %s %s range", w, h, l, t, a->L.cw, a->L.ch, stride, slice, cf,
        a->bt709 ? "BT.709" : "BT.601", a->full ? "full" : "limited");
}
static void keep_picture(mavc *a, const uint8_t *p, size_t n, int64_t pts) {
    nx_yuv_layout L = a->L;
    if (L.kind == NXYUV_NONE) return;
    if (n < nx_yuv_bytes(&L) && L.slice > L.ct + L.ch) L.slice = L.ct + L.ch;   // a decoder whose slice height overstates its buffer: try the picture's own height
    int W = (L.cw + 1) & ~1, H = (L.ch + 1) & ~1;
    size_t fsz = (size_t)W * H * 3 / 2;
    uint8_t *f = nv12_pool_take(a, fsz); if (!f) return;
    if (nx_yuv_to_nv12(p, n, &L, f)) { nv12_pool_put(a, f, fsz); if (!a->red_fmt++) LOG("[RED] movie: %s gave a %zu-byte picture, smaller than its format (stride %d, slice height %d)", a->name, n, L.stride, L.slice); return; }
    if (a->nq == QMAX) { if (!a->red++) LOG("[RED] movie: AVC picture queue full, dropping the oldest picture"); nv12_pool_put(a, a->q[0].nv12, (size_t)a->q[0].w * a->q[0].h * 3 / 2); memmove(a->q, a->q + 1, --a->nq * sizeof a->q[0]); }
    a->q[a->nq].nv12 = f; a->q[a->nq].w = W; a->q[a->nq].h = H; a->q[a->nq].pts = pts; a->nq++;
}
static void drain(mavc *a, int64_t wait_us) {
    while (a->c) {
        AMediaCodecBufferInfo info; ssize_t i = AMediaCodec_dequeueOutputBuffer(a->c, &info, wait_us);
        if (i == AMEDIACODEC_INFO_OUTPUT_FORMAT_CHANGED) { out_format(a); continue; }
        if (i == AMEDIACODEC_INFO_OUTPUT_BUFFERS_CHANGED) continue;
        if (i < 0) return;
        wait_us = 0;
        size_t sz = 0; uint8_t *b = AMediaCodec_getOutputBuffer(a->c, (size_t)i, &sz);
        if (b && info.size > 0 && (size_t)info.offset + (size_t)info.size <= sz) { keep_picture(a, b + info.offset, (size_t)info.size, info.presentationTimeUs); if (a->pending) a->pending--; }
        if (info.flags & AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM) a->eos_done = 1;
        AMediaCodec_releaseOutputBuffer(a->c, (size_t)i, false);
        if (a->eos_done) return;
    }
}
static ssize_t input_slot(mavc *a) {   // an input buffer, taking pictures out meanwhile (a full decoder frees inputs only when its outputs are taken); about a second at most
    for (int k = 0; k < 50; k++) {
        if (atomic_load_explicit(&a->cancel, memory_order_acquire)) return -1;
        ssize_t i = AMediaCodec_dequeueInputBuffer(a->c, 10000);
        if (i >= 0) return i;
        if (atomic_load_explicit(&a->cancel, memory_order_acquire)) return -1;
        drain(a, 10000);
    }
    return -1;
}
typedef struct { mavc *a; size_t len; int picture; } au_ctx;
static void au_add(void *ctx, const uint8_t *nal, size_t n) {   // the access unit in Annex B, without parameter sets (they are in the decoder's csd)
    au_ctx *c = ctx; mavc *a = c->a; int t = nal[0] & 31;
    if (t == 7 || t == 8) { keep_ps(a, nal, n); return; }
    if (t == 9) return;
    if (t >= 1 && t <= 5) c->picture = 1;
    if (c->len + 4 + n > a->aucap) { a->aucap = (c->len + 4 + n) * 2; a->au = realloc(a->au, a->aucap); if (!a->au) die("movie: AVC buffer allocation failed"); }
    uint8_t *o = a->au + c->len; o[0] = o[1] = o[2] = 0; o[3] = 1; memcpy(o + 4, nal, n); c->len += 4 + n;
}
int mavc_decode(mavc *a, const uint8_t *p, int n, int64_t pts_us) {
    if (atomic_load_explicit(&g_avc_warm_has, memory_order_relaxed)) avc_warm_reap(0);
    if (atomic_load_explicit(&a->cancel, memory_order_acquire)) return 0;
    au_ctx c = {a, 0, 0}; each_nal(p, (size_t)n, au_add, &c);
    if (!c.len) return 0;
    if ((a->dirty || !a->c) && !open_codec(a)) return atomic_load_explicit(&a->cancel, memory_order_acquire) ? 0 : -1;
    if (a->eos_sent) { AMediaCodec_flush(a->c); a->pending = a->eos_sent = a->eos_done = 0; }   // packets after the end of a stream without a seek: a new stream
    ssize_t i = input_slot(a);
    if (i < 0) {
        if (atomic_load_explicit(&a->cancel, memory_order_acquire)) return 0;
        if (!a->red++) LOG("[RED] movie: %s takes no input (first case): a packet is dropped", a->name);
        return -1;
    }
    size_t cap = 0; uint8_t *b = AMediaCodec_getInputBuffer(a->c, (size_t)i, &cap);
    if (b && c.len > cap && c.len > a->input_cap_min) {
        // Drain any pending pictures before reopening with a larger input buffer so valid prior frames are preserved.
        if (a->pending > 0 && !a->eos_sent) {
            AMediaCodec_queueInputBuffer(a->c, (size_t)i, 0, 0, 0, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM);
            a->eos_sent = 1;
            for (int k = 0; k < 50 && !a->eos_done && a->nq < QMAX && !atomic_load_explicit(&a->cancel, memory_order_acquire); k++) drain(a, 20000);
        } else {
            AMediaCodec_queueInputBuffer(a->c, (size_t)i, 0, 0, 0, 0);
        }
        a->input_cap_min = c.len; a->dirty = 1;
        if (!open_codec(a)) return atomic_load_explicit(&a->cancel, memory_order_acquire) ? 0 : -1;
        i = input_slot(a);
        if (i < 0) return atomic_load_explicit(&a->cancel, memory_order_acquire) ? 0 : -1;
        b = AMediaCodec_getInputBuffer(a->c, (size_t)i, &cap);
    }
    if (!b || c.len > cap) { AMediaCodec_queueInputBuffer(a->c, (size_t)i, 0, 0, 0, 0); if (!a->red++) LOG("[RED] movie: AVC access unit of %zu bytes, the input buffer has %zu", c.len, cap); return -1; }
    memcpy(b, a->au, c.len);
    if (AMediaCodec_queueInputBuffer(a->c, (size_t)i, 0, c.len, (uint64_t)(pts_us < 0 ? 0 : pts_us), 0) != AMEDIA_OK) { if (!a->red++) LOG("[RED] movie: AVC packet not queued (first case)"); return -1; }
    if (c.picture) a->pending++;
    if (!atomic_load_explicit(&a->cancel, memory_order_acquire)) drain(a, a->nq ? 0 : 8000);
    for (int k = 0; k < 10 && a->pending > PENDING_MAX && !a->nq && !atomic_load_explicit(&a->cancel, memory_order_acquire); k++) drain(a, 20000);
    return 0;
}
static void end_of_stream(mavc *a) {   // flush: every picture still inside the decoder comes out
    if (!a->c || a->eos_done || atomic_load_explicit(&a->cancel, memory_order_acquire)) return;
    if (!a->eos_sent) {
        ssize_t i = input_slot(a); if (i < 0) return;
        AMediaCodec_queueInputBuffer(a->c, (size_t)i, 0, 0, 0, AMEDIACODEC_BUFFER_FLAG_END_OF_STREAM); a->eos_sent = 1;
    }
    for (int k = 0; k < 50 && !a->eos_done && !a->nq && !atomic_load_explicit(&a->cancel, memory_order_acquire); k++) drain(a, 20000);
}
// 0 empty, -1 use the ordinary crop/pad path without removing the head, 1 consumed.
int mavc_visit_nv12(mavc *a, int flush, int w, int h, int64_t *pts_us,
                    void (*visit)(void *, const uint8_t *), void *ctx) {
    a->visit_ready = 0;
    if (!visit || a->rgba || w <= 0 || h <= 0 || ((w | h) & 1)) return -1;
    if (a->c) drain(a, 0);
    if (!a->nq && flush) end_of_stream(a);
    if (!a->nq) return 0;
    if (a->q[0].w != w || a->q[0].h != h) {
        a->visit_ready = 1; // The crop/pad fallback must take this head before draining again.
        return -1;
    }
    uint8_t *f = a->q[0].nv12;
    if (pts_us) *pts_us = a->q[0].pts;
    memmove(a->q, a->q + 1, --a->nq * sizeof a->q[0]);
    visit(ctx, f);
    nv12_pool_put(a, f, (size_t)w * h * 3 / 2);
    return 1;
}
int mavc_take(mavc *a, int flush, uint8_t *dst, int w, int h, int64_t *pts_us) {
    if (a->c && !(a->visit_ready && a->nq)) drain(a, 0);
    a->visit_ready = 0;
    if (!a->nq && flush) end_of_stream(a);
    if (!a->nq) return 0;
    uint8_t *f = a->q[0].nv12; int pw = a->q[0].w, ph = a->q[0].h; if (pts_us) *pts_us = a->q[0].pts;
    memmove(a->q, a->q + 1, --a->nq * sizeof a->q[0]);
    int cw = pw < w ? pw : w, chh = ph < h ? ph : h;
    if (a->rgba) {   // a smaller picture is padded with opaque black, a larger one cropped
        if (cw < w || chh < h) for (size_t i = 0; i < (size_t)w * h; i++) ((uint32_t *)dst)[i] = 0xff000000u;
        uint8_t *rows = malloc((size_t)pw * 4 * chh);
        if (rows) {
            nx_nv12_to_rgba(f, f + (size_t)pw * ph, pw, chh, pw, rows, pw * 4, a->bt709, a->full);
            for (int r = 0; r < chh; r++) memcpy(dst + (size_t)r * w * 4, rows + (size_t)r * pw * 4, (size_t)cw * 4);
            free(rows);
        }
    } else {
        if (cw < w || chh < h) { memset(dst, 16, (size_t)w * h); memset(dst + (size_t)w * h, 128, (size_t)w * h / 2); }
        for (int r = 0; r < chh; r++) memcpy(dst + (size_t)r * w, f + (size_t)r * pw, (size_t)cw);
        size_t uvb = (size_t)((cw + 1) & ~1); if (uvb > (size_t)w) uvb = (size_t)w;
        for (int r = 0; r < (chh + 1) / 2 && r < h / 2; r++) memcpy(dst + (size_t)w * h + (size_t)r * w, f + (size_t)pw * ph + (size_t)r * pw, uvb);
    }
    nv12_pool_put(a, f, (size_t)pw * ph * 3 / 2);
    return 1;
}
