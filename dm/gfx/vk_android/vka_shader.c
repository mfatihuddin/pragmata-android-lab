// Shaders of the Vulkan replay: the game's library (android/SHADERS.md), its entries as VkShaderModules, and NVN programs resolved to one shader per stage.
// The library is <pack folder>/shaders/v-<DMSH_VK_CHAIN>/dmsh_vk.lib beside its inputs.tsv (the pack folder is the one the modules came from, dm_module_dir), or the file
// DM_VK_SHLIB names. One whose chain, Vulkan chain or game is not this host's is refused with a [RED] line: the game runs on with no draws. While this version's library is
// not in the pack yet (the app's delta update makes it, android/SHADERS.md#delta-updates), another v-<V>/ of the pack whose header carries this host's DMSH_VK_ABI is played
// instead (the newest): what the replay reads of it is the same; the new library is taken from the next start. Modules are made at a program's first draw (the submit
// thread), not at nvnProgramSetShaders
#if defined(__ANDROID__)
#include "vka.h"
#include "vka_memu_spv.h"
#include "../nvn/nvn_mtl.h"
#include "../nvn/dmsh_chain.h"
#include "../nvn/dmsh_chain_vk.h"
#include "vka_spvpatch.h"
#include "vka_coverage_quad_x.h"
#include "vka_astra_txd.h"
#include "vka_astra_txd_all.h"
#include "vka_fscover.h"
#include "vka_layerreq.h"
#include "plat/plat.h"
#include "vka_astra.h"
#include "vka_astra_fields.h"
#include "vka_astra_material.h"
#include "vka_evolution.h"
#include "vka_astra_quad_lod.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include <time.h>

static vka_shlib g_lib; static int g_lib_state;   // 0 not tried, 1 loaded, -1 none
static int g_lib_empty; static dmsh_vk_header g_lib_empty_h;   // no library in the pack: an empty one played, every shader from the run-time layer (lib_load)
static const char *layer_root(void); static void layer_map(const char *root);
static void layer_drop(void *obj) { vka_shlib_close(obj); free(obj); }
static vka_lylife g_ly = VKA_LYLIFE_INIT(layer_drop);   // the run-time layer's mappings (vka_layerreq.h): the current one, and replaced ones while a lookup still holds them
static _Atomic unsigned g_layer_gen; static time_t g_layer_mt, g_layer_polled; static off_t g_layer_sz; static unsigned g_layer_n;
static char g_lib_path[1024];                       // the library loaded (vka_shader_lib_path)
static int g_kept;                                  // the library is one a sample kept (sampled-keep.json beside it, lib_load): the layer verifies the shaders played (vka_prog_shaders)
static _Atomic int g_check_due;                     // DM_VK_SHLIB_CHECK: the check is to run (lib_ready)
static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;

// How each stage runs the subgroup operations of a library built for sg lanes (DMSH_VK_F_SUBGROUP shaders). A module built for 64 lanes splits ballots and shuffles into
// 32-lane halves, so it is right on 32 or 64 lanes; one built for n lanes, on n. Per stage, in this order: no subgroup operations in the stage on this device = rewritten
// as one-invocation subgroups (single_lane); a size the library is right for that the device may vary and lets a pipeline pin (subgroupSizeControl, the stage in
// requiredSubgroupSizeStages) = pinned to it (VkPipelineShaderStageRequiredSubgroupSizeCreateInfo, vka_pso.c); the device's fixed size right for the library = as built;
// otherwise (a wrong or varying size that cannot be pinned) = one-invocation subgroups too. Mesa Turnip on the Adreno 840 reports 128 lanes (64-128) with fragment and
// compute pinnable: before this, every stage ran the 64-lane modules at up to 128 lanes (black cave walls in DKB); now fragment and compute are pinned to 64 and the
// vertex, tessellation and geometry stages run one-lane subgroups, as on Qualcomm's driver (which has none in those stages). DM_VK_SUBGROUP_PIN (restart): 0 = no pinning,
// 1 = every stage the device lets pin (default), any other value = a VkShaderStageFlags mask of the stages that may pin (0x30: fragment and compute)
static uint32_t g_sg_pin[8]; static uint8_t g_sg_one[8];   // by DMSH_VK_STAGE_*
static const uint32_t g_stage_bit[8] = {VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, VK_SHADER_STAGE_GEOMETRY_BIT,
                                        VK_SHADER_STAGE_FRAGMENT_BIT, VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_STAGE_TASK_BIT_EXT, VK_SHADER_STAGE_MESH_BIT_EXT};
static void sg_plan(unsigned sg) {
    static const char *const nm[8] = {"vertex", "tess control", "tess evaluation", "geometry", "fragment", "compute", "task", "mesh"};
#define SG_OK(n) (sg == 64 ? ((n) == 32 || (n) == 64) : (n) == sg)
    unsigned pin = 0; int pm = VKA_ENV("DM_VK_SUBGROUP_PIN", 1); uint32_t pin_stages = pm == 1 ? V.subgroup_req_stages : V.subgroup_req_stages & (uint32_t)pm;
    if (V.subgroup_min != V.subgroup_max && pin_stages)
        for (unsigned c = sg; c >= 32 && !pin; c /= 2) if (SG_OK(c) && c >= V.subgroup_min && c <= V.subgroup_max) pin = c;
    // Turnip's geometry stage computes subgroup operations wrong at a pinned 64 (T30, Mesa 26.3: DKB's terrain culling GS 5d537f7630ec3671 left the cave walls black; one-lane
    // subgroups there drew them right, with every other stage pinned). Eden leaves geometry out of Turnip's subgroup stages too. DM_VK_SUBGROUP_GS (restart): 0 = the geometry
    // stage runs one-lane subgroups, 1 = as the device reports; default 0 on VK_DRIVER_ID_MESA_TURNIP, 1 on other drivers
    uint32_t stages = V.subgroup_stages;
    if (!VKA_ENV("DM_VK_SUBGROUP_GS", V.driver_id != VK_DRIVER_ID_MESA_TURNIP)) stages &= ~(uint32_t)VK_SHADER_STAGE_GEOMETRY_BIT;
    char q[256]; size_t qn = 0; q[0] = 0; int one_new = 0;
    for (int i = 0; i < 8; i++) {
        if (i >= DMSH_VK_STAGE_TS && !V.mesh) continue;
        uint32_t b = g_stage_bit[i]; g_sg_pin[i] = 0; g_sg_one[i] = 0;
        if (!(stages & b)) g_sg_one[i] = 1;
        else if (pin && (pin_stages & b)) g_sg_pin[i] = pin;
        else if (!SG_OK(V.subgroup_size) || V.subgroup_min != V.subgroup_max) g_sg_one[i] = 1, one_new = 1;
        qn += (size_t)snprintf(q + qn, sizeof q - qn, "%s%s %s", i ? ", " : "", nm[i], g_sg_one[i] ? "one lane" : g_sg_pin[i] ? (pin == 64 ? "pinned 64" : "pinned 32") : "as built");
        if (qn >= sizeof q) qn = sizeof q - 1;
    }
#undef SG_OK
    VLOG("subgroup shaders (built for %u lanes; the device's %u, %u-%u, pinnable in %#x, pinned in %#x): %s", sg, V.subgroup_size, V.subgroup_min, V.subgroup_max, V.subgroup_req_stages, pin ? pin_stages : 0, q);
    if (one_new) VLOG("subgroup shaders: stages whose subgroup size is wrong for the library or varies unpinned run them as one-invocation subgroups");
}
uint32_t vka_shader_sg_pin(int stage) { return stage >= 0 && stage < 8 ? g_sg_pin[stage] : 0; }

// Compute shaders' subgroup shuffles through workgroup memory (the library's DMSH_VK_MOD_SHUFFLE_LDS modules, vk_android_spv.py shuffle_lds). Turnip has no
// arbitrary-index shuffle instruction: ir3 makes each OpGroupNonUniformShuffle a loop of rotates, one pass per distinct (index - lane) in the subgroup, and the translator's
// LDSM / MOVM gathers take up to 24 (agl's upscaler network in DKB, 14a8aaf3e0a9edbd: 10.7 ms a dispatch on the Adreno 840, 2.0 ms with the module through workgroup
// memory). Qualcomm's driver shuffles natively and runs the base module faster (1.7 ms against 1.9). DM_VK_SHUFFLE_LDS (restart): 1 = those modules, 0 = the base ones;
// default 1 on VK_DRIVER_ID_MESA_TURNIP, 0 on other drivers. Needs DMSH_VK_SHARED_MAX bytes of shared memory (the library keeps the modules within it).
// Those modules index workgroup memory by SubgroupId * SubgroupSize + lane. A shader whose subgroup operations run as one-invocation subgroups (single_lane) takes the
// base module instead (cs_variant): the rewrite makes SubgroupSize 1 and the lane 0 but leaves SubgroupId, so every invocation of a subgroup would share one slot
static int g_shuffle_lds = -1;
static void shuffle_plan(void) {
    const char *ev = getenv("DM_VK_SHUFFLE_LDS");
    int want = ev && *ev ? atoi(ev) != 0 : V.driver_id == VK_DRIVER_ID_MESA_TURNIP;
    int fits = V.props.limits.maxComputeSharedMemorySize >= DMSH_VK_SHARED_MAX;
    g_shuffle_lds = want && fits;
    VLOG("compute subgroup shuffles: %s", g_shuffle_lds ? "through workgroup memory where the library has the module (DM_VK_SHUFFLE_LDS=0: the instruction)"
         : want ? "the instruction (the device's shared memory is under DMSH_VK_SHARED_MAX)" : "the instruction (DM_VK_SHUFFLE_LDS=1: through workgroup memory)");
}
// DM_VK_ONE_LANE_BASE (restart; default 1): 1 = a one-lane compute shader takes the base module, and single_lane leaves a module that addresses whole subgroups as built;
// 0 = neither (the shuffle module is rewritten like any other)
static int g_one_lane_base = -1;
static int one_lane_base(void) {
    if (g_one_lane_base < 0) { const char *ev = getenv("DM_VK_ONE_LANE_BASE"); g_one_lane_base = !(ev && *ev && !atoi(ev)); }
    return g_one_lane_base;
}
static int one_lane_forced(uint64_t key);
static int runs_one_lane(uint64_t key, int stage) { return stage >= 0 && stage < 8 && (g_sg_one[stage] || one_lane_forced(key)); }   // single_lane rewrites its modules
static int one_lane_pick_base(const vka_shader *s) { return (s->e->flags & DMSH_VK_F_SUBGROUP) && one_lane_base() && runs_one_lane(s->key, s->e->stage); }
// The compute module variant a pipeline of s uses: DMSH_VK_MOD_SHUFFLE_LDS where the device takes it and the shader does not run as one lane, else the base
static int cs_variant(const vka_shader *s) {
    if (g_shuffle_lds < 0) shuffle_plan();
    if (s->e->stage != DMSH_VK_STAGE_CS || !g_shuffle_lds || !vka_shlib_module(s->lib, s->e, DMSH_VK_MOD_SHUFFLE_LDS)) return DMSH_VK_MOD_BASE;
    if (vka_ev_shflnat_enabled() && !runs_one_lane(s->key, s->e->stage) &&
        (s->e->flags & DMSH_VK_F_SUBGROUP) && s->lib && !s->lib->differs &&
        s->lib->h && s->lib->h->subgroup_size == 64 &&
        (!vka_shader_sg_pin(DMSH_VK_STAGE_CS) || vka_shader_sg_pin(DMSH_VK_STAGE_CS) == 64) &&
        ev_shflnat_is_target(s->key)) {
        static pthread_mutex_t sn_mu = PTHREAD_MUTEX_INITIALIZER;
        static uint64_t sn_seen[32]; static int sn_nseen; int sn_fresh = 1;
        pthread_mutex_lock(&sn_mu);
        for (int i = 0; i < sn_nseen; i++) if (sn_seen[i] == s->key) sn_fresh = 0;
        if (sn_fresh && sn_nseen < 32) sn_seen[sn_nseen++] = s->key; else sn_fresh = 0;
        pthread_mutex_unlock(&sn_mu);
        if (sn_fresh) VLOG("EVOLUTION TURBO SHFL Nat %016llx: base Wave64 native module", (unsigned long long)s->key);
        return DMSH_VK_MOD_BASE;
    }
    if (!one_lane_pick_base(s)) return DMSH_VK_MOD_SHUFFLE_LDS;
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static uint64_t seen[32]; static int nseen; int fresh = 1;
    pthread_mutex_lock(&mu);
    for (int i = 0; i < nseen; i++) if (seen[i] == s->key) fresh = 0;
    if (fresh && nseen < 32) seen[nseen++] = s->key; else fresh = 0;
    pthread_mutex_unlock(&mu);
    if (fresh) VLOG("shader %016llx: the base module (one-invocation subgroups; DM_VK_ONE_LANE_BASE)", (unsigned long long)s->key);
    return DMSH_VK_MOD_BASE;
}
VkShaderModule vka_shader_cs_module(vka_shader *s) {
    VkShaderModule m = cs_variant(s) == DMSH_VK_MOD_SHUFFLE_LDS ? vka_shader_module(s, DMSH_VK_MOD_SHUFFLE_LDS) : VK_NULL_HANDLE;
    return m ? m : vka_shader_module(s, DMSH_VK_MOD_BASE);   // (that module not made: logged by vka_shader_module; the base one)
}

const char *vka_shader_lib_path(void) { return g_lib_path; }
unsigned vka_shader_lib_differs(void) { return g_lib_state > 0 ? g_lib.differs : 0; }

static int lib_load(void) {
    if (g_lib_state) return g_lib_state > 0;
    g_lib_state = -1;
    char path[1024], err[256]; const char *e = getenv("DM_VK_SHLIB"); const char *dir = dm_module_dir(); dir = dir && *dir ? dir : ".";
    if (e && *e) snprintf(path, sizeof path, "%s", e);
    else snprintf(path, sizeof path, "%s/shaders/" DMSH_VK_DIR_PREFIX "%s/" DMSH_VK_LIB_FILE, dir, DMSH_VK_CHAIN);
    int have = !access(path, R_OK) && vka_shlib_open(&g_lib, path, DMSH_CHAIN, DMSH_VK_CHAIN, DM_GAME_ID, DMSH_VK_ABI, err, sizeof err);
    if (!have && !(e && *e)) {   // this version's library not in the pack (yet): the newest other v-<V>/ that this host reads the same (its ABI), else the newest of a compatible older ABI
        char why[256]; snprintf(why, sizeof why, "%s", access(path, R_OK) ? "missing" : err);
        char sd[1024], best[1024] = "", cbest[1024] = "", old[1024] = ""; time_t bt = 0, cbt = 0, ot = 0; snprintf(sd, sizeof sd, "%s/shaders", dir);
        DIR *d = opendir(sd); struct dirent *de;
        while (d && (de = readdir(d))) {
            if (strncmp(de->d_name, DMSH_VK_DIR_PREFIX, strlen(DMSH_VK_DIR_PREFIX))) continue;
            char p[1024]; struct stat st; vka_shlib t; char e2[256];
            if (snprintf(p, sizeof p, "%s/%s/" DMSH_VK_LIB_FILE, sd, de->d_name) >= (int)sizeof p || stat(p, &st) || !strcmp(p, path)) continue;
            if (vka_shlib_open(&t, p, DMSH_CHAIN, DMSH_VK_CHAIN, DM_GAME_ID, DMSH_VK_ABI, e2, sizeof e2)) {
                int compat = t.by_abi == 2; vka_shlib_close(&t);
                if (compat) { if (!*cbest || st.st_mtime > cbt) { snprintf(cbest, sizeof cbest, "%s", p); cbt = st.st_mtime; } }
                else if (!*best || st.st_mtime > bt) { snprintf(best, sizeof best, "%s", p); bt = st.st_mtime; }
                continue;
            }
            // A library made before the abi field (all zero): its ABI is not known, so it is the last resort, played with a warning rather than nothing drawn
            // (the user's choice: never block Play on it; the app suggests one more shader update, after which updates are deltas of the same ABI)
            int legacy = vka_shlib_open(&t, p, NULL, NULL, DM_GAME_ID, NULL, e2, sizeof e2);
            if (legacy) { static const char z[12]; legacy = !memcmp(t.h->abi, z, sizeof z); vka_shlib_close(&t); if (!legacy) snprintf(e2, sizeof e2, "another ABI than this host's %s", DMSH_VK_ABI); }
            if (!legacy) { VLOG("shader library %s not usable here: %s", p, e2); continue; }
            if (!*old || st.st_mtime > ot) { snprintf(old, sizeof old, "%s", p); ot = st.st_mtime; }
        }
        if (d) closedir(d);
        if (!*best && *cbest) snprintf(best, sizeof best, "%s", cbest);   // (an older ABI's library: after every one of the host's own ABI)
        if (*best && vka_shlib_open(&g_lib, best, DMSH_CHAIN, DMSH_VK_CHAIN, DM_GAME_ID, DMSH_VK_ABI, err, sizeof err)) {
            char v[17], a[13]; vka_shlib_str(g_lib.h->vk_chain, v); memcpy(a, g_lib.h->abi, 12); a[12] = 0;
            if (g_lib.by_abi == 2) VLOG("shader library %s: this host's version %s is %s (the app's shader update makes it); playing version %s, of the older ABI %s that this host's %s "
                                        "still plays (vka_abi_compat.h: differences %#x)", path, DMSH_VK_CHAIN, why, v, a, DMSH_VK_ABI, g_lib.differs);
            else VLOG("shader library %s: this host's version %s is %s (the app's shader update makes it); playing version %s, the same ABI %s", path, DMSH_VK_CHAIN, why, v, DMSH_VK_ABI);
            snprintf(path, sizeof path, "%s", best); have = 1;
        } else if (!*best && *old && vka_shlib_open(&g_lib, old, NULL, NULL, DM_GAME_ID, NULL, err, sizeof err)) {
            char v[17]; vka_shlib_str(g_lib.h->vk_chain, v);
            VRED("shader library %s: this host's version %s is %s; playing version %s, made before versioned shader updates (no ABI in its header, this host's is %s): "
                 "it may draw wrong. Update the shaders once in the app; later updates are then partial", path, DMSH_VK_CHAIN, why, v, DMSH_VK_ABI);
            snprintf(path, sizeof path, "%s", old); have = 1;
        } else if (layer_root()) {
            // No library at all, but the run-time layer may make every shader the game asks for (android/SHADERS.md "Shaders the library lacks"): an empty library of this
            // host's header, so every key is a miss (noted, requested, its draws skipped until the layer has it). Its translator answers are the ones this host's tools build
            // the layer with (DMSH_VK_SUBGROUP_SIZE, DMSH_VK_SSBO_ALIGN), so the subgroup plan below is the layer's
            char e2[256];
            if (!vka_shlib_empty(&g_lib, &g_lib_empty_h, DMSH_CHAIN, DMSH_VK_CHAIN, DM_GAME_ID, DMSH_VK_ABI, DMSH_VK_SUBGROUP_SIZE, DMSH_VK_SSBO_ALIGN, e2, sizeof e2)) {
                VRED("no shader library at %s and no empty one made (%s): nothing is drawn", path, e2); return 0; }
            VRED("no shader library at %s (the pack's shaders/" DMSH_VK_DIR_PREFIX "%s: %s) and none of another version with this host's ABI %s: playing with an empty one; the shader "
                 "layer (%s) makes each shader the game asks for while it runs, and the draws and dispatches that need one are skipped until it has it", path, DMSH_VK_CHAIN, why, DMSH_VK_ABI, layer_root());
            g_lib_empty = 1; have = 1;
        } else { VRED("no shader library at %s (the pack's shaders/" DMSH_VK_DIR_PREFIX "%s: %s) and none of another version with this host's ABI %s: nothing is drawn", path, DMSH_VK_CHAIN, why, DMSH_VK_ABI); return 0; }
    }
    if (!have) { VRED("shader library %s refused: %s; nothing is drawn", path, access(path, R_OK) ? "missing" : err); return 0; }
    if (!g_lib_empty) snprintf(g_lib_path, sizeof g_lib_path, "%s", path);   // (empty: none named, vcap_shlib_path)
    if (!g_lib_empty) {   // a library a sample kept (android/SHADERS.md "Sampled keep"): one stat at the load, never in a draw
        char kp[1100]; const char *sl = strrchr(path, '/');
        if (sl && snprintf(kp, sizeof kp, "%.*s/sampled-keep.json", (int)(sl - path), path) < (int)sizeof kp) g_kept = !access(kp, R_OK);
    }
    // The translator's answers in the header against this device: modules built for 64-lane subgroups split ballots and shuffles into 32-lane halves, so they are right on
    // 32 or 64 lanes; storage buffers are bound rounded down to ssbo_align, which the device's alignment must divide (android/SHADERS.md "Translator answers")
    unsigned sg = g_lib.h->subgroup_size ? g_lib.h->subgroup_size : 32, sa = g_lib.h->ssbo_align;
    sg_plan(sg); shuffle_plan();
    if (sa && (sa % V.sb_align)) { VRED("shader library %s refused: built for storage buffers at %u-byte boundaries, the device needs %llu; nothing is drawn", path, sa, (unsigned long long)V.sb_align); vka_shlib_close(&g_lib); return 0; }
    char inputs[17]; vka_shlib_str(g_lib.h->inputs, inputs);
    VLOG("shader library %s: %u shaders, %u modules, %.1f MB (chain %s, Vulkan chain %s, inputs %s; %u-lane subgroups, storage buffers at %u)", g_lib_empty ? "(none: empty, the shader layer only)" : path,
         g_lib.h->entry_count, g_lib.h->mod_count, g_lib.size / 1e6, DMSH_CHAIN, DMSH_VK_CHAIN, inputs, sg, sa ? sa : 1);
    g_lib_state = 1;
    if (layer_root()) layer_map(layer_root());   // map an existing run-time layer at once, even beside a prepared library (e.g. disjoint supplement + played layer), so prewarm and pipeline cache see both
    const char *ck = getenv("DM_VK_SHLIB_CHECK");
    if (ck && atoi(ck)) atomic_store(&g_check_due, 1);   // (run by lib_ready without g_mu: the check makes shaders, which take it)
    return 1;
}
// lib_load under g_mu, then DM_VK_SHLIB_CHECK's check once the library is in (on the caller's thread, g_mu released). 1 = a library is played
static int lib_ready(void) {
    pthread_mutex_lock(&g_mu); int ok = lib_load(); pthread_mutex_unlock(&g_mu);
    if (ok && atomic_exchange(&g_check_due, 0)) vka_shlib_check_all(&g_lib);
    return ok;
}
// The library played as one number: FNV-1a of its header (chains, game, profile inputs, table sizes, blob size, ABI), which every rebuild or shader update changes. 0 = none.
// With no library (the empty one, every shader from the run-time layer) the empty header is the same in every run, so the layer's header is hashed after it (its inputs
// digest, entry count and blob size change whenever the packer adds or rebuilds a shader); without a layer yet, the empty header alone, as before. The pipeline cache reads
// the id once, when it opens at the start (vka_pso.c pc_open_once, after lib_load mapped an earlier run's layer), and stamps its file with it: a later start whose layer
// changed compares the shaders the stamp lists (vka_pckeep.h vka_pck_decide, by vka_shader_content) instead of reading the file as the same library's, so the pipelines of
// layer entries rebuilt since are counted stale. A layer mapped while the game runs does not change the run's stamp
static uint64_t fnv(const void *p, size_t n, uint64_t h) { const uint8_t *b = p; for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull; return h; }
uint64_t vka_shader_lib_id(void) {
    pthread_mutex_lock(&g_mu);   // (lib_load and layer_map change g_lib and the layer under g_mu)
    uint64_t h = 0;
    if (lib_load()) {
        h = fnv(g_lib.h, sizeof *g_lib.h, 1469598103934665603ull);
        vka_lyh *LH = vka_ly_get(&g_ly);
        if (LH) { const vka_shlib *LY = LH->obj; h = fnv("layer", 5, h); h = fnv(LY->h, sizeof *LY->h, h); }
        vka_ly_put(&g_ly, LH);
        if (!h) h = 1;
    }
    pthread_mutex_unlock(&g_mu);
    return h;
}

// ---------- Static memory: buffers that live as long as the process ----------
typedef struct { VkBuffer buf; VkDeviceMemory mem; uint8_t *ptr; VkDeviceSize size, used; } stblk;
static stblk g_st;
int vka_static(VkDeviceSize n, VkDeviceSize align, vka_span *out) {
    if (!align) align = 16;
    pthread_mutex_lock(&g_mu);
    VkDeviceSize o = (g_st.used + align - 1) / align * align;
    if (!g_st.buf || o + n > g_st.size) {
        stblk b = {0}; b.size = n > (4u << 20) ? (n + 0xFFFF) & ~(VkDeviceSize)0xFFFF : 4u << 20;
        VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = b.size, .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | (V.db_on ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0)};
        VkMemoryRequirements mr; void *p = NULL; uint32_t t = UINT32_MAX;
        if (!vk.vkCreateBuffer(V.dev, &bi, NULL, &b.buf)) {
            vk.vkGetBufferMemoryRequirements(V.dev, b.buf, &mr);
            t = vka_mem_type(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
            VkMemoryAllocateFlagsInfo afi = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
            VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = V.db_on ? &afi : NULL, .allocationSize = mr.size, .memoryTypeIndex = t};
            if (t == UINT32_MAX || vk.vkAllocateMemory(V.dev, &ai, NULL, &b.mem) || vk.vkBindBufferMemory(V.dev, b.buf, b.mem, 0) || vk.vkMapMemory(V.dev, b.mem, 0, VK_WHOLE_SIZE, 0, &p)) p = NULL;
        }
        if (!p) { pthread_mutex_unlock(&g_mu); VRED("static block of %llu bytes not allocated", (unsigned long long)b.size); return 0; }
        b.ptr = p; g_st = b; o = 0;   // the old block stays (its buffers are still bound by shaders)
    }
    g_st.used = o + n; *out = (vka_span){g_st.buf, g_st.ptr + o, o};
    pthread_mutex_unlock(&g_mu);
    return 1;
}

// ---------- Texture pool reads: every module made reports the pool IDs it reads (vka_spv_pool_fb; vka_tex.c "Texture pool reads") ----------
#include "vka_modhold.h"

static vka_modmap g_modmap;
static pthread_mutex_t g_modmu = PTHREAD_MUTEX_INITIALIZER;
static int g_mod_release;
static PFN_vkCreateShaderModule g_mod_create;
static PFN_vkDestroyShaderModule g_mod_destroy;
static _Atomic uint64_t g_mod_released;

int vka_shader_mod_release(void) { return g_mod_release; }

static VkResult VKAPI_CALL csm_id(VkDevice d, const VkShaderModuleCreateInfo *ci,
                                const VkAllocationCallbacks *a, VkShaderModule *m) {
    VkResult r = g_mod_create(d, ci, a, m);
    if (r == VK_SUCCESS && *m && ci && ci->pCode && ci->codeSize && !ci->pNext && !ci->flags) {
        vka_mod_id id = {0};
        plat_sha256(ci->pCode, ci->codeSize, id.digest);
        pthread_mutex_lock(&g_modmu);
        (void)vka_modmap_add(&g_modmap, (uintptr_t)*m, id);
        pthread_mutex_unlock(&g_modmu);
    }
    return r;
}

static void VKAPI_CALL dsm_id(VkDevice d, VkShaderModule m, const VkAllocationCallbacks *a) {
    pthread_mutex_lock(&g_modmu);
    vka_modmap_del(&g_modmap, (uintptr_t)m);
    pthread_mutex_unlock(&g_modmu);
    g_mod_destroy(d, m, a);
}

int vka_shader_module_id(VkShaderModule module, vka_mod_id *id) {
    *id = (vka_mod_id){0};
    if (!g_mod_release) { id->legacy_handle = (uintptr_t)module; return 1; }
    pthread_mutex_lock(&g_modmu);
    int found = vka_modmap_get(&g_modmap, (uintptr_t)module, id);
    pthread_mutex_unlock(&g_modmu);
    return found;   // on OOM or handle conflict use the full pipeline, without a GPL key
}

void vka_shader_module_id_hook(void) {
    const char *override = getenv("DM_VK_SPV_OVERRIDE");
    g_mod_release = VKA_ENV("DM_VK_MOD_RELEASE", 1) && (!override || !*override);
    if (g_mod_release) {
        g_mod_create = vk.vkCreateShaderModule;
        g_mod_destroy = vk.vkDestroyShaderModule;
        vk.vkCreateShaderModule = csm_id;
        vk.vkDestroyShaderModule = dsm_id;
    }
    VLOG("shader module release: %s (DM_VK_MOD_RELEASE, restart)", g_mod_release ? "on" : "off");
}

void vka_shader_derive_copy(vka_shader *dst, const vka_shader *src) {
    if (g_mod_release) pthread_mutex_lock(&g_mu);
    *dst = *src;
    if (g_mod_release) pthread_mutex_unlock(&g_mu);
    dst->mod_rebuild = 0;
    dst->mod_pins = 0;
}

void vka_shader_pin(vka_shader *s) {
    if (!g_mod_release || !s || !s->mod_rebuild) return;
    pthread_mutex_lock(&g_mu);
    vka_mh_pin(&s->mod_pins);
    pthread_mutex_unlock(&g_mu);
}

void vka_shader_unpin(vka_shader *s) {
    if (!g_mod_release || !s || !s->mod_rebuild) return;
    VkShaderModule slots[sizeof s->mods / sizeof s->mods[0]] = {0};
    pthread_mutex_lock(&g_mu);
    if (vka_mh_unpin(&s->mod_pins)) {
        memcpy(slots, s->mods, sizeof slots);
        memset(s->mods, 0, sizeof s->mods);
    }
    pthread_mutex_unlock(&g_mu);
    for (size_t i = 0; i < sizeof slots / sizeof slots[0]; i++) if (slots[i]) {
        vk.vkDestroyShaderModule(V.dev, slots[i], NULL); // also gives back its PFB twin
        uint64_t n = atomic_fetch_add(&g_mod_released, 1) + 1;
        if (n == 1 || n == 128 || n == 512)
            VLOG("shader module release: %llu library slots retired after pipeline use", (unsigned long long)n);
    }
}

// The hook sits over vkCreateShaderModule, so every module of the library and every variant made from it at pipeline time (vertex inputs, outputs, textures retyped,
// instanced, geometry claim and link, folded constants) carries the code; the replay's own modules read no pool and pass unchanged. A pixel module given
// EarlyFragmentTests (its stores would otherwise move its depth test after shading) gets a twin without them for the pipelines whose tests must stay late: alpha to
// coverage, or the alpha test on when its discard is the module's only one (vka_shader_pfb_pick, vka_pso.c). A module the rewrite refuses is used as it is: its pool
// reads report nothing (counted, logged)
static PFN_vkCreateShaderModule g_csm_next; static PFN_vkDestroyShaderModule g_dsm_next;
typedef struct { VkShaderModule early, late; int kind; } pfb_twin;
static pfb_twin *g_tw; static size_t g_ntw, g_twcap; static pthread_mutex_t g_twmu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic uint64_t g_pfb_mods, g_pfb_sites, g_pfb_early, g_pfb_blind;
static VkResult VKAPI_CALL csm_pfb(VkDevice d, const VkShaderModuleCreateInfo *ci, const VkAllocationCallbacks *a, VkShaderModule *m) {
    unsigned fl = vka_tex_pfb_flags();
    if (!fl || !ci || !ci->pCode || ci->codeSize < 20) return g_csm_next(d, ci, a, m);
    size_t on = 0; int sites = 0, kind = 0; char err[200] = "";
    uint32_t *o = vka_spv_pool_fb(ci->pCode, ci->codeSize / 4, DMSH_VK_SET_POOL, DMSH_VK_POOL_TEX_BINDING, VKA_POOL_FB_SET, VKA_POOL_FB_BINDING, fl, DMSH_VK_SPEC_ALPHA_FUNC, &on, &sites, &kind, err, sizeof err);
    if (!o) {
        if (err[0]) { uint64_t n = atomic_fetch_add(&g_pfb_blind, 1); if (n < 8) VRED("texture pool reads: a module's pool reads report nothing (%s): a texture it alone reads through the pool is not made", err); }
        return g_csm_next(d, ci, a, m);
    }
    VkShaderModuleCreateInfo c2 = *ci; c2.codeSize = on * 4; c2.pCode = o;
    VkResult r = g_csm_next(d, &c2, a, m);
    free(o);
    if (r) return r;
    uint64_t nm = atomic_fetch_add(&g_pfb_mods, 1) + 1; atomic_fetch_add(&g_pfb_sites, (uint64_t)sites);
    if (kind) {   // the twin without EarlyFragmentTests
        atomic_fetch_add(&g_pfb_early, 1);
        VkShaderModule lm = VK_NULL_HANDLE;
        int l_ok = 1;
        if (sites > 0) {
            size_t ln = 0; int ls = 0, lk = 0;
            unsigned lfl = fl & ~(unsigned)(VKA_PFB_EARLY | VKA_PFB_EARLY_ATOMIC | VKA_PFB_EARLY_ALL_RW);
            uint32_t *l = vka_spv_pool_fb(ci->pCode, ci->codeSize / 4, DMSH_VK_SET_POOL, DMSH_VK_POOL_TEX_BINDING, VKA_POOL_FB_SET, VKA_POOL_FB_BINDING, lfl,
                                          DMSH_VK_SPEC_ALPHA_FUNC, &ln, &ls, &lk, err, sizeof err);
            if (l) { c2.codeSize = ln * 4; c2.pCode = l; if (g_csm_next(d, &c2, a, &lm)) lm = VK_NULL_HANDLE; free(l); }
            else l_ok = 0;
        } else {
            if (g_csm_next(d, ci, a, &lm)) lm = VK_NULL_HANDLE;
        }
        if (g_mod_release && !lm) l_ok = 0;   // a rebuilt early module still needs a late alternative
        pthread_mutex_lock(&g_twmu);
        if (lm && g_ntw == g_twcap) { size_t nc = g_twcap ? 2 * g_twcap : 256; pfb_twin *n = realloc(g_tw, nc * sizeof *n); if (n) { g_tw = n; g_twcap = nc; } }
        if (lm && g_ntw < g_twcap) { g_tw[g_ntw++] = (pfb_twin){*m, lm, kind}; lm = VK_NULL_HANDLE; }
        pthread_mutex_unlock(&g_twmu);
        if (lm || !l_ok) {   // no twin: the module without the mode serves every pipeline (late tests: correct, slower)
            if (lm) g_dsm_next(d, lm, a);
            g_dsm_next(d, *m, a); *m = VK_NULL_HANDLE;
            if (sites > 0) {
                size_t ln = 0; int ls = 0, lk = 0;
                unsigned lfl = fl & ~(unsigned)(VKA_PFB_EARLY | VKA_PFB_EARLY_ATOMIC | VKA_PFB_EARLY_ALL_RW);
                uint32_t *w2 = vka_spv_pool_fb(ci->pCode, ci->codeSize / 4, DMSH_VK_SET_POOL, DMSH_VK_POOL_TEX_BINDING, VKA_POOL_FB_SET, VKA_POOL_FB_BINDING, lfl, DMSH_VK_SPEC_ALPHA_FUNC, &ln, &ls, &lk, err, sizeof err);
                if (!w2) return g_csm_next(d, ci, a, m);
                c2.codeSize = ln * 4; c2.pCode = w2; r = g_csm_next(d, &c2, a, m); free(w2);
            } else {
                r = g_csm_next(d, ci, a, m);
            }
        }
    }
    if (nm == 1 || !(nm & (nm - 1)))
        VLOG("texture pool reads: %llu modules report the pool IDs they read (%llu reads given the code, %llu pixel modules with early depth tests and a twin without, %llu refused; DM_VK_POOL_FB=0 off)",
             (unsigned long long)nm, (unsigned long long)atomic_load(&g_pfb_sites), (unsigned long long)atomic_load(&g_pfb_early), (unsigned long long)atomic_load(&g_pfb_blind));
    return r;
}
static void VKAPI_CALL dsm_pfb(VkDevice d, VkShaderModule m, const VkAllocationCallbacks *a) {
    VkShaderModule late = VK_NULL_HANDLE;
    if (m) { pthread_mutex_lock(&g_twmu);
             for (size_t i = 0; i < g_ntw; i++) if (g_tw[i].early == m) { late = g_tw[i].late; g_tw[i] = g_tw[--g_ntw]; break; }
             pthread_mutex_unlock(&g_twmu); }
    if (late) g_dsm_next(d, late, a);
    g_dsm_next(d, m, a);
}
void vka_shader_pfb_hook(void) {
    if (!vk.vkCreateShaderModule || vk.vkCreateShaderModule == csm_pfb || !vk.vkDestroyShaderModule) return;
    g_csm_next = vk.vkCreateShaderModule; vk.vkCreateShaderModule = csm_pfb;
    g_dsm_next = vk.vkDestroyShaderModule; vk.vkDestroyShaderModule = dsm_pfb;
}
VkShaderModule vka_shader_pfb_pick(VkShaderModule m, int a2c, int alpha_func) {
    if (!m) return m;
    VkShaderModule r = m;
    pthread_mutex_lock(&g_twmu);
    for (size_t i = 0; i < g_ntw; i++) if (g_tw[i].early == m) { if (a2c || (g_tw[i].kind == 2 && alpha_func)) r = g_tw[i].late; break; }
    pthread_mutex_unlock(&g_twmu);
    return r;
}

// ---------- Shaders by key ----------
// By key and library; a shader of the run-time layer by key and entry hash under g_ly_tag instead: it keeps its own copy of the entry (vka_shlib_extract), so a new layer
// whose entry for the key is byte for byte the same finds the same shader (its modules and pipelines are not made again) and the replaced layer's mapping can go
typedef struct { uint64_t key; vka_shader *sh; const vka_shlib *lib; uint64_t ch; } shent;
static shent *g_sh; static size_t g_shcap, g_shn;
static const vka_shlib g_ly_tag;   // (never read: the layer's shaders' lib in the table)
static size_t hslot(uint64_t k, size_t cap) { return (size_t)((k * 0x9E3779B97F4A7C15ull) >> 17) & (cap - 1); }
static shent *sh_find(uint64_t key, const vka_shlib *L, uint64_t ch) {
    if (!g_shcap) return NULL;
    for (size_t i = hslot(key, g_shcap);; i = (i + 1) & (g_shcap - 1)) { if (!g_sh[i].sh) return NULL; if (g_sh[i].key == key && g_sh[i].lib == L && g_sh[i].ch == ch) return &g_sh[i]; }
}
static void sh_put(uint64_t key, const vka_shlib *L, uint64_t ch, vka_shader *s) {
    if (2 * (g_shn + 1) > g_shcap) {
        size_t nc = g_shcap ? 2 * g_shcap : 1024; shent *n = calloc(nc, sizeof *n);
        for (size_t i = 0; i < g_shcap; i++) if (g_sh[i].sh) { size_t j = hslot(g_sh[i].key, nc); while (n[j].sh) j = (j + 1) & (nc - 1); n[j] = g_sh[i]; }
        free(g_sh); g_sh = n; g_shcap = nc;
    }
    size_t j = hslot(key, g_shcap); while (g_sh[j].sh) j = (j + 1) & (g_shcap - 1);
    g_sh[j] = (shent){key, s, L, ch}; g_shn++;
}

static const char *stage_name(int s) { static const char *n[] = {"vertex", "tess control", "tess evaluation", "geometry", "fragment", "compute", "task", "mesh"}; return s >= 0 && s < 8 ? n[s] : "?"; }
// What the replay cannot run yet, decided once per shader: refused shaders keep their entry, so the draws that use them are skipped and counted
static const char *refusal(const vka_shlib *L, const dmsh_vk_entry *e) {
    if (e->flags & (DMSH_VK_F_NV_PASSTHROUGH | DMSH_VK_F_NV_VIEWPORT)) return "NV-only geometry passthrough / viewport mask (a library built before the gs_passthrough answer)";
    if (e->flags & DMSH_VK_F_INTERLOCK) return "fragment shader interlock";
    if (e->stage == DMSH_VK_STAGE_GS && !V.geom) return "a geometry shader on a device without geometryShader";
    if ((e->stage == DMSH_VK_STAGE_TCS || e->stage == DMSH_VK_STAGE_TES) && !V.tess) return "a tessellation shader on a device without tessellationShader";
    // NVN2 task and mesh programs, and the pixel shaders that read their per-primitive outputs (valid only in a mesh pipeline): only with VK_EXT_mesh_shader (vka_dev.c)
    if ((e->stage == DMSH_VK_STAGE_TS || e->stage == DMSH_VK_STAGE_MS || (e->flags & DMSH_VK_F_MESH_PRIM)) && !V.mesh && !V.memu) return "a task / mesh shader (or a pixel shader of their per-primitive outputs) on a device without VK_EXT_mesh_shader (or DM_VK_MESH=0)";
    if (e->stage == DMSH_VK_STAGE_TS && !V.task && !V.memu) return "a task shader on a device with mesh shaders but without taskShader";
    if (e->stage == DMSH_VK_STAGE_TS || e->stage == DMSH_VK_STAGE_MS) {   // the workgroup (the entry's local) within the device's limit
        uint64_t inv = (uint64_t)e->local[0] * e->local[1] * e->local[2];
        if (!inv || inv > (V.memu ? V.props.limits.maxComputeWorkGroupInvocations : e->stage == DMSH_VK_STAGE_TS ? V.task_inv : V.mesh_inv)) return "a task / mesh workgroup larger than the device's (maxTaskWorkGroupInvocations / maxMeshWorkGroupInvocations)";
    }
    const dmsh_vk_bind *b = vka_shlib_binds(L, e);
    for (unsigned i = 0; i < e->bind_count; i++) if (b[i].kind == DMSH_VK_KIND_UNKNOWN) return "a binding the build could not place";
    return NULL;
}
// A module of a stage sg_plan runs as one lane (no subgroup operations there on this device, or a subgroup size the library is not right for that cannot be pinned) has them
// rewritten as subgroups of one invocation (vka_spv_subgroup_single; Qualcomm's Adreno 840 driver has them in fragment, compute, task and mesh shaders, not in the vertex pipeline's). Logged once per shader key; a module that cannot be rewritten is used as it is, with a red line
// Profile subgroup_one_lane (a workaround for Qualcomm's own driver): these shaders take the rewrite even where the device has the operations at the library's size, by
// default on VK_DRIVER_ID_QUALCOMM_PROPRIETARY only, the driver the failure was seen on. Fire Emblem Fortune's Weave's light grid (compute 35d12d6f98fa05e2, 30x17x16
// workgroups of 256: Maxwell warp OR-reductions as constant-lane shuffles, some in a branch only the reducing lane takes) lost the device at its first dispatch on the
// Adreno 830's stock 512.800.77 driver (vkQueueSubmit -4); as one invocation each lane ORs its share into the shared words atomically, the same union. That holds for its
// base module (native shuffles); its shuffle-through-memory module addresses whole subgroups, so it takes the base one (cs_variant). Other drivers (Turnip) run it as built.
// DM_VK_ONE_LANE (restart; read once): 0 = the profile's keys off; 1 = the profile's keys on any driver; <key>[,<key>...] = those keys too, on any driver (where the profile's keys
// are off, those keys only); 1,<key>[,<key>...] = both
static uint64_t g_one_env[16]; static int g_one_nenv, g_one_mode;   // g_one_mode: 0 = the profile's keys by driver, 1 = on, -1 = off
static void one_lane_env(void) {
    const char *q = getenv("DM_VK_ONE_LANE");
    if (q && !strcmp(q, "0")) g_one_mode = -1;
    else {
        if (q && q[0] == '1' && (!q[1] || q[1] == ',')) g_one_mode = 1, q += q[1] ? 2 : 1;
        for (; q && *q && g_one_nenv < 16;) { char *e; uint64_t v = strtoull(q, &e, 16); if (e == q) break; if (v) g_one_env[g_one_nenv++] = v; q = *e ? e + 1 : e; }
    }
    int on = g_one_mode > 0 || (!g_one_mode && V.driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY);
    if (DM_N_SUBGROUP_ONE_LANE) VLOG("profile subgroup_one_lane (%d shader key%s): %s%s", DM_N_SUBGROUP_ONE_LANE, DM_N_SUBGROUP_ONE_LANE == 1 ? "" : "s",
                                         g_one_mode < 0 ? "off (DM_VK_ONE_LANE=0)" : g_one_mode > 0 ? "on (DM_VK_ONE_LANE=1)" : on ? "on (Qualcomm's driver; DM_VK_ONE_LANE=0: off)" : "off (this driver; DM_VK_ONE_LANE=1: on)",
                                         g_one_nenv ? ", plus DM_VK_ONE_LANE's keys" : "");
    else if (g_one_nenv) VLOG("subgroup_one_lane: %d shader key%s from DM_VK_ONE_LANE", g_one_nenv, g_one_nenv == 1 ? "" : "s");
}
static int one_lane_forced(uint64_t key) {
    const dm_subgroup_one_lane_row_t *prof = DM_T_SUBGROUP_ONE_LANE; static pthread_once_t once = PTHREAD_ONCE_INIT;
    pthread_once(&once, one_lane_env);
    for (int i = 0; i < g_one_nenv; i++) if (g_one_env[i] == key) return 1;
    if (g_one_mode > 0 || (!g_one_mode && V.driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY))
        for (int i = 0; i < DM_N_SUBGROUP_ONE_LANE; i++) if (prof[i] == key) return 1;
    return 0;
}
static void single_lane(uint64_t key, int stage, uint32_t **w, size_t *nb) {
    if (!runs_one_lane(key, stage)) return;   // sg_plan, or the profile's subgroup_one_lane
    int forced = one_lane_forced(key);
    if (forced) VLOG("shader %016llx: subgroup operations as one-invocation subgroups (profile subgroup_one_lane / DM_VK_ONE_LANE)", (unsigned long long)key);
    // A module that addresses whole subgroups (SubgroupId, NumSubgroups: the shuffle-through-memory modules' rows) is wrong as one-invocation subgroups, which leave those
    // built-ins as the device has them: used as built, with a red line (cs_variant keeps one-lane compute shaders off those modules)
    if (one_lane_base() && vka_spv_subgroup_rows(*w, *nb / 4)) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("shader %016llx: subgroup operations not rewritten as one-invocation subgroups: it addresses whole subgroups (SubgroupId / NumSubgroups); used as built", (unsigned long long)key); return; }
    // A task or mesh workgroup uses its subgroup operations across the workgroup (output counts, compaction): one-lane subgroups give it wrong results. The Adreno 840's
    // driver has them in both stages at its fixed 64 (subgroupSupportedStages 0xf0), so this is a device the library was not made for
    if (stage >= DMSH_VK_STAGE_TS) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("%s shader %016llx: its subgroup operations run as one lane (the device's subgroups in this stage do not fit the library): its output is likely wrong", stage == DMSH_VK_STAGE_TS ? "task" : "mesh", (unsigned long long)key); }
    size_t on = 0; int ch = 0; char e[256] = ""; uint32_t *o = vka_spv_subgroup_single(*w, *nb / 4, &on, &ch, e, sizeof e);
    if (!o) { if (e[0]) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("shader %016llx: subgroup operations in a stage without them not rewritten: %s", (unsigned long long)key, e); } return; }
    static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VLOG("shader %016llx: subgroup operations rewritten as one-invocation subgroups (%s)", (unsigned long long)key,
                                                            forced ? "profile subgroup_one_lane / DM_VK_ONE_LANE" : stage == DMSH_VK_STAGE_GS && V.driver_id == VK_DRIVER_ID_MESA_TURNIP ? "Turnip's geometry stage (DM_VK_SUBGROUP_GS)" : V.subgroup_stages & g_stage_bit[stage] ? "the device's subgroup size in this stage is not the library's and cannot be pinned" : "the device has none in this stage");
    free(*w); *w = o; *nb = on * 4;
}
// A geometry shader that may emit nothing for a primitive emits a degenerate one instead (vka_spv_gs_fill: Qualcomm's driver stops the GPU when the binning and rendering
// passes of Adreno's tiled rendering disagree on what such a shader emitted). DM_VK_GS_FILL: 1 on Qualcomm's driver, 0 elsewhere (Turnip untested); 0 / 1 to choose. Logged
// once per shader for the first few
static void gs_fill(uint64_t key, int stage, uint32_t **w, size_t *nb) {
    if (stage != DMSH_VK_STAGE_GS) return;
    if (!VKA_ENV("DM_VK_GS_FILL", V.driver_id == VK_DRIVER_ID_QUALCOMM_PROPRIETARY)) return;
    size_t on = 0; char e[256] = ""; uint32_t *o = vka_spv_gs_fill(*w, *nb / 4, &on, e, sizeof e);
    if (!o) { if (e[0]) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("geometry shader %016llx: not made to emit a primitive when it emits none: %s", (unsigned long long)key, e); } return; }
    static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VLOG("geometry shader %016llx: emits a degenerate primitive where it would emit none (DM_VK_GS_FILL)", (unsigned long long)key);
    free(*w); *w = o; *nb = on * 4;
}
static void hoist_img_size(uint64_t key, uint8_t stage, uint32_t **w, size_t *nb) {
    if (!VKA_ENV("DM_VK_SPV_HOIST_IMG_SIZE", 0)) return;
    if (stage != DMSH_VK_STAGE_CS && stage != DMSH_VK_STAGE_FS) return;
    size_t on = 0; int hoisted = 0; char e[160] = "";
    uint32_t *o = vka_spv_hoist_img_size(*w, *nb / 4, &on, &hoisted, e, sizeof e);
    if (!o) {
        if (e[0]) { static _Atomic int ne; if (atomic_fetch_add(&ne, 1) < 8) VRED("shader %016llx: OpImageQuerySize hoist failed: %s", (unsigned long long)key, e); }
        return;
    }
    static _Atomic int nl;
    if (atomic_fetch_add(&nl, 1) < 16)
        VLOG("shader %016llx: hoisted %d loop-invariant OpImageQuerySize(s) to entry (DM_VK_SPV_HOIST_IMG_SIZE)", (unsigned long long)key, hoisted);
    free(*w); *w = o; *nb = on * 4;
}
static void pq_guard_split(uint64_t key, uint8_t stage, uint32_t **w, size_t *nb) {
    if (!VKA_ENV("DM_VK_SPV_PQ_GUARD_SPLIT", 0)) return;
    if (stage != DMSH_VK_STAGE_CS) return;
    size_t on = 0; int nsplit = 0; char e[160] = "";
    uint32_t *o = vka_spv_pq_guard_split(*w, *nb / 4, &on, &nsplit, e, sizeof e);
    if (!o) {
        if (e[0]) { static _Atomic int ne; if (atomic_fetch_add(&ne, 1) < 8) VRED("shader %016llx: PQ loop-guard split failed: %s", (unsigned long long)key, e); }
        return;
    }
    static _Atomic int nl;
    if (atomic_fetch_add(&nl, 1) < 16)
        VLOG("shader %016llx: split shared loop guard across %d loops (DM_VK_SPV_PQ_GUARD_SPLIT)", (unsigned long long)key, nsplit);
    free(*w); *w = o; *nb = on * 4;
}
static void pq_idle_cap(uint64_t key, uint8_t stage, uint32_t **w, size_t *nb) {
    int cap = VKA_ENV("DM_VK_SPV_PQ_IDLE_CAP", 0);
    if (cap <= 0 || stage != DMSH_VK_STAGE_CS) return;
    if (cap < 16) cap = 16;
    if (cap > 4095) cap = 4095;
    uint32_t sg = vka_shader_sg_pin(DMSH_VK_STAGE_CS);
    if (!sg) sg = V.subgroup_min ? V.subgroup_min : V.subgroup_size;
    if (!sg) return;
    if (sg > 128u) sg = 128u;
    size_t on = 0; int sites = 0; char e[160] = "";
    uint32_t *o = vka_spv_pq_idle_cap(*w, *nb / 4, (uint32_t)cap, sg, &on, &sites, e, sizeof e);
    if (!o) {
        if (e[0]) { static _Atomic int ne; if (atomic_fetch_add(&ne, 1) < 8) VRED("shader %016llx: PQ idle-spin cap failed: %s", (unsigned long long)key, e); }
        return;
    }
    static _Atomic int nl;
    if (atomic_fetch_add(&nl, 1) < 16)
        VLOG("shader %016llx: bounded PQ consecutive idle polls to %d (sg<=%u) across %d work sites (DM_VK_SPV_PQ_IDLE_CAP)", (unsigned long long)key, cap, sg, sites);
    free(*w); *w = o; *nb = on * 4;
}
static int scan_persistent_queue_cs(const uint32_t *w, size_t nw);
int vka_cs_opt_mask(void) {
    static _Atomic int st = -1;
    int v = atomic_load_explicit(&st, memory_order_relaxed);
    if (v < 0) {
        int du = VKA_ENV("DM_VK_SPV_PQ_DONT_UNROLL", 1) != 0;
        int tg = VKA_ENV("DM_VK_SPV_TG_FENCE_NARROW", 0) != 0;
        int ar = VKA_ENV("DM_VK_SPV_PQ_ATOMIC_REL", 0) != 0;
        v = (du ? 1 : 0) | (tg ? 2 : 0) | (ar ? 4 : 0);
        int exp = -1;
        if (atomic_compare_exchange_strong_explicit(&st, &exp, v, memory_order_acq_rel, memory_order_acquire))
            VLOG("DM_VK_SPV_PQ_DONT_UNROLL: %d DM_VK_SPV_TG_FENCE_NARROW: %d DM_VK_SPV_PQ_ATOMIC_REL: %d (cs_cache_mask=%d, restart)",
                 du, tg, ar, v);
        else
            v = exp;
    }
    return v;
}
static void cs_opt_words(const dmsh_vk_entry *e, uint64_t key, uint32_t **w, size_t *nb) {
    if (!e || e->stage != DMSH_VK_STAGE_CS || !w || !*w || *nb < 20) return;
    int cm = vka_cs_opt_mask();
    if (!cm) return;
    if (cm & 2) {
        size_t on = 0; int n = 0; char err[160] = "";
        uint32_t *o = vka_spv_tg_fence_narrow(*w, *nb / 4, &on, &n, err, sizeof err);
        if (o) {
            static _Atomic int nl;
            if (atomic_fetch_add(&nl, 1) < 24)
                VLOG("shader %016llx: narrowed %d Workgroup shared-memory fence call(s) 3400->264 (DM_VK_SPV_TG_FENCE_NARROW)",
                     (unsigned long long)key, n);
            free(*w); *w = o; *nb = on * 4;
        } else if (err[0]) {
            static _Atomic int ne;
            if (atomic_fetch_add(&ne, 1) < 8) VRED("shader %016llx: TG fence narrow failed: %s", (unsigned long long)key, err);
        }
    }
    if (!(cm & 5) || !scan_persistent_queue_cs(*w, *nb / 4)) return;
    if (cm & 4) {
        size_t on = 0; int n = 0; char err[160] = "";
        uint32_t *o = vka_spv_pq_atomic_rel(*w, *nb / 4, &on, &n, err, sizeof err);
        if (o) {
            static _Atomic int nl;
            if (atomic_fetch_add(&nl, 1) < 16)
                VLOG("shader %016llx: narrowed %d dead-result PQ atomic(s) 72->68 Release-only (DM_VK_SPV_PQ_ATOMIC_REL)",
                     (unsigned long long)key, n);
            free(*w); *w = o; *nb = on * 4;
        } else if (err[0]) {
            static _Atomic int ne;
            if (atomic_fetch_add(&ne, 1) < 8) VRED("shader %016llx: PQ atomic release narrow failed: %s", (unsigned long long)key, err);
        }
    }
    if (cm & 1) {
        size_t on = 0; int n = 0; char err[160] = "";
        uint32_t *o = vka_spv_pq_dont_unroll(*w, *nb / 4, &on, &n, err, sizeof err);
        if (o) {
            static _Atomic int nl;
            if (atomic_fetch_add(&nl, 1) < 16)
                VLOG("shader %016llx: marked %d PQ loop(s) DontUnroll (DM_VK_SPV_PQ_DONT_UNROLL)",
                     (unsigned long long)key, n);
            free(*w); *w = o; *nb = on * 4;
        } else if (err[0]) {
            static _Atomic int ne;
            if (atomic_fetch_add(&ne, 1) < 8) VRED("shader %016llx: PQ DontUnroll failed: %s", (unsigned long long)key, err);
        }
    }
}
// The library's words for a module, made ready for this device: subgroups of one lane where the stage has none (single_lane), a geometry shader's empty runs filled (gs_fill)
static void prep_words(const dmsh_vk_entry *e, uint64_t key, uint32_t **w, size_t *nb) {
    if (e->stage == DMSH_VK_STAGE_FS) {   // a pixel shader's arithmetic into FragDepth keeps its rounding (vka_spv_precise_depth); done here, so libraries already on the phone get it too
        size_t count = 0;
        uint32_t *precise = vka_spv_precise_depth(*w, *nb / sizeof **w, &count);
        if (precise) { free(*w); *w = precise; *nb = count * sizeof **w; }
    }
    if (e->flags & DMSH_VK_F_SUBGROUP) single_lane(key, e->stage, w, nb);
    gs_fill(key, e->stage, w, nb);
    hoist_img_size(key, e->stage, w, nb);
    pq_guard_split(key, e->stage, w, nb);
    pq_idle_cap(key, e->stage, w, nb);
}
// Profile nonuniform_texture_arrays (DM_GAME_NONUNIFORM_TEXTURE_ARRAYS): every library module gets NonUniform on its dynamically indexed sampled-image arrays outside
// the texture pool (vka_spv_nonuniform), all stages, on a device with shaderSampledImageArrayNonUniformIndexing (enabled with the rest of f12, vka_dev.c). Fire Emblem
// Fortune's Weave's deferred lighting picks a reflection probe per pixel from a cube array; read as uniform, Adreno takes one cube per 8x8 pixel wave: square blocks
// on the walls. A per-game row, not a default: the decorations cost GPU time (that pass about 5 % more on an Adreno 740 at 59 % render), another game's shaders would
// meet a driver compiler path none of them was tested on, and the cause is the translator never asking for NonUniform, whose change moves every game's shader library.
// DM_VK_NONUNIFORM (restart): 0 off, 1 on for any game (a developer switch: untested beyond the profile's game). Not keyed in the pipeline cache: a driver finds a
// pipeline by its own hash of the SPIR-V it is given. Applied after DM_VK_SPV_OVERRIDE (vka_shlib.c): a replaced module is decorated too (a decorated one is left as it is)
static pthread_once_t g_nu_once = PTHREAD_ONCE_INIT; static int g_nu_on;
static _Atomic uint64_t g_nu_mods, g_nu_sites, g_nu_refused;
static void nu_init(void) {
    const char *q = getenv("DM_VK_NONUNIFORM"); int set = q && *q, want = set ? atoi(q) != 0 : DM_GAME_NONUNIFORM_TEXTURE_ARRAYS;
    g_nu_on = want && V.nu_sampled;
    if (want || set)
        VLOG("profile nonuniform_texture_arrays: %s", !want ? "off (DM_VK_NONUNIFORM=0)" : !V.nu_sampled ? "off: the device lacks shaderSampledImageArrayNonUniformIndexing"
             : set ? "on (DM_VK_NONUNIFORM=1)" : "on (dynamically indexed texture arrays read NonUniform; DM_VK_NONUNIFORM=0: off)");
}
static void nonuniform_arrays(uint64_t key, uint32_t **w, size_t *nb) {
    pthread_once(&g_nu_once, nu_init);
    if (!g_nu_on) return;
    size_t on = 0; vka_nu_count c; char e[200] = "";
    uint32_t *o = vka_spv_nonuniform(*w, *nb / 4, DMSH_VK_SET_POOL, DMSH_VK_POOL_TEX_BINDING, DMSH_VK_POOL_SAMP_BINDING, &on, &c, e, sizeof e);
    if (!o) {
        if (e[0]) { uint64_t n = atomic_fetch_add(&g_nu_refused, 1); if (n < 8) VRED("shader %016llx: texture arrays not made NonUniform (%s): used as built", (unsigned long long)key, e); }
        return;
    }
    free(*w); *w = o; *nb = on * 4;
    uint64_t nm = atomic_fetch_add(&g_nu_mods, 1) + 1, ns = atomic_fetch_add(&g_nu_sites, (uint64_t)c.sites) + (uint64_t)c.sites;
    if (nm <= 4 || !(nm & (nm - 1)))
        VLOG("nonuniform_texture_arrays: %llu modules, %llu texture array reads NonUniform, %llu refused (shader %016llx: %d reads, %d pool reads left as they are)",
             (unsigned long long)nm, (unsigned long long)ns, (unsigned long long)atomic_load(&g_nu_refused), (unsigned long long)key, c.sites, c.pool);
}
static _Atomic uint64_t g_gd_mods, g_gd_fns, g_gd_nc_mods, g_gd_nc_fns;
static void gmem_direct_rewrite(const vka_shlib *L, const dmsh_vk_entry *e, uint32_t **w, size_t *nb) {
    if (!L || !e || !w || !*w || !vka_mem_direct_active()) return;
    const dmsh_vk_bind *b = vka_shlib_binds(L, e);
    uint32_t gm_set = 0, gm_bind = 0; int has_gm = 0;
    for (uint32_t i = 0; i < e->bind_count; i++) {
        if (b[i].kind == DMSH_VK_KIND_GMEM_MAP) { gm_set = b[i].set; gm_bind = b[i].binding; has_gm = 1; break; }
    }
    if (!has_gm) return;
    int nc_mode = vka_gmem_direct_nocache_mode();
    int visbuf_nc = (nc_mode == 2 && vka_ev_visbuf_nc_enabled() &&
                     e->stage == DMSH_VK_STAGE_FS && ev_visbuf_nc_key(e->key));
    int bypass_cached = (nc_mode == 1) ||
                        (nc_mode == 2 && (e->stage == DMSH_VK_STAGE_CS || e->stage == DMSH_VK_STAGE_MS)) ||
                        visbuf_nc;
    size_t on = 0; int nrew = 0, ncached = 0; char err[160] = "";
    uint32_t *o = vka_spv_gmem_direct_ex(*w, *nb / 4, gm_set, gm_bind, DMSH_GMEM_MAP_ENTRIES, bypass_cached, &on, &nrew, &ncached, err, sizeof err);
    if (!o) {
        if (err[0]) { static _Atomic int ne; if (atomic_fetch_add(&ne, 1) < 8) VRED("shader %016llx: DM_VK_GMEM_DIRECT rewrite failed (%s): using classic gmem_map", (unsigned long long)e->key, err); }
        return;
    }
    free(*w); *w = o; *nb = on * 4;
    uint64_t nm = atomic_fetch_add(&g_gd_mods, 1) + 1;
    uint64_t nf = atomic_fetch_add(&g_gd_fns, (uint64_t)nrew) + (uint64_t)nrew;
    if (nm <= 4 || !(nm & (nm - 1)))
        VLOG("DM_VK_GMEM_DIRECT: %llu modules, %llu read helpers rewritten to O(1) entry %u (shader %016llx: %d helper%s)",
             (unsigned long long)nm, (unsigned long long)nf, (unsigned)DMSH_GMEM_MAP_ENTRIES, (unsigned long long)e->key, nrew, nrew == 1 ? "" : "s");
    if (visbuf_nc && ncached > 0) {
        static _Atomic unsigned vn_hits;
        if (atomic_fetch_add_explicit(&vn_hits, 1, memory_order_relaxed) < 24)
            VLOG("EVOLUTION GFX VisBuf NC %016llx: bypassed %d cached helper(s)", (unsigned long long)e->key, ncached);
    }
    if (ncached > 0) {
        uint64_t ncm = atomic_fetch_add(&g_gd_nc_mods, 1) + 1;
        uint64_t ncf = atomic_fetch_add(&g_gd_nc_fns, (uint64_t)ncached) + (uint64_t)ncached;
        if (ncm <= 4 || !(ncm & (ncm - 1)))
            VLOG("DM_VK_GMEM_DIRECT_NOCACHE: mode=%d, %llu modules, %llu cached helpers bypassed (shader %016llx stage=%u)",
                 nc_mode, (unsigned long long)ncm, (unsigned long long)ncf, (unsigned long long)e->key, (unsigned)e->stage);
    }
}
static _Atomic uint64_t g_pac_mods, g_pac_sites, g_mdef_mods, g_mdef_vars, g_svec_mods, g_svec_sites;
static int psb_ptr_chain_enabled(void) {
    static _Atomic int st = -1;
    int v = atomic_load_explicit(&st, memory_order_relaxed);
    if (v < 0) {
        v = VKA_ENV("DM_VK_PSB_PTR_CHAIN", 1) != 0 ? 1 : 0;
        atomic_store_explicit(&st, v, memory_order_relaxed);
        if (!v) VLOG("DM_VK_PSB_PTR_CHAIN=0: OpPtrAccessChain BDA rewrite disabled");
    }
    return v;
}
static int mat_defer_enabled(void) {
    static _Atomic int st = -1;
    int v = atomic_load_explicit(&st, memory_order_relaxed);
    if (v < 0) {
        v = VKA_ENV("DM_VK_MAT_DEFER", 1) != 0 ? 1 : 0;
        atomic_store_explicit(&st, v, memory_order_relaxed);
        if (!v) VLOG("DM_VK_MAT_DEFER=0: deferred read-only PSB material load sinking disabled");
    }
    return v;
}
static void psb_ptr_chain_rewrite(const dmsh_vk_entry *e, uint32_t **w, size_t *nb) {
    if (!w || !*w || !V.int64 || !psb_ptr_chain_enabled()) return;
    size_t on = 0; int ns = 0; char err[160] = "";
    uint32_t *o = vka_spv_psb_ptr_chain(*w, *nb / 4, &on, &ns, err, sizeof err);
    if (!o) {
        if (err[0]) { static _Atomic int ne; if (atomic_fetch_add(&ne, 1) < 8) VRED("shader %016llx: DM_VK_PSB_PTR_CHAIN failed (%s): keeping raw BDA arithmetic", e ? (unsigned long long)e->key : 0ull, err); }
        return;
    }
    free(*w); *w = o; *nb = on * 4;
    uint64_t nm = atomic_fetch_add(&g_pac_mods, 1) + 1;
    uint64_t tot = atomic_fetch_add(&g_pac_sites, (uint64_t)ns) + (uint64_t)ns;
    if (nm <= 4 || !(nm & (nm - 1)))
        VLOG("DM_VK_PSB_PTR_CHAIN: %llu modules, %llu PSB offset sites rewritten to OpPtrAccessChain (shader %016llx: %d sites; DM_VK_PSB_PTR_CHAIN=0 off)",
             (unsigned long long)nm, (unsigned long long)tot, e ? (unsigned long long)e->key : 0ull, ns);
}
static void mat_defer_rewrite(const dmsh_vk_entry *e, uint32_t **w, size_t *nb) {
    if (!w || !*w || !V.int64 || !psb_ptr_chain_enabled() || !mat_defer_enabled()) return;
    size_t on = 0; int nd = 0; char err[160] = "";
    uint32_t *o = vka_spv_mat_defer(*w, *nb / 4, &on, &nd, err, sizeof err);
    if (!o) {
        if (err[0]) { static _Atomic int ne; if (atomic_fetch_add(&ne, 1) < 8) VRED("shader %016llx: DM_VK_MAT_DEFER failed (%s): keeping eager material loads", e ? (unsigned long long)e->key : 0ull, err); }
        return;
    }
    free(*w); *w = o; *nb = on * 4;
    uint64_t nm = atomic_fetch_add(&g_mdef_mods, 1) + 1;
    uint64_t tot = atomic_fetch_add(&g_mdef_vars, (uint64_t)nd) + (uint64_t)nd;
    if (nm <= 4 || !(nm & (nm - 1)))
        VLOG("DM_VK_MAT_DEFER: %llu modules, %llu read-only PSB material loads deferred to consumer blocks (shader %016llx: %d fields; DM_VK_MAT_DEFER=0 off)",
             (unsigned long long)nm, (unsigned long long)tot, e ? (unsigned long long)e->key : 0ull, nd);
}
int vka_sbuf_vec_gen_mode(void) {
    static _Atomic int st = -1;
    int v = atomic_load_explicit(&st, memory_order_relaxed);
    if (v < 0) {
        const char *e = getenv("DM_VK_SBUF_VEC_GEN");
        v = (e && *e) ? atoi(e) : 3;
        if (v < 0 || v > 3) v = 3;
        int exp = -1;
        if (atomic_compare_exchange_strong_explicit(&st, &exp, v, memory_order_acq_rel, memory_order_acquire))
            VLOG("DM_VK_SBUF_VEC_GEN: %d (0=off 1=VS>=4 2=VS>=4+FS>=128 3=+MEMU_MS>=4, general SBUF_UBO 4x vectorization, restart)", v);
        else
            v = exp;
    }
    return v;
}
static void sbuf_vec_gen_rewrite(const dmsh_vk_entry *e, uint32_t **w, size_t *nb) {
    if (!w || !*w || !e) return;
    int mode = vka_sbuf_vec_gen_mode();
    if (mode <= 0) return;
    int min_sites = 0;
    if (e->stage == DMSH_VK_STAGE_VS) min_sites = 4;
    else if (mode >= 2 && e->stage == DMSH_VK_STAGE_FS) min_sites = 128;
    else return;
    size_t on = 0; int ns = 0; char err[160] = "";
    uint32_t *o = vka_spv_sbuf_vec(*w, *nb / 4, min_sites, &on, &ns, err, sizeof err);
    if (!o) {
        if (err[0]) { static _Atomic int ne; if (atomic_fetch_add(&ne, 1) < 8) VRED("shader %016llx: DM_VK_SBUF_VEC_GEN failed (%s): keeping scalar indices", (unsigned long long)e->key, err); }
        return;
    }
    free(*w); *w = o; *nb = on * 4;
    uint64_t nm = atomic_fetch_add(&g_svec_mods, 1) + 1;
    uint64_t tot = atomic_fetch_add(&g_svec_sites, (uint64_t)ns) + (uint64_t)ns;
    if (nm <= 6 || !(nm & (nm - 1)))
        VLOG("DM_VK_SBUF_VEC_GEN: %llu modules, %llu SBUF_UBO sites vectorized (shader %016llx stage=%u: %d sites; DM_VK_SBUF_VEC_GEN=0 off)",
             (unsigned long long)nm, (unsigned long long)tot, (unsigned long long)e->key, (unsigned)e->stage, ns);
}
// Latch DM_VK_COVERAGE_QUAD_X once per session at startup (restart required; default 0) so
// live DM_CTL changes can never mix original and rewritten e585afe0 modules/PSOs in one run.
static _Atomic int g_covx_mode = -1;
static int vka_coverage_quad_x_enabled(void) {
    int v = atomic_load_explicit(&g_covx_mode, memory_order_acquire);
    if (v < 0) {
        const char *e = getenv("DM_VK_COVERAGE_QUAD_X");
        int init = (e && *e) ? (atoi(e) != 0) : 0;
        int exp = -1;
        if (atomic_compare_exchange_strong_explicit(&g_covx_mode, &exp, init, memory_order_acq_rel, memory_order_acquire))
            v = init;
        else
            v = exp;
    }
    return v;
}
// Published with the rest of the device state before any prewarm or replay.
static int g_astra, g_astra_txd, g_astra_txd_all, g_astra_fields, g_astra_quad_lod;
static int g_gmem_direct_nocache;
int vka_gmem_direct_nocache_mode(void) { return g_gmem_direct_nocache; }
static int g_astra_skin, g_astra_fs_index;
static int g_ev_material, g_ev_vertex, g_ev_stream, g_ev_reuse, g_ev_words, g_ev_leader;
static int g_ev_leader_sel, g_ev_wave, g_ev_ldspack;
static int g_ev_matchall, g_ev_wgfence, g_ev_csburst, g_ev_shflopt, g_ev_warp, g_ev_stride;
static int g_ev_stride_ext, g_ev_shflnat, g_ev_wgfext, g_ev_raster_span;
static int g_ev_sbufvec, g_ev_visbuf_nc, g_ev_visbuf_fskip;
int vka_ev_cs_bind, vka_ev_cs_bank;
static int g_ev_tile, g_ev_export;
int vka_ev_tile_enabled(void) { return g_ev_tile; }
int vka_ev_export_enabled(void) { return g_ev_export; }
int vka_ev_mesh_output(uint64_t key, const uint32_t *module, size_t words,
                       uint32_t **result, size_t *out_words) {
    return ev_mesh_output(g_ev_tile, g_ev_export, key, module, words, result, out_words);
}
int vka_ev_leader_enabled(void) { return g_ev_leader; }
int vka_ev_leader_sel_enabled(void) { return g_ev_leader_sel; }
int vka_ev_wave_enabled(void) { return g_ev_wave; }
int vka_ev_ldspack_enabled(void) { return g_ev_ldspack; }
int vka_ev_matchall_enabled(void) { return g_ev_matchall; }
int vka_ev_wgfence_enabled(void) { return g_ev_wgfence; }
int vka_ev_csburst_enabled(void) { return g_ev_csburst; }
int vka_ev_stride_enabled(void) { return g_ev_stride; }
int vka_ev_stride_ext_enabled(void) { return g_ev_stride_ext; }
int vka_ev_shflnat_enabled(void) { return g_ev_shflnat; }
int vka_ev_wgfext_enabled(void) { return g_ev_wgfext; }
int vka_ev_raster_span_enabled(void) { return g_ev_raster_span; }
int vka_ev_warp_enabled(void) { return g_ev_warp; }
int vka_ev_shflopt_enabled(void) { return g_ev_shflopt; }
int vka_ev_sbufvec_enabled(void) { return g_ev_sbufvec; }
int vka_ev_visbuf_nc_enabled(void) { return g_ev_visbuf_nc; }
int vka_ev_visbuf_fskip_enabled(void) { return g_ev_visbuf_fskip; }
int vka_ev_words_enabled(void) { return g_ev_words; }
int vka_ev_reuse_enabled(void) { return g_ev_reuse; }
int vka_ev_stream_enabled(void) { return g_ev_stream; }
int vka_ev_vertex_enabled(void) { return g_ev_vertex; }
int vka_ev_material_enabled(void) { return g_ev_material; }
int vka_astra_fs_index_enabled(void) { return g_astra_fs_index; }
int vka_astra_skin_enabled(void) { return g_astra_skin; }
static int g_astra_material, g_astra_mesh, g_astra_reserve;
int vka_astra_mesh_enabled(void) { return g_astra_mesh; }
int vka_astra_reserve_enabled(void) { return g_astra_reserve; }
int vka_astra_material_enabled(void) { return g_astra_material; }
int vka_astra_quad_lod_enabled(void) { return g_astra_quad_lod; }
int vka_astra_fields_enabled(void) { return g_astra_fields; }
int vka_astra_txd_enabled(void) { return g_astra_txd; }
int vka_astra_txd_all_enabled(void) { return g_astra_txd_all; }
int vka_astra_enabled(void) { return g_astra; }
void vka_shader_session_init(void) {
    const char *opt = getenv("DM_VK_ASTRA_VS");
    g_astra = (!opt || !strcmp(opt, "1")) && V.driver_id == VK_DRIVER_ID_MESA_TURNIP &&
              (V.props.deviceID & 0xffffff00u) == 0x44050000u &&
              V.subgroup_size == 64 && V.subgroup_min == 64 && V.subgroup_max == 64;
    VLOG("DM_VK_ASTRA_VS: %d (verified vertex consensus, restart)", g_astra);
    const char *skin = getenv("DM_VK_ASTRA_SKIN");
    g_astra_skin = g_astra && (V.subgroup_stages & VK_SHADER_STAGE_VERTEX_BIT) &&
                   (!skin || !strcmp(skin, "1"));
    VLOG("DM_VK_ASTRA_SKIN: %d (verified skeletal vertex paths, restart)", g_astra_skin);
    const char *index_opt = getenv("DM_VK_ASTRA_FS_INDEX");
    const char *driver = vka_driver_tag();
    const int prg_turnip_tag = driver && (
        !strncmp(driver, "PRG_Turnip", 10) ||
        !strcmp(driver, "Anka_Turnip_1.0.1-a830-bindless-vbo-cand99-ram"));
    const int cand99 =
        V.driver_id == VK_DRIVER_ID_MESA_TURNIP && V.props.driverVersion == 0x6863063u &&
        (V.props.deviceID & 0xffffff00u) == 0x44050000u && prg_turnip_tag &&
        V.subgroup_size == 64 && V.subgroup_min == 64 && V.subgroup_max == 64 &&
        V.int64;
    g_astra_fs_index = cand99 && (!index_opt || !strcmp(index_opt, "1")) &&
                       (V.subgroup_stages & VK_SHADER_STAGE_FRAGMENT_BIT);
    VLOG("DM_VK_ASTRA_FS_INDEX: %d (CAND99 fragment descriptor indices, restart)", g_astra_fs_index);
    const char *txd = getenv("DM_VK_ASTRA_TXD");
    g_astra_txd = (!txd || !strcmp(txd, "1")) && V.driver_id == VK_DRIVER_ID_MESA_TURNIP &&
                  (V.props.deviceID & 0xffffff00u) == 0x44050000u;
    VLOG("DM_VK_ASTRA_TXD: %d (coverage gradients, restart)", g_astra_txd);
    const char *txd_all = getenv("DM_VK_ASTRA_TXD_ALL");
    g_astra_txd_all = (!txd_all || !strcmp(txd_all, "1")) && V.driver_id == VK_DRIVER_ID_MESA_TURNIP &&
                      (V.props.deviceID & 0xffffff00u) == 0x44050000u;
    VLOG("DM_VK_ASTRA_TXD_ALL: %d (general TXD Grad axes, restart)", g_astra_txd_all);
    const char *fields = getenv("DM_VK_ASTRA_FIELDS");
    g_astra_fields = (!fields || !strcmp(fields, "1")) && V.int64 &&
                     V.driver_id == VK_DRIVER_ID_MESA_TURNIP &&
                     (V.props.deviceID & 0xffffff00u) == 0x44050000u;
    VLOG("DM_VK_ASTRA_FIELDS: %d (verified fragment material reads, restart)", g_astra_fields);
    const char *mesh = getenv("DM_VK_ASTRA_MESH");
    const char *reserve = getenv("DM_VK_ASTRA_RESERVE");
    int a830 = V.driver_id == VK_DRIVER_ID_MESA_TURNIP && (V.props.deviceID & 0xffffff00u) == 0x44050000u;
    g_astra_mesh = a830 && (mesh && !strcmp(mesh,"1")) && !VKA_ENV("DM_VK_MEMU_WAVE64", 0);
    g_astra_reserve = a830 && (reserve && !strcmp(reserve,"1"));
    VLOG("DM_VK_ASTRA_MESH: %d RESERVE: %d PEAK: %d (MEMU, restart)", g_astra_mesh, g_astra_reserve,
         VKA_ENV("DM_VK_ASTRA_MEMU_PEAK", 0));
    const char *mat = getenv("DM_VK_ASTRA_MATERIAL");
    g_astra_material = g_astra_fields && (!mat || !strcmp(mat,"1"));
    VLOG("DM_VK_ASTRA_MATERIAL: %d (verified FIELDS guards, restart)",g_astra_material);
    const char *ev_mat = getenv("DM_VK_ASTRA_MATERIAL_MERGE");
    g_ev_material = g_astra_material && g_astra_fs_index && (!ev_mat || !strcmp(ev_mat, "1"));
    VLOG("DM_VK_ASTRA_MATERIAL_MERGE: %d (EVOLUTION, CAND99 fragment paths, restart)", g_ev_material);
    const char *ev_vs = getenv("DM_VK_ASTRA_VERTEX_PAIR");
    g_ev_vertex = cand99 && g_astra && (V.subgroup_stages & VK_SHADER_STAGE_VERTEX_BIT) &&
                  (!ev_vs || !strcmp(ev_vs, "1"));
    VLOG("DM_VK_ASTRA_VERTEX_PAIR: %d (EVOLUTION, CAND99 vertex paths, restart)", g_ev_vertex);
    const char *ev_mt = getenv("DM_VK_ASTRA_MATERIAL_STREAM");
    g_ev_stream = cand99 && g_astra_fields && (V.subgroup_stages & VK_SHADER_STAGE_FRAGMENT_BIT) &&
                  (!ev_mt || !strcmp(ev_mt, "1"));
    VLOG("DM_VK_ASTRA_MATERIAL_STREAM: %d (EVOLUTION, CAND99 large materials, restart)", g_ev_stream);
    const char *ev_fr = getenv("DM_VK_ASTRA_FIELD_REUSE");
    g_ev_reuse = cand99 && g_astra_fields && (V.subgroup_stages & VK_SHADER_STAGE_FRAGMENT_BIT) &&
                 (!ev_fr || !strcmp(ev_fr, "1"));
    VLOG("DM_VK_ASTRA_FIELD_REUSE: %d (EVOLUTION, CAND99 repeated fields, restart)", g_ev_reuse);
    const char *cw = getenv("DM_VK_ASTRA_COMPUTE_WORDS");
    const char *override = getenv("DM_VK_SPV_OVERRIDE");
    g_ev_words = cand99 && (!cw || !strcmp(cw, "1")) && (!override || !*override) &&
                 !VKA_ENV("DM_VK_ROBUST_BUF", 0) && V.null_desc &&
                 V.ub_align && V.sb_align && !(V.ub_align % V.sb_align) &&
                 V.ub_range == 65536 && V.sb_range >= V.ub_range &&
                 V.props.limits.maxPerStageDescriptorStorageBuffers >= 16 &&
                 V.props.limits.maxDescriptorSetStorageBuffers >= 16;
    VLOG("DM_VK_ASTRA_COMPUTE_WORDS: %d (EVOLUTION, CAND99 scalar constants, restart)", g_ev_words);
    const char *pl = getenv("DM_VK_ASTRA_QUEUE_LEADER");
    const int compute_match = cand99 && (!override || !*override) &&
                  ev_leader_target(V.props.pipelineCacheUUID, V.props.deviceID) &&
                  (V.subgroup_stages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                  V.push_desc && V.max_push >= 18 && !V.db_on && !VKA_ENV("DM_VK_ROBUST_BUF", 0);
    // The quick 8c48 mode existed before the rewrite, and 2514 got slightly
    // slower in the paired holds. Keep the general experiment opt-in, while
    // EVOLUTION X enables Queue Leader selectively for 8c48c7ffd257c63d only.
    g_ev_leader = compute_match && pl && !strcmp(pl, "1");
    VLOG("DM_VK_ASTRA_QUEUE_LEADER: %d (EVOLUTION, CAND99 elected queue lane, restart)", g_ev_leader);
    const char *cb_opt = getenv("DM_VK_ASTRA_CS_BIND");
    const char *bank_opt = getenv("DM_VK_ASTRA_CS_BANK");
    vka_ev_cs_bind = compute_match && (!cb_opt || !strcmp(cb_opt, "1"));
    vka_ev_cs_bank = compute_match && (!bank_opt || !strcmp(bank_opt, "1"));
    VLOG("DM_VK_ASTRA_CS_BIND: %d (EVOLUTION X+ identical compute pipelines, restart)", vka_ev_cs_bind);
    VLOG("DM_VK_ASTRA_CS_BANK: %d (EVOLUTION X+ read-only compute banks, restart)", vka_ev_cs_bank);
    const char *pls = getenv("DM_VK_ASTRA_QUEUE_LEADER_SEL");
    g_ev_leader_sel = compute_match && (!pls || !strcmp(pls, "1"));
    VLOG("DM_VK_ASTRA_QUEUE_LEADER_SEL: %d (EVOLUTION X, CAND99 selective 8c48c7ff queue lane, restart)", g_ev_leader_sel);
    const char *wn = getenv("DM_VK_ASTRA_WAVE_NATIVE");
    const uint32_t wave_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
                              VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_CLUSTERED_BIT;
    g_ev_wave = compute_match &&
                V.subgroup_size == 64 && V.subgroup_min == 64 && V.subgroup_max == 64 &&
                (V.subgroup_ops & wave_ops) == wave_ops &&
                (!wn || !strcmp(wn, "1"));
    VLOG("DM_VK_ASTRA_WAVE_NATIVE: %d (EVOLUTION X, CAND99 native compute wave ops, restart)", g_ev_wave);
    const char *lp = getenv("DM_VK_ASTRA_LDS_PACK");
    g_ev_ldspack = compute_match && V.props.limits.maxComputeSharedMemorySize >= 16384 &&
                   (!lp || !strcmp(lp, "1"));
    VLOG("DM_VK_ASTRA_LDS_PACK: %d (EVOLUTION X, CAND99 16 KiB LDS packing, restart)", g_ev_ldspack);
    const char *ma = getenv("DM_VK_ASTRA_MATCH_ALL");
    const uint32_t ma_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
                            VK_SUBGROUP_FEATURE_BALLOT_BIT;
    g_ev_matchall = compute_match &&
                    V.subgroup_size == 64 && V.subgroup_min == 64 && V.subgroup_max == 64 &&
                    (V.subgroup_ops & ma_ops) == ma_ops &&
                    (!ma || !strcmp(ma, "1"));
    VLOG("DM_VK_ASTRA_MATCH_ALL: %d (EVOLUTION COMPUTE, CAND99 native half-warp MATCH.ALL, restart)", g_ev_matchall);
    const char *wf = getenv("DM_VK_ASTRA_WG_FENCE");
    g_ev_wgfence = compute_match && (!wf || !strcmp(wf, "1"));
    VLOG("DM_VK_ASTRA_WG_FENCE: %d (EVOLUTION COMPUTE, CAND99 CFG-proven workgroup fences, restart)", g_ev_wgfence);
    const char *cb_burst = getenv("DM_VK_ASTRA_CS_BURST");
    g_ev_csburst = compute_match && (!cb_burst || !strcmp(cb_burst, "1"));
    VLOG("DM_VK_ASTRA_CS_BURST: %d (EVOLUTION COMPUTE, CAND99 interior 4x depth burst, restart)", g_ev_csburst);
    const char *stride = getenv("DM_VK_ASTRA_STRIDE");
    g_ev_stride = compute_match && (!stride || !strcmp(stride, "1"));
    VLOG("DM_VK_ASTRA_STRIDE: %d (EVOLUTION STRIDE, guarded compute header, restart)", g_ev_stride);
    const char *stride_ext = getenv("DM_VK_ASTRA_STRIDE_EXT");
    g_ev_stride_ext = compute_match && (!stride_ext || !strcmp(stride_ext, "1"));
    VLOG("DM_VK_ASTRA_STRIDE_EXT: %d (EVOLUTION TURBO, guarded 9afa34b0 header count reuse, restart)", g_ev_stride_ext);
    const char *shfl_nat = getenv("DM_VK_ASTRA_SHFL_NAT");
    const uint32_t sn_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
                            VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                            VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
    g_ev_shflnat = compute_match &&
                   V.subgroup_size == 64 && V.subgroup_min == 64 && V.subgroup_max == 64 &&
                   (V.subgroup_ops & sn_ops) == sn_ops &&
                   (!shfl_nat || !strcmp(shfl_nat, "1"));
    VLOG("DM_VK_ASTRA_SHFL_NAT: %d (EVOLUTION TURBO, native Wave64 subgroup shuffles on 16 CS, restart)", g_ev_shflnat);
    const char *wgf_ext = getenv("DM_VK_ASTRA_WGF_EXT");
    g_ev_wgfext = compute_match && (!wgf_ext || !strcmp(wgf_ext, "1"));
    VLOG("DM_VK_ASTRA_WGF_EXT: %d (EVOLUTION TURBO, CFG-proven workgroup fences on 4 CS, restart)", g_ev_wgfext);
    const char *rspan = getenv("DM_VK_ASTRA_RASTER_SPAN");
    g_ev_raster_span = compute_match && (!rspan || !strcmp(rspan, "1"));
    VLOG("DM_VK_ASTRA_RASTER_SPAN: %d (ASTRA RASTER_SPAN, exact row early-exit on 3 soft-raster CS, restart)", g_ev_raster_span);
    const char *warp = getenv("DM_VK_ASTRA_WARP");
    g_ev_warp = compute_match && (!warp || !strcmp(warp, "1"));
    VLOG("DM_VK_ASTRA_WARP: %d (EVOLUTION WARP, grouped stores, restart)", g_ev_warp);
    const char *so = getenv("DM_VK_ASTRA_SHFL_OPT");
    const uint32_t so_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
                            VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    g_ev_shflopt = compute_match &&
                   V.subgroup_size == 64 && V.subgroup_min == 64 && V.subgroup_max == 64 &&
                   (V.subgroup_ops & so_ops) == so_ops &&
                   V.props.limits.maxComputeSharedMemorySize >= 16384 &&
                   (!so || !strcmp(so, "1"));
    VLOG("DM_VK_ASTRA_SHFL_OPT: %d (EVOLUTION COMPUTE, CAND99 SHUFFLE_LDS vec4/native opt, restart)", g_ev_shflopt);
    const char *sv = getenv("DM_VK_ASTRA_SBUF_VEC");
    const int gfx_match = cand99 && (!override || !*override) &&
                          ev_leader_target(V.props.pipelineCacheUUID, V.props.deviceID) &&
                          !VKA_ENV("DM_VK_ROBUST_BUF", 0);
    g_ev_sbufvec = gfx_match && (!sv || !strcmp(sv, "1"));
    VLOG("DM_VK_ASTRA_SBUF_VEC: %d (EVOLUTION GFX, CAND99 SBUF_UBO index fold + DontUnroll, restart)", g_ev_sbufvec);
    const char *vnc = getenv("DM_VK_ASTRA_VISBUF_NC");
    g_ev_visbuf_nc = gfx_match && (!vnc || !strcmp(vnc, "1"));
    VLOG("DM_VK_ASTRA_VISBUF_NC: %d (EVOLUTION GFX, CAND99 selective VisBufMat GMEM nocache, restart)", g_ev_visbuf_nc);
    const char *vfk = getenv("DM_VK_ASTRA_VISBUF_FSKIP");
    g_ev_visbuf_fskip = gfx_match &&
                        (V.subgroup_stages & VK_SHADER_STAGE_FRAGMENT_BIT) &&
                        V.subgroup_size == 64 && V.subgroup_min == 64 && V.subgroup_max == 64 &&
                        (V.subgroup_ops & ma_ops) == ma_ops &&
                        (!vfk || !strcmp(vfk, "1"));
    VLOG("DM_VK_ASTRA_VISBUF_FSKIP: %d (EVOLUTION GFX, CAND99 VisBufMat bounded fast-skip v2, restart)", g_ev_visbuf_fskip);
    const char *vt = getenv("DM_VK_ASTRA_MESH_TILE");
    const char *mx = getenv("DM_VK_ASTRA_MESH_EXPORT");
    const int mesh_match = compute_match && VKA_ENV("DM_VK_MEMU_CS_VEC4", 0) &&
                           !VKA_ENV("DM_VK_MEMU_WAVE64", 0);
    g_ev_tile = mesh_match && (!vt || !strcmp(vt, "1"));
    g_ev_export = mesh_match && (!mx || !strcmp(mx, "1"));
    VLOG("DM_VK_ASTRA_MESH_TILE: %d (EVOLUTION, CAND99 visibility scratch, restart)", g_ev_tile);
    VLOG("DM_VK_ASTRA_MESH_EXPORT: %d (EVOLUTION, CAND99 owned vertices, restart)", g_ev_export);
    const char *qlod = getenv("DM_VK_ASTRA_QUAD_LOD");
    g_astra_quad_lod = (!qlod || !strcmp(qlod, "1")) && V.int64 &&
                       V.driver_id == VK_DRIVER_ID_MESA_TURNIP &&
                       (V.props.deviceID & 0xffffff00u) == 0x44050000u;
    VLOG("DM_VK_ASTRA_QUAD_LOD: %d (verified implicit samples, restart)", g_astra_quad_lod);
    const char *gdnc = getenv("DM_VK_GMEM_DIRECT_NOCACHE");
    g_gmem_direct_nocache = !gdnc ? (a830 ? 2 : 0) : !strcmp(gdnc, "2") ? 2 : !strcmp(gdnc, "1") ? 1 : 0;
    VLOG("DM_VK_GMEM_DIRECT_NOCACHE: %d (0=off 1=all 2=cs+ms, restart) DM_VK_MEMU_CS_VEC4=%d",
         g_gmem_direct_nocache, VKA_ENV("DM_VK_MEMU_CS_VEC4", 0) != 0);
    (void)vka_coverage_quad_x_enabled();
    (void)vka_sbuf_vec_gen_mode();
    (void)vka_cs_opt_mask();
}

// A library module's words. With the mesh draws drawn through compute (V.memu, vka_memu.c), a pixel shader of per-primitive inputs is only ever drawn behind the generated
// vertex shader: every module of it is made from its words with those inputs flat (vka_memu_fs_flat), so the variants and retypes made from them are too
static uint32_t *lib_words_ex(const vka_shlib *L, const dmsh_vk_entry *e, const dmsh_vk_module *m, size_t *nb, char *err, size_t errn, int *txd_fixed_out) {
    if (txd_fixed_out) *txd_fixed_out = 0;
    uint32_t *w = vka_shlib_spirv(L, m, nb, err, errn);
    if (w && e && e->stage == DMSH_VK_STAGE_CS && !runs_one_lane(e->key, e->stage)) {
        const uint32_t cs_pin = vka_shader_sg_pin(DMSH_VK_STAGE_CS);
        if (g_ev_wave && m->variant == DMSH_VK_MOD_SHUFFLE_LDS &&
            (e->flags & DMSH_VK_F_SUBGROUP) && L && L->h && L->h->subgroup_size == 64 &&
            (!cs_pin || cs_pin == 64) &&
            ((e->local[0] == 8 && e->local[1] == 8 && e->local[2] == 1) ||
             (e->local[0] == 32 && e->local[1] == 1 && e->local[2] == 1))) {
            size_t in_words = *nb / 4;
            if (ev_wave_native(e->key, &w, nb)) {
                static _Atomic unsigned wn_hits;
                if (atomic_fetch_add_explicit(&wn_hits, 1, memory_order_relaxed) < 12)
                    VLOG("EVOLUTION X Wave Native %016llx: %zu -> %zu words", (unsigned long long)e->key, in_words, *nb / 4);
            }
        }
        if (g_ev_ldspack && m->variant == DMSH_VK_MOD_BASE &&
            e->local[0] == 256 && e->local[1] == 1 && e->local[2] == 1) {
            size_t in_words = *nb / 4;
            if (ev_lds_pack(e->key, &w, nb)) {
                static _Atomic unsigned lp_hits;
                if (atomic_fetch_add_explicit(&lp_hits, 1, memory_order_relaxed) < 8)
                    VLOG("EVOLUTION X LDS Pack %016llx: %zu -> %zu words", (unsigned long long)e->key, in_words, *nb / 4);
            }
        }
        if (g_ev_matchall && (m->variant == DMSH_VK_MOD_BASE || m->variant == DMSH_VK_MOD_SHUFFLE_LDS) &&
            (e->flags & DMSH_VK_F_SUBGROUP) && L && L->h && L->h->subgroup_size == 64 &&
            (!cs_pin || cs_pin == 64)) {
            size_t in_words = *nb / 4;
            if (ev_match_all(e->key, &w, nb)) {
                static _Atomic unsigned ma_hits;
                if (atomic_fetch_add_explicit(&ma_hits, 1, memory_order_relaxed) < 24)
                    VLOG("EVOLUTION COMPUTE MATCH.ALL %016llx: %zu -> %zu words", (unsigned long long)e->key, in_words, *nb / 4);
            }
        }
        if (g_ev_shflopt && m->variant == DMSH_VK_MOD_SHUFFLE_LDS &&
            (e->flags & DMSH_VK_F_SUBGROUP) && L && L->h && L->h->subgroup_size == 64 &&
            (!cs_pin || cs_pin == 64)) {
            size_t in_words = *nb / 4;
            if (ev_shfl_opt(e->key, &w, nb)) {
                static _Atomic unsigned so_hits;
                if (atomic_fetch_add_explicit(&so_hits, 1, memory_order_relaxed) < 16)
                    VLOG("EVOLUTION COMPUTE SHFL Opt %016llx: %zu -> %zu words", (unsigned long long)e->key, in_words, *nb / 4);
            }
        }
        if (g_ev_wgfence && (m->variant == DMSH_VK_MOD_BASE || m->variant == DMSH_VK_MOD_SHUFFLE_LDS)) {
            size_t in_words = *nb / 4;
            if (ev_wg_fence(e->key, &w, nb)) {
                static _Atomic unsigned wf_hits;
                if (atomic_fetch_add_explicit(&wf_hits, 1, memory_order_relaxed) < 24)
                    VLOG("EVOLUTION COMPUTE WG Fence %016llx: %zu -> %zu words", (unsigned long long)e->key, in_words, *nb / 4);
            }
        }
        if (g_ev_shflnat && m->variant == DMSH_VK_MOD_BASE &&
            (e->flags & DMSH_VK_F_SUBGROUP) && L && !L->differs &&
            L->h && L->h->subgroup_size == 64 && (!cs_pin || cs_pin == 64)) {
            size_t in_words = *nb / 4;
            if (ev_shfl_nat(e->key, &w, nb)) {
                static _Atomic unsigned sn_hits;
                if (atomic_fetch_add_explicit(&sn_hits, 1, memory_order_relaxed) < 24)
                    VLOG("EVOLUTION TURBO SHFL Nat %016llx: %zu -> %zu words", (unsigned long long)e->key, in_words, *nb / 4);
            }
        }
        if (g_ev_wgfext && (m->variant == DMSH_VK_MOD_BASE || m->variant == DMSH_VK_MOD_SHUFFLE_LDS) &&
            L && !L->differs) {
            size_t in_words = *nb / 4;
            if (ev_wgf_ext(e->key, &w, nb)) {
                static _Atomic unsigned we_hits;
                if (atomic_fetch_add_explicit(&we_hits, 1, memory_order_relaxed) < 16)
                    VLOG("EVOLUTION TURBO WG Fence Ext %016llx: %zu -> %zu words", (unsigned long long)e->key, in_words, *nb / 4);
            }
        }
        if (g_ev_raster_span && m->variant == DMSH_VK_MOD_BASE && L && !L->differs) {
            size_t in_words = *nb / 4;
            if (ev_raster_span(e->key, &w, nb)) {
                static _Atomic unsigned sr_hits;
                if (atomic_fetch_add_explicit(&sr_hits, 1, memory_order_relaxed) < 8)
                    VLOG("ASTRA RASTER_SPAN %016llx: %zu -> %zu words", (unsigned long long)e->key, in_words, *nb / 4);
            }
        }
        // Disjoint from COMPUTE Pass-2. Each edit requires both hashes.
        if (g_ev_warp && L && !L->differs && e->key == UINT64_C(0x9d5de89b049f5915) &&
            e->local[0] == 128 && e->local[1] == 1 && e->local[2] == 1 &&
            m->variant == DMSH_VK_MOD_BASE &&
            ev_warp(e->key, &w, nb)) {
            static _Atomic unsigned hits;
            if (atomic_fetch_add_explicit(&hits, 1, memory_order_relaxed) < 12)
                VLOG("EVOLUTION WARP %016llx: 3 verified groups of scalar stores (%zu words)", (unsigned long long)e->key, *nb / 4);
        }
        if (g_ev_csburst && m->variant == DMSH_VK_MOD_BASE) {
            size_t in_words = *nb / 4;
            if (ev_cs_burst(e->key, &w, nb)) {
                static _Atomic unsigned cb_hits;
                if (atomic_fetch_add_explicit(&cb_hits, 1, memory_order_relaxed) < 12)
                    VLOG("EVOLUTION COMPUTE CS Burst %016llx: %zu -> %zu words", (unsigned long long)e->key, in_words, *nb / 4);
            }
        }
    }
    if (w && g_astra && e && e->stage == DMSH_VK_STAGE_VS && m->variant == DMSH_VK_MOD_BASE &&
        !runs_one_lane(e->key, e->stage)) {
        int n = astra_specialize(e->key, w, *nb);
        if (n) {
            static _Atomic unsigned logged;
            if (atomic_fetch_add_explicit(&logged, 1, memory_order_relaxed) < 16)
                VLOG("ASTRA VS %016llx: %d redundant votes removed", (unsigned long long)e->key, n);
        }
        if (!n && g_astra_skin) {
            int sites = astra_skin_specialize(e->key, w, *nb);
            if (sites) {
                static _Atomic unsigned hits;
                if (atomic_fetch_add_explicit(&hits, 1, memory_order_relaxed) < 20)
                    VLOG("ASTRA SKIN %016llx: %d matrix paths folded", (unsigned long long)e->key, sites);
            }
        }
    }
    /* Leave the packed shader intact. Apply the verified coefficient-only rewrite
     * before the existing PAC, MAT_DEFER, and PFB paths see the module. */
    if (w && e && e->key == UINT64_C(0xe585afe0f1015ab3) &&
        e->stage == DMSH_VK_STAGE_FS && m->variant == DMSH_VK_MOD_BASE &&
        V.driver_id == VK_DRIVER_ID_MESA_TURNIP && (V.props.deviceID & 0xffffff00u) == 0x44050000u &&
        vka_coverage_quad_x_enabled()) {
        size_t out_bytes = 0;
        uint32_t *out = vka_coverage_quad_x(w, *nb, &out_bytes);
        if (out) {
            free(w); w = out; *nb = out_bytes;
            static _Atomic int logged;
            if (!atomic_exchange(&logged, 1))
                VLOG("DM_VK_COVERAGE_QUAD_X: exact X coefficients enabled for fragment e585afe0f1015ab3");
        }
    }
    if (g_astra_txd && w && e && e->stage == DMSH_VK_STAGE_FS && m->variant == DMSH_VK_MOD_BASE &&
        (e->key == UINT64_C(0xe585afe0f1015ab3) || e->key == UINT64_C(0x26144a2a94618592)) &&
        astra_txd_fix(e->key, w, *nb)) {
        if (txd_fixed_out) *txd_fixed_out = 1;
        static _Atomic unsigned logged;
        unsigned bit = e->key == UINT64_C(0xe585afe0f1015ab3) ? 1u : 2u;
        if (!(atomic_fetch_or_explicit(&logged, bit, memory_order_relaxed) & bit))
            VLOG("ASTRA TXD: corrected Grad axes in fragment %016llx", (unsigned long long)e->key);
    }
    if (g_astra_quad_lod && w && e && e->stage == DMSH_VK_STAGE_FS && astra_quad_lod(e->key,w,*nb)) {
        static _Atomic unsigned seen;
        if (atomic_fetch_add_explicit(&seen,1,memory_order_relaxed)<8)
            VLOG("ASTRA QUAD LOD %016llx: sample before kill", (unsigned long long)e->key);
    }
    if (w && e && e->stage == DMSH_VK_STAGE_FS && m->variant == DMSH_VK_MOD_BASE) {
        if (g_ev_sbufvec) {
            size_t in_words = *nb / 4;
            if (ev_sbuf_vec(e->key, &w, nb)) {
                static _Atomic unsigned sv_hits;
                if (atomic_fetch_add_explicit(&sv_hits, 1, memory_order_relaxed) < 24)
                    VLOG("EVOLUTION GFX SBUF Vec %016llx: %zu -> %zu words", (unsigned long long)e->key, in_words, *nb / 4);
            }
        }
        const uint32_t fs_pin = vka_shader_sg_pin(DMSH_VK_STAGE_FS);
        if (g_ev_visbuf_fskip && !runs_one_lane(e->key, e->stage) &&
            (e->flags & DMSH_VK_F_SUBGROUP) && L && L->h && L->h->subgroup_size == 64 &&
            (!fs_pin || fs_pin == 64)) {
            size_t in_words = *nb / 4;
            if (ev_visbuf_fskip(e->key, &w, nb)) {
                static _Atomic unsigned vk_hits;
                if (atomic_fetch_add_explicit(&vk_hits, 1, memory_order_relaxed) < 32)
                    VLOG("EVOLUTION GFX VisBuf FSkip %016llx: %zu -> %zu words", (unsigned long long)e->key, in_words, *nb / 4);
            }
        }
    }
    if (w) nonuniform_arrays(e ? e->key : 0, &w, nb);   // the profile's nonuniform_texture_arrays (off: returns before any work)
    if (w) gmem_direct_rewrite(L, e, &w, nb);           // DM_VK_GMEM_DIRECT: O(1) read-only gmem_map helpers via entry DMSH_GMEM_MAP_ENTRIES
    if (w) psb_ptr_chain_rewrite(e, &w, nb);            // DM_VK_PSB_PTR_CHAIN: OpPtrAccessChain for constant-offset PSB reads/writes
    if (w) mat_defer_rewrite(e, &w, nb);                // DM_VK_MAT_DEFER: deferred read-only PSB material load sinking (3-path waterfall)
    if (g_ev_vertex && w && e && e->stage == DMSH_VK_STAGE_VS &&
        m->variant == DMSH_VK_MOD_BASE && !runs_one_lane(e->key, e->stage)) {
        uint64_t lo, hi, delta;
        if (vka_mem_direct_info(&lo, &hi, &delta) &&
            ev_vertex(e->key, &w, nb, lo, hi, delta)) {
            static _Atomic unsigned hits;
            if (atomic_fetch_add_explicit(&hits, 1, memory_order_relaxed) < 8)
                VLOG("EVOLUTION VERTEX PAIR %016llx: verified path", (unsigned long long)e->key);
        }
    }
    if (g_astra_fields && w && e && e->stage == DMSH_VK_STAGE_FS &&
        m->variant == DMSH_VK_MOD_BASE && vka_mem_direct_active()) {
        int n = astra_fields(e->key, &w, nb);
        if (n && g_astra_material) {
            int gates=astra_material(e->key,&w,nb);
            static _Atomic unsigned hits;
            if (gates && atomic_fetch_add_explicit(&hits,1,memory_order_relaxed)<12)
                VLOG("ASTRA MATERIAL %016llx: %d validated ranges",(unsigned long long)e->key,gates);
        }
        if (n && g_astra_fs_index) {
            int sites = astra_fs_index(e->key, w, *nb);
            static _Atomic unsigned folds;
            if (sites && atomic_fetch_add_explicit(&folds, 1, memory_order_relaxed) < 24)
                VLOG("ASTRA FS INDEX %016llx: %d verified descriptor votes folded", (unsigned long long)e->key, sites);
        }
        // Two of the large consumers are outside the FIELDS table. The
        // exact digest here covers every preceding transformation.
        if (g_ev_reuse && ev_reuse(e->key, &w, nb)) {
            static _Atomic unsigned hits;
            if (atomic_fetch_add_explicit(&hits, 1, memory_order_relaxed) < 8)
                VLOG("EVOLUTION FIELD REUSE %016llx: verified path", (unsigned long long)e->key);
        } else if (g_ev_stream && ev_stream(e->key, &w, nb)) {
            static _Atomic unsigned hits;
            if (atomic_fetch_add_explicit(&hits, 1, memory_order_relaxed) < 4)
                VLOG("EVOLUTION MATERIAL STREAM %016llx: verified path", (unsigned long long)e->key);
        } else if (g_ev_material && ev_gbuffer(e->key, &w, nb)) {
            static _Atomic unsigned logged_gbuffer;
            if (!atomic_exchange_explicit(&logged_gbuffer, 1, memory_order_relaxed))
                VLOG("ASTRA GBUFFER %016llx: 37 material fields, 16 verified groups", (unsigned long long)e->key);
        } else if (g_ev_material && ev_material(e->key, &w, nb)) {
            static _Atomic unsigned hits;
            if (atomic_fetch_add_explicit(&hits, 1, memory_order_relaxed) < 24)
                VLOG("EVOLUTION MATERIAL MERGE %016llx: verified path", (unsigned long long)e->key);
        }
        if (n) {
            static _Atomic unsigned logged;
            if (atomic_fetch_add_explicit(&logged, 1, memory_order_relaxed) < 12)
                VLOG("ASTRA FIELDS %016llx: %d equivalent size checks merged", (unsigned long long)e->key, n);
        }
    }
    if (w && e) sbuf_vec_gen_rewrite(e, &w, nb); // DM_VK_SBUF_VEC_GEN: general SBUF_UBO index fold (after all hash-pinned recipes)
    if (w && V.memu && e && e->stage == DMSH_VK_STAGE_FS && (e->flags & DMSH_VK_F_MESH_PRIM)) {
        size_t on = 0; char e2[160]; uint32_t *o = vka_memu_fs_flat(w, *nb / 4, &on, e2, sizeof e2);
        if (o) { free(w); w = o; *nb = on * 4; }
        else if (e2[0]) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("pixel shader %016llx: per-primitive inputs not made flat (%s): its pipelines are refused", (unsigned long long)e->key, e2); }
    }
    // A device without 64-bit integers in shaders (Qualcomm's driver on the Adreno 740): a module that declares them only to make buffer pointers from two 32-bit words is
    // rewritten without them (vka_spv_no_int64), else the driver refuses every pipeline of it (-13). Every variant and retype is made from these words, so they have it too
    if (w && !V.int64 && vka_spv_declares_int64(w, *nb / 4)) {
        size_t on = 0; int changed = 0; char e2[160]; uint32_t *o = vka_spv_no_int64(w, *nb / 4, &on, &changed, e2, sizeof e2);
        unsigned long long key = e ? (unsigned long long)e->key : 0;
        if (o) {
            free(w); w = o; *nb = on * 4;
            static _Atomic int n; if (!atomic_fetch_add(&n, 1)) VLOG("shaderInt64: none on this device: modules that use 64-bit integers only for buffer addresses are made without them, as SPIR-V 1.5 (the first: %016llx)", key);
        } else { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("shader %016llx: uses 64-bit integers %s and the device has no shaderInt64: its pipelines are refused", key, e2[0] ? e2 : "beyond buffer addresses"); }
    }
    return w;
}
static uint32_t *lib_words(const vka_shlib *L, const dmsh_vk_entry *e, const dmsh_vk_module *m, size_t *nb, char *err, size_t errn) {
    return lib_words_ex(L, e, m, nb, err, errn, NULL);
}
// A shader owns one descriptor layout across base, LDS, typed images,
// prewarm and module release. Never hand an unmodified UBO module to a
// pipeline with the scalar storage layout, even if a rebuild runs out of RAM.
static uint32_t *shader_words(const vka_shader *s, const dmsh_vk_module *m, size_t *nb,
                              char *err, size_t errn) {
    int txd_fixed = 0;
    uint32_t *w = lib_words_ex(s->lib, s->e, m, nb, err, errn, &txd_fixed);
    if (w && s->ev_words && !ev_compute_words(s->key, &w, nb)) {
        free(w);
        *nb = 0;
        snprintf(err, errn, "scalar constant module unavailable (variant %u)", m->variant);
        return NULL;
    }
    if (w && g_astra_txd_all && !txd_fixed) {
        int sites = astra_txd_all_fix(&w, nb);
        if (sites > 0) {
            static _Atomic uint64_t g_txd_all_mods, g_txd_all_sites;
            uint64_t nmods = atomic_fetch_add_explicit(&g_txd_all_mods, 1, memory_order_relaxed) + 1;
            uint64_t nsites = atomic_fetch_add_explicit(&g_txd_all_sites, (uint64_t)sites, memory_order_relaxed) + (uint64_t)sites;
            if (nmods <= 16 || !(nmods & (nmods - 1)))
                VLOG("ASTRA TXD ALL: %llu modules, %llu Grad sites fixed (shader %016llx var=%u: %d sites)",
                     (unsigned long long)nmods, (unsigned long long)nsites,
                     (unsigned long long)s->key, (unsigned)m->variant, sites);
        }
    }
    return w;
}

// Check the secondary variant before publishing any layout. The base
// variant is checked by shader_words during the initial module creation.
static uint8_t compute_word_slot(const vka_shader *s, const dmsh_vk_module *base) {
    _Static_assert(sizeof(dmsh_vk_bind) == 24, "EVOLUTION binding ABI");
    const dmsh_vk_entry *e = s->e;
    if (!g_ev_words || e->stage != DMSH_VK_STAGE_CS || e->local[0] != 32 ||
        e->local[1] != 1 || e->local[2] != 1 || runs_one_lane(e->key, e->stage) ||
        base->variant != DMSH_VK_MOD_BASE || e->mod_count < 1 || e->mod_count > 2 ||
        e->flags != (e->mod_count == 2 ? DMSH_VK_F_SUBGROUP : 0)) return 0;
    const dmsh_vk_module *lds = e->mod_count == 2
        ? vka_shlib_module(s->lib, e, DMSH_VK_MOD_SHUFFLE_LDS) : NULL;
    uint8_t slot = ev_word_slot(e->key, s->b, e->bind_count, e->mod_count,
                                base->size, lds ? lds->size : 0);
    if (!slot || !lds) return slot;
    size_t nb = 0; char err[160];
    uint32_t *w = lib_words(s->lib, e, lds, &nb, err, sizeof err);
    int ok = w && ev_compute_words(e->key, &w, &nb);
    free(w);
    return ok ? slot : 0;
}

// Detect a workgroup-ID-independent persistent work-stealing queue compute shader (CAS + UMin ring buffer, no WorkgroupId/GlobalInvocationId/NumWorkgroups built-in).
static int scan_persistent_queue_cs(const uint32_t *w, size_t nw) {
    if (nw < 5 || w[0] != 0x07230203u) return 0;
    int has_cas = 0, has_umin = 0, has_wgid = 0;
    for (size_t i = 5; i < nw; ) {
        uint32_t wc = w[i] >> 16, op = w[i] & 0xffffu;
        if (!wc || i + wc > nw) return 0;
        if (op == 230) has_cas = 1;       // OpAtomicCompareExchange
        else if (op == 237) has_umin = 1; // OpAtomicUMin
        else if (op == 71 && wc >= 4 && w[i + 2] == 11) { // OpDecorate ... BuiltIn
            uint32_t bi = w[i + 3];
            if (bi == 24 || bi == 26 || bi == 28) has_wgid = 1; // NumWorkgroups / WorkgroupId / GlobalInvocationId
        }
        i += wc;
    }
    return has_cas && has_umin && !has_wgid;
}
// Optional worker-owned module. No replacement of the ordinary library slots.
// Match the normal preparation chain, including single_lane and queue passes.
VkShaderModule vka_stride_module(vka_shader *s) {
    if (!s || !s->lib || s->lib->differs || s->ev_words != 2 ||
        cs_variant(s) != DMSH_VK_MOD_SHUFFLE_LDS)
        return VK_NULL_HANDLE;
    const int is_5e69 = g_ev_stride && s->key == UINT64_C(0x5e69d46d032943da);
    const int is_9afa = g_ev_stride_ext && s->key == UINT64_C(0x9afa34b0c2072bfb);
    if (!is_5e69 && !is_9afa) return VK_NULL_HANDLE;
    const dmsh_vk_module *m = vka_shlib_module(s->lib, s->e, DMSH_VK_MOD_SHUFFLE_LDS);
    char err[160] = "";
    size_t nb = 0;
    uint32_t *w = m ? shader_words(s, m, &nb, err, sizeof err) : NULL;
    int applied = w ? (is_5e69 ? ev_stride(s->key, &w, &nb) : ev_stride_ext(s->key, &w, &nb)) : 0;
    if (!w || !applied) { free(w); return VK_NULL_HANDLE; }
    prep_words(s->e, s->key, &w, &nb);
    cs_opt_words(s->e, s->key, &w, &nb);
    vka_spv_i64_info info = {0};
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vka_spv_scan_i64_img(w, nb / 4, &info) > 0 && !info.has_img_atomic_i64) {
        VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = nb, .pCode = w};
        if (vk.vkCreateShaderModule(V.dev, &ci, NULL, &mod)) mod = VK_NULL_HANDLE;
    }
    free(w);
    return mod;
}
static VkShaderModule spv_module_(const vka_shader *s, const dmsh_vk_module *m, uint64_t key, const char **why, char *err, size_t errn, uint8_t *fcomp, vka_spv_i64_info *i64_out, uint8_t *is_pq_out, uint8_t *fs_flags_out, uint8_t *vs_fstri_out, float *vs_fstri_z_out) {
    const dmsh_vk_entry *e = s->e;
    size_t nb = 0; uint32_t *w = shader_words(s, m, &nb, err, errn);
    if (!w) { *why = err; return VK_NULL_HANDLE; }
    if (fcomp && vka_spv_fout_comps(w, nb / 4, fcomp)) memset(fcomp, 0xf, 8);   // a pixel shader's output components (the colour write mask: vka_draw.c)
    prep_words(e, key, &w, &nb);
    cs_opt_words(e, key, &w, &nb);
    if (fs_flags_out && e && e->stage == DMSH_VK_STAGE_FS) *fs_flags_out = vka_spv_fs_flags(w, nb / 4);
    if (vs_fstri_out && e && e->stage == DMSH_VK_STAGE_VS) {
        uint8_t wd = 0; float zr[2] = {0.0f, 0.0f};
        if (vka_spv_vs_fullscreen_tri(w, nb / 4, &wd, zr)) {
            *vs_fstri_out = wd;
            if (vs_fstri_z_out) { vs_fstri_z_out[0] = zr[0]; vs_fstri_z_out[1] = zr[1]; }
        }
    }
    if (is_pq_out && e && e->stage == DMSH_VK_STAGE_CS && scan_persistent_queue_cs(w, nb / 4)) {
        *is_pq_out = 1;
        VLOG("shader %016llx: workgroup-independent persistent queue compute shader detected", (unsigned long long)key);
    }
    vka_spv_i64_info i64 = {0};
    int sr = vka_spv_scan_i64_img(w, nb / 4, &i64);
    if (sr <= 0) {
        free(w);
        snprintf(err, errn, sr < 0 ? "too many R64 image bindings (variant %u of %016llx)" : "bad SPIR-V in R64 image scan (variant %u of %016llx)", m->variant, (unsigned long long)key);
        *why = err; return VK_NULL_HANDLE;
    }
    if (i64.has_img_atomic_i64 && !V.img_atomic_i64) {
        free(w);
        snprintf(err, errn, "64-bit integer storage image atomics not supported by device (VK_EXT_shader_image_atomic_int64)");
        *why = err; return VK_NULL_HANDLE;
    }
    if (i64_out) *i64_out = i64;
    VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = nb, .pCode = w};
    VkShaderModule mod = VK_NULL_HANDLE; VkResult r = vk.vkCreateShaderModule(V.dev, &ci, NULL, &mod);
    free(w);
    if (r) { snprintf(err, errn, "vkCreateShaderModule %d (variant %u of %016llx)", r, m->variant, (unsigned long long)key); *why = err; return VK_NULL_HANDLE; }
    return mod;
}
static VkShaderModule spv_module(const vka_shader *s, const dmsh_vk_module *m, uint64_t key, const char **why, char *err, size_t errn) { return spv_module_(s, m, key, why, err, errn, NULL, NULL, NULL, NULL, NULL, NULL); }
// An instanced variant (vka_draw.c's instanced runs): the base module with the uniform block at `binding` read at data[i + d] (vka_spv_instance), made from the
// library's SPIR-V; the caller caches it. VK_NULL_HANDLE (the reason logged a few times) when the shader cannot take it
VkShaderModule vka_shader_inst_module(vka_shader *s, uint32_t binding, uint32_t loc) {
    char err[256]; const dmsh_vk_module *m = vka_shlib_module(s->lib, s->e, DMSH_VK_MOD_BASE);
    size_t nb = 0; uint32_t *w = m ? shader_words(s, m, &nb, err, sizeof err) : NULL;
    if (!w) return VK_NULL_HANDLE;
    prep_words(s->e, s->key, &w, &nb);
    size_t on = 0; uint32_t *o = vka_spv_instance(w, nb / 4, binding, loc, &on, err, sizeof err);
    free(w);
    if (!o) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) VLOG("instanced runs: shader %016llx (binding %u) takes no variant: %s", (unsigned long long)s->key, binding, err); return VK_NULL_HANDLE; }
    VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = on * 4, .pCode = o};
    VkShaderModule mod = VK_NULL_HANDLE; VkResult r = vk.vkCreateShaderModule(V.dev, &ci, NULL, &mod);
    free(o);
    if (r) { VRED("instanced runs: variant of %016llx (binding %u): vkCreateShaderModule %d", (unsigned long long)s->key, binding, r); return VK_NULL_HANDLE; }
    return mod;
}
// A pixel shader drawn behind another mesh module than its own (vka_draw.c mesh_cut's depth draw): its base module with the inputs moved or made constant by map
// (vka_spv_input_remap), as a shader of its own (another key, so neither the pipeline table nor the prewarm list takes it for the library's shader). Made once per
// (shader, map); NULL when the rewrite refuses it (logged)
vka_shader *vka_shader_remap(vka_shader *s, uint64_t map) {
    static struct { vka_shader *s, *v; uint64_t map; } cache[32]; static int ncache; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    if (!s || s->e->stage != DMSH_VK_STAGE_FS) return NULL;
    pthread_mutex_lock(&mu);
    for (int i = 0; i < ncache; i++) if (cache[i].s == s && cache[i].map == map) { vka_shader *v = cache[i].v; pthread_mutex_unlock(&mu); return v; }
    vka_shader *v = NULL; char err[256] = ""; uint32_t mv = 0, cs = 0;
    const dmsh_vk_module *m = ncache < 32 ? vka_shlib_module(s->lib, s->e, DMSH_VK_MOD_BASE) : NULL;
    size_t nb = 0; uint32_t *w = m ? shader_words(s, m, &nb, err, sizeof err) : NULL;
    if (w && (s->e->flags & DMSH_VK_F_SUBGROUP)) single_lane(s->key, s->e->stage, &w, &nb);
    size_t on = 0; uint32_t *o = w ? vka_spv_input_remap(w, nb / 4, map, &on, &mv, &cs, err, sizeof err) : NULL;
    free(w);
    VkShaderModule mod = VK_NULL_HANDLE;
    if (o) { VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = on * 4, .pCode = o}; VkResult r = vk.vkCreateShaderModule(V.dev, &ci, NULL, &mod);
             if (r) { snprintf(err, sizeof err, "vkCreateShaderModule %d", r); mod = VK_NULL_HANDLE; } }
    free(o);
    if (mod && (v = calloc(1, sizeof *v))) {
        vka_shader_derive_copy(v, s); memset(v->mods, 0, sizeof v->mods); v->mods[DMSH_VK_MOD_BASE] = mod;
        v->vin = v->fout = NULL; v->img = NULL; v->tex = NULL; v->gslink = NULL; v->gs_claim = VK_NULL_HANDLE; v->inst_bind = 0;
        v->key = s->key ^ 0x52454d41505f5053ull ^ map * 0x9E3779B97F4A7C15ull;   // ("REMAP_PS"): no library key
        VLOG("pixel shader %016llx for another mesh module: inputs at locations %#x moved, at %#x made (0, 0, 0, 1) (map %016llx)", (unsigned long long)s->key, mv, cs, (unsigned long long)map);
    } else {
        if (mod) vk.vkDestroyShaderModule(V.dev, mod, NULL);
        VRED("pixel shader %016llx: its inputs not moved for another mesh module (map %016llx): %s", (unsigned long long)s->key, (unsigned long long)map, err[0] ? err : ncache >= 32 ? "too many such shaders" : "nothing to move");
    }
    if (ncache < 32) { cache[ncache].s = s; cache[ncache].map = map; cache[ncache++].v = v; }
    pthread_mutex_unlock(&mu);
    return v;
}
VkShaderModule vka_shader_module(vka_shader *s, int variant) {
    if (variant < 0 || variant > DMSH_VK_MOD_SHUFFLE_LDS) return VK_NULL_HANDLE;
    if (g_mod_release && s->mod_rebuild) {
        pthread_mutex_lock(&g_mu);
        VkShaderModule existing = s->mods[variant];
        assert(s->mod_pins);
        pthread_mutex_unlock(&g_mu);
        if (existing) return existing;
    } else if (s->mods[variant]) return s->mods[variant];
    const dmsh_vk_module *m = vka_shlib_module(s->lib, s->e, variant);
    if (!m) return VK_NULL_HANDLE;
    const char *why = NULL; char err[256];
    VkShaderModule mod = spv_module(s, m, s->key, &why, err, sizeof err);
    if (!mod) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("shader %016llx variant %d: %s", (unsigned long long)s->key, variant, why); return VK_NULL_HANDLE; }
    pthread_mutex_lock(&g_mu);
    if (s->mods[variant]) { VkShaderModule existing = s->mods[variant]; pthread_mutex_unlock(&g_mu); vk.vkDestroyShaderModule(V.dev, mod, NULL); return existing; }
    s->mods[variant] = mod;
    pthread_mutex_unlock(&g_mu);
    return mod;
}
// A geometry shader that writes memory, with those writes made by one run per primitive (vka_spv_gs_claim: the Adreno 840 runs a geometry shader several times for each
// primitive, each run writing memory). out NULL: only counts them. Made from the base module after the one-invocation subgroup rewrite
static int gs_words(vka_shader *s, uint32_t **out, size_t *on, char *err, size_t errn) {
    const dmsh_vk_module *m = vka_shlib_module(s->lib, s->e, DMSH_VK_MOD_BASE);
    size_t nb = 0; uint32_t *w = m ? shader_words(s, m, &nb, err, errn) : NULL;
    if (!w) return -1;
    prep_words(s->e, s->key, &w, &nb);
    int r = vka_spv_gs_claim(w, nb / 4, VKA_GS_CLAIM_BINDING, out, on, err, errn);
    free(w); return r;
}
VkShaderModule vka_shader_gs_module(vka_shader *s) {
    if (s->gs_fx <= 0) return VK_NULL_HANDLE;
    if (s->gs_claim) return s->gs_claim;
    uint32_t *o = NULL; size_t on = 0; char err[256] = ""; VkShaderModule mod = VK_NULL_HANDLE;
    if (gs_words(s, &o, &on, err, sizeof err) > 0 && o) {
        VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = on * 4, .pCode = o};
        VkResult r = vk.vkCreateShaderModule(V.dev, &ci, NULL, &mod); if (r) { snprintf(err, sizeof err, "vkCreateShaderModule %d", r); mod = VK_NULL_HANDLE; }
    }
    free(o);
    if (!mod) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("geometry shader %016llx: module with the claim not made: %s", (unsigned long long)s->key, err); return VK_NULL_HANDLE; }
    pthread_mutex_lock(&g_mu);
    if (s->gs_claim) { pthread_mutex_unlock(&g_mu); vk.vkDestroyShaderModule(V.dev, mod, NULL); return s->gs_claim; }
    s->gs_claim = mod;
    pthread_mutex_unlock(&g_mu);
    return mod;
}
// A task or mesh shader's base module with its specialization constants made plain constants, the GL depth one (DMSH_VK_SPEC_GL_DEPTH) set to gl, when it reads a subgroup
// lane built-in (vka_spv_spec_freeze: Qualcomm's driver reads the lane as 0 in a compute or mesh module with any specialization constant, and the translated mesh code takes
// its vertex and primitive slots from the lane). Made once per value; VK_NULL_HANDLE: the module needs none, its pipelines take the base module and VkSpecializationInfo
// On by default (DM_VK_SPEC_FOLD=0 turns it off). Right lanes once made the plane stores of the translator's mesh code (a chain of per-component stores into the output
// arrays at a lane-derived vertex) run Qualcomm's compiler out of memory; the translator now stores them into a workgroup copy written to the outputs once (docs/reference/shaders.md,
// "Mesh plane stores into outputs exhaust Qualcomm's compiler"), which needs a library of that chain
VkShaderModule vka_shader_spec_module(vka_shader *s, int gl) {
    if (!VKA_ENV("DM_VK_SPEC_FOLD", 1)) return VK_NULL_HANDLE;
    gl = gl != 0;
    pthread_mutex_lock(&g_mu); VkShaderModule have = s->frz[gl]; int none = s->frz_none; pthread_mutex_unlock(&g_mu);
    if (have || none) return have;
    char err[256] = ""; VkShaderModule mod = VK_NULL_HANDLE;
    const dmsh_vk_module *m = vka_shlib_module(s->lib, s->e, DMSH_VK_MOD_BASE);
    size_t nb = 0; uint32_t *w = m ? shader_words(s, m, &nb, err, sizeof err) : NULL;
    if (w) prep_words(s->e, s->key, &w, &nb);
    size_t on = 0; uint32_t *o = w ? vka_spv_spec_freeze(w, nb / 4, DMSH_VK_SPEC_GL_DEPTH, (uint32_t)gl, &on) : NULL;
    free(w);
    if (o) { VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = on * 4, .pCode = o};
             VkResult r = vk.vkCreateShaderModule(V.dev, &ci, NULL, &mod); free(o);
             if (r) { mod = VK_NULL_HANDLE; static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("%s shader %016llx: module with its specialization constants folded not made (vkCreateShaderModule %d): its subgroup lanes read 0 on Qualcomm's driver", stage_name(s->e->stage), (unsigned long long)s->key, r); }
             else { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VLOG("%s shader %016llx: specialization constants folded into the module (GL depth %d), so its subgroup lanes read right", stage_name(s->e->stage), (unsigned long long)s->key, gl); } }
    pthread_mutex_lock(&g_mu);
    if (!mod) s->frz_none = 1;
    else if (s->frz[gl]) { VkShaderModule had = s->frz[gl]; pthread_mutex_unlock(&g_mu); vk.vkDestroyShaderModule(V.dev, mod, NULL); return had; }
    else s->frz[gl] = mod;
    pthread_mutex_unlock(&g_mu);
    return mod;
}

// A geometry shader's module for one vertex / pixel pair: outputs added for the pixel inputs it does not write (vka_spv_gs_link: the passthrough copies a geometry shader
// translated alone lacks; Qualcomm's driver refuses such a pipeline with -13). Made once per pair (and claim choice), kept for the process. VK_NULL_HANDLE: nothing to add, or
// not made (logged): the caller's module as before
struct vka_gslink { struct vka_gslink *next; uint64_t vs, fs; int claim; VkShaderModule mod; };
static uint32_t *base_words(vka_shader *s, size_t *nb, char *err, size_t errn) {
    const dmsh_vk_module *m = vka_shlib_module(s->lib, s->e, DMSH_VK_MOD_BASE);
    return m ? shader_words(s, m, nb, err, errn) : NULL;
}
VkShaderModule vka_shader_gs_link_module(vka_shader *gs, vka_shader *vs, vka_shader *fs, int claim) {
    if (!gs || !vs || !fs || !VKA_ENV("DM_VK_GS_LINK", 1)) return VK_NULL_HANDLE;
    pthread_mutex_lock(&g_mu);
    for (struct vka_gslink *l = gs->gslink; l; l = l->next) if (l->vs == vs->key && l->fs == fs->key && l->claim == claim) { VkShaderModule m = l->mod; pthread_mutex_unlock(&g_mu); return m; }
    pthread_mutex_unlock(&g_mu);
    char err[256] = ""; size_t gn = 0, vn = 0, fn = 0, on = 0; uint32_t *g = NULL, *o = NULL, copied = 0, nulled = 0; VkShaderModule mod = VK_NULL_HANDLE;
    if (claim) { if (gs_words(gs, &g, &gn, err, sizeof err) <= 0) { free(g); g = NULL; } }   // (gn in words)
    else if ((g = base_words(gs, &gn, err, sizeof err))) { prep_words(gs->e, gs->key, &g, &gn); gn /= 4; }
    uint32_t *v = g ? base_words(vs, &vn, err, sizeof err) : NULL, *f = v ? base_words(fs, &fn, err, sizeof err) : NULL;
    if (f) o = vka_spv_gs_link(g, gn, v, vn / 4, f, fn / 4, &copied, &nulled, &on, err, sizeof err);
    if (o) { VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = on * 4, .pCode = o};
             VkResult r = vk.vkCreateShaderModule(V.dev, &ci, NULL, &mod); if (r) { snprintf(err, sizeof err, "vkCreateShaderModule %d", r); mod = VK_NULL_HANDLE; } }
    free(g); free(v); free(f); free(o);
    if (mod) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) VLOG("geometry shader %016llx: outputs added for pixel shader %016llx's inputs it does not write: locations %#x copied from vertex shader %016llx, %#x null (vka_spv_gs_link)",
                                                                       (unsigned long long)gs->key, (unsigned long long)fs->key, copied, (unsigned long long)vs->key, nulled); }
    else if (err[0]) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("geometry shader %016llx with pixel shader %016llx: inputs it does not write not added (%s); a driver may refuse the pipeline", (unsigned long long)gs->key, (unsigned long long)fs->key, err); }
    pthread_mutex_lock(&g_mu);
    for (struct vka_gslink *l = gs->gslink; l; l = l->next) if (l->vs == vs->key && l->fs == fs->key && l->claim == claim) {
        VkShaderModule had = l->mod; pthread_mutex_unlock(&g_mu); if (mod && mod != had) vk.vkDestroyShaderModule(V.dev, mod, NULL); return had; }
    struct vka_gslink *l = malloc(sizeof *l);
    if (l) { *l = (struct vka_gslink){gs->gslink, vs->key, fs->key, claim, mod}; gs->gslink = l; }
    pthread_mutex_unlock(&g_mu);
    return mod;
}
// The base vertex module with the inputs of umask / smask retyped (vka_spvpatch.c): made once per pair of masks, kept for the process like the base module
struct vka_vinmod { struct vka_vinmod *next; uint32_t u, s; VkShaderModule mod; };
VkShaderModule vka_shader_vin_module(vka_shader *s, uint32_t umask, uint32_t smask) {
    pthread_mutex_lock(&g_mu);
    for (struct vka_vinmod *v = s->vin; v; v = v->next) if (v->u == umask && v->s == smask) { VkShaderModule m = v->mod; pthread_mutex_unlock(&g_mu); return m ? m : vka_shader_module(s, DMSH_VK_MOD_BASE); }
    pthread_mutex_unlock(&g_mu);
    VkShaderModule mod = VK_NULL_HANDLE; char err[256] = ""; int own = 0;   // own: made here (the base module of the fallback is the shader's, never destroyed)
    const dmsh_vk_module *m = vka_shlib_module(s->lib, s->e, DMSH_VK_MOD_BASE);
    size_t nb = 0; uint32_t *w = m ? shader_words(s, m, &nb, err, sizeof err) : NULL;
    if (w) prep_words(s->e, s->key, &w, &nb);
    size_t on = 0; uint32_t *o = w ? vka_spv_vin_retype(w, nb / 4, umask, smask, &on, err, sizeof err) : NULL;
    if (o) { VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = on * 4, .pCode = o};
             VkResult r = vk.vkCreateShaderModule(V.dev, &ci, NULL, &mod); if (r) { snprintf(err, sizeof err, "vkCreateShaderModule %d", r); mod = VK_NULL_HANDLE; } else own = 1; }
    free(w); free(o);
    if (!mod) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("vertex shader %016llx: inputs %#x (uint) / %#x (int) not retyped: %s; the base module reads them as floats", (unsigned long long)s->key, umask, smask, err);
                mod = vka_shader_module(s, DMSH_VK_MOD_BASE); }
    // Two threads (the frame path and a prewarm or optimizer thread) may have made it at once: the first one in the list wins, the other's module is destroyed
    pthread_mutex_lock(&g_mu);
    for (struct vka_vinmod *o = s->vin; o; o = o->next) if (o->u == umask && o->s == smask) {
        VkShaderModule w = o->mod; pthread_mutex_unlock(&g_mu);
        if (own && mod != w) vk.vkDestroyShaderModule(V.dev, mod, NULL);   // (no pipeline was made from it: it never left this function)
        return w ? w : vka_shader_module(s, DMSH_VK_MOD_BASE); }
    struct vka_vinmod *v = malloc(sizeof *v); if (v) *v = (struct vka_vinmod){s->vin, umask, smask, s->mod_rebuild && !own ? VK_NULL_HANDLE : mod}; if (v) s->vin = v;
    pthread_mutex_unlock(&g_mu);
    return mod;
}
// The base pixel module with the float outputs of umask / smask retyped for integer attachments (vka_spvpatch.c vka_spv_fout_retype): made once per pair of masks, as the vertex ones
VkShaderModule vka_shader_fout_module(vka_shader *s, uint32_t umask, uint32_t smask) {
    pthread_mutex_lock(&g_mu);
    for (struct vka_vinmod *v = s->fout; v; v = v->next) if (v->u == umask && v->s == smask) { VkShaderModule m = v->mod; pthread_mutex_unlock(&g_mu); return m ? m : vka_shader_module(s, DMSH_VK_MOD_BASE); }
    pthread_mutex_unlock(&g_mu);
    VkShaderModule mod = VK_NULL_HANDLE; char err[256] = ""; int own = 0;
    const dmsh_vk_module *m = vka_shlib_module(s->lib, s->e, DMSH_VK_MOD_BASE);
    size_t nb = 0; uint32_t *w = m ? shader_words(s, m, &nb, err, sizeof err) : NULL;
    if (w) prep_words(s->e, s->key, &w, &nb);
    size_t on = 0; uint32_t *o = w ? vka_spv_fout_retype(w, nb / 4, umask, smask, &on, err, sizeof err) : NULL;
    if (o) { VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = on * 4, .pCode = o};
             VkResult r = vk.vkCreateShaderModule(V.dev, &ci, NULL, &mod); if (r) { snprintf(err, sizeof err, "vkCreateShaderModule %d", r); mod = VK_NULL_HANDLE; } else own = 1; }
    free(w); free(o);
    if (!mod) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("pixel shader %016llx: outputs %#x (uint) / %#x (int) not retyped for their integer targets: %s; the base module, whose float outputs those targets do not take", (unsigned long long)s->key, umask, smask, err);
                mod = vka_shader_module(s, DMSH_VK_MOD_BASE); }
    else { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VLOG("pixel shader %016llx: float outputs %#x (uint) / %#x (int) retyped for their integer targets (their bits written as they are)", (unsigned long long)s->key, umask, smask); }
    pthread_mutex_lock(&g_mu);
    for (struct vka_vinmod *x = s->fout; x; x = x->next) if (x->u == umask && x->s == smask) {
        VkShaderModule had = x->mod; pthread_mutex_unlock(&g_mu);
        if (own && mod != had) vk.vkDestroyShaderModule(V.dev, mod, NULL);
        return had ? had : vka_shader_module(s, DMSH_VK_MOD_BASE); }
    struct vka_vinmod *v = malloc(sizeof *v);
    if (v) { *v = (struct vka_vinmod){s->fout, umask, smask, s->mod_rebuild && !own ? VK_NULL_HANDLE : mod}; s->fout = v; }
    pthread_mutex_unlock(&g_mu);
    return mod;
}
// A compute module with the float storage images at bindings of umask / smask retyped as uint / int images (vka_spvpatch.c vka_spv_img_retype), for integer textures bound
// there: made once per pair of masks from the module the pipeline would use (cs_variant, as vka_shader_cs_module). VK_NULL_HANDLE when it cannot be made (logged): the caller
// keeps the base pipeline, whose bound views read the bits as floats (vka_tex.c class_twin)
struct vka_imgmod { struct vka_imgmod *next; uint64_t u, s; VkShaderModule mod; };
VkShaderModule vka_shader_img_module(vka_shader *s, uint64_t umask, uint64_t smask) {
    pthread_mutex_lock(&g_mu);
    for (struct vka_imgmod *v = s->img; v; v = v->next) if (v->u == umask && v->s == smask) { VkShaderModule m = v->mod; pthread_mutex_unlock(&g_mu); return m; }
    pthread_mutex_unlock(&g_mu);
    VkShaderModule mod = VK_NULL_HANDLE; char err[256] = "";
    int var = cs_variant(s);
    const dmsh_vk_module *m = vka_shlib_module(s->lib, s->e, var);
    size_t nb = 0; uint32_t *w = m ? shader_words(s, m, &nb, err, sizeof err) : NULL;
    if (w) prep_words(s->e, s->key, &w, &nb);
    size_t on = 0; uint32_t *o = w ? vka_spv_img_retype(w, nb / 4, 0, umask, smask, &on, err, sizeof err) : NULL;   // (compute: stage 0's binding range)
    const int leader_apply = g_ev_leader || (g_ev_leader_sel && s->key == UINT64_C(0x8c48c7ffd257c63d));
    if (o && leader_apply && s->is_pq && !smask && var == DMSH_VK_MOD_SHUFFLE_LDS &&
        s->e->stage == DMSH_VK_STAGE_CS && s->e->bind_count == 18 &&
        s->e->local[0] == 32 && s->e->local[1] == 1 && s->e->local[2] == 1 &&
        !runs_one_lane(s->key, s->e->stage)) {
        uint32_t *candidate = NULL;
        size_t bytes = on * 4;
        if (ev_leader(s->key, o, &bytes, &candidate)) {
            cs_opt_words(s->e, s->key, &candidate, &bytes);
            VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes, .pCode = candidate};
            if (vk.vkCreateShaderModule(V.dev, &ci, NULL, &mod) != VK_SUCCESS) mod = VK_NULL_HANDLE;
            else VLOG("%s %016llx: elected lane, typed LDS module",
                      g_ev_leader ? "EVOLUTION Queue Leader" : "EVOLUTION X Queue Leader Selective",
                      (unsigned long long)s->key);
            free(candidate);
        }
    }
    if (o && !mod) {
        size_t obytes = on * 4;
        cs_opt_words(s->e, s->key, &o, &obytes);
        VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = obytes, .pCode = o};
        VkResult r = vk.vkCreateShaderModule(V.dev, &ci, NULL, &mod);
        if (r) { snprintf(err, sizeof err, "vkCreateShaderModule %d", r); mod = VK_NULL_HANDLE; }
    }
    free(w); free(o);
    { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) {
        if (mod) VLOG("compute shader %016llx: images and textures at bindings %#llx (uint) / %#llx (int) retyped for the integer textures bound there (their bits read and written as they are)",
                      (unsigned long long)s->key, (unsigned long long)umask, (unsigned long long)smask);
        else VRED("compute shader %016llx: images and textures at bindings %#llx (uint) / %#llx (int) not retyped for their integer textures: %s; the base module, which reads them as floats",
                  (unsigned long long)s->key, (unsigned long long)umask, (unsigned long long)smask, err); } }
    pthread_mutex_lock(&g_mu);
    for (struct vka_imgmod *x = s->img; x; x = x->next) if (x->u == umask && x->s == smask) {
        VkShaderModule had = x->mod; pthread_mutex_unlock(&g_mu);
        if (mod && mod != had) vk.vkDestroyShaderModule(V.dev, mod, NULL);
        return had; }
    struct vka_imgmod *v = malloc(sizeof *v);
    if (v) { *v = (struct vka_imgmod){s->img, umask, smask, mod}; s->img = v; }
    pthread_mutex_unlock(&g_mu);
    return mod;
}
// A graphics stage's module with its float textures and images at the bindings of tex_u / tex_s (of its binding range) retyped as uint / int (vka_spv_img_retype), for
// integer texture views bound there (an R16G16_UINT, R32_UINT or RGBA8_UINT view: the hardware hands the shader their integer bits, and a float view of the same size,
// class_twin, converts them). Made on top of what the pipeline would use: the library variant, the vertex input or pixel output retype, the folded specialization constants.
// Made once per key; VK_NULL_HANDLE when it cannot be made (logged once per shader): the caller keeps the module without it
struct vka_texmod { struct vka_texmod *next; vka_texmod_key k; VkShaderModule mod; };
int vka_shader_tex_range(const vka_shader *s) {
    int st = s->e->stage;
    return st == DMSH_VK_STAGE_TS ? DMSH_VK_STAGE_TCS : st == DMSH_VK_STAGE_MS || st == DMSH_VK_STAGE_CS ? DMSH_VK_STAGE_VS : st;
}
VkShaderModule vka_shader_tex_module(vka_shader *s, const vka_texmod_key *key) {
    vka_texmod_key k; memset(&k, 0, sizeof k); k.variant = key->variant; k.vin_u = key->vin_u; k.vin_s = key->vin_s; k.fout_u = key->fout_u; k.fout_s = key->fout_s;
    k.frz = key->frz; k.tex_u = key->tex_u; k.tex_s = key->tex_s; k.prim_id_loc1 = key->prim_id_loc1; k.clamp_u11 = key->clamp_u11; k.clamp_u11_blend = key->clamp_u11_blend;
    pthread_mutex_lock(&g_mu);
    for (struct vka_texmod *v = s->tex; v; v = v->next) if (!memcmp(&v->k, &k, sizeof k)) { VkShaderModule m = v->mod; pthread_mutex_unlock(&g_mu); return m; }
    pthread_mutex_unlock(&g_mu);
    VkShaderModule mod = VK_NULL_HANDLE; char err[256] = "";
    const dmsh_vk_module *m = vka_shlib_module(s->lib, s->e, k.variant);
    size_t nb = 0; uint32_t *w = m ? shader_words(s, m, &nb, err, sizeof err) : NULL;
    if (!m) snprintf(err, sizeof err, "no module of variant %d", k.variant);
    if (w) prep_words(s->e, s->key, &w, &nb);
    size_t on = 0; uint32_t *o = NULL;
    if (w && (k.vin_u | k.vin_s)) { o = vka_spv_vin_retype(w, nb / 4, k.vin_u, k.vin_s, &on, err, sizeof err); free(w); w = o; nb = on * 4; }
    if (w && (k.fout_u | k.fout_s)) { o = vka_spv_fout_retype(w, nb / 4, k.fout_u, k.fout_s, &on, err, sizeof err); free(w); w = o; nb = on * 4; }
    if (w && k.frz >= 0) { o = vka_spv_spec_freeze(w, nb / 4, DMSH_VK_SPEC_GL_DEPTH, (uint32_t)k.frz, &on); if (o) { free(w); w = o; nb = on * 4; } }
    int want_tex = (k.tex_u | k.tex_s) != 0, did_pid = 0, did_clamp = 0;
    if (w && want_tex) { o = vka_spv_img_retype(w, nb / 4, (uint32_t)vka_shader_tex_range(s) * DMSH_VK_STAGE_BINDINGS, k.tex_u, k.tex_s, &on, err, sizeof err); free(w); w = o; nb = on * 4; }
    if (w && k.prim_id_loc1) {
        o = vka_memu_fs_primid(w, nb / 4, (uint32_t)(k.prim_id_loc1 - 1), &on, err, sizeof err);
        if (o) { free(w); w = o; nb = on * 4; did_pid = 1; }
        else if (err[0]) { free(w); w = NULL; }
    }
    if (w && k.clamp_u11) {
        static float clamp_hi = -1.0f, clamp_bhi = -1.0f;
        if (clamp_hi < 0.0f) {
            const char *ce = getenv("DM_VK_FLOAT_BLEND_CLAMP_MAX"); float v = ce ? strtof(ce, NULL) : 16384.0f;
            clamp_hi = (v > 0.0f && v <= 65024.0f) ? v : 16384.0f;
            const char *be = getenv("DM_VK_FLOAT_BLEND_CLAMP_BLEND_MAX"); float bv = be ? strtof(be, NULL) : 1024.0f;
            clamp_bhi = (bv > 0.0f && bv <= clamp_hi) ? bv : (clamp_hi < 1024.0f ? clamp_hi : 1024.0f);
        }
        o = vka_spv_fout_clamp(w, nb / 4, k.clamp_u11, k.clamp_u11_blend, 0, clamp_hi, clamp_bhi, &on, err, sizeof err);
        if (o) { free(w); w = o; nb = on * 4; did_clamp = 1; }
        else if (err[0]) { free(w); w = NULL; }
    }
    if (w && (want_tex || did_pid || did_clamp)) {
        VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = nb, .pCode = w};
        VkResult r = vk.vkCreateShaderModule(V.dev, &ci, NULL, &mod); if (r) { snprintf(err, sizeof err, "vkCreateShaderModule %d", r); mod = VK_NULL_HANDLE; }
    }
    free(w);
    if (want_tex) {
        static _Atomic int n; if (atomic_fetch_add(&n, 1) < 32) {
            if (mod) VLOG("%s shader %016llx: textures at bindings %#llx (uint) / %#llx (int) retyped for the integer texture views bound there (variant %d; their bits read as they are)",
                          stage_name(s->e->stage), (unsigned long long)s->key, (unsigned long long)k.tex_u, (unsigned long long)k.tex_s, k.variant);
            else VRED("%s shader %016llx: textures at bindings %#llx (uint) / %#llx (int) not retyped for their integer texture views: %s; read through float views of the same size, which convert them",
                      stage_name(s->e->stage), (unsigned long long)s->key, (unsigned long long)k.tex_u, (unsigned long long)k.tex_s, err); }
    } else if (did_pid || (!did_clamp && err[0])) {
        static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) {
            if (mod) VLOG("pixel shader %016llx: BuiltIn PrimitiveId moved to flat location %u for emulated mesh shader", (unsigned long long)s->key, (unsigned)(k.prim_id_loc1 - 1));
            else VRED("pixel shader %016llx: BuiltIn PrimitiveId not moved to location %u: %s", (unsigned long long)s->key, (unsigned)(k.prim_id_loc1 - 1), err); }
    } else if (did_clamp || (k.clamp_u11 && err[0])) {
        static _Atomic int n; if (atomic_fetch_add(&n, 1) < 16) {
            if (mod) VLOG("pixel shader %016llx: float outputs %#x (blend %#x) clamped to finite B10G11R11 range (DM_VK_FLOAT_BLEND_CLAMP)", (unsigned long long)s->key, (unsigned)k.clamp_u11, (unsigned)k.clamp_u11_blend);
            else VRED("pixel shader %016llx: float outputs %#x (blend %#x) not clamped: %s", (unsigned long long)s->key, (unsigned)k.clamp_u11, (unsigned)k.clamp_u11_blend, err); }
    }
    pthread_mutex_lock(&g_mu);
    for (struct vka_texmod *x = s->tex; x; x = x->next) if (!memcmp(&x->k, &k, sizeof k)) {
        VkShaderModule had = x->mod; pthread_mutex_unlock(&g_mu);
        if (mod && mod != had) vk.vkDestroyShaderModule(V.dev, mod, NULL);
        return had; }
    struct vka_texmod *v = malloc(sizeof *v);
    if (v) { v->next = s->tex; v->k = k; v->mod = mod; s->tex = v; }
    pthread_mutex_unlock(&g_mu);
    return mod;
}
int vka_shader_fout_retyped(vka_shader *s, uint32_t umask, uint32_t smask) {
    if (s->mod_rebuild) {
        pthread_mutex_lock(&g_mu);
        for (struct vka_vinmod *v = s->fout; v; v = v->next)
            if (v->u == umask && v->s == smask) {
                int retyped = v->mod != VK_NULL_HANDLE;
                pthread_mutex_unlock(&g_mu);
                return retyped;
            }
        pthread_mutex_unlock(&g_mu);
    }
    vka_shader_pin(s);
    VkShaderModule m = vka_shader_fout_module(s, umask, smask);
    int retyped = m && m != vka_shader_module(s, DMSH_VK_MOD_BASE);
    vka_shader_unpin(s);
    return retyped;
}
// A new shader of key from L (not in the table yet)
static vka_shader *make_new(const vka_shlib *L, uint64_t key) {
    vka_shader *s = calloc(1, sizeof *s); if (!s) return NULL;
    s->key = key; s->lib = L;
    const dmsh_vk_entry *e = vka_shlib_find(L, key);
    const char *why = NULL; char err[256] = "";
    if (!e) why = "not in the shader library";
    else {
        s->e = e; s->b = vka_shlib_binds(L, e); s->chash = vka_shlib_entry_hash(L, e);
        why = refusal(L, e);
        const dmsh_vk_module *m = why ? NULL : vka_shlib_module(L, e, DMSH_VK_MOD_BASE);
        if (!why && !m) why = "no base module";
        memset(s->fcomp, 0xf, sizeof s->fcomp);
        if (m && V.memu && (e->stage == DMSH_VK_STAGE_TS || e->stage == DMSH_VK_STAGE_MS)) {}   // drawn through compute: its converted modules are made at its first draw (vka_memu.c)
        else if (m) {
            vka_spv_i64_info i64 = {0}; uint8_t is_pq = 0;
            s->fs_flags = e->stage == DMSH_VK_STAGE_FS ? VKA_FS_F_BAD : 0;
            s->ev_words = compute_word_slot(s, m);
            for (;;) {
                s->mods[DMSH_VK_MOD_BASE] = spv_module_(s, m, key, &why, err, sizeof err,
                    e->stage == DMSH_VK_STAGE_FS && VKA_ENV("DM_VK_FOUT_COMPS", 1) ? s->fcomp : NULL,
                    &i64, &is_pq, &s->fs_flags, &s->vs_fstri, s->vs_fstri_z);
                if (!s->ev_words || s->mods[DMSH_VK_MOD_BASE]) break;
                // Still private. A miss or allocation failure restores both
                // the original descriptor and the original shader together.
                s->ev_words = 0; why = NULL; err[0] = 0; is_pq = 0;
            }
            if (s->ev_words)
                VLOG("EVOLUTION Compute Words %016llx: CBUF %u, %u variants",
                     (unsigned long long)key, s->ev_words, e->mod_count);
            if (!why) {
                s->img_atomic_i64 = (uint8_t)i64.has_img_atomic_i64;
                s->nr64 = (uint8_t)i64.nr64;
                s->is_pq = is_pq;
                if (i64.nr64) {
                    memcpy(s->r64_binds, i64.r64_bindings, (size_t)i64.nr64 * sizeof *s->r64_binds);
                    VLOG("shader %016llx: direct R64_UINT storage image atomic enabled (%d binding%s, first=%u)",
                         (unsigned long long)key, i64.nr64, i64.nr64 == 1 ? "" : "s", s->r64_binds[0]);
                }
            }
        }
        s->mod_rebuild = g_mod_release && s->mods[DMSH_VK_MOD_BASE] != VK_NULL_HANDLE;
        if (!why && e->stage == DMSH_VK_STAGE_GS && VKA_ENV("DM_VK_GS_CLAIM", 1)) {   // memory writes: made once per primitive (vka_spv_gs_claim)
            char e2[256] = ""; s->gs_fx = gs_words(s, NULL, NULL, e2, sizeof e2);
            if (s->gs_fx < 0) VRED("geometry shader %016llx: memory writes not put under a claim (%s): drawn as it is, its writes repeated by the device's runs of each primitive", (unsigned long long)key, e2);
            else if (s->gs_fx) VLOG("geometry shader %016llx: %d memory writes, made by one run per primitive (a claim word per primitive at set 0 binding %d)", (unsigned long long)key, s->gs_fx, VKA_GS_CLAIM_BINDING);
        }
        if (!why && e->c1_len) {   // the c1 bytes: a uniform buffer of their own, made once
            if (vka_static(e->c1_len, V.ub_align, &s->c1)) { memcpy(s->c1.ptr, vka_shlib_c1(L, e), e->c1_len); s->c1_len = e->c1_len; }
            else why = "no static memory for its c1 bytes";
        }
    }
    if (why) {
        s->bad = 1;
        static _Atomic int n; if (atomic_fetch_add(&n, 1) < 64) VRED("shader %016llx (%s): %s; its draws are skipped", (unsigned long long)key, e ? stage_name(e->stage) : "?", why);
    }
    return s;
}
// s into the table under (key, tag, ch), unless another thread put one there meanwhile: then s is undone and that one returned. own: s's own library (a layer shader's), freed with s
static vka_shader *sh_settle(uint64_t key, const vka_shlib *tag, uint64_t ch, vka_shader *s, vka_shlib *own) {
    pthread_mutex_lock(&g_mu);
    shent *h = sh_find(key, tag, ch);
    if (h) { if (s->mods[0]) vk.vkDestroyShaderModule(V.dev, s->mods[0], NULL); free(s); s = h->sh; if (own) { vka_shlib_close(own); free(own); } }
    else sh_put(key, tag, ch, s);
    pthread_mutex_unlock(&g_mu);
    return s->bad ? NULL : s;
}
vka_shader *vka_shader_make(const vka_shlib *L, uint64_t key) {
    pthread_mutex_lock(&g_mu);
    shent *h = sh_find(key, L, 0);
    if (h) { vka_shader *s = h->sh; pthread_mutex_unlock(&g_mu); return s->bad ? NULL : s; }
    pthread_mutex_unlock(&g_mu);
    vka_shader *s = make_new(L, key);
    return s ? sh_settle(key, L, 0, s, NULL) : NULL;
}
// A shader of the run-time layer LY (held by the caller: vka_ly_get): found by key and entry hash, else made from a copy of its entry, so it never points into LY.
// NULL = LY lacks key, the copy failed (logged), or the shader is refused
static vka_shader *layer_make(const vka_shlib *LY, uint64_t key) {
    const dmsh_vk_entry *e = vka_shlib_find(LY, key);
    if (!e) return NULL;
    uint64_t ch = vka_shlib_entry_hash(LY, e);
    pthread_mutex_lock(&g_mu);
    shent *h = sh_find(key, &g_ly_tag, ch);
    if (h) { vka_shader *s = h->sh; pthread_mutex_unlock(&g_mu); return s->bad ? NULL : s; }
    pthread_mutex_unlock(&g_mu);
    char err[256]; vka_shlib *own = calloc(1, sizeof *own);
    if (!own || !vka_shlib_extract(own, LY, e, err, sizeof err)) {
        static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("shader %016llx of the shader layer not copied (%s): its draws are skipped", (unsigned long long)key, own ? err : "out of memory");
        free(own); return NULL;
    }
    vka_shader *s = make_new(own, key);
    if (!s) { vka_shlib_close(own); free(own); return NULL; }
    return sh_settle(key, &g_ly_tag, ch, s, own);
}

// A shader of the game's library (or run-time layer fallback) by key, the library loaded if it is not yet (the prewarm threads, vka_pso.c); NULL = no library, not in either, or refused
int vka_shader_variant_key(uint64_t key) {
    int ok = lib_ready();
    if (!ok || vka_shlib_find(&g_lib, key)) return 0;
    if (vka_shlib_find(&g_lib, key ^ VKA_INST_KEY_XOR)) return 1;
    vka_lyh *LH = vka_ly_get(&g_ly);
    const vka_shlib *LY = LH ? LH->obj : NULL;
    int r = LY && !vka_shlib_find(LY, key) && vka_shlib_find(LY, key ^ VKA_INST_KEY_XOR) != NULL;
    vka_ly_put(&g_ly, LH);
    return r;
}
vka_shader *vka_shader_by_key(uint64_t key) {
    int ok = lib_ready();
    if (!ok) return NULL;
    if (vka_shlib_find(&g_lib, key)) return vka_shader_make(&g_lib, key);
    vka_lyh *LH = vka_ly_get(&g_ly);
    vka_shader *s = (LH && vka_shlib_find(LH->obj, key)) ? layer_make(LH->obj, key) : NULL;
    vka_ly_put(&g_ly, LH);
    if (s) return s;
    if (V.memu) { vka_shader *d = vka_memu_by_key(key); if (d) return d; }   // a task / mesh shader's compute or vertex form (the prewarm list's)
    return NULL;
}
int vka_shader_lib_has(uint64_t key) {
    int ok = lib_ready();
    if (!ok) return 0;
    if (vka_shlib_find(&g_lib, key)) return 1;
    vka_lyh *LH = vka_ly_get(&g_ly);
    int has = LH && vka_shlib_find(LH->obj, key) != NULL;
    vka_ly_put(&g_ly, LH);
    return has;
}
int vka_shader_memu_key(uint64_t key) {
    int ok = lib_ready();
    if (!ok || vka_shlib_find(&g_lib, key)) return 0;
    vka_lyh *LH = vka_ly_get(&g_ly);
    const vka_shlib *LY = LH ? LH->obj : NULL;
    int hit = 0;
    if (!LY || !vka_shlib_find(LY, key)) {
        static const uint64_t tag[] = {
            VKA_MEMU_KEY_CS, VKA_MEMU_KEY_CS ^ VKA_MEMU_KEY_GL, VKA_MEMU_KEY_VS,
            VKA_MEMU_KEY_CS ^ VKA_MEMU_KEY_DIRECT,
            VKA_MEMU_KEY_CS ^ VKA_MEMU_KEY_DIRECT ^ VKA_MEMU_KEY_GL,
        };
        for (unsigned i = 0; i < sizeof(tag) / sizeof(tag[0]) && !hit; i++) {
            if (i >= 3 && !g_astra_mesh) continue;
            const dmsh_vk_entry *e = vka_shlib_find(&g_lib, key ^ tag[i]);
            if (!e && LY) e = vka_shlib_find(LY, key ^ tag[i]);
            if (e && (e->stage == DMSH_VK_STAGE_MS || (i < 3 && e->stage == DMSH_VK_STAGE_TS))) hit = 1;
        }
    }
    vka_ly_put(&g_ly, LH);
    return hit;
}
// The pipeline cache's stamp (vka_pso.c, vka_pckeep.h): key's entry in the game's library or the run-time layer mapped at start (vka_shlib_entry_hash). 0 = not in either, or no library.
uint64_t vka_shader_content(uint64_t key) {
    int ok = lib_ready();
    const dmsh_vk_entry *e = ok ? vka_shlib_find(&g_lib, key) : NULL;
    if (e || !ok) return e ? vka_shlib_entry_hash(&g_lib, e) : 0;
    vka_lyh *LH = vka_ly_get(&g_ly); const vka_shlib *LY = LH ? LH->obj : NULL;
    e = LY ? vka_shlib_find(LY, key) : NULL;
    uint64_t h = e ? vka_shlib_entry_hash(LY, e) : 0;
    vka_ly_put(&g_ly, LH);
    return h;
}
// The shaders of the game's library and run-time layer this run made (refused ones and instanced variants left out), with their entry hashes: malloc'd, *n of them (NULL, 0 = none).
vka_pck_ent *vka_shader_made(size_t *n) {
    *n = 0;
    pthread_mutex_lock(&g_mu);
    vka_pck_ent *out = g_lib_state > 0 && g_shn ? malloc(g_shn * sizeof *out) : NULL;
    for (size_t i = 0; out && i < g_shcap; i++) {
        const shent *h = &g_sh[i];
        if (h->sh && (h->lib == &g_lib || h->lib == &g_ly_tag) && !h->sh->bad && h->sh->e && h->sh->e->key == h->key && h->sh->chash) out[(*n)++] = (vka_pck_ent){h->key, h->sh->chash};
    }
    pthread_mutex_unlock(&g_mu);
    return out;
}

// Every shader of a library through the device's compiler: each module made, each stage's set-0 layout made, each compute shader's pipeline built (graphics pipelines need
// a pair and state, so vertex and pixel shaders stop at the module and layout). DM_VK_SHLIB_CHECK=1 runs it when the game's library loads; the selftest runs it on DM_VK_SHLIB.
// Returns the number of failures; one log line per failure kind and a summary
int vka_shlib_check_all(const vka_shlib *L) {
    unsigned n = L->h->entry_count, made = 0, refused = 0, nolayout = 0, cs = 0, csfail = 0; uint64_t t0 = now_ns();
    for (unsigned i = 0; i < n; i++) {
        const dmsh_vk_entry *e = &L->ent[i];
        vka_shader *s = vka_shader_make(L, e->key);
        if (!s) { refused++; continue; }
        made++;
        vka_shader_pin(s);
        for (int v = 1; v <= DMSH_VK_MOD_SHUFFLE_LDS; v++)   // the variants through the compiler too (counted as failures); not the shuffle module of a one-lane shader (cs_variant)
            if (vka_shlib_module(L, e, v) && !(v == DMSH_VK_MOD_SHUFFLE_LDS && e->stage == DMSH_VK_STAGE_CS && one_lane_pick_base(s)) && !vka_shader_module(s, v)) nolayout++;
        vka_shader_unpin(s);
        vka_shader *sh[VKA_NSTAGE] = {0}; int st = vka_nvn_stage(e->stage); if (st < 0) { nolayout++; continue; } sh[st] = s;
        vka_layout lay;
        if (!vka_layout_of(sh, st == 5, &lay)) { nolayout++; continue; }
        if (st == 5) { uint64_t t = now_ns(); cs++; if (!vka_cs_pipeline(s, &lay)) csfail++;
                       if (cs <= 3 || cs % 25 == 0) VLOG("shader library check: compute pipeline %u (%016llx) %.0f ms; %u / %u shaders", cs, (unsigned long long)e->key, (now_ns() - t) / 1e6, i + 1, n); }
        if ((i + 1) % 2000 == 0) VLOG("shader library check: %u / %u shaders, %.1f s", i + 1, n, (now_ns() - t0) / 1e9);
    }
    VLOG("shader library check: %u shaders, %u modules made, %u refused, %u without a layout, %u compute pipelines (%u failed), %.1f s",
         n, made, refused, nolayout, cs, csfail, (now_ns() - t0) / 1e9);
    vka_pso_save(1);
    return (int)(nolayout + csfail);
}

// ---------- Programs ----------
// By serial (a new serial at every nvnProgramSetShaders; mtl_prog_release drops it): the program's stage keys resolved to shaders, each at the NVN stage its entry names
typedef struct { uint64_t serial; vka_progsh ps; } prent;
static prent *g_pr; static size_t g_prcap, g_prn;
static prent *pr_find(uint64_t s) {
    if (!g_prcap) return NULL;
    for (size_t i = hslot(s, g_prcap);; i = (i + 1) & (g_prcap - 1)) { if (!g_pr[i].serial) return NULL; if (g_pr[i].serial == s) return &g_pr[i]; }
}
static void pr_put(uint64_t s, const vka_progsh *ps) {
    prent *e = pr_find(s); if (e) { e->ps = *ps; return; }
    if (2 * (g_prn + 1) > g_prcap) {
        size_t nc = g_prcap ? 2 * g_prcap : 1024; prent *n = calloc(nc, sizeof *n);
        for (size_t i = 0; i < g_prcap; i++) if (g_pr[i].serial && g_pr[i].serial != ~0ull) { size_t j = hslot(g_pr[i].serial, nc); while (n[j].serial) j = (j + 1) & (nc - 1); n[j] = g_pr[i]; }
        free(g_pr); g_pr = n; g_prcap = nc; size_t live = 0; for (size_t i = 0; i < nc; i++) live += n[i].serial != 0; g_prn = live;
    }
    size_t j = hslot(s, g_prcap); while (g_pr[j].serial && g_pr[j].serial != ~0ull) j = (j + 1) & (g_prcap - 1);
    if (!g_pr[j].serial) g_prn++;
    g_pr[j] = (prent){s, *ps};
}
void vka_prog_put(uint64_t serial, const vka_progsh *ps) { pthread_mutex_lock(&g_mu); pr_put(serial, ps); pthread_mutex_unlock(&g_mu); }
void mtl_prog_release(prog_t *p) {
    if (!p || !p->serial) return;
    pthread_mutex_lock(&g_mu); prent *e = pr_find(p->serial); if (e) { e->serial = ~0ull; memset(&e->ps, 0, sizeof e->ps); } pthread_mutex_unlock(&g_mu);   // a tombstone
}
void mtl_prog_prefetch(const prog_t *p) { (void)p; }   // modules are made at the program's first draw (vka_prog_shaders)

static int mem_read(uint64_t addr, void *out, size_t n) {
    if (vka_addr(addr, n, NULL, NULL, NULL)) { memcpy(out, (const void *)(uintptr_t)addr, n); return 1; }
    return !plat_mem_read(addr, out, n);
}

// A shader the library lacks, noted once per key: one `[shaders-missing] <key><TAB><stage>` log line (the game's log carries it, so a log attached to an issue carries the list)
// and a row of $DM_TEMP/missing_shaders.tsv (rows key<TAB>stage, as shader_seen.tsv; kept across runs, each key once). The stage is read from the shader as shader_split.py
// does (nvn2_stage, sph_stage; "?" when the code cannot be read): NVN2 control +0x56 says compute / task / mesh, else the code's SPH type; a Maxwell compute area has a header.
// Nothing leaves the phone: the file is the player's to attach (android/SHADERS.md "Shaders the library lacks")
static const char *miss_stage(const prog_t *p, unsigned i) {
    const uint8_t *c = nvn_prog_ctl(p, i);   // (the guest's section is valid only inside nvnProgramSetShaders: the host's copy of an NVN2 one)
    if (!c) return "?";
    static const char *by[8] = {NULL, NULL, NULL, NULL, NULL, "compute", "task", "mesh"}; uint8_t b = c[0x56];
    if (b < 8 && by[b]) return by[b];
    uint8_t w[4];
    if (!p->sd[i].data || !mem_read(p->sd[i].data, w, 4)) return "?";   // NVN2: the SPH's word 0 starts the code area
    uint32_t sw; memcpy(&sw, w, 4);
    unsigned ty = sw >> 10 & 0xf;
    if (ty == 0 && (sw & 0x1f) == 1) return "vertex";
    static const char *g[6] = {NULL, "vertex", "hull", "domain", "geometry", "pixel"};
    return ty < 6 && g[ty] ? g[ty] : "?";
}
#define PROG_CTL_LEN_HOST 0xd8   // (hle_nvn.c PROG_CTL_LEN)
#define MISS_CAP 16384   // keys noted per run (open addressing, power of two, twice the keys)
static uint64_t g_miss[2 * MISS_CAP]; static unsigned g_miss_n; static int g_miss_init; static char g_miss_path[1024];
static unsigned miss_slot(uint64_t k) { return (unsigned)((k * 0x9E3779B97F4A7C15ull) >> 40) & (2 * MISS_CAP - 1); }
static int miss_add(uint64_t k) {   // 1 = new
    unsigned i = miss_slot(k); while (g_miss[i]) { if (g_miss[i] == k) return 0; i = (i + 1) & (2 * MISS_CAP - 1); }
    if (g_miss_n >= MISS_CAP) return 0;
    g_miss[i] = k; g_miss_n++; return 1;
}
static int miss_note(const prog_t *p, unsigned i, uint64_t key) {   // 1 = a key not noted before
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    if (!key) return 0;   // (0 is the empty slot)
    int isnew;
    pthread_mutex_lock(&mu);
    if (!g_miss_init) {   // the file's rows from earlier runs count as noted (no second row), and are not logged again
        g_miss_init = 1; const char *t = getenv("DM_TEMP");
        if (t && *t) { snprintf(g_miss_path, sizeof g_miss_path, "%s/missing_shaders.tsv", t);
            FILE *f = fopen(g_miss_path, "r"); char ln[128];
            while (f && fgets(ln, sizeof ln, f)) { if (ln[0] == '#' || strlen(ln) < 16) continue; char *e; uint64_t k = strtoull(ln, &e, 16); if (e == ln + 16 && k) miss_add(k); }
            if (f) fclose(f); }
    }
    if ((isnew = miss_add(key))) {
        const char *st = miss_stage(p, i);
        LOG("[shaders-missing] %016llx\t%s", (unsigned long long)key, st);
        if (g_miss_path[0]) {
            int fresh = access(g_miss_path, F_OK); FILE *f = fopen(g_miss_path, "a");
            if (f) { if (fresh) fputs("# Shaders this game asked for that its shader library lacks (rows key<TAB>stage, as shader_seen.tsv). Attach this file to an issue: it is only ever sent by you.\n", f);
                     fprintf(f, "%016llx\t%s\n", (unsigned long long)key, st); fclose(f); }
        }
    }
    pthread_mutex_unlock(&mu);
    return isnew;
}

// ---- The run-time layer (android/SHADERS.md "Shaders the library lacks"): a second, small library of the shaders the game asked for and the prepared one lacks, made while
// the game runs by the app's packer (dm/gfx/tools/shader_layer.py) in $DM_TEMP/shader_layer/. Requests: for a program with a shader the library lacks, each stage's control section
// (nvn_prog_ctl) and code as req/<key>.ctl and .code (.ctl last: it says the pair is whole), and the program's (vertex, pixel) pairs as req/pairs.tsv. The layer is
// lib/v-<DMSH_VK_CHAIN>/dmsh_vk.lib, polled once a second (vka_layer_poll, from the present path). A new layer is a new mapping; the one it replaces is unmapped as soon as
// no lookup holds it (g_ly, vka_layerreq.h), which frees the disk space of the file the packer replaced: a shader made from a layer keeps a copy of its entry (layer_make,
// vka_shlib_extract) and is found again by key and entry hash, so a rebuilt layer whose entry is unchanged gives the same shader, modules and pipelines. DM_VK_LAYER=0:
// neither requests nor layer; the draws of a missing shader stay skipped. The prepared library is never changed, and an entry it has wins over the layer's.
// DM_VK_LAYER_DROP=<n> (a test): the prepared library is taken to lack the keys whose value mod 1000 is below n, so the layer's whole path runs on a game that lacks nothing
static const dmsh_vk_entry *main_find(uint64_t key) {
    static int drop = -1; if (drop < 0) { const char *e = getenv("DM_VK_LAYER_DROP"); drop = e ? atoi(e) : 0; }
    const dmsh_vk_entry *en = vka_shlib_find(&g_lib, key);
    return en && drop > 0 && (int)(key % 1000) < drop ? NULL : en;
}
// DM_VK_LAYER_DIR=<folder> (restart): the layer's folder instead of $DM_TEMP/shader_layer (the launcher may keep it in the pack, past the game's temp files being cleared)
static const char *layer_root(void) {
    static char root[1024]; static int init;
    if (!init) { init = 1; vka_layer_root_of(root, sizeof root, getenv("DM_VK_LAYER_DIR"), getenv("DM_TEMP"), VKA_ENV("DM_VK_LAYER", 1) != 0); }
    return root[0] ? root : NULL;
}
unsigned vka_layer_gen(void) { return atomic_load(&g_layer_gen); }
int vka_layer_on(void) { return layer_root() != NULL; }   // the run-time layer can supply missing shaders (the skipped-work notice counts them only when it cannot: vka_draw.c SKIP_COUNT)
// The requests (vka_layerreq.h): each key once a run (g_req) and each (vertex, pixel) pair once (g_pairs), the stages' control sections and code copied here and written
// by the writer thread, so the program's first draw (the submit thread) does no file work. A key or pair is marked when its request is queued and unmarked when the writer
// could not write it (req_unwritten: the disk full, the folder removed by Storage while the game runs); a request the queue refuses (full: 256 requests or 64 MB waiting)
// leaves its keys and pairs unmarked. Either way the programs that lack a shader are resolved again (req_retry: at the next poll once the queue has room after a refusal;
// after a write failure 1 s later, the wait doubling up to 64 s while writes keep failing), so they ask again. g_req holds VKA_KEYSET_CAP keys: past that a key is not
// marked, and a stage whose request file is there already is not copied again (one stat)
static vka_keyset g_req, g_pairs; static pthread_mutex_t g_req_mu = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int g_req_refused, g_req_failed; static time_t g_req_retry_at; static int g_req_wait = 1; static unsigned long long g_req_written;
static void req_unwritten(void *ctx, int pair, uint64_t a, uint64_t b, int err) {
    (void)ctx;
    pthread_mutex_lock(&g_req_mu); vka_keyset_del(pair ? &g_pairs : &g_req, pair ? vka_lreq_pair_id(a, b) : a); pthread_mutex_unlock(&g_req_mu);
    atomic_store(&g_req_failed, 1);
    static _Atomic unsigned n; unsigned k = atomic_fetch_add(&n, 1);
    if (k < 16) {
        if (pair) VRED("shader layer request pair %016llx %016llx not written: %s (asked again later)", (unsigned long long)a, (unsigned long long)b, strerror(err));
        else VRED("shader layer request %016llx not written: %s (asked again later)", (unsigned long long)a, strerror(err));
    } else if (k == 16) VRED("shader layer requests: more not written, not logged");
}
static vka_lrq g_lrq = {.mu = PTHREAD_MUTEX_INITIALIZER, .cv = PTHREAD_COND_INITIALIZER, .idle = PTHREAD_COND_INITIALIZER, .max_n = 256, .max_bytes = 64u << 20, .unwritten = req_unwritten};
// A program that lacks a shader or takes one from the layer (LY: held by the caller, or NULL): each of its stages the layer lacks (not asked for this run yet), and its pairs
static void layer_request(const prog_t *p, const vka_shlib *LY) {
    const char *root = layer_root(); if (!root) return;
    vka_lreq *r = calloc(1, sizeof *r); if (!r) return;
    uint64_t kk[6] = {0}; const char *st[6] = {0};
    pthread_mutex_lock(&g_req_mu);
    for (unsigned i = 0; i < p->nstage && i < 6; i++) {
        const uint8_t *ctl = nvn_prog_ctl(p, i); uint8_t md[8]; uint32_t nctl = 0, ncode = 0;
        if (!ctl || !prog_key(p, i, md)) continue;
        kk[i] = vka_shlib_key(md); st[i] = miss_stage(p, i);
        if ((LY && vka_shlib_find(LY, kk[i])) || vka_keyset_has(&g_req, kk[i])) continue;
        if (g_req.n >= VKA_KEYSET_CAP) {   // (not marked any more: the request file says it was asked for)
            VRED_ONCE("shader layer: %u shaders asked for this run, more than the key set holds; a request on disk is not copied again (one stat a stage)", g_req.n);
            char f[1200]; snprintf(f, sizeof f, "%s/req/%016llx.ctl", root, (unsigned long long)kk[i]);
            if (!access(f, F_OK)) continue;
        }
        nvn_ctl_lens(ctl, &nctl, &ncode);
        if (!p->sd[i].data || !ncode || ncode >= (1u << 24)) continue;
        void *code = malloc(ncode); if (!code) continue;
        if (mem_read(p->sd[i].data, code, ncode)) vka_lreq_add(r, kk[i], ctl, PROG_CTL_LEN_HOST, code, ncode);
        free(code);
    }
    for (unsigned a = 0; a < 6; a++) for (unsigned b = 0; b < 6; b++) {   // (pairs already recorded this run: not again)
        if (!kk[a] || !kk[b] || !st[a] || !st[b]) continue;
        int okp = ((!strcmp(st[a], "vertex") || !strcmp(st[a], "mesh")) && !strcmp(st[b], "pixel")) || (!strcmp(st[a], "task") && !strcmp(st[b], "mesh"));
        if (okp && !vka_keyset_has(&g_pairs, vka_lreq_pair_id(kk[a], kk[b]))) vka_lreq_pair(r, kk[a], kk[b]);
    }
    uint64_t ks[VKA_LREQ_STAGES], pv[VKA_LREQ_STAGES * VKA_LREQ_STAGES], pp[VKA_LREQ_STAGES * VKA_LREQ_STAGES]; unsigned nk = r->ns, np = r->np;
    for (unsigned i = 0; i < nk; i++) ks[i] = r->st[i].key;
    for (unsigned i = 0; i < np; i++) { pv[i] = r->pr[i].vs; pp[i] = r->pr[i].ps; }
    if ((nk || np) && vka_lrq_push(&g_lrq, root, r)) {   // (r is the writer's now)
        for (unsigned i = 0; i < nk; i++) vka_keyset_add(&g_req, ks[i]);
        for (unsigned i = 0; i < np; i++) vka_keyset_add(&g_pairs, vka_lreq_pair_id(pv[i], pp[i]));
        r = NULL;
    } else if (nk || np) {
        atomic_store(&g_req_refused, 1);
        static _Atomic int n; if (atomic_fetch_add(&n, 1) < 4) VRED("shader layer: the request queue is full; the program's %u shaders and %u pairs are asked for again once it has room", nk, np);
    }
    pthread_mutex_unlock(&g_req_mu);
    vka_lreq_free(r);
}
// The cached programs that lacked a shader resolved again (they are asked for again, or take the layer's shaders): vka_draw.c's g_pm follows vka_layer_gen. g_mu held
static void missing_stale(void) {
    for (size_t i = 0; i < g_prcap; i++) if (g_pr[i].serial && g_pr[i].serial != ~0ull && (g_pr[i].ps.bad & VKA_BAD_MISSING)) { g_pr[i].serial = ~0ull; memset(&g_pr[i].ps, 0, sizeof g_pr[i].ps); }
    atomic_fetch_add(&g_layer_gen, 1);
}
// A layer file that changed, mapped as a new layer; the programs whose draws were skipped for a missing shader are resolved again. g_mu held (or lib_load's first call).
// A layer built for other translator answers than the main library's (its subgroup size: sg_plan ran for the main one's), or for storage buffers this device cannot bind, is refused
static void layer_map(const char *root) {
    if (!root || g_lib_state <= 0) return;
    char path[1200]; struct stat sb;
    snprintf(path, sizeof path, "%s/lib/" DMSH_VK_DIR_PREFIX "%s/" DMSH_VK_LIB_FILE, root, DMSH_VK_CHAIN);
    if (stat(path, &sb) || (sb.st_mtime == g_layer_mt && sb.st_size == g_layer_sz)) return;
    g_layer_mt = sb.st_mtime; g_layer_sz = sb.st_size;
    vka_shlib *n = calloc(1, sizeof *n); char err[256];
    if (n && vka_shlib_open(n, path, DMSH_CHAIN, DMSH_VK_CHAIN, DM_GAME_ID, DMSH_VK_ABI, err, sizeof err)) {
        unsigned lsg = n->h->subgroup_size ? n->h->subgroup_size : 32, msg = g_lib.h->subgroup_size ? g_lib.h->subgroup_size : 32, lsa = n->h->ssbo_align;
        if (lsg != msg || (lsa && (lsa % V.sb_align))) {
            VRED("shader layer %s not used: built for %u-lane subgroups and storage buffers at %u, the shader library for %u-lane subgroups, the device's storage buffers at %llu",
                 path, lsg, lsa ? lsa : 1, msg, (unsigned long long)V.sb_align);
            vka_shlib_close(n); free(n); return;
        }
        unsigned cnt = n->h->entry_count;
        if (!vka_ly_set(&g_ly, n)) { VRED("shader layer %s not used: out of memory", path); vka_shlib_close(n); free(n); return; }
        g_layer_n = cnt;
        missing_stale();
        pthread_mutex_lock(&g_ly.mu); unsigned live = g_ly.live; unsigned long long dropped = g_ly.dropped; pthread_mutex_unlock(&g_ly.mu);
        uint64_t lgen = atomic_load(&g_layer_gen);
        VLOG("shader layer %s: %u shaders, %u modules (gen %llu, vk_chain %.16s, inputs %.16s, %llu B; %u layer mapping%s, %llu replaced ones unmapped)",
             path, g_layer_n, n->h->mod_count, (unsigned long long)lgen, n->h->vk_chain, n->h->inputs, (unsigned long long)sb.st_size,
             live, live == 1 ? "" : "s", dropped);
    } else { VRED("shader layer %s not used: %s", path, n ? err : "out of memory"); free(n); }
}
// Requests the queue refused or the writer could not write are asked for again (see g_req). g_mu held
static void req_retry(time_t now) {
    unsigned long long w = vka_lrq_written(&g_lrq);
    if (w != g_req_written) { g_req_written = w; g_req_wait = 1; }   // (writes go through again: no more waiting)
    int want = 0;
    if (atomic_load(&g_req_refused) && vka_lrq_room(&g_lrq)) { atomic_store(&g_req_refused, 0); want = 1; }
    if (atomic_load(&g_req_failed)) {
        if (!g_req_retry_at) g_req_retry_at = now + g_req_wait;
        else if (now >= g_req_retry_at) { atomic_store(&g_req_failed, 0); g_req_retry_at = 0; want = 1; if (g_req_wait < 64) g_req_wait *= 2; }
    }
    if (want) missing_stale();
}
// Once a second (the present path)
void vka_layer_poll(void) {
    const char *root = layer_root(); if (!root) return;
    time_t now = time(NULL); if (now == g_layer_polled) return;
    pthread_mutex_lock(&g_mu);
    g_layer_polled = now;
    layer_map(root);
    if (g_lib_state > 0) req_retry(now);
    pthread_mutex_unlock(&g_mu);
}

// A missing compute shader skips its dispatches, whose results later work may read (a wrong picture until the layer has it, never a wait: vka_dispatch returns at once).
// A line for each of the first 32 keys a run, then one at every 1,000th
static void miss_compute(const prog_t *p, unsigned i, uint64_t key) {
    static vka_keyset seen; static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static unsigned nkeys;
    pthread_mutex_lock(&mu); int fresh = vka_keyset_add(&seen, key) == 1; pthread_mutex_unlock(&mu);
    if (!fresh || strcmp(miss_stage(p, i), "compute")) return;
    pthread_mutex_lock(&mu); unsigned k = ++nkeys; pthread_mutex_unlock(&mu);
    if (k > 32) { if (k % 1000 == 0) VRED("compute shaders missing: %u this run (their dispatches skipped; the first 32 logged by key)", k); return; }
    if (layer_root()) VRED("compute shader %016llx missing: its dispatch is skipped until the shader layer has it%s", (unsigned long long)key, k == 32 ? " (the last one logged by key)" : "");
    else VRED("compute shader %016llx missing: its dispatch is skipped (no shader layer: DM_VK_LAYER=0, or neither DM_VK_LAYER_DIR nor DM_TEMP)%s", (unsigned long long)key, k == 32 ? " (the last one logged by key)" : "");
}
int vka_prog_shaders(const prog_t *p, vka_progsh *out) {
    memset(out, 0, sizeof *out);
    if (!p || !p->serial) return 0;
    pthread_mutex_lock(&g_mu); prent *e = pr_find(p->serial); if (e) *out = e->ps; pthread_mutex_unlock(&g_mu);
    if (e) return 1;
    int ok = lib_ready();
    if (!ok) return 0;
    // A program with a shader the prepared library lacks takes its other stages from the layer too, where the layer has them: the layer built the program's vertex shader padded for
    // the program's pixel shader (the requests carry the pairs), which the prepared library's own vertex shader is not. The layer is held (g_ly) while it is looked up in
    // A kept library (g_kept): every program takes the layer's entry of a stage when the layer has one, and asks for the stages it lacks, so the launcher's verify step translates the
    // shaders played, in the background, and compares them with the kept entries; a differing one is then the layer's. Once for a program (cached below), not per draw
    vka_lyh *LH = vka_ly_get(&g_ly); const vka_shlib *LY = LH ? LH->obj : NULL; int ly = g_kept && (LY || layer_root()) ? 1 : 0, missing = 0;
    for (unsigned i = 0; i < p->nstage && i < 6; i++) { uint8_t md[8]; if (prog_key(p, i, md) && !main_find(vka_shlib_key(md))) ly = 1; }
    for (unsigned i = 0; i < p->nstage && i < 6; i++) {   // (a program has at most 6 shaders: hle_nvn.c nvnProgramSetShaders)
        uint8_t md[8];
        if (!prog_key(p, i, md)) continue;
        uint64_t key = vka_shlib_key(md);
        const dmsh_vk_entry *en = ly && LY ? vka_shlib_find(LY, key) : NULL; const vka_shlib *L = LY;
        if (!en) { en = main_find(key); L = &g_lib; }
        if (!en) {
            out->bad |= VKA_BAD_MISSING; missing = 1;
            miss_note(p, i, key);
            miss_compute(p, i, key);
            static _Atomic int n;
            if (atomic_fetch_add(&n, 1) < 32)
                VRED("shader %016llx (program stage %u) is not in the shader library", (unsigned long long)key, i);
            static const char *shd; static int shd_init;
            if (!shd_init) { shd = getenv("DM_NVN_SHDUMP"); shd_init = 1; if (shd && *shd) mkdir(shd, 0777); }
            if (shd && p->sd[i].control) {
                char path[1024]; FILE *f; uint32_t ncode = 0, nctl = 0;
                nvn_ctl_lens(p->sd[i].control, &nctl, &ncode);
                if (nctl == 0x48) nctl = 0xd8;
                snprintf(path, sizeof path, "%s/%016llx.ctl", shd, (unsigned long long)key);
                if ((f = fopen(path, "wb"))) { fwrite(p->sd[i].control, 1, nctl, f); fclose(f); }
                snprintf(path, sizeof path, "%s/%016llx.code", shd, (unsigned long long)key);
                if (p->sd[i].data && ncode && ncode < (1u << 24)) {
                    void *code = malloc(ncode);
                    if (code && mem_read(p->sd[i].data, code, ncode)) {
                        if ((f = fopen(path, "wb"))) { fwrite(code, 1, ncode, f); fclose(f); }
                    }
                    free(code);
                }
            }
            continue;
        }
        int st = vka_nvn_stage(en->stage);
        if (st < 0) { out->bad |= VKA_BAD_MISSING; continue; }   // (vka_shlib_open refuses a stage past DMSH_VK_STAGE_MS)
        if (out->sh[st]) { static _Atomic int n; if (atomic_fetch_add(&n, 1) < 8) VRED("program serial %llu has two %s shaders (%016llx, %016llx): the second is used", (unsigned long long)p->serial, stage_name(en->stage), (unsigned long long)out->sh[st]->key, (unsigned long long)key); }
        out->sh[st] = L == LY ? layer_make(LY, key) : vka_shader_make(L, key);
        if (!out->sh[st]) out->bad |= 1u << st;
    }
    // Request from the run-time layer only when a stage is genuinely missing from g_lib U LY (or when verifying a sampled-keep library),
    // so programs fully covered across a disjoint prepared supplement + played layer do not trigger redundant :pack retranslation.
    if (missing || g_kept) layer_request(p, LY);
    vka_ly_put(&g_ly, LH);
    vka_prog_put(p->serial, out);
    return 1;
}
// A task / mesh shader's base words for its compute form (vka_memu.c): the library's module, with the one-invocation subgroup rewrite where the device's compute stage
// needs it (sg_plan's compute row, not the mesh stage's). malloc'd
uint32_t *vka_shader_memu_words(vka_shader *s, size_t *nb, char *err, size_t errn) {
    const dmsh_vk_module *m = vka_shlib_module(s->lib, s->e, DMSH_VK_MOD_BASE);
    uint32_t *w = m ? shader_words(s, m, nb, err, errn) : NULL;
    if (!m) snprintf(err, errn, "no base module");
    if (w && (s->e->flags & DMSH_VK_F_SUBGROUP)) single_lane(s->key, DMSH_VK_STAGE_CS, &w, nb);
    return w;
}
#endif
