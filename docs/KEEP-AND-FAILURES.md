# KEEP Improvements & Rejected Experiments (NO-GO List)

This catalog documents:
1. Every verified **KEEP** optimization and its exact status in this public open-source export.
2. Every **NO-GO / rejected experiment** tested during PRAGMATA bring-up, with root causes and measured regressions so downstream developers do not repeat dead ends.

---

## Part 1 — KEEP Improvements Inventory

### A. Active in Clean Public Export (`-PnxFsr4Npu=false`, zero private assets)

| Area | Improvement | Status in Export | Summary |
|---|---|---|---|
| **12 GB RAM** | `low_ram_app_pool_mb 6656` (`game.tsv`) | **✅ Active** | Gives RE Engine `3.77 GiB` allocator headroom (`+1 GiB` over `5632 MiB`), eliminating post-boss-1 `nvnMemoryAllocator.cpp:3629` aborts. |
| **12 GB RAM** | Lazy 16 MiB pool placement + file-backed shader pools (`vka_fileback.h`) | **✅ Active** | Prevents upfront physical RAM commitment on pools ≥256 MiB and offloads shader-code pools to storage. |
| **12 GB RAM** | Residency & cold-zone texture pruning (`vka_residency.h`, `vka_texlimit.h`, `vka_tex.c`) | **✅ Active** | `1024 MiB` image cache cap, 300-frame recent-texture protection, batched prune IDs, safe pool-texture finalization lifetime. |
| **12 GB RAM** | `STREAM` + `REEF` + `GIVEBACK_PIPE` (`vka_mem.c`) | **✅ Active** | Parallel 8×512 KiB pool copies on slow bursts, batched nonzero-page return scanning, and safe isolated VBO unbind give-back. |
| **12 GB RAM** | Generational descriptor sets (`vka_poolgen.inc`) | **✅ Active** | Eliminates `vkQueueWaitIdle` descriptor drains without global `VK_EXT_descriptor_buffer`. |
| **MEMU** | Adaptive mesh arena hysteresis (`vka_memu_fit.h`) | **✅ Active** | 1.5× step growth + pressure-aware shrink hysteresis (`-79%` grows, `-74%` shrinks in 20k-submit traces, capped RAM). |
| **MEMU** | `SLIM_PRIMID`, `INTERLEAVED_V4`, `CS_VEC4`, `GATHER_INDIRECT`, `WAVE64` (`vka_memu*.c`) | **✅ Active** | Indexed mesh draws without unused `PrimitiveId`, 128-bit vectorized arena loads/stores, dual-meshlet Wave64 opt-in. |
| **Shaders (Generic C)** | `DM_VK_SBUF_VEC_GEN=3` (`vka_spvpatch.c`) | **✅ Active** | Generic C pass enabling 4× StorageBuffer vectorization on Turnip IR3 across VS, large FS, and MEMU shaders (0 game shader bytes). |
| **Shaders (Generic C)** | `ASTRA_TXD_ALL` (`vka_astra_txd_all.h`) | **✅ Active** | General Ampere TXD Grad `(ux,uy),(vx,vy) → (ux,vx),(uy,vy)` de-interleaving via SSA-local `OpVectorShuffle` (0 IR3 cost). |
| **Shaders (Generic C)** | `GMEM_DIRECT` (+ `nocache=2`), `PSB_PTR_CHAIN`, `MAT_DEFER`, `PQ_GUARD_SPLIT`, `PQ_IDLE_CAP`, `HOIST_IMG_SIZE`, `POOL_FB` | **✅ Active** | Generic SPIR-V passes improving global-memory addressing, material load sinking, and persistent-queue loop stability. |
| **Shaders (Offset/Hash Tables)** | `ASTRA_VS`, `ASTRA_SKIN`, `ASTRA_FIELDS`, `ASTRA_MATERIAL`, `ASTRA_TXD`, `ASTRA_QUAD_LOD` | **✅ Active** | SHA-256 + integer word-offset recipes only (`0` game SPIR-V instructions embedded; scoped to PRAGMATA v196608 hashes). |
| **CPU / Dirty Tracking** | `VELOCITY R4` + `SPAN` + `MAPS` + `PATCH` + `QUIET` + `FAST` + `SPARSE` (`nvn_dirty.c`) | **✅ Active** | Snapshot-cached `/proc/self/maps` (`-99.8%` reads) and ~12.8× faster sparse texture dirty scans, TSan clean. |
| **CPU / Host** | `HARBOR` (4-row texture upload decode), `RAY` (selective timestamp reset), `TIDE` + `POWER` (encoder idle waits), `RE Engine Mobile` (`prg_re_config.c`), `CAM_SYNC`, `21:9` aspect (`prg_wide.c`), `DS_STORE_NONE`, `VRS 2×1` | **✅ Active** | Lower CPU/GPU overhead and clean 30 FPS pacing controls. |
| **Presentation** | `GLIDE` / `PRESENT_SYNC` / `LOWLAG` / `PREWAIT` / `GRID_ANCHOR` (`vka_present.c`) | **✅ Active** | Unlocks present submission during FrameGen prewait and stabilizes display frame pacing. |
| **Upscalers (OSS)** | **GSR2** (`NEXT V5 2-pass`, `Classic`, `Clean-HDR`, `Fused Fast Path`), **FSR 3.1**, **FSR 1**, **SGSR 1**, **Texture Detail (`-0.5 LOD`)** | **✅ Active** | Full built-in upscaler suite requiring zero proprietary NPU/DLL files. |
| **GPU Driver** | **PRG Turnip** (`turnip-driver/prg-turnip-a830.patch`, Mesa `db6c407`) | **✅ Active** | Adreno 830 bindless VBO, LRZ fixes, bounded CS BO retention, `QCTDD11454083`, opt-in `QCTDD10982019`; recognized by `vka_shader.c`. |

### B. Source Included, Requires External Dependencies (or Porting to GSR2)

| Improvement | Source Location | Requirement |
|---|---|---|
| **FSR 4.1.1 NPU** (`PULSE`, `BREEZE`, `COAST`, `ASYNC`, `RCAS`, `SKIP_X0`, `CIVAC 2-thread`, `POWER R2`) | `vka_fsr4.c`, `vka_fsr4_qnn.c`, `vka_fsr4_qnn.h` | Build with `-PnxFsr4Npu=true -PnxFsr4AssetsDir=<dir>` supplying Qualcomm QNN HTP v79 runtime + P21/P26 graphs (SM8750 only). |
| **Live RE Engine DRS v3.1** (`Off` / `Balanced` / `Combat 448×252`, up to Ultra `960×540`) | `prg_render_scale.c`, `astra_drs.h`, `vka_fsr4.c` | Currently wired to `FSR4 P26-720/P26-1080`; can be adapted to GSR2 by devs. |
| **Native Vulkan Compute FrameGen ×2** (`DUET`, `DUET HD`, `FG GUARD`, HUD separation) | `vka_framegen.c`, `vka_fgui.c`, `astra_native.inc`, `fgui/native/*.comp` | Original MIT compute shaders (no `Lossless.dll`), currently wired to `FSR4 P26-720/1080`. |
| **Classic LSFG** | `dm/gfx/vk_android/lsfg/` (GPL-3.0-or-later) | User-supplied `Lossless.dll`. |

### C. Excluded from Public Export (Stubbed to Avoid Redistributing Derived Shader Blobs)

| Excluded Files | What They Did Privately | Clean Path for Downstream Devs |
|---|---|---|
| **23 `vka_ev_*.inc` files** (stubbed in `vka_evolution.h`) | Offline per-shader SPIR-V delta patches for specific PRAGMATA compute/graphics shaders (`sbufvec`, `words`, `csburst`, `matchall`, `material`, `gbuffer`, `stream`, `reuse`, `vertex`, `leader`, `vtile`, `mexport`, `wave`, `ldspack`, `wgfence`, `wgfext`, `shflopt`, `shflnat`, `visbuf_fskip`, `stride`, `stride_ext`, `warp`, `raster_span`). | Expand generic C passes (`vka_spv_sbuf_vec.c`, generic CFG workgroup barrier narrowing, generic Wave64 subgroup lowering in `InstEmitWarp.cs` / `vk_android_spv.py`) or regenerate locally from user's own `dmsh_vk.lib`. |
| **`vka_astra_k2.inc`** (stubbed in `vka_astra_k2_multi.h`) | Tiled multi-res K2 compute SPIR-V derived from bundled P26 pass-28 binary. | Unused without NPU; with user-supplied NPU assets, `vka_fsr4.c` cleanly uses the stock K2 pass from the user's asset bundle. |

---

## Part 2 — Rejected Experiments (NO-GO List — Do Not Repeat)

| Experiment | Verdict | Root Cause & Measured Evidence |
|---|---|---|
| **`DM_VK_FSR4_GRAPH=2` (`P26-900`)** | **❌ NO-GO (Removed from UI)** | Caused deterministic `VK_ERROR_DEVICE_LOST` on Adreno 830 / HTP v79. Always use `P26-720` (`3`) or `P26-1080` (`1`). |
| **BioSensor MK-V Turnip (native AQE Mesh Shaders)** | **❌ NO-GO** | Although `AQE_DISPATCH_MESH` / `INDIRECT` execute on Adreno 830 and pass 112 GiB `GMEM_DIRECT`, the driver reports `subgroupSupportedStages = 0x3f` (missing `TASK 0x40 \| MESH 0x80`). This forces 4 mesh shaders to degrade to 1-lane subgroups, producing diagonal image distortion and `DEVICE_LOST` at ~107 s while disabling all `PRG Turnip` / `CAND99-RAM` shader optimizations. |
| **Turnip `tu_allow_concurrent_binning=true`** | **❌ NO-GO** | Activates live on `PRG Turnip` / `CAND99-RAM`, but introduces visible screen flickering in PRAGMATA. |
| **`DM_VK_SPV_PQ_DONT_UNROLL=1` (Persistent Queue `DontUnroll`)** | **❌ NO-GO (Keep `=0`)** | Despite raising Adreno 830 occupancy `6→8 waves/core` offline on `251426e9` and `12a52b68`, physical A/B `GPUPROF=20` proved `251426e9` regressed (`1.797 → 1.887 ms`, `+0.090 ms`, total compute `+0.24 ms`) because `251426e9` only launches 24 workgroups and is not occupancy-bound. |
| **`DM_VK_ASTRA_RASTER_SPAN=1` (Soft-raster row early-exit)** | **❌ NO-GO (Keep `=0`)** | Mathematically bit-exact, but RE Engine's micro-triangles caused net regression on silicon (`26166d37 + 3bc957e2`: `2.74–2.82 → 2.89 ms`). |
| **`DM_VK_ASTRA_MESH=1 + DM_VK_ASTRA_RESERVE=1` (CAND84)** | **❌ NO-GO (Keep `=0`)** | Regressed MEMU time from `4.34 → 5.72 ms` (`+1.38 ms`) in combat and caused a shelter freeze. |
| **`ASTRA STREAM BARKEEP` (R1 & R2 intra-pass `0x800` barrier keep)** | **❌ NO-GO (Rolled back)** | PRAGMATA's intra-pass NVN2 barriers carry bit `0x800`; keeping them saved render passes, but real target reads (`late tex=38.0`) prevented any GPU gain (`41.5 ms` unchanged) while more than doubling `vka_memu_n_splits` (`300 → 669..1,224`). |
| **`DM_VK_ASTRA_FLOOR=1` (Adaptive KGSL GPU clock release)** | **❌ NO-GO (Keep `=0`)** | Dropping KGSL floor frequency did not show reliable thermal savings and risked sudden frame-time spikes on scene transitions. |
| **`ASYNC_GIVEBACK`, `X RAM`, `PFOPS`** | **❌ NO-GO (Keep off)** | Unsafe memory lifetime / diagnostic overhead; synchronous `GIVEBACK_PIPE` (isolated VBO unbinds only) + `STREAM` + `REEF` replaced them safely. |
| **`low_ram_app_pool_mb 5632`** | **❌ NO-GO** | Leaves only `2.77 GiB` for RE Engine's allocator; aborts deterministically at `nvnMemoryAllocator.cpp:3629` after the first boss. |
| **`DM_VK_VRS=1` (2×1 VRS) at low 720p internal resolutions** | **⚠️ Caution** | Causes visible blocky pixelation on character skin/legs at `640×360`–`704×396`. Keep `VRS=0` in 720p (30 FPS already has headroom); reserve `VRS=1` for heavy 864p scenes if needed. |
| **`DM_VK_BINDLESS_DESC_BUF=1` + `DM_VK_POOL_SET_GENERATIONS=1`** | **❌ Incompatible** | Mutually exclusive (enforced automatically by `PragmataGraphics.java`). |
| **`DM_VK_GSR2_FUSED=1` with `DM_VK_DLSS_SHARP > 0`** | **❌ Incompatible** | Fused Fast Path skips the RCAS pass and requires sharpness = 0 (enforced automatically by `PragmataGraphics.java`). |
| **`DM_VK_SPV_TG_FENCE_NARROW=1` & `DM_VK_SPV_PQ_ATOMIC_REL=1`** | **⚠️ Unproven (Default `=0`)** | Require formal proof that no cross-workgroup memory dependency is broken; left OFF by default with isolated `.c*` PSO cache suffixes. |
