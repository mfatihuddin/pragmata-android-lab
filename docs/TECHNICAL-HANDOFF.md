# Technical Handoff — PRAGMATA Android Lab

This document distills the architectural problems solved during PRAGMATA (`0400C76024710000`, Switch 2 update `v196608`, RE Engine, SDK 20.5.15, NVN2) Android bring-up and optimization on a 12 GB RAM Snapdragon 8 Elite (SM8750 / Adreno 830) device.

> [!NOTE]
> All local paths, device serials, private signing keys, raw logs, and game-derived shader blobs have been stripped. See [`KEEP-AND-FAILURES.md`](KEEP-AND-FAILURES.md) for the full KEEP / NO-GO catalog and [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for what is active in the clean public build versus private SM8750 NPU runs.

---

## 1. Memory Architecture & 12 GB RAM Stability

### Why stock settings OOM on 12 GB Android devices
- PRAGMATA targets Switch 2's 9 GiB `app_pool` (`0x240000000`) and reserves >38 GiB of virtual address space within the first 15 s of `nnMain` (including a 32 GiB reservation and a 6.27 GiB reservation). The profile therefore sets a 64 GiB Android alias layout (`mem_reserve 0x1200000000`, `mem_alias 0x1000000000` in `dm/games/0400C76024710000/game.tsv`).
- Internally, RE Engine computes its `nvnMemoryAllocator` budget **once at startup** as `TotalMemorySize - 2.73 GiB`.
- Reporting `5632 MiB` left only `2.77 GiB` (~`2.71 GiB` active + ~`312 MiB` file-backed shader pools), causing a deterministic abort at `nvnMemoryAllocator.cpp:3629` during a `72 MiB` (`18 × 4 MiB`) double-buffered atlas resize after the first boss.
- Setting **`low_ram_app_pool_mb 6656`** provides `3.77 GiB` (`+1024 MiB` / `+256` blocks headroom) while keeping the full 9 GiB virtual backing pool available for auto-lift within 64 MiB.

### Host & Driver RAM Mechanisms
- **Lazy pool placement & file-backed shader pools:** `low_ram_place_part_mb 256` places pools ≥256 MiB lazily in 16 MiB granules; `DM_MEM_FILEBACK=1` (`vka_fileback.h`) backs shader-code pools on disk.
- **Image cache cap & residency pruning (`vka_tex.c`, `vka_residency.h`, `vka_texlimit.h`):** `low_ram_img_cache_max_mb 1024`, pressure-aware cold-zone texture pruning, recent-texture protection window (`DM_VK_IMG_WS_FRAMES=300`), batched prune IDs, and safe pool-texture finalization lifetime (`DM_VK_TEX_POOL_LIFETIME`) so upload/replay holders are never freed prematurely.
- **Give-back & streaming (`vka_mem.c`):**
  - **STREAM:** after 2 consecutive slow 4 MiB pool copies (`>=2.5 ms`, `<=8 ms` apart), splits copies into 8 × 512 KiB slices across owner + `vk-giveback` helper.
  - **REEF:** batches nonzero-page scanning on anonymous pool returns.
  - **GIVEBACK_PIPE (`DM_VK_GIVEBACK_PIPE=1`):** preserves strict serial queue ordering while allowing isolated direct VBO unbinds to complete without stalling the host fence wait.
- **Generational descriptor sets (`vka_poolgen.inc`, `DM_VK_POOL_SET_GENERATIONS`):** uses two generational conventional descriptor sets to eliminate `vkQueueWaitIdle` stalls without enabling global `VK_EXT_descriptor_buffer` (which is mutually exclusive).
- **Mesa/Turnip driver RAM retention (`turnip-driver/prg-turnip-a830.patch`):** bounds command-stream BO retention on KGSL and keeps `QCTDD10982019` double-`pvtmem` opt-in (`ANKA_A8XX_DOUBLE_PVTMEM=0` default) to prevent uncontrolled private-memory bloat on 12 GB phones.

---

## 2. Mesh Emulation (MEMU) & Compute Pipeline

- Adreno 830 on upstream Mesa/Turnip lacks usable `VK_EXT_mesh_shader` with full `TASK|MESH` subgroup stage support (see BioSensor MK-V findings in [`KEEP-AND-FAILURES.md`](KEEP-AND-FAILURES.md)).
- PRAGMATA's 539 mesh shaders therefore run through **compute mesh emulation (`vka_memu.c`, `vka_memu_spv.c`, `vka_memu_draw.inc`)** (~4.5 ms/frame in heavy combat).
- Key MEMU & generic SPIR-V optimizations active in this export:
  - **Arena hysteresis (`vka_memu_fit.h`):** 1.5× step growth and pressure-aware shrink hysteresis cut arena grow/shrink thrashing by >73% in 20,000-submit replay traces while keeping peak RAM capped (e.g., 48 MiB in shelter / 160 MiB peak).
  - **Slim PrimitiveId (`DM_VK_MEMU_SLIM_PRIMID`):** omits unused `PrimitiveId` outputs so compatible passes draw indexed instead of expanding triangles.
  - **Vectorized interleaved VS (`DM_VK_MEMU_INTERLEAVED_V4`) & CS stores (`DM_VK_MEMU_CS_VEC4`):** 128-bit arena loads/stores.
  - **Generic StorageBuffer 4× vectorization (`vka_spvpatch.c`, `DM_VK_SBUF_VEC_GEN=3`):** folds word-index arithmetic blocking Turnip IR3 4× vectorization across thousands of VS, large FS, and MEMU shaders without per-game binary patches.
  - **General Ampere TXD Grad de-interleaving (`vka_astra_txd_all.h`):** inserts SSA-local `OpVectorShuffle` to convert NVIDIA's `(ux, uy), (vx, vy)` derivative register layout into SPIR-V's `(ux, vx), (uy, vy)` layout (folds to zero extra IR3 cost in Mesa NIR).
  - **Persistent-queue loop guards (`DM_VK_SPV_PQ_GUARD_SPLIT`, `DM_VK_SPV_PQ_IDLE_CAP`):** prevents inner culling loops from prematurely exhausting outer 4,096-iteration guards and stalling workers.
  - **GMEM direct map (`DM_VK_GMEM_DIRECT`, `DM_VK_GMEM_DIRECT_NOCACHE=2`) + `PSB_PTR_CHAIN` + `MAT_DEFER`:** O(1) read-only global memory helpers and deferred material loads.

---

## 3. CPU Replay, Dirty Tracking & Presentation

- **`nvn_dirty` & sparse tracking (`VELOCITY R4`, `SPAN`, `MAPS`, `PATCH`, `QUIET`, `FAST`, `SPARSE`):**
  - Replaced repeated `/proc/self/maps` rescans and O(N) sparse scans with snapshot-cached interval lookups (`snap_reads` cut by >99% during pool finalization, sparse scans accelerated ~12.8×, zero TSan data races).
- **RE Engine Mobile profiles (`dm/host/android/prg_re_config.c`):**
  - `Original (0)`: installs no hooks.
  - `Optimized (1)`: tunes Meshlet threshold (`3→1`), AO (`256→128`), and shadow LOD (`0→1.0`) — measured ~`-2.3 ms` GPU in open Terradomo with negligible visual impact.
  - `Performance (2)`: adds moderate mobile mesh LOD (`0.65×`) and 768p shadows.
- **Encoder & timestamp efficiency (`vka_enc.c`, `vka_exec.c`):**
  - `TIDE` + `POWER`: lets the encoder thread sleep cleanly between drained submissions instead of spinning hot.
  - `RAY`: resets only used GPU timestamp query entries per retired slot.
- **Presentation pacing (`vka_present.c` — `GLIDE`, `PRESENT_SYNC`, `LOWLAG`, `PREWAIT`, `GRID_ANCHOR`):**
  - Unlocks present submission from queue lock stalls when FrameGen prewait is active, cutting queue-lock pauses and keeping 30→60 presentation latency tight (~30 ms median in endurance runs).
- **Known remaining CPU ceiling:** heavy open City combat bursts (`3,500–3,926` draws/frame) become CPU `vk-replay` bound (~39–40 ms) regardless of GPU resolution scaling.

---

## 4. Upscaling: GSR2 vs. Optional FSR 4.1.1 NPU

### Built-in Open-Source Path (`-PnxFsr4Npu=false`, default)
- **Snapdragon GSR2 (`vka_dlss.c`, `gsr2/`):**
  - Includes **GSR2 NEXT V5 (2-pass)**, **GSR2 Classic (3-pass)**, **Clean-HDR** (suppresses YCoCg/FP16 highlight sparkles and motion disocclusion trails), **Fused Fast Path** (fuses inverse tonemap + sRGB + bilinear alpha when sharpness = 0, saving RCAS pass + barrier), linear HDR history, and efficient edge history filter.
- **AMD FSR 3.1 (`vka_fsr3.c`, `fsr3/`), FSR 1, SGSR 1, Bilinear, Nearest:** all built in with zero external binary assets.

### Optional Clean-Room FSR 4.1.1 NPU Path (`-PnxFsr4Npu=true`, SM8750 / HTP v79 only)
- `vka_fsr4.c`, `vka_fsr4_qnn.c`, and `vka_fsr4_qnn.h` implement zero-copy `AHardwareBuffer`/dmabuf tensor sharing between Vulkan and Qualcomm's Hexagon HTP v79 NPU via `dlopen`/`dlsym` and clean-room QAIRT 2.47 C ABI structs.
- Features in source:
  - **Supported graphs:** `P21-1080` (`0`), `P26-1080` (`1`), `P26-720` (`3`). **`P26-900` (`2`) is removed from the UI due to `DEVICE_LOST`.**
  - **Pipelined execution (`PULSE` / `tl-pipe`), async NPU worker (`ASYNC + ASYNC_COPY`), 2-thread parallel `dc civac`, X0 scratch skip (`-20 MiB` RAM), fused HDR-safe RCAS, and adaptive NPU idle coasting (`BREEZE` / `COAST` / `POWER`).**
  - **Note on K2:** `vka_astra_k2.inc` (offline tiled K2 SPIR-V derived from P26 pass-28) is excluded from this public export; `vka_fsr4.c` automatically falls back to the stock K2 SPIR-V from the user-supplied asset directory.

---

## 5. Live RE Engine DRS (`prg_render_scale.c`, `astra_drs.h`)

- **How it works:** installs two `SIGTRAP` probes (`main+0x14d1528` to discover/expand DLSS scale table entries, and `main+0x44ece04` to inject the active live scale factor) while `DM_VK_ASTRA_DRS=0` installs **zero** probe at `main+0x44ece04`.
- **Signal safety:** uses a non-blocking, lock-free Hans-Boehm C11 atomic-word seqlock (`_Atomic uint32_t g_drs_pub_words[]` + `g_drs_cfg_seq` + `atomic_flag`) with **0 mutexes and 0 `LOG()` calls inside signal handlers** (verified 0 data races under 4-thread TSan stress).
- **Anti-oscillation & lag immunity:**
  - 64-entry `frame_hist` ring rejects the 8-frame delayed GPU timestamps (`mtl_gpu_ms(rframe - 8)`) from the previous resolution after every switch.
  - Strict `pending_confirm` gate waits until RE Engine actually delivers `(rw == target_w && rh == target_h)` (with a 3.0 s timeout resync).
  - Proportional 2-step jumps halve RE Engine NVN render-target pool rebuild hitches.
  - Seamless `tl-pipe` continuity preserves upscaled history/recurrent/auto-exposure textures across `(rw, rh)` changes, eliminating the 2-frame transition flash.
- **Ladders:**
  - `720p` (`P26-720`): up to `768×432`, floors at `512×288` (Balanced) or `448×252` (Combat).
  - `864p` (`P26-1080`): up to Ultra `960×540`, floors at `576×324` (Balanced) or `448×252` (Combat).
- **Porting note for devs:** currently gated on explicit `FSR4 P26-720` or `P26-1080`. The RE Engine probes and controller in `prg_render_scale.c` / `astra_drs.h` are decoupled from QNN and can be wired to `vka_dlss.c` (GSR2) to support non-SM8750 devices.

---

## 6. Native Vulkan Compute FrameGen ×2 (`vka_framegen.c`, `vka_fgui.c`)

- Original MIT Vulkan compute shaders (`dm/gfx/vk_android/fgui/native/near.comp`, `resolve.comp`, plus `fgui/*.comp` cut-guard & UI separation) perform ×2 frame interpolation using RE Engine's depth and motion vectors with **no `Lossless.dll` dependency**.
- **HUD separation (`vka_fgui.c`):** composites the game's UI cleanly over interpolated 3D frames.
- **Coordinate safety under DRS:** backing `M[k].mv` images allocate once at session max (`768×432` or `960×540`) and pass active `(iw, ih)` push constants; every `texelFetch` is clamped to `[0..iw-1, 0..ih-1]` (verified offline across 12.57M pixels with `NaN`-poisoned borders: 0 OOB reads).
- **Safety guard (`FG GUARD`):** automatically drops to `real_only=1` during severe framerate stalls instead of compounding latency or visual tearing.
- **Porting note for devs:** currently activated alongside `DUET` on `FSR4 P26-720/1080`; can be connected to GSR2's depth/MV hook in `vka_dlss.c` for broader Android hardware support.
