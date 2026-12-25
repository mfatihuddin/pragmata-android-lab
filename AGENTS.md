# AGENTS.md — PRAGMATA Android Lab (Public Developer Guide)

This repository is an archived, read-only developer fork branched from **Banana Native `v0.3.53-preview` (`7ba48a054a5b842b8135c7944f3e2b808c8c35b7`)** / [nxnative](https://github.com/seedds/nxnative) and **AnkaNative**, containing Android/Vulkan/RE Engine research developed for **PRAGMATA** (`0400C76024710000`, Switch 2 update `v196608`) on **Snapdragon 8 Elite (SM8750, Adreno 830, 12 GB RAM)**.

Upstream Banana Native / nxnative agent instructions are preserved in [`docs/BANANA_NATIVE_AGENTS.md`](docs/BANANA_NATIVE_AGENTS.md).

## Where to Start

| If you want to… | Read first |
|---|---|
| Understand the project scope, build flags, and external dependencies | [`README.md`](README.md) and [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) |
| Understand how RAM (12 GB), MEMU, GPU, DRS, Native FG, and NPU work | [`docs/TECHNICAL-HANDOFF.md`](docs/TECHNICAL-HANDOFF.md) |
| Avoid repeating months of rejected experiments (`NO-GO` list) and see every `KEEP` status | [`docs/KEEP-AND-FAILURES.md`](docs/KEEP-AND-FAILURES.md) |
| Inspect offline/compile verification vs. anonymized on-device benchmarks | [`docs/VALIDATION.md`](docs/VALIDATION.md) |
| Apply or cross-compile the custom Adreno 830 Mesa/Turnip driver (`PRG Turnip`) | [`turnip-driver/README.md`](turnip-driver/README.md) |
| Check license attribution (MIT root/core files, BSD-3-Clause GSR1/2, GPL-3.0-or-later combined Android build) | [`android/NOTICE.md`](android/NOTICE.md) and [`LICENSE`](LICENSE) |

## Key Source Locations

- **Game profile & shader map:** `dm/games/0400C76024710000/` (`game.tsv`, `shader_map.tsv`, `shader_facts.tsv`, `shader_pairs.tsv`, `readiness.tsv`).
- **RE Engine host hooks (Android):**
  - `dm/host/android/prg_render_scale.c` — live DRS probes (`SIGTRAP`-safe atomic-word seqlock, 18 fixed + adaptive resolutions).
  - `dm/host/android/prg_re_config.c` — RE Engine Mobile `RenderConfig` profiles (Original / Optimized / Performance).
  - `dm/host/android/prg_cam_sync.c` & `prg_wide.c` — camera sync and Hor+/Vert+ aspect ratio with centered 16:9 HUD.
- **Vulkan replay & memory management (`dm/gfx/vk_android/`):**
  - `vka_mem.c`, `vka_tex.c`, `vka_residency.h`, `vka_texlimit.h`, `vka_fileback.h`, `vka_poolgen.inc` — 12 GB RAM stability (`6656 MiB` pool, sparse lifetime, giveback, STREAM, REEF, HARBOR).
  - `vka_memu.c`, `vka_memu_spv.c`, `vka_memu_fit.h`, `vka_memu_draw.inc` — compute mesh emulation and 1.5× arena hysteresis.
  - `vka_spvpatch.c`, `vka_astra_txd_all.h`, `vka_shader.c`, `vka_pso.c` — generic C SPIR-V passes (`SBUF_VEC_GEN`, `GMEM_DIRECT`, `PSB_PTR_CHAIN`, `MAT_DEFER`, `TXD_ALL`, `PQ_GUARD_SPLIT`, `PQ_IDLE_CAP`, `PRG_Turnip` driver detection).
  - `vka_dlss.c`, `gsr2/`, `fsr3/`, `sgsr/` — built-in open-source upscalers (GSR2 NEXT V5 / Clean-HDR / Fused, FSR 3.1, FSR 1, SGSR 1).
  - `vka_fsr4.c`, `vka_fsr4_qnn.c`, `vka_fsr4_qnn.h` — clean-room C Vulkan + QNN HTP v79 integration (inactive unless `-PnxFsr4Npu=true` with user-supplied assets).
  - `vka_framegen.c`, `vka_fgui.c`, `astra_native.inc`, `fgui/native/*.comp`, `vka_present.c` — Native Vulkan Compute FrameGen ×2, HUD separation, DUET, FG GUARD, and 30→60 pacing.
  - `vka_enc.c`, `vka_exec.c`, `vka_draw.c` — encoder idle/thermal pacing (`TIDE`/`POWER`), timestamp reset (`RAY`), read-only DS skip, selective VRS 2×1.
- **Android launcher UI:** `android/app/src/main/java/dev/nxnative/android/` (`PragmataGraphics.java`, `PragmataSettings.java`, `GameSettings.java`, `Lsfg.java`) and `android/app/src/main/res/values*/pragmata_graphics.xml`.
- **Custom Mesa/Turnip driver patch:** `turnip-driver/prg-turnip-a830.patch` (cumulative diff on Mesa `db6c407`) and `turnip-driver/meta.json`.

## Hard Engineering Rules (Lessons Learned)

1. **Never lower `low_ram_app_pool_mb` below `6656` for PRAGMATA:** RE Engine sizes `nvnMemoryAllocator` once at boot as `TotalMemorySize - 2.73 GiB`. At `5632 MiB` it aborts at `nvnMemoryAllocator.cpp:3629` during a 72 MiB atlas resize after the first boss.
2. **Never re-enable `GRAPH=2` (`P26-900`):** confirmed `VK_ERROR_DEVICE_LOST`. Use `P26-720` (`3`) or `P26-1080` (`1`).
3. **Keep `SIGTRAP` probes strictly async-signal-safe:** zero `pthread_mutex_lock`, zero `LOG()`, zero heap allocations inside `prg_scale_sizes()` or `prg_drs_apply_scale()` (`prg_render_scale.c`).
4. **Never commit game-derived SPIR-V blobs or proprietary binaries:** `vka_ev_*.inc` and `vka_astra_k2.inc` are intentionally stubbed out in this public drop (`vka_evolution.h`, `vka_astra_k2_multi.h`). Prefer generic C SPIR-V passes over per-shader binary deltas.
5. **Respect shader chain digests:** changing translator/SPIR-V chain tools requires updating `dm/gfx/nvn/dmsh_chain.h` / `dmsh_chain_vk.h` (`--header`). See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).
6. **Do not conflate compile/pack tests with on-device gameplay:** see [`docs/VALIDATION.md`](docs/VALIDATION.md) for what is verified on the clean no-NPU export versus private SM8750 NPU hardware runs.

## High-Value Next Steps for Downstream Developers

1. **Wire DRS (`prg_render_scale.c`) and Native FG ×2 (`vka_framegen.c` / `vka_fgui.c`) to GSR2 (`vka_dlss.c`):** unlocks live DRS and `Lossless.dll`-free FrameGen on all Snapdragon/Vulkan devices without SM8750 HTP v79 NPU assets.
2. **Port excluded per-shader optimizations to generic C / translator passes:** e.g., extending `vka_spv_sbuf_vec.c`, generic CFG-proven workgroup barrier narrowing, and native Wave64 subgroup lowering in `InstEmitWarp.cs` / `vk_android_spv.py`.
3. **Optimize CPU `vk-replay` cost in 3,500+ draw-call bursts** (the main remaining bottleneck in open City combat).
4. **Watch upstream Mesa Turnip `a8xx` for full `VK_EXT_mesh_shader` + `TASK|MESH` subgroup stage support** to replace compute MEMU (~4.5 ms/frame in heavy scenes).
