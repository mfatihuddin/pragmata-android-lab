# Validation Summary — Public Export vs. Private Hardware Runs

This document strictly separates:
1. **Verified on the Clean Public Export (this repository, `-PnxFsr4Npu=false`, no private assets, no `vka_ev_*.inc` / `vka_astra_k2.inc`)** — offline compile, unit tests, patch apply, and `.nup` pack preparation.
2. **Historical Anonymized On-Device Benchmarks from the Private Lab Build** — measured on a **Snapdragon 8 Elite (SM8750 / Adreno 830 / Hexagon HTP v79, 12 GB RAM)** phone with user-supplied NPU assets and the private per-shader tables.

> [!IMPORTANT]
> **Do not extrapolate the private build's FPS numbers to the clean `-PnxFsr4Npu=false` public export.**
> The clean public build has been verified to **compile cleanly and prepare PRAGMATA from a real `.nup`**, but its standalone GSR2 on-device gameplay FPS has **not** been benchmarked separately.

---

## Part 1 — Public Clean Export Verification (Reproducible from This Repo)

| Check | Command / Scope | Result |
|---|---|---|
| **Full clean ARM64 APK build (no NPU assets)** | `./gradlew -PnxGames=0400C76024710000 -PnxPlay=false -PnxLive=false -PnxAppId=dev.bananative.android.pragmata.lab -PnxFsr4Npu=false -PnxPackStage=<stage> apk` (NDK `28.2.13676358`, Python 3.13) | **PASS** (`BUILD SUCCESSFUL`, `30.62 MB` APK with `libnxhost.so`, `libnxprofile_0400C76024710000.so`, `libnxlaunch.so`, `libdmsh_xlate.so`, `tools.zip`, `python.zip`, **`0` `fsr4`/`qnn`/`lossless` files**). |
| **Java UI & precedence unit tests** | `PragmataGraphicsJvmTest` (`javac` + `java -ea`) | **PASS** (verifies `FSR4_GRAPHS = {"0","1","3"}` without 900p, DRS `0/1/3`, mutual exclusions, output profiles, telemetry). |
| **NDK r28 ARM64 C compile (`vka_shader.c`)** | Verified `PRG_Turnip*` + legacy driver recognition and stubbed `vka_evolution.h` | **PASS** (0 errors, 0 warnings in modified code). |
| **Real PRAGMATA `.nup` preparation** | `python3 scripts/pack_android.py "<PRAGMATA v196608>.nup" --no-shaders` directly from export tree | **PASS** (`sdk` 17 MiB + `main` 180 MiB rewritten, valid `pack.tsv` `format 1`, `dmsh_chain.py --inputs = 9ab5e5229097`). |
| **PRG Turnip Mesa patch verification** | `git apply --check turnip-driver/prg-turnip-a830.patch` on clean Mesa commit `db6c407` | **PASS** (`35` files, `3,739`-line cumulative diff applies cleanly). |
| **Translator DLL source correspondence** | `tool_lock.xlate_source_sha()` vs. `dmsh_xlate.dll --source-sha` vs. `dmsh_chain.lock`, plus isolated `dotnet publish -c Release` (.NET `10.0.116`) from in-tree C# | **PASS** (`xlate_source_sha == xlate_embedded == fresh --source-sha == 7316b83422981976`; all 4 rebuilt DLLs match the 10 modified `.cs` files in-tree and `dmsh_chain.lock`, `0` embedded local paths). |
| **Sanitization & privacy audit** | Full-tree scan (`4,093` files, `487.0 MB`, max file `23.0 MB`) | **PASS** (`0` personal paths/names/serials/private log names, `0` game screenshots, `0` `.github/` workflows, `0` QNN/NPU/game/`Lossless.dll` binaries, `0` `vka_ev_*.inc` / `vka_astra_k2.inc`). |
| **Offline C sanitizer suites (prior to export split)** | Clang ASan + UBSan + TSan on `prg_render_scale.c` (4-thread SIGTRAP seqlock stress), `vka_mem.c` (`STREAM`/`REEF`), `nvn_dirty.c` (`VELOCITY R4`), `vka_memu_fit.h` (20k submits), `vka_fgui.c` (`12.57M` poisoned-border pixels) | **PASS** (`0` ASan/UBSan errors, `0` TSan data races, `0` OOB/NaN reads). |
| **On-device gameplay of clean `-PnxFsr4Npu=false` APK** | Physical gameplay & FPS benchmark without NPU assets or `vka_ev_*.inc` | **NOT TESTED** (compile & pack verified only). |

---

## Part 2 — Private Lab Build On-Device Runs (Anonymized Historical Reference Only)

All sessions below ran on a **12 GB RAM Snapdragon 8 Elite (SM8750 / Adreno 830 / HTP v79)** phone with **PRG Turnip (`CAND99-RAM`, Mesa `db6c407` patchset)**, **`6656 MiB` app pool**, **user-supplied FSR 4 HTP v79 assets**, and the **private per-shader tables (`vka_ev_*.inc`, `vka_astra_k2.inc`)**.

### Endurance & Thermal Reference Sessions

| Build / Configuration | Duration | Real FPS (avg / med) | Presented FPS / FG | `MemAvailable` (med / min) | Battery Temp (start / med-or-peak / end) | Stability |
|---|---|---|---|---|---|---|
| **Final Stack Soak (`POWER R2 + DRS v3.1 + Native FG ×2`)**<br>Native `720p` (`704×396 → 1280×720`), `P26-720`, **Combat DRS (`448×252..704×396`, 53 live transitions: 23↓ / 30↑)**, `RCAS=40`, **Native FG ×2 (`30 cap`)**, active cooler | **2 h 03 min** (`7,370.4 s`, `220,800` real frames, `49` saves) | **29.84 / 30.00** (`p10 29.70`, `3/1,470 = 0.2% <25`, GPU p50/p90 `21.0 / 22.7 ms`) | **59.00 avg / 60.00 med** (`98.0%` active, `11` FG GUARD pauses, gap diff `1.70 ms` med) | `1,202 MiB` med / `684 MiB` min (RSS `3,600` med / `3,971` max) | `22.6–31.8 °C` (`26.4 °C` med / `31.8 °C` peak, plugged) | **0 `DEVICE_LOST`**, **0 `VK_ERROR`** (voluntary exit) |
| **VISION R4 UI2 (Endurance Record)**<br>`720p` (`640×360 → 1280×720`), `P26-720`, `RE Performance`, `VRS=Off`, `MIP=On`, `RCAS=40`, **Classic LSFG ×2 (50% flow)**, active cooler | **2 h 52 min** (`10,339.8 s`, `304,588` real frames, `35` atomic saves) | **29.48 / 30.0** (`79.0% ≥29.5`, `1.7% <25`, GPU p50 `23.2 ms`) | ~60 FPS (`298,180 / 302,400` = `98.6%` generated, `0` DUET blocks, present p50 `30.3 ms`) | `1,218 MiB` med / `482 MiB` min (~`9.67 GiB` med system use) | `25.2 °C` / `28.0 °C` med (`31.8 °C` peak) / `30.8 °C` | **0 `DEVICE_LOST`**, **0 crashes**, **0 NPU errors** (voluntary exit) |
| **BREEZE (Endurance, No FG)**<br>`720p` (`83%` scale), `P26-720`, `RE Performance`, `30 cap`, **FG Off**, active cooler | **2 h 11 min 28.5 s** (`1,560` windows post-f1500) | **29.88 / 30.0** (`7/1,560 <25`, `0 <20`) | 30 FPS (FG Off) | `669 MiB` min (peak system `10.21 GiB`) | `26.2 °C` / `39.8 °C` peak / `25.8 °C` | **0 `DEVICE_LOST`** (voluntary exit) |
| **BREEZE (Uncooled Thermal Check)**<br>Same `720p` `P26-720` config, **NO cooler** | **6 min 01 s** | **29.52 / 30.0** (`0/61 <25`) | 30 FPS (FG Off) | `822 MiB` min (`10.06 GiB` peak) | `27.0 °C` → **`42.0 °C` in 6 min** | **0 `DEVICE_LOST`** (demonstrates need for cooler) |
| **NIGHT RELEASE (Early Endurance)**<br>`720p`, `P26-720`, `30 cap` | **~108 min** (`187,596` frames) | `1,214 / 1,288` windows `≥25 FPS` | 30 FPS | `571 MiB` min | `34.6 °C` max | **0 `DEVICE_LOST`** |

### Recent Native FG ×2 & Live DRS v3.1 Sessions (Active Cooler)

| Build / Configuration | Zones / Notes | Real FPS (med) | Presented / FG | `MemAvailable` min | Battery Temp | Stability |
|---|---|---|---|---|---|---|
| **Night R2 (Native FG ×2)**<br>`640×360`, `P26-720`, `30 cap`, **Native FG ×2** | Enclosed areas & light combat (not heavy City) | **29.96 avg** (GPU p50/p90 `17.4 / 18.5 ms`) | **60 FPS** median (`1` FG GUARD pause) | `946 MiB` | `26.9 °C` max | **0 `DEVICE_LOST`** |
| **DRS v3.1 (Showcase Run)**<br>`864p` (`P26-1080`), **Ultra `960×540` + Balanced DRS (`576p` floor)**, **Native FG ×2**, `30 cap` | Multi-room + traversal | **29.7** at `960×540` (`50` win), **29.7** at `832×468`, **29.2** at `768×432`; **`0` windows `<25 FPS`** | ~60 FPS (`DUET 99.88%`, `0` FG GUARD pauses) | `1,035 MiB` | `26.0–29.0 °C` | **0 `DEVICE_LOST`**, **0 fallbacks**, **0 transition flash** |
| **DRS v3.1 (Combat Stress)**<br>`864p` (`P26-1080`), **Ultra `960×540` + Combat DRS (`448×252` floor)**, **Native FG ×2**, `30 cap` | Terradomo + heavy City combat | **29.6** med at `448×252` in City (`42` win, GPU p50 `27.2 ms`); bursts of `3,500+` draws still dip CPU-bound | ~59.2 FPS (`DUET 99.86%`, `8/8` DRS switches confirmed) | `664 MiB` | `26.2–31.7 °C` | **0 `DEVICE_LOST`**, **0 transition flash** |
| **DRS v3.1 (`DRS=0` Parity Check)**<br>`864p` (`P26-1080`), **Ultra `960×540` fixed**, **Native FG ×2**, `11 min` | Confirms `DRS=0` matches POWER R2 | **29.5** med | ~59 FPS (`DUET 99.94%`) | `891 MiB` | `26.0–29.6 °C` | **0 `DEVICE_LOST`** |
| **ARENA 1080 (No FG, Unscaled Docked Baseline)**<br>`864p` (`768×432 → P26-1080`), `RE Original`, `VRS=Off`, **FG Off**, `19.2 min` | Open Terradomo & City (`230` win) | **26.86 avg / 27.0 med** (`21.0–23.4` in heavy Terradomo/combat; `RE Optimized` lifted static Terradomo `23.2 → 24.8 FPS`, `-2.3 ms` GPU) | 27 FPS (FG Off) | `1,297 MiB` med / `772 MiB` min | `27.8–33.0 °C` | **0 `DEVICE_LOST`** |

### Notable Historical Failures Analyzed & Mitigations (Keep on Radar)
- **Intermittent zone-transition `DEVICE_LOST` on `queue serial 2` (`2 replay dispatch calls`) — mitigated by `DM_VK_DISPATCH_ORDER=1` default on Turnip:**
  - Observed rarely during zone transitions across unrelated configurations with `DM_VK_DISPATCH_ORDER=0` — once on FSR 4 + Native FG (frame `9789`, fence `176441`, `23.5 MB` cache) and **2/2** uncapped GSR2 + FG Off + warm `59.3 MB` cache runs (`7.0 min` / frame `20212` and `11.4 min` / frame `33000`, `47.7` med / `60.2` max FPS, `18.2 / 21.8 ms` GPU p50/p90, `1,555 MiB MemAvailable`, `26.4 °C`), hitting KGSL's `2.0–3.6 s` hang watchdog (`-4`) on the exact same `queue serial 2` (`0 draws, 2 replay dispatch calls`) submission. This ruled out FSR 4 NPU, Native FG, GSR2, cold caches, and OOM.
  - Enabling inter-dispatch barriers eliminated the hang across **3/3 consecutive multi-zone transition runs (`52.1 min` total, `140,660` frames, `152` give-backs, `134` virtual-pool maps, `0` hangs)**: two runs with `DM_VK_CRUMBS=2` (`15.5 min` + `20.0 min`) and one run with **`DM_VK_DISPATCH_ORDER=1`** alone (`16.6 min`, `45,097` frames, `25.0 / 45.2 / 60.2 FPS`, GPU p50/p90 `18.9 / 23.6 ms`). Static A/B/A measurement on a heavy GPU-bound view (`1 → 0 → 1`) measured an exact cost of **`+1.29 ms` GPU p50** (`34.25 → 35.54 ms`, `+1.55 ms` p90, **`27.93 → 26.89 FPS`**, `−1.04 FPS`).
  - This export sets `DM_VK_DISPATCH_ORDER` default to **`1` on Mesa Turnip** (`vka_draw.c`, `vka_auto.h`; `0` on other drivers) to prioritize stability out of the box, matching Turnip's existing `DM_VK_BAR_NARROW=0` rule in `vka_gbar.c`. Developers or testers who want the extra `~1.3 ms` GPU headroom can disable it live with `DM_VK_DISPATCH_ORDER=0`. Note: because the hang is probabilistic and the individual shader pair inside `queue serial 2` was not isolated directly, treat this as a verified mitigation rather than a proven shader-level root cause.
- **Residual page-fault hitches:** rare long frames (`100–657 ms`) during multi-hour runs correlated with `1,000–9,205` OS major page faults (swap/resource streaming, e.g., H.264 movie decoder open/close transitions) rather than GPU stalls.
