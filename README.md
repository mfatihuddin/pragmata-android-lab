<h1 align="center">PRAGMATA Android Lab (Banana Native / nxnative Fork)</h1>

<p align="center">
  <b>Experimental Android / Vulkan / RE Engine lab fork for PRAGMATA (<code>0400C76024710000</code>)</b><br>
  Built on <a href="https://github.com/seedds/nxnative">nxnative</a> / Banana Native, AnkaNative, and Mesa / Turnip
</p>

<p align="center">
  <img src="https://img.shields.io/badge/status-archived%20%2F%20read--only-555555" alt="Archived read-only">
  <img src="https://img.shields.io/badge/platform-Android%2013%2B%20(arm64--v8a)-3ddc84" alt="Android 13+ arm64-v8a">
  <img src="https://img.shields.io/badge/graphics-Vulkan%201.3-ac162c" alt="Vulkan 1.3">
  <img src="https://img.shields.io/badge/target%20SoC-Snapdragon%208%20Elite%20(SM8750)-e65100" alt="Snapdragon 8 Elite">
  <a href="android/NOTICE.md"><img src="https://img.shields.io/badge/license-MIT%20%2F%20GPL--3.0--or--later%20(Android)-blue" alt="MIT / GPL-3.0-or-later"></a>
</p>

<p align="center">
  <a href="#documentation">Docs</a> ·
  <a href="#what-is-included-vs-external-or-excluded">Scope &amp; Dependencies</a> ·
  <a href="#verification-status-and-private-vs-public-benchmarks">Verification &amp; FPS</a> ·
  <a href="#reusable-components-for-re-engine--android-devs">Reusable Code</a> ·
  <a href="#building-from-source">Build</a> ·
  <a href="#preparing-a-game-dump-and-shaders">Prepare &amp; Shaders</a> ·
  <a href="#known-limits">Known Limits</a> ·
  <a href="#license-helper-binaries-and-credits">License &amp; Credits</a>
</p>

> [!IMPORTANT]
> **Read-Only Archive / Experimental Developer Code Drop — No Support**
>
> This repository is a personal hobby/research experiment created to explore **experimental NPU upscaling, live RE Engine DRS, Native Vulkan FrameGen, and 12 GB RAM stability** on a **Snapdragon 8 Elite (SM8750 / Adreno 830)** phone, branched from **Banana Native `v0.3.53-preview` (`7ba48a054a5b842b8135c7944f3e2b808c8c35b7`)**.
>
> I am stepping away from this project to focus on other things, so I am releasing this snapshot **strictly as-is** in case active developers in the community can reuse or build on parts of it for PRAGMATA or other RE Engine titles.
>
> - **Hardware & RAM scope:** tuned specifically to survive on **12 GB RAM** phones; newer devices with **16 GB+ RAM** will likely have more headroom and perform better. The optional **FSR 4.1.1 NPU** backend (and the DRS / Native FG currently coupled to it) was purely experimental to explore NPU capabilities and was adapted **exclusively for Snapdragon 8 Elite (SM8750 / Adreno 830 / Hexagon HTP v79)** — **NOT** Snapdragon 8 Elite Gen 5, newer Snapdragon generations, older Adreno chips, **Mali**, Xclipse, or other GPUs (all excluded / untested).
> - **No prebuilt APKs** are published here (some upstream redistributable build/translation helper binaries remain in-tree; see [License, Helper Binaries & Credits](#license-helper-binaries-and-credits)). The custom MIT-licensed Mesa/Turnip driver (`PRG Turnip` for Adreno 830) is included as a patch in [`turnip-driver/`](turnip-driver/README.md) (and may be attached as an AdrenoTools `.zip` in Releases).
> - **No support, issues, pull requests, or device ports** will be provided (archived read-only).
> - **No game files, ROMs/NSPs/NUPs, keys, Nintendo firmware, game screenshots, `Lossless.dll`, Qualcomm QNN libraries, or FSR 4 NPU binary graphs** are included in this repository.
> - **No custom frontend:** the launcher keeps the experimental Banana Native lab UI with all renderer, memory, and diagnostic toggles exposed.

---

## Documentation

| Document | Purpose |
|---|---|
| [`AGENTS.md`](AGENTS.md) | Concise architecture map, working rules, and code pointers for developers and AI agents (Codex / Gemini / Claude). |
| [`docs/TECHNICAL-HANDOFF.md`](docs/TECHNICAL-HANDOFF.md) | Engineering evolution and design notes: 12 GB RAM stack, MEMU, Adreno 830 shaders, live RE Engine DRS, Native FG ×2, and FSR 4 NPU. |
| [`docs/KEEP-AND-FAILURES.md`](docs/KEEP-AND-FAILURES.md) | Complete catalog of kept improvements (`KEEP`), excluded private blobs, and **failed/rejected experiments** (`NO-GO`) so other devs do not repeat them. |
| [`docs/VALIDATION.md`](docs/VALIDATION.md) | Strict separation between verified public clean-export checks and anonymized historical on-device runs (including multi-hour endurance sessions). |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Upstream bases, build matrix, exact dependencies, what reproduces out of the box vs. what requires external assets, and clean-room notes. |
| [`turnip-driver/README.md`](turnip-driver/README.md) | PRG Turnip Mesa patchset (`prg-turnip-a830.patch` over Mesa `db6c407`), build instructions, and `meta.json`. |
| [`android/NOTICE.md`](android/NOTICE.md) & [`LICENSE`](LICENSE) | Licensing breakdown (MIT root/core files, BSD-3-Clause GSR1/2, GPL-3.0-or-later combined Android host/translator/APK) and third-party notices. |

Upstream Banana Native documentation is preserved in [`docs/BANANA_NATIVE_README.md`](docs/BANANA_NATIVE_README.md), [`docs/BANANA_NATIVE_AGENTS.md`](docs/BANANA_NATIVE_AGENTS.md), and [`android/README.md`](android/README.md).

---

## What Is Included vs. External or Excluded

| Component | Status in this Export | Notes / External Requirements |
|---|---|---|
| **Android Vulkan host & launcher source** (`dm/`, `android/`, `scripts/`) | **✅ Included** | Compiles cleanly with `-PnxFsr4Npu=false` without any private assets. |
| **PRAGMATA profile & shader tables** (`dm/games/0400C76024710000/`) | **✅ Included** | `game.tsv` (`6656 MiB` low-RAM pool, RE Engine SDF config) + `shader_map.tsv` (36,779 shader hashes/metadata, no game code). |
| **RE Engine live DRS hooks** (`dm/host/android/prg_render_scale.c`) | **✅ Included** | `SIGTRAP`-safe atomic seqlock probes, proportional multi-step ladders, 18 fixed resolutions. Currently wired to the FSR 4 P26-720/P26-1080 path; hooks can be adapted to GSR2 by devs. |
| **Native Vulkan Compute FrameGen ×2** (`vka_framegen.c`, `vka_fgui.c`, `fgui/native/*.comp`) | **✅ Included** | Original MIT GLSL/SPIR-V compute shaders (no `Lossless.dll` needed). Currently wired to the FSR 4 P26-720/P26-1080 DUET path. |
| **12 GB RAM stability stack** (`vka_mem.c`, `vka_tex.c`, `vka_residency.h`, `vka_memu_fit.h`) | **✅ Included** | `6656 MiB` app pool, sparse pool lifetime/giveback, cold-zone texture pruning, bounded mesh arenas, file-backed shader pools. |
| **Snapdragon GSR2, FSR 3.1, FSR 1, SGSR 1** (`gsr2/`, `fsr3/`, `sgsr/`, `vka_dlss.c`) | **✅ Included** | Works out of the box with `-PnxFsr4Npu=false` on supported Vulkan GPUs (no NPU required). Includes GSR2 NEXT V5 2-pass, Clean-HDR, and Fused Fast Path. |
| **Generic C SPIR-V passes** (`vka_spv_sbuf_vec.c`, `vka_spvpatch.c`, `vka_astra_txd_all.h`, `vka_memu*.c`) | **✅ Included** | Game-independent SPIR-V rewriters written in C (StorageBuffer 4× vectorization, TXD Grad de-interleaving, compute mesh emulation). |
| **Clean-room QNN / FSR 4 C host integration** (`vka_fsr4.c`, `vka_fsr4_qnn.c`, `vka_fsr4_qnn.h`) | **✅ Included (source only)** | Clean-room C ABI structs matching QAIRT 2.47 + `dlopen`/`dlsym`. Inactive unless compiled with `-PnxFsr4Npu=true`. |
| **PRG Turnip Mesa patchset** ([`turnip-driver/`](turnip-driver/README.md)) | **✅ Included (MIT patch + `meta.json`)** | Cumulative diff over Mesa `db6c407`: Adreno 830 bindless VBO, LRZ fixes, bounded CS BO retention, A830 quirks (`QCTDD11454083`, opt-in `QCTDD10982019`). |
| **Qualcomm QNN HTP v79 runtime & FSR 4 P21/P26 binary graphs** | **❌ External (proprietary)** | Not included. Requires user-supplied assets via `-PnxFsr4Npu=true -PnxFsr4AssetsDir=<dir>` on SM8750 (Snapdragon 8 Elite) only. |
| **`Lossless.dll` (classic LSFG)** | **❌ External (proprietary)** | Not included. Classic LSFG requires a user-supplied `Lossless.dll`. |
| **Offline per-shader SPIR-V delta blobs (`vka_ev_*.inc`) & P26 K2 blob (`vka_astra_k2.inc`)** | **❌ Intentionally excluded** | Stripped from this public source drop and replaced with clean no-op stubs (`vka_evolution.h`, `vka_astra_k2_multi.h`) so no game-derived or third-party compiled shader blobs are redistributed. |
| **Legal game dump (`.nup` / extracted folder)** | **❌ External (user-owned)** | Not included. You must supply your own legal Switch 2 dump of PRAGMATA update `v196608`. |

---

## Verification Status and Private vs. Public Benchmarks

Compilation and pack preparation are explicitly separated from on-device gameplay measurements:

| Configuration | What Was Verified | Measurements / Status |
|---|---|---|
| **Public Clean Export (`-PnxFsr4Npu=false`, no private assets, no `vka_ev_*.inc` / `vka_astra_k2.inc`)** | ✅ **Clean ARM64 APK build** (`libnxhost.so`, `libnxprofile_0400C76024710000.so`, `libnxlaunch.so`, `libdmsh_xlate.so`, `tools.zip`, `python.zip`, 0 proprietary files)<br>✅ **`PragmataGraphicsJvmTest`**<br>✅ **`pack_android.py --no-shaders`** rewriting `main` & `sdk` from a real PRAGMATA v196608 `.nup`<br>✅ **`git apply --check`** of `turnip-driver/prg-turnip-a830.patch` on Mesa `db6c407` | **Compile & pack verified only.** Full on-device gameplay FPS on this stripped `-PnxFsr4Npu=false` GSR2 build has **not** been re-benchmarked separately; expect lower FPS than the private build below because the private per-shader SPIR-V tables (`vka_ev_*.inc`), tiled P26 K2, FSR 4 NPU, DRS, and Native FG are inactive in the no-NPU build. |
| **Private Lab Build (POCO F8 Pro, Snapdragon 8 Elite SM8750, 12 GB RAM, active cooler, user-supplied HTP v79 NPU assets + `vka_ev_*.inc` + `PRG Turnip` / `CAND99-RAM`)** | ✅ **Multi-session on-device gameplay** (Terradomo, Cabin/Refugio, City combat; 30–60+ min sessions, `0 DEVICE_LOST`) | **Private build reference only (not reproducible without external NPU assets & excluded shader tables):**<br>• **864p P26-1080 + Ultra `960×540` + Balanced DRS + Native FG ×2 (30 cap):** ~`29.7` real FPS / ~`60` presented FPS (`0` windows `<25` FPS in showcase run), `MemAvailable` min `1,035 MiB`, `26–29 °C` battery with active cooler.<br>• **City heavy combat + Combat DRS (`448×252` floor):** `29.6` median real FPS; heavy bursts (`3,500+` draws) can still dip toward ~`20–24` FPS due to CPU replay.<br>• **Native 720p (`P26-720`):** noticeably cooler and easier to hold above 25–30 real FPS on 12 GB RAM, with softer image quality than 864p Ultra. |

---

## Reusable Components for RE Engine & Android Devs

- **Live RE Engine DRS (`dm/host/android/prg_render_scale.c`, `dm/gfx/vk_android/vka_fsr4.c`):** Lock-free atomic seqlock (`SIGTRAP`-safe) for changing RE Engine's internal 3D resolution at runtime without render-target reallocation flashes, with proportional multi-step drops/recoveries.
- **Vulkan Compute Native FrameGen ×2 (`dm/gfx/vk_android/vka_framegen.c`, `vka_fgui.c`, `fgui/native/*.comp`, `vka_present.c`):** Depth + motion-vector compute interpolation, UI-separated HUD compositing, automatic fallback guard, and 30→60 display pacing.
- **12 GB RAM Management (`dm/games/0400C76024710000/game.tsv`, `vka_mem.c`, `vka_tex.c`, `vka_residency.h`, `vka_memu_fit.h`):** `6656 MiB` pool sizing, sparse pool finalization lifetime, pressure-aware cold texture pruning, and bounded mesh emulation arena growth/shrink hysteresis.
- **Adreno 830 Mesa/Turnip Patch ([`turnip-driver/prg-turnip-a830.patch`](turnip-driver/prg-turnip-a830.patch)):** Bindless VBO, LRZ stability, bounded CS BO retention, and A830 hardware quirks (`QCTDD11454083`, opt-in `QCTDD10982019`).

---

## Building from Source

### Requirements

- **Android SDK** (`ANDROID_HOME` or `android/app/local.properties` with `sdk.dir=...`) and **Android NDK `28.2.13676358`**, CMake, Ninja, JDK 17+.
- **Python 3.12+** on `PATH` (for `dm/games/game.py` during CMake build; Python 3.14 recommended for shader packing; `fontTools` optional for `nintendo_ext.ttf`).
- **On-device packer stage** built once with `android/ondevice/build.sh <work_dir>` (requires .NET 10 SDK for `libdmsh_xlate.so`).

### 1. Build the Clean Standalone APK (GSR2 / FSR 3.1 — no private NPU assets)

```bash
# Step 1 (once): build the on-device packer stage (CPython 3.14, Capstone, lz4, libdmsh_xlate.so, SPIRV-Tools)
android/ondevice/build.sh /path/to/pack-work

# Step 2: build the PRAGMATA lab APK without proprietary NPU assets
cd android/app
./gradlew \
  -PnxGames=0400C76024710000 \
  -PnxPlay=false \
  -PnxLive=false \
  -PnxAppId=dev.bananative.android.pragmata.lab \
  -PnxFsr4Npu=false \
  -PnxPackStage=/path/to/pack-work/stage \
  apk
```

*(For quick Java/UI compile checks without a packer stage, replace `-PnxPackStage=...` with `-PnxPackEngine=fake`.)*

### 2. Optional: Build with User-Supplied FSR 4.1.1 NPU Assets (SM8750 / HTP v79 only)

If you supply your own QNN HTP v79 libraries and P21/P26 model graphs arranged as expected by `android/app/build.gradle`:

```bash
cd android/app
./gradlew \
  -PnxGames=0400C76024710000 \
  -PnxPlay=false \
  -PnxLive=false \
  -PnxAppId=dev.bananative.android.pragmata.lab \
  -PnxFsr4Npu=true \
  -PnxFsr4AssetsDir=/path/to/your/fsr4-assets \
  -PnxPackStage=/path/to/pack-work/stage \
  apk
```

Note: because `vka_astra_k2.inc` is omitted from this public repo, `vka_fsr4.c` automatically uses the stock K2 pipeline from your supplied asset directory.

### 3. Build the Custom Turnip Driver (`PRG Turnip`)

See [`turnip-driver/README.md`](turnip-driver/README.md) to apply `turnip-driver/prg-turnip-a830.patch` onto Mesa commit `db6c407`, cross-compile `vulkan.prg_turnip.so`, and package it with `turnip-driver/meta.json`. The host (`dm/gfx/vk_android/vka_shader.c`) recognizes drivers named `PRG Turnip...` (as well as legacy `Anka_Turnip_1.0.1-a830-bindless-vbo-cand99-ram`).

---

## Preparing a Game Dump and Shaders

Using your own legal Switch 2 dump of PRAGMATA (`0400C76024710000`, update `v196608`, `.nup` or folder):

1. **PC / Mac (fastest):** run `scripts\bananative.bat` (Windows), `scripts/bananative.command` (macOS), or:
   ```bash
   python3 scripts/pack_android.py "/path/to/PRAGMATA.nup"
   ```
   Requires Python 3.12+/3.14 with `capstone>=5,<6`, `lz4`, `zstd` (`compression.zstd` or `backports.zstd`), .NET 10 runtime, and `spirv-val`. Pass `--no-shaders` to rewrite only `main` and `sdk` and let the phone build shaders on demand while playing.
2. **On-device Prepare:** when built with `-PnxPackStage`, add your `.nup` or dump folder in the launcher and tap **Prepare**.
3. **Live shader building (`DM_VK_LAYER=1`):** enabled by default for Switch 2 (`0400...`) titles so packs without a prebuilt `dmsh_vk.lib` compile shaders on the fly.

See [`android/SHADERS.md`](android/SHADERS.md) and [`android/README.md`](android/README.md) for full details.

---

## Known Limits

- **Thermals without active cooling:** High settings get hot quickly without a phone cooler and still need further optimization. Lower resolutions (e.g. 720p output / lower internal render scales) run smoother and stay stable without OOM on 12 GB RAM, with softer visuals.
- **CPU replay limit:** Heavy city/combat scenes (`3,500+` draws/frame) still hit CPU replay limits.
- **SoC / GPU / NPU scope:** Tuned specifically for **12 GB RAM** on **Snapdragon 8 Elite (SM8750 / Adreno 830 / HTP v79)**. Newer devices with **16 GB+ RAM** will likely run with more breathing room. The experimental FSR 4 NPU backend (and the DRS / Native FG currently wired to P26-720/P26-1080) was adapted **exclusively for SM8750** — **Snapdragon 8 Elite Gen 5, newer Snapdragon chips, older Adreno chips, Mali, Xclipse, and other GPUs are excluded / untested**.
- **Removed shader patch tables:** Because the 23 game-derived `vka_ev_*.inc` tables and `vka_astra_k2.inc` were excluded for clean open-source redistribution, Adreno 830 GPU time in this public drop will be higher than in the private lab build unless generic C passes are expanded.

---

## License, Helper Binaries, and Credits

### Licensing Breakdown (Preserve All Original Notices)

- **Root [`LICENSE`](LICENSE) — MIT License:** applies to the `nxnative` / Banana Native core files, AnkaNative contributions (`vka_fileback.h`, `AdbControl.java`, `DM_VK_POOL_FB`), `turnip-driver/` Mesa patches, `dm/gfx/vk_android/fgui/native/*.comp`, and AMD FidelityFX FSR 1 / FSR 3.1 (`dm/third_party/fidelityfx-*`). Individual MIT files retain their MIT license on their own.
- **Qualcomm Snapdragon GSR1 & GSR2 (`dm/gfx/vk_android/sgsr/`, `dm/gfx/vk_android/gsr2/`):** **BSD-3-Clause** (`gsr2/LICENSE`, full notice in [`android/NOTICE.md`](android/NOTICE.md)).
- **Combined Android Host, Shader Translator, and APKs — GPL-3.0-or-later as a whole:** `libnxhost.so`, `dmsh_xlate_bin` / `libdmsh_xlate.so`, and Android APKs built from this tree incorporate GPL-3.0-or-later components — specifically `dm/gfx/vk_android/vka_memu*` (after Hokkaido), `dm/gfx/vk_android/lsfg/` (after Eden / lsfg-vk; [`COPYING`](dm/gfx/vk_android/lsfg/COPYING)), `dm/third_party/ryujinx/.../InstEmitAmpereMesh.cs` (after switch2mac / Eglantine; [`COPYING.GPL-3.0`](dm/third_party/ryujinx/COPYING.GPL-3.0)), and `dm/host/android/{mkw,oot,dkb,mtf}_wide.c` + `pkp_aspect.c`. Full details in [`android/NOTICE.md`](android/NOTICE.md).

### Redistributable Helper Binaries Included (Not Pure Source)

While no prebuilt Android APK or proprietary game/NPU/LSFG binary is shipped here, this fork retains open-source helper binaries so PC/Mac shader packing and Gradle builds work out of the box (full inventory & hashes in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md)):

- `dm/gfx/tools/dmsh_xlate_bin/` (**GPL-3.0-or-later** combined work + **MIT** dependencies):
  - **4 locally rebuilt assemblies** (`dmsh_xlate.dll`, `Ryujinx.Common.dll`, `Ryujinx.Graphics.Shader.dll`, `Spv.Generator.dll`), compiled from this repository's in-tree C# source (`dm/third_party/ryujinx/` + `dm/gfx/tools/dmsh_xlate/`, which carries 10 modified `.cs` files over Banana Native `7ba48a0`). Verified: `tool_lock.xlate_source_sha() == tool_lock.xlate_embedded() == 7316b83422981976`, exact SHA-256 match against `dm/gfx/tools/dmsh_chain.lock`, clean `.NET 10` rebuild verified, `0` embedded local paths.
  - **Unmodified upstream support files** from Banana Native `7ba48a0`: 56 MIT .NET/Humanizer dependency DLLs, macOS `dmsh_xlate` launcher, and `dmsh_xlate.pdb`.
- `dm/gfx/tools/spirv_cross_bin/spirv-cross` (macOS helper binary, unmodified from `7ba48a0`) — **Apache-2.0 / MIT** (`LICENSE` and `LICENSES` in the same folder).
- `android/app/gradle/wrapper/gradle-wrapper.jar` (unmodified from `7ba48a0`) — **Apache-2.0**.
- `dm/third_party/fonts/NotoSans-Regular-subset.ttf` (unmodified from `7ba48a0`) — **SIL OFL-1.1**.
- `dm/tools/fuzz/corpus/**/*.bin` (unmodified from `7ba48a0`) — **MIT** synthetic unit/fuzz test vectors (`50 KB` total).

Upstream game screenshots (`docs/images/`, `wiki/images/`) and CI/issue templates (`.github/`) were intentionally removed to keep this archive strictly technical and read-only.

### Credits

- **Banana Native** (`v0.3.53-preview`, `7ba48a054a5b842b8135c7944f3e2b808c8c35b7`) & **nxnative** (seedds and all contributors)
- **AnkaNative** (EddizEge)
- **Mesa / Freedreno / Turnip** developers (`db6c407` base)
- **Asterwake**, **Peanuts**, **Vela**, and **NeuralScale** developers
- **Eden** / **lsfg-vk**, **Hokkaido**, **switch2mac** / **Eglantine**, **Ryujinx.Graphics.Shader**, **Qualcomm Snapdragon GSR1 / GSR2**, and **AMD FidelityFX FSR 1 / FSR 3.1**.
