# Reproducibility & Upstream Provenance

This document records the exact upstream baselines, toolchains, shader chain digests, build steps, and excluded components so developers know precisely what can be reproduced from this repository and what cannot.

---

## 1. Upstream Baselines

| Layer | Upstream Project | Base / Pin | License |
|---|---|---|---|
| **Host & Android Launcher** | **Banana Native** (`git.eden-emu.dev/moceure/BananaNative`) / **nxnative** (seedds & contributors) | Exact upstream commit **`7ba48a054a5b842b8135c7944f3e2b808c8c35b7`** (`Banana Native v0.3.53-preview`); shader chains `DMSH_CHAIN 56313b1377c4`, `DMSH_VK_CHAIN d03315c6ebfe`, `DMSH_VK_ABI d6bbe7e8ec4d` | **MIT** root [`LICENSE`](../LICENSE) for core files; **GPL-3.0-or-later** as a combined Android host/translator/APK work (`lsfg`, `vka_memu*`, `InstEmitAmpereMesh.cs`, `*_wide.c`; see [`android/NOTICE.md`](../android/NOTICE.md)) |
| **Memory & Feedback Concepts** | **AnkaNative** (EddizEge) | `v0.2.2` features integrated upstream (`vka_fileback.h`, `DM_VK_POOL_FB`, `AdbControl.java`) + early lab reference (`fba7e46c`) and initial A830 Turnip bindless VBO base | MIT |
| **Custom GPU Driver (`PRG Turnip`)** | **Mesa / Freedreno / Turnip** | Upstream Mesa commit **`db6c407`** (`kk: Fix disabling all workarounds`) + [`turnip-driver/prg-turnip-a830.patch`](../turnip-driver/prg-turnip-a830.patch) (`35` files, `+2,018 / -206`) | MIT |
| **Built-in Upscalers** | Qualcomm Snapdragon GSR1/GSR2, AMD FidelityFX FSR 1 & FSR 3.1 (SDK 1.1.4) | Included in `dm/gfx/vk_android/{gsr2,fsr3,sgsr}` and `dm/third_party/fidelityfx-*` | BSD-3-Clause (GSR1/2) / MIT (FSR 1/3.1) |

---

## 2. Verified Toolchain & Build Dependencies

- **Android NDK:** `28.2.13676358` (`arm64-v8a`, minSdk `33`, 16 KiB ELF page alignment `-Wl,-z,max-page-size=16384`).
- **Build tools:** Gradle wrapper (`8.14.3`, AGP `8.13.2`), CMake `3.22.1+`, Ninja, JDK `17+`.
- **Python:**
  - **Python 3.12+** on `PATH` for CMake's `dm/games/game.py` codegen (Python 3.10 fails on f-string backslashes in `game.py:544`).
  - **Python 3.14** (or 3.12+ with `backports.zstd`), `capstone>=5,<6`, `lz4`, and `zbic` (for system 22.0.0+ titles) to run `scripts/pack_android.py`.
  - Optional: `fontTools` for generating `nintendo_ext.ttf` button glyphs at APK build time.
- **Shader translation toolchain:**
  - .NET 10 runtime (for `dm/gfx/tools/dmsh_xlate_bin/`) and .NET 10 SDK (only when building `libdmsh_xlate.so` via `android/ondevice/build.sh`).
  - `spirv-val` (SPIRV-Tools, `--target-env vulkan1.3`).
- **Shader chain constants in this tree:**
  - `DMSH_CHAIN = "56313b1377c4"` (`dm/gfx/nvn/dmsh_chain.h`)
  - `DMSH_VK_CHAIN = "d03315c6ebfe"` (`dm/gfx/nvn/dmsh_chain_vk.h`)
  - `DMSH_VK_ABI = "d6bbe7e8ec4d"` (`dm/gfx/nvn/dmsh_chain_vk.h`)
  - PRAGMATA (`0400C76024710000`) `dmsh_chain.py --inputs` digest: **`9ab5e5229097`**
  - Translator source tree digest (`dm/gfx/tools/xlate_tree.py`): **`d0bf235e00e28aa3`**

---

## 3. Exact Build & Pack Commands

### A. Build On-Device Packer Stage (once per toolchain/translator update)
```bash
android/ondevice/build.sh /path/to/pack-work
```
Produces `/path/to/pack-work/stage` (`libpython3.14.so`, `libnxpack.so`, `libzbicdec.so`, `libcra.so`, `libdmsh_xlate.so`, `libSPIRV-Tools-shared.so`, `python/`).

### B. Build Clean Public APK (No Proprietary NPU Assets)
```bash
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
*(Pass `-PnxPackEngine=fake` instead of `-PnxPackStage=...` for Java/UI-only compile checks without building the on-device packer stage.)*

### C. Prepare PRAGMATA from Your Own Legal `.nup` or Dump Folder
```bash
# Rewrite main + sdk only (shaders compile on-demand via DM_VK_LAYER=1 on device):
python3 scripts/pack_android.py "/path/to/PRAGMATA.nup" --no-shaders

# Or full PC pack including all 36,779 SPIR-V shaders (requires .NET 10 + spirv-val + zstd):
python3 scripts/pack_android.py "/path/to/PRAGMATA.nup"
```

### D. Build `PRG Turnip` Driver (Adreno 830)
See [`turnip-driver/README.md`](../turnip-driver/README.md): check out Mesa `db6c407`, apply `turnip-driver/prg-turnip-a830.patch`, cross-compile `libvulkan_freedreno.so` for Android `arm64-v8a` (API 34+, 16 KiB page alignment), rename to `vulkan.prg_turnip.so`, and zip with `turnip-driver/meta.json`.

---

## 4. What Is Excluded and What Can vs. Cannot Be Reproduced

| Item | Included Here? | Reproducible from This Repo Alone? |
|---|---|---|
| Clean ARM64 APK (`libnxhost`, `libnxprofile_0400C76024710000`, GSR2, FSR 3.1, MEMU, 12 GB RAM stack, `PRG Turnip` support) | **Yes** | **✅ Yes** (verified clean build: `30.62 MB`, 0 proprietary files). |
| PRAGMATA `.nup` / dump code rewriting (`main` + `sdk`) & SPIR-V shader translation | **Yes** (tools + profile) | **✅ Yes** with your own legal PRAGMATA v196608 dump. |
| `PRG Turnip` Mesa/Turnip driver (`prg-turnip-a830.patch` + `meta.json`) | **Yes** | **✅ Yes** (applies cleanly to upstream Mesa `db6c407`). |
| Full source of RE Engine DRS (`prg_render_scale.c`) & Native Vulkan Compute FG ×2 (`vka_framegen.c`, `fgui/native/*.comp`) | **Yes** | **⚠️ Source compiles**, but runtime activation currently requires FSR 4 P26-720/1080 unless a developer wires them to GSR2. |
| Qualcomm QNN HTP v79 runtime & FSR 4 P21/P26 binary graphs | **No (proprietary)** | **❌ No** — requires user-supplied assets via `-PnxFsr4Npu=true -PnxFsr4AssetsDir=<dir>` on SM8750 only. |
| `Lossless.dll` (classic LSFG) | **No (proprietary)** | **❌ No** — user-supplied proprietary file. |
| 23 offline per-shader SPIR-V delta tables (`vka_ev_*.inc`) & P26 pass-28 tiled K2 blob (`vka_astra_k2.inc`) | **No (excluded)** | **❌ No** — intentionally stubbed (`vka_evolution.h`, `vka_astra_k2_multi.h`) so no game-derived or third-party compiled shader blobs are redistributed. Private lab FPS numbers in [`VALIDATION.md`](VALIDATION.md) depend on these excluded blobs + NPU assets and cannot be reproduced verbatim without re-implementing them as generic C passes or regenerating them locally from a user-owned dump. |

---

## 5. Redistributable Auxiliary Binaries Present in This Tree

This repository is **not pure source code**: in addition to C/C++/Java/Python/C#/GLSL sources, it retains redistributable open-source helper binaries. All upstream game screenshots (`docs/images/`, `wiki/images/`) and CI/issue templates (`.github/`) were removed.

| Path | Provenance vs. `7ba48a0` | License | Verification / Source Correspondence |
|---|---|---|---|
| `dm/gfx/tools/dmsh_xlate_bin/{dmsh_xlate,Ryujinx.Common,Ryujinx.Graphics.Shader,Spv.Generator}.dll` | **4 locally rebuilt DLLs** (rebuilt from the 10 modified `.cs` files in `dm/third_party/ryujinx/src/Ryujinx.Graphics.Shader/`, `+171 / -30` lines over `7ba48a0`) | **GPL-3.0-or-later** combined (`InstEmitAmpereMesh.cs`, [`COPYING.GPL-3.0`](../dm/third_party/ryujinx/COPYING.GPL-3.0)) + **MIT** files (`LICENSE.txt`) | **Verified correspondence:** `tool_lock.xlate_source_sha()` (`7316b83422981976`) == `dmsh_xlate.dll --source-sha` (`7316b83422981976`) == `dmsh_chain.lock` (`dmsh_xlate.dll 60f77ad361c244f5`, `Ryujinx.Graphics.Shader.dll af8a4fbb98d1861b`, `Ryujinx.Common.dll 8d45402958f15b4a`). Rebuilds cleanly from in-tree C# via `dotnet publish dm/gfx/tools/dmsh_xlate/dmsh_xlate.csproj -c Release` (producing `--source-sha 7316b83422981976`), `0` embedded personal paths. |
| `dm/gfx/tools/dmsh_xlate_bin/` (remaining 56 .NET/Humanizer DLLs, macOS `dmsh_xlate`, `dmsh_xlate.pdb`) | **Unmodified** from Banana Native `7ba48a0` | **MIT** (.NET/Humanizer/Gommon/MsgPack) | Dependency assemblies used by `scripts/pack_android.py` & `dmsh_build.py`. |
| `dm/gfx/tools/spirv_cross_bin/spirv-cross` (`6.12 MB`) | **Unmodified** from Banana Native `7ba48a0` | **Apache-2.0 / MIT** (`LICENSE`, `LICENSES` in same directory) | Upstream macOS SPIRV-Cross helper (`build.sh` in same directory); unused on Android builds. |
| `android/app/gradle/wrapper/gradle-wrapper.jar` (`43 KB`) | **Unmodified** from Banana Native `7ba48a0` | **Apache-2.0** | Standard Gradle 8.14.3 wrapper for `./gradlew`. |
| `dm/third_party/fonts/NotoSans-Regular-subset.ttf` (`430 KB`) | **Unmodified** from Banana Native `7ba48a0` | **SIL Open Font License 1.1** | Built into host overlay text rendering. |
| `dm/tools/fuzz/corpus/**/*.bin` (19 files, `50 KB`) | **Unmodified** from Banana Native `7ba48a0` | **MIT** | Synthetic regression inputs for `nacp` / `shader_split` tools. |
