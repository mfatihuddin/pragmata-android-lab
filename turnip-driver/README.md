# PRG Turnip (Adreno 830 Mesa/Turnip Patchset)

This folder contains the Mesa/Turnip patchset and AdrenoTools `meta.json` used during PRAGMATA (RE Engine) testing on Adreno 830 (Snapdragon 8 Elite, SM8750, 12 GB RAM).

> [!NOTE]
> **License:** Mesa / Freedreno / Turnip is MIT-licensed. This patchset builds on upstream Mesa/Turnip (`db6c407`) and earlier community Adreno 830 Turnip work (Anka Turnip).

## What the patch adds on top of Mesa `db6c407`

`prg-turnip-a830.patch` (35 files) is the cumulative diff from Mesa commit `db6c407` (`kk: Fix disabling all workarounds`):

- **Adreno 830 bindless VBO & descriptor handling** (stability and descriptor prefetch limits for A830).
- **Early/Late-Z & LRZ stability fixes** for persistent feedback / RE Engine rendering patterns.
- **Bounded CS BO retention** to prevent command-stream buffer object RAM creep on 12 GB devices.
- **Adreno 830 hardware quirks**:
  - `QCTDD11454083` (indexed draw degenerate primitive workaround on A830 KGSL).
  - `QCTDD10982019` (double `pvtmem` size quirk, kept opt-in via `ANKA_A8XX_DOUBLE_PVTMEM=1` to protect 12 GB RAM budgets).
- **Opt-in A830 perf pack** (`ANKA_A830_PERF_PACK`, default OFF; isolated `pipelineCacheUUID`).

## Host integration (`vka_shader.c`)

The Android Vulkan host (`dm/gfx/vk_android/vka_shader.c`) enables its verified Adreno 830 SPIR-V shader rewrites when Turnip reports:

- `VK_DRIVER_ID_MESA_TURNIP`
- `driverVersion == 0x6863063`
- `deviceID` matching Adreno 830 (`0x44050001`)
- Custom driver tag starting with `PRG_Turnip` (derived from `meta.json` `"name": "PRG Turnip ..."`), with backward compatibility for the legacy `Anka_Turnip_1.0.1-a830-bindless-vbo-cand99-ram` tag
- Matching `pipelineCacheUUID` (`c01f4dbdfc1474a6e676ffcc6a525da5`) for the compute/graphics evolution passes (`vka_evolution.h`).

## Applying & building

1. Check out Mesa at commit `db6c407`:
   ```bash
   git clone https://gitlab.freedesktop.org/mesa/mesa.git
   cd mesa
   git checkout db6c407
   git apply /path/to/turnip-driver/prg-turnip-a830.patch
   ```
2. Cross-compile `src/freedreno/vulkan/libvulkan_freedreno.so` for Android `arm64-v8a` (API 34+, 16 KiB page alignment `-Wl,-z,max-page-size=16384`) using your Android NDK Meson cross-file.
3. Strip the binary, rename it to `vulkan.prg_turnip.so`, and zip it together with `meta.json`:
   ```bash
   llvm-strip --strip-unneeded libvulkan_freedreno.so
   cp libvulkan_freedreno.so vulkan.prg_turnip.so
   zip -9 PRG-Turnip-1.0.1-a830-ram.zip meta.json vulkan.prg_turnip.so
   ```
4. Import the `.zip` in the launcher under **Settings → GPU driver**.
