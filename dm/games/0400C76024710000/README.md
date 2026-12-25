# PRAGMATA (`0400C76024710000`)

A Switch 2 game: update v196608, SDK 20.5.15 built for the Switch 2 (`Ounce`), NVN2. Capcom's RE Engine, with Havok and Wwise. Modules `main` and `sdk`; `subsdk0` and `subsdk1` (C / libc) are not loaded. It plays on the Mac: the title, a new game's intro (the ship, the tower and the lunar base; last run on chain `79939b004bb5`) and, with the save those runs left, walking through the station's first rooms (chain `d24f05cf9d78`). Tested on an M4 Pro (48 GB) only.

## What it needs

| Setting | Where | Why |
|---|---|---|
| `mem_reserve 0x140000000`, `mem_alias 0x118000000`, `mem_stack 0x10000000`, `app_pool 0x240000000` | [`game.tsv`](game.tsv) | the Switch 2's 9 GB pool; `main` sets a heap. On the Mac the host's own alias default applies: in its first 15 s the game's regions reach alias +38.41 GB, one request of 32 GB among them, so the profile's 4.38 GB alias region (the iPhone layout) is not enough as it is |
| `sys_resource 0x1400000` | `game.tsv` | the NPDM declares 20 MB, so virtual address memory is on |
| `modules main sdk` | `game.tsv` | `main` takes nothing from the two subsdks that the host does not supply |
| `romfs_marker re_chunk_000.pak`, `zip_store .pak:.metallib` | `game.tsv` | the RomFS is three RE Engine PAKs (12.86 GB) |
| `shader_groups re_chunk=sdf` | `game.tsv` | the shaders are [SDF definitions inside the PAKs](../../../docs/reference/shaders.md#sdf-definitions-in-re-engine-paks) |
| `depth_mode zero` | `game.tsv` | the game calls `nvnDeviceSetDepthMode` with near = 0 |

There is no game-specific patch and no rewriter cut. The profile is the NSP script's guess from the survey, unchanged; only v196608's build row exists, and the base game has not been run.

## Shaders

36,779 in [`shader_map.tsv`](shader_map.tsv): 18,406 pixel, 10,829 vertex, 6,880 compute, 539 mesh, 62 domain, 33 hull, 30 geometry. On chain `dfd5e3048b0b` all 36,779 build and none is lost; a full Mac build with nothing cached took 82 minutes with 10 jobs on the M4 Pro (other work running beside it for part of the time), 39 minutes with the Metal compiles cached.

- Resolved on chain `ed49d5de5fe9`: pixel shader `c4ac3ca598cea32e` built, but a render pipeline with it ended Apple's compiler service, with each of its three vertex shaders (`02721ccb12f9f810`, `467d5368b677b114`, `7a8f2da68bafd2d3`): `XPC_ERROR_CONNECTION_INTERRUPTED`, a fatal error under `llvm::MCObjectStreamer::emitInstruction`. A jump Apple's GPU compiler cannot encode: the mask of a tested bit 0 is now written without its compare. Checked offline and through the compiler service on its translation (macOS 26.6.2, M4 Pro), and in a full Mac build on macOS 27.2 on an M6 (chain `02a94e855ee3`, this change on an earlier main): all 36,779 shaders, the pipeline prebuild of all 48,957 pairs with none failed, and a run on a fresh save from the first-start screens through the title into the intro on the ship, with no new red line. A `prebuild_failed.tsv` written before lists the pairs until the library's stamp changes.
- Resolved on this chain: 65 shaders with FRND of a half, 24 pixel shaders reading one handle as a texture and as an array (their alpha test entry points failed with them), 2 domain shaders under [the one-lane subgroup rewrite](../../../docs/reference/shaders.md#subgroup-operations-rewritten-for-a-one-lane-subgroup), and 21 on three instruction forms; on `dfd5e3048b0b`, pixel shader `4a9d4507eea6c837` with IPA at an offset and the barycentric coordinates.

## Driving it on the Mac

`python3 scripts/build_ipa_from_nsp.py <folder> --platform mac` builds the Mac shaders and the host and prints the run command. In a window, `DM_PSO_PREPARE=0` skips the prepare step, which otherwise builds 48,957 pipelines before the first frame. The title is up about 90 s after boot; through `DM_CTL`, `A` (title), `A` (New Game), `A` (Standard), then left and `A` (Yes) start a new game, which plays its intro (the ship, the tower, the lunar base). With a save from an earlier run the same presses put the player in the station, where the left stick walks; which menu entries they chose there was not looked at.

Measured on the M4 Pro, in a 1920x1080 window: 60 fps at the title, 44 to 52 fps walking through the station's first rooms over four runs, with pipelines still compiling in the background. Whether the game's own target there is 60 or 30 is not known.

## Found on this game

- Android LAB, update v196608: [serialized speculative event gates](../../../docs/reference/nvn-objects.md#serialized-speculative-event-gates-on-a-shared-vulkan-queue) ran in bursts of 8–10 on Turnip in the long PoolGen V2 log. Frame 70666 took 1952.3 ms with 70.8 ms of GPU work. Scheduler correction validated offline. Combat and sustained FPS remain open.

- Android LAB, update v196608: [failed submission retirement](../../../docs/reference/rendering.md#failed-submission-retirement-on-the-vulkan-replay) was reproduced and corrected offline in the CAND53A stable source base. The baseline keeps global Descriptor Buffer, Wave64 and FSR4 Defer off.

- Android LAB, update v196608: the bridge profile includes [dispatch intervals without a known group count](../../../docs/reference/rendering.md#a-direct-compute-dispatch-with-an-empty-grid-prepared-unused-resources). The direct empty-grid optimization is validated offline.

- Android LAB, update v196608: the CAND59 bridge benchmark recorded 17.45 FPS with FSR4 P26 and 20.15 FPS with GSR2, with about 48 ms of GPU busy time in both. The sampled FSR4 cumulative means were 13.92 ms from split to prefix-fence completion and 16.42 ms total. [Submitting closed graphics passes before an FSR4 evaluate](../../../docs/reference/rendering.md#submitting-closed-graphics-passes-before-an-fsr4-evaluate) passed offline checks. Timing and eligibility on the physical scene are open.

- Android LAB, update v196608: [FSR4 asynchronous prefix wait and speculative suffix recording](../../../docs/reference/rendering.md#waiting-for-the-fsr4-prefix-on-the-npu-worker) are experimental and await device validation.
- Android LAB, update v196608: the CAND31C Lunar benchmark on non-identical initial conditions reported 18.64 FPS for FSR4 Balanced with FG, 19.22 without FG, 24.16 for GSR2 without FG, 22.83 with FG, and 20.05 for FSR4 Turbo without FG. The Turbo log gives 2.87 ms median sampled HTP. The experimental [FSR4 post recorder](../../../docs/reference/rendering.md#recording-the-fsr4-post-dispatch-during-npu-inference) awaits device validation.
- Android LAB, update v196608: the historical exterior lunar base sample recorded 15.5 FPS and 57.1/60.4 ms median/p90 GPU busy. The profiled frame includes mesh emulation, culling compute, shadows and deferred passes. The decoder-start transition earlier in the run has a separate loading stall. A frame-synchronized video of the exact shot was unavailable. [Mesh draws through compute](../../../docs/reference/rendering.md#mesh-draws-through-compute-android).
- Android LAB, update v196608: the CAND30D long run reported eight emergency discards of [GPU-written images](../../../docs/reference/rendering.md#a-gpu-written-image-evicted-and-made-again-empty-android). The log reports loss of the old contents. It does not show whether the game sampled them before rewriting them. The preservation setting is present in CAND31A and awaits device validation.

- Android LAB, update v196608: CAND61 repeatedly [shrunk and regrew mesh arenas](../../../docs/reference/rendering.md#a-mesh-emulation-arena-shrank-before-the-same-workload-returned). The bounded retention change was validated offline.

- Android LAB, update v196608: Heavy CAND63 windows recorded about 297–303 mesh draws and up to 20.3 batches per frame. [Using already cleared mesh allocation counters](../../../docs/reference/rendering.md#mesh-emulation-cleared-the-allocation-counter-between-batches) reduces transfer commands at those batch boundaries. Validated offline. Device timing remains open.
- Android LAB (2026-12-22): 9,787 of 10,725 vertex shaders (430,849 sites) and giant non-`ev_sbuf_vec` fragment shaders hit [StorageBuffer word-index arithmetic blocking 4x vectorization on Turnip](../../../docs/reference/shaders.md#storagebuffer-word-index-arithmetic-blocking-4x-vectorization-on-turnip) (`DM_VK_SBUF_VEC_GEN`, `vka_spv_sbuf_vec`). Validated offline on Turnip Adreno 830 IR3; physical device timing remains open.

- A registered build without the profile's DLC stops at the shader split: resolved; `re_dlc_000.pak` holds 45 of the game's shaders, which are now the game's rows in `shader_map.tsv` (36,779 shaders with the DLC, 36,649 without).
- Compute dispatches past the pipeline's thread limit: resolved, found offline (no M1 or M2 run): 73 of its 255 compute shaders above 384 threads (69 of them 1,024 threads) took more registers on `applegpu_g13s` / `applegpu_g14g` than their size allows, so on an M1 or M2 their dispatches ran nothing; with the local size on the kernel all fit, and the M4 Pro's code is unchanged. What each draws is not known.
- H.264 parameter sets past the eighth argument: its opening movies.
- More than 1,024 mapped runs in a sparse pool: the GPU hang 3 to 4 minutes into the intro.
- Pages changed under a buffer the GPU still uses: absurd indirect dispatches and a hang while it maps and unmaps sparse pages.
- A sparse pool's runs replaced in two steps: mesh shaders `765e6d9d2588ce70` and `5aab38bb5ba67ef7` bound to a dummy buffer for a frame.
- Queue builder size getters: read after `SetDefaults` as it makes its queue.
- Float blend clamp: it sets 1.
- A sync never fenced since its Initialize is signalled.
- The provoking vertex is the first: it sets mode 0.
- A 1D array texture uploaded as its layer count of rows per layer: its light-profile lookup table.
- A loop exit's subgroup block run by the lanes of every iteration together: resolved, found offline: compute shader `607ceeefb9478700`'s warp-aggregated `SURED.MIN` mixed keys, and 11 other compute shaders have the same shape. No picture has been traced to it.
- [Touch gestures recognized from the touch points](../../../docs/reference/services.md#touch-gestures-recognized-from-the-touch-points).
- [SDF definitions in RE Engine PAKs](../../../docs/reference/shaders.md#sdf-definitions-in-re-engine-paks).
- Pool tables that held only their own texture type: Cabin's monitor face (sprites read as 2D arrays) and every cube map read by handle.
- Integer outputs told by the pipeline's targets.
- Mesh shader per-primitive system values: the primitive count overwritten, the primitive id lost.
- Mesh shaders that also address their vertices as records.
- Mesh shaders that read their own outputs back.
- Threadgroup stores in warp-synchronous code.
- FSETP / ISETP pairs on their own accumulator, and IMAD's B.
- The shared compare-and-swap loop retries with the value it got.
- Ampere forms with a handle in a register, and SURED's other operations.
- [Ampere BMSK and the read of a covered pixel](../../../docs/reference/shaders.md#ampere-bmsk-and-the-read-of-a-covered-pixel).
- A guard band cull in every vertex shader (0x80d).
- MEMBAR is a fence, not a barrier.
- NVN2 compute's second push block holds buffer entries: the hang at frame ~1,300.
- NVN2 graphics stages' buffer banks (c\[25\] to c\[29\]) are push blocks: the black title and structures: the root cause.
- Uniform words read through a buffer address (cx).
- [Pixel `c0 + 0x620`: the sample index and GLSLC's sample position table](../../../docs/reference/shaders.md#pixel-c0--0x620-the-sample-index-and-glslcs-sample-position-table).
- Global memory at a storage buffer's address on some paths only.
- Bindless constant buffer handles in the hardware's layout.
- Handles a shader computes index the pools: 65,241 deleted texture reads in 8,630 shaders, the intro a saturated cyan.
- A handle loaded from memory on one path only: compute shader `02e1292114121308` did not load.
- 64-bit image max and min (SURED.MAX.U64).
- One handle read as a texture and as an array: 24 pixel shaders did not compile.
- FRND of a half (FRND.F16): 65 shaders did not translate.
- Ampere forms met on PRAGMATA: 21 shaders.
- [Subgroup operations rewritten for a one-lane subgroup](../../../docs/reference/shaders.md#subgroup-operations-rewritten-for-a-one-lane-subgroup): two domain shaders.
- A base the GPU compiler cannot encode cost the whole offline archive: three bases with pixel shader `c4ac3ca598cea32e`.
- Reads past a storage buffer bound by address: the colour wash in the R53 hangar ([GitHub issue #2618](https://github.com/seedds/nxnative/issues/2618)). The GI voxeliser `ef4ad01151918469` read past the one run mapped at the base of a sparse pool; its reads past the bound memory now give 0. Open: the hangar retest (no save near it here).
- IPA at an offset, and the barycentric coordinates: pixel shader `4a9d4507eea6c837` did not translate; NVN2's sample position table is signed from the pixel centre.

## Open

- `[RED] nvnCommandBufferSetFloatBlendClamp 1 …: Metal stores infinity`, once: the game asks for float blend results that overflow to become the largest finite value, which Metal cannot do (Float blend clamp); a platform limit, and no frame has been seen to differ.
- `[RED] stage 5 cb1 has no uniform buffer bound: shader 9d5de89b049f5915_b`, once: not a fault of the host. The game leaves the slot unbound, and the shader bounds each read of a slot by the size in its handle (`index < size`, the handle row the host writes: 0 for an unbound slot), so the read gives 0 as it does on the console. The line reports the unbound slot, which the host cannot tell from a missed bind; it stays.
- `[RED] queue 4: an event wait has held it 8.1 s`, once in one run, as the game left the title: the wait sat inside a frame of 11.9 s, 11.6 s of it 29 pipelines compiled at first use (the run skipped the prepare step), so the producer's submission was late, not missing. Not seen in the two runs after it.
- The shader under [Shaders](#shaders).
- How long the prepare step's 48,957 pipelines take on a first start has not been measured. A `pso_manifest.tsv` has not been recorded. Combat, later areas, a long session and iOS are not tested; the alias region above has no iPhone answer.

## Android LAB P26 K2 validation (2026-12-22, open)

On TURBO+SPAN, the 704x396 input with P26-1080 used the stock K2 shader.
The slowest five-second interval in the 16:30:36 session averaged 22.9 FPS.
Frame 4515 took 66.6 ms with 49.6 ms of GPU work and no new pipelines.
These measurements predate the multi-resolution change.

The candidate specializes the tiled pass for the initial input on the Turnip
A830 timeline path for P26-720 and P26-1080. Check the DM_VK_ASTRA_K2
activation line for the actual input and graph. Changing the input requires
a restart. DM_VK_ASTRA_K2=0 selects the stock pass. The 18 variants passed
offline pipeline creation. Image quality, GPU time and memory use during
gameplay remain unverified.

## Android LAB G-buffer material reads (2026-12-22, open)

The city and combat samples include ff926debd975705d in the four-color
G-buffer pass. The timeline records mixed pass costs only. In this module,
a size shifted by four gates 37 independent fragment material reads. The
candidate groups equivalent bounds under 16 predicates. With texture pool
feedback, the offline Adreno 830 compiler emitted 1678 instructions instead
of 2184 with the same registers and wave limit. Physical validation is open.
Check the ASTRA GBUFFER log marker before attributing any runtime change.

## Android LAB FrameGen VSync-grid pacing (`ASTRA FG GRID R2`, 2026-12-22, resolved)

Live Snapdragon 8 Elite telemetry confirmed that anchoring `Real(N)` to the 120 Hz hardware VSync grid using measured SurfaceFlinger latch latency (`L_est ~ 9.8–11.0 ms`, `95–97.6%` exact VSync hits) with a strict `>= 1*R` monotonic floor for `Real(N) -> Gen(N+1)` reduced uneven triplet cadence at 30 FPS from `232–300/300` (`mgd = 13.8–17.3 ms`) to `5–20/300` (`mgd = 0.63–1.65 ms`) in Shelter and `7–12/300` (`mgd = 1.04–3.64 ms`) in City, and from `134–142/300` to `50–68/300` in heavy combat, with `0 DEVICE_LOST` and `MemAvailable min = 836 MiB`. In `0.1-astra-vs-sbuf-r3`, `ASTRA FG GRID R2` was decoupled from `it.duet.pipe` via a dedicated `fg_grid_ticket` so non-DUET upscalers (including SGSR2 `GSR2-Next`, which previously fell back to `uneven = 174–203/300`) receive the same VSync-grid anchor without changing FSR4/DUET `velocity_ticket` behavior.

## Android LAB general StorageBuffer 4x vectorization (`DM_VK_SBUF_VEC_GEN`, 2026-12-22, open)

`vka_spv_sbuf_vec()` (`DM_VK_SBUF_VEC_GEN`, restart, default `3`: VS `>= 4` sites + giant FS `>= 128` sites + post-MEMU emulated MS `>= 4` sites after `vka_ev_mesh_output()`) runs after all SHA-256-pinned recipes and uses a private read-only-seeded pipeline cache suffix (`.v1`/`.v2`/`.v3`). Offline Turnip Adreno 830 IR3 verification (`spirv-val --target-env vulkan1.3`, Clang ASan/UBSan, `161,968` exact 32-bit differential checks):
- 60/60 catalog VS shaders (`3,080` sites, idempotent): `VS0` & `VS2` `cat5 2,466 -> 984 (-60.1%)`, `ins 50,926 -> 47,763 (-6.2%)`, `0` new spills, `0` wave drops. Live gameplay VS leaders `0043274b`/`0352b058` drop `cat5 156 -> 39 (-75.0%)`; `55c32947`/`48887e18` drop `38 -> 11 (-71.1%)`; `f049e22a` drops `36 -> 9 (-75.0%)`.
- 20/20 giant non-`ev_sbuf_vec` catalog FS shaders (`>= 128` sites): `cat5 6,650 -> 3,512 (-47.2%)`, `ins 220,365 -> 206,272 (-6.4%)`, `STP 854 -> 816` (`0166af90` `26 -> 0`, `00075bcd` `15 -> 3`, `010844eb` `w 8 -> 10`), `0` wave drops. Hot City transparent FS `9d620b5dfc4308e6` (`351` sites): `cat5 430 -> 203 (-52.8%)`, `STP 17 -> 6 (-64.7%)`.
- 533/535 post-MEMU emulated MS shaders (`14,350` sites, 100% ASan/UBSan + idempotence + `spirv-val` PASS); full **533/533** Turnip A830 IR3 benchmark (`0` compile errors, `STP 0 -> 0`, `LDP 0 -> 0`, `0` `cat5` increases): 11 shaders dropped occupancy (`8 -> 6 waves` / `24 -> 32 regs` on 8 shaders `4018558ec13a9f59`, `4d1c75b0cb643fa5`, `57f2ba630d928f6d`, `87f1eb020e0ac6ec`, `53a63eb054942e85`, `53d6abc475ac8291`, `60a964b6798a0a8d`, `f9867a33bd8832ee`; `10 -> 8 waves` / `19 -> 24 regs` on `487e6e24b2a8baf1`, `bc51d8ba213df6c6`; `14 -> 12 waves` / `13 -> 16 regs` on `2ed7cd320254f57a`) and are excluded via `memu_sbuf_vec_excluded()` in `vka_memu.c` (`0.1-astra-vs-sbuf-r7`). Remaining **522/533** active MS shaders: `cat5 21,051 -> 15,017 (-28.66%)` (`-27.53%` across all 533), `ins 4,148,794 -> 4,129,763 (-0.46%)`, `0` wave drops, `0` reg increases, `0` spills (`0560d93e` `cat5 83 -> 54, -34.9%`).
Physical FPS and frame-time impact on the POCO F8 Pro remain open. Check `DM_VK_SBUF_VEC_GEN` log markers before attributing any runtime change.

## Android LAB GSR2-Next V5 cooperative LDS + FP16 upscale (`DM_VK_GSR2_LDS`, 2026-12-22, open)

Live SGSR2 telemetry (`0.1-astra-vs-sbuf-r3`) confirmed `ASTRA FG GRID R2` on `GSR2-Next 2-pass direct` (`768x432 -> 1536x864`), dropping uneven triplet cadence from `174–203/300` (`mgd = 10.5–11.6 ms`) to `9–18/300` (`mgd = 1.74–2.32 ms`) at `28.6 C` max and `0 DEVICE_LOST`. Offline Turnip Adreno 830 IR3 profiling showed stock `vka_gsr2_v5_upscale` running at `8 waves / 24 regs / c5=25` across `1.33M` output pixels with 640 redundant `YCoCgDisocc + CurrMeta` fetches per `8x8` tile. `gsr2_grid_lds.comp` (`DM_VK_GSR2_LDS=1`, live, default `1`, gated on `iw <= ow && ih <= oh`) adds cooperative LDS tile caching (`640 -> 52` fetches/tile), separable Gaussian `exp2` (`9 -> 6`), and FP16-safe color math (keeping coordinates, UVs, Catmull-Rom taps, `clip_aabb`, and final HDR `exp2` in `highp`), doubling Adreno 830 occupancy (`8 -> 16 waves`, `24 -> 12 regs`, `0` spills) while passing the full Lavapipe Vulkan visual equivalence suite (`0.000000` grid delta, finite HDR/NaN/Inf, all three 6-frame sequences). Physical GPU frame-time impact on Adreno 830 remains open.

## Android LAB Terradomo single-frame geometry flash (`DM_VK_MEMU_NO_OVERFLOW`, 2026-12-22, resolved)

Live A/B isolation in Terradomo ruled out LSFG (`DM_LSFG=0`), GSR2 (`DM_VK_DLSS=2`), dispatch barriers (`DM_VK_DISPATCH_ORDER=1`), pass/depth/barrier elision (`DM_VK_RP_CONT=0`, `DM_VK_DS_STORE_NONE=0`, `DM_VK_PASS_KEEP=0`, `DM_VK_PASS_CLEARS=0`, `DM_VK_BAR_DEDUP=0`), and HDR/Bloom NaN/Inf (`DM_VK_NANSCAN=1`: 0 NaN/Inf in all render passes and HDR color buffers; SSR compute `76ee8257b9c50a14` only stores sky ray-miss distance `+Inf` in alpha with RGB clamped to `[0, 65504]`). Frame-by-frame capture proved that the ~6 s full-screen white/skybox flash was mesh emulation arena overflow (`187` overflows, `grows=184`, `shrinks=205` in 14 min) dropping scene geometry for one frame; disabling `DM_VK_MESH_EMU_SHRINK=0` live stopped the ~6 s floor flicker immediately. In `0.1-astra-vs-sbuf-r5`, [DM_VK_MEMU_NO_OVERFLOW](../../../docs/reference/rendering.md#mesh-emulation-arena-shrink-and-overflow-cycles-dropped-scene-geometry-for-a-frame) eliminates steady-state shrink-overflow cycles and step-up overflows without raising peak RAM (`ASTRA STREAM ARENA` logs `pregrows=`); live Adreno 830 verification in Terradomo confirmed `>1 min` with `0` flashes, `grows=6 -> 6` (`0` new overflows), `shrinks=8 -> 8`, `live=4 (224 MiB)`, and `MemAvailable=1007–1056 MiB`.
