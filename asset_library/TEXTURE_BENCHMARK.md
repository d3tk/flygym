# Texture-only environment benchmark

`scripts/assets/benchmark_scene_textures.py` holds scene geometry, terrain,
placements, lighting, camera path, renderer settings and output resolution fixed.
It tests the current partially buried outdoor-waste scene at seeds 0, 1 and 2.
No fly, physics, FlyVis inference or video encoding is included.

| Label | Surface texture resolution cap |
| --- | --- |
| No textures / 0% | Color, normal and roughness texture layers removed |
| 256 | Maximum side 256 pixels |
| 512 | Maximum side 512 pixels |
| 1024 | Maximum side 1024 pixels |
| 2048 | Maximum side 2048 pixels |

Pixel caps are explicit; they are not perceptual quality percentages. Maps retain
aspect ratio and are never upscaled. Sources are the imported high-resolution
maps, except soil which uses the existing 2K source maps. Some source images are
smaller than 2K, and constant maps remain small. Normal vectors are renormalized
after resizing. Displacement-derived terrain geometry does not change.

The no-texture baseline uses one constant color per material (source-map mean computed in
linear RGB and encoded back to sRGB for material parameters) and mean roughness. It removes normal detail. The small ambient
image-based-lighting cube stays fixed in every condition, including 0%, so this
is zero **surface** texture maps rather than a different lighting experiment.

## Measurements

Run each condition in a fresh process on one exclusive NVIDIA A40 via Slurm.
Use three repeats per seed and cap (45 processes total), in randomized order
within each repeat. Each process renders an initial frame, warms up over 60
camera-path frames and measures 300 frames at 1440×1080. All frames include
camera changes, scene update, Filament Vulkan rendering and synchronous CPU RGB
readback. Report end-to-end FPS, median/p95/p99 frame time, model/data loading,
context-to-first-frame time, host peak RSS, GPU resident and observed peak VRAM,
utilization, power, temperature and clocks.

GPU telemetry comes from `nvidia-smi` every 250 ms. VRAM is whole-device use on
the exclusive GPU, with pre-context baseline and post-warmup/end readings. It is
not an exact allocator peak. Filesystem and driver caches are not explicitly
flushed; loading times are descriptive rather than cold-cache guarantees.

`prepare SCENE SOURCES_JSON NEW_OUTPUT` generates all five variants; sources JSON
maps MJCF texture names to their highest available PNG paths.
`run VARIANT NEW_RESULT.json` benchmarks one variant and saves an overview PNG.
The output batch script records the actual cluster paths and condition order.

This measures one environment at a time. It does not measure maximum world
capacity or establish whether textures will be shared in a future batched
renderer. FPS is specific to this resolution, camera path and scene complexity.

## Results and diagnostic

[Local report](../.output/texture-benchmark-2650223/index.html), Raider job
2650223: all 45 conditions completed. Three-seed averages are approximately
119–120 FPS for every cap; resident device memory is 232 MiB with no surface
maps, 241 MiB at 256, 263 MiB at 512, 352 MiB at 1024 and 662 MiB at 2048.
The 512 cap saves about 399 MiB (60%) compared with 2048 in this workload.
The report includes raw frame times, GPU telemetry, loading/RSS statistics,
per-seed plots and matched sample images.

The near-120 FPS plateau and low GPU utilization do not establish an uncapped
GPU throughput limit. A separate 15-process diagnostic (Raider job 2650234)
uses equivalent low-level render/readback requests to retrieve Filament's
latest denoised GPU frame duration, alongside active CPU process time and
camera/scene update wall time. It keeps the same 60 warmup / 300 measured
frames and settings. The current benchmark script records these diagnostic
fields; the original 45-run script snapshot remains in the result bundle.
GPU timing statistics are not interchangeable with end-to-end frame times or
an achievable batched FPS prediction. The cause of the plateau was not fixed
as part of this texture benchmark.

The 0% baseline was rerun with corrected material color encoding (Raider job
2650241). The initial fallback accidentally supplied linear values to an sRGB
material field. The report selects all nine corrected primary runs and three
corrected GPU probes from `corrected-zero/`; superseded originals remain for
provenance and are excluded from reported statistics and sample comparisons.
The corrected primary runs use the same original high-level worker as the
other four texture levels. Denoised GPU timing remains approximately 2.8 ms
across all five conditions in the diagnostic sweep.
