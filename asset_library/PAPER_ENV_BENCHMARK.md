# Original paper environments: collection and rendering benchmarks

The local `../auto-fly-test` release and `../autonomous-drosophila` repository
were checked against remote `main` with HTTPS fast-forward pulls. Both were
already current and clean. Exact committed archives were staged under
`/p/work1/declank/flygym-paper-env-benchmark-20261117` on Raider. Existing server
working trees were left intact. No changes were pushed to either repository.

Source commits:

- Release: `76716820adcd3b7d81d3a09727904504a77344f8`.
- Full repository: `a1413bb10732d12682c69c00865f7c86ae5811fe`.

The two unique arena profiles are `flygym_odor_navigation` (single odor,
3–5 cylinders) and `flygym_intrinsic_exploration` (three odors, 12–50 cylinders).
The full repository's multimodal and mixed-intrinsic configs reuse these arena
geometries. Common Warp environment code matches across repos after removing
import namespaces; additional full-repo differences include a CPU recording
color option, a grooming-file path adjustment, and a layout constant.

## Environment collection

`scripts/assets/benchmark_paper_envs.py` imports the original source directly.
It uses the existing compatible server environment with FlyGym 2.1, MuJoCo
3.9.0, MuJoCo Warp 3.9.0.1 and Warp 1.14.0. Exact package versions and resolved
Hydra configurations are retained in the output. Benchmark hardware is one
exclusive A40 per Slurm job.

The released code is tested at 1, 128, 512 and 2048 worlds. Both full-repo
profiles are also checked at 128 worlds. Environment physics, controller,
contact settings, camera resolution, observations and automatic resets use the
paper defaults. Only world count, random seed and disabled experiment logging
are specified by the benchmark. Each decision advances 1000 physics steps,
0.1 simulated seconds per world.

Five warmup decisions precede three measured blocks. There are ten batch
decisions per block up to 512 worlds, and five at 2048. Each condition runs in a
fresh process; blocks continue the same process and trajectories. Actions are
seeded random samples from the original walking/grooming action set. Timings
include physics, odor/proprioception/vision observations, CPU observation
readback, reward bookkeeping, natural automatic resets and synchronization.
Observation validation is outside measured blocks. No policy inference, PPO
optimization, IDM updates or FlyVis neural inference is included.

Full reset latency is measured separately. Short runs do not guarantee coverage
of every episode-timeout/reset pattern. Termination counts and causes are
retained; finite-observation checks alone are not behavioral validation.
A separate frozen-state eye-pipeline measurement includes BVH refit, both eye
images, ommatidia and pixel reduction on the GPU, without CPU NumPy readback.
Its throughput unit is world observations/second, not single-camera FPS.

A cold, faulthandler-enabled CUDA compilation/capture smoke attempt crashed
natively; its cause was not isolated. Retrying with
its compiled kernel cache passed with graphs enabled, without source changes.
Failed smoke logs are retained separately from performance results. The first
completed collection case was recovered after an unrelated XML export failure
that occurred after all measurements were saved. Arena export now runs
separately through FlyGym's supported `save_xml_with_assets` method.

## Matched Filament scene comparison

The original `ObstacleOdorWorld` builder exports each arena at three layout seeds.
`scripts/assets/prepare_paper_render.py` retains its ground and active cylinders,
omits invisible odor markers and the fly, and applies the outdoor-waste
reference's lighting and cameras. Camera positions/targets are scaled uniformly
from an 800 mm to a 100 mm study area; orientations, field of view, render
resolution and lighting are shared. This compares analogous framing rather
than identical absolute camera positions in differently sized arenas.

Both paper arenas and outdoor waste (512/2048 texture caps) run on the same
exclusive A40 in randomized order, three repeats per seed. Each process warms
up for 60 frames and measures 300 frames at 1440×1080, with Filament/Vulkan and
synchronous RGB readback. The original arena retains its procedural checker
texture. GPU frame timing is collected in an additional diagnostic process per
scene/cap. The unmodified high-level renderer worker from the texture benchmark
is used for primary timings.

These are camera-only scenes, without fly physics. They measure rendering cost,
not the eventual training throughput of rich scenes. The rich assets' collision
pipeline and integration into the batched training renderer remain separate
work. The original Warp eye pipeline and the high-resolution Filament renderer
produce different outputs and should not be treated as interchangeable FPS.

Gallery stills use 60 fixed-camera warmup frames. This is outside all measured
rendering intervals; the paper ground material retains its original reflectance.


The full repository's Git archive excludes `data/grooming.npz`. Its laptop
copy was verified byte-for-byte against the tracked release file (SHA-256
`d5442595bd564fcef8f8f4d0fc4b89269fe40172b37576aaf2c3f942cb4a15ac`)
and provisioned in the isolated server copy. This supplies required data
without changing the environment implementation.

Collection results are consolidated in Raider job 2650432, reusing the eight
completed release measurements from job 2650404 and running the two full-repo
checks. Matched rendering is job 2650415; fixed-camera stills are job 2650425.
The output package retains batch scripts, per-condition logs, versions, source
commits, resolved configs, raw timings, GPU telemetry and SHA-256 manifests.
