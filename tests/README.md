Install the test dependencies with:

```sh
uv sync --extra dev --extra examples --extra rl --extra warp
```

Run the full suite on a machine with an NVIDIA CUDA GPU and working offscreen
OpenGL rendering:

```sh
uv run --no-sync pytest tests/ -n 4 --tb=short
```

Without CUDA, run the CPU suite and tutorials, plus the Warp tests that can use
its CPU backend:

```sh
uv run --no-sync pytest tests/ -m 'not warp' -n 4 --tb=short
uv run --no-sync pytest tests/warp/ -k 'not TestCheckGpu' --no-cov --tb=short
```

On Linux x86-64 hosts with CUDA 12 drivers (such as Raider), replace the default
CUDA 13 Warp wheel after syncing. NVIDIA publishes a compatibility build of the
same release:

```sh
uv pip install --no-deps 'https://github.com/NVIDIA/warp/releases/download/v1.19.0/warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl'
```

Keep `--no-sync` in the test commands so uv preserves this wheel. See
[NVIDIA's driver requirements](https://nvidia.github.io/warp/v1.19/user_guide/installation.html#cuda-requirements).

Tutorials require `ffmpeg` on `PATH`. Large model meshes are downloaded from
EPFL on first use; the first run can take several minutes. Rendering needs a
working OpenGL context (Linux CI uses EGL/Mesa). `SKIP_RENDERING_TESTS=1` skips
native rendering tests and tutorials when no context is available.

The Warp CPU run checks API and kernel compatibility, but does not validate
CUDA execution, graph capture, or GPU performance. The two `warp` tutorial
notebooks still need a CUDA machine.

Check the documentation and its generated WASM model assets with:

```sh
uv run --no-sync properdocs build
```

MuJoCo 4 upgrade validation (2026-11-12, macOS ARM64, Python 3.14.8):

- Core/examples/packaging/native rendering: 643 passed, 3 skipped. The two
  rendering checks skipped by their Linux-only markers also passed when called
  directly on this Mac; the remaining skip tests the missing Warp extra.
- Warp simulation, recording, rendering, and utility tests on CPU: 85 passed.
- Non-CUDA tutorial notebooks: 9 passed with `ffmpeg` on `PATH`.
- Documentation build: passed (two existing docstring warnings).
- WASM viewer and game models: compiled and stepped 100 times each using
  MuJoCo 4.0.1, with finite state and advancing simulation time.
- Dependency consistency, lockfile, and lint/format checks for changed Python
  files: passed.

Raider CUDA validation (2026-11-12, Linux x86-64, Python 3.14.4):

- Fresh clone of `d3tk/flygym`, branch `mujoco4`, commit
  `798299749a2fe5266ec5fb270e9bcbf05eb01aad`.
- MuJoCo/MuJoCo-Warp 4.0.1, Warp 1.19.0+cu12, NVIDIA A40 (48 GB),
  driver 575.57.08 (CUDA 12.9).
- Slurm job `2623241` on `raider-viz12`, account `odefn5169cyfz`, partition
  `general`, QoS `frontier`: completed with exit code 0 in 10m59s.

| Checks | Passed | Skipped |
| --- | ---: | ---: |
| Core, examples, packaging, Linux rendering | 645 | 1 |
| Warp simulation, recording, rendering, utilities on CUDA | 86 | 0 |
| All tutorial notebooks | 11 | 0 |
| Total | 742 | 1 |

The sole skip checks the missing-Warp-extra error path; Warp was installed.
The GPU tutorials exercised CUDA graph capture with 1,000 parallel worlds,
GPU batch rendering, and trajectory recording/replay. No simulation code
changes were needed for these checks.

The batch script, environment package list, logs, JUnit XML, and executed
notebooks remain on Raider under:
`/p/work1/declank/flygym-mujoco4-validation-results-7982997/`.
Batch script SHA-256:
`19e4ea8d4943c76bbfe501c2746ef458900daa7a92913464a1c382c5051c0d7e`.

Other GPU models, operating systems, and Python versions have not been tested
in this upgrade validation. No comparative performance baseline was measured.

## Before/after physics measurements

`scripts/compare_migration.py` records data without changing physics defaults or
correcting mismatches. Run the same script in isolated checkouts/environments
for `a63dc91` (MuJoCo/MJWarp 3.16.0, Warp 1.16.0) and `7982997`
(MuJoCo/MJWarp 4.0.1, Warp 1.19.0+cu12 on Raider). Use the same allocated node,
asset cache, Python, NumPy, and SciPy versions. Run commands from each checkout
so the recorded Git revision identifies the code being imported.

For each backend (`cpu`, `cuda`) and case (`nmf_tethered`, `nmf_flat`,
`nmf_mixed`, `flybody_flat`, `muscle`):

```sh
# First old-environment run creates the shared input/state reference.
python /path/to/compare_migration.py record --case nmf_flat --backend cpu \
  --output results/old-cpu-nmf_flat-r1.npz \
  --reference results/reference-cpu-nmf_flat.npz --create-reference
# Repeat with the old environment, then run twice with the new environment.
# Keep the same --reference; change --output to *-r2.npz, new-*-r1.npz,
# and new-*-r2.npz. Never regenerate the reference between versions.
```

Run `python scripts/compare_migration.py compare results` after the complete
matrix to produce `REPORT.md`, `details.json`, `metrics.csv`, and RMSE plots.
Each recording also includes package versions, code/script/reference hashes,
compiled model parameters, mesh hashes, and errors/nonfinite values.

Each rollout uses 10,000 steps at the model's native timestep, sampled every
10 steps, with one CPU world or four CUDA worlds. Inputs are recorded leg
kinematics for NeuroMechFly, preprogrammed FlyBody steps, and bounded sinusoidal
muscle activation. Initial position-actuator targets ramp from neutral over 20 ms.
Twenty-one saved baseline states are also restored identically for `forward()`
and one-step comparisons, avoiding accumulated trajectory divergence. CPU eye
RGB and ommatidia are measured at five of those reference poses.

Screening tolerances label numerical differences; they are not physiological
acceptance criteria. Exact unequal fractions, absolute errors, and same-version
repeat variability are retained. Unsupported cases are reported explicitly.
This measures open-loop behavior; adaptive controller feedback, GPU-rendered
pixels, and performance comparisons are not included.


Measured on Raider job `2623302` (`raider-viz14`, A40, 2026-11-12):
32 full recordings across eight comparable cases, plus two CUDA cases whose
pre-migration configurations cannot run. The job completed in 28m41s; all
stored values in the comparable recordings were finite. The local report,
plots, raw recordings and verified manifest are under
`.output/migration-comparison-2623302/` (start with `index.html`).

Observed mismatches, without corrective changes:

- CPU NeuroMechFly flat/mixed-terrain rollouts diverged: maximum joint-angle
  differences were 1.143 and 1.393 rad over 1 s. CPU repeats within each version
  were exact. At identical saved states, flat-ground one-step angles differed
  only at roundoff, while mixed-terrain differences reached 0.001547 rad.
- CPU muscle trajectories differed by up to 0.1332 rad; matched-state one-step
  differences reached 2.283e-5 rad. Tethered NeuroMechFly and FlyBody CPU runs
  remained close (maximum angle differences 4.44e-16 and 1.81e-11 rad).
- CUDA flat-ground one-step joint-angle RMS difference was 1.131e-5 rad,
  versus same-version repeat RMS around 1.5–1.7e-8 rad. Long-run CUDA
  flat-ground/FlyBody differences were comparable to observed repeat drift,
  so those trajectory differences alone cannot be attributed to migration.
- CPU eye RGB and ommatidia matched exactly at the five sampled reference
  poses in every vision-enabled case. This does not establish identical
  readings along divergent trajectories.
- CUDA mixed terrain and muscle were not dynamically compared: MJWarp 3.16
  rejects non-zero contact margins with MULTICCD. The new stack accepts model
  construction, but there is no old CUDA reference trajectory. Margins and
  collision flags were left unchanged.

The screen tolerances are diagnostic, not acceptance criteria. Two repeats
measure observed variability, not a statistical distribution. These results do
not establish that either stack is physically wrong or identify which library
causes each difference; they show that unchanged behavior cannot be assumed.

## Closed-loop behavioral estimates

The completed Raider CPU job `2623517` (2026-11-12, 4m05s) contains 32 paired
2-second HybridController trials: 12 flat, 12 canonical mixed terrain, and eight
randomized mixed-terrain/controller seeds. It uses the tutorial's
`tibia_tarsus_only` contacts and default friction. It does not use a learned
policy, commanded turning, or whole-body object contacts. Both versions ran on
the same node with the previously pinned stacks.

The current analysis follows the requested **estimates-only** policy: no
acceptance bounds, classifications, or migration verdict. Original recordings
and their historical metadata are preserved with SHA-256 verification.

```sh
python scripts/behavior_equivalence.py summarize OLD_RESULTS_DIR NEW_RESULTS_DIR \
  --output REPORT.md
```

Primary summaries retain fall-stopped trials; complete-pair-only summaries are
separate. Reported distance is accumulated until a fall-rule stop or the horizon;
rate/height/contact summaries cover observed time. Execution failures are counted
separately from fall-rule triggers. The slip channel is explicitly a distal-foot
speed proxy, not contact-point tangential slip. Landmark crossings and stumbling
responses are limited obstacle-interaction proxies.

Continuous mean-difference CIs use 10,000 fixed-seed paired bootstrap draws at
95%. Binary difference intervals use conservative exact bounds on discordant
pairs, including non-zero uncertainty when no events were observed. These are
exploratory, marginal intervals for small designed cohorts; they are not
multiplicity-adjusted or evidence of generalization to all environments.

The refreshed report, paired distributions, mean-difference CIs, fall-event and
path plots, raw records, and per-leg contact-duty estimates are in
`.output/behavior-estimates-2623517/` (open `index.html`). The earlier
`.output/behavior-equivalence-2623517/` report is historical and its acceptance
calls are superseded by this estimates-only analysis.

Statistics-only checks (without the repository's simulation fixtures):

```sh
uv run --no-sync pytest -c /dev/null -p no:cacheprovider \
  --confcutdir=tests/scripts tests/scripts/test_behavior_equivalence.py -q
```

## Standalone Filament rendering proof of concept

`scripts/filament_poc.py` uses MuJoCo 4.0.1's dedicated
`mujoco.rendering.filament` helpers and `mjrf` API, following the
[official Python example](https://mujoco.readthedocs.io/en/stable/python.html#filament-rendering)
and [headless sample](https://mujoco.readthedocs.io/en/4.0.0/programming/samples.html#render).
It imports no FlyGym code and changes no fly physics, retinal rendering, FlyVis,
or Warp batch rendering. No new dependencies are needed beyond this repository's
existing environment.

Run inside an allocated NVIDIA GPU job, with no display server:

```sh
unset DISPLAY
export MUJOCO_GL=egl  # Classic renderer only; Filament explicitly uses Vulkan.
python scripts/filament_poc.py --output /absolute/path/to/NEW_OUTPUT_DIRECTORY
```

The output directory must not exist. This experiment explicitly selects
**Filament/Vulkan** and disables software rendering. Filament/OpenGL failed on
Raider without an X display; setting `MUJOCO_GL=egl` does not select Filament.
The script checks the renderer identity; the retained job log identifies the
actual Vulkan physical device. Keep that log when reproducing the experiment.
On Raider, the validated Slurm allocation used account `odefn5169cyfz`, partition
`general`, QoS `frontier`, `--constraint=viz --gres=gpu:a40:1 --exclusive`, one
node/task, 16 CPUs, 64 GB RAM, and a 10-minute limit. The exact submitted batch
script is saved with the artifacts.

The script generates a UV-mapped, approximately 60 mm fruit-shaped OBJ and a PNG
colour texture. The standalone scene uses SI units: an 80 g body drops from
110 mm onto a plane, with an invisible ellipsoid for collision and a separate
non-colliding visual mesh. Assertions check scale, finite simulation state,
contact occurrence, settling height, RGB shape/type, image changes, and frozen
physics during lighting comparisons. This demonstrates OBJ/PNG ingestion;
other asset formats, NeRFs, and splats have not been tested.

Five fixed-camera variants isolate light colour, light intensity, roughness,
and metallic response. The outputs include 40 fps MP4s of the three-second drop (Filament, classic, and side by side),
lossless RGB NumPy arrays, PNG images, a physics trajectory CSV, renderer/GPU
identity, source/asset hashes, timings, and sampled GPU memory. Open `index.html`
to view the results. Timings include synchronous RGB readback, exclude scene
construction and physics updates, and use five warmup frames then 30 measured
frames per variant. VRAM is whole-device observed usage at approximately 100 ms
plus `nvidia-smi` overhead, not an allocator-exact instantaneous peak.

Validated on Raider's NVIDIA A40, driver 575.57.08, job **2630221** (exit 0):

- All six proof-of-concept checklist items demonstrated.
- 1,371 of 1,500 physics steps had contact; final body height 27.63 mm.
- Median render/readback 3.00–3.09 ms; p95 3.02–4.15 ms at 640×480.
- Observed GPU memory 0 MiB baseline, 116 MiB peak on the exclusive allocation.
- All four lighting/material comparisons changed the rendered fruit. In a
  fixed red-fruit pixel mask, mean absolute RGB differences were 24.02 (cool),
  47.71 (dim), 4.27 (matte), and 85.35 (metallic), on the 0–255 scale. These
  measurements demonstrate parameter response, not calibrated photometry.

Verified artifacts are on this laptop at `.output/filament-2630221/`, with
`SHA256SUMS`, the executed source, batch script, and job log. The remote copy is
`/p/work1/declank/flygym-filament-poc-401/run-2630221/` on Raider.
This small-scene measurement does not establish fly-scene quality, batched
throughput, or suitability as a Warp renderer replacement.

The asset/collision check runs on CPU without the repository simulation fixtures:

```sh
uv run --no-sync pytest -c /dev/null -p no:cacheprovider \
  --confcutdir=tests/scripts tests/scripts/test_filament_poc.py -q
```

The comparison extension uses one simulation and passes identical states and the
same fixed camera to both renderers for 120 frames at 40 fps. The left panel is
Filament/Vulkan; the right is classic MuJoCo/OpenGL with EGL. Their light/material
settings are identical, but their lighting models are not photometrically
matched. `classic-drop-rgb.npy` preserves the classic RGB frames alongside the
Filament frames, and `comparison.mp4` includes panel labels. The earlier job
2630221 figures above describe the original Filament-only 1.5-second experiment;
comparison-run memory measurements include both renderer contexts.

Comparison job **2630298** completed on Raider's A40 with exit 0. Verified local
artifacts: `.output/filament-comparison-2630298/index.html` and
`comparison.mp4` (1280×508 including labels, exactly 3 seconds / 120 frames).
Individual videos are `drop.mp4` and `classic-drop.mp4`. Both RGB arrays,
executed source, batch script, job log, and SHA-256 manifest are included.
The comparison's observed whole-device peak was 284 MiB with both contexts.

Isolated renderer benchmark: `scripts/benchmark_poc_renderers.py` measures one
backend per process (`classic` or `filament`, `--output NEW.json`, with
`MUJOCO_GL=egl`). It reuses the POC assets and includes runtime checks for RGB
output, frozen physics, and GPU memory sampling. Raider job 2630336 ran three
fresh processes per backend, each with 100 warmup and 500 timed frames at
640×480, including scene update and synchronous RGB readback. Median-of-run
medians: classic 0.406 ms, Filament 3.043 ms. Observed GPU peaks: classic 175 MiB,
Filament 116 MiB; median process peak host RSS: 117.9 versus 252.7 MiB. These use
the POC defaults, not matched quality. See
`.output/renderer-benchmark-2630336/REPORT.md` for scope, raw results, source,
batch script, and verified hashes. These are frozen-scene rendering costs,
not integrated simulation/FlyVis throughput.

## Experimental scene-object assets

The [apple asset library](../asset_library/README.md) documents the reference
Poly Haven import and isolated Nerfstudio RGB reconstruction workflow. It uses
standalone scripts in `scripts/assets/`, not FlyGym runtime changes. Validation
covers millimetre scale, separate collision geometry, contacts/settling across
LODs, lighting responses, RGB capture, and render/readback timing. Offline tests
also check Y-up conversion, held-out split isolation, and gross background/blank
reconstruction export rejection. A successful execution does not certify visual
reconstruction quality; inspect the rendered mesh and texture.

```sh
uv run --no-sync pytest -c /dev/null -p no:cacheprovider \
  --confcutdir=tests/scripts tests/scripts/test_asset_pipeline.py -q
```
