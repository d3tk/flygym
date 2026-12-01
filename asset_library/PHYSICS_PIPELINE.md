# FlyGym physics assets and scene authoring

The pipeline targets MuJoCo 4.0.1 and uses millimetres, grams, and seconds.
The reference set is a 100 mm apple, a 400 mm dry leaf, and a banana peel
with an approved estimated longest dimension of 180 mm. Mass, friction, leaf
thickness, and elastic properties are engineering estimates. The source license
and attribution travel with each processed asset.

## Build the reference set

Use the existing FlyGym dev environment and a separate Blender interpreter.

```sh
uv venv --managed-python --python 3.11 .output/physics-import-env
uv pip install --python .output/physics-import-env/bin/python \
  -r scripts/assets/tools-requirements.txt
uv pip install --python .venv/bin/python -r scripts/assets/physics-requirements.txt

.venv/bin/python -m scripts.assets.fetch_reference_apple --output .output/physics-apple-source
.venv/bin/python -m scripts.assets.fetch_reference_leaf --output .output/physics-leaf-source
.venv/bin/python -m scripts.assets.prepare_template_assets \
  --downloads .output/asset-downloads --only-food banana_peel \
  --output .output/physics-peel-source
```

Use the authenticated Sketchfab archive `banana_peel.zip` from the catalog for
the peel command. Its archive hash and original attribution are recorded in the
prepared spec. Save the originals outside scratch storage for clean rebuilds.
The leaf importer selects one of the two scanned leaves.

```sh
export PYTHONPATH=.:src
export OMP_NUM_THREADS=2
build_asset() {
  .venv/bin/python -m scripts.assets.process_physics_asset \
    --source-spec "$1" \
    --blender-python .output/physics-import-env/bin/python \
    --output ".output/physics-library/$2"
}
build_asset .output/physics-apple-source/spec.json polyhaven_apple
build_asset .output/physics-leaf-source/spec.json dry_quiver_leaf
build_asset .output/physics-peel-source/banana_peel/spec.json banana_peel
```

Each output contains the original UV layout and processed PBR maps, static and
dynamic MJCF, a manifest, a diagnostics report, and hash records. Repeating the
command verifies and reuses an unchanged bundle. For a changed input or a clean
rebuild, use a new output path. The low-cost ellipsoid, hull, thin-section, and
CoACD candidates remain available for comparisons. The scene builder requires
a collider that passes the geometric gate.

```sh
for name in polyhaven_apple dry_quiver_leaf banana_peel; do
  .venv/bin/python -m scripts.assets.probe_physics_asset ".output/physics-library/$name" \
    --output ".output/physics-library/$name-probe.json"
done
.venv/bin/python -m scripts.assets.plot_physics_tradeoff .output/physics-library \
  --output .output/physics-library/physics-tradeoff.png

.venv/bin/python -m scripts.assets.deform_leaf \
  --visual .output/physics-library/dry_quiver_leaf/high/visual.obj \
  --output .output/physics-library/pinned_leaf
```

The contact test approaches a visible point on each designated patch using a
0.05 mm sphere and FlyGym contact solver settings. The deformation fixture
records load and unload, pin error, floor contact, and a timestep-halving
comparison. Its 2D shell is an approximation of the dry leaf's upper surface.

## Draft and build scenes

Set `OPENAI_API_KEY` and `FLYGYM_SCENE_MODEL` for a provider draft. To test the
full local workflow without credentials, add
`--fixture asset_library/physics_examples/kitchen.json` to the draft command.

```sh
.venv/bin/python -m scripts.assets.author_physics_scene draft \
  --brief asset_library/physics_examples/kitchen.txt --seed 8 \
  --library .output/physics-library \
  --output .output/reviewed-kitchen.json

.venv/bin/python -m scripts.assets.author_physics_scene build \
  --spec .output/reviewed-kitchen.json --library .output/physics-library \
  --output .output/reviewed-kitchen

.venv/bin/python -m scripts.assets.check_physics_scene_fly .output/reviewed-kitchen \
  --output .output/reviewed-kitchen-fly.json
```

The saved `scene-spec.json` pins the resolved asset versions. It can be edited
and rebuilt offline. `scene-report.json` records seeded placement, rejected
attempts, final poses, and convergence. The final pose stays within 0.1 mm
translation and 0.01 rad rotation over a 0.2 s hold window, with per-sample
speed limits of 2 mm/s and 0.2 rad/s. Scene components have relative paths
inside the portable output directory. The kitchen and outdoor templates use
flat ground. The deformable example adds the pinned shell after rigid settling.

## Render on Raider

Stage the input bundles, scene directories, renderer, batch script, and a SHA-256
manifest in a fresh work directory. For scenes with the same library, a relative
`assets` symlink can point to the shared staged library to avoid duplicate
transfers. Verify Raider account, QoS and A40 availability before submission.
Run `bash -n` and `sbatch --test-only` with the same arguments first.

```sh
export FLYGYM_RENDER_PYTHON=/absolute/path/to/pinned-flygym/.venv/bin/python
sbatch render_physics_raider.sbatch --library assets \
  --scene kitchen --scene outdoor --scene deformable \
  --deformation assets/pinned_leaf
```

The job verifies all staged hashes, checks MuJoCo 4.0.1, and selects the Filament
Vulkan renderer. It emits shaded, overlay, and 3 mm reference views, scene
overviews, the load/unload clip, and synchronous render-and-readback timings.
Treat CPU stepping and GPU frame timings as separate measurements. For a
close-up of the controlled fly contact, stage the repo's `scripts/assets`
package and add `--fly-scene kitchen`. The contact is generated separately from
the walking rollout. The example walking spawn is clear of the objects.

## Reference validation results

| Asset | Selected parts | Worst designated patch p95 | CPU step in the settled fixture |
| --- | ---: | ---: | ---: |
| Apple | 584 | 0.125 mm | 43.9 µs |
| Dry leaf | 4,999 | 0.230 mm | 129.7 µs |
| Banana peel | 555 | 0.194 mm | 28.5 µs |

All selected compounds passed the rigid drop/push and physical patch probes.
The peel left all 150 cavity rays open. The 12-part CoACD baseline blocked 12
rays and missed the 0.25 mm contact-patch target. The selected leaf has the
largest collision cost, so its figures should be used when sizing experiments.

The shell deflected 6.04 mm during its load cycle and recovered to within
0.08 mm of the unloaded reference. Halving the timestep changed maximum
deflection by 0.13 mm. The load cycle produced floor contacts and zero measured
pin drift.

Raider job 2652080 completed on an NVIDIA A40 with driver 575.57.08. Its inputs,
SHA-256 manifest, Slurm log, and rendered outputs are under
`/p/work1/declank/flygym-physics-delivery-20261118/`. Local outputs from this
implementation are in `.output/physics-assets-refined/`,
`.output/physics-verified/`, and `.output/physics-evidence/`.

Raider job 2652082 rendered the real LF tarsus in controlled contact with the
peel using the kitchen scene's actual collider and contact pairs. The nearby
ground walking smoke produced 2,500 fly–ground contact steps. Both records are
in `.output/physics-evidence/render-2652082/`.

### Draft scenes without an API key

Write a scene JSON by hand or ask for one in this chat. The local build command
takes that file directly, so you can skip the CLI's provider-based draft step.
The `physics_examples/offline/` folder contains three examples written in chat.

```sh
PYTHONPATH=.:src .venv/bin/python -m scripts.assets.author_physics_scene build \
  --spec asset_library/physics_examples/offline/countertop-pair.json \
  --library .output/physics-assets-refined \
  --output .output/my-countertop-scene
```

If you built the assets following the runbook, use `.output/physics-library`
for `--library`.

### Offline examples and refined rigid leaf

The three chat-authored specs rebuilt from their pinned local specs with
identical MJCF, settling reports, and layout images. Each passed a 2,500-step
fly–ground smoke and a separate controlled real-tarsus object probe. Raider
job 2652117 rendered all three on an A40. The verified stills, timings, and
checksums are in `.output/physics-evidence/render-2652117/`.

Fresh dry-leaf builds evaluate a patch-refined candidate that uses fine convex
parts around the designated middle-blade patch and coarser parts elsewhere.
The refined candidate passed the 0.25 mm contact-patch gate and the drop,
push, and contact-probe checks. In the same local benchmark it reduced the
leaf from 4,999 to 1,773 parts and the median CPU step from 78.2 to 28.1 µs.
The patch p95 was 0.226 mm. The refined package, diagnostics, and rebuilt
leaf-litter scene are under `.output/physics-leaf-optimization/`. The
previously exported pinned specs still identify their original asset versions.

Raider job 2652121 verified the rebuilt leaf-litter scene using the refined
collider. Its still and timings are in `.output/physics-evidence/render-2652121/`.
On the respective A40 jobs, median render and readback was 12.87 ms for the
original leaf-litter scene and 5.06 ms for the refined scene. These are
single-job measurements on separately settled scenes.

### Uneven terrain and walking contact

Set `"terrain": "rolling"` in a scene spec to use the built-in rolling
heightfield. Existing specs default to flat ground. The heightfield is
embedded in the exported MJCF. Placement uses a conservative maximum support
height under each footprint, and the fly spawn height in the input is treated
as clearance above the local surface. Set `"camera": "low_angle"` for a lower
preview camera. The exported report records the resolved
world-space spawn. The rolling leaf-litter example is in
`physics_examples/offline/rolling-leaf-litter.json`.

The countertop-pair example also has a repeatable walking approach. The fly
starts at the supplied world-space position without asset contact. The
verifier rejects contact during warmup and requires physical contact during
the walking trial.

```sh
PYTHONPATH=.:src .venv/bin/python -m scripts.assets.check_physics_scene_fly \
  .output/offline-authored-scenes/countertop-pair --duration 1.5 \
  --approach-start-mm -304 -33 0.7 --output .output/apple-approach.json
```

On the local MuJoCo 4.0.1 run, the walking controller reached the second
apple at 1.159 s and recorded 2,996 asset-contact steps. The closest signed
contact gap was −0.011 mm.

The rolling scene rebuilt byte-for-byte from its pinned spec, including its
heightfield, and the fly recorded ground contact on all 2,500 steps of the
local smoke test. Raider job 2652135 rendered the rolling scene. Job 2652133
independently reproduced the apple walking-contact metrics on Linux.

The verified rebuild comparison is under `.output/physics-release-library/`.
Their manifests include the pre-normalization imported mesh diagnostics and
the baked transform from the flattened Blender import frame to millimetres.
The source cache identifies Blender, its import dependencies, the physics
tools, and the runtime platform. Clean repeats matched every hashed
non-timing artifact for all three assets, and the same-input cache checks
passed. `rebuild-audit.json` records these counts plus variant sizes, compile
times, and CPU step costs. The updated collider comparison is
`physics-tradeoff.png` in the same directory. The matching pinned scene
packages are under `.output/physics-release-scenes/`.

The rolling scene also passed a walking approach to the second dry leaf.
From `--approach-start-mm 124.327 -279.486 8.298 --duration 1.2`,
the controller reached the leaf at 0.8152 s and logged 1,439 contact steps.
The trial report is `.output/physics-rolling/approach-leaf-1.json`.
`peel-gap-clearance.json` in the release library records clear circular
diameters at the 150 sampled overhead cavity positions, bounded by the
projected convex footprint.

### Final validation and handoff

The current versioned bundles are in `.output/physics-final-library/` and
the matching scene packages are in `.output/physics-final-scenes/`. Use
the latter when replaying the pinned examples. The current asset exports
matched all 7,990 non-timing artifact hashes from the verified clean
rebuild. The rolling scene also rebuilt byte-for-byte from isolated source
staging. Reprocessing unchanged sources and tools hit the cache for each asset.

- **Source and physical packages.** Original mesh and texture hashes and the
  credited peel archive were verified. The imported-frame transforms recover
  the measured export bounds. The selected static and dynamic components
  compiled from another working directory, with a free joint only in the
  dynamic variant, positive explicit inertia, and a non-colliding visual geom.
- **Geometry and dynamics.** The three final contact-offset reports, peel gap
  clearances, and collider cost figure are in the final library. The fixed-force
  comparison in `.output/physics-release-library/fixed-force-comparison.json`
  confirms that a lighter body moves farther and that higher friction reduces
  displacement. The elastic-shell report tracks every sampled vertex and pin
  through both timestep runs.
- **Scene and rendering evidence.** Raider job 2652138 produced the refined
  leaf overlays. Jobs 2652141 and 2652146 captured actual walking contact with
  the apple and the dry leaf. The rolling leaf-litter render is from 2652135.
  The deformation clip from 2652080 uses the same shell MJCF as the checked
  package. Local copies are under `.output/physics-evidence/render-<job>/`.
- **Offline authoring.** The checked-in JSON examples are editable inputs
  drafted in chat. Building and rebuilding them requires no API key. The
  optional live provider adapter was outside the offline acceptance run.
- **Regressions.** 63 asset and script tests and 108 core composition and
  physics tests passed. The four native primitive extents were checked
  against MuJoCo's ray intersections.

### Reuse the original procedural scenes

`merge_procedural_physics` wraps an existing procedural scene in a physics
package. It copies its referenced meshes and PBR textures with the original
layout and attribution, keeps the original cameras and lights, and reserves
the existing prop footprints when placing approved physics assets. On displaced
scenes it uses the original height grid to build an invisible collision
heightfield and compares native rays against the visible terrain mesh. On a
flat counter it adds a plane.

```sh
PYTHONPATH=.:src .venv/bin/python -m scripts.assets.merge_procedural_physics \
  .output/procedural-scenes-2649765/forest_floor_seed_0000 \
  --library .output/physics-final-library \
  --asset polyhaven_apple --asset banana_peel \
  --output .output/my-merged-forest
```

Added assets settle under gravity and export as fixed contact geometry by
default. Pass `--dynamic` to retain their free joints. Existing procedural
props retain their display geometry. The generated package includes portable
`scene.xml`, the source layout, and a report identifying the terrain, approved
asset versions, and settled poses.

The seed-0 forest, kitchen, and outdoor-waste merges are under
`.output/procedural-physics-final/`. Raider job 2652198 rendered the merged
scenes, and the fixed-object exports each passed the walking and controlled
contact smoke tests. The tested forest collision heightfield matched the
visible terrain within 0.00003 mm across 500 sampled points.

Use `--solid-prop R4 --solid-prop B2` to add fixed colliders to the forest's
original rock and branch. Each selected prop keeps its existing visual mesh and
pose. The merger fits a separate convex compound and requires p95 error at or
below 0.25 mm on its sampled upper surface. Instances with the same source mesh
and scale share the collider resources. Prop contact is opt-in so the scene
author can choose which objects need physical interaction. Use
`check_physics_scene_fly --probe-object B2` to direct the controlled contact
check at that instance.

The forest with solid props is in
`.output/procedural-physics-final/forest-floor-solid-props/`. Rock R4 used
1,087 parts with 0.234 mm upper-surface p95 error. Branch B2 used 955 parts
with 0.224 mm p95 error. Separate controlled probes registered fly contact
with R4 and B2. The bark-debris fit missed the 0.25 mm gate, so bark remains
display geometry. The dense forest is verified with fixed added objects.
Keeping the compounds movable while attaching the fly exceeded the tested
MuJoCo arena allocation.

### Live interaction videos

`scripts.assets.record_physics_rollout` records the existing hybrid controller
at 30 fps with Filament Vulkan on a Raider viz node. It checks the walking
contact before publishing a rigid-object clip. The deformable recording
reuses the prepared settled shell state in
`.output/physics-video-flex-initial.npz` and compares vertex positions against a
second run with fly-to-shell collision masked. Both runs start from the same
pose and use the same controller and gravity. The fly supplies the contact
load in the interaction run.

The current videos and adjacent contact JSON files are under
`.output/physics-rollout-videos/`. Raider jobs 2652254 and 2652256 recorded the
rigid leaf and apple. Job 2652261 recorded the fly reaching the original
branch in the merged displacement-mapped forest. Job 2652258 verified 5,961
fly-to-shell contact steps and about 0.188 mm maximum shell displacement
relative to the no-contact run.
Job 2652265 reproduced the deformable trial and rendered the recommended
translucent-shell view. The opacity change affects the recording only.

### Bake deformable props for walking scenes

Use the settled-leaf example for fixed scenery that has already conformed to its
support. The offline bake drops an unpinned shell in three orientations,
checks its response to a small velocity disturbance, and chooses the lowest
stable candidate. The exported leaf has no flex or movable joint. Its convex
collision prisms share their top triangles with the opaque visual mesh.

```sh
PYTHONPATH=.:src .venv/bin/python -m scripts.assets.deform_leaf --bake \
  --visual .output/physics-final-library/dry_quiver_leaf/high/visual.obj \
  --output .output/physics-final-library/settled_leaf
PYTHONPATH=.:src .venv/bin/python -m scripts.assets.build_physics_scene \
  --spec asset_library/physics_examples/offline/settled-leaf-and-peel.json \
  --library .output/physics-final-library --output .output/new-settled-leaf-scene
```

This bake uses a flat support plane. The original pinned-leaf spec is a live
flex benchmark. For rigid placements, tall slender props start on their side,
and a short disturbance check rejects resting poses that tip or drift too far.

Raider viz job 2661005 recorded the opaque leaf and a second view with native
fly-to-leaf contact points. The leaf stayed fixed, first contact occurred at
0.3456 s, the largest recorded contact overlap was 0.0059 mm, and the minimum
thorax clearance above the visible leaf was 1.06 mm. Both recordings and their
contact reports are in `.output/settled-leaf-videos/`.

### Compare texture fidelity with FlyVis

Run the eye capture on a Raider viz node with MuJoCo 4 and Filament Vulkan.
Give it a compiled physics scene package with layered surface maps and name
the visible floor geoms. The eye capture can use the scene's stored fly spawn
or a world XY override. The override uses the collision floor to set its height.
The analysis can run in a separate environment with FlyVis, PyTorch, and
FlyGym's vision interface installed.

```sh
PYTHONPATH=.:src python -m scripts.assets.compare_scene_vision \
  .output/full-scenes-20261123/scenes/forest_floor_groundcover .output/vision-eyes \
  --floor terrain background --spawn-xy -414 -151 --duration 0.6 \
  --levels 256 512 1024 2048
PYTHONPATH=.:src python -m scripts.assets.analyze_scene_vision \
  .output/vision-eyes .output/vision-activity \
  --checkpoint /path/to/results/flow/0000/000
```

The capture records one hybrid-controller actuator sequence, then replays it
open-loop at the same physics timestep for each texture mode. It verifies the
control inputs at every step and rejects mismatched position, velocity, or
actuator-state hashes. It saves the actuator trace, two raw eye videos as RGB
frame arrays, frame times, and the paired ommatidium readouts at 500 Hz by
default. The color-only mode uses a linear-light mean albedo per material and
mean roughness. The checker mode uses the FlyGym gray checker palette and
black scene props. UVs, lighting, geometry, and physics are shared. Texture
caps apply to the maps already packaged with the scene and never upscale them.

The analysis saves the full activity arrays and compares each matched
eye/cell/frame with the highest cap. It also saves per-cell-type percentiles,
a pooled distribution comparison, and an eye-image contact sheet. Every mode
starts from the same gray-adapted checkpoint state. A ranking is descriptive
for that scene, trajectory, and checkpoint.

The seed-17 forest pilot ran on Raider in jobs 2661585 and 2661645. All six
variants replayed 6,000 actuator inputs with the same physics-state hash and
produced 301 paired eye frames. FlyVis checkpoint `flow/0000/000` produced
45,669 activations per eye per frame. Paired activation RMSE against the 2048
reference was 0.182 for color only, 0.145 for checkerboard and black props,
0.0341 at 256 px, 0.0248 at 512 px, and 0.0119 at 1024 px. The pooled
histogram distances had the same ranking. The pilot artifacts are under
`.output/vision-comparison-pilot/`.

The [scene environment bank](environments/README.md) provides eight
Pure Sky profiles for outdoor scenes plus the kitchen surround. Apply a preset
before capturing eye sequences to keep its backdrop and lighting fixed across
the surface-texture sweep.

### Record a longer walk before collecting eye frames

`scripts.assets.record_vision_walk` accepts a procedural heightfield scene and a
JSON route with `start_xy_mm` and `waypoints_mm`. It records the waypoint-guided
controls, checks tilt, clearance, contact and coverage, then replays the
controls and compares a hash of every physics state. On a Raider viz node
`--video` records the open-loop replay. The output archive stores the controls,
spawn, timestep, duration, and validation hashes. The route trace includes
thorax position, tilt, and terrain clearance at 50 Hz.
