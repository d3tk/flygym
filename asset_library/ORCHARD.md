# Orchard-floor scene

The first scene uses a 400 × 400 mm active area with ground-supported fruit,
pebbles, procedural twigs, and shallow soil bumps. NeRF work remains on hold.

## Sources and scale

All four reference sources are Poly Haven CC0 assets:

- [Food Apple 01](https://polyhaven.com/a/food_apple_01): existing reference bundle, medium mesh and 512-pixel maps; randomized width 70–100 mm.
- [Brown Mud Leaves 01](https://polyhaven.com/a/brown_mud_leaves_01): 2K albedo, normal and roughness maps; 1300 mm material tile. Leaf litter is visual detail, not individual collision geometry.
- [Rock 09](https://polyhaven.com/a/rock_09): medium mesh and 512-pixel maps. This boulder scan is deliberately resized to an 8 mm reference pebble, with placement scales 0.55–1.3. This is a design choice, not the scan's native dimensions.
- [Tree Bark 03](https://polyhaven.com/a/tree_bark_03): 512-pixel maps on procedural 20–48 mm twigs. Its 1000 mm source tile is artistically rescaled to 12 mm; these are not scanned twigs.

Visual meshes and invisible collision proxies are separate. Apples and stones use
ellipsoids, twigs use capsules, and soil bumps use shallow ellipsoids. Objects are
static; mass and friction are provisional. The existing FlatGroundWorld plane
provides continuous ground contact. Its visual replacement extends beyond the
active area so the scene has no visible square boundary.

## Reproduce

Use the existing asset-processing environment for Blender imports, and the
MuJoCo 4.0.1 / FlyGym environment for scene generation and validation:

```sh
python -m scripts.assets.fetch_orchard_assets --help
python -m scripts.assets.import_mesh --help
python -m scripts.assets.orchard_scene \
  --apple PATH_TO_APPLE_BUNDLE --rock PATH_TO_ROCK_BUNDLE \
  --materials PATH_TO_DOWNLOADED_MATERIALS --seed 0 --output NEW_SCENE
python -m scripts.assets.validate_orchard NEW_SCENE \
  --output NEW_SCENE/validation --walk
```

Output directories must be new. The validated Slurm invocation and exact executed
source snapshot are saved in `.output/orchard-2648157/`. The current validator also
creates a `scene.viewer.xml` display copy with a useful initial camera extent and
far clipping plane. The original `scene.xml` retains runtime visual settings.
These display copies were added locally after the GPU run and compiled locally.

Each layout records the seed, units, source choices, lighting, object coordinates,
and food regions. Conservative bounding circles enforce a 2 mm inter-object gap,
bounds, and a 24 mm wide reserved walking lane. Spawn is (-165, -140, 0.8) mm.
Fruit placement is followed by partly clustered stones, twigs and soil bumps.
An isotropic Gaussian odor proxy provides one arbitrary-unit channel per fruit;
it is not a calibrated plume or connected to FlyVis/neural inference.

## Validation and artifacts

Raider A40 job 2648157, MuJoCo 4.0.1, headless Filament/Vulkan:

| Seed | Objects | Median render + RGB readback, 1280×960 |
| --- | ---: | ---: |
| 0 | 34 | 7.55 ms |
| 1 | 30 | 7.31 ms |
| 2 | 32 | 7.05 ms |

These are warmed single-camera measurements, excluding physics, not an integrated
simulation/FlyVis throughput benchmark. Ground, apple, stone, twig and mound
sphere-contact probes passed in all three scenes using FlyGym's existing contact
parameters. Seed 0 also completed a 2-second clear-lane HybridController walk:
26.54 mm forward displacement, minimum thorax height 0.784 mm, and maximum absolute
roll/pitch 0.156 rad. Fly physics, controller and vision source code are unchanged.

Open `.output/orchard-2648157/index.html` for images, the walking video, layout
metadata and portable XML models including the fly, copied resources and a settled
keyframe. Original downloaded artifacts are covered by `SHA256SUMS`; local derived
files have `LOCAL_SHA256SUMS`. Constraint tests also cover 100 generated seeds.

Climbing, obstacle avoidance, fruit feeding, dynamic fruit motion and integrated
olfaction are not validated. Ground detail is visibly resolution-limited at fly
height. Additional leaves, moss, stump and fruit categories are deferred until
this scene is reviewed. No additional NeRF training was performed.

## Continuous uneven terrain

Add `--terrain` to the generation command for a continuous visual/contact
heightfield instead of separate soil bumps, with just three rocks and two twigs.
The default remains the original flat scene. The 401×401 grid covers 400×400 mm
with 1 mm spacing, seeded broad undulations and fine ridges, blended support pads,
and a small level spawn patch. The walking route itself remains uneven.
The former plane is excluded from fly contact pairs in this mode.

Seed 0 GPU validation: Raider A40 job 2648277, eight objects instead of 34,
0–6.28 mm elevation range, four contact probes passed, and 25.74 mm walking
progress in two seconds without falling. This establishes one short trial,
not arbitrary-terrain robustness. Visual leaf microstructure is still texture
only. No texture-resolution improvement or isolated performance claim is implied.
Open `.output/orchard-terrain-2648277/index.html` for matched camera comparisons,
a video, elevation map, source snapshot, layout and portable scene export.

Ground overlap correction: job 2648280 removes the background visual mesh beneath
the active heightfield using a real 400×400 mm opening. The original terrain
version had coplanar faces at zero elevation, causing z-fighting at the spawn
patch. The corrected video is in `.output/orchard-terrain-2648280/index.html`.
Its terrain, physical parameters and complete walking CSV match the earlier run.
The source OpenGL normal map is already used for shading. Poly Haven also supplies
a separate displacement map; converting that into texture-aligned physical terrain
is not yet implemented, and would require an explicit vertical scale assumption.

## Source displacement terrain

Use `--displacement-mm 3` instead of `--terrain` to replace procedural ripples
with the material's 16-bit 2K displacement PNG. The fetch script now downloads
this file with publisher-MD5 verification. For existing source folders, add the
`Displacement/2k/png` file from the saved Poly Haven files.json as
`brown_mud_leaves_01/displacement.png`.

```sh
python -m scripts.assets.orchard_scene \
  --apple PATH_TO_APPLE_BUNDLE --rock PATH_TO_ROCK_BUNDLE \
  --materials PATH_TO_DOWNLOADED_MATERIALS --displacement-mm 3 \
  --seed 0 --output NEW_SCENE
```

The value is assumed full black-to-white relief in millimeters, not calibrated
scan depth. World-space UVs sample the source displacement and align albedo,
normal and roughness maps on an explicit-UV visual mesh. Collision uses an
invisible heightfield with the same grid and triangle diagonals. Both use 1 mm
spacing across 400×400 mm. Level object supports, spawn patch and edge taper are
retained. Random undulations are not used in this mode. The original normal map
remains enabled for shading; individual leaves and sub-millimeter contact detail
are not represented separately.

Raider A40 job 2648291 passed four contact probes and a 2-second walk with
26.34 mm forward travel. Final physical relief spans 0–1.85 mm for seed 0 at the
3 mm full-map setting. Twenty-three focused tests pass, including UV orientation
and matching visual/collision triangle rays. Gallery, comparison images, video,
source/provenance and portable model: `.output/orchard-displacement-2648291/`.
This is one short trial, not a robustness or isolated performance benchmark.

## Longer inspection tour

`python -m scripts.assets.tour_orchard SCENE --output NEW_OUTPUT --duration 60`
uses the existing HybridTurningController with waypoint/yaw feedback, while
retaining native physics. It streams video to the existing ffmpeg dependency
and records actual positions, heading, height samples, tilt and drive commands.
The source scene is unchanged; no root positions are scripted. Waypoints cover
three strips of open terrain and stop on excessive tilt or leaving the active area.

Raider A40 job 2649428 completed 60 seconds / 1800 frames and reached five
waypoints. `.output/orchard-tour-2649428/index.html` contains the following-camera
video, actual route and elevation profile. Ground height beneath that route
spans approximately 0.51–1.53 mm. It samples nearest grid nodes; this is an
inspection rollout rather than an autonomous-navigation or terrain calibration
benchmark. The original scene and source displacement amplitude are unchanged.

## Targeted rock and stick encounters

Current library: a scanned apple, one scanned rock reused at different scales,
and procedural cylindrical sticks with the bark material. Rocks have ellipsoid
collision proxies; sticks have capsule proxies. Source-displacement terrain is
also available, and the older soil-mound primitives remain in flat-scene mode.

```sh
python -m scripts.assets.obstacle_encounters PATH_TO_DISPLACEMENT_SCENE \
  --output NEW_ENCOUNTERS --duration 4
python -m scripts.assets.place_encounters_on_track PATH_TO_DISPLACEMENT_SCENE \
  --trace NEW_ENCOUNTERS/clear/rule_based/trace.csv \
  --controller rule_based --output NEW_TRACK_ALIGNED_ENCOUNTERS
```

The first experiment places one obstacle 15 mm ahead of the fly on the nominal
forward path: 1/2 mm tall rocks, and 12 mm sticks with 0.4/1.2 mm diameters.
A clear-path control accompanies all three existing controllers (CPG, rule-based,
hybrid). All trials start from identical qpos/qvel hashes; controller seed is zero.
The original terrain is frozen to the source grid so moving objects does not
silently reshape the ground beneath them. No steering, root-position playback,
or controller tuning is applied. An intentional lane intrusion replaces the
usual scene rule that keeps the walking route clear.

Placement matters: the rule-based clear-path trace drifts away from the nominal
line and misses most of those original obstacles. The follow-up interpolates its
actual track at x=-150 mm, moves the obstacle center to y=-148.4477 mm, and aligns
rocks along / sticks across that approach. The clear-path control remains
byte-identical. This is a different placement experiment, not a matched ranking
against the other controllers. It records contacts in all four obstacle cases.

Artifacts on this laptop:

- `.output/obstacle-encounters-2649584/index.html`: three-controller videos,
  synchronized 0.25x playback, side-by-side MP4s, tracks, leg-lift plots and results.
- `.output/obstacle-intercepts-2649589/index.html`: original versus track-aligned
  rule-based placements, videos and contact plots.

Every run now logs 100 Hz body positions, world joint-anchor XYZ (including joint
height), qpos, stumbling-link contact forces and hybrid retraction/stumbling/net
correction arrays. Contact duration, first contact and peak force are checked at
the native 0.1 ms physics timestep. Body and joint names accompany the arrays.
CPG/rule-based correction values are NaN because hybrid reflexes are not present.
The original unrealistic-leg-pose concern has not been corrected; the data are
now available for diagnosis.

Twenty-six focused tests pass, including native collision-height rays, unchanged
terrain and actual-track interpolation. Raider A40 jobs 2649584 and 2649589
completed all 20 four-second trials. Original hashes, 2400 video frames and all
case environment XMLs were verified locally. In these trials, thin sticks held up
CPG much more than hybrid; thick sticks held up both. The aligned rule-based
controller ended beyond the small obstacles but remained before the large ones.
These are descriptive endpoints, not proof of realistic climbing.

The existing tibia/tarsus-only contact preset is unchanged: torso/head collisions
are not enabled. Proxy shape mismatch, assumed displacement scale and stick
support gaps remain limitations. One seed and four seconds do not establish
controller robustness or a scientific performance ranking.

## Current project focus

The default encounter gallery now shows hybrid only; the original multi-controller
page is preserved as comparisons.html. Future work should focus on the hybrid
controller unless another controller is explicitly requested. Climbing and new
high-level skills are deferred. A 12.7 ms brush with a rock is not a useful rock
traversal demonstration. Next: align obstacle placements with the hybrid's actual
approach, check visible mesh versus collision proxy/contact locations, and define
traversable small-obstacle scenes versus intentionally blocking larger obstacles.
Then turn the validated placements into reproducible procedural scene presets.

## Current visual scene-design stage

The current request defers fly rollouts while reviewing environment compositions.
See [SCENE_DESIGNS.md](SCENE_DESIGNS.md) for the mixed-fruit, open-clearing and
woodland-edge previews and their exact placement plots. These new layouts are
visual only, with no dynamics or collision validation.
