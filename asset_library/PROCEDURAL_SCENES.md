# Seeded scene templates

One generator, `scripts/assets/procedural_scenes.py`, samples the three templates
in `scene_templates.json`. Current previews use seeds 0, 1 and 2 for each:
[local gallery](../.output/procedural-scenes-2649765/index.html).
Each scene has three stills, a 12-second 1440×1080 Filament camera fly-through,
XY and context maps, `placements.csv`, full sampled `layout.json`, and MuJoCo XML.
Keep the shared `resources/` directory beside the scene directories.

| Template | Study area | Placement and variation |
| --- | --- | --- |
| Kitchen | 1000×700 mm | Counter material, board position, fruit/scrap selection, preparation/storage clusters, window/artificial lighting |
| Outdoor waste | 800×800 mm | Displacement-derived soil, compost clusters, food scraps, bark, rocks, wetness appearance, sunlight |
| Forest floor | 1200×1200 mm | Displacement-derived leaf-litter terrain, native-size stump/branches, sheltered moss clusters, rocks, canopy shadows |

## Asset preparation and generation

Authenticated Sketchfab ZIPs stay local; credentials are not required by the
conversion scripts. Their original attribution text is retained in manifests and
aggregated into the preview root's `ATTRIBUTION.md`. Poly Haven assets are CC0;
the four downloaded Sketchfab sources are CC-BY-4.0.

```sh
uv run --no-sync python -m scripts.assets.prepare_template_assets \
  --downloads .output/asset-downloads \
  --native-rock .output/orchard/assets-source/rock_09 \
  --output .output/procedural-template-assets

# Use the separate Blender tool environment described in README.md.
# Run once per prepared asset, with a new output directory:
.output/apple-tools/bin/python scripts/assets/import_mesh.py \
  .output/procedural-template-assets/banana/spec.json \
  --output .output/template-library/banana

# With all prepared assets imported into the library:
uv run --no-sync python -m scripts.assets.procedural_scenes \
  --base-preview .output/scene-designs-2649719 \
  --library .output/template-library \
  --sources .output/scene-design-assets \
  --templates asset_library/scene_templates.json \
  --seeds 0 1 2 --output .output/new-scene-previews

# Render on a GPU supporting the MuJoCo 4 Filament Vulkan interface:
uv run --no-sync python -m scripts.assets.render_scene_design \
  .output/new-scene-previews/kitchen_seed_0000
```

The generator requires the previous base-preview resources, downloaded source
terrain maps and the complete imported template library. It reports missing
assets rather than substituting placeholders. The verified remote run is
Raider job 2649765; its exact commands, source snapshot and template configuration
are preserved in the downloaded output bundle. Asset import was job 2649759.
The current pipeline is staged rather than a fresh-machine bootstrap command.

Updated outdoor-waste burial previews are in
[the before/after gallery](../.output/outdoor-waste-buried-2650155/index.html)
(Raider job 2650155), with the same three layouts and 12-second videos.

## Dimensions and placement checks

Poly Haven source dimensions are preserved, including the 1.5 m stump and the
74 mm-wide source rock (distinct from the earlier deliberately reduced 8 mm
locomotion obstacle). Moss uses one native-size clump, not the entire collection.
Fruit variation is limited to 0.95–1.05×; wood and rock dimensions remain fixed.

Two Sketchfab files have implausible raw export units. Their one-time nominal
calibration is explicitly recorded separately from scene randomization:
standalone banana peel longest dimension 180 mm; rotten apple longest dimension
100 mm including its full geometry. These are category assumptions, not measured
object sizes. Other food sources retain exported dimensions. Selected objects
from the organic-waste collection retain parent transforms.

Checks reject overlapping convex XY footprints, inset objects within support
surfaces, and seat transformed visual vertices against the actual terrain. Outdoor-waste
objects are then lowered by a seeded fraction of their rotated vertical extent:
decaying food 15–30%, scraps 25–40%, bark 10–20%, and rocks 20–35%.
The fraction and resulting burial depth in mm are recorded per object. A separate
random stream keeps XY placement, orientation, terrain and lighting unchanged
when burial ranges change. Kitchen and forest placement remain surface-seated.
A 5 mm occupancy grid with 2 mm clearance checks planar connectivity between
proposed spawns and resource approaches. Counter and cutting-board access are
checked separately; climbing between them is not established. Moss placement
uses a shelter/shade proxy, not a biological growth model. Odor metadata denotes
uncalibrated semantic sources and does not simulate diffusion.

All preview geometry is non-colliding and static: no fly, no physics steps.
Geometric seating does not prove stable contact or locomotion feasibility.
High visual meshes and medium-resolution maps are used for these previews;
asset fidelity and dynamics benchmarks are separate work.

## Verification

All nine scenes regenerated exactly for object poses, structures, terrain,
lighting, spawns and resource approaches using the same environment and assets.
Asset-content and template hashes plus the NumPy version are recorded; this is
not a promise of bitwise equivalence across arbitrary library versions.
The focused asset/scene suite passes 37 tests, including a 150-scene constraint
screen with conservative fixture geometry. Native XML loading, rendered/map
bounds, output hashes and full video decoding are recorded in `verification.json`.
