# Scene-object asset library

The library includes fruit, food scraps, wood, rocks and terrain materials.
[Seeded scene templates](PROCEDURAL_SCENES.md) describe the current kitchen,
outdoor-waste and forest-floor previews. `catalog.json` records asset provenance.
[Texture benchmarking](TEXTURE_BENCHMARK.md) describes the controlled texture-only
throughput and memory experiment.
[Paper environment benchmarks](PAPER_ENV_BENCHMARK.md) compare the original
training arenas and current rich scenes. Large downloaded and
generated assets live in `.output/`, not in the source package. No FlyGym runtime,
fly physics, retinal renderer, FlyVis, or Warp renderer is modified.

The reference is [Poly Haven Food Apple 01](https://polyhaven.com/a/food_apple_01),
CC0, with a documented 0.1 m width. We fetch only its 2K glTF and required maps.
The synthetic benchmark is [DX.GL's apple dataset](https://huggingface.co/datasets/dxgl/multiview-datasets),
196 calibrated synthetic RGBA views of a CC0 model, not photographs of a real
apple. The RGB images are already lit. A NeRF-baked texture is therefore radiance
with possible baked lighting, **not recovered albedo**.

## Reference import

Blender is used for mesh import and UV-preserving decimation. It runs in a
separate Python 3.11 tool environment; do not install bpy into FlyGym's runtime.
The importer accepts a single-material textured OBJ or glTF with a UV atlas.
The optional `keep_largest_component: true` setting welds coincident vertices,
keeps the dominant surface-area component, and recomputes face winding/normals.
Removed face counts and retained area are recorded. It does not fill holes.
It rejects splat PLY/point clouds, missing UVs, and multiple material slots; those
need surface extraction and/or atlas baking first.

```sh
uv venv --managed-python --python 3.11 .output/apple-tools
uv pip install --python .output/apple-tools/bin/python \
  -r scripts/assets/tools-requirements.txt
uv run --no-sync python scripts/assets/fetch_reference_apple.py \
  --output .output/apple-source
.output/apple-tools/bin/python scripts/assets/import_mesh.py \
  .output/apple-source/spec.json --output .output/apple-reference
```

The fetcher checks Poly Haven's published MD5 values and records SHA-256 hashes.
All output paths must be new directories; existing bundles are never overwritten.
The spec identifies mesh and texture paths, source URL, license, source kind,
scale calibration, mass, friction, semantic tags, and the basis for physical and
texture properties. Use it as the input contract for another exported mesh.

Blender's glTF importer already converts to Z up. Exported OBJ can explicitly
specify `mesh_up_axis: "Y"` or `"Z"`; Y-up coordinates rotate to Z up before scale
calibration. Width is along X after that rotation. The base of the full visual
bounding box is Z=0, and its XY centre is the placement origin. Manifest dimensions
include the stem, and LOD bounds may change slightly during decimation.

Each resulting bundle contains:

- `manifest.json`: provenance, physical dimensions, scale/origin transform, LOD
  triangle counts and dimensions, physical assumptions, maps, and hashes.
- `high/`, `medium/`, `low/`: UV-mapped OBJ plus PNG maps at maximum 2048, 1024,
  and 512 pixels. Source normal maps reuse the preserved UV atlas rather than being
  rebaked against each simplified mesh. The source mesh is retained for high; medium and low target
  2000 and 500 triangles. These are requested targets, not guarantees: non-manifold
  reconstructions can stall decimation. Exact counts are recorded.
- `high.xml`, `medium.xml`, `low.xml`: MJCF asset/body fragments with separate
  non-colliding visual mesh and invisible ellipsoid collision geometry.

Units are **millimetres, kilograms, seconds**. Gravity for a new standalone scene
is 9810 mm/s²; attaching the fragment to a FlyGym world inherits that world's
settings instead. The reference width is calibrated to the documented 100 mm.
Mass (0.18 kg) and friction are provisional values, not measurements. The collision
ellipsoid is a bounding-box approximation including the stem, not an accurate
contact surface. This is suitable for an import/interaction proof, not calibrated
feeding, climbing, or fruit-contact experiments. Semantic odor tags are metadata;
no odor source is automatically created.

## Placement in an existing world

The fragments are static by default. Set resource directories before attaching
one from an arbitrary working directory. This example leaves world physics and
cameras unchanged:

```python
from pathlib import Path
import mujoco

bundle = Path('.output/apple-reference').resolve()
asset = mujoco.MjSpec.from_file(str(bundle / 'medium.xml'))
asset.meshdir = str(bundle)
asset.texturedir = str(bundle)
frame = world.mjcf_root.worldbody.add_frame(pos=[100, 0, 0])  # mm
world.mjcf_root.attach(asset, prefix='apple_0_', frame=frame)
```

Use distinct prefixes for multiple instances. For a dynamic object, add a
freejoint to the fragment's body before attaching. Set a different calibrated
width in the input spec and rebuild to change size; no physical parameters are
inferred from appearance. Collision and mass are independent of visual LOD.

## RGB reconstruction

The implemented reconstruction route is Nerfstudio Nerfacto, followed by
[Nerfstudio TSDF mesh extraction and texture baking](https://docs.nerf.studio/quickstart/export_geometry.html).
It does not yet implement SuGaR or arbitrary Gaussian-splat surface extraction.
No mesh geometry is fabricated directly from Gaussian centres.

Use a separate managed Python 3.11 environment with headers, a compiler, and an
allocated NVIDIA GPU. The script selects the PyTorch field implementation;
tiny-cuda-nn is unnecessary for this baseline.

```sh
uv venv --managed-python --python 3.11 /WORK/reconstruction-env
uv pip install --python /WORK/reconstruction-env/bin/python \
  -r scripts/assets/reconstruction-requirements.txt
```

Stage the apple ZIP from the dataset card into `/WORK/source/apple.zip` and
extract it into `/WORK/source/multiview/`. Keep the ZIP hash with provenance.
Place the repo's `scripts/assets/` under `/WORK/scripts/assets/` and the asset
processing environment at `/WORK/tools-env/`. Inside a Slurm GPU allocation:

```sh
export APPLE_WORK=/WORK
export FLYGYM_PYTHON=/absolute/path/to/flygym/.venv/bin/python
bash scripts/assets/reconstruct_apple.sh
```

`prepare_multiview.py` halves RGB resolution to 512×512 and adjusts intrinsics.
Every tenth view is held out: 176 training and 20 validation/test views. Depth,
normals, source point cloud, and source mesh are excluded. The held-out set serves
both evaluation roles; it is not a separate untouched test set for model selection.
The script trains 6000 iterations with calibrated camera poses fixed and no per-image
appearance embedding, evaluates held-out views, extracts a TSDF
surface from NeRF-predicted depth, and bakes a colour texture. The export is bounded to the known normalized apple scan volume; this bound
is specific to the DX.GL camera configuration and must be recalibrated for another dataset.
A gross bounds/blank-texture check runs before import; it is not a visual-quality
acceptance test. It then feeds
that OBJ and texture into **the same importer** as the reference.

The extracted model has arbitrary reconstruction units. Its width is explicitly
calibrated to an assumed 100 mm. That scale, the 180 g mass, and friction are not
estimated by the network. No normal or roughness map is recovered from the lit
RGB images; those remain absent, with an explicitly matte material default.

Training and export use the isolated reconstruction environment; GPU validation
uses `FLYGYM_PYTHON`. Configure `PYTHONPATH` or `FLYGYM_ASSET_CACHE_DIR` externally
if the FlyGym checkout/assets are not installed at their usual locations.
Full package freezes and executed job scripts belong with output provenance.

## Validation

On an allocated NVIDIA GPU with the existing FlyGym environment available:

```sh
python scripts/assets/validate_asset.py .output/apple-reference \
  --output .output/apple-validation
```

Validation simulates a dynamic drop for every LOD, checks finite state, contacts,
and settling, then renders a separate static scene with an actual NeuroMechFly
at native scale. It captures warm, cool, and dim illumination, fly-scale close-ups,
and render/readback timings at 960×720. The fly is posed for rendering only;
fly locomotion or climbing contact against the apple is not validated here. Timings exclude physics and scene updates;
these are small-scene screens, not a general throughput benchmark. Generated
`scene.xml` is a demonstration snapshot with absolute resource paths, while the
asset bundle itself has relative resource paths.

Offline contract/scale/split checks:

```sh
uv run --no-sync pytest -c /dev/null -p no:cacheprovider \
  --confcutdir=tests/scripts tests/scripts/test_asset_pipeline.py -q
```

## Results from this first experiment

Open `.output/apple-library/index.html` and `REPORT.md` on this laptop. The final
reference and experimental reconstructed bundles are under
`.output/apple-library/processed-fixed-camera/assets/`.

The reference passed scale, lighting, contact, portability and LOD screens, with
7,012 / 1,999 / 499 triangles and 2048 / 1024 / 512-pixel maps. The fixed-camera
RGB reconstruction completed the same pipeline but remains **not library-ready**:
visible gaps, non-manifold geometry and baked illumination remain. Its requested
2,000/500-face targets stall at 6,645 faces, so its medium/low presets differ in
texture resolution rather than geometry. Three labelled files are not proof of
three distinct geometric LODs. The report preserves the unsuccessful results,
actual counts, validation estimates and provenance rather than hiding these limits.

## Reference-only visual fidelity and performance

Current work uses the Poly Haven reference; the NeRF candidate is on hold.
The reference has independently selectable geometry (7,012 / 1,999 / 499
triangles) and colour/normal/roughness maps (2048 / 1024 / 512 pixels per side).
The Blender importer above generates these source levels. To expose all nine
combinations without Blender or a GPU:

```sh
uv run --no-sync python -m scripts.assets.make_fidelity_presets \
  .output/apple-library/processed-fixed-camera/assets/polyhaven_apple \
  --output NEW_REFERENCE_BUNDLE
```

Load `mesh-high_maps-low.xml`, for example, to retain the full mesh while using
512-pixel maps. Scale, collision, mass and friction remain unchanged. The command
copies the source bundle and preserves it; output must be a new directory outside
the source. `fidelity-presets.json` indexes all nine fragments. Set mesh/texture
resource directories and attach with a prefix as in the placement example above.

A ready-to-use copy is at `.output/apple-fidelity-2647954/apple-presets/`.
Open `.output/apple-fidelity-2647954/index.html` for visual comparisons and the
isolated A40 benchmark. At 960×720, matched high/medium/low presets measured
approximately 208/211/215 render-and-readback FPS and 196/147/135 MiB GPU memory.
Three repeats per setting show overlapping timing ranges; lower mesh detail did
not provide a clear speedup. Texture resolution is the clear memory lever.
With 100 shared copies, all presets remained near 200 FPS with the same GPU
memory levels. That scene explicitly shares one mesh and three textures rather
than duplicating resources for every body. Loading additional high-resolution
map sets would still consume memory even if some objects use lower presets.

The reproducible benchmark runs one setting per fresh process on an allocated GPU:

```sh
python -m scripts.assets.benchmark_fidelity PATH_TO_REFERENCE_BUNDLE \
  --mesh high --texture low --copies 1 --output NEW_RESULT.json
```

This measures one camera's synchronous render throughput, not physics, FlyVis,
Warp batching or 100 independent worlds. See the saved report for raw data,
process RAM, memory-sampling limits and full methods.

## Orchard scene

See [ORCHARD.md](ORCHARD.md) for the first seeded orchard-floor scene, new assets,
reproduction commands, scale assumptions and GPU validation results.

## Environment design previews

See [SCENE_DESIGNS.md](SCENE_DESIGNS.md) and [scene_designs.json](scene_designs.json)
for three initial environment layouts, native-scale new reference assets,
camera-only fly-throughs, stills and x–y placement maps. The local gallery is
`.output/scene-designs-2649719/index.html`. This stage includes no fly rollouts.

## Physics-ready apple baseline

Build the Poly Haven reference's ellipsoid and convex-hull collision variants
with the existing dev dependencies and MuJoCo 4.0.1:

```sh
PYTHONPATH=src uv run --no-sync python -m scripts.assets.build_physics_asset \
  .output/apple-library/processed-fixed-camera/assets/polyhaven_apple \
  --output .output/physics-ready-apple
```

Use a new output directory. The builder copies the high-resolution visual mesh
and PBR maps byte for byte, then writes static and dynamic fragments for each
collider. The physics-ready fragments use **mm, g, s**, including 180 g of
estimated mass and a common bounding-ellipsoid inertia for both colliders.
The earlier import and scene-preview scripts still use their legacy mass fields.
The exact fork's NeuroMechFly rigging sums to about 0.001 g (1 mg) and uses
9810 mm/s² gravity.

`diagnostics.json` reports seeded bidirectional surface distances, single-object
drop and push checks, settled CPU step times, and a FlyGym world compile check with an explicit left-front tarsus contact
probe. The probe deliberately overlaps the tarsus and hull to verify contact
registration. The drop fixture uses FlyGym's default contact solver settings. When composing a
world, register explicit fly-to-object contact pairs for the intended leg geoms,
using the same contact setup as the world's ground pairs. FlyGym's contact geoms
use zero bitmasks and are paired explicitly.

The full source-to-scene workflow, including all three assets, offline settling,
the pinned leaf demonstration, and the authoring CLI, is in
[Physics assets and scene authoring](PHYSICS_PIPELINE.md).
