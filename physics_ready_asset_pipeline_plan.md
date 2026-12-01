# Implementation plan: physics-ready assets for FlyGym / MuJoCo 4

**Milestone 1 only.** Convert existing textured fruit, leaves, and banana-peel assets into dimensionally correct, collision-ready MuJoCo components. This milestone does **not** implement scene generation, stochastic placement, rigid-body settling, deformation simulation, or the scene-authoring agent. It supplies the tested objects that those later stages will use.

**Target stack:** existing FlyGym fork and MuJoCo **4.0.1**. Use the current working Filament material conversion rather than rebuilding the texture system.

**Target outcome:** one deterministic command per source asset produces render geometry, collision geometry, metadata, a loadable MJCF component, and automated validation reports. Demonstrate at least three different assets, including a difficult thin/concave banana peel.

## 0. Important architectural and physical constraints

1. **Use FlyGym's unit system.** FlyGym / NeuroMechFly models use **millimeters, grams, and seconds** (not meters, kilograms, seconds). MuJoCo has no intrinsic unit convention. Verify this in the *exact forked model* before conversion. For a source mesh in meters, multiply positions and mesh dimensions by **1000**; for centimeters, by **10**. If source units are unknown, require a measured target dimension and explicit approval of the derived scale.
2. **Use consistent mass units.** If an asset's material density is specified as g/cm³, divide by **1000** to obtain g/mm³. Water-like density is approximately **0.001 g/mm³**. Never silently use the MKS-oriented default MuJoCo geom density (1000) in a FlyGym mm/g system. For reference, physical gravity in mm/s² is ~9810, but inherit gravitational settings from the existing validated FlyGym scene rather than overriding them.
3. **Visual != collision geometry.** A PBR visual mesh does not automatically make a faithful collider. Standard MuJoCo mesh collisions use convex shapes; a nonconvex mesh used as one collision geom behaves approximately as its convex hull. Use several convex parts for a curved banana peel. Height fields and SDF plugins are exceptions with their own limitations.
4. **Contact geometry must be checked at fly scale.** Large-scale silhouette similarity is insufficient. Map the high-resolution *walkable surface* to contact geometry and quantify deviations in millimeters. Normal/bump maps are not physical bumps.
5. **Do not infer physical truth from generative appearance.** Downloaded and model-generated meshes may have arbitrary dimensions and inaccurate geometry. Dimensions, physical properties, and surfaces must be externally specified, measured, or treated as estimates with provenance.

## 1. Proposed dependencies and sources

Use **`uv`**, preserving the existing FlyGym/MuJoCo environment pins. Add dependencies to the project's tool or dev group, not by inadvertently updating MuJoCo. Suggested Python packages: `trimesh`, `numpy`, `scipy`, `coacd`, `pyyaml`, `pytest`, and optionally `rtree` for proximity queries. Prefer current installed versions, then pin a working lockfile.

| Tool | Use | Official link |
| --- | --- | --- |
| MuJoCo 4.0.1 / `mujoco.MjSpec` | Emit and validate MJCF/MuJoCo components | https://mujoco.readthedocs.io/en/4.0.1/ and https://mujoco.readthedocs.io/en/latest/programming/modeledit.html |
| FlyGym composition | Attach assets to the exact existing fly/world specification | https://neuromechfly.org/2.1.1/tutorials/1b_advanced_model_composition/ |
| `trimesh` | Mesh import, bounds, transforms, normals, topology, mass estimates, sampling, proximity | https://trimesh.org/ |
| **CoACD** | Automatic approximate convex decomposition of concave geometry | https://github.com/SarahWeiii/CoACD |
| Blender, optional/headless | Recover difficult mesh imports, flatten transforms, inspect UVs, export OBJ, manual thin-object colliders | https://www.blender.org/ and https://docs.blender.org/manual/en/latest/ |
| `pytest` | Unit and integration tests | https://docs.pytest.org/en/stable/ |
| `mesh-to-sim-asset`, reference | Example of estimating properties and generating physics-ready collision assets (Drake output, not directly drop-in) | https://github.com/nepfaff/mesh-to-sim-asset |

**Do not add Hunyuan3D, TRELLIS, or SceneSmith as runtime dependencies in Milestone 1.** Keep them as future asset-generation or agent-authoring components. The existing source assets are enough to validate the processing pipeline.

## 2. Assets and outputs

Start with three source assets that stress different collision representations:

- **Round fruit / apple:** near-convex, simplest smoke test; use a single ellipsoid or a simplified convex hull as baseline. Source scale must be grounded in actual dimensions.
- **Leaf:** a thin, possibly open surface. Avoid treating an infinitely thin sheet as a solid volume; prepare a modestly thickened collision representation or simple supporting primitives. Keep the high-detail leaf as the visual mesh.
- **Banana peel:** curled, thin, concave, potentially intersecting itself. Try CoACD, but require a manual or generated compound fallback if automatic parts close the gaps or create physically implausible contacts.

Recommended proposed layout (adapt to the actual repository):

```text
assets/
  source/<asset_id>/...               # originals, unchanged
  processed/<asset_id>/
    visual.obj                       # UV-preserving geometry used by MuJoCo
    collision/part_000.obj           # one convex part per file
    collision/part_001.obj
    manifest.yaml                    # explicit units and physical metadata
    component.xml                    # MJCF assets + body/geoms
    diagnostics.json                 # validation data, config, source hash
    overlay.png                      # visual/collision diagnostic screenshot
tools/asset_pipeline/
  inspect_asset.py
  normalize_asset.py
  generate_colliders.py
  emit_mjcf.py
  validate_asset.py
tests/asset_pipeline/
```

Keep the current working material/texture files and their attribution alongside the processed asset, without changing PBR map conventions unless necessary. MuJoCo's mesh asset loader supports **OBJ, binary STL and MSH**, not GLB as a direct mesh-asset input. For a GLB/GLTF source, use Blender or `trimesh` to convert geometry to OBJ while retaining UVs/material information through the existing material pipeline.

## 3. Asset metadata schema

Write `manifest.yaml` for each asset. **Example schema only; do not treat the numbers as measured values.**

```yaml
id: banana_peel_01
source:
  file: assets/source/banana_peel_01/source.glb
  creator: '<creator>'
  url: '<source URL>'
  license: '<verified license>'
  sha256: '<hash>'
geometry:
  source_length_unit: m             # explicit, or "unknown"
  normalized_length_unit: mm
  target_longest_axis_mm: null      # require reference measurement if unknown
  target_dimensions_mm: null        # optional three-axis validation target
  pivot: center_of_mass_or_geom_center
  axis_convention: z_up
  walkable_regions: []             # optional face IDs or masks
render:
  visual_mesh: visual.obj
  material_manifest: '<existing material reference>'
collision:
  method: coacd                    # primitive | convex_hull | coacd | manual
  files: []
  max_parts: 12                    # initial search cap, tune experimentally
physics:
  mobility: static                 # static | dynamic; chosen per instance later
  mass_g: null                     # required for dynamic variant
  friction: null                   # require assumption + provenance
  inertia_g_mm2: null              # explicit or documented estimation
validation:
  status: pending
  reviewer: null
```

Require **per-field provenance** for dimensions, mass, and friction: `measured`, `source_metadata`, `literature`, `estimated`, or `unverified`. An approximate material label is not a measured friction coefficient.

## 4. Implementation work packages

### Package A: source inspection and normalization (0.5–1 day)

CLI contract: `inspect_asset --input <path> --output <diagnostics.json>` and `normalize_asset --manifest <manifest.yaml>`.

1. Import the source without mutating it. Resolve embedded and external geometry and texture files.
2. Record bounds, number of components, triangle count, UV availability, mesh winding, watertightness, degenerate faces, disconnected islands, source orientation, and raw bounding dimensions.
3. Apply **one explicit** scale matrix to put vertex coordinates into mm, and one explicit orientation transform into a consistent local Z-up frame. Bake transforms into exported vertices and record the matrix. Recompute bounds. Do not normalize every asset to a unit bounding box.
4. Preserve a local asset pivot used by both render and collision meshes. Validate that their transformation matrices agree.
5. For non-watertight or thin assets, mark that volume-based mass/inertia cannot be trusted. Do not automatically fill holes that are intentional (banana peel gaps, leaf edges).
6. Export `visual.obj`, retaining material metadata and UVs. Verify the rendered image against the existing PBR-enabled source.

**Gate A:** a roundtrip import/export preserves object orientation and target dimensions; no NaNs, empty geometry, missing visual mesh, unexpected UV loss, or unapproved unit guesses.

### Package B: collision generation with pluggable strategies (1–2 days)

CLI contract: `generate_colliders --manifest <manifest.yaml> --method <method> --seed <seed>`.

Implement a common interface returning a list of convex mesh parts or primitive definitions:

1. `primitive`: spheres, ellipsoids, boxes, capsules for simple shapes.
2. `convex_hull`: baseline single hull for nearly convex objects.
3. `coacd`: approximate convex decomposition of complicated meshes; emit each part separately. CoACD supports a real-metric threshold, but **verify its unit semantics** before passing mm-native coordinates; alternatively convert to meters inside the tool and convert parts back to mm.
4. `manual`: fallback compound parts authored in Blender or fitted by a script. Necessary for thin/open objects if automatic decomposition invents filled-in volume.

For the three examples:

- Fruit: compare ellipsoid vs single convex hull.
- Leaf: start with a thin collision plate/capsules, with **explicit nonzero thickness** and a documented front/back contact convention.
- Banana peel: run CoACD and compare 1, 4, 8, 12-part approximations (where feasible). If it bridges the open cavity, replace with a manually fitted compound mesh. Avoid internal collisions between parts attached to the same object and redundant material/mass counting.

Record collider count, collider triangles, volume, and convexity per part. Keep different collision LODs as reusable variants; do not assume more parts are always better.

**Gate B:** all collider parts compile in MuJoCo; the compound does not fill obvious holes or diverge from accessible surfaces unacceptably; no inverted, degenerate, or unexpectedly huge parts.

### Package C: physical properties and MJCF (0.5–1 day)

CLI contract: `emit_mjcf --manifest <manifest.yaml> --variant static|dynamic`.

- Reference **visual and collision meshes separately**, with the exact same asset-local frame and unit system.
- Visual geom: material, `contype="0"`, `conaffinity="0"`, `density="0"` (and visual group, e.g. group 1).
- Collision geoms: render-hidden group (e.g. group 3, with viewer/render settings excluding this group), `contype` / `conaffinity` selected to match FlyGym contact filtering. Use explicit, intentionally conservative friction parameters.
- Static variant: attach to the world as a fixed body; no free joint.
- Dynamic variant: free joint, **explicit positive mass and valid inertia** in the FlyGym g/mm convention; preferably specify `<inertial>` explicitly so overlapping convex parts do not inflate mass.
- Keep object collisions separate from fly visual geoms and inspect actual fly leg/tarsus contact filters. Use a dedicated contact-only test before any walking controller test.
- Namespacing: prefix assets and body/geom names by asset instance to avoid conflicts when many instances share assets.

Example *conceptual* MJCF fragment (actual paths, geom groups, contact filters, inertia and texture syntax depend on current fork):

```xml
<asset>
  <mesh name="peel_visual" file="visual.obj"/>
  <mesh name="peel_collision_000" file="collision/part_000.obj"/>
</asset>
<worldbody>
  <body name="peel_instance" pos="0 0 1">
    <!-- For a movable version, add a freejoint and explicit inertial element. -->
    <geom type="mesh" mesh="peel_visual" contype="0" conaffinity="0"
          density="0" group="1"/>
    <geom type="mesh" mesh="peel_collision_000" contype="1"
          conaffinity="1" group="3"/>
  </body>
</worldbody>
```

**Gate C:** compile with MuJoCo **4.0.1** and attach to your actual FlyGym scene using `mujoco.MjSpec`. Rendered meshes match the pre-conversion asset; collision shapes appear only when visualizing collision groups; disabled visual geoms do not participate in contact generation.

### Package D: geometric and physical validation (1–2 days)

CLI contract: `validate_asset --manifest <manifest.yaml> --report <path>`.

**Geometric tests**:

1. Test asset bounding box in mm against the documented target. Reject gross scale errors. Target a default maximum 5% dimension error **only when reliable reference dimensions exist**.
2. Sample thousands of points on the visual surface and compound collision surface. Compute bidirectional nearest-surface distances in **mm**; report median, p95, p99 and maximum plus errors specifically on walkable faces. Surface-matching thresholds are provisional: start by reporting error fractions exceeding **0.1 mm** and **0.25 mm**, then choose thresholds based on actual tarsus size and behavioral tests. These thresholds are engineering diagnostics, not biological ground truth.
3. For thin shells, report whether an accessible gap was accidentally closed by a convex proxy, and minimum gap width where relevant.
4. Produce three views: shaded visual mesh, collision mesh overlay, and fly-scale camera view with a 3-mm scale marker.

**Physical tests**:

1. For each dynamic object, compile a minimal floor + object fixture with gravity from FlyGym. Verify positive definite inertial data, no explosive motion, finite state, bounded contact penetration, and no tunneling under a reasonable drop height.
2. Apply a known lateral impulse or force to check that the object moves and that mass/friction influence its response. A tiny test object should be more easily moved than a heavy fruit. This test establishes physical functionality, **not** the ability of a real fly to push it.
3. Add a simplified sphere/tarsus proxy with FlyGym-matched contact settings to probe the walkable surface. Check where its contact position differs from the visual surface. Do **not** change the fly controller's validated contact parameters merely to make a collider pass.
4. For static objects, verify the object does not move and the fly's leg contacts are recorded when expected.

**Performance tests**:

- Fixture baselines: no object, 1 primitive collider, 1 convex hull, 4/8/12 convex parts.
- Measure physics stepping time on CPU separately from Filament rendering, MJCF compile time, file size, and collider count. Use the same settled initial fixture and fixed simulation horizon.
- Explicitly record the geometry error vs. physics cost for each collision LOD to support a report figure.

**Gate D:** tests pass on all three asset types; visual-collision overlap is illustrated; all dynamic variants that claim mobility have stable minimal-fixture behavior; geometry-vs-cost tradeoff is quantified.

## 5. Suggested implementation order and time budget

| Order | Work | Time estimate | Evidence of completion |
| --- | --- | --- | --- |
| 1 | Confirm units + inspect 3 assets | 0.5 day | Bounds/UV/scale report |
| 2 | Normalize a single fruit + export visual mesh | 0.5 day | Re-import/render comparison |
| 3 | Add fruit primitive/hull collider + MJCF | 0.5 day | Compiled fixture, collision overlay |
| 4 | Add leaf thin collider + physical validation | 0.5–1 day | Leaf contact probe |
| 5 | Add banana-peel compound decomposition + fallback | 1–1.5 days | Convex-part LOD sweep and overlays |
| 6 | Full tests, docs, integration, benchmark | 1 day | Three complete asset manifests, performance table |

**Estimate:** ~4–5 focused working days, assuming the existing assets and texture conversion are already usable. The banana-peel collider may need manual adjustment; reserve margin.

## 6. Deliverables and acceptance criteria

- [ ] Source assets are preserved, with attribution and hashes.
- [ ] Three existing assets processed (fruit, leaf, banana peel).
- [ ] Explicit unit conversion to FlyGym millimeter/gram coordinates is verified.
- [ ] Material appearance/UVs survive the conversion.
- [ ] Visual and collision meshes are distinct and aligned in the same local frame.
- [ ] Static and dynamic MJCF variants compile under MuJoCo 4.0.1; dynamic objects use valid masses/inertias.
- [ ] Collision parts approximate relevant walkable surfaces, including banana-peel gaps.
- [ ] Automated collision geometry reports and screenshots are generated.
- [ ] A minimal physical test verifies contact, gravity, and an applied push.
- [ ] A physics-cost vs. geometric-fidelity figure is produced for the collision-LOD sweep.
- [ ] A smoke test confirms adding one asset to the existing FlyGym fork does not break fly contacts or rendering.
- [ ] Processing is deterministic given the source, metadata, tool versions, and random seed; reprocessing skips unchanged inputs through a content-hash cache.

### Definition of done

Running one asset-processing command yields a package that can be placed in the fly scene with the correct physical dimensions, high-quality appearance, and tested collision behavior **without editing the asset manually during each training run**.

The banana peel may still initially be positioned upright if the scene generator gives it an upright pose. **Natural resting orientation is Milestone 2: offline rigid-body settling.** The goal here is to ensure its geometry and dynamics will make that next stage physically meaningful.

## 7. Research figures worth preserving for the course report

1. **Visual mesh versus colliders:** fruit/leaf/banana peel, side-by-side, with dimensions and a fly-scale ruler.
2. **Collider quality-cost Pareto curve:** p95 surface mismatch (mm) versus physics step time for primitive, hull, and CoACD variants.
3. **Unit and mass validation:** inferred/assigned dimensions, mass, inertia, and collision counts per asset.
4. **Contact demonstration:** a small proxy or actual fly tarsus touching visible geometry at the same location as the collider.

These are substantive graphics and geometry-processing results, not only scene-design screenshots.

## 8. Key references

- FlyGym millimeter/gram convention and `MjSpec`: https://neuromechfly.org/2.1.1/tutorials/1b_advanced_model_composition/
- MuJoCo modeling diagnostics, visual/collision separation: https://mujoco.readthedocs.io/en/latest/modeling.html
- MuJoCo convex collisions and decomposition: https://mujoco.readthedocs.io/en/stable/computation/
- MuJoCo mesh formats / XML reference: https://mujoco.readthedocs.io/en/latest/XMLreference.html
- MuJoCo procedural model editing: https://mujoco.readthedocs.io/en/latest/programming/modeledit.html
- `trimesh` docs and distance queries: https://trimesh.org/ and https://trimesh.org/trimesh.proximity.html
- CoACD official implementation: https://github.com/SarahWeiii/CoACD
- `mesh-to-sim-asset` (related approach): https://github.com/nepfaff/mesh-to-sim-asset
