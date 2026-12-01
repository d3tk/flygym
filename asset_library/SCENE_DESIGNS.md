# Environment scene designs

The current stage is visual composition: stills, camera fly-throughs and x–y
item maps. No fly, controller rollout or dynamics validation is included.

Open `.output/scene-designs-2649719/index.html` on this laptop.

| Design | Composition |
| --- | --- |
| Mixed-fruit fall | Two apples, kiwi and avocado clustered on muddy leaf-litter ground |
| Open foraging clearing | Fruit and clutter around a more open center, with lower-angle lighting |
| Woodland edge | Apple and kiwi on leaf-litter ground, framed by a native-scale stump and one scanned branch |

Each design includes a 12-second 1440×1080 camera-only video, overview,
ground-level and detail stills, a labeled 50 mm x–y grid, a full backdrop context
map, coordinate CSV, placement/camera JSON and portable scene XML. Keep the shared
resources directory beside the scene folders when moving the previews.

The 400×400 mm dashed box is a study-area reference, not a physical container.
Large woodland backdrops intentionally sit outside it. The stump retains its
roughly 1426×1590×573 mm source dimensions; the selected branch is approximately
131×777×143 mm. The branch collection is explicitly reduced to object
`dry_branches_medium_01_c`, with its original metre-to-millimetre scale retained.
It is not the full collection shrunk to twig size. New reference meshes retain
source detail; their maps use 1K resolution. Existing apple and rock resources
retain their previous medium meshes. The small additional sticks are procedural.

Ground uses source displacement and normal maps, with 1300 mm brown-mud or
1260 mm leaf-litter texture tiles. Black-to-white relief is assumed to be 3 mm,
not calibrated soil depth. Camera animation interpolates only the render camera;
all models have zero dynamic DOFs and all collision flags are disabled.

## Reproduce

```sh
python -m scripts.assets.fetch_scene_design_assets --output NEW_SOURCES
# In the existing Blender/bpy tool environment, for each of the four mesh assets:
python scripts/assets/import_mesh.py NEW_SOURCES/ASSET/spec.json \
  --output NEW_LIBRARY/ASSET
python -m scripts.assets.design_scenes \
  --reference PATH_TO_EXISTING_DISPLACEMENT_SCENE \
  --library NEW_LIBRARY --sources NEW_SOURCES \
  --designs asset_library/scene_designs.json --output NEW_PREVIEWS
python -m scripts.assets.render_scene_design NEW_PREVIEWS/fruit_fall
# Repeat rendering for open_clearing and woodland_edge.
```

`scene_designs.json` specifies placements, orientations, lighting and the woodland
overview camera. Render with the existing MuJoCo 4.0.1 / Vulkan GPU environment.
Final Raider A40 job 2649719 reuses processed imports from job 2649703. Executed
source snapshots, batch file, download provenance and original checksums are
included in the output. No Sketchfab assets or new reconstructions were used.
The source links and CC0 license records are in the catalog and output README.

The layout map footprints are computed from the actual transformed visual meshes.
A native MuJoCo check confirms those mesh bounds agree with the map data within
0.02 mm; observed errors were below 0.00004 mm. All projected footprints are
non-overlapping. All three portable models compiled locally, original hashes
verified and all 1080 video frames decoded at the intended resolution. Twenty-nine
focused checks passed, including pose/scale/native-frame correspondence, camera
interpolation and orthonormality, UV scaling and background extent.

These are scene-design drafts. Stable physical support, collision shapes,
traversability, odor fields and FlyVis integration remain separate work. Importer
mass fields are unused placeholders for these visual-only models.


The fixed designs above are superseded for procedural work by the shared
[seeded scene templates](PROCEDURAL_SCENES.md), with three variants per template.
