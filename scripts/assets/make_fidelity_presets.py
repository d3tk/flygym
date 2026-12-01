"""Copy an existing LOD bundle and expose all nine mesh/map combinations.

python -m scripts.assets.make_fidelity_presets BUNDLE --output NEW_BUNDLE
No Blender or GPU is needed; geometry, texture pixels and collision stay unchanged.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

from scripts.assets.asset_spec import asset_xml


def build(asset, output):
    if output.resolve().is_relative_to(asset.resolve()):
        raise ValueError("Output must be outside the source bundle")
    manifest = json.loads((asset / "manifest.json").read_text())
    levels = ["high", "medium", "low"]
    for lod in levels:
        if lod not in manifest["lods"]:
            raise ValueError(f"Missing LOD: {lod}")
        for path in ["visual.obj", *[f"{role}.png" for role in manifest["maps"]]]:
            if not (asset / lod / path).is_file():
                raise FileNotFoundError(asset / lod / path)
    shutil.copytree(asset, output)
    presets = {}
    for mesh in levels:
        for texture in levels:
            filename = f"mesh-{mesh}_maps-{texture}.xml"
            maps = {role: f"{texture}/{role}.png" for role in manifest["maps"]}
            text = asset_xml(manifest, mesh, manifest["dimensions_mm"], maps)
            (output / filename).write_text(text)
            presets[f"{mesh}/{texture}"] = {
                "fragment": filename,
                "mesh_lod": mesh,
                "texture_lod": texture,
                "sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
    (output / "fidelity-presets.json").write_text(
        json.dumps(
            {
                "source_manifest_sha256": hashlib.sha256(
                    (asset / "manifest.json").read_bytes()
                ).hexdigest(),
                "presets": presets,
            },
            indent=2,
        )
    )
    return presets


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asset", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    build(args.asset, args.output)
