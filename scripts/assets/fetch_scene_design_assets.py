"""Fetch a small CC0 reference set for environment-only scene designs."""

import argparse
import json
from pathlib import Path

from scripts.assets.fetch_orchard_assets import download, get

MODELS = ("food_kiwi_01", "food_avocado_01", "tree_stump_01", "dry_branches_medium_01")


def fetch(output):
    output.mkdir(parents=True, exist_ok=False)
    for name in (*MODELS, "leaves_forest_ground"):
        folder = output / name
        folder.mkdir()
        files = json.loads(get("https://api.polyhaven.com/files/" + name))
        info = json.loads(get("https://api.polyhaven.com/info/" + name))
        (folder / "files.json").write_text(json.dumps(files, indent=2))
        records = []
        maps = {}
        if name in MODELS:
            asset = files["gltf"]["2k"]["gltf"]
            records.append(download(asset, folder / "original.gltf"))
            for relative, record in asset["include"].items():
                path = folder / relative
                if not path.resolve().is_relative_to(folder.resolve()):
                    raise ValueError("Unsafe source path")
                records.append(download(record, path))
            gltf = json.loads((folder / "original.gltf").read_text())
            width = info["dimensions"][0]
            selection = None
            if name == "dry_branches_medium_01":
                selection = "dry_branches_medium_01_c"
                index = next(
                    i for i, n in enumerate(gltf["nodes"]) if n.get("name") == selection
                )
                gltf["scenes"] = [{"name": "single reference branch", "nodes": [index]}]
                gltf["scene"] = 0
                node = gltf["nodes"][index]
                assert set(node) <= {"name", "mesh", "translation"}, (
                    "Inspect unexpected branch transform"
                )
                primitive = gltf["meshes"][node["mesh"]]["primitives"][0]
                bounds = gltf["accessors"][primitive["attributes"]["POSITION"]]
                width = (bounds["max"][0] - bounds["min"][0]) * 1000
                gltf["meshes"] = [gltf["meshes"][node["mesh"]]]
                node["mesh"] = 0
                gltf["nodes"] = [node]
                gltf["scenes"][0]["nodes"] = [0]
            (folder / "model.gltf").write_text(json.dumps(gltf))
        for role, key in [
            ("rgb", "Diffuse"),
            ("normal", "nor_gl"),
            ("roughness", "Rough"),
        ]:
            path = folder / (role + ".jpg")
            records.append(download(files[key]["2k"]["jpg"], path))
            maps[role] = path.name
        if name not in MODELS:
            records.append(
                download(
                    files["Displacement"]["2k"]["png"], folder / "displacement.png"
                )
            )
        metadata = dict(
            name=name,
            source_url="https://polyhaven.com/a/" + name,
            license="CC0-1.0",
            provider_info=info,
            source_files=records,
        )
        (folder / "source.json").write_text(json.dumps(metadata, indent=2))
        if name in MODELS:
            spec = dict(
                metadata,
                kind="reference",
                mesh="model.gltf",
                maps=maps,
                width_mm=width,
                mass_kg=1.0,
                physics_basis="Unused placeholder for importer; scene-design previews have no dynamics/collision",
                friction=[1, 0.005, 0.0001],
                semantics=["reference", "scene-preview"],
                scale_basis="Source geometry at native glTF metre-to-mm scale; provider width except selected branch accessor width",
                selected_object=selection,
                texture_basis="Original albedo, OpenGL normal and roughness maps",
            )
            (folder / "spec.json").write_text(json.dumps(spec, indent=2))
        print(name, "downloaded", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fetch(args.output)
