"""Fetch the three additional CC0 sources for the first orchard scene."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from PIL import Image


def get(url):
    return subprocess.check_output(
        ["curl", "-fLsS", "--retry", "2", "--max-time", "120", "--", url]
    )


def download(record, path):
    data = get(record["url"])
    if hashlib.md5(data).hexdigest() != record["md5"]:
        raise ValueError(f"Checksum mismatch: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return {
        "file": path.name,
        "url": record["url"],
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def fetch(output):
    output.mkdir(parents=True, exist_ok=False)
    for name, resolution in [
        ("brown_mud_leaves_01", "2k"),
        ("tree_bark_03", "1k"),
        ("rock_09", "1k"),
    ]:
        folder = output / name
        folder.mkdir()
        files = json.loads(get("https://api.polyhaven.com/files/" + name))
        info = json.loads(get("https://api.polyhaven.com/info/" + name))
        (folder / "files.json").write_text(json.dumps(files, indent=2))
        records = []
        maps = {}
        if name == "rock_09":
            asset = files["gltf"][resolution]["gltf"]
            for relative, record in [("rock.gltf", asset), *asset["include"].items()]:
                path = folder / relative
                if not path.resolve().is_relative_to(folder.resolve()):
                    raise ValueError("Unsafe source path")
                records.append(download(record, path))
        for role, key in [
            ("rgb", "Diffuse"),
            ("normal", "nor_gl"),
            ("roughness", "Rough"),
        ]:
            record = files[key][resolution]["jpg"]
            path = folder / f"{role}.jpg"
            records.append(download(record, path))
            maps[role] = path.name
            Image.open(path).convert("RGB").save(folder / f"{role}.png")
        if name == "brown_mud_leaves_01":
            records.append(
                download(
                    files["Displacement"][resolution]["png"],
                    folder / "displacement.png",
                )
            )
            maps["displacement"] = "displacement.png"
        metadata = {
            "name": name,
            "source_url": "https://polyhaven.com/a/" + name,
            "license": "CC0-1.0",
            "provider_info": info,
            "source_files": records,
            "maps": maps,
        }
        (folder / "source.json").write_text(json.dumps(metadata, indent=2))
        if name == "rock_09":
            spec = {
                **metadata,
                "kind": "reference",
                "mesh": "rock.gltf",
                "width_mm": 8,
                "mass_kg": 0.0008,
                "physics_basis": "Boulder scan rescaled to an 8 mm representative pebble; mass/friction assumed",
                "texture_basis": "Source diffuse, OpenGL normal and roughness maps",
                "friction": [1, 0.005, 0.0001],
                "semantics": ["stone", "ground-supported"],
            }
            (folder / "spec.json").write_text(json.dumps(spec, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    fetch(p.parse_args().output)
