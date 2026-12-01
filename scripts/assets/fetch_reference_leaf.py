"""Fetch Poly Haven's Dry Quiver Leaf with verified source checksums."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from PIL import Image


ASSET = "dry_quiver_leaf"


def download(url):
    return subprocess.check_output(["curl", "-fLsS", "--max-time", "60", "--", url])


def fetch(output):
    listing = json.loads(download(f"https://api.polyhaven.com/files/{ASSET}"))
    model = listing["gltf"]["1k"]["gltf"]
    output.mkdir(parents=True, exist_ok=False)
    sources = []
    for filename, record in [(f"{ASSET}.gltf", model), *model["include"].items()]:
        path = output / filename
        if not path.resolve().is_relative_to(output.resolve()):
            raise ValueError(f"Unsafe resource path {filename}")
        data = download(record["url"])
        if hashlib.md5(data).hexdigest() != record["md5"]:
            raise ValueError(f"Source checksum mismatch for {filename}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        sources.append(
            {
                "file": filename,
                "url": record["url"],
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    with Image.open(output / f"textures/{ASSET}_arm_1k.jpg") as arm:
        arm.getchannel("G").save(output / "roughness.png")
    spec = {
        "name": ASSET,
        "kind": "reference",
        "source_url": f"https://polyhaven.com/a/{ASSET}",
        "license": "CC0-1.0",
        "attribution": "Greg Zaal (photography), Rico Cilliers (modeling)",
        "mesh": f"{ASSET}.gltf",
        "target_longest_mm": 400,
        "source_object": "dry_quiver_leaf_b",
        "lean_y_degrees": 90,
        "width_mm": 400,
        "mass_kg": 0.002,
        "friction": [0.8, 0.005, 0.0001],
        "physics_basis": "Estimated 2 g dry leaf and provisional friction",
        "texture_basis": "Source diffuse, tangent normal, and green ARM channel as roughness",
        "maps": {
            "rgb": f"textures/{ASSET}_diff_1k.jpg",
            "normal": f"textures/{ASSET}_nor_gl_1k.jpg",
            "roughness": "roughness.png",
        },
        "source_files": sources,
    }
    (output / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    fetch(parser.parse_args().output)
