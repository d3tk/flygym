"""Download only Poly Haven's CC0 2K apple, verifying published MD5s and recording SHA256s."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def fetch(output):
    output.mkdir(parents=True, exist_ok=False)
    api = "https://api.polyhaven.com/files/food_apple_01"
    listing = json.loads(
        subprocess.check_output(["curl", "-fLsS", "--max-time", "120", "--", api])
    )
    (output / "polyhaven-files.json").write_text(json.dumps(listing, indent=2))
    asset = listing["gltf"]["2k"]["gltf"]
    records = []
    for name, record in [("apple.gltf", asset), *asset["include"].items()]:
        path = output / name
        if not path.resolve().is_relative_to(output.resolve()):
            raise ValueError(f"Unsafe source path: {name}")
        payload = subprocess.check_output(
            ["curl", "-fLsS", "--max-time", "120", "--", record["url"]]
        )
        if hashlib.md5(payload).hexdigest() != record["md5"]:
            raise ValueError(f"Source checksum mismatch: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        records.append(
            {
                "file": name,
                "url": record["url"],
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    spec = {
        "name": "polyhaven_apple",
        "kind": "reference",
        "license": "CC0-1.0",
        "source_url": "https://polyhaven.com/a/food_apple_01",
        "mesh": "apple.gltf",
        "width_mm": 100,
        "mass_kg": 0.18,
        "physics_basis": "Provisional 180 g mass and friction, not measured",
        "friction": [0.8, 0.005, 0.0001],
        "semantics": ["fruit", "odor-associated", "ground-supported"],
        "maps": {
            "rgb": "textures/food_apple_01_diff_2k.jpg",
            "normal": "textures/food_apple_01_nor_gl_2k.jpg",
            "roughness": "textures/food_apple_01_rough_2k.jpg",
        },
        "texture_basis": "Source diffuse + OpenGL tangent normal + roughness maps",
        "source_files": records,
    }
    (output / "spec.json").write_text(json.dumps(spec, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    fetch(p.parse_args().output)
