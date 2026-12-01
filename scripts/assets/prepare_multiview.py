"""Prepare DX.GL synthetic RGBA apple views for Nerfstudio; no depth/mesh supervision."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def prepare(source, output):
    transforms = json.loads((source / "transforms.json").read_text())
    frames = transforms["frames"]
    if len(frames) < 20:
        raise ValueError("Need at least 20 calibrated views")
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    records, hashes = [], {}
    for frame in frames:
        path = (source / frame["file_path"]).resolve()
        if not path.is_relative_to(source.resolve()):
            raise ValueError("Unsafe image path")
        matrix = np.asarray(frame["transform_matrix"])
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("Invalid camera pose")
        if not np.allclose(matrix[3], [0, 0, 0, 1]) or not np.allclose(
            matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-5
        ):
            raise ValueError("Camera pose must be a rigid homogeneous transform")
        image = Image.open(path).convert("RGBA")
        if image.size != (transforms["w"], transforms["h"]):
            raise ValueError("Image/intrinsics dimensions disagree")
        image = image.resize(
            (transforms["w"] // 2, transforms["h"] // 2), Image.Resampling.LANCZOS
        )
        name = "images/" + path.name
        image.save(output / name)
        records.append({"file_path": name, "transform_matrix": matrix.tolist()})
        hashes[frame["file_path"]] = hashlib.sha256(path.read_bytes()).hexdigest()
    result = {k: transforms[k] / 2 for k in ["fl_x", "fl_y", "cx", "cy", "w", "h"]}
    result["w"], result["h"] = int(result["w"]), int(result["h"])
    result.update(
        camera_model="OPENCV",
        frames=records,
        train_filenames=[r["file_path"] for i, r in enumerate(records) if i % 10 != 0],
        val_filenames=[r["file_path"] for i, r in enumerate(records) if i % 10 == 0],
        test_filenames=[r["file_path"] for i, r in enumerate(records) if i % 10 == 0],
    )
    assert set(result["train_filenames"]).isdisjoint(result["val_filenames"])
    (output / "transforms.json").write_text(json.dumps(result, indent=2))
    (output / "provenance.json").write_text(
        json.dumps(
            {
                "source_url": "https://huggingface.co/datasets/dxgl/multiview-datasets",
                "kind": "synthetic_reconstruction",
                "license": "CC0-1.0",
                "views": len(records),
                "training_views": len(result["train_filenames"]),
                "held_out_views": len(result["val_filenames"]),
                "resolution": [result["w"], result["h"]],
                "supervision": "RGB alpha only; depth, normals, source mesh and source point cloud excluded",
                "source_rgb_sha256": hashes,
                "transforms_sha256": hashlib.sha256(
                    (source / "transforms.json").read_bytes()
                ).hexdigest(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    prepare(args.source, args.output)
