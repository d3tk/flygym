"""Guard the known synthetic apple export against distant-background and blank-atlas failures."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def check(folder):
    vertices = []
    with (folder / "mesh.obj").open() as f:
        for line in f:
            if line.startswith("v "):
                vertices.append([float(x) for x in line.split()[1:4]])
    vertices = np.asarray(vertices)
    texture = np.asarray(Image.open(folder / "material_0.png").convert("RGB"))
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Invalid exported vertices")
    lower, upper = vertices.min(0), vertices.max(0)
    # This crop is specific to DX.GL's apple and the recorded Nerfstudio pose scale.
    if np.any(lower < [-0.32, -0.12, -0.32]) or np.any(upper > [0.32, 0.52, 0.32]):
        raise ValueError(
            f"Export extends outside the apple scan volume: {lower}, {upper}"
        )
    if np.ptp(texture) < 20:
        raise ValueError(
            "Apple texture is nearly constant; inspect extraction/baking before import"
        )
    result = {
        "bounds_training_coordinates": [lower.tolist(), upper.tolist()],
        "texture_rgb_range": [int(texture.min()), int(texture.max())],
        "texture_rgb_std": float(texture.std()),
        "scope": "Gross background/blank-atlas guard, not a visual-quality acceptance test",
    }
    (folder / "export-check.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    print(json.dumps(check(p.parse_args().folder), indent=2))
