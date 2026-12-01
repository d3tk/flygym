"""Small offline checks for asset metadata, MJCF and reconstruction split boundaries."""

import importlib.util
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import pytest


def load(name):
    path = Path(__file__).parents[2] / "scripts/assets" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


asset_spec = load("asset_spec")
prepare_multiview = load("prepare_multiview")


def spec():
    return {
        "name": "apple",
        "kind": "reference",
        "width_mm": 100,
        "mass_kg": 0.18,
        "friction": [0.8, 0.005, 0.0001],
        "maps": {"rgb": "skin.png"},
        "license": "CC0-1.0",
        "source_url": "https://example.org/apple",
        "physics_basis": "Assumed",
        "texture_basis": "Source diffuse",
    }


def test_visual_collision_and_physical_units_are_separate():
    root = ET.fromstring(
        asset_spec.asset_xml(spec(), "high", [100, 95, 110], {"rgb": "high/rgb.png"})
    )
    visual, collision = root.findall(".//geom")
    assert visual.get("contype") == "0" and visual.get("mass") == "0"
    assert collision.get("type") == "ellipsoid" and collision.get("mass") == "0.18"
    assert collision.get("size") == "50.0 47.5 55.0"
    assert collision.get("castshadow") == "false"
    assert root.find(".//freejoint") is None
    assert root.find(".//layer").get("role") == "rgb"


@pytest.mark.parametrize(
    "key,value",
    [
        ("width_mm", 0),
        ("width_mm", float("nan")),
        ("mass_kg", -1),
        ("name", "../apple"),
    ],
)
def test_reject_invalid_scale_or_name(key, value):
    values = spec()
    values[key] = value
    with pytest.raises(ValueError):
        asset_spec.validate_spec(values)


def test_multiview_split_excludes_depth_and_pointcloud(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    frames = []
    for i in range(20):
        name = f"{i:02}.png"
        Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(source / name)
        frames.append(
            {
                "file_path": name,
                "depth_file_path": "should_not_read.png",
                "transform_matrix": np.eye(4).tolist(),
            }
        )
    data = {
        "fl_x": 8,
        "fl_y": 8,
        "cx": 4,
        "cy": 4,
        "w": 8,
        "h": 8,
        "frames": frames,
        "ply_file_path": "unused.ply",
    }
    (source / "transforms.json").write_text(json.dumps(data))
    output = tmp_path / "training"
    prepare_multiview.prepare(source, output)
    result = json.loads((output / "transforms.json").read_text())
    assert result["fl_x"] == 4 and result["w"] == 4
    assert len(result["train_filenames"]) == 18 and len(result["val_filenames"]) == 2
    assert set(result["train_filenames"]).isdisjoint(result["val_filenames"])
    assert "ply_file_path" not in result
    assert all("depth_file_path" not in f for f in result["frames"])
    with pytest.raises(FileExistsError):
        prepare_multiview.prepare(source, output)


def test_calibration_rotates_y_up_and_sets_ground_origin():
    vertices = np.array([[-1, 0, -2], [1, 4, 2], [0, 2, 0.0]])
    result, factor, origin = asset_spec.calibrate_vertices(vertices, 100, "Y")
    assert factor == 50
    np.testing.assert_array_equal(np.ptp(result, axis=0), [100, 200, 200])
    assert result[:, 2].min() == 0
    assert result[:, 0].min() == -50 and result[:, 0].max() == 50
    with pytest.raises(ValueError):
        asset_spec.calibrate_vertices([[0, 0, 0]], 100)


def test_export_guard_rejects_blank_texture_and_distant_background(tmp_path):
    checker = load("check_apple_export")
    mesh = tmp_path / "mesh.obj"
    mesh.write_text("v 0 .2 0\nv .1 .3 0\nv 0 .3 .1\n")
    Image.new("RGB", (8, 8), (255, 255, 255)).save(tmp_path / "material_0.png")
    with pytest.raises(ValueError, match="nearly constant"):
        checker.check(tmp_path)
    texture = np.zeros((8, 8, 3), dtype=np.uint8)
    texture[:, :, 0] = 200
    Image.fromarray(texture).save(tmp_path / "material_0.png")
    assert checker.check(tmp_path)["texture_rgb_range"] == [0, 200]
    mesh.write_text("v 100 .2 0\nv .1 .3 0\nv 0 .3 .1\n")
    with pytest.raises(ValueError, match="scan volume"):
        checker.check(tmp_path)


def test_cleanup_setting_requires_explicit_boolean():
    values = spec()
    values["keep_largest_component"] = "false"
    with pytest.raises(ValueError, match="boolean"):
        asset_spec.validate_spec(values)
