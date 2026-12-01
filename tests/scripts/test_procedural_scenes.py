import copy
import hashlib
import importlib
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    module = importlib.import_module("scripts.assets.procedural_scenes")
    config = json.loads(
        (Path(__file__).parents[2] / "asset_library/scene_templates.json").read_text()
    )
    config["preview_grid_points"] = 33
    dims = {
        "apple": [100, 98, 88],
        "kiwi": [70, 69, 90],
        "avocado": [95, 95, 143],
        "stump": [1426, 1590, 573],
        "branch": [131, 777, 143],
        "rock": [74, 145, 33],
        "banana": [99, 189, 43],
        "bun": [104, 114, 63],
        "bark_debris": [187, 399, 66],
        "moss": [18, 14, 28],
        "stump2": [1522, 1393, 522],
        "rotten_apple": [45, 46, 100],
        "orange_slice": [68, 40, 37],
        "banana_peel": [180, 115, 92],
        "waste_apple": [113, 101, 141],
        "waste_banana": [193, 102, 225],
        "orange_peel": [130, 157, 98],
        "cup": [70, 70, 45],
    }
    registry = {
        name: {
            "points": np.array(
                list(itertools.product([-w / 2, w / 2], [-d / 2, d / 2], [0, h]))
            ),
            "digest": hashlib.sha256(name.encode()).hexdigest(),
        }
        for name, (w, d, h) in dims.items()
    }
    path = tmp_path / "height.png"
    Image.fromarray(np.linspace(0, 65535, 256).reshape(16, 16).astype(np.uint16)).save(
        path
    )
    return (
        module,
        config,
        registry,
        {n: path for n in ["brown_mud_leaves_01", "leaves_forest_ground"]},
    )


@pytest.mark.parametrize("name", ["kitchen", "outdoor_waste", "forest_floor"])
def test_seeded_templates_reproducible_supported_and_accessible(setup, name):
    module, config, registry, images = setup
    first = module.generate(config, name, 0, registry, images)
    assert first == module.generate(config, name, 0, registry, images)
    second = module.generate(config, name, 1, registry, images)
    assert first["objects"] != second["objects"]
    for scene in [first, second, module.generate(config, name, 2, registry, images)]:
        resources = {o["id"] for o in scene["objects"] if o["resource"]}
        assert resources == {a["resource"] for a in scene["resource_approaches"]}
        assert all(
            abs(
                o["support_verification"]["min_vertex_gap_mm"]
                + o["support_verification"]["burial_depth_mm"]
            )
            < 1e-6
            for o in scene["objects"]
        )
        assert all(0.95 <= o["scale"] <= 1.05 for o in scene["objects"])
        for i, a in enumerate(scene["objects"]):
            surface = next(
                s for s in scene["support_surfaces"] if s["id"] == a["support"]
            )
            if not a["backdrop"]:
                assert module.inside(
                    a["footprint_xy_mm"], surface["polygon_xy_mm"], 8
                ).all()
            for b in scene["objects"][:i]:
                assert module.separated(
                    a["footprint_xy_mm"], b["footprint_xy_mm"], 4 - 1e-6
                )
        if name == "kitchen":
            assert len(scene["spawn_locations"]) == 2
            assert all(
                o["asset"] not in ("rock", "stump", "moss") for o in scene["objects"]
            )
            assert all(
                o["support"] == "board"
                for o in scene["objects"]
                if o["group"] in ("prepared_food", "food_scraps")
            )
            assert np.max(scene["heightfield_mm"]) == 0
        elif name == "outdoor_waste":
            assert any(o.get("fermentation_proxy") for o in scene["objects"])
        else:
            assert not resources and any(
                o["asset"] == "moss" and o["cluster_anchor"] for o in scene["objects"]
            )
            assert any(s.get("purpose") for s in scene["structures"])
    with pytest.raises(ValueError):
        module.generate(config, name, -1, registry, images)


def test_gltf_subset_preserves_ancestor_transforms(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    module = importlib.import_module("scripts.assets.prepare_template_assets")
    original = {
        "nodes": [
            {"name": "root", "translation": [1, 2, 3], "children": [1, 2]},
            {"name": "keep", "mesh": 1},
            {"name": "drop", "mesh": 0},
        ],
        "meshes": [{"name": "drop"}, {"name": "keep"}],
        "scenes": [{"nodes": [0]}],
    }
    result = module.subset(original, "keep")
    assert len(result["nodes"]) == 2 and result["nodes"][0]["translation"] == [1, 2, 3]
    assert result["nodes"][0]["children"] == [1] and result["nodes"][1]["mesh"] == 0
    assert result["meshes"][0]["name"] == "keep" and len(original["nodes"]) == 3


def test_zip_rejects_parent_escape(monkeypatch, tmp_path):
    import zipfile

    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    module = importlib.import_module("scripts.assets.prepare_template_assets")
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("../outside.txt", "bad")
    with pytest.raises(ValueError):
        module.extract(path, tmp_path / "output")
    assert not (tmp_path / "outside.txt").exists()


def test_many_seeded_layouts_vary_without_relaxing_constraints(setup):
    module, config, registry, images = setup
    for name in config["templates"]:
        signatures = set()
        for seed in range(50):
            scene = module.generate(config, name, seed, registry, images)
            assert {o["id"] for o in scene["objects"] if o["resource"]} == {
                a["resource"] for a in scene["resource_approaches"]
            }
            signatures.add(
                hashlib.sha256(
                    json.dumps(scene["objects"], sort_keys=True).encode()
                ).hexdigest()
            )
        assert len(signatures) == 50


def test_source_color_factor_is_applied_in_linear_space(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    module = importlib.import_module("scripts.assets.prepare_template_assets")
    Image.new("RGB", (2, 2), (128, 128, 128)).save(tmp_path / "base.png")
    gltf = {
        "images": [{"uri": "base.png"}],
        "textures": [{"source": 0}],
        "materials": [
            {
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "baseColorFactor": [0.5, 0.5, 0.5, 1],
                }
            }
        ],
    }
    maps = module.texture_maps(gltf, tmp_path)
    assert Image.open(tmp_path / maps["rgb"]).getpixel((0, 0)) == (92, 92, 92)


def test_burial_lowers_only_vertical_pose(setup):
    module, config, registry, images = setup
    buried = module.generate(config, "outdoor_waste", 0, registry, images)
    unburied_config = copy.deepcopy(config)
    for group in unburied_config["templates"]["outdoor_waste"]["groups"]:
        group.pop("burial_fraction")
    surface = module.generate(unburied_config, "outdoor_waste", 0, registry, images)
    for a, b in zip(buried["objects"], surface["objects"], strict=True):
        assert a["id"] == b["id"]
        assert a["xy_mm"] == b["xy_mm"]
        assert a["quat_wxyz"] == b["quat_wxyz"]
        depth = a["support_verification"]["burial_depth_mm"]
        height = np.ptp(np.array(b["bounds_xyz_mm"])[:, 2])
        assert depth == pytest.approx(height * a["burial_fraction"])
        assert a["body_pos_mm"][2] == pytest.approx(b["body_pos_mm"][2] - depth)
        assert 0 < depth < height
