import importlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest


def test_matched_courses_hold_ground_fixed_and_intercept_walk(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    module = importlib.import_module("scripts.assets.obstacle_encounters")
    orchard = importlib.import_module("scripts.assets.orchard_scene")
    import trimesh

    source = tmp_path / "source"
    (source / "resources/rock").mkdir(parents=True)
    rock = trimesh.creation.box(extents=[8, 16, 4])
    rock.apply_translation([0, 0, 2])
    rock.export(source / "resources/rock/rock_visual.obj")
    layout = {
        "seed": 0,
        "objects": [{"kind": "apple", "id": "orchard_apple_0"}],
        "terrain": {"frozen_heights_mm": np.ones((401, 401)).tolist()},
        "geometry": {"rock": {"dimensions_mm": [8, 16, 4]}},
        "spawn_mm": [-165, -140, 1.8],
    }
    (source / "layout.json").write_text(json.dumps(layout))
    (
        source / "environment.xml"
    ).write_text("""<mujoco><asset><material name="orchard_rock"/><material name="orchard_bark"/></asset><worldbody>
    <geom name="ground" type="plane" pos="0 0 1" size="200 200 1"/>
    <body name="orchard_rock_0"/><body name="orchard_twig_0"/><body name="orchard_apple_0"/>
    </worldbody></mujoco>""")
    output = tmp_path / "courses"
    module.prepare(source, output)
    for name, (kind, height) in module.CASES.items():
        scene = output / name
        info = json.loads((scene / "layout.json").read_text())
        np.testing.assert_array_equal(orchard.terrain_grid(info), np.ones((401, 401)))
        root = ET.parse(scene / "environment.xml").getroot()
        names = [b.get("name") for b in root.findall("./worldbody/body")]
        assert "orchard_rock_0" not in names and "orchard_twig_0" not in names
        assert "orchard_apple_0" in names
        assert info["encounter"]["xy_mm"][1] == layout["spawn_mm"][1]
        assert info["encounter"]["xy_mm"][0] - layout["spawn_mm"][0] == 15
        model = mujoco.MjModel.from_xml_path(str(scene / "environment.xml"))
        obstacle = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, "encounter_obstacle_collision"
        )
        if obstacle >= 0:
            model.geom_rgba[obstacle, 3] = (
                1  # Rays ignore fully transparent collision proxies.
            )
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        distance = mujoco.mj_ray(
            model,
            data,
            np.array([-150.0, -140.0, 10.0]),
            np.array([0.0, 0.0, -1.0]),
            None,
            1,
            -1,
            np.array([-1], dtype=np.int32),
        )
        assert 10 - distance == pytest.approx(1 + height, abs=1e-6)
    with pytest.raises(FileExistsError):
        module.prepare(source, output)


def test_track_intercept_places_obstacle_on_actual_approach(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    module = importlib.import_module("scripts.assets.place_encounters_on_track")
    trace = np.zeros(100, dtype=[("x_mm", float), ("y_mm", float)])
    trace["x_mm"] = np.linspace(-165, -135, 100)
    trace["y_mm"] = -140 + 0.5 * (trace["x_mm"] + 165)
    xy, yaw = module.track_intercept(trace, -150)
    np.testing.assert_allclose(xy, [-150, -132.5])
    assert yaw == pytest.approx(np.arctan(0.5))
    with pytest.raises(ValueError):
        module.track_intercept(trace, -100)
