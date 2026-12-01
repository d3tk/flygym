import importlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest


def test_comparison_keeps_arena_geometry_and_matches_lighting(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    module = importlib.import_module("scripts.assets.prepare_paper_render")
    arena = tmp_path / "arena.xml"
    arena.write_text(
        '<mujoco><asset><texture name="sky" type="skybox"/></asset><worldbody><light name="old1"/><light name="old2"/><geom name="floor" type="plane"/><body name="obstacle"><geom type="cylinder" size="1 2"/></body><body name="odor_source_marker_0"><geom/></body></worldbody></mujoco>'
    )
    ref = tmp_path / "reference"
    ref.mkdir()
    (ref / "scene.xml").write_text(
        '<mujoco><visual><headlight active="0"/></visual><asset><texture name="ambient" type="cube"/></asset><worldbody><light name="sun"/><light name="fill" texture="ambient"/><camera name="overview" pos="800 0 80"/></worldbody></mujoco>'
    )
    (ref / "layout.json").write_text(
        json.dumps(
            dict(
                active_area_mm=[800, 800],
                camera_path=[dict(pos_mm=[800, 0, 80], target_mm=[0, 0, 0])],
                objects=[],
            )
        )
    )
    output = tmp_path / "out"
    module.prepare(arena, ref, output, "paper")
    root = ET.parse(output / "2048/scene.xml").getroot()
    assert [light.get("name") for light in root.findall("./worldbody/light")] == ["sun", "fill"]
    assert (
        root.find('./worldbody/light[@name="fill"]').get("texture")
        == "comparison_ambient"
    )
    assert root.find("./worldbody/geom").get("name") == "floor"
    assert root.find("./worldbody/body").get("name") == "obstacle"
    assert len(root.findall("./worldbody/body")) == 1
    assert root.find("./worldbody/camera").get("pos") == "100.0 0.0 10.0"
    assert json.loads((output / "layout.json").read_text())["camera_path"][0][
        "pos_mm"
    ] == [100, 0, 10]
    with pytest.raises(FileExistsError):
        module.prepare(arena, ref, output, "paper")
