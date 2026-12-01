"""Texture variants preserve geometry and lighting, including the no-map baseline."""

import importlib
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import pytest


def test_texture_caps_removal_and_normal_renormalization(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    module = importlib.import_module("scripts.assets.benchmark_scene_textures")
    scene = tmp_path / "source"
    scene.mkdir()
    (scene / "mesh.obj").write_text("fixture")
    (scene / "layout.json").write_text("{}")
    (scene / "scene.xml").write_text(
        """<mujoco><asset><mesh name="m" file="mesh.obj"/><texture name="color" type="2d" file="color.png"/><texture name="normal" type="2d" file="normal.png"/><texture name="ambient" type="cube" builtin="flat" width="16" height="16" rgb1=".6 .7 .8"/><material name="mat"><layer role="rgb" texture="color"/><layer role="normal" texture="normal"/></material></asset><worldbody><geom type="mesh" mesh="m" material="mat"/><light type="image" texture="ambient"/></worldbody></mujoco>"""
    )
    Image.new("RGB", (300, 150), (128, 64, 32)).save(scene / "color.png")
    Image.new("RGB", (300, 150), (150, 180, 200)).save(scene / "normal.png")
    output = tmp_path / "variants"
    module.prepare(
        scene,
        {"color": str(scene / "color.png"), "normal": str(scene / "normal.png")},
        output,
    )
    for cap in module.LEVELS:
        root = ET.parse(output / str(cap) / "scene.xml").getroot()
        assert root.find("./asset/mesh").get("file") == str(
            (scene / "mesh.obj").resolve()
        )
        assert ET.tostring(root.find("worldbody")) == ET.tostring(
            ET.parse(scene / "scene.xml").getroot().find("worldbody")
        )
        assert root.find("./asset/texture[@name='ambient']") is not None
        if cap == 0:
            assert len(root.findall("./asset/texture")) == 1
            assert not root.findall("./asset/material/layer")
            rgba = np.fromstring(root.find("./asset/material").get("rgba"), sep=" ")
            assert rgba[0] == pytest.approx(128 / 255)
        else:
            expected = (256, 128) if cap == 256 else (300, 150)
            assert Image.open(output / str(cap) / "color.png").size == expected
            normal = (
                np.asarray(Image.open(output / str(cap) / "normal.png")).astype(float)
                / 127.5
                - 1
            )
            assert np.allclose(np.linalg.norm(normal, axis=-1), 1, atol=0.015)
    with pytest.raises(FileExistsError):
        module.prepare(scene, {}, output)
