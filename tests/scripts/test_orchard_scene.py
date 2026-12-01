"""Constraint, determinism, odor-proxy and procedural-mesh checks for the orchard."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def orchard(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    return importlib.import_module("scripts.assets.orchard_scene")


@pytest.fixture
def geometry():
    return {
        "apple": {"radius_mm": 51, "dimensions_mm": [100, 98, 88]},
        "rock": {"radius_mm": 9, "dimensions_mm": [8, 15, 4]},
    }


def test_seeded_layout_constraints_and_variation(orchard, geometry):
    assert orchard.generate_layout(0, geometry) == orchard.generate_layout(0, geometry)
    assert orchard.generate_layout(0, geometry) != orchard.generate_layout(1, geometry)
    for seed in range(100):
        layout = orchard.generate_layout(seed, geometry)
        orchard.validate_layout(layout)
        assert 1 <= len(layout["food_regions"]) <= 3
        assert all(
            o["height_mm"] <= 0.5 for o in layout["objects"] if o["kind"] == "mound"
        )


def test_odor_proxy_has_separate_fruit_channels(orchard, geometry):
    layout = orchard.generate_layout(0, geometry)
    positions = np.array([r["odor_position_mm"] for r in layout["food_regions"]])
    values = orchard.odor_at(positions, layout)
    np.testing.assert_allclose(
        np.diag(values), [r["strength"] for r in layout["food_regions"]]
    )
    assert np.all(orchard.odor_at([10000, 10000, 10000], layout) < 1e-6)
    with pytest.raises(ValueError):
        orchard.odor_at([np.nan, 0, 0], layout)


def test_clear_lane_guard_rejects_intrusion(orchard, geometry):
    layout = orchard.generate_layout(0, geometry)
    layout["objects"][0]["xy_mm"] = [0, -140]
    with pytest.raises(AssertionError):
        orchard.validate_layout(layout)


def test_twig_surface_is_outward_and_preserves_units(orchard, tmp_path):
    import trimesh

    path = tmp_path / "twig.obj"
    orchard.twig_mesh(path, 40, 0.6)
    mesh = trimesh.load(path, force="mesh", process=True)
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    np.testing.assert_allclose(np.ptp(mesh.vertices, axis=0), [40, 1.2, 1.2])


def test_camera_accepts_integer_coordinates(orchard):
    import xml.etree.ElementTree as ET

    root = ET.Element("worldbody")
    orchard.camera(root, "camera", [360, -580, 450], [0, 10, 15], 40)
    axes = np.array(
        [float(v) for v in root.find("camera").get("xyaxes").split()]
    ).reshape(2, 3)
    np.testing.assert_allclose(np.linalg.norm(axes, axis=1), 1)
    assert abs(np.dot(*axes)) < 1e-12


def test_viewer_copy_changes_only_display_configuration(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    import xml.etree.ElementTree as ET

    validator = importlib.import_module("scripts.assets.validate_orchard")
    original = '<mujoco><option timestep=".0001" gravity="0 0 -9810"/><statistic extent="1"/><worldbody><geom size="1"/></worldbody></mujoco>'
    (tmp_path / "scene.xml").write_text(original)
    viewer = validator.make_viewer_scene(tmp_path)
    assert (tmp_path / "scene.xml").read_text() == original
    root = ET.parse(viewer).getroot()
    assert root.find("option").attrib == ET.fromstring(original).find("option").attrib
    assert root.find("statistic").get("extent") == "500"
    with pytest.raises(FileExistsError):
        validator.make_viewer_scene(tmp_path)


def test_terrain_is_seeded_collidable_and_reduces_clutter(orchard, geometry):
    import mujoco
    import xml.etree.ElementTree as ET

    layout = orchard.add_terrain(orchard.generate_layout(0, geometry))
    heights = orchard.terrain_grid(layout)
    np.testing.assert_array_equal(heights, orchard.terrain_grid(layout))
    assert heights.min() == 0 and 3 < heights.max() < 8
    assert orchard.terrain_height(layout, orchard.SPAWN[:2]) == 0
    assert sum(x["kind"] == "rock" for x in layout["objects"]) == 3
    assert sum(x["kind"] == "twig" for x in layout["objects"]) == 2
    assert not any(x["kind"] == "mound" for x in layout["objects"])
    root = ET.Element("mujoco")
    assets = ET.SubElement(root, "asset")
    ET.SubElement(
        assets,
        "hfield",
        name="terrain",
        nrow="401",
        ncol="401",
        size=f"200 200 {heights.max()} 1",
        elevation=" ".join(map(str, (np.flipud(heights) / heights.max()).ravel())),
    )
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", type="hfield", hfield="terrain")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for xy in [[0, 0], [-165, -140], [31, 61], [-90, 70], [31.3, 61.8]]:
        distance = mujoco.mj_ray(
            model,
            data,
            np.array([*xy, 20.0]),
            np.array([0.0, 0.0, -1.0]),
            None,
            1,
            -1,
            np.array([-1], dtype=np.int32),
        )
        assert distance >= 0
        assert 20 - distance == pytest.approx(
            orchard.terrain_height(layout, xy), abs=1e-5
        )


def test_terrain_background_has_no_surface_under_divot(orchard, tmp_path):
    import trimesh

    path = tmp_path / "background.obj"
    orchard.ground_mesh(path, [0, 0], terrain_hole=True)
    mesh = trimesh.load(path, force="mesh", process=False)
    assert mesh.is_watertight and mesh.is_winding_consistent and mesh.volume > 0
    top = mesh.triangles[np.all(mesh.triangles[:, :, 2] == 0, axis=1)]
    assert len(top) == 8
    centers = top.mean(axis=1)
    assert np.all(np.max(np.abs(centers[:, :2]), axis=1) >= 200)
    area = (
        np.linalg.norm(
            np.cross(top[:, 1] - top[:, 0], top[:, 2] - top[:, 0]), axis=1
        ).sum()
        / 2
    )
    assert area == pytest.approx(6000**2 - 400**2)


def test_displacement_uv_registration_and_scale(orchard, geometry, tmp_path):
    from PIL import Image

    # Image rows run downwards; mesh texture v runs upwards.
    pixels = np.array([[0, 16384], [32768, 65535]], dtype=np.uint16)
    path = tmp_path / "height.png"
    Image.fromarray(pixels).save(path)
    layout = orchard.add_terrain(orchard.generate_layout(0, geometry))
    layout["ground_uv_offset"] = [0.25, 0.25]
    orchard.displacement_terrain(layout, path, 3)
    h = np.array(layout["terrain"]["source_heights_mm"])
    assert h[200, 200] == pytest.approx(3 * 32768 / 65535)
    assert h.min() >= 0 and h.max() <= 3
    assert layout["terrain"]["source_sha256"]
    with pytest.raises(ValueError):
        orchard.displacement_terrain(layout, path, float("nan"))


def test_visual_heightfield_triangles_match_collision(orchard, tmp_path):
    import mujoco

    y, x = np.mgrid[:5, :5]
    heights = ((x + y + 1) ** 2).astype(float) - 1
    path = tmp_path / "surface.obj"
    orchard.terrain_visual_mesh(path, heights, [0.2, 0.3])
    model = mujoco.MjModel.from_xml_string(f'''<mujoco><asset>
    <hfield name="h" nrow="5" ncol="5" size="200 200 {heights.max()} 1"
    elevation="{" ".join(map(str, (np.flipud(heights) / heights.max()).ravel()))}"/>
    <mesh name="m" file="{path}"/></asset><worldbody>
    <geom type="hfield" hfield="h" group="0"/>
    <geom type="mesh" mesh="m" group="1"/></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for xy in [[-170, -145], [-13, 17], [23, 81], [100, -54]]:
        distances = []
        for group in [0, 1]:
            mask = np.zeros(6, dtype=np.uint8)
            mask[group] = 1
            distances.append(
                mujoco.mj_ray(
                    model,
                    data,
                    np.array([*xy, 100.0]),
                    np.array([0.0, 0.0, -1.0]),
                    mask,
                    1,
                    -1,
                    np.array([-1], dtype=np.int32),
                )
            )
        assert distances[0] > 0
        assert distances[0] == pytest.approx(distances[1], abs=1e-5)
