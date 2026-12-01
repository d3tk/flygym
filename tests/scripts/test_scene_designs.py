import importlib
from pathlib import Path

import mujoco
import numpy as np
import pytest


def test_placement_matches_native_render_mesh_frame(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    module = importlib.import_module("scripts.assets.design_scenes")
    import trimesh

    mesh = trimesh.creation.box(extents=[4, 6, 8])
    file = tmp_path / "box.obj"
    mesh.export(file)
    item = {"xy_mm": [30, -20], "scale": 2, "euler_deg": [80, 20, 30]}
    result = module.placement(mesh.vertices, item, 2)
    bounds = np.array(result["bounds_xyz_mm"])
    np.testing.assert_allclose(bounds.mean(axis=0)[:2], item["xy_mm"])
    assert bounds[0, 2] == pytest.approx(2)
    model = mujoco.MjModel.from_xml_string(
        f'''<mujoco><asset><mesh name="mesh" file="{file}" scale="2 2 2"/></asset><worldbody><body pos="{" ".join(map(str, result["body_pos_mm"]))}" quat="{" ".join(map(str, result["quat_wxyz"]))}"><geom type="mesh" mesh="mesh"/></body></worldbody></mujoco>'''
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    world = model.mesh_vert @ data.geom_xmat[0].reshape(3, 3).T + data.geom_xpos[0]
    np.testing.assert_allclose(
        [world.min(axis=0), world.max(axis=0)], bounds, atol=1e-5
    )
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])
    assert module.polygons_overlap(square, square + 0.5)
    assert not module.polygons_overlap(square, square + [2, 0])


def test_camera_only_path_interpolates_and_is_orthonormal(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    module = importlib.import_module("scripts.assets.render_scene_design")
    path = [
        {"time_fraction": 0, "pos_mm": [0, -10, 5], "target_mm": [0, 0, 1]},
        {"time_fraction": 1, "pos_mm": [10, -10, 5], "target_mm": [0, 0, 1]},
    ]
    position, target = module.path_pose(path, 0.5)
    np.testing.assert_allclose(position, [5, -10, 5])
    camera = module.set_pose(mujoco.MjvGLCamera(), position, target)
    assert np.linalg.norm(camera.forward) == pytest.approx(1)
    assert np.linalg.norm(camera.up) == pytest.approx(1)
    assert np.dot(camera.forward, camera.up) == pytest.approx(0, abs=1e-6)
    with pytest.raises(ValueError):
        module.path_pose(path, -0.1)


def test_explicit_terrain_uv_tile_matches_material_scale(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    module = importlib.import_module("scripts.assets.orchard_scene")
    path = tmp_path / "terrain.obj"
    module.terrain_visual_mesh(path, np.zeros((3, 3)), [0.5, 0.5], tile_mm=1000)
    uv = np.array(
        [
            [float(x) for x in line.split()[1:]]
            for line in path.read_text().splitlines()
            if line.startswith("vt ")
        ]
    )
    np.testing.assert_allclose(uv[0], [0.3, 0.3])
    np.testing.assert_allclose(uv[-1], [0.7, 0.7])

    background = tmp_path / "background.obj"
    module.ground_mesh(
        background, [0.5, 0.5], terrain_hole=True, tile_mm=1000, half_extent_mm=30000
    )
    points = np.array(
        [
            [float(x) for x in line.split()[1:]]
            for line in background.read_text().splitlines()
            if line.startswith("v ")
        ]
    )
    assert np.max(np.abs(points[:, :2])) == 30000
    assert np.any(np.all(np.abs(points[:, :2]) == 200, axis=1))
