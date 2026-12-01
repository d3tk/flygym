"""CPU checks for the standalone asset and collision setup; rendering needs a GPU."""

import importlib.util
from pathlib import Path

import mujoco
import numpy as np

spec = importlib.util.spec_from_file_location(
    "filament_poc", Path(__file__).parents[2] / "scripts/filament_poc.py"
)
poc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(poc)


def test_generated_asset_scale_and_separate_collision(tmp_path):
    path = poc.make_assets(tmp_path)
    model = mujoco.MjModel.from_xml_path(str(path))
    assert model.nmesh == 1 and model.ntex == 1
    extent = np.ptp(model.mesh_vert, axis=0)
    assert np.all((extent > 0.05) & (extent < 0.065))
    assert model.geom("visual").contype == 0
    assert model.geom("collision").contype != 0
    assert model.body_mass[1] == 0.08
    data = mujoco.MjData(model)
    contact_steps = 0
    for _ in range(1500):
        mujoco.mj_step(model, data)
        contact_steps += data.ncon > 0
    assert contact_steps > 0
    assert 0.025 < data.qpos[2] < 0.032
    assert np.isfinite(data.qpos).all()


def test_comparison_preserves_pixels_and_adds_labels():
    left = np.full((480, 640, 3), [255, 0, 0], dtype=np.uint8)
    right = np.full((480, 640, 3), [0, 255, 0], dtype=np.uint8)
    paired = poc.comparison_frame(left, right)
    assert paired.shape == (508, 1280, 3)
    np.testing.assert_array_equal(paired[28:, :640], left)
    np.testing.assert_array_equal(paired[28:, 640:], right)
    assert np.any(paired[:28])
