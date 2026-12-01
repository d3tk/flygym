"""Checks for the measurement harness, not for physics equivalence."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

spec = importlib.util.spec_from_file_location(
    "compare_migration",
    Path(__file__).resolve().parents[2] / "scripts/compare_migration.py",
)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def test_metrics_detect_shift_nonfinite_and_shapes():
    a = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert comparison.metrics(a, a.copy(), 0, 0)["rmse"] == 0
    shifted = comparison.metrics(a, a + 0.25, 0, 0)
    assert shifted["rmse"] == shifted["max_abs"] == 0.25
    assert shifted["screen_fraction"] == 1
    assert shifted["first_screen_index"] == [0, 0]
    assert comparison.metrics(a, np.full_like(a, np.nan), 0, 0)["nonfinite_count"] == 4
    assert "shape_mismatch" in comparison.metrics(a, a[0], 0, 0)


def test_quaternion_sign_is_not_a_rotation_difference():
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    assert comparison.orientation_error(identity, -identity) == 0
    quarter_turn = np.array([np.sqrt(0.5), 0, 0, np.sqrt(0.5)])
    np.testing.assert_allclose(
        comparison.orientation_error(identity, quarter_turn), np.pi / 2
    )


def test_muscle_controls_have_step_world_actuator_order():
    from flygym.compose import ActuatorType

    sim = SimpleNamespace(
        mj_data=SimpleNamespace(ctrl=np.zeros(3)),
        mj_model=SimpleNamespace(nu=3),
        timestep=0.001,
        _intern_actuatorids_by_type_by_fly={ActuatorType.MUSCLE: {"fly": np.arange(3)}},
    )
    controls = comparison.make_controls(
        sim, SimpleNamespace(name="fly"), "muscle", "cuda", 7
    )
    assert controls.shape == (7, 4, 3)
    assert np.all((controls >= 0.1) & (controls <= 0.2))
    assert not np.array_equal(controls[:, 0], controls[:, 1])


def test_snapshot_allows_worlds_without_contact_sensors(monkeypatch):
    monkeypatch.setattr(comparison, "array", lambda *args: np.empty((1, 0)))

    def getter(*args):
        return np.zeros((1,))

    sim = SimpleNamespace(
        get_joint_angles=getter,
        get_joint_velocities=getter,
        get_body_positions=getter,
        get_body_rotations=getter,
        get_actuator_forces=getter,
        _intern_groundcontactsensorids_by_fly=None,
    )
    values = comparison.snapshot(sim, SimpleNamespace(name="fly"), "cpu")
    assert "joint_angles" in values
    assert "contact_forces" not in values
