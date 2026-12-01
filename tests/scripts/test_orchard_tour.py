import importlib
from pathlib import Path
import numpy as np


def test_waypoint_steering_wraps_and_bounds_commands(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    tour = importlib.import_module("scripts.assets.tour_orchard")
    np.testing.assert_allclose(tour.steering(np.zeros(2), 0, np.array([10, 0])), [1, 1])
    left = tour.steering(np.zeros(2), 0, np.array([0, 10]))
    assert left[1] > left[0] and np.all(left >= 0.2 - 1e-12) and np.all(left <= 1.8)
    command = tour.steering(np.zeros(2), np.pi - 0.01, np.array([-10, -0.1]))
    assert abs(command[1] - command[0]) < 0.1
