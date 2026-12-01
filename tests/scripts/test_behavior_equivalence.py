"""Estimate and pairing checks for the behavioral comparison. No physics is run."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "behavior_equivalence",
    Path(__file__).resolve().parents[2] / "scripts/behavior_equivalence.py",
)
behavior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(behavior)


def _walk(terrain, seed, forward, fell=False):
    return {
        "ok": True,
        "fell": fell,
        "error": "",
        "terrain": terrain,
        "controller_seed": seed,
        "yaw_deg": 0.0,
        "y_mm": 0.0,
        "terrain_seed": 0,
        "height_low": 0.35 if terrain != "flat" else None,
        "height_high": 0.35 if terrain != "flat" else None,
        "spawn_z_mm": 0.8,
        "run_time_s": 2.0,
        "measured_steps": 0 if fell else 20000,
        "timestep_s": 0.0001,
        "forward_distance_mm": forward,
        "path_length_mm": forward,
        "net_yaw_rad": 0.0,
        "mean_abs_yaw_rate_rad_s": 0.0,
        "mean_thorax_z_mm": 0.6,
        "min_thorax_z_mm": 0.5,
        "duty_factor": 0.7,
        "slip_speed_mm_s": 1.0,
        "stumbling_fraction": 0.05,
        "proximal_contact_fraction": 0.0,
        "nonfinite": False,
    }


def test_paired_interval_contains_a_known_shift():
    interval = behavior.paired_ci(np.array([1.0, 1.0, 1.0, 1.0]))
    assert interval["n"] == 4
    assert interval["mean"] == interval["low"] == interval["high"] == 1
    assert behavior.paired_ci(np.array([1.0]))["low"] is None


def test_binary_zero_events_do_not_imply_zero_uncertainty():
    interval = behavior.rate_difference([False] * 12, [False] * 12)
    assert interval["mean"] == 0
    assert interval["low"] < 0 < interval["high"]
    assert interval["old_only"] == interval["new_only"] == 0


def test_primary_outcomes_include_fallen_trials_without_verdicts():
    old = [_walk("flat", seed, 10.0) for seed in range(4)]
    new = [_walk("flat", seed, 10.2) for seed in range(4)]
    new[3] = _walk("flat", 3, 0.1, fell=True)
    new[3]["measured_steps"] = 1000
    summary = behavior.summarize_pairs(old, new)
    flat = summary["terrains"][0]
    assert flat["events"]["fall_rule"]["mean"] == 0.25
    assert flat["all_trials"]["forward_distance_mm"]["n"] == 4
    assert flat["all_trials"]["forward_distance_mm"]["mean"] < -2
    assert flat["both_completed"]["forward_distance_mm"]["n"] == 3
    assert abs(flat["both_completed"]["forward_distance_mm"]["mean"] - 0.2) < 1e-9
    assert not any(
        word in str(summary)
        for word in ["preserved", "changed", "inconclusive", "delta"]
    )


def test_pairing_rejects_duplicates_and_different_durations():
    import pytest

    row = _walk("flat", 0, 10)
    with pytest.raises(ValueError, match="Duplicate"):
        behavior.summarize_pairs([row, row], [row, row])
    new = {**row, "run_time_s": 3.0}
    with pytest.raises(ValueError, match="durations"):
        behavior.summarize_pairs([row], [new])


def test_trial_grid_pairs_flat_and_canonical_mixed_and_keeps_random_seeds():
    trials = behavior.trial_grid()
    keys = [behavior.trial_key(trial) for trial in trials]
    assert len(keys) == len(set(keys)) == 32
    assert sum(trial["terrain"] == "flat" for trial in trials) == 12
    assert sum(trial["terrain"] == "mixed" for trial in trials) == 12
    random = [trial for trial in trials if trial["terrain"] == "mixed_random"]
    assert [trial["terrain_seed"] for trial in random] == list(range(8))
    assert {trial["height_low"] for trial in random} == {0.15}


def test_rate_interval_uses_discordance_not_shared_events():
    zero = behavior.rate_difference([False] * 12, [False] * 12)
    shared = behavior.rate_difference(
        [False] * 6 + [True] * 6, [False] * 6 + [True] * 6
    )
    assert (zero["low"], zero["high"]) == (shared["low"], shared["high"])


def test_crashes_are_counted_separately_from_fall_rules():
    row = _walk("flat", 0, 10.0)
    crashed = {**row, "ok": False, "error": "failure", "fell": True}
    crashed.pop("timestep_s")
    cohort = behavior.summarize_pairs([row], [crashed])["terrains"][0]
    assert cohort["events"]["crash"]["new_count"] == 1
    assert cohort["events"]["fall_rule"]["n"] == 0
    assert cohort["all_trials"]["forward_distance_mm"]["n"] == 0
    broken = {**row, "path_length_mm": float("nan")}
    assert behavior._metric(broken, "walking_speed_mm_s") is None
