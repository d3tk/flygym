"""Closed-loop walking measurements across the MuJoCo migration.

Run the existing tutorial controller in each pinned environment, then summarize
paired trials. Reports contain estimates and confidence intervals only, with no
acceptance margins or verdict. Falls and early stopping remain in the primary
outcomes; completed-pair summaries are provided separately.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback

import numpy as np

RUN_TIME_S = 2.0
WARMUP_S = 0.05
CONTACT_FORCE = 1.0
FALL_HEIGHT_MM = 0.25
FALL_TILT_RAD = 1.2
SAMPLE_EVERY = 20
CONFIDENCE = 0.95

PRIMARY_TERRAINS = ("flat", "mixed", "mixed_random")
METRIC_LABELS = {
    "forward_distance_mm": "Stopped forward distance (mm)",
    "path_length_mm": "Stopped path length (mm)",
    "net_yaw_rad": "Net heading change (rad)",
    "mean_abs_yaw_rate_rad_s": "Mean absolute yaw rate (rad/s)",
    "mean_thorax_z_mm": "Mean world-frame thorax z (mm)",
    "min_thorax_z_mm": "Minimum world-frame thorax z (mm)",
    "duty_factor": "Mean foot duty factor",
    "slip_speed_mm_s": "Distal-foot speed during detected leg contact (mm/s), proxy",
    "stumbling_fraction": "Stumbling-step fraction",
}
METRIC_LABELS.update(
    {
        "forward_speed_mm_s": "Forward speed over observed time (mm/s)",
        "walking_speed_mm_s": "Path speed over observed time (mm/s)",
        "net_yaw_rate_rad_s": "Signed yaw rate over observed time (rad/s)",
        "observed_seconds": "Time before fall-rule stop or horizon (s)",
    }
)
EVENT_LABELS = {
    "fall_rule": "Fall-rule trigger",
    "crash": "Execution/numerical failure",
    "reached_x2": "Reached first post-gap flat (sampled x >= 2 mm)",
    "reached_x11": "Reached next post-obstacle flat (sampled x >= 11 mm)",
}


def trial_grid() -> list[dict]:
    """Fixed trial list. Both stacks consume this list unchanged."""
    yaw_deg = np.array(
        [-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0, -10.0, -5.0, 0.0, 5.0, 10.0]
    )
    y_mm = np.array([0.0, 0.5, -0.5, 0.8, -0.8, 0.3, -0.3, 0.6, -0.6, 0.2, -0.2, 0.0])
    trials = []
    for index in range(12):
        pose = {
            "controller_seed": index,
            "yaw_deg": float(yaw_deg[index]),
            "y_mm": float(y_mm[index]),
        }
        trials.append(
            {
                **pose,
                "terrain": "flat",
                "terrain_seed": 0,
                "height_low": None,
                "height_high": None,
                "spawn_z_mm": 0.8,
            }
        )
        trials.append(
            {
                **pose,
                "terrain": "mixed",
                "terrain_seed": 0,
                "height_low": 0.35,
                "height_high": 0.35,
                "spawn_z_mm": 1.2,
            }
        )
    for seed in range(8):
        trials.append(
            {
                "terrain": "mixed_random",
                "controller_seed": seed,
                "yaw_deg": 0.0,
                "y_mm": 0.0,
                "terrain_seed": seed,
                "height_low": 0.15,
                "height_high": 0.50,
                "spawn_z_mm": 1.2,
            }
        )
    return trials


def trial_key(trial: dict) -> tuple:
    return (
        trial["terrain"],
        int(trial["controller_seed"]),
        round(float(trial["yaw_deg"]), 6),
        round(float(trial["y_mm"]), 6),
        float(trial["spawn_z_mm"]),
        int(trial["terrain_seed"]),
        trial["height_low"],
        trial["height_high"],
    )


def paired_ci(diff: np.ndarray, confidence: float = CONFIDENCE) -> dict:
    """Fixed-seed percentile bootstrap interval on mean paired differences."""
    values = np.asarray(diff, dtype=float)
    values = values[np.isfinite(values)]
    n = int(values.size)
    mean = float(values.mean()) if n else None
    result = {"n": n, "mean": mean, "low": None, "high": None}
    if n >= 2:
        rng = np.random.default_rng(0)
        draws = values[rng.integers(n, size=(10000, n))].mean(axis=1)
        result["low"], result["high"] = map(
            float, np.quantile(draws, [(1 - confidence) / 2, (1 + confidence) / 2])
        )
    return result


def rate_difference(old, new, confidence=CONFIDENCE):
    """Conservative exact bounds from discordant pairs, including zero events."""
    from scipy.stats import binomtest

    a, b = np.asarray(old, dtype=bool), np.asarray(new, dtype=bool)
    assert a.shape == b.shape
    n = len(a)
    if not n:
        return {
            "n": 0,
            "old_count": 0,
            "new_count": 0,
            "mean": None,
            "low": None,
            "high": None,
        }
    # Each discordant-event bound has alpha/2 error probability; their difference has
    # the requested coverage by the union bound, without assuming independence.
    level = 1 - (1 - confidence) / 2
    old_ci = binomtest(int((a & ~b).sum()), n).proportion_ci(
        confidence_level=level, method="exact"
    )
    new_ci = binomtest(int((b & ~a).sum()), n).proportion_ci(
        confidence_level=level, method="exact"
    )
    return {
        "n": n,
        "old_count": int(a.sum()),
        "new_count": int(b.sum()),
        "old_rate": float(a.mean()),
        "new_rate": float(b.mean()),
        "old_only": int((a & ~b).sum()),
        "new_only": int((b & ~a).sum()),
        "mean": float((b.astype(float) - a).mean()),
        "low": float(new_ci.low - old_ci.high),
        "high": float(new_ci.high - old_ci.low),
    }


def _chunk(items: list, size: int) -> list[list]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def _model_key(trial: dict) -> tuple:
    return (
        trial["terrain"],
        int(trial["terrain_seed"]),
        trial["height_low"],
        trial["height_high"],
        float(trial["spawn_z_mm"]),
    )


def _segment_groups(fly) -> dict:
    legs = ("lf", "lm", "lh", "rf", "rm", "rh")
    foot_links = {"tibia", "tarsus1", "tarsus2", "tarsus3", "tarsus4", "tarsus5"}
    feet = {leg: [] for leg in legs}
    tarsus5_index = {}
    proximal = []
    order = list(fly.get_bodysegs_order())
    for index, segment in enumerate(order):
        if segment.pos in feet and segment.link in foot_links:
            feet[segment.pos].append(segment)
        else:
            proximal.append(segment)
        if segment.pos in feet and segment.link == "tarsus5":
            tarsus5_index[segment.pos] = index
    missing = [leg for leg in legs if leg not in tarsus5_index or not feet[leg]]
    if missing:
        raise RuntimeError(f"Missing foot segments for {missing}")
    thorax = type(fly).BODY_SEGMENT_CLASS("c_thorax")
    return {
        "feet": feet,
        "leg_order": legs,
        "tarsus5_index": tarsus5_index,
        "proximal": proximal,
        "thorax_index": order.index(thorax),
    }


def _build(trial: dict):
    import mujoco as mj
    from flygym import Simulation
    from flygym.compose import FlatGroundWorld, MixedTerrainWorld
    from flygym.utils.math import Rotation3D
    from flygym_demo.complex_terrain import (
        HybridController,
        PreprogrammedSteps,
        make_locomotion_fly,
    )

    fly = make_locomotion_fly(name="walker", add_adhesion=True, colorize=False)
    if trial["terrain"] == "flat":
        world = FlatGroundWorld()
    else:
        kwargs = {"rand_seed": int(trial["terrain_seed"])}
        if trial["height_low"] is not None:
            kwargs["height_range"] = (
                float(trial["height_low"]),
                float(trial["height_high"]),
            )
        world = MixedTerrainWorld(**kwargs)
    # The string is resolved against this fly's own contact-body enum.
    # This is the tutorial locomotion configuration, not the broader default.
    world.add_fly(
        fly,
        [0.0, 0.0, float(trial["spawn_z_mm"])],
        Rotation3D("quat", [1, 0, 0, 0]),
        bodysegs_with_ground_contact="tibia_tarsus_only",
        add_ground_contact_sensors=False,
    )
    sim = Simulation(world)
    groups = _segment_groups(fly)
    controller = HybridController(
        timestep=sim.timestep,
        preprogrammed_steps=PreprogrammedSteps(),
        output_dof_order=fly.get_actuated_jointdofs_order("position"),
    )
    free = np.flatnonzero(sim.mj_model.jnt_type == mj.mjtJoint.mjJNT_FREE)
    if len(free) != 1:
        raise RuntimeError(f"Expected one free joint, found {len(free)}")
    return sim, fly, groups, controller, int(sim.mj_model.jnt_qposadr[free[0]])


def _set_pose(sim, qpos_address: int, y_mm: float, yaw_rad: float) -> None:
    sim.mj_data.qpos[qpos_address + 1] = y_mm
    half = 0.5 * yaw_rad
    sim.mj_data.qpos[qpos_address + 3 : qpos_address + 7] = (
        np.cos(half),
        0.0,
        0.0,
        np.sin(half),
    )
    sim.mj_data.qvel[:] = 0.0
    sim.forward()


def _orientation(sim, fly_name: str, thorax_index: int) -> tuple[float, float, float]:
    body_id = sim._internal_bodyids_by_fly[fly_name][thorax_index]
    rotation = np.asarray(sim.mj_data.xmat[body_id], dtype=float).reshape(3, 3)
    yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
    pitch = float(np.arctan2(-rotation[2, 0], np.hypot(rotation[0, 0], rotation[1, 0])))
    roll = float(np.arctan2(rotation[2, 1], rotation[2, 2]))
    return yaw, pitch, roll


def _yaw_delta(current: float, previous: float) -> float:
    return float(np.arctan2(np.sin(current - previous), np.cos(current - previous)))


def _empty_result(trial: dict, run_time_s: float, error: str) -> dict:
    return {
        "ok": False,
        "error": error,
        "terrain": trial["terrain"],
        "controller_seed": int(trial["controller_seed"]),
        "yaw_deg": float(trial["yaw_deg"]),
        "y_mm": float(trial["y_mm"]),
        "terrain_seed": int(trial["terrain_seed"]),
        "height_low": trial["height_low"],
        "height_high": trial["height_high"],
        "spawn_z_mm": float(trial["spawn_z_mm"]),
        "run_time_s": run_time_s,
        "measured_steps": 0,
        "fell": True,
        "fall_reason": "error",
        "nonfinite": False,
        "forward_distance_mm": None,
        "path_length_mm": None,
        "net_yaw_rad": None,
        "mean_abs_yaw_rate_rad_s": None,
        "mean_thorax_z_mm": None,
        "min_thorax_z_mm": None,
        "duty_factor": None,
        "slip_speed_mm_s": None,
        "stumbling_fraction": None,
        "proximal_contact_fraction": None,
        "samples": [],
    }


def simulate_built(
    sim, fly, groups, controller, qpos_address: int, trial: dict, run_time_s: float
) -> dict:
    from flygym_demo.complex_terrain import (
        HybridControllerObservation,
        LocomotionAction,
        apply_locomotion_action,
    )

    started = time.perf_counter()
    sim.reset()
    _set_pose(
        sim,
        qpos_address,
        float(trial["y_mm"]),
        np.deg2rad(float(trial["yaw_deg"])),
    )
    controller.reset(seed=int(trial["controller_seed"]))
    apply_locomotion_action(
        sim,
        fly.name,
        LocomotionAction(
            joint_angles=controller.preprogrammed_steps.default_pose_by_dof_order(
                controller.output_dof_order
            ),
            adhesion_onoff=np.ones(6, dtype=bool),
        ),
    )
    sim.warmup(WARMUP_S)

    dt = float(sim.timestep)
    n_steps = int(round(run_time_s / dt))
    leg_order = groups["leg_order"]
    queried = [segment for leg in leg_order for segment in groups["feet"][leg]]
    foot_counts = [len(groups["feet"][leg]) for leg in leg_order]
    foot_total = sum(foot_counts)
    queried.extend(groups["proximal"])

    positions = np.asarray(sim.get_body_positions(fly.name), dtype=float)
    yaw, pitch, roll = _orientation(sim, fly.name, groups["thorax_index"])
    origin = positions[groups["thorax_index"]].copy()
    heading = np.array([np.cos(yaw), np.sin(yaw)], dtype=float)
    previous_xy = origin[:2].copy()
    previous_yaw = yaw
    previous_tarsus = {
        leg: positions[groups["tarsus5_index"][leg], :2].copy() for leg in leg_order
    }

    forward = 0.0
    path = 0.0
    yaw_change = 0.0
    abs_yaw_rate_sum = 0.0
    height_sum = 0.0
    min_height = float(origin[2])
    duty_steps = np.zeros(6, dtype=float)
    slip_sum = np.zeros(6, dtype=float)
    slip_count = np.zeros(6, dtype=float)
    stumble_steps = 0.0
    correction_sum = 0.0
    proximal_steps = 0.0
    fell = (
        min_height < FALL_HEIGHT_MM
        or abs(pitch) > FALL_TILT_RAD
        or abs(roll) > FALL_TILT_RAD
    )
    fall_reason = "warmup" if fell else ""
    nonfinite = not np.isfinite(positions).all()
    if nonfinite:
        fall_reason = "nonfinite"
        fell = True
    completed = 0
    samples = [(float(origin[0]), float(origin[1]), min_height, yaw)]

    for step in range(n_steps):
        if fell or nonfinite:
            break
        observation = HybridControllerObservation.from_sim(sim, fly.name)
        action = controller.step(observation)
        apply_locomotion_action(sim, fly.name, action)
        sim.step()
        positions = np.asarray(sim.get_body_positions(fly.name), dtype=float)
        if not np.isfinite(positions).all():
            nonfinite = True
            fell = True
            fall_reason = "nonfinite"
            break
        thorax = positions[groups["thorax_index"]]
        yaw, pitch, roll = _orientation(sim, fly.name, groups["thorax_index"])
        delta_xy = thorax[:2] - previous_xy
        path += float(np.linalg.norm(delta_xy))
        forward += float(np.dot(delta_xy, heading))
        delta_yaw = _yaw_delta(yaw, previous_yaw)
        yaw_change += delta_yaw
        abs_yaw_rate_sum += abs(delta_yaw) / dt
        height = float(thorax[2])
        height_sum += height
        min_height = min(min_height, height)
        if height < FALL_HEIGHT_MM and not fall_reason:
            fell = True
            fall_reason = "height"
        if (
            abs(pitch) > FALL_TILT_RAD or abs(roll) > FALL_TILT_RAD
        ) and not fall_reason:
            fell = True
            fall_reason = "tilt"

        forces = np.asarray(
            sim.get_bodysegment_contact_forces(fly.name, queried, ground_only=True),
            dtype=float,
        )
        norms = np.linalg.norm(forces, axis=1)
        cursor = 0
        for leg_index, count in enumerate(foot_counts):
            in_contact = bool(np.any(norms[cursor : cursor + count] > CONTACT_FORCE))
            cursor += count
            if not in_contact:
                continue
            duty_steps[leg_index] += 1.0
            leg = leg_order[leg_index]
            displacement = (
                positions[groups["tarsus5_index"][leg], :2] - previous_tarsus[leg]
            )
            slip_sum[leg_index] += float(np.linalg.norm(displacement) / dt)
            slip_count[leg_index] += 1.0
        if np.any(norms[foot_total:] > CONTACT_FORCE):
            proximal_steps += 1.0
        info = controller.last_info
        if np.asarray(info["stumbling_mask"]).any():
            stumble_steps += 1.0
        correction_sum += float(
            np.mean(np.asarray(info["net_corrections"], dtype=float))
        )
        for leg in leg_order:
            previous_tarsus[leg] = positions[groups["tarsus5_index"][leg], :2].copy()
        previous_xy = thorax[:2].copy()
        previous_yaw = yaw
        completed = step + 1
        if step % SAMPLE_EVERY == 0:
            samples.append((float(thorax[0]), float(thorax[1]), height, yaw))
        if fell:
            break

    steps = completed
    duty = duty_steps / steps if steps else np.zeros(6)
    return {
        "ok": not nonfinite,
        "error": "",
        "terrain": trial["terrain"],
        "controller_seed": int(trial["controller_seed"]),
        "yaw_deg": float(trial["yaw_deg"]),
        "y_mm": float(trial["y_mm"]),
        "terrain_seed": int(trial["terrain_seed"]),
        "height_low": trial["height_low"],
        "height_high": trial["height_high"],
        "spawn_z_mm": float(trial["spawn_z_mm"]),
        "run_time_s": run_time_s,
        "measured_steps": steps,
        "timestep_s": dt,
        "forward_distance_mm": forward,
        "path_length_mm": path,
        "net_yaw_rad": yaw_change,
        "mean_abs_yaw_rate_rad_s": abs_yaw_rate_sum / steps if steps else None,
        "mean_thorax_z_mm": height_sum / steps if steps else None,
        "min_thorax_z_mm": min_height,
        "fell": bool(fell or nonfinite),
        "fall_reason": fall_reason,
        "duty_factor": float(duty.mean()) if steps else None,
        "duty_factor_by_leg": duty.tolist(),
        "slip_speed_mm_s": float(np.divide(slip_sum.sum(), slip_count.sum()))
        if slip_count.sum()
        else 0.0,
        "stumbling_fraction": stumble_steps / steps if steps else None,
        "mean_net_correction": correction_sum / steps if steps else None,
        "proximal_contact_fraction": proximal_steps / steps if steps else None,
        "nonfinite": bool(nonfinite),
        "wall_s": time.perf_counter() - started,
        "samples": samples,
    }


def run_trial_group(payload: dict) -> list[dict]:
    """Build each distinct world once, then walk every trial that uses it."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    results = []
    built = None
    built_key = None
    for trial in payload["trials"]:
        try:
            key = _model_key(trial)
            if key != built_key:
                built = _build(trial)
                built_key = key
            sim, fly, groups, controller, address = built
            results.append(
                simulate_built(
                    sim, fly, groups, controller, address, trial, payload["run_time_s"]
                )
            )
        except Exception:
            results.append(
                _empty_result(trial, payload["run_time_s"], traceback.format_exc())
            )
    return results


def _environment_record() -> dict:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    versions = {}
    for name in ("mujoco", "mujoco-warp", "warp-lang", "numpy", "scipy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "commit": commit,
        "versions": versions,
        "python": platform.python_version(),
        "host": platform.node(),
        "confidence": CONFIDENCE,
        "run_time_s": RUN_TIME_S,
        "contact_force": CONTACT_FORCE,
        "fall_height_mm": FALL_HEIGHT_MM,
        "fall_tilt_rad": FALL_TILT_RAD,
        "contact_configuration": "tibia_tarsus_only",
    }


def run_all(args) -> None:
    trials = trial_grid()
    if args.terrains:
        selected = set(args.terrains.split(","))
        trials = [trial for trial in trials if trial["terrain"] in selected]
    if args.limit is not None:
        trials = trials[: args.limit]
    groups = _chunk(trials, args.chunk_size)
    payload = [{"trials": group, "run_time_s": args.seconds} for group in groups]
    workers = min(args.workers, len(payload))
    print(
        f"trials={len(trials)} groups={len(groups)} workers={workers} seconds={args.seconds}",
        flush=True,
    )
    if workers == 1:
        nested = [run_trial_group(item) for item in payload]
    else:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            nested = list(pool.map(run_trial_group, payload))
    results = [record for group in nested for record in group]
    args.output.mkdir(parents=True, exist_ok=True)
    document = {"environment": _environment_record(), "results": results}
    args.output.joinpath("results.json").write_text(json.dumps(document))
    failed = [record for record in results if not record["ok"]]
    print(
        f"wrote {args.output / 'results.json'} trials={len(results)} failed={len(failed)}",
        flush=True,
    )
    for record in results:
        print(
            f"{record['terrain']} seed={record['controller_seed']} "
            f"forward={record['forward_distance_mm']} fell={record['fell']} "
            f"wall={record.get('wall_s')}",
            flush=True,
        )


def _load_results(directory: Path) -> list[dict]:
    document = json.loads((directory / "results.json").read_text())
    return document["results"], document["environment"]


def _pair(old: list[dict], new: list[dict]) -> dict[tuple, tuple[dict, dict]]:
    old_by_key = {trial_key(record): record for record in old}
    new_by_key = {trial_key(record): record for record in new}
    if len(old_by_key) != len(old) or len(new_by_key) != len(new):
        raise ValueError("Duplicate trial keys")
    if set(old_by_key) != set(new_by_key):
        missing = sorted(set(old_by_key) ^ set(new_by_key))
        raise SystemExit(f"Trial lists differ. First mismatch: {missing[:3]}")
    return {key: (old_by_key[key], new_by_key[key]) for key in old_by_key}


def _completed(record: dict) -> bool:
    """A completed walk is finite and did not trip the fall rule."""
    if not record.get("ok", False) or record.get("fell"):
        return False
    timestep = record.get("timestep_s")
    if not timestep:
        return False
    expected = int(round(float(record["run_time_s"]) / float(timestep)))
    return int(record.get("measured_steps") or 0) >= expected


def _metric(record: dict, name: str):
    if not record.get("ok"):
        return None
    elapsed = (record.get("measured_steps") or 0) * (record.get("timestep_s") or 0)
    if name == "observed_seconds":
        return elapsed
    numerators = {
        "forward_speed_mm_s": "forward_distance_mm",
        "walking_speed_mm_s": "path_length_mm",
        "net_yaw_rate_rad_s": "net_yaw_rad",
    }
    if name in numerators:
        value = record.get(numerators[name])
        return (
            float(value) / elapsed
            if elapsed > 0 and value is not None and np.isfinite(value)
            else None
        )
    if name == "slip_speed_mm_s" and not record.get("duty_factor"):
        return None
    value = record.get(name)
    return float(value) if value is not None and np.isfinite(value) else None


def _event(record, name):
    if name == "crash":
        return not record.get("ok", False)
    if not record.get("ok"):
        return None
    if name == "fall_rule":
        return bool(record["fell"])
    threshold = 2 if name == "reached_x2" else 11
    return any(sample[0] >= threshold for sample in record.get("samples", []))


def summarize_pairs(old: list[dict], new: list[dict]) -> dict:
    paired = _pair(old, new)
    terrains = []
    for terrain in PRIMARY_TERRAINS:
        rows = [pair for pair in paired.values() if pair[0]["terrain"] == terrain]
        if not rows:
            continue
        for a, b in rows:
            if a["run_time_s"] != b["run_time_s"] or (
                a.get("timestep_s") is not None
                and b.get("timestep_s") is not None
                and a["timestep_s"] != b["timestep_s"]
            ):
                raise ValueError("Paired trial durations/timesteps differ")
        groups = {}
        for selection in ("all_trials", "both_completed"):
            selected = (
                rows
                if selection == "all_trials"
                else [(a, b) for a, b in rows if _completed(a) and _completed(b)]
            )
            metrics = {}
            for name in METRIC_LABELS:
                values = [(_metric(a, name), _metric(b, name)) for a, b in selected]
                values = [(a, b) for a, b in values if a is not None and b is not None]
                a = np.array([x[0] for x in values])
                b = np.array([x[1] for x in values])
                metrics[name] = {
                    **paired_ci(b - a),
                    "old_mean": float(a.mean()) if len(a) else None,
                    "new_mean": float(b.mean()) if len(b) else None,
                    "old_values": a.tolist(),
                    "new_values": b.tolist(),
                }
            groups[selection] = metrics
        events = {}
        for name in EVENT_LABELS:
            if name.startswith("reached") and terrain == "flat":
                continue
            values = [(_event(a, name), _event(b, name)) for a, b in rows]
            values = [(a, b) for a, b in values if a is not None and b is not None]
            events[name] = rate_difference(
                [x[0] for x in values], [x[1] for x in values]
            )
        terrains.append(
            {
                "terrain": terrain,
                "n": len(rows),
                "n_both_completed": sum(
                    _completed(a) and _completed(b) for a, b in rows
                ),
                "events": events,
                **groups,
            }
        )
    return {"mode": "estimates_only", "confidence": CONFIDENCE, "terrains": terrains}


def _format(value) -> str:
    if value is None:
        return ""
    return f"{value:.4g}"


def write_report(summary, old_env, new_env, destination):
    lines = [
        "# Closed-loop walking: estimates only",
        "",
        "No acceptance bounds, classifications, or migration verdict are applied.",
        "",
        "Completed Raider job 2623517: 32 paired 2-second CPU trials after 50 ms warmup, unchanged tutorial HybridController (CPG/reflex, not a learned policy). Flat and canonical mixed terrain have 12 paired starts each; randomized mixed terrain has eight terrain/controller seeds.",
        "",
        "Both stacks use the tutorial tibia_tarsus_only contact preset. The earlier open-loop experiment used broader body contacts, so any improvement cannot be attributed to feedback alone. Friction remains at its default; this protocol varies initial yaw/lateral position/CPG seed and, in mixed_random, terrain heights (0.15–0.50 mm).",
        "",
        "Primary outcomes retain fallen trials: distance/path are accumulated until the fall-rule stop or 2 s horizon. Speed, yaw rate, mean height and contact metrics are over observed time, not an imputed full episode. Both-completed summaries are conditional and may suffer survivor selection. Crashes are separate from falls.",
        "",
        "Continuous mean-difference intervals are fixed-seed 10,000-resample paired percentile bootstrap 95% CIs. These are exploratory, marginal intervals for small designed cohorts; they are not multiplicity-adjusted or evidence of generalization to all environments. Binary differences use conservative exact bounds on old-only/new-only discordant-pair probabilities with Bonferroni coverage. These remain non-degenerate with zero observed events. Binomial intervals use SciPy's [exact binomial method](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html).",
        "",
        f"Old: {old_env['versions']} / {old_env['commit']}",
        "",
        f"New: {new_env['versions']} / {new_env['commit']}",
        "",
        "Fall-rule event: world-frame thorax z < 0.25 mm, or |roll|/|pitch| > 1.2 rad. This is a heuristic trigger, not annotated ground truth. World-frame height is not local terrain clearance. The slip channel is a proxy: distal-foot speed when any tibia/tarsal segment of that leg has net ground force > 1 model unit. It is not contact-point tangential slip. Reached-x landmarks use 2 ms trajectory samples and indicate progress before stopping, not successful obstacle clearance. Stumbling is a controller-response proxy; thorax/coxa/femur object collisions are disabled by the tutorial preset. Commanded turning, pretrained RL policies, CUDA behavior, and rendering are not tested here.",
        "",
    ]
    for terrain in summary["terrains"]:
        lines += [
            f"## {terrain['terrain']}: {terrain['n']} paired trials; {terrain['n_both_completed']} pairs both complete",
            "",
            "| Event | Old | New | Difference (pp) | Conservative 95% CI (pp) | Old-only / new-only |",
            "|---|---:|---:|---:|---|---|",
        ]
        for name, item in terrain["events"].items():
            interval = (
                f"[{100 * item['low']:.3g}, {100 * item['high']:.3g}]"
                if item["n"]
                else ""
            )
            delta = _format(100 * item["mean"]) if item["mean"] is not None else ""
            lines.append(
                f"| {EVENT_LABELS[name]} | {item['old_count']}/{item['n']} | {item['new_count']}/{item['n']} | {delta} | {interval} | {item.get('old_only', 0)} / {item.get('new_only', 0)} |"
            )
        for selection in ("all_trials", "both_completed"):
            lines += [
                "",
                f"### {selection}",
                "",
                "| Metric | Paired n | Old mean | New mean | Mean difference (new-old) | 95% CI |",
                "|---|---:|---:|---:|---:|---|",
            ]
            for name, item in terrain[selection].items():
                interval = (
                    f"[{_format(item['low'])}, {_format(item['high'])}]"
                    if item["low"] is not None
                    else ""
                )
                lines.append(
                    "| "
                    + " | ".join(
                        [
                            METRIC_LABELS[name],
                            str(item["n"]),
                            _format(item["old_mean"]),
                            _format(item["new_mean"]),
                            _format(item["mean"]),
                            interval,
                        ]
                    )
                    + " |"
                )
        lines.append("")
    destination.write_text("\n".join(lines) + "\n")


def summarize(args) -> None:
    old, old_env = _load_results(args.old)
    new, new_env = _load_results(args.new)
    summary = summarize_pairs(old, new)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": summary,
        "old": {k: v for k, v in old_env.items() if k not in {"deltas", "confidence"}},
        "new": {k: v for k, v in new_env.items() if k not in {"deltas", "confidence"}},
    }
    args.output.with_suffix(".json").write_text(json.dumps(payload, indent=2))
    write_report(summary, old_env, new_env, args.output)
    print(args.output, "estimates only", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--workers", type=int, default=8)
    run.add_argument("--chunk-size", type=int, default=2)
    run.add_argument("--seconds", type=float, default=RUN_TIME_S)
    run.add_argument("--limit", type=int)
    run.add_argument(
        "--terrains", help="Comma-separated subset: flat,mixed,mixed_random"
    )
    report = commands.add_parser("summarize")
    report.add_argument("old", type=Path)
    report.add_argument("new", type=Path)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        if args.workers < 1 or args.chunk_size < 1 or args.seconds <= 0:
            raise SystemExit("workers, chunk-size, and seconds must be positive")
        run_all(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
