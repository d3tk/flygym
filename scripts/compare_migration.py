"""Measure pre/post migration differences; never tune models or enforce equivalence.

Run ``record`` in each pinned environment on the same allocated machine, then
``compare`` once. The first baseline run creates immutable controls and reference
states; later runs consume those exact files. See tests/README.md for the matrix.
"""

import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import traceback

import numpy as np

CASES = ("nmf_tethered", "nmf_flat", "nmf_mixed", "flybody_flat", "muscle")
STATE = (
    "qpos",
    "qvel",
    "act",
    "ctrl",
    "time",
    "mocap_pos",
    "mocap_quat",
    "qacc_warmstart",
)
READINGS = (
    "qpos",
    "qvel",
    "act",
    "qacc",
    "actuator_force",
    "qfrc_actuator",
    "qfrc_constraint",
    "sensordata",
    "site_xpos",
    "xpos",
    "xquat",
    "ten_length",
    "ten_velocity",
)


def build(case, backend):
    from flygym.compose import (
        ActuatorType,
        FlatGroundWorld,
        MixedTerrainWorld,
        TetheredWorld,
        KinematicPosePreset,
    )
    from flygym.utils.math import Rotation3D
    from flygym_demo.complex_terrain import make_locomotion_fly

    if case == "muscle":
        from flygym.compose import MusculoskeletalFly, MusculoskeletalWorld

        fly = MusculoskeletalFly()
        world = MusculoskeletalWorld(fly)
    else:
        if case == "flybody_flat":
            from flygym.compose import FlyBody
            from flygym.flybody import (
                FlyBodySkeleton,
                FlyBodyAxisOrder,
                FlyBodyJointPreset,
                FlyBodyActuatedDOFPreset,
            )

            fly = FlyBody()
            skeleton = FlyBodySkeleton(
                axis_order=FlyBodyAxisOrder.YAW_ROLL_PITCH,
                joint_preset=FlyBodyJointPreset.LEGS_ONLY,
            )
            fly.add_joints(skeleton, KinematicPosePreset.FLYBODY_NEUTRAL)
            fly.add_actuators(
                skeleton.get_actuated_dofs_from_preset(
                    FlyBodyActuatedDOFPreset.LEGS_ACTIVE_ONLY
                ),
                ActuatorType.POSITION,
                kp=100,
            )
            fly.add_leg_adhesion()
        else:
            fly = make_locomotion_fly()
        fly.colorize()
        fly.add_vision()
        from flygym.anatomy import AnatomicalJoint

        segment = fly.BODY_SEGMENT_CLASS
        fly.add_joint_sites(
            [
                AnatomicalJoint(segment("c_thorax"), segment(f"{leg}_coxa"))
                for leg in ("lf", "rf")
            ]
        )
        world = (
            TetheredWorld()
            if case == "nmf_tethered"
            else MixedTerrainWorld()
            if case == "nmf_mixed"
            else FlatGroundWorld()
        )
        world.add_fly(
            fly,
            [0, 0, 2.0 if case == "nmf_tethered" else 0.8],
            Rotation3D("quat", [1, 0, 0, 0]),
        )
    if backend == "cuda":
        import warp as wp
        from flygym.warp import GPUSimulation

        assert wp.get_device().is_cuda, (
            "CUDA required; CPU fallback would invalidate this comparison"
        )
        sim = GPUSimulation(world, n_worlds=4)
    else:
        from flygym import Simulation

        sim = Simulation(world)
    return sim, fly


def array(sim, name, backend):
    if backend == "cuda":
        return getattr(sim.mjw_data, name).numpy().copy()
    return np.asarray(getattr(sim.mj_data, name))[None].copy()


def restore(sim, values, backend):
    sim.reset()
    for name in STATE:
        if backend == "cuda":
            getattr(sim.mjw_data, name).assign(values[name])
        elif name == "time":
            sim.mj_data.time = float(values[name][0])
        else:
            getattr(sim.mj_data, name)[:] = values[name][0]


def snapshot(sim, fly, backend):
    from flygym.compose import ActuatorType

    out = {name: array(sim, name, backend) for name in READINGS}
    for label, method, args in (
        ("joint_angles", sim.get_joint_angles, (fly.name,)),
        ("joint_velocities", sim.get_joint_velocities, (fly.name,)),
        ("body_positions", sim.get_body_positions, (fly.name,)),
        ("body_rotations", sim.get_body_rotations, (fly.name,)),
        (
            "actuator_forces",
            sim.get_actuator_forces,
            (
                fly.name,
                ActuatorType.MUSCLE
                if fly.__class__.__name__ == "MusculoskeletalFly"
                else ActuatorType.POSITION,
            ),
        ),
    ):
        value = method(*args)
        out[label] = (
            value.numpy().copy()
            if backend == "cuda"
            else np.asarray(value)[None].copy()
        )
    sensor_ids = (sim._intern_groundcontactsensorids_by_fly or {}).get(fly.name)
    if sensor_ids is not None and len(sensor_ids):
        contact = out["sensordata"][:, sensor_ids].reshape(-1, 6, 16)
        for name, slc in (
            ("contact_found", slice(0, 1)),
            ("contact_forces", slice(1, 4)),
            ("contact_torques", slice(4, 7)),
            ("contact_positions", slice(7, 10)),
        ):
            out[name] = contact[:, :, slc].copy()
    return out


def model_parameters(sim):
    model = sim.mj_model
    out = {}
    prefixes = (
        "body_",
        "jnt_",
        "dof_",
        "geom_",
        "actuator_",
        "tendon_",
        "wrap_",
        "eq_",
        "pair_",
        "sensor_",
        "site_",
        "cam_",
    )
    for obj, prefix, names in (
        (model, "", [n for n in dir(model) if n.startswith(prefixes)]),
        (model.opt, "option__", dir(model.opt)),
    ):
        for name in names:
            value = getattr(obj, name)
            if (
                isinstance(value, (int, float, np.ndarray))
                and np.asarray(value).dtype.kind in "biuf"
            ):
                out[prefix + name] = np.asarray(value).copy()
    return out


def signature(sim):
    import mujoco as mj

    model = sim.mj_model
    return {
        label: [mj.mj_id2name(model, kind, i) for i in range(count)]
        for label, kind, count in (
            ("bodies", mj.mjtObj.mjOBJ_BODY, model.nbody),
            ("joints", mj.mjtObj.mjOBJ_JOINT, model.njnt),
            ("actuators", mj.mjtObj.mjOBJ_ACTUATOR, model.nu),
            ("sensors", mj.mjtObj.mjOBJ_SENSOR, model.nsensor),
            ("sites", mj.mjtObj.mjOBJ_SITE, model.nsite),
        )
    }


def make_controls(sim, fly, case, backend, steps):
    from flygym.compose import ActuatorType

    worlds = 4 if backend == "cuda" else 1
    ctrl = np.broadcast_to(sim.mj_data.ctrl, (steps, worlds, sim.mj_model.nu)).copy()
    dt = sim.timestep
    t = np.arange(steps) * dt
    if case == "muscle":
        ids = sim._intern_actuatorids_by_type_by_fly[ActuatorType.MUSCLE][fly.name]
        for w in range(worlds):
            ctrl[:, w, ids] = 0.15 + 0.05 * np.sin(
                2 * np.pi * 3 * t[:, None] + np.arange(len(ids)) + 0.2 * w
            )
    else:
        ids = sim._intern_actuatorids_by_type_by_fly[ActuatorType.POSITION][fly.name]
        order = fly.get_actuated_jointdofs_order(ActuatorType.POSITION)
        if case.startswith("nmf"):
            from flygym_demo.spotlight_data import MotionSnippet

            angles = MotionSnippet().get_joint_angles(dt, order)
            for w in range(worlds):
                target = angles[(np.arange(steps) + 100 * w) % len(angles)]
                ramp = np.minimum(t / 0.02, 1)[:, None]
                ctrl[:, w, ids] = sim.mj_data.ctrl[ids] + ramp * (
                    target - sim.mj_data.ctrl[ids]
                )
        else:
            from flygym.anatomy import BodySegment, JointDOF, RotationAxis
            from flygym_demo.complex_terrain import FlyBodyPreprogrammedSteps

            plain_order = [
                JointDOF(
                    BodySegment(d.parent.name),
                    BodySegment(d.child.name),
                    RotationAxis(d.axis.value),
                )
                for d in order
            ]
            gait = FlyBodyPreprogrammedSteps()
            phases0 = np.array([0, np.pi, 0, np.pi, 0, np.pi])
            for w in range(worlds):
                target = np.array(
                    [
                        gait.get_joint_angles_by_dof_order(
                            phases0 + 2 * np.pi * 12 * time + 0.2 * w,
                            output_dof_order=plain_order,
                        )
                        for time in t
                    ]
                )
                ramp = np.minimum(t / 0.02, 1)[:, None]
                ctrl[:, w, ids] = sim.mj_data.ctrl[ids] + ramp * (
                    target - sim.mj_data.ctrl[ids]
                )
        adhesion_ids = sim._intern_adhesionactuatorids_by_fly[fly.name]
        ctrl[:, :, adhesion_ids] = 0 if case == "flybody_flat" else 1
    return ctrl


def record(args):
    import mujoco as mj

    np.random.seed(0)
    sim, fly = build(args.case, args.backend)
    sig = signature(sim)
    meta = {
        "case": args.case,
        "backend": args.backend,
        "timestep": sim.timestep,
        "worlds": 4 if args.backend == "cuda" else 1,
        "signature": sig,
        "versions": {
            n: importlib.metadata.version(n)
            for n in ("mujoco", "mujoco-warp", "warp-lang", "numpy", "scipy")
        },
        "python": platform.python_version(),
        "host": platform.node(),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "compiled_mesh_sha256": {
            name: hashlib.sha256(getattr(sim.mj_model, name).tobytes()).hexdigest()
            for name in ("mesh_vert", "mesh_face", "mesh_pos", "mesh_quat")
        },
    }
    model = model_parameters(sim)
    np.savez_compressed(args.output.with_name(args.output.stem + "-model.npz"), **model)
    if args.create_reference:
        assert not args.reference.exists(), "Reference must never be overwritten"
        sim.forward()
        initial = {name: array(sim, name, args.backend) for name in STATE}
        if args.backend == "cuda":
            free = np.flatnonzero(sim.mj_model.jnt_type == mj.mjtJoint.mjJNT_FREE)
            if len(free):
                initial["qpos"][:, sim.mj_model.jnt_qposadr[free[0]] + 2] += (
                    0.01 * np.arange(4)
                )
        controls = make_controls(sim, fly, args.case, args.backend, args.steps)
    else:
        with np.load(args.reference, allow_pickle=False) as ref:
            assert json.loads(str(ref["signature"])) == sig, (
                "Compiled model indexing changed"
            )
            controls = ref["controls"].copy()
            initial = {name: ref["initial__" + name].copy() for name in STATE}
    restore(sim, initial, args.backend)
    sim.forward()
    readings, states = defaultdict(list), defaultdict(list)
    for step in range(len(controls) + 1):
        if step % args.sample_every == 0 or step == len(controls):
            for name, value in snapshot(sim, fly, args.backend).items():
                readings[name].append(value)
            for name in STATE:
                states[name].append(array(sim, name, args.backend))
        if step == len(controls):
            break
        if args.backend == "cuda":
            sim.mjw_data.ctrl.assign(controls[step])
        else:
            sim.mj_data.ctrl[:] = controls[step, 0]
        sim.step()
    data = {"rollout__" + k: np.array(v) for k, v in readings.items()}
    states = {k: np.array(v) for k, v in states.items()}
    if args.create_reference:
        probe_ids = np.unique(np.linspace(0, len(states["qpos"]) - 1, 21).astype(int))
        reference = {
            "controls": controls,
            "signature": np.array(json.dumps(sig)),
            "probe_indices": probe_ids,
        }
        reference.update({"initial__" + k: v for k, v in initial.items()})
        reference.update({"probe__" + k: v[probe_ids] for k, v in states.items()})
        np.savez_compressed(args.reference, **reference)
    with np.load(args.reference, allow_pickle=False) as ref:
        probes = {name: ref["probe__" + name] for name in STATE}
        probe_ids = ref["probe_indices"]
        meta["reference_sha256"] = hashlib.sha256(
            args.reference.read_bytes()
        ).hexdigest()
    probe_readings = defaultdict(list)
    vision_probe_ids = set(np.linspace(0, len(probe_ids) - 1, 5).astype(int))
    for i in range(len(probe_ids)):
        restore(sim, {name: probes[name][i] for name in STATE}, args.backend)
        sim.forward()
        for name, value in snapshot(sim, fly, args.backend).items():
            probe_readings["forward__" + name].append(value)
        if args.backend == "cpu" and args.case != "muscle" and i in vision_probe_ids:
            probe_readings["vision__rgb"].append(sim.get_raw_vision(fly.name))
            probe_readings["vision__ommatidia"].append(
                sim.get_ommatidia_readouts(fly.name)
            )
        sim.step()
        for name, value in snapshot(sim, fly, args.backend).items():
            probe_readings["one_step__" + name].append(value)
    data.update({k: np.array(v) for k, v in probe_readings.items()})
    data["time"] = states["time"]
    meta["nonfinite_fields"] = [k for k, v in data.items() if not np.isfinite(v).all()]
    meta["steps"] = len(controls)
    meta["sample_every"] = args.sample_every
    meta["status"] = "recorded"
    if sim.eye_renderer is not None:
        sim.eye_renderer.close()
        sim.eye_renderer = None
    np.savez_compressed(args.output, **data)
    args.output.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(
        args.output,
        meta["versions"],
        "nonfinite:",
        meta["nonfinite_fields"],
        flush=True,
    )


def orientation_error(a, b):
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    sign = np.where(np.sum(a * b, axis=-1, keepdims=True) < 0, -1, 1)
    return 4 * np.arcsin(np.clip(np.linalg.norm(a - sign * b, axis=-1) / 2, 0, 1))


def metrics(a, b, rtol, atol):
    if a.shape != b.shape:
        return {"shape_mismatch": [list(a.shape), list(b.shape)]}
    a, b = a.astype(float), b.astype(float)
    finite = np.isfinite(a) & np.isfinite(b)
    d = np.abs(a[finite] - b[finite])
    bad = ~np.isclose(a, b, rtol=rtol, atol=atol)
    indices = np.argwhere(bad)
    return {
        "max_abs": float(d.max(initial=0)),
        "rmse": float(np.sqrt(np.mean(d**2))) if d.size else 0.0,
        "unequal_fraction": float(np.mean(a != b)) if a.size else 0.0,
        "screen_fraction": float(np.mean(bad)) if a.size else 0.0,
        "first_screen_index": indices[0].tolist() if len(indices) else None,
        "nonfinite_count": int((~finite).sum()),
    }


def compare(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = args.directory
    rows, details = [], {}
    report = [
        "# MuJoCo migration measurements",
        "",
        "Measurement only: differences are reported, never corrected. Screening tolerances are numerical diagnostics, not biological acceptance criteria.",
        "",
        "CPU screening: rtol=1e-8, atol=1e-10. CUDA screening: rtol=1e-5, atol=1e-6. All raw data and exact unequal fractions are retained.",
        "",
        "| Backend / case | Joint angle rollout max (rad) | Body position rollout max (mm) | Actuator force rollout max (model units) | Joint angle one-step max (rad) |",
        "|---|---:|---:|---:|---:|",
    ]
    for backend in ("cpu", "cuda"):
        for case in CASES:
            key = backend + "-" + case
            paths = [
                root / f"{version}-{backend}-{case}-r{rep}.npz"
                for version, rep in [("old", 1), ("old", 2), ("new", 1), ("new", 2)]
            ]
            metadata = [json.loads(p.with_suffix(".json").read_text()) for p in paths]
            details[key] = {"runs": metadata}
            if any(m["status"] != "recorded" for m in metadata):
                report.append(
                    f"| {key} | ERROR / unsupported; see details.json | | | |"
                )
                continue
            assert len({m["reference_sha256"] for m in metadata}) == 1
            runs = [dict(np.load(p, allow_pickle=False)) for p in paths]
            assert all(set(r) == set(runs[0]) for r in runs)
            tolerance = (1e-8, 1e-10) if backend == "cpu" else (1e-5, 1e-6)
            measurements = {}
            for field in runs[0]:
                m = metrics(runs[0][field], runs[2][field], *tolerance)
                if field.endswith(("__xquat", "__body_rotations")):
                    m["orientation_max_rad"] = float(
                        orientation_error(runs[0][field], runs[2][field]).max(initial=0)
                    )
                m["old_repeat"] = metrics(runs[0][field], runs[1][field], *tolerance)
                m["new_repeat"] = metrics(runs[2][field], runs[3][field], *tolerance)
                measurements[field] = m
                rows.append(
                    {
                        "case": key,
                        "field": field,
                        **{
                            k: v
                            for k, v in m.items()
                            if k not in ("old_repeat", "new_repeat")
                        },
                        "old_repeat_rmse": m["old_repeat"].get("rmse"),
                        "new_repeat_rmse": m["new_repeat"].get("rmse"),
                    }
                )
            old_model = dict(
                np.load(
                    paths[0].with_name(paths[0].stem + "-model.npz"), allow_pickle=False
                )
            )
            new_model = dict(
                np.load(
                    paths[2].with_name(paths[2].stem + "-model.npz"), allow_pickle=False
                )
            )
            changes = {
                k: metrics(old_model[k], new_model[k], 0, 0)
                for k in old_model.keys() & new_model.keys()
            }
            details[key].update(
                {
                    "measurements": measurements,
                    "compiled_model_changes": {
                        k: v
                        for k, v in changes.items()
                        if "shape_mismatch" in v
                        or v.get("unequal_fraction")
                        or v.get("nonfinite_count")
                    },
                    "compiled_fields_added": sorted(
                        new_model.keys() - old_model.keys()
                    ),
                    "compiled_fields_removed": sorted(
                        old_model.keys() - new_model.keys()
                    ),
                }
            )
            fields = [
                "rollout__joint_angles",
                "rollout__body_positions",
                "rollout__actuator_forces",
                "one_step__joint_angles",
            ]
            values = [
                f"{measurements[f].get('max_abs', float('nan')):.6g}" for f in fields
            ]
            report.append("| " + key + " | " + " | ".join(values) + " |")
            fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
            for ax, field, unit in zip(
                axes, fields[:3], ["rad", "mm", "model force units"]
            ):
                for a, b, label in [
                    (0, 2, "Before vs after"),
                    (0, 1, "Old repeat"),
                    (2, 3, "New repeat"),
                ]:
                    diff = runs[a][field].astype(float) - runs[b][field]
                    rms = np.sqrt(np.mean(diff.reshape(len(diff), -1) ** 2, axis=1))
                    ax.plot(runs[0]["time"][:, 0], rms, label=label)
                ax.set_ylabel(unit)
                ax.grid(alpha=0.25)
            axes[0].set_title(key + ": rollout RMSE")
            axes[0].legend()
            axes[-1].set_xlabel("Simulation time (s)")
            fig.tight_layout()
            fig.savefig(root / f"{key}.png", dpi=140)
            plt.close(fig)
    report += [
        "",
        "Full numerical differences, repeat-run variability, versions, unsupported cases and compiled-model changes: [details.json](details.json).",
        "",
        "Raw recordings use each backend’s native precision. Rollout readings follow normal MuJoCo step semantics: integrated state and derived fields are recorded as returned by step(), without extra forward calls. Fixed-state probes restore the same baseline state (including warmstart, activation, mocap, control and time), then evaluate forward() and one step.",
        "",
        "Eye RGB and ommatidia are compared at five identical reference poses on CPU. CUDA contact/sensor readings come from device sensordata, not inherited CPU getters. This is an open-loop comparison; adaptive controller feedback, GPU ray-rendered pixels and comparative performance are outside this measurement.",
    ]
    (root / "details.json").write_text(json.dumps(details, indent=2))
    import csv

    with (root / "metrics.csv").open("w") as f:
        keys = sorted({k for row in rows for k in row})
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    (root / "REPORT.md").write_text("\n".join(report) + "\n")
    print("\n".join(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    rec = commands.add_parser("record")
    rec.add_argument("--case", choices=CASES, required=True)
    rec.add_argument("--backend", choices=("cpu", "cuda"), required=True)
    rec.add_argument("--output", type=Path, required=True)
    rec.add_argument("--reference", type=Path, required=True)
    rec.add_argument("--create-reference", action="store_true")
    rec.add_argument("--steps", type=int, default=10000)
    rec.add_argument("--sample-every", type=int, default=10)
    comp = commands.add_parser("compare")
    comp.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "compare":
        compare(args)
    else:
        if args.steps <= 0 or args.sample_every <= 0:
            parser.error("steps and sample-every must be positive")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        try:
            record(args)
        except Exception:
            args.output.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "status": "error",
                        "case": args.case,
                        "backend": args.backend,
                        "error": traceback.format_exc(),
                    },
                    indent=2,
                )
            )
            raise


if __name__ == "__main__":
    main()
