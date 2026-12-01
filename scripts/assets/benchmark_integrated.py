"""Measure the stages of the FlyGym and Filament visual pipeline in one process."""

import argparse
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import mujoco
import numpy as np

from scripts.assets.check_physics_scene_fly import rollout
from scripts.assets.compare_scene_vision import make_eye_renderer


def benchmark(scene, replay, duration, mode, colliders, checkpoint):
    if not json.loads(replay.with_name("validation.json").read_text())["passed"]:
        raise ValueError("Provide a validated trajectory")
    with np.load(replay) as record:
        controls = record["controls"]
        spawn = record["spawn_mm"] if scene else None

    retina = vision = None
    memory = []
    if mode != "physics":
        from flygym.vision.retina import Retina
        from scripts.filament_poc import gpu_memory

        retina = Retina()
        memory.append(gpu_memory())
    if mode == "full":
        import torch
        from flygym.vision.flyvis_interface import FlyVisVision

        vision = FlyVisVision(checkpoint, 0.01)

    times = dict(physics=0.0, render_readback=0.0, eye_preprocessing=0.0, flyvis=0.0)
    elapsed = frames = steps = warmup_steps = 0

    def profile(_step, sim):
        nonlocal elapsed, frames, steps, warmup_steps
        data, model = sim.mj_data, sim.mj_model
        steps = round(duration / sim.timestep)
        warmup_steps = round(0.2 / sim.timestep)
        stride = round(0.01 / sim.timestep)
        if not 0 < steps + warmup_steps <= len(controls):
            raise ValueError("Profiling window is longer than the recorded controls")
        if retina is not None:
            capture, _ = make_eye_renderer(model, retina)
            view_data = mujoco.MjData(model)
        for step in range(steps + warmup_steps):
            if step == warmup_steps:
                start = perf_counter()
            measured = step >= warmup_steps
            data.ctrl[:] = controls[step]
            tick = perf_counter()
            sim.step()
            if measured:
                times["physics"] += perf_counter() - tick
            if retina is None or step % stride:
                continue
            tick = perf_counter()
            view_data.qpos[:] = data.qpos
            mujoco.mj_kinematics(model, view_data)
            mujoco.mj_camlight(model, view_data)
            rgb = capture(view_data)
            if measured:
                times["render_readback"] += perf_counter() - tick
                frames += 1
            if mode in {"eye", "full"}:
                tick = perf_counter()
                eyes = np.asarray(
                    [retina.fisheye_image_to_hex_pxls(eye) for eye in rgb]
                )
                if measured:
                    times["eye_preprocessing"] += perf_counter() - tick
            if vision is not None:
                tick = perf_counter()
                with torch.no_grad():
                    if step == 0:
                        vision.reset(eyes)
                    else:
                        vision.step(eyes)
                if measured:
                    times["flyvis"] += perf_counter() - tick
        elapsed = perf_counter() - start
        if not np.isfinite(data.qpos).all():
            raise ValueError("Nonfinite physics state during profiling")
        if retina is not None:
            memory.append(gpu_memory())
        if vision is not None:
            vision.close()

    rollout(
        scene,
        0,
        start_world_mm=spawn,
        step_callback=profile,
        asset_collisions=colliders,
    )
    return dict(
        scene=str(scene) if scene else "FlatGroundWorld",
        mode=mode,
        asset_collisions=colliders,
        duration_s=duration,
        elapsed_s=elapsed,
        stage_seconds=times,
        steps=steps,
        observations=frames,
        steps_per_s=steps / elapsed,
        observations_per_s=frames / elapsed,
        process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        / (1024**2 if sys.platform == "darwin" else 1024),
        gpu_memory_mib_before_after=memory,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", type=Path, help="Defaults to FlyGym FlatGroundWorld")
    parser.add_argument(
        "--mode", choices=("physics", "render", "eye", "full"), required=True
    )
    parser.add_argument("--no-asset-collisions", action="store_true")
    parser.add_argument("--duration", type=float, default=3.0)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    report = benchmark(
        args.scene,
        args.replay,
        args.duration,
        args.mode,
        not args.no_asset_collisions,
        args.checkpoint,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")
