"""Follow ground waypoints using the native turning controller and record a terrain tour."""

import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import mujoco
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer
import numpy as np

from scripts.assets.orchard_scene import terrain_grid
from scripts.assets.validate_orchard import build_sim


WAYPOINTS = np.array(
    [
        [140, -140],
        [140, -90],
        [-140, -90],
        [-140, -35],
        [15, -35],
        [15, -90],
        [-140, -90],
    ],
    dtype=float,
)


def steering(position, yaw, target):
    delta = target - position
    error = np.arctan2(
        np.sin(np.arctan2(delta[1], delta[0]) - yaw),
        np.cos(np.arctan2(delta[1], delta[0]) - yaw),
    )
    turn = np.clip(1.5 * error, -0.8, 0.8)
    return np.array([1 - turn, 1 + turn])


def tour(scene, output, duration):
    from flygym.anatomy import BodySegment
    from flygym_demo.complex_terrain import (
        HybridControllerObservation,
        apply_locomotion_action,
        LocomotionAction,
    )

    if not np.isfinite(duration) or duration <= 0 or duration > 120:
        raise ValueError("Duration must be in (0,120] seconds")
    layout = json.loads((scene / "layout.json").read_text())
    output.mkdir(parents=True, exist_ok=False)
    sim, fly, controller = build_sim(scene, layout, turning=True)
    controller.reset(seed=0)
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
    sim.warmup(0.05)
    model, data = sim.mj_model, sim.mj_data
    thorax = sim._internal_bodyids_by_fly[fly.name][
        fly.get_bodysegs_order().index(BodySegment("c_thorax"))
    ]
    context = mjrf.Context(
        mjrf.ContextConfig(
            graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN, software_rendering=False
        )
    )
    render = renderer.Renderer(context)
    ms = model_scene.ModelScene(context, model, render.scene("scene"))
    rgb = np.empty((720, 960, 3), np.uint8)
    render.target("out", rgb)
    writer = imageio_ffmpeg.write_frames(
        str(output / "terrain-tour.mp4"),
        (960, 720),
        fps=30,
        codec="libx264",
        pix_fmt_in="rgb24",
        output_params=["-crf", "19"],
    )
    writer.send(None)
    trace = []
    waypoint = 0
    path_length = 0.0
    previous = data.xpos[thorax].copy()
    next_frame = 0
    frames = 0
    max_tilt = 0.0
    status = "duration reached"
    heights = terrain_grid(layout)
    try:
        for step in range(round(duration / sim.timestep)):
            pos = data.xpos[thorax].copy()
            if np.linalg.norm(pos[:2] - WAYPOINTS[waypoint]) < 5:
                waypoint += 1
                print(
                    f"Waypoint {waypoint} reached at {step * sim.timestep:.2f}s",
                    flush=True,
                )
                if waypoint == len(WAYPOINTS):
                    status = "route completed"
                    break
            rotation = data.xmat[thorax].reshape(3, 3)
            yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
            command = steering(pos[:2], yaw, WAYPOINTS[waypoint])
            action = controller.step(
                command, HybridControllerObservation.from_sim(sim, fly.name)
            )
            apply_locomotion_action(sim, fly.name, action)
            sim.step()
            assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
            pos = data.xpos[thorax].copy()
            path_length += float(np.linalg.norm(pos[:2] - previous[:2]))
            previous = pos
            tilt = float(
                np.arccos(np.clip(data.xmat[thorax].reshape(3, 3)[2, 2], -1, 1))
            )
            max_tilt = max(max_tilt, tilt)
            if step >= next_frame:
                camera = mujoco.MjvCamera()
                mujoco.mjv_defaultFreeCamera(model, camera)
                camera.lookat = pos + [3, 0, 0]
                camera.distance = 28
                camera.azimuth = -115
                camera.elevation = -20
                gl = mujoco.mjv_camera2GLCamera(model, data, camera)
                gl.frustum_far = 5000
                ms.update(data)
                render.render([renderer.View(scene="scene", target="out", camera=gl)])
                writer.send(rgb)
                x, y = np.clip(pos[:2] + 200, 0, 400)
                ground = float(heights[int(round(y)), int(round(x))])
                trace.append(
                    [step * sim.timestep, *pos, yaw, ground, tilt, waypoint, *command]
                )
                frames += 1
                next_frame = round(frames / (30 * sim.timestep))
            if tilt > 1.2 or np.any(np.abs(pos[:2]) > 192):
                status = "stopped: excessive tilt or active-area boundary"
                break
            if step and step % 100000 == 0:
                print(
                    f"{step * sim.timestep:.1f}s, {path_length:.1f} mm, target {waypoint}",
                    flush=True,
                )
    finally:
        writer.close()
    np.savetxt(
        output / "trace.csv",
        trace,
        delimiter=",",
        comments="",
        header="time_s,x_mm,y_mm,z_mm,yaw_rad,ground_z_mm,tilt_rad,waypoint,left_drive,right_drive",
    )
    result = dict(
        status=status,
        duration_s=frames / 30,
        frames=frames,
        path_length_mm=path_length,
        waypoints_reached=waypoint,
        waypoints_mm=WAYPOINTS.tolist(),
        max_tilt_rad=max_tilt,
        terrain_source=layout["terrain"]["source"],
        note="Native physics and turning controller; waypoint feedback, not position playback. Ground heights in trace sampled to nearest 1mm grid node.",
    )
    (output / "tour.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=60)
    args = parser.parse_args()
    tour(args.scene.resolve(), args.output.resolve(), args.duration)
