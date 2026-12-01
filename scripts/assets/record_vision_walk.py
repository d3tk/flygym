"""Record a waypoint-guided walk and verify open-loop replay for vision experiments."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from shapely.geometry import LineString, Polygon

from scripts.assets.check_physics_scene_fly import rollout
from scripts.assets.tour_orchard import steering


def record(scene, route, output, duration, video):
    output.mkdir(parents=True, exist_ok=False)
    layout = json.loads((scene / "procedural-layout.json").read_text())
    definition = json.loads(route.read_text())
    waypoints = np.array(definition["waypoints_mm"])
    source_model = mujoco.MjModel.from_xml_path(str(scene / "scene.xml"))
    ground = source_model.geom("ground_plane").id
    source_data = mujoco.MjData(source_model)
    mujoco.mj_forward(source_model, source_data)
    down = np.array([0.0, 0.0, -1.0])
    origin = np.array([*definition["start_xy_mm"], 100.0])
    hit = mujoco.mj_rayHfield(source_model, source_data, ground, origin, down)
    if hit < 0:
        raise ValueError("Route spawn misses the heightfield")
    spawn = origin + down * hit + [0, 0, 0.7]

    waypoint = 0
    reached = []
    expected = hashlib.sha256()
    moves = []
    commands = None
    sample_steps = 0
    max_tilt = 0.0
    last_ground = 0
    longest_gap = 0

    def guide(data):
        nonlocal waypoint
        thorax = data.body("walker/c_thorax")
        if (
            waypoint < len(waypoints) - 1
            and np.linalg.norm(thorax.xpos[:2] - waypoints[waypoint]) < 6
        ):
            reached.append({"target": waypoint, "time_s": float(data.time)})
            waypoint += 1
        rotation = thorax.xmat.reshape(3, 3)
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        return steering(thorax.xpos[:2], yaw, waypoints[waypoint])

    def observe(step, sim):
        nonlocal commands, sample_steps, max_tilt, last_ground, longest_gap
        data, model = sim.mj_data, sim.mj_model
        if step == 0:
            commands = np.empty((round(duration / sim.timestep), model.nu))
            sample_steps = round(0.02 / sim.timestep)
        else:
            commands[step - 1] = data.ctrl
        for vector in (data.qpos, data.qvel, data.act):
            expected.update(vector.tobytes())
        thorax = data.body("walker/c_thorax")
        tilt = np.arccos(np.clip(thorax.xmat[8], -1, 1))
        max_tilt = max(max_tilt, float(tilt))
        if tilt > 0.8:
            raise ValueError(
                f"Excessive body tilt at {step * sim.timestep:.3f}s: {tilt:.3f} rad"
            )
        floor_contact = any(
            ground in c.geom and c.efc_address >= 0 for c in data.contact
        )
        if floor_contact:
            longest_gap = max(longest_gap, step - last_ground - 1)
            last_ground = step
        elif (step - last_ground) * sim.timestep > 0.08:
            raise ValueError(f"Lost ground contact at {step * sim.timestep:.3f}s")
        if step % sample_steps == 0:
            floor_hit = mujoco.mj_rayHfield(
                model, data, ground, thorax.xpos + [0, 0, 100], down
            )
            if floor_hit < 100:
                raise ValueError(
                    f"Thorax passed below terrain at {step * sim.timestep:.3f}s"
                )
            moves.append(
                [
                    step * sim.timestep,
                    *thorax.xpos,
                    float(tilt),
                    floor_hit - 100,
                    waypoint,
                ]
            )
        if step and step % round(5 / sim.timestep) == 0:
            print(
                f"{step * sim.timestep:.1f}s, target {waypoint + 1}, XY {thorax.xpos[:2]}",
                flush=True,
            )

    report = rollout(
        scene,
        duration,
        start_world_mm=spawn,
        steering_callback=guide,
        step_callback=observe,
    )
    points = np.asarray(moves)
    path = LineString(points[:, 1:3])
    clearance = min(
        path.distance(Polygon(item["footprint_xy_mm"])) for item in layout["objects"]
    )
    np.savetxt(
        output / "route.csv",
        points,
        delimiter=",",
        comments="",
        header="time_s,x_mm,y_mm,z_mm,tilt_rad,thorax_clearance_mm,waypoint",
    )
    report.update(
        path_length_mm=path.length,
        clearance_to_procedural_props_mm=clearance,
        waypoints_reached=reached,
        waypoints_mm=waypoints.tolist(),
        max_tilt_rad=max_tilt,
        min_thorax_clearance_mm=float(points[:, 5].min()),
        control_steps=len(commands),
        physics_dt_s=duration / len(commands),
        max_airborne_gap_s=longest_gap * duration / len(commands),
        state_sha256=expected.hexdigest(),
        action_sha256=hashlib.sha256(commands.tobytes()).hexdigest(),
    )
    (output / "walk.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    if report["fly_asset_contact_steps"] or clearance < 5:
        raise ValueError("Route passes too close to a prop")
    if duration >= 30 and (len(reached) < 2 or path.length < 270):
        raise ValueError("Route missed coverage targets")

    actual = hashlib.sha256()

    def replay_observe(step, sim):
        for vector in (sim.mj_data.qpos, sim.mj_data.qvel, sim.mj_data.act):
            actual.update(vector.tobytes())

    if video:
        import imageio.v2 as imageio
        from mujoco import mjrf
        from mujoco.rendering.filament import model_scene, renderer
        from PIL import Image, ImageDraw, ImageFont

        ctx = mjrf.Context(
            mjrf.ContextConfig(
                graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
                software_rendering=False,
            )
        )
        info = mujoco.MjrRendererInfo()
        ctx.get_renderer_info(info)
        if (str(info.renderer), str(info.backend)) != ("filament", "vulkan"):
            raise RuntimeError("Expected Filament Vulkan")
        render = renderer.Renderer(ctx)
        rgb = np.empty((720, 960, 3), np.uint8)
        render.target("out", rgb)
        scene_view = None
        frame_count = 0
        font = ImageFont.load_default(size=22)
        with imageio.get_writer(
            output / "validated-walk.mp4",
            fps=30,
            codec="libx264",
            macro_block_size=None,
        ) as writer:

            def frame(model, data, center, _contact):
                nonlocal scene_view, frame_count
                if scene_view is None:
                    scene_view = model_scene.ModelScene(
                        ctx, model, render.scene("world")
                    )
                camera = mujoco.MjvCamera()
                mujoco.mjv_defaultFreeCamera(model, camera)
                camera.lookat = center
                camera.distance = 43
                camera.azimuth = 155
                camera.elevation = -31
                gl = mujoco.mjv_camera2GLCamera(model, data, camera)
                gl.frustum_far = 5000
                gl.frustum_near = 0.2
                gl.frustum_top = 0.095
                gl.frustum_bottom = -0.095
                scene_view.update(data)
                render.render([renderer.View(scene="world", target="out", camera=gl)])
                img = Image.fromarray(rgb)
                draw = ImageDraw.Draw(img)
                draw.rounded_rectangle((12, 12, 190, 52), radius=6, fill="#151d1a")
                draw.text(
                    (24, 19), f"{frame_count / 30:05.2f} s", fill="white", font=font
                )
                writer.append_data(np.asarray(img))
                frame_count += 1

            rollout(
                scene,
                duration,
                start_world_mm=spawn,
                control_trace=commands,
                step_callback=replay_observe,
                frame_callback=frame,
            )
        report["video_frames"] = frame_count
    else:
        rollout(
            scene,
            duration,
            start_world_mm=spawn,
            control_trace=commands,
            step_callback=replay_observe,
        )
    if actual.hexdigest() != expected.hexdigest():
        raise ValueError("Open-loop replay diverged")
    report["replay_verified"] = True
    np.savez_compressed(
        output / "action-sequence.npz",
        controls=commands,
        spawn_world_mm=spawn,
        duration_s=duration,
        physics_dt_s=report["physics_dt_s"],
        state_sha256=report["state_sha256"],
        action_sha256=report["action_sha256"],
    )
    (output / "walk.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("route", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    record(args.scene.resolve(), args.route, args.output, args.duration, args.video)
