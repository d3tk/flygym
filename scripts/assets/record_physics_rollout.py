"""Record live HybridController rollouts with synchronized contact evidence."""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import mujoco
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.assets.check_physics_scene_fly import rollout


def record(
    scene,
    spawn,
    duration,
    output,
    flex_initial=None,
    camera_offset=(-8, -11, 7),
    contact_overlay=False,
):
    if output.exists():
        raise FileExistsError(output)
    # Compare against the same fly and initial shell with fly–flex contact masked.
    control = []
    if flex_initial:
        baseline = rollout(
            scene,
            duration,
            approach_start_mm=spawn,
            flex_initial=flex_initial,
            flex_contact=False,
            frame_callback=lambda _m, data, _center, _hit: control.append(
                data.flexvert_xpos.copy()
            ),
        )
        if baseline["fly_flex_contact_steps"]:
            raise ValueError("Fly–flex contact leaked into the control")

    ctx = mjrf.Context(
        mjrf.ContextConfig(
            graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
            software_rendering=False,
        )
    )
    rgb = np.empty((720, 960, 3), dtype=np.uint8)
    render = renderer.Renderer(ctx)
    screen = render.scene("scene")
    render.target("rgb", rgb)
    font = ImageFont.load_default(size=21)
    state = None
    frame_count = 0
    flex_delta = []
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = output.with_name(output.stem + ".partial.mp4")
    if staged.exists():
        raise FileExistsError(staged)
    with imageio.get_writer(
        staged,
        fps=30,
        codec="libx264",
        macro_block_size=None,
        ffmpeg_log_level="error",
        output_params=["-crf", "18"],
    ) as writer:

        def frame(model, data, center, contact):
            nonlocal state, frame_count
            if state is None:
                if control:
                    model.flex_rgba[:, 3] = 0.55
                state = model_scene.ModelScene(ctx, model, screen)
            camera = mujoco.MjvCamera()
            camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
            camera.fixedcamid = model.camera("overview").id
            gl = mujoco.mjv_camera2GLCamera(model, data, camera)
            target = center + [2, 0, 0.2]
            position = target + camera_offset
            forward = target - position
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, [0, 0, 1])
            right /= np.linalg.norm(right)
            gl.pos = position
            gl.forward = forward
            gl.up = np.cross(right, forward)
            gl.frustum_far = 5000
            gl.frustum_near = 0.08
            gl.frustum_top = 0.48 * gl.frustum_near
            gl.frustum_bottom = -gl.frustum_top
            state.update(data)
            render.render([renderer.View(scene="scene", target="rgb", camera=gl)])
            if frame_count == 0 and np.ptp(rgb) <= 10:
                raise ValueError("Initial frame is blank")
            image = Image.fromarray(rgb)
            label = f"{frame_count / 30:.2f} s"
            if contact:
                label += "   |   Fly-object contact"
            if control:
                delta = float(
                    np.linalg.norm(
                        data.flexvert_xpos - control[frame_count], axis=1
                    ).max()
                )
                flex_delta.append(delta)
                label += (
                    f"   |   Shell delta {delta:.3f} mm   |   Translucent shell view"
                )
            draw = ImageDraw.Draw(image)
            if contact_overlay:
                for point in data.contact:
                    if point.efc_address < 0 or min(point.geom) < 0:
                        continue
                    names = [model.geom(i).name for i in point.geom]
                    if not any(name.startswith("walker/") for name in names) or not any(
                        name.startswith("demo_leaf_collision_") for name in names
                    ):
                        continue
                    relative = point.pos - position
                    depth = relative @ forward
                    if depth > 0:
                        scale = 360 / (0.48 * depth)
                        x, y = (
                            480 + scale * (relative @ right),
                            360 - scale * (relative @ gl.up),
                        )
                        draw.ellipse(
                            [x - 5, y - 5, x + 5, y + 5],
                            fill="#ffbf21",
                            outline="black",
                        )
                label += "   |   Leaf contact points"
            draw.rounded_rectangle(
                [13, 13, 13 + draw.textlength(label, font=font) + 24, 52],
                radius=7,
                fill="#161b20",
            )
            draw.text((25, 21), label, font=font, fill="white")
            writer.append_data(np.asarray(image))
            frame_count += 1

        report = rollout(
            scene,
            duration,
            frame_callback=frame,
            approach_start_mm=spawn,
            flex_initial=flex_initial,
        )
    if control:
        if (
            not report["fly_flex_contact_steps"]
            or report["peak_flex_normal_force"] <= 0
            or max(flex_delta) <= 0.005
        ):
            raise ValueError(
                f"No measurable fly-driven shell motion: {report}; displacement {max(flex_delta):.4g} mm"
            )
        report["max_shell_displacement_vs_no_fly_contact_mm"] = max(flex_delta)
        report["control_fly_flex_contact_steps"] = baseline["fly_flex_contact_steps"]
    report["video_frames"] = frame_count
    report["video_fps"] = 30
    staged.rename(output)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--spawn", nargs=3, required=True, type=float)
    parser.add_argument("--duration", default=1.5, type=float)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flex-initial", type=Path)
    parser.add_argument("--camera-offset", nargs=3, type=float, default=(-8, -11, 7))
    parser.add_argument("--contact-overlay", action="store_true")
    args = parser.parse_args()
    record(
        args.scene.resolve(),
        args.spawn,
        args.duration,
        args.output,
        args.flex_initial,
        args.camera_offset,
        args.contact_overlay,
    )
