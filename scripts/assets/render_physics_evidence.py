"""Render scene, elastic leaf and asset collider diagnostics with Filament Vulkan."""

import argparse
import json
from pathlib import Path
import time

import mujoco
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer
import numpy as np
from PIL import Image
import yaml


def asset_spec(bundle, overlay=False, close=False):
    manifest = yaml.safe_load((bundle / "manifest.yaml").read_text())
    method = manifest["collision"]["selected_baseline"]
    spec = mujoco.MjSpec.from_file(str(bundle / f"{method}-static.xml"))
    spec.meshdir = spec.texturedir = str(bundle)
    dims = np.asarray(manifest["geometry"]["dimensions_mm"])
    center = np.array([0, 0, dims[2] * 0.5])
    scale = dims.max()
    if overlay:
        for geom in spec.geoms:
            if "_collision" in geom.name:
                geom.rgba = [0.12, 0.78, 0.95, 0.55]
                geom.group = 0
    if close:
        center = np.array([0, -dims[1] / 2, 1])
        scale = 9
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            name="three_mm_marker",
            size=[1.5, 0.13, 0.05],
            pos=center + [0, -1, -0.6],
            rgba=[1, 0.15, 0.1, 1],
        )
    spec.worldbody.add_light(
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        pos=[0, 0, scale],
        dir=[0.4, 0.5, -1],
        intensity=80000,
    )
    spec.worldbody.add_camera(
        name="overview",
        pos=center + scale * np.array([0.3, -1.4, 0.8]),
        xyaxes=[0.978, 0.21, 0, -0.10, 0.46, 0.88],
        fovy=48,
    )
    spec.visual.map.znear = 0.0001
    spec.visual.map.zfar = 30
    return spec


def capture(context, spec, output, deformation=None):
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return capture_state(context, model, data, output, deformation)


def capture_state(context, model, data, output, deformation=None):
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
    camera.fixedcamid = model.camera("overview").id
    render = renderer.Renderer(context)
    scene = model_scene.ModelScene(context, model, render.scene("scene"))
    rgb = np.empty((720, 960, 3), np.uint8)
    render.target("rgb", rgb)
    gl = mujoco.mjv_camera2GLCamera(model, data, camera)
    gl.frustum_far = max(5000, gl.frustum_far)
    view = renderer.View(scene="scene", target="rgb", camera=gl)
    if deformation is not None:
        import imageio.v2 as imageio

        tip = model.body(f"elastic_leaf_{deformation['tip_vertex']}").id
        with imageio.get_writer(
            output.with_suffix(".mp4"), fps=30, codec="libx264"
        ) as video:
            for frame in range(255):
                data.xfrc_applied[tip, 2] = -1250 * max(0, 1 - abs(frame - 138) / 18)
                mujoco.mj_step(model, data, nstep=round(1 / (30 * model.opt.timestep)))
                scene.update(data)
                render.render([view])
                video.append_data(rgb.copy())
    scene.update(data)
    for _ in range(5):
        render.render([view])
    durations = []
    for _ in range(20):
        start = time.perf_counter()
        render.render([view])
        durations.append(time.perf_counter() - start)
    if np.ptp(rgb) <= 10:
        raise ValueError(f"Blank or near-constant render: {output}")
    Image.fromarray(rgb).save(output)
    return 1000 * float(np.median(durations))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--scene", type=Path, action="append", default=[])
    parser.add_argument("--deformation", type=Path)
    parser.add_argument(
        "--fly-scene", type=Path, help="Render the fly in a controlled asset contact"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fly-approach-start-mm", nargs=3, type=float)
    parser.add_argument("--fly-duration", type=float, default=0.25)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    context = mjrf.Context(
        mjrf.ContextConfig(
            graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
            software_rendering=False,
        )
    )
    info = mujoco.MjrRendererInfo()
    context.get_renderer_info(info)
    if str(info.backend) != "vulkan" or str(info.renderer) != "filament":
        raise ValueError("Expected Filament Vulkan")
    timings = {}
    if args.library:
        for bundle in sorted(args.library.resolve().iterdir()):
            if (bundle / "manifest.yaml").is_file():
                for view in ("shaded", "overlay", "fly-scale"):
                    name = f"{bundle.name}-{view}"
                    timings[name] = capture(
                        context,
                        asset_spec(bundle, view == "overlay", view == "fly-scale"),
                        args.output / f"{name}.png",
                    )
    for path in args.scene:
        spec = mujoco.MjSpec.from_file(str(path / "scene.xml"))
        timings[path.name] = capture(context, spec, args.output / f"{path.name}.png")
    if args.deformation:
        path = args.deformation
        spec = mujoco.MjSpec.from_file(str(path / "scene.xml"))
        metrics = json.loads((path / "deformation.json").read_text())
        timings[path.name] = capture(
            context, spec, args.output / f"{path.name}.png", metrics
        )
    if args.fly_scene:
        from scripts.assets.check_physics_scene_fly import rollout

        fly_report = rollout(
            args.fly_scene.resolve(),
            duration=args.fly_duration,
            snapshot=args.output / "fly-contact.png",
            approach_start_mm=args.fly_approach_start_mm,
        )
        (args.output / "fly-contact.json").write_text(
            json.dumps(fly_report, indent=2) + "\n"
        )
    (args.output / "render-timings.json").write_text(
        json.dumps(
            {
                "renderer": str(info.renderer),
                "backend": str(info.backend),
                "render_and_readback_median_ms": timings,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
