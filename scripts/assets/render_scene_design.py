"""Render fixed stills and a camera-only fly-through; never step physics."""

import argparse
import json
from pathlib import Path
import time

import imageio_ffmpeg
import mujoco
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer
import numpy as np
from PIL import Image


def path_pose(path, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("Path fraction must be in [0,1]")
    index = next(
        (i for i in range(len(path) - 1) if fraction <= path[i + 1]["time_fraction"]),
        len(path) - 2,
    )
    a, b = path[index : index + 2]
    u = (fraction - a["time_fraction"]) / (b["time_fraction"] - a["time_fraction"])
    u = u * u * (3 - 2 * u)
    return tuple(
        (1 - u) * np.array(a[key]) + u * np.array(b[key])
        for key in ["pos_mm", "target_mm"]
    )


def set_pose(camera, position, target):
    forward = np.asarray(target) - position
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    camera.pos = position
    camera.forward = forward
    camera.up = np.cross(right, forward)
    return camera


def render_design(folder, seconds=12):
    if not np.isfinite(seconds) or not 0 < seconds <= 30:
        raise ValueError("Seconds must be in (0,30]")
    layout = json.loads((folder / "layout.json").read_text())
    model = mujoco.MjModel.from_xml_path(str(folder / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert model.nq == 0 and model.nu == 0, "Scene previews must contain no dynamic fly"
    assert not model.geom_contype.any() and not model.geom_conaffinity.any()
    errors = []
    for obj in layout["objects"]:
        g = model.geom(obj["id"] + "_visual").id
        mesh = int(model.geom_dataid[g])
        start = model.mesh_vertadr[mesh]
        end = start + model.mesh_vertnum[mesh]
        world = (
            model.mesh_vert[start:end] @ data.geom_xmat[g].reshape(3, 3).T
            + data.geom_xpos[g]
        )
        bounds = np.array([world.min(axis=0), world.max(axis=0)])
        error = float(np.max(abs(bounds - np.array(obj["bounds_xyz_mm"]))))
        errors.append(error)
        assert error < 0.02, (obj["id"], error, "Map/render mesh bounds disagree")
    context = mjrf.Context(
        mjrf.ContextConfig(
            graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN, software_rendering=False
        )
    )
    info = mujoco.MjrRendererInfo()
    context.get_renderer_info(info)
    assert str(info.backend) == "vulkan" and str(info.renderer) == "filament"
    render = renderer.Renderer(context)
    ms = model_scene.ModelScene(context, model, render.scene("scene"))
    ms.update(data)
    rgb = np.empty((1080, 1440, 3), np.uint8)
    render.target("out", rgb)
    render.context.set_clear_color(layout.get("clear_color", [0.65, 0.75, 0.85]))

    def camera_gl(name):
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = model.camera(name).id
        return mujoco.mjv_camera2GLCamera(model, data, camera)

    def capture(camera):
        render.render([renderer.View(scene="scene", target="out", camera=camera)])
        assert np.ptp(rgb) > 30

    for name in ["overview", "ground_view", "detail"]:
        for _ in range(3):
            capture(camera_gl(name))
        Image.fromarray(rgb).save(folder / f"{name}.png")
    writer = imageio_ffmpeg.write_frames(
        str(folder / "flythrough.mp4"),
        (1440, 1080),
        fps=30,
        codec="libx264",
        pix_fmt_in="rgb24",
        macro_block_size=2,
        output_params=["-crf", "19"],
    )
    writer.send(None)
    count = round(seconds * 30)
    start = time.perf_counter()
    try:
        for frame in range(count):
            position, target = path_pose(
                layout["camera_path"], frame / max(1, count - 1)
            )
            capture(set_pose(camera_gl("ground_view"), position, target))
            writer.send(rgb)
    finally:
        writer.close()
    assert data.time == 0, "Only the camera may move in scene previews"
    result = dict(
        renderer="Filament",
        backend="Vulkan",
        resolution=[1440, 1080],
        frames=count,
        duration_s=seconds,
        fly_present=False,
        physics_steps=0,
        max_map_render_bounds_error_mm=max(errors),
        render_and_encode_wall_s=time.perf_counter() - start,
        objects=len(layout["objects"]),
    )
    (folder / "render.json").write_text(json.dumps(result, indent=2))
    print(folder.name, json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    render_design(args.folder.resolve())
