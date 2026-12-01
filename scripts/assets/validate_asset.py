"""Validate an imported apple in MuJoCo/Filament, with actual FlyGym fly scale.

Run with FlyGym on PYTHONPATH, on an allocated NVIDIA GPU. No FlyGym files are changed.
"""

import argparse
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer
import numpy as np
from PIL import Image


def scene(asset, lod, dynamic=False):
    manifest = json.loads((asset / "manifest.json").read_text())
    root = ET.fromstring((asset / f"{lod}.xml").read_text())
    for element in root.findall(".//*[@file]"):
        element.set("file", str((asset / element.get("file")).resolve()))
    ET.SubElement(root, "option", timestep=".0005", gravity="0 0 -9810")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", active="0")
    ET.SubElement(visual, "map", znear=".0001", zfar="20")
    world = root.find("worldbody")
    ET.SubElement(
        world,
        "geom",
        name="floor",
        type="plane",
        size="200 200 1",
        rgba=".24 .26 .28 1",
    )
    ET.SubElement(
        world,
        "light",
        name="key",
        pos="-120 -120 220",
        dir=".4 .5 -1",
        directional="true",
        intensity="80000",
        diffuse="1 .9 .75",
    )
    ET.SubElement(
        world,
        "camera",
        name="overview",
        pos="160 -260 145",
        xyaxes=".852 .524 0 -.164 .267 .95",
        fovy="38",
    )
    body = world.find("body")
    if dynamic:
        body.set("pos", "0 0 40")
        ET.SubElement(body, "freejoint")
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    return spec, manifest


def validate(asset, output):
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "asset": str(asset),
        "timing_scope": "render and synchronous RGB readback, no physics or scene update; 960x720; 5 warmup, 30 timed frames",
        "lods": {},
    }
    physics_reference = None
    for lod in ["high", "medium", "low"]:
        spec, manifest = scene(asset, lod, dynamic=True)
        model = spec.compile()
        data = mujoco.MjData(model)
        contacts = 0
        for _ in range(6000):
            mujoco.mj_step(model, data)
            assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
            contacts += data.ncon > 0
        assert contacts > 0 and abs(data.qpos[2]) < 3, (contacts, data.qpos)
        state = np.concatenate([data.qpos, data.qvel])
        if physics_reference is None:
            physics_reference = state.copy()
        else:
            np.testing.assert_allclose(state, physics_reference, atol=1e-10, rtol=0)

        assert model.geom(manifest["name"] + "_visual").contype == 0
        assert model.geom(manifest["name"] + "_collision").contype != 0
        report["lods"][lod] = {
            "collision_steps": int(contacts),
            "settled_base_height_mm": float(data.qpos[2]),
        }

        spec, _ = scene(asset, lod)
        from flygym.compose.fly import NeuroMechFly

        fly = NeuroMechFly()
        # Only this new demonstration scene attaches a fly; existing worlds remain untouched.
        spec.attach(
            fly.mjcf_root,
            prefix="scale_fly_",
            frame=spec.worldbody.add_frame(pos=[-60, -25, 1]),
        )
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        ctx = mjrf.Context(
            mjrf.ContextConfig(
                graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
                software_rendering=False,
            )
        )
        info = mujoco.MjrRendererInfo()
        ctx.get_renderer_info(info)
        assert str(info.backend) == "vulkan" and str(info.renderer) == "filament"
        r = renderer.Renderer(ctx)
        ms = model_scene.ModelScene(ctx, model, r.scene("scene"))
        rgb = np.empty((720, 960, 3), np.uint8)
        r.target("out", rgb)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = model.camera("overview").id
        view = renderer.View(
            scene="scene",
            target="out",
            camera=mujoco.mjv_camera2GLCamera(model, data, cam),
        )
        images = {}
        for label, color, intensity in [
            ("warm", [1, 0.85, 0.65], 80000),
            ("cool", [0.6, 0.8, 1], 80000),
            ("dim", [1, 0.85, 0.65], 20000),
        ]:
            ms.update(data)
            light = ms.get_light(model.light("key").id)
            light.set_color(color)
            light.set_intensity(intensity)
            for _ in range(5):
                r.render([view])
            timings = []
            for _ in range(30):
                start = time.perf_counter()
                r.render([view])
                timings.append(1000 * (time.perf_counter() - start))
            assert np.ptp(rgb) > 30
            images[label] = rgb.copy()
            Image.fromarray(rgb).save(output / f"{lod}-{label}.png")
            report["lods"][lod][label + "_median_ms"] = float(np.median(timings))
        report["lods"][lod]["lighting_rgb_differences"] = {
            name: float(np.abs(im.astype(float) - images["warm"].astype(float)).mean())
            for name, im in images.items()
            if name != "warm"
        }
        assert all(
            x > 0.1 for x in report["lods"][lod]["lighting_rgb_differences"].values()
        )
        report["lods"][lod]["triangles"] = manifest["lods"][lod]["triangles"]
        # Camera close-up keeps the fly at actual scale against the apple's surface.
        model.cam_pos[cam.fixedcamid] = [-105, -80, 40]
        target = np.array([-40, -15, 7.0])
        forward = target - model.cam_pos[cam.fixedcamid]
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        rotation = np.column_stack([right, up, -forward])
        mujoco.mju_mat2Quat(model.cam_quat[cam.fixedcamid], rotation.ravel())
        mujoco.mj_forward(model, data)
        view.camera = mujoco.mjv_camera2GLCamera(model, data, cam)
        ms.update(data)
        r.render([view])
        Image.fromarray(rgb).save(output / f"{lod}-fly-scale.png")
        if lod == "high":
            (output / "scene.xml").write_text(spec.to_xml())
        del ms, r, ctx
    baseline = np.asarray(Image.open(output / "high-warm.png")).astype(float)[
        190:590, 260:720
    ]
    report["lod_physics_check"] = (
        "Same collision parameters and matching final qpos/qvel at atol=1e-10 across LODs"
    )
    report["lod_comparison_crop_xyxy"] = [260, 190, 720, 590]
    for lod in ["high", "medium", "low"]:
        image = np.asarray(Image.open(output / f"{lod}-warm.png")).astype(float)[
            190:590, 260:720
        ]
        report["lods"][lod]["warm_crop_mae_vs_high_0_255"] = float(
            np.abs(image - baseline).mean()
        )
        report["lods"][lod]["visual_and_texture_bytes"] = sum(
            p.stat().st_size for p in (asset / lod).iterdir() if p.is_file()
        )
        Image.fromarray(image.astype(np.uint8)).save(output / f"{lod}-detail.png")
    (output / "validation.json").write_text(json.dumps(report, indent=2))
    cards = "".join(
        f'<figure><img width="480" src="{lod}-{light}.png"><figcaption>{lod} / {light}</figcaption></figure>'
        for lod in ["high", "medium", "low"]
        for light in ["warm", "cool", "dim", "fly-scale", "detail"]
    )
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Apple asset validation</title><style>body{background:#20252b;color:white;font:16px sans-serif}figure{display:inline-block}img{max-width:100%}</style><h1>Apple asset — Filament validation</h1><p>100 mm width; fly retains native dimensions. Ellipsoid collision proxy. <a href="validation.json">Measurements</a></p>'
        + cards
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asset", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    validate(args.asset.resolve(), args.output.resolve())
