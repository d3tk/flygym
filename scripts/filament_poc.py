"""Standalone MuJoCo 4.0.1 Filament experiment; no FlyGym imports or changes.

Run on an allocated NVIDIA GPU: python scripts/filament_poc.py --output DIR
Assets use SI metres, kilograms, seconds. RGB timing includes synchronous readback.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import imageio_ffmpeg
import mujoco
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer
import numpy as np
from PIL import Image, ImageDraw


def make_assets(root):
    """Generate a UV-mapped 60 mm fruit mesh and a reproducible colour texture."""
    root.mkdir(parents=True, exist_ok=True)
    lines = []
    rows, cols = 32, 64
    for j in range(rows + 1):
        theta = np.pi * j / rows
        for i in range(cols + 1):
            phi = 2 * np.pi * i / cols
            radius = (
                0.03 * np.sin(theta) * (1 + 0.045 * np.cos(5 * phi) * np.sin(theta))
            )
            lines.append(
                f"v {radius * np.cos(phi):.9f} {radius * np.sin(phi):.9f} {0.028 * np.cos(theta):.9f}"
            )
            lines.append(f"vt {i / cols:.8f} {1 - j / rows:.8f}")
    for j in range(rows):
        for i in range(cols):
            a = j * (cols + 1) + i + 1
            b = a + cols + 1
            # Avoid degenerate triangles at the poles; retain the UV seam.
            for face in (
                [(a, b, b + 1)]
                if j == 0
                else [(a, b + 1, a + 1)]
                if j == rows - 1
                else [(a, b, b + 1), (a, b + 1, a + 1)]
            ):
                lines.append("f " + " ".join(f"{v}/{v}" for v in face))
    (root / "fruit.obj").write_text("\n".join(lines) + "\n")
    y, x = np.mgrid[0:256, 0:512]
    stripe = 0.5 + 0.5 * np.sin(x * 0.10 + 3 * np.sin(y * 0.025))
    noise = np.random.default_rng(12).normal(0, 3, x.shape)
    texture = np.stack(
        [
            170 + 55 * stripe + noise,
            25 + 65 * (1 - stripe) + noise,
            12 + 12 * (1 - stripe) + noise,
        ],
        axis=-1,
    )
    Image.fromarray(np.clip(texture, 0, 255).astype(np.uint8)).save(root / "fruit.png")
    xml = """<mujoco model="filament_fruit_si">
  <compiler angle="radian"/>
  <option timestep="0.001" gravity="0 0 -9.81"/>
  <visual><headlight active="0"/><map znear="0.001" zfar="10"/></visual>
  <asset>
    <mesh name="fruit" file="fruit.obj"/>
    <texture name="skin" type="2d" file="fruit.png"/>
    <material name="skin" texture="skin" roughness="0.35" metallic="0"/>
    <material name="floor" rgba="0.32 0.35 0.38 1" roughness="0.8"/>
  </asset>
  <worldbody>
    <light name="key" pos="-0.12 -0.12 0.22" dir="0.4 0.5 -1" directional="true" intensity="80000" diffuse="1 0.9 0.75"/>
    <camera name="fixed" pos="0.15 -0.22 0.13" xyaxes="0.826 0.563 0 -0.202 0.296 0.934" fovy="38"/>
    <geom name="ground" type="plane" size="0.3 0.3 0.01" material="floor"/>
    <body name="fruit" pos="0 0 0.11">
      <freejoint/>
      <geom name="visual" type="mesh" mesh="fruit" material="skin" contype="0" conaffinity="0" mass="0" group="1"/>
      <geom name="collision" type="ellipsoid" size="0.03 0.03 0.028" mass="0.08" rgba="0 0 0 0" group="3"/>
    </body>
  </worldbody>
</mujoco>"""
    (root / "scene.xml").write_text(xml)
    return root / "scene.xml"


def gpu_memory():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [int(v) for v in result.stdout.splitlines()]


def comparison_frame(filament, classic):
    assert filament.shape == classic.shape == (480, 640, 3)
    paired = Image.new("RGB", (1280, 508))
    paired.paste(Image.fromarray(filament), (0, 28))
    paired.paste(Image.fromarray(classic), (640, 28))
    draw = ImageDraw.Draw(paired)
    draw.text((12, 8), "Filament / Vulkan", fill="white")
    draw.text((652, 8), "Classic MuJoCo / OpenGL", fill="white")
    return np.asarray(paired)


def write_video(path, frames):
    frames = np.stack(frames)
    height, width = frames.shape[1:3]
    result = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            "40",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        input=frames.tobytes(),
        capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode())


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    scene_path = make_assets(output / "assets")
    model = mujoco.MjModel.from_xml_path(str(scene_path.resolve()))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert model.geom("visual").contype == 0 and model.geom("collision").contype != 0
    mesh = model.mesh_vert
    extent = np.ptp(mesh, axis=0)
    assert np.all((extent > 0.05) & (extent < 0.065)), extent

    samples = [(time.time(), gpu_memory())]
    stop = threading.Event()

    def sample():
        while not stop.wait(0.1):
            samples.append((time.time(), gpu_memory()))

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        ctx = mjrf.Context(
            mjrf.ContextConfig(
                graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
                software_rendering=False,
            )
        )
        info = mujoco.MjrRendererInfo()
        ctx.get_renderer_info(info)
        identity = {"backend": str(info.backend), "renderer": str(info.renderer)}
        print(identity, flush=True)
        assert identity == {"backend": "vulkan", "renderer": "filament"}, identity
        (output / "nvidia-smi.txt").write_text(
            subprocess.run(
                ["nvidia-smi"], check=True, capture_output=True, text=True
            ).stdout
        )
        r = renderer.Renderer(ctx)
        ms = model_scene.ModelScene(ctx, model, r.scene("scene"))
        pixels = np.empty((480, 640, 3), dtype=np.uint8)
        r.target("rgb", pixels)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = model.camera("fixed").id
        view = renderer.View(
            scene="scene",
            target="rgb",
            camera=mujoco.mjv_camera2GLCamera(model, data, cam),
        )

        def capture():
            ms.update(data)
            r.render([view])
            assert pixels.shape == (480, 640, 3) and pixels.dtype == np.uint8
            assert np.ptp(pixels) > 30, "Blank image"
            return pixels.copy()

        classic = mujoco.Renderer(model, height=480, width=640)
        frames, classic_frames, trace, contact_steps = [], [], [], 0
        initial_z = float(data.qpos[2])
        for step in range(3000):
            mujoco.mj_step(model, data)
            assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
            contact_steps += int(data.ncon > 0)
            if step % 25 == 0:
                trace.append([float(data.time), *data.qpos.tolist(), int(data.ncon)])
                frozen_qpos = data.qpos.copy()
                frames.append(capture())
                classic.update_scene(data, camera=cam)
                classic_frames.append(classic.render().copy())
                np.testing.assert_array_equal(data.qpos, frozen_qpos)
        classic.close()
        final_z = float(data.qpos[2])
        assert (
            contact_steps > 0 and 0.025 < final_z < 0.032 and initial_z - final_z > 0.07
        )
        Image.fromarray(frames[0]).save(output / "drop-start.png")
        Image.fromarray(frames[-1]).save(output / "drop-settled.png")
        # Lossless RGB frames are the source of the optional MP4, not screenshots.
        np.save(output / "drop-rgb.npy", np.stack(frames))
        np.savetxt(
            output / "trajectory.csv",
            trace,
            delimiter=",",
            header="time,x,y,z,qw,qx,qy,qz,ncon",
            comments="",
        )
        np.save(output / "classic-drop-rgb.npy", np.stack(classic_frames))
        paired = [
            comparison_frame(a, b) for a, b in zip(frames, classic_frames, strict=True)
        ]
        write_video(output / "drop.mp4", frames)
        write_video(output / "classic-drop.mp4", classic_frames)
        write_video(output / "comparison.mp4", paired)
        Image.fromarray(paired[-1]).save(output / "comparison-settled.png")

        frozen = data.qpos.copy()
        visual = ms.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, model.geom("visual").id)
        material = visual.get_material()
        light = ms.get_light(0)
        variants = [
            ("warm-glossy", [1, 0.85, 0.65], 80000, 0.15, 0),
            ("cool-glossy", [0.55, 0.75, 1], 80000, 0.15, 0),
            ("dim-glossy", [1, 0.85, 0.65], 20000, 0.15, 0),
            ("warm-matte", [1, 0.85, 0.65], 80000, 0.95, 0),
            ("warm-metallic", [1, 0.85, 0.65], 80000, 0.15, 1),
        ]
        images, timings = {}, {}
        for name, color, intensity, roughness, metallic in variants:
            ms.update(data)
            light.set_color(color)
            light.set_intensity(intensity)
            material.roughness = roughness
            material.metallic = metallic
            visual.set_material(material)
            # ModelScene.update overwrites light/material overrides; render frozen scene directly.
            for _ in range(5):
                r.render([view])
            elapsed = []
            for _ in range(30):
                start = time.perf_counter()
                r.render([view])
                elapsed.append((time.perf_counter() - start) * 1000)
            images[name] = pixels.copy()
            Image.fromarray(pixels).save(output / f"{name}.png")
            timings[name] = {
                "median_ms": float(np.median(elapsed)),
                "p95_ms": float(np.percentile(elapsed, 95)),
            }
        np.testing.assert_array_equal(data.qpos, frozen)
        np.save(output / "lighting-rgb.npy", np.stack(list(images.values())))
        baseline = images["warm-glossy"].astype(float)
        differences = {
            name: float(np.abs(im.astype(float) - baseline).mean())
            for name, im in images.items()
            if name != "warm-glossy"
        }
        assert all(value > 0.1 for value in differences.values()), differences
        samples.append((time.time(), gpu_memory()))
        report = {
            "mujoco": mujoco.__version__,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "renderer": identity,
            "pid": os.getpid(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "units": "metres, kg, seconds",
            "comparison": {
                "duration_s": 3,
                "fps": 40,
                "frames": len(frames),
                "physics": "Single simulation; both renderers receive identical MjData states and fixed camera",
                "appearance": "Same model/material/light settings; renderer lighting models differ, not photometrically matched",
            },
            "mesh_extent_m": extent.tolist(),
            "object_mass_kg": float(model.body_mass[1]),
            "collision": {
                "contact_steps": contact_steps,
                "initial_z_m": initial_z,
                "final_z_m": final_z,
            },
            "lighting_variants": variants,
            "mean_absolute_rgb_difference_0_255": differences,
            "timing_includes": "Filament render + synchronous RGB readback, 5 warmup / 30 measured frames, 640x480",
            "timing": timings,
            "vram_scope": "whole allocated GPU including both renderer contexts; observed samples at ~100ms plus nvidia-smi overhead",
            "vram_baseline_mib": samples[0][1],
            "vram_peak_mib": np.max([s[1] for s in samples], axis=0).tolist(),
            "vram_samples": samples,
            "sha256": {
                str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [
                    scene_path,
                    *scene_path.parent.glob("*.obj"),
                    *scene_path.parent.glob("*.png"),
                    Path(__file__),
                ]
                if p.is_relative_to(output)
            },
        }
        (output / "metrics.json").write_text(json.dumps(report, indent=2))
        cards = "".join(
            f'<figure><img src="{name}.png" width="640"><figcaption>{name}</figcaption></figure>'
            for name in images
        )
        (output / "index.html").write_text(
            '<!doctype html><meta charset="utf-8"><title>Filament proof of concept</title>'
            "<style>body{background:#20252b;color:#eee;font:17px sans-serif;max-width:1300px;margin:30px auto}"
            "figure{display:inline-block;margin:10px}img,video{max-width:100%}</style>"
            "<h1>MuJoCo 4.0.1 — headless Filament</h1>"
            "<p>Standalone 60 mm textured fruit, 80 g; separate ellipsoid collision geometry. "
            "Filament/Vulkan versus classic OpenGL, NVIDIA A40. Both drop views share physics states and camera. Lighting comparisons share one frozen pose.</p>"
            '<video src="comparison.mp4" controls loop width="1280"></video><p><a href="drop.mp4">Filament video</a> · <a href="classic-drop.mp4">Classic video</a></p>'
            '<p><a href="metrics.json">Measurements and provenance</a> · '
            '<a href="trajectory.csv">Physics trace</a> · '
            '<a href="lighting-rgb.npy">Lighting RGB arrays</a> · '
            '<a href="drop-rgb.npy">Drop RGB arrays</a></p>' + cards
        )
        print(
            json.dumps(
                {k: report[k] for k in ["collision", "timing", "vram_peak_mib"]},
                indent=2,
            ),
            flush=True,
        )
    finally:
        stop.set()
        sampler.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New output directory (must not exist)",
    )
    run(parser.parse_args().output)
