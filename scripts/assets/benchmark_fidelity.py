"""Benchmark reference apple fidelity in fresh GPU processes.

From the repo root: python -m scripts.assets.benchmark_fidelity ASSET --mesh high
--texture low --copies 1 --output NEW.json
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import resource
import threading
import time
import xml.etree.ElementTree as ET

import mujoco
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer
import numpy as np
from PIL import Image

from scripts.assets.validate_asset import scene
from scripts.filament_poc import gpu_memory


def make_model(asset, mesh, texture, copies):
    if copies not in [1, 100]:
        raise ValueError("copies must be 1 or 100")
    spec, manifest = scene(asset, mesh)
    root = ET.fromstring(spec.to_xml())
    for role in manifest["maps"]:
        tex = root.find(f"./asset/texture[@name='{manifest['name']}_{role}']")
        tex.set("file", str((asset / texture / f"{role}.png").resolve(strict=True)))
    if copies == 100:
        world = root.find("worldbody")
        body = world.find("body")
        world.remove(body)
        for i in range(100):
            clone = copy.deepcopy(body)
            clone.set("name", f"apple_{i}")
            clone.set("pos", f"{(i % 10 - 4.5) * 120} {(i // 10 - 4.5) * 120} 0")
            for geom in clone.findall("geom"):
                geom.set("name", geom.get("name") + f"_{i}")
            world.append(clone)
        world.find("geom[@name='floor']").set("size", "2000 2000 1")
        camera = world.find("camera[@name='overview']")
        pos = np.array([1000.0, -1700.0, 1300.0])
        forward = np.array([0.0, 0.0, 20.0]) - pos
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        camera.attrib.pop("quat", None)
        camera.set("pos", " ".join(map(str, pos)))
        camera.set("xyaxes", " ".join(map(str, [*right, *up])))
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert model.nmesh == 1 and model.ntex == 3
    assert model.ngeom == 2 * copies + 1
    return model


def run(asset, mesh, texture, copies, output):
    if output.exists() or output.with_suffix(".png").exists():
        raise FileExistsError(output)
    model = make_model(asset, mesh, texture, copies)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    baseline = gpu_memory()
    samples = [baseline]
    stop = threading.Event()
    errors = []

    def sample():
        try:
            while not stop.wait(0.1):
                samples.append(gpu_memory())
        except Exception as exc:
            errors.append(str(exc))

    worker = threading.Thread(target=sample, daemon=True)
    worker.start()
    try:
        ctx = mjrf.Context(
            mjrf.ContextConfig(
                graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
                software_rendering=False,
            )
        )
        identity = mujoco.MjrRendererInfo()
        ctx.get_renderer_info(identity)
        assert (
            str(identity.backend) == "vulkan" and str(identity.renderer) == "filament"
        )
        r = renderer.Renderer(ctx)
        ms = model_scene.ModelScene(ctx, model, r.scene("scene"))
        pixels = np.empty((720, 960, 3), np.uint8)
        r.target("out", pixels)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = model.camera("overview").id
        view = renderer.View(
            scene="scene",
            target="out",
            camera=mujoco.mjv_camera2GLCamera(model, data, cam),
        )

        def draw():
            ms.update(data)
            r.render([view])

        for _ in range(100):
            draw()
        assert np.ptp(pixels) > 30
        resident = gpu_memory()
        elapsed = []
        for _ in range(500):
            start = time.perf_counter()
            draw()
            elapsed.append(1000 * (time.perf_counter() - start))
        final = gpu_memory()
        samples.append(final)
        Image.fromarray(pixels).save(output.with_suffix(".png"))
        assert not errors, errors
        report = {
            "mesh_lod": mesh,
            "texture_lod": texture,
            "copies": copies,
            "resolution": [960, 720],
            "mujoco": mujoco.__version__,
            "warmup_frames": 100,
            "measured_frames": 500,
            "timing_scope": "ModelScene update + render + synchronous RGB readback, no physics/encoding",
            "median_ms": float(np.median(elapsed)),
            "p95_ms": float(np.percentile(elapsed, 95)),
            "frames_per_second": 1000 / float(np.mean(elapsed)),
            "vram_baseline_mib": baseline,
            "vram_after_warmup_mib": resident,
            "vram_after_timing_mib": final,
            "vram_peak_observed_mib": np.max(samples, axis=0).tolist(),
            "vram_scope": "Whole exclusive GPU; ~100ms samples plus nvidia-smi overhead; observed peak, not allocator-exact",
            "host_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1024,
            "shared_model_assets": {"nmesh": model.nmesh, "ntex": model.ntex},
            "asset_manifest_sha256": hashlib.sha256(
                (asset / "manifest.json").read_bytes()
            ).hexdigest(),
            "elapsed_ms": elapsed,
            "vram_samples_mib": samples,
        }
        output.write_text(json.dumps(report, indent=2))
        print(
            mesh,
            texture,
            copies,
            report["median_ms"],
            report["frames_per_second"],
            resident,
            flush=True,
        )
    finally:
        stop.set()
        worker.join()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("asset", type=Path)
    p.add_argument("--mesh", choices=["high", "medium", "low"], required=True)
    p.add_argument("--texture", choices=["high", "medium", "low"], required=True)
    p.add_argument("--copies", type=int, choices=[1, 100], required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.asset.resolve(), args.mesh, args.texture, args.copies, args.output)
