"""Measure one renderer per process on the Filament POC scene (NVIDIA/Linux).

MUJOCO_GL=egl python scripts/benchmark_poc_renderers.py classic --output NEW.json
Run modes in separate processes on an exclusively allocated GPU.
"""

import argparse
import json
from pathlib import Path
import resource
import tempfile
import threading
import time

import mujoco
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer
import numpy as np

from filament_poc import gpu_memory, make_assets


def run(mode, output):
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory() as root:
        model = mujoco.MjModel.from_xml_path(str(make_assets(Path(root))))
        data = mujoco.MjData(model)
        for _ in range(3000):
            mujoco.mj_step(model, data)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = model.camera("fixed").id
        baseline = gpu_memory()
        samples = [baseline]
        errors = []
        stop = threading.Event()

        def sample():
            try:
                while not stop.wait(0.1):
                    samples.append(gpu_memory())
            except Exception as exc:
                errors.append(str(exc))

        worker = threading.Thread(target=sample, daemon=True)
        worker.start()
        try:
            if mode == "filament":
                ctx = mjrf.Context(
                    mjrf.ContextConfig(
                        graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
                        software_rendering=False,
                    )
                )
                info = mujoco.MjrRendererInfo()
                ctx.get_renderer_info(info)
                identity = {
                    "backend": str(info.backend),
                    "renderer": str(info.renderer),
                }
                assert identity == {"backend": "vulkan", "renderer": "filament"}
                r = renderer.Renderer(ctx)
                ms = model_scene.ModelScene(ctx, model, r.scene("scene"))
                pixels = np.empty((480, 640, 3), np.uint8)
                r.target("rgb", pixels)
                view = renderer.View(
                    scene="scene",
                    target="rgb",
                    camera=mujoco.mjv_camera2GLCamera(model, data, cam),
                )

                def draw():
                    ms.update(data)
                    r.render([view])
                    return pixels
            else:
                r = mujoco.Renderer(model, height=480, width=640)
                identity = {
                    "backend": "OpenGL/EGL",
                    "renderer": "classic mujoco.Renderer",
                }

                def draw():
                    r.update_scene(data, camera=cam)
                    return r.render()

            frozen = data.qpos.copy()
            for _ in range(100):
                pixels = draw()
            assert pixels.shape == (480, 640, 3) and pixels.dtype == np.uint8
            assert np.ptp(pixels) > 30
            elapsed = []
            for _ in range(500):
                start = time.perf_counter()
                draw()
                elapsed.append(1000 * (time.perf_counter() - start))
            np.testing.assert_array_equal(data.qpos, frozen)
            samples.append(gpu_memory())
            assert not errors, errors
            report = {
                "mode": mode,
                "mujoco": mujoco.__version__,
                "identity": identity,
                "warmup_frames": 100,
                "measured_frames": 500,
                "timing_scope": "scene update + render + synchronous RGB readback; no physics",
                "resolution": [640, 480],
                "median_ms": float(np.median(elapsed)),
                "p95_ms": float(np.percentile(elapsed, 95)),
                "vram_baseline_mib": baseline,
                "vram_peak_mib": np.max(samples, axis=0).tolist(),
                "vram_scope": "whole exclusive GPU, observed ~100ms samples plus nvidia-smi overhead",
                "host_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                / 1024,
                "elapsed_ms": elapsed,
                "vram_samples_mib": samples,
            }
            output.write_text(json.dumps(report, indent=2))
            print(
                mode,
                report["median_ms"],
                report["p95_ms"],
                report["vram_peak_mib"],
                flush=True,
            )
        finally:
            stop.set()
            worker.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["classic", "filament"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.mode, args.output)
