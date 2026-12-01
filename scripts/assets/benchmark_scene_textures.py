"""Prepare texture-only scene variants, then benchmark one variant per process."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import threading
import time
import xml.etree.ElementTree as ET

import mujoco
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer
import numpy as np
from PIL import Image

from scripts.assets.render_scene_design import path_pose, set_pose
from scripts.filament_poc import gpu_memory


LEVELS = [0, 256, 512, 1024, 2048]


def resize_map(source, destination, size, normal=False, *, preserve_native=False):
    image = Image.open(source).convert("RGB")
    original_size = image.size
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    if normal and (image.size != original_size or not preserve_native):
        values = np.asarray(image).astype(float) / 127.5 - 1
        values /= np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-8)
        image = Image.fromarray(np.clip((values + 1) * 127.5, 0, 255).astype(np.uint8))
    image.save(destination)
    return list(image.size)


def prepare(scene, sources, output, levels=LEVELS, *, preserve_native=False):
    """Sources maps texture names to highest available map paths; never upscale."""
    output.mkdir(parents=True, exist_ok=False)
    original = ET.parse(scene / "scene.xml").getroot()
    assert not original.findall("include"), "Resolve includes before benchmarking"
    roles = {
        layer.get("texture"): layer.get("role")
        for layer in original.findall("./asset/material/layer")
    }
    records = []
    for size in levels:
        folder = output / str(size)
        folder.mkdir()
        root = ET.fromstring(ET.tostring(original))
        assets = root.find("asset")
        maps = []
        for material in assets.findall("material"):
            if size == 0:
                for layer in material.findall("layer"):
                    source = Path(sources[layer.get("texture")])
                    pixels = (
                        np.asarray(Image.open(source).convert("RGB"), dtype=float) / 255
                    )
                    if layer.get("role") == "rgb":
                        linear = np.where(
                            pixels <= 0.04045,
                            pixels / 12.92,
                            ((pixels + 0.055) / 1.055) ** 2.4,
                        )
                        color = linear.mean(axis=(0, 1))
                        factor = np.fromstring(material.get("rgba", "1 1 1 1"), sep=" ")
                        factor_rgb = np.where(
                            factor[:3] <= 0.04045,
                            factor[:3] / 12.92,
                            ((factor[:3] + 0.055) / 1.055) ** 2.4,
                        )
                        color *= factor_rgb
                        # MuJoCo material colors are sRGB; avoid decoding the mean twice.
                        color = np.where(
                            color <= 0.0031308,
                            color * 12.92,
                            1.055 * color ** (1 / 2.4) - 0.055,
                        )
                        material.set("rgba", " ".join(map(str, [*color, factor[3]])))
                    elif layer.get("role") == "roughness":
                        material.set(
                            "roughness",
                            str(
                                float(material.get("roughness", 1))
                                * float(pixels[:, :, 0].mean())
                            ),
                        )
                    material.remove(layer)
        for texture in assets.findall("texture"):
            if texture.get("name") not in roles:
                # Keep the fixed image-based lighting cube at every quality level.
                if texture.get("file"):
                    texture.set(
                        "file", str((scene / texture.get("file")).resolve(strict=True))
                    )
                continue
            if size == 0:
                assets.remove(texture)
                continue
            name = texture.get("name")
            source = Path(sources[name]).resolve(strict=True)
            dest = folder / (name + ".png")
            dims = resize_map(
                source,
                dest,
                size,
                roles[name] == "normal",
                preserve_native=preserve_native,
            )
            texture.set("file", str(dest.resolve()))
            maps.append(
                dict(
                    name=name,
                    role=roles[name],
                    size=dims,
                    source=str(source),
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    png_bytes=dest.stat().st_size,
                )
            )
        for mesh in assets.findall("mesh"):
            if mesh.get("file"):
                mesh.set("file", str((scene / mesh.get("file")).resolve(strict=True)))
        xml = folder / "scene.xml"
        ET.ElementTree(root).write(xml)
        records.append(
            dict(
                cap_px=size,
                surface_maps=maps,
                map_pixels=sum(m["size"][0] * m["size"][1] for m in maps),
                png_bytes=sum(m["png_bytes"] for m in maps),
            )
        )
    (output / "textures.json").write_text(json.dumps(records, indent=2))
    if (scene / "layout.json").exists():
        (output / "layout.json").write_text((scene / "layout.json").read_text())


def run(variant, output, frames=300, warmup=60):
    if output.exists() or output.with_suffix(".png").exists():
        raise FileExistsError(output)
    layout = json.loads((variant.parent / "layout.json").read_text())
    baseline = gpu_memory()
    assert len(baseline) == 1, "Use one exclusive GPU"
    samples = []
    monitor = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.current.graphics,clocks.current.memory",
            "--format=csv,noheader,nounits",
            "--loop-ms=250",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    errors = []

    def collect():
        for line in monitor.stdout:
            try:
                samples.append(
                    [time.perf_counter(), *[float(v.strip()) for v in line.split(",")]]
                )
            except ValueError:
                errors.append(line.strip())

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    try:
        start = time.perf_counter()
        model = mujoco.MjModel.from_xml_path(str((variant / "scene.xml").resolve()))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        load_s = time.perf_counter() - start
        assert model.nq == model.nu == 0
        start = time.perf_counter()
        context = mjrf.Context(
            mjrf.ContextConfig(
                graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
                software_rendering=False,
            )
        )
        identity = mujoco.MjrRendererInfo()
        context.get_renderer_info(identity)
        assert (
            str(identity.backend) == "vulkan" and str(identity.renderer) == "filament"
        )
        render = renderer.Renderer(context)
        ms = model_scene.ModelScene(context, model, render.scene("scene"))
        rgb = np.empty((1080, 1440, 3), np.uint8)
        target_buffer = render.target("out", rgb)
        context.set_clear_color(layout.get("clear_color", [0.65, 0.75, 0.85]))
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = model.camera("ground_view").id
        gl = mujoco.mjv_camera2GLCamera(model, data, camera)
        view = renderer.View(scene="scene", target="out", camera=gl)

        request = mjrf.RenderRequest()
        request.scene = render.scene("scene")
        request.target = target_buffer
        request.viewport.width = 1440
        request.viewport.height = 1080
        read = mjrf.ReadRequest(target=target_buffer)
        read.set_buffer(rgb)
        stats = mjrf.FrameStats()

        def draw(fraction):
            start_update = time.perf_counter()
            position, target = path_pose(layout["camera_path"], fraction)
            set_pose(gl, position, target)
            ms.update(data)
            request.camera = render._to_mjrf_camera(gl)
            start_render = time.perf_counter()
            frame = context.render([request], [read])
            context.wait_for_frame(frame)
            return frame, (start_render - start_update) * 1000

        draw(0)
        first_frame_s = time.perf_counter() - start
        for i in range(warmup):
            draw(i / max(1, warmup - 1))
        resident = gpu_memory()[0]
        begin = time.perf_counter()
        elapsed = []
        gpu_elapsed = []
        cpu_elapsed = []
        update_elapsed = []
        for i in range(frames):
            start = time.perf_counter()
            cpu_start = time.process_time()
            frame, update_ms = draw(i / max(1, frames - 1))
            elapsed.append((time.perf_counter() - start) * 1000)
            cpu_elapsed.append((time.process_time() - cpu_start) * 1000)
            update_elapsed.append(update_ms)
            context.get_frame_stats(frame, stats)
            if stats.frame_rate > 0:
                gpu_elapsed.append(1000 / stats.frame_rate)
        end = time.perf_counter()
        final = gpu_memory()[0]
        camera.fixedcamid = model.camera("overview").id
        view.camera = mujoco.mjv_camera2GLCamera(model, data, camera)
        ms.update(data)
        render.render([view])
        Image.fromarray(rgb).save(output.with_suffix(".png"))
        assert data.time == 0 and np.ptp(rgb) > 30
    finally:
        monitor.terminate()
        thread.join(timeout=5)
        monitor.wait(timeout=5)
    assert not errors, errors
    assert samples and monitor.returncode in (0, -15)
    timing_samples = [s[1:] for s in samples if begin <= s[0] <= end]
    assert timing_samples, "No telemetry during timing"
    report = dict(
        scene=layout["id"],
        cap_px=int(variant.name),
        resolution=[1440, 1080],
        renderer="Filament",
        backend="Vulkan",
        mujoco=mujoco.__version__,
        warmup_frames=warmup,
        measured_frames=frames,
        timing_scope="camera + ModelScene update + render + synchronous RGB readback; no physics or video encoding",
        fps=1000 / float(np.mean(elapsed)),
        gpu_frame_ms_mean=float(np.mean(gpu_elapsed)) if gpu_elapsed else None,
        gpu_frame_ms_scope="Filament denoised GPU frame duration; latest available timing history",
        gpu_frame_ms=gpu_elapsed,
        cpu_ms_mean=float(np.mean(cpu_elapsed)),
        camera_scene_update_ms_mean=float(np.mean(update_elapsed)),
        median_ms=float(np.median(elapsed)),
        p95_ms=float(np.percentile(elapsed, 95)),
        p99_ms=float(np.percentile(elapsed, 99)),
        load_s=load_s,
        context_to_first_frame_s=first_frame_s,
        vram_baseline_mib=baseline[0],
        vram_resident_mib=resident,
        vram_final_mib=final,
        vram_peak_observed_mib=max(s[1] for s in samples),
        host_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        nmesh=model.nmesh,
        ngeom=model.ngeom,
        ntex=model.ntex,
        elapsed_ms=elapsed,
        gpu_telemetry_columns=[
            "memory_mib",
            "gpu_util_percent",
            "power_w",
            "temperature_c",
            "graphics_clock_mhz",
            "memory_clock_mhz",
        ],
        gpu_telemetry_during_timing=timing_samples,
        vram_scope="whole exclusive A40; 250ms telemetry, observed peak; includes fixed image-based lighting",
        input_xml_sha256=hashlib.sha256(
            (variant / "scene.xml").read_bytes()
        ).hexdigest(),
    )
    output.write_text(json.dumps(report, indent=2))
    print(layout["id"], variant.name, report["fps"], resident, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("scene", type=Path)
    p.add_argument("sources", type=Path)
    p.add_argument("output", type=Path)
    p = sub.add_parser("run")
    p.add_argument("variant", type=Path)
    p.add_argument("output", type=Path)
    a = parser.parse_args()
    if a.command == "prepare":
        prepare(a.scene, json.loads(a.sources.read_text()), a.output)
    else:
        run(a.variant, a.output)
