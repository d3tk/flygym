"""Render matched fly-eye stimulus sequences and compare their FlyVis responses."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import shutil
import xml.etree.ElementTree as ET

import numpy as np


def prepare(scene, output, levels, floor, spawn_xy):
    import mujoco

    from scripts.assets.benchmark_scene_textures import prepare as prepare_textures

    root = ET.parse(scene / "scene.xml")
    if not root.findall("./asset/material/layer"):
        raise ValueError("Expected a scene with layered surface textures")
    sources = {
        t.get("name"): scene / t.get("file")
        for t in root.findall("./asset/texture")
        if t.get("file")
    }
    prepare_textures(scene, sources, output, [0, *levels], preserve_native=True)
    if not floor:
        for tag in ["0", *map(str, levels)]:
            for name in ("scene-spec.json", "scene-report.json"):
                shutil.copyfile(scene / name, output / tag / name)
        return
    baseline = output / "checker"
    baseline.mkdir()
    tree = ET.parse(output / "0/scene.xml")
    assets = tree.find("asset")
    ET.SubElement(
        assets,
        "texture",
        name="vision_checker",
        type="2d",
        builtin="checker",
        width="300",
        height="300",
        rgb1=".3 .3 .3",
        rgb2=".4 .4 .4",
    )
    checker = ET.SubElement(
        assets,
        "material",
        name="vision_checker",
        rgba="1 1 1 1",
        texrepeat="250 250",
        reflectance=".2",
        roughness=".3",
    )
    ET.SubElement(checker, "layer", texture="vision_checker", role="rgb")
    ET.SubElement(
        assets, "material", name="vision_black", rgba="0 0 0 1", roughness="1"
    )
    matched = set()
    for geom in tree.findall(".//worldbody//geom"):
        name = geom.get("name", "")
        if name in floor:
            geom.set("material", "vision_checker")
            matched.add(name)
        elif (
            not name.startswith("environment_backdrop")
            and not name.endswith("_collision")
            and geom.get("group") != "3"
        ):
            alpha = float(geom.get("rgba", "1 1 1 1").split()[-1])
            if alpha > 0:
                geom.set("material", "vision_black")
                geom.set("rgba", f"0 0 0 {alpha}")
    if set(floor) != matched:
        raise ValueError(f"Unknown visible floor geoms: {set(floor) - matched}")
    tree.write(baseline / "scene.xml", encoding="unicode")

    report = json.loads((scene / "scene-report.json").read_text())
    if spawn_xy is not None:
        model = mujoco.MjModel.from_xml_path(str(scene / "scene.xml"))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        floor_id = model.geom("ground_plane").id
        model.geom_group[:] = 0
        model.geom_group[floor_id] = 5
        model.geom_rgba[floor_id, 3] = 1
        dist = mujoco.mj_ray(
            model,
            data,
            np.array([*spawn_xy, 1000.0]),
            np.array([0.0, 0.0, -1.0]),
            np.array([0, 0, 0, 0, 0, 1], np.uint8),
            True,
            -1,
            None,
        )
        if dist < 0:
            raise ValueError("Spawn does not raycast to the collision floor")
        report["spawn_world_mm"] = [*spawn_xy, 1000.7 - dist]
    for tag in ["checker", "0", *map(str, levels)]:
        shutil.copyfile(scene / "scene-spec.json", output / tag / "scene-spec.json")
        (output / tag / "scene-report.json").write_text(json.dumps(report))


def make_eye_renderer(model, retina):
    import mujoco
    from mujoco import mjrf
    from mujoco.rendering.filament import model_scene, renderer

    context = mjrf.Context(
        mjrf.ContextConfig(
            graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN, software_rendering=False
        )
    )
    info = mujoco.MjrRendererInfo()
    context.get_renderer_info(info)
    if (str(info.renderer), str(info.backend)) != ("filament", "vulkan"):
        raise RuntimeError("Eye capture requires Filament Vulkan")
    render = renderer.Renderer(context)
    rgb = np.empty((2, retina.nrows, retina.ncols, 3), np.uint8)
    cameras = []
    for i, name in enumerate(("l_eye_cam", "r_eye_cam")):
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        camera.fixedcamid = model.camera(f"walker/{name}_camera").id
        cameras.append(camera)
        render.target(f"eye{i}", rgb[i])
    hidden = np.isin(model.geom_group, [1, 2]) & np.array(
        [model.geom(i).name.startswith("walker/") for i in range(model.ngeom)]
    )
    model.geom_matid[hidden] = -1
    model.geom_rgba[hidden, 3] = 0
    scene = model_scene.ModelScene(context, model, render.scene("world"))
    for i in np.flatnonzero(hidden):
        renderable = scene.get_renderable(mujoco.mjtObj.mjOBJ_GEOM, int(i))
        if renderable is not None:
            renderable.set_cast_shadow(False)

    def capture(data):
        scene.update(data)
        for i, camera in enumerate(cameras):
            view = renderer.View(
                scene="world",
                target=f"eye{i}",
                camera=mujoco.mjv_camera2GLCamera(model, data, camera),
            )
            render.render([view])
        return rgb

    return capture, [camera.fixedcamid for camera in cameras]


def record_variant(folder, duration, dt, controls, *, replay=None, preview_frames=None):
    import mujoco

    from flygym.vision.retina import Retina
    from scripts.assets.check_physics_scene_fly import rollout

    print(f"Recording eye frames for {folder.name}", flush=True)
    retina = Retina()
    digest = hashlib.sha256()
    if replay is not None:
        with np.load(replay) as saved:
            poses = saved["qpos"]
            camera_poses = saved["camera_pose"]
            camera_names = saved["camera_names"]
            replay_time = saved["time_s"]
            spawn = saved["spawn_mm"]
        np.testing.assert_allclose(replay_time, np.arange(len(poses)) * dt)
        if not np.isclose(replay_time[-1], duration):
            raise ValueError("Replay duration differs from requested duration")
        if preview_frames is not None:
            poses = poses[:preview_frames]
            camera_poses = camera_poses[:preview_frames]
            duration = float(replay_time[len(poses) - 1])
    actions, images, readouts, times = [], [], [], []

    def observe(step, sim):
        nonlocal capture, eye_data, cameras, stride
        model, data = sim.mj_model, sim.mj_data
        if step == 0:
            stride = round(dt / sim.timestep)
            if stride < 1 or not np.isclose(stride * sim.timestep, dt, atol=1e-12):
                raise ValueError("Visual dt must be a whole number of physics steps")
            capture, cameras = make_eye_renderer(model, retina)
            eye_data = mujoco.MjData(model)
        elif replay is None:
            if controls is None:
                actions.append(data.ctrl.copy())
            else:
                np.testing.assert_array_equal(data.ctrl, controls[step - 1])
        if replay is None:
            for state in (data.qpos, data.qvel, data.act):
                digest.update(state.tobytes())
        if step % stride:
            return
        if replay is None:
            eye_data.qpos[:] = data.qpos
            eye_data.qvel[:] = data.qvel
            eye_data.act[:] = data.act
            mujoco.mj_forward(model, eye_data)
        else:
            frame = step // stride
            eye_data.qpos[:] = poses[frame]
            mujoco.mj_kinematics(model, eye_data)
            mujoco.mj_camlight(model, eye_data)
            actual = np.column_stack((eye_data.cam_xpos, eye_data.cam_xmat))
            for i in cameras:
                saved_i = np.flatnonzero(camera_names == model.camera(i).name).item()
                np.testing.assert_allclose(
                    actual[i], camera_poses[frame, saved_i], atol=1e-8, rtol=0
                )
            digest.update(eye_data.qpos.tobytes())
        rgb = capture(eye_data)
        if replay is None or frame in {0, len(poses) // 2}:
            images.append(rgb.copy())
        readouts.append([retina.fisheye_image_to_hex_pxls(eye) for eye in rgb])
        times.append(step * sim.timestep)

    capture = eye_data = cameras = stride = None
    if replay is None:
        report = rollout(
            folder, duration, control_trace=controls, step_callback=observe
        )
    else:

        def render_replay(_step, sim):
            frame_stride = round(dt / sim.timestep)
            start = perf_counter()
            for frame in range(len(poses)):
                observe(frame * frame_stride, sim)
                if (frame + 1) % 500 == 0:
                    elapsed = perf_counter() - start
                    print(
                        f"{folder.name}: {frame + 1}/{len(poses)} pairs in {elapsed:.1f}s",
                        flush=True,
                    )

        rollout(folder, 0, start_world_mm=spawn, step_callback=render_replay)
        report = {"duration_s": duration, "pose_replay": str(replay)}
    if len(readouts) < 2 or not np.ptp(images):
        raise ValueError(f"No usable eye stimulus for {folder.name}")
    report["state_sha256"] = digest.hexdigest()
    report["eye_frames"] = len(readouts)
    np.savez_compressed(
        folder / "eyes.npz",
        rgb=np.asarray(images),
        readouts=np.asarray(readouts),
        time_s=np.asarray(times),
        dt=dt,
    )
    (folder / "replay.json").write_text(json.dumps(report, indent=2))
    print(f"{folder.name}: captured {len(readouts)} paired frames", flush=True)
    return np.asarray(actions), report["state_sha256"]


def material_variants(output):
    full = output / "512"
    constant = ET.parse(output / "0/scene.xml")
    roughness = {
        material.get("name"): material.get("roughness")
        for material in constant.findall("asset/material")
    }
    variants = {
        "albedo": {"normal", "roughness"},
        "albedo-normal": {"roughness"},
        "albedo-roughness": {"normal"},
    }
    for tag, removed in variants.items():
        folder = output / tag
        folder.mkdir()
        tree = ET.parse(full / "scene.xml")
        dropped = set()
        for material in tree.findall("asset/material"):
            for layer in material.findall("layer"):
                role = layer.get("role")
                if role not in removed:
                    continue
                if role == "roughness":
                    material.set("roughness", roughness[material.get("name")])
                dropped.add(layer.get("texture"))
                material.remove(layer)
        retained = {
            layer.get("texture") for layer in tree.findall("asset/material/layer")
        }
        assets = tree.find("asset")
        for texture in assets.findall("texture"):
            if texture.get("name") in dropped - retained:
                assets.remove(texture)
        tree.write(folder / "scene.xml", encoding="unicode")
        for name in ("scene-spec.json", "scene-report.json"):
            shutil.copyfile(full / name, folder / name)
    return ["0", *variants, "512"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--levels", nargs="+", type=int, default=[256, 512, 1024, 2048])
    parser.add_argument(
        "--floor",
        nargs="+",
        help="Names of visible floor geoms for the checker control",
    )
    parser.add_argument("--spawn-xy", nargs=2, type=float)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--preview-frames", type=int)
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--natural-replay", type=Path, action="append", default=[])
    parser.add_argument(
        "--lighting", choices=("daylight", "dusk", "kitchen-on", "kitchen-off")
    )

    parser.add_argument("--dt", type=float)
    args = parser.parse_args()
    if args.preview_frames is not None and (
        args.preview_frames < 2 or not args.replay or args.natural_replay
    ):
        parser.error(
            "Preview requires a replay, at least two frames, and no natural controls"
        )
    if args.replay:
        validation = json.loads(args.replay.with_name("validation.json").read_text())
    if args.duration is None:
        args.duration = validation["end_s"] if args.replay else 0.6
    if args.dt is None:
        args.dt = 0.01 if args.replay else 0.002
    levels = [512] if args.ablate else sorted(set(args.levels))
    if min(levels) <= 0 or not 0 < args.dt < args.duration:
        parser.error("Use positive texture levels and duration longer than visual dt")
    if args.replay is not None:
        scene_hash = hashlib.sha256((args.scene / "scene.xml").read_bytes()).hexdigest()
        if (
            not validation["passed"]
            or not np.isclose(args.duration, validation["end_s"])
            or validation.get("scene_sha256", scene_hash) != scene_hash
        ):
            parser.error(
                "Supply a validated trajectory with its recorded duration and scene"
            )
    elif args.ablate or not args.floor:
        parser.error("Supply --replay for ablation or --floor for the checker control")
    for path in args.natural_replay:
        validation = json.loads(path.with_name("validation.json").read_text())
        control_scene = path.parent / "scene/scene.xml"
        if (
            not args.replay
            or not validation["passed"]
            or path.resolve() == args.replay.resolve()
            or hashlib.sha256(control_scene.read_bytes()).hexdigest() != scene_hash
        ):
            parser.error(
                "Natural controls require independent validated trajectories in the same scene"
            )
    output = args.output.resolve()
    scene = args.scene.resolve()
    if args.lighting:
        from scripts.assets.apply_scene_environment import apply

        illuminated = output.with_name(output.name + "-lighting")
        apply(
            scene,
            illuminated,
            "kitchen" if args.lighting.startswith("kitchen") else args.lighting,
        )
        if args.lighting == "kitchen-on":
            path = illuminated / "scene.xml"
            tree = ET.parse(path)
            ET.SubElement(
                tree.find("worldbody"),
                "light",
                name="overhead_fixture",
                type="directional",
                dir="0 0 -1",
                diffuse="1 0.93 0.84",
                intensity="14000",
                castshadow="true",
            )
            tree.write(path, encoding="unicode")
        scene = illuminated
    prepare(
        scene,
        output,
        levels,
        args.floor if args.replay is None else None,
        args.spawn_xy,
    )
    reference = str(levels[-1])
    variants = material_variants(output) if args.ablate else ["0", *map(str, levels)]
    actions, expected = record_variant(
        output / reference,
        args.duration,
        args.dt,
        None,
        replay=args.replay,
        preview_frames=args.preview_frames,
    )
    if args.replay is None:
        np.save(output / "actions.npy", actions)
    if args.replay is None:
        variants.insert(0, "checker")
    for variant in variants[:-1]:
        _, actual = record_variant(
            output / variant,
            args.duration,
            args.dt,
            actions,
            replay=args.replay,
            preview_frames=args.preview_frames,
        )
        if actual != expected:
            raise RuntimeError(f"Physics state differs from reference for {variant}")
    natural_controls = []
    digests = {expected}
    for i, path in enumerate(args.natural_replay):
        folder = output / f"natural-{i}"
        folder.mkdir()
        # Replay XML uses absolute resource paths, so each capture can use the same scene.
        for name in ("scene.xml", "scene-spec.json", "scene-report.json"):
            shutil.copyfile(output / reference / name, folder / name)
        _, digest = record_variant(folder, args.duration, args.dt, None, replay=path)
        if digest in digests:
            raise ValueError("Natural controls must have distinct recorded poses")
        digests.add(digest)
        natural_controls.append(str(folder / "eyes.npz"))
    (output / "comparison.json").write_text(
        json.dumps(
            dict(
                variants=variants,
                reference=reference,
                state_sha256=expected,
                action_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),
                scene_sha256=hashlib.sha256(
                    (args.scene / "scene.xml").read_bytes()
                ).hexdigest(),
                controls=len(actions),
                visual_dt_s=args.dt,
                recorded_duration_s=args.duration,
                preview_frames=args.preview_frames,
                lighting=args.lighting,
                natural_controls=natural_controls,
                trajectory=str(args.replay.resolve()) if args.replay else None,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
