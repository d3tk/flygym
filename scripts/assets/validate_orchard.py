"""Render an orchard scene and check collision probes plus existing walking control."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import imageio_ffmpeg
import mujoco
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer
import numpy as np
from PIL import Image
import subprocess

from scripts.assets.orchard_scene import odor_at, validate_layout, terrain_height


def environment_spec(scene):
    root = ET.fromstring((scene / "environment.xml").read_text())
    for element in root.findall(".//*[@file]"):
        element.set("file", str((scene / element.get("file")).resolve()))
    return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


def make_viewer_scene(folder):
    """Make a display-only copy; retain the exact runtime XML and retinal settings."""
    destination = folder / "scene.viewer.xml"
    if destination.exists():
        raise FileExistsError(destination)
    tree = ET.parse(folder / "scene.xml")
    root = tree.getroot()
    statistic = root.find("statistic")
    if statistic is None:
        statistic = ET.SubElement(root, "statistic")
    statistic.set("extent", "500")
    statistic.set("center", "0 0 15")
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    mapping = visual.find("map")
    if mapping is None:
        mapping = ET.SubElement(visual, "map")
    mapping.set("znear", "0.000001")
    mapping.set("zfar", "10")
    ET.indent(root)
    tree.write(destination, encoding="unicode")
    return destination


def build_sim(scene, layout, turning=False):
    from flygym import Simulation
    from flygym.compose import FlatGroundWorld
    from flygym.utils.math import Rotation3D
    from flygym_demo.complex_terrain import (
        make_locomotion_fly,
        HybridController,
        HybridTurningController,
        PreprogrammedSteps,
    )

    world = FlatGroundWorld(half_size=200)
    world.ground_geom.rgba = [0, 0, 0, 0]
    world.mjcf_root.attach(
        environment_spec(scene), prefix="", frame=world.mjcf_root.worldbody.add_frame()
    )
    if "terrain" in layout:
        world.ground_geom.contype = 0
        world.ground_geom.conaffinity = 0
        world.ground_geoms = []
    world.ground_geoms += [
        g for g in world.mjcf_root.geoms if g.name.endswith("_collision")
    ]
    fly = make_locomotion_fly(name="walker", add_adhesion=True, colorize=True)
    world.add_fly(
        fly,
        layout["spawn_mm"],
        Rotation3D("quat", [1, 0, 0, 0]),
        bodysegs_with_ground_contact="tibia_tarsus_only",
        add_ground_contact_sensors=False,
    )
    sim = Simulation(world)
    controller = (HybridTurningController if turning else HybridController)(
        timestep=sim.timestep,
        preprogrammed_steps=PreprogrammedSteps(),
        output_dof_order=fly.get_actuated_jointdofs_order("position"),
    )
    return sim, fly, controller


def probes(scene, layout):
    from flygym.compose.physics import ContactParams

    params = ContactParams()
    results = []
    items = [None] + [
        next((x for x in layout["objects"] if x["kind"] == kind), None)
        for kind in ["apple", "rock", "twig", "mound"]
    ]
    if "terrain" in layout:
        items = [None] + [x for x in items[1:] if x is not None]
    for item in items:
        spec = environment_spec(scene)
        spec.option.gravity = [0, 0, -9810]
        spec.option.timestep = 0.0001
        spec.worldbody.add_geom(
            name="probe_floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[1000, 1000, 1],
            contype=0 if "terrain" in layout else 1,
            conaffinity=0 if "terrain" in layout else 1,
        )
        if item is None:
            xy = layout["spawn_mm"][:2]
            top = terrain_height(layout, xy)
            target = (
                "orchard_terrain_collision" if "terrain" in layout else "probe_floor"
            )
            kind = "ground"
        else:
            xy = item["xy_mm"]
            kind = item["kind"]
            target = item["id"] + "_collision"
            if kind in ["apple", "rock"]:
                top = layout["geometry"][kind]["dimensions_mm"][2] * item["scale"]
            elif kind == "twig":
                top = 2 * item["thickness_mm"]
            else:
                top = item["height_mm"]
        if item is not None:
            top += terrain_height(layout, xy)
        body = spec.worldbody.add_body(name="probe", pos=[*xy, top + 5.5])
        body.add_freejoint()
        body.add_geom(
            name="probe_ball",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.5, 0, 0],
            mass=0.000001,
            contype=0,
            conaffinity=0,
        )
        for geom in spec.geoms:
            if geom.name.endswith("_collision") or (
                geom.name == "probe_floor" and "terrain" not in layout
            ):
                spec.add_pair(
                    geomname1="probe_ball",
                    geomname2=geom.name,
                    friction=params.get_friction_tuple(),
                    solref=params.get_solref_tuple(),
                    solimp=params.get_solimp_tuple(),
                    margin=params.margin,
                )
        model = spec.compile()
        data = mujoco.MjData(model)
        target_id = model.geom(target).id
        count = 0
        max_force = 0.0
        for _ in range(4000):
            mujoco.mj_step(model, data)
            assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
            for index, contact in enumerate(data.contact):
                if target_id in contact.geom:
                    count += 1
                    force = np.zeros(6)
                    mujoco.mj_contactForce(model, data, index, force)
                    max_force = max(max_force, float(force[0]))
        assert count > 0 and max_force > 0, (kind, "no target response")
        # A ball may legitimately roll off a curved fruit/stone after impact.
        assert data.qpos[2] > 0, (kind, "passed through ground")
        results.append(
            {
                "kind": kind,
                "target_geom": target,
                "target_contact_samples": count,
                "max_normal_force_kg_mm_s2": max_force,
                "final_z_mm": float(data.qpos[2]),
                "proxy_top_mm": top,
            }
        )
    return results


def video(path, frames):
    frames = np.stack(frames)
    h, w = frames.shape[1:3]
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
            f"{w}x{h}",
            "-r",
            "30",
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


def validate(scene, output, walk):
    from flygym_demo.complex_terrain import (
        HybridControllerObservation,
        apply_locomotion_action,
        LocomotionAction,
    )
    from flygym.anatomy import BodySegment

    output.mkdir(parents=True, exist_ok=False)
    layout = json.loads((scene / "layout.json").read_text())
    validate_layout(layout)
    contacts = probes(scene, layout)
    sim, fly, controller = build_sim(scene, layout)
    apply_locomotion_action(
        sim,
        fly.name,
        LocomotionAction(
            joint_angles=controller.preprogrammed_steps.default_pose_by_dof_order(
                controller.output_dof_order
            ),
            adhesion_onoff=np.ones(6, dtype=bool),
        ),
    )
    controller.reset(seed=0)
    sim.warmup(0.05)
    model, data = sim.mj_model, sim.mj_data
    thorax = sim._internal_bodyids_by_fly[fly.name][
        fly.get_bodysegs_order().index(BodySegment("c_thorax"))
    ]
    ctx = mjrf.Context(
        mjrf.ContextConfig(
            graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN, software_rendering=False
        )
    )
    info = mujoco.MjrRendererInfo()
    ctx.get_renderer_info(info)
    assert str(info.backend) == "vulkan" and str(info.renderer) == "filament"
    r = renderer.Renderer(ctx)
    ms = model_scene.ModelScene(ctx, model, r.scene("scene"))
    rgb = np.empty((960, 1280, 3), np.uint8)
    r.target("out", rgb)

    def make_view(cam):
        camera = mujoco.mjv_camera2GLCamera(model, data, cam)
        # Separate Filament cameras need the full scene, without altering retinal settings.
        camera.frustum_far = 5000
        return renderer.View(scene="scene", target="out", camera=camera)

    durations = []
    for name in ["orchard_overview", "orchard_low", "orchard_fly_close"]:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        cam.fixedcamid = model.camera(name).id
        view = make_view(cam)
        ms.update(data)
        for _ in range(5):
            r.render([view])
        for _ in range(20):
            start = time.perf_counter()
            r.render([view])
            durations.append(1000 * (time.perf_counter() - start))
        assert np.ptp(rgb) > 30
        Image.fromarray(rgb).save(output / f"{name}.png")
    sim.world.mjcf_root.add_key(
        name="orchard_settled",
        time=data.time,
        qpos=data.qpos.copy(),
        qvel=data.qvel.copy(),
        ctrl=data.ctrl.copy(),
        act=data.act.copy(),
    )
    # The house exporter flattens filenames; verify differing resources cannot collide.
    names = {}
    for asset in [*sim.world.mjcf_root.meshes, *sim.world.mjcf_root.textures]:
        if asset.file:
            path = Path(asset.file)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if path.name in names and names[path.name] != digest:
                raise ValueError(f"Export basename collision: {path.name}")
            names[path.name] = digest
    sim.world.save_xml_with_assets(output / "model", "scene.xml")
    make_viewer_scene(output / "model")
    reloaded = mujoco.MjModel.from_xml_path(str(output / "model/scene.xml"))
    assert reloaded.nq == model.nq and reloaded.ngeom == model.ngeom

    frames = []
    trace = []
    initial = data.xpos[thorax].copy()
    minimum = initial[2]
    max_tilt = 0
    steps = int(round(2 / sim.timestep)) if walk else 0
    # Exact 30 fps samples despite the controller's 0.1 ms timestep.
    frame_steps = (
        set(np.round(np.arange(60) * steps / 60).astype(int)) if walk else set()
    )
    for step in range(steps):
        action = controller.step(HybridControllerObservation.from_sim(sim, fly.name))
        apply_locomotion_action(sim, fly.name, action)
        sim.step()
        assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
        pos = data.xpos[thorax].copy()
        minimum = min(minimum, pos[2])
        rotation = data.xmat[thorax].reshape(3, 3)
        tilt = max(
            abs(np.arctan2(rotation[2, 1], rotation[2, 2])),
            abs(np.arcsin(np.clip(-rotation[2, 0], -1, 1))),
        )
        max_tilt = max(max_tilt, tilt)
        if step in frame_steps:
            cam = mujoco.MjvCamera()
            mujoco.mjv_defaultFreeCamera(model, cam)
            cam.lookat = pos + [5, 2, 1]
            cam.distance = 38
            cam.azimuth = -125
            cam.elevation = -24
            ms.update(data)
            r.render([make_view(cam)])
            frames.append(rgb.copy())
            trace.append(
                [float(data.time), *pos.tolist(), *odor_at(pos, layout).tolist()]
            )
    if walk:
        assert minimum > 0.25 and max_tilt < 1.2, (minimum, max_tilt)
        assert data.xpos[thorax][0] - initial[0] > 10, "No walking progress"
        video(output / "walking.mp4", frames)
        np.savetxt(
            output / "walking.csv",
            trace,
            delimiter=",",
            header="time,x_mm,y_mm,z_mm,"
            + ",".join(f"odor_{i}" for i in range(len(layout["food_regions"]))),
            comments="",
        )
    results = {
        "seed": layout["seed"],
        "mujoco": mujoco.__version__,
        "portable_export": "model/scene.xml, including all file assets and orchard_settled keyframe",
        "probe_collisions": contacts,
        "objects": len(layout["objects"]),
        "render_median_ms": float(np.median(durations)),
        "render_scope": "1280x960 Filament plus RGB readback, excludes physics",
        "walking": {
            "duration_s": 2 if walk else 0,
            "forward_mm": float(data.xpos[thorax][0] - initial[0]),
            "min_thorax_z_mm": float(minimum),
            "max_roll_pitch_rad": float(max_tilt),
            "video_frames": len(frames),
        },
        "physics": {
            "timestep_s": float(model.opt.timestep),
            "gravity_mm_s2": model.opt.gravity.tolist(),
        },
        "limitations": (
            "Object collision proxies and assumed friction/mass; "
            + (
                "source displacement drives terrain contact, with assumed vertical scale and flattened support/spawn pads; "
                if "source_heights_mm" in layout.get("terrain", {})
                else "texture microdetail is visual only; "
            )
            + "odor is an uncalibrated Gaussian proxy, not FlyVis inference"
        ),
    }
    (output / "validation.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--walk", action="store_true")
    a = p.parse_args()
    validate(a.scene.resolve(), a.output.resolve(), a.walk)
