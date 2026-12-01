"""Matched rock/stick encounters for existing CPG, rule-based and hybrid controllers."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import imageio_ffmpeg
import mujoco
from mujoco import mjrf
from mujoco.rendering.filament import model_scene, renderer
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.assets.orchard_scene import terrain_grid, terrain_height, twig_mesh
from scripts.assets.validate_orchard import build_sim

CASES = {
    "clear": ("none", 0.0),
    "rock_1mm": ("rock", 1.0),
    "rock_2mm": ("rock", 2.0),
    "stick_04mm": ("twig", 0.4),
    "stick_12mm": ("twig", 1.2),
}
OBSTACLE_XY = np.array([-150.0, -140.0])
CONTROLLERS = ("cpg", "rule_based", "hybrid")


def prepare(source, output):
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source / "resources", output / "resources")
    base = json.loads((source / "layout.json").read_text())
    heights = terrain_grid(base)
    for name, (kind, height) in CASES.items():
        folder = output / name
        folder.mkdir()
        layout = copy.deepcopy(base)
        layout["terrain"]["frozen_heights_mm"] = heights.tolist()
        layout["objects"] = [o for o in layout["objects"] if o["kind"] == "apple"]
        layout["encounter"] = {
            "case": name,
            "kind": kind,
            "height_mm": height,
            "xy_mm": OBSTACLE_XY.tolist(),
            "placement": "Deliberate walking-lane intrusion; original terrain held fixed",
            "source_layout_sha256": hashlib.sha256(
                (source / "layout.json").read_bytes()
            ).hexdigest(),
        }
        root = ET.parse(source / "environment.xml").getroot()
        assets = root.find("asset")
        world = root.find("worldbody")
        for item in list(world):
            if item.get("name", "").startswith(("orchard_rock_", "orchard_twig_")):
                world.remove(item)
        for item in root.findall(".//*[@file]"):
            item.set("file", "../" + item.get("file"))
        if kind != "none":
            base_z = terrain_height(base, OBSTACLE_XY)
            if kind == "rock":
                scale = height / base["geometry"]["rock"]["dimensions_mm"][2]
                dimensions = np.array(base["geometry"]["rock"]["dimensions_mm"]) * scale
                ET.SubElement(
                    assets,
                    "mesh",
                    name="encounter_mesh",
                    file="../resources/rock/rock_visual.obj",
                    scale=f"{scale} {scale} {scale}",
                )
                body = ET.SubElement(
                    world, "body", name="encounter_obstacle", pos=f"-150 -140 {base_z}"
                )
                ET.SubElement(
                    body,
                    "geom",
                    name="encounter_visual",
                    type="mesh",
                    mesh="encounter_mesh",
                    material="orchard_rock",
                    mass="0",
                    contype="0",
                    conaffinity="0",
                )
                ET.SubElement(
                    body,
                    "geom",
                    name="encounter_obstacle_collision",
                    type="ellipsoid",
                    size=" ".join(map(str, dimensions / 2)),
                    pos=f"0 0 {height / 2}",
                    rgba="0 0 0 0",
                    castshadow="false",
                    mass=".0008",
                    friction="1 .005 .0001",
                )
                layout["encounter"]["dimensions_mm"] = dimensions.tolist()
                layout["encounter"]["far_side_x_mm"] = float(
                    OBSTACLE_XY[0] + dimensions[0] / 2
                )
            else:
                length = 12.0
                radius = height / 2
                # Keep the horizontal stick above the highest ground along its span.
                support = max(
                    terrain_height(base, OBSTACLE_XY + [0, v])
                    for v in np.linspace(-length / 2, length / 2, 25)
                )
                file = f"{name}.obj"
                twig_mesh(output / "resources" / file, length, radius)
                ET.SubElement(
                    assets, "mesh", name="encounter_mesh", file="../resources/" + file
                )
                body = ET.SubElement(
                    world,
                    "body",
                    name="encounter_obstacle",
                    pos=f"-150 -140 {support + radius}",
                    quat=f"{np.sqrt(0.5)} 0 0 {np.sqrt(0.5)}",
                )
                ET.SubElement(
                    body,
                    "geom",
                    name="encounter_visual",
                    type="mesh",
                    mesh="encounter_mesh",
                    material="orchard_bark",
                    mass="0",
                    contype="0",
                    conaffinity="0",
                )
                ET.SubElement(
                    body,
                    "geom",
                    name="encounter_obstacle_collision",
                    type="capsule",
                    fromto="-6 0 0 6 0 0",
                    size=str(radius),
                    rgba="0 0 0 0",
                    castshadow="false",
                    mass=".00005",
                    friction="1 .005 .0001",
                )
                layout["encounter"]["dimensions_mm"] = [height, length + height, height]
                layout["encounter"]["far_side_x_mm"] = float(OBSTACLE_XY[0] + radius)
                layout["encounter"]["support_note"] = (
                    "Horizontal stick supported at maximum sampled ground height along span; small underside gaps may remain"
                )
            layout["encounter"]["base_terrain_z_mm"] = base_z
        else:
            layout["encounter"]["far_side_x_mm"] = float(OBSTACLE_XY[0])
        (folder / "layout.json").write_text(json.dumps(layout, indent=2))
        ET.indent(root)
        ET.ElementTree(root).write(folder / "environment.xml", encoding="unicode")


def run_case(scene, duration):
    from flygym.anatomy import BodySegment
    from flygym_demo.complex_terrain import (
        CPGController,
        RuleBasedController,
        make_tripod_cpg_network,
        HybridControllerObservation,
        apply_locomotion_action,
        LocomotionAction,
    )

    layout = json.loads((scene / "layout.json").read_text())
    encounter = layout["encounter"]
    sim, fly, hybrid = build_sim(scene, layout)
    model, data = sim.mj_model, sim.mj_data
    context = mjrf.Context(
        mjrf.ContextConfig(
            graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN, software_rendering=False
        )
    )
    render = renderer.Renderer(context)
    ms = model_scene.ModelScene(context, model, render.scene("scene"))
    rgb = np.empty((720, 960, 3), np.uint8)
    render.target("out", rgb)
    body_names = [str(b) for b in fly.get_bodysegs_order()]
    thorax = sim._internal_bodyids_by_fly[fly.name][
        fly.get_bodysegs_order().index(BodySegment("c_thorax"))
    ]
    joint_ids = sim._internal_jointids_by_fly[fly.name]
    joint_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(j)) for j in joint_ids
    ]
    obstacle = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "encounter_obstacle_collision"
    )
    font = ImageFont.load_default(size=19)
    summaries = []
    initial_state_hash = None
    for name in CONTROLLERS:
        out = scene / name
        out.mkdir()
        sim.reset()
        sim.forward()
        hybrid.reset(seed=0)
        if name == "hybrid":
            controller = hybrid
        elif name == "cpg":
            controller = CPGController(
                make_tripod_cpg_network(sim.timestep, seed=0),
                hybrid.preprogrammed_steps,
                hybrid.output_dof_order,
            )
        else:
            controller = RuleBasedController(
                sim.timestep, output_dof_order=hybrid.output_dof_order, seed=0
            )
        apply_locomotion_action(
            sim,
            fly.name,
            LocomotionAction(
                joint_angles=hybrid.preprogrammed_steps.default_pose_by_dof_order(
                    hybrid.output_dof_order
                ),
                adhesion_onoff=np.ones(6, dtype=bool),
            ),
        )
        sim.warmup(0.05)
        state_hash = hashlib.sha256(
            data.qpos.tobytes() + data.qvel.tobytes()
        ).hexdigest()
        if initial_state_hash is None:
            initial_state_hash = state_hash
        assert state_hash == initial_state_hash, (
            "Controller trials must start from identical physical states"
        )
        initial = data.xpos[thorax].copy()
        writer = imageio_ffmpeg.write_frames(
            str(out / "encounter.mp4"),
            (960, 720),
            fps=30,
            codec="libx264",
            pix_fmt_in="rgb24",
            output_params=["-crf", "19"],
        )
        writer.send(None)
        samples = []
        positions = []
        anchors = []
        qpos = []
        forces = []
        corrections = []
        masks = []
        contact_steps = 0
        first_contact = None
        peak_force = 0.0
        max_tilt = 0.0
        frames = 0
        status = "duration reached"
        sample_stride = round(0.01 / sim.timestep)
        try:
            for step in range(round(duration / sim.timestep)):
                if name == "hybrid":
                    action = controller.step(
                        HybridControllerObservation.from_sim(sim, fly.name)
                    )
                else:
                    action = controller.step()
                apply_locomotion_action(sim, fly.name, action)
                sim.step()
                assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
                pos = data.xpos[thorax].copy()
                rotation = data.xmat[thorax].reshape(3, 3)
                tilt = float(np.arccos(np.clip(rotation[2, 2], -1, 1)))
                max_tilt = max(max_tilt, tilt)
                force = 0.0
                if obstacle >= 0:
                    contacts = data.contact
                    ids = np.flatnonzero(
                        ((contacts.geom1 == obstacle) | (contacts.geom2 == obstacle))
                        & (contacts.efc_address >= 0)
                    )
                    for index in ids:
                        wrench = np.zeros(6)
                        mujoco.mj_contactForce(model, data, int(index), wrench)
                        force += max(0, float(wrench[0]))
                if force > 0:
                    contact_steps += 1
                    if first_contact is None:
                        first_contact = step * sim.timestep
                peak_force = max(peak_force, force)
                info = hybrid.last_info if name == "hybrid" else {}
                if step % sample_stride == 0:
                    obs = HybridControllerObservation.from_sim(sim, fly.name)
                    samples.append([step * sim.timestep, *pos, tilt, force])
                    positions.append(sim.get_body_positions(fly.name).copy())
                    anchors.append(data.xanchor[joint_ids].copy())
                    qpos.append(data.qpos.copy())
                    forces.append(obs.stumbling_contact_forces.copy())
                    corrections.append(
                        np.stack(
                            [
                                info.get(k, np.full(6, np.nan))
                                for k in [
                                    "retraction_correction",
                                    "stumbling_correction",
                                    "net_corrections",
                                ]
                            ]
                        )
                    )
                    masks.append(
                        info.get("stumbling_mask", np.zeros(6, dtype=bool)).copy()
                    )
                if step >= round(frames / (30 * sim.timestep)):
                    camera = mujoco.MjvCamera()
                    mujoco.mjv_defaultFreeCamera(model, camera)
                    camera.lookat = pos + [2, 0, 0]
                    camera.distance = 26
                    camera.azimuth = -95
                    camera.elevation = -20
                    gl = mujoco.mjv_camera2GLCamera(model, data, camera)
                    gl.frustum_far = 5000
                    ms.update(data)
                    render.render(
                        [renderer.View(scene="scene", target="out", camera=gl)]
                    )
                    image = Image.fromarray(rgb)
                    draw = ImageDraw.Draw(image)
                    draw.rectangle((0, 0, 960, 60), fill=(20, 25, 20))
                    draw.text(
                        (12, 8),
                        f"{encounter['case']} | {name} | {step * sim.timestep:.2f}s",
                        fill="white",
                        font=font,
                    )
                    draw.text(
                        (12, 33),
                        f"Obstacle contact: {force:.3f} kg mm/s^2 | forward: {pos[0] - initial[0]:.1f} mm",
                        fill="white",
                        font=font,
                    )
                    writer.send(np.asarray(image))
                    frames += 1
                if tilt > 1.2:
                    status = "stopped: excessive tilt"
                    break
        finally:
            writer.close()
        np.savez_compressed(
            out / "diagnostics.npz",
            trace=np.array(samples),
            body_xyz_mm=np.array(positions),
            body_names=np.array(body_names),
            joint_anchor_xyz_mm=np.array(anchors),
            joint_names=np.array(joint_names),
            qpos=np.array(qpos),
            stumbling_link_force_kg_mm_s2=np.array(forces),
            corrections=np.array(corrections),
            stumbling_mask=np.array(masks),
            correction_names=np.array(["retraction", "stumbling", "net_phase_scaled"]),
        )
        np.savetxt(
            out / "trace.csv",
            samples,
            delimiter=",",
            comments="",
            header="time_s,x_mm,y_mm,z_mm,tilt_rad,obstacle_normal_force_kg_mm_s2",
        )
        result = dict(
            initial_state_sha256=state_hash,
            case=encounter["case"],
            controller=name,
            status=status,
            duration_s=frames / 30,
            frames=frames,
            forward_mm=float(data.xpos[thorax][0] - initial[0]),
            lateral_mm=float(data.xpos[thorax][1] - initial[1]),
            max_tilt_rad=max_tilt,
            obstacle_contact_s=contact_steps * sim.timestep,
            first_contact_s=first_contact,
            peak_obstacle_normal_force_kg_mm_s2=peak_force,
            ended_past_obstacle_x=bool(
                data.xpos[thorax][0] > encounter["far_side_x_mm"] + 3
            ),
            hybrid_correction_enabled=name == "hybrid",
            correction_note="NaN for CPG/rule-based; not applicable",
            collision_scope="Existing tibia/tarsus-only contact preset; no torso/head collision pairs",
            diagnostics="100Hz body positions, world joint anchors, qpos, stumbling forces and hybrid correction arrays. Force summary checked every physics step. Shared timestep .0001 s; one controller seed.",
        )
        (out / "result.json").write_text(json.dumps(result, indent=2))
        summaries.append(result)
        print(json.dumps(result), flush=True)
    (scene / "results.json").write_text(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=4.0)
    a = parser.parse_args()
    if not np.isfinite(a.duration) or not 0 < a.duration <= 10:
        raise ValueError("Duration must be in (0,10] seconds")
    prepare(a.source.resolve(), a.output.resolve())
    for name in CASES:
        run_case(a.output.resolve() / name, a.duration)
