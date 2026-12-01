"""Run the existing hybrid walking controller in a generated rigid scene."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from flygym import Simulation
from flygym.compose import FlatGroundWorld
from flygym.utils.math import Rotation3D
from flygym_demo.complex_terrain import (
    HybridController,
    HybridControllerObservation,
    HybridTurningController,
    LocomotionAction,
    PreprogrammedSteps,
    apply_locomotion_action,
    make_locomotion_fly,
)


def rollout(
    scene,
    duration=0.25,
    snapshot=None,
    approach_start_mm=None,
    probe_object_prefix=None,
    frame_callback=None,
    flex_initial=None,
    flex_contact=True,
    *,
    control_trace=None,
    step_callback=None,
    steering_callback=None,
    start_world_mm=None,
    asset_collisions=True,
):
    world = FlatGroundWorld()
    spec = world.mjcf_root
    colliders = set()
    if scene is not None:
        spec.delete(world.ground_geom)
        child = mujoco.MjSpec.from_file(str(scene / "scene.xml"))
        child.meshdir = child.texturedir = str(scene.resolve())
        if any(t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX for t in child.textures):
            spec.delete(spec.texture("skybox"))
        spec.attach(child, prefix="", frame=spec.worldbody.add_frame())
        spec.memory = max(spec.memory, child.memory)
        for geom in spec.geoms:
            if "_collision" in geom.name:
                if asset_collisions:
                    colliders.add(geom.name)
                else:
                    geom.contype = geom.conaffinity = 0
        world.ground_geoms = [
            geom
            for geom in spec.geoms
            if geom.name == "ground_plane" or geom.name in colliders
        ]
    fly = make_locomotion_fly(name="walker", add_adhesion=True, colorize=True)
    if step_callback is not None:
        fly.add_vision()
    definition, report = {}, {}
    if scene is not None:
        definition = json.loads((scene / "scene-spec.json").read_text())
        report = json.loads((scene / "scene-report.json").read_text())
    spawn = report.get("spawn_world_mm", definition.get("spawn_mm", [0, 0, 0.7]))
    if start_world_mm is not None:
        spawn = start_world_mm
    if approach_start_mm is not None:
        if len(approach_start_mm) != 3 or not np.isfinite(approach_start_mm).all():
            raise ValueError("Approach start must be a finite world-space [x, y, z]")
        spawn = approach_start_mm
    world.add_fly(
        fly,
        spawn,
        Rotation3D("quat", [1, 0, 0, 0]),
        bodysegs_with_ground_contact="tibia_tarsus_only",
        add_ground_contact_sensors=False,
    )
    if definition.get("deformation") == "pinned_leaf":
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
        spec.option.noslip_iterations = 0
    if (snapshot or frame_callback) and approach_start_mm is not None:
        spec.worldbody.add_light(
            name="approach_fill",
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            dir=[1, 0.6, -0.2],
            intensity=40000,
            castshadow=False,
        )
    if flex_initial is not None and flex_contact:
        for shell in spec.flexes:
            shell.conaffinity |= 4
        toes = {
            pair.geomname1
            for pair in spec.pairs
            if pair.geomname2 == "ground_plane" and "tarsus" in pair.geomname1
        }
        for name in toes:
            spec.geom(name).contype |= 4
    simulation = Simulation(world)
    model, data = simulation.mj_model, simulation.mj_data
    controller_type = (
        HybridController if steering_callback is None else HybridTurningController
    )
    controller = controller_type(
        timestep=simulation.timestep,
        preprogrammed_steps=PreprogrammedSteps(),
        output_dof_order=fly.get_actuated_jointdofs_order("position"),
    )
    simulation.reset()
    if flex_initial is not None:
        with np.load(flex_initial) as settled:
            for name, address in zip(settled["names"], settled["adr"], strict=True):
                if name.startswith("demo_elastic_leaf"):
                    data.qpos[model.joint(str(name)).qposadr[0]] = settled["qpos"][
                        address
                    ]
    simulation.forward()
    controller.reset(seed=0)
    apply_locomotion_action(
        simulation,
        fly.name,
        LocomotionAction(
            joint_angles=controller.preprogrammed_steps.default_pose_by_dof_order(
                controller.output_dof_order
            ),
            adhesion_onoff=np.ones(6, dtype=bool),
        ),
    )
    ground_id = model.geom("ground_plane").id
    object_ids = {model.geom(name).id for name in colliders}
    fly_ids = {
        i for i in range(model.ngeom) if model.geom(i).name.startswith("walker/")
    }

    def asset_contacts():
        return [
            contact
            for contact in data.contact
            if contact.efc_address >= 0
            and fly_ids.intersection(contact.geom)
            and object_ids.intersection(contact.geom)
        ]

    def flex_contacts():
        if flex_initial is None:
            return []
        return [
            c
            for c in data.contact
            if c.efc_address >= 0
            and np.any(c.flex >= 0)
            and fly_ids.intersection(c.geom)
        ]

    if approach_start_mm is not None:
        for _ in range(round(0.05 / simulation.timestep)):
            if asset_contacts() or flex_contacts():
                raise ValueError(
                    "Approach begins in asset contact or contacts during warmup"
                )
            simulation.step()
        if asset_contacts() or flex_contacts():
            raise ValueError("Approach contacts an asset during warmup")
    else:
        simulation.warmup(0.05)
    flex_steps = 0
    first_flex_s = None
    min_flex_gap = None
    peak_flex_force = 0.0
    first_contact_s = None
    walking_contacts = set()
    walking_contact_pose = None
    min_walking_gap = None
    ground_steps = object_steps = 0
    thorax = data.body("walker/c_thorax")
    start = thorax.xpos.copy()
    baked_leaf = definition.get("deformation") == "settled_leaf"
    if baked_leaf:
        if model.nflex:
            raise ValueError("Settled leaf unexpectedly retained a live flex")
        surface = model.geom("demo_surface").id
        surface_pos = data.geom_xpos[surface].copy()
        surface_rotation = data.geom_xmat[surface].copy()
    min_leaf_clearance = None

    frame_number = 0
    if step_callback is not None:
        step_callback(0, simulation)
    if frame_callback:
        frame_callback(model, data, thorax.xpos.copy(), False)
        frame_number = 1
    completed_steps = 0
    stop = False
    for step in range(round(duration / simulation.timestep)):
        if control_trace is None:
            observation = HybridControllerObservation.from_sim(simulation, fly.name)
            action = (
                controller.step(observation)
                if steering_callback is None
                else controller.step(steering_callback(data), observation)
            )
            apply_locomotion_action(simulation, fly.name, action)
        else:
            data.ctrl[:] = control_trace[step]
        simulation.step()
        completed_steps = step + 1
        stop = (
            step_callback is not None
            and step_callback(completed_steps, simulation) is True
        )
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise ValueError("Nonfinite fly rollout")
        active = [
            set(contact.geom) for contact in data.contact if contact.efc_address >= 0
        ]
        ground_steps += any(ground_id in pair and pair & fly_ids for pair in active)
        if baked_leaf:
            origin = thorax.xpos + [0, 0, 500]
            hit = mujoco.mj_rayMesh(
                model, data, surface, origin, np.array([0.0, 0.0, -1.0])
            )
            if hit >= 0:
                clearance = hit - 500
                min_leaf_clearance = (
                    clearance
                    if min_leaf_clearance is None
                    else min(min_leaf_clearance, clearance)
                )
        hits_this_step = asset_contacts()
        if hits_this_step:
            object_steps += 1
            walking_contacts.update(
                model.geom(g).name
                for contact in hits_this_step
                for g in object_ids.intersection(contact.geom)
            )
            closest = min(hits_this_step, key=lambda contact: contact.dist)
            if min_walking_gap is None or closest.dist < min_walking_gap:
                min_walking_gap = float(closest.dist)
                if snapshot and approach_start_mm is not None:
                    walking_contact_pose = (
                        data.qpos.copy(),
                        closest.pos.copy(),
                        thorax.xpos.copy(),
                    )
            if first_contact_s is None:
                first_contact_s = (step + 1) * simulation.timestep
        hits_flex = flex_contacts()
        if hits_flex:
            flex_steps += 1
            if first_flex_s is None:
                first_flex_s = (step + 1) * simulation.timestep
            gap = min(float(c.dist) for c in hits_flex)
            min_flex_gap = gap if min_flex_gap is None else min(min_flex_gap, gap)
            for i, c in enumerate(data.contact):
                if (
                    c.efc_address >= 0
                    and np.any(c.flex >= 0)
                    and fly_ids.intersection(c.geom)
                ):
                    wrench = np.empty(6)
                    mujoco.mj_contactForce(model, data, i, wrench)
                    peak_flex_force = max(peak_flex_force, float(wrench[0]))
        if frame_callback and step + 1 >= round(
            frame_number / 30 / simulation.timestep
        ):
            frame_callback(
                model, data, thorax.xpos.copy(), bool(hits_this_step or hits_flex)
            )
            frame_number += 1
        if stop:
            break
    if duration > 0 and not ground_steps:
        raise ValueError("The fly rollout never contacted the ground")
    displacement = (thorax.xpos - start).tolist()
    if (
        approach_start_mm is not None
        and flex_initial is None
        and (min_walking_gap is None or min_walking_gap >= 0)
    ):
        raise ValueError(f"Approach walked {displacement} mm without touching an asset")
    walking_report = {
        "duration_s": completed_steps * simulation.timestep if stop else duration,
        "fly_ground_contact_steps": ground_steps,
        "fly_asset_contact_steps": object_steps,
        "walking_asset_contacts": sorted(walking_contacts),
        "first_walking_asset_contact_s": first_contact_s,
        "min_walking_asset_gap_mm": min_walking_gap,
        "spawn_world_mm": list(spawn),
        "thorax_displacement_mm": displacement,
    }
    if baked_leaf:
        fixed = np.array_equal(surface_pos, data.geom_xpos[surface]) and np.array_equal(
            surface_rotation, data.geom_xmat[surface]
        )
        if not fixed:
            raise ValueError("Baked leaf moved during rollout")
        if min_leaf_clearance is not None and min_leaf_clearance < -0.05:
            raise ValueError(
                f"Thorax passed below the visible leaf: {min_leaf_clearance:.3f} mm"
            )
        if approach_start_mm is not None:
            if not any(
                name.startswith("demo_leaf_collision_") for name in walking_contacts
            ):
                raise ValueError("Approach did not contact the baked leaf")
            if min_walking_gap < -0.1:
                raise ValueError(f"Excessive contact overlap: {min_walking_gap:.3f} mm")
        walking_report["fixed_leaf"] = fixed
        walking_report["minimum_thorax_clearance_over_leaf_mm"] = min_leaf_clearance
    if flex_initial is not None:
        return {
            **walking_report,
            "fly_flex_contact_steps": flex_steps,
            "first_flex_contact_s": first_flex_s,
            "min_flex_gap_mm": min_flex_gap,
            "peak_flex_normal_force": peak_flex_force,
        }
    if (frame_callback or step_callback is not None) and not snapshot:
        return walking_report
    # Controlled fly-asset contact uses the same model and explicit world pairs as the rollout.
    # Reset the walking pose and move the whole fly, preserving its neutral joint state.
    simulation.reset()
    simulation.forward()
    tarsus = model.geom(f"{fly.name}/lf_tarsus5").id
    root = int(model.jnt_qposadr[int(model.body(f"{fly.name}/c_thorax").jntadr[0])])
    original = data.qpos[root : root + 3].copy()
    tarsus_pos = data.geom_xpos[tarsus].copy()
    positions = []
    probe_ids = {
        i
        for i in object_ids
        if probe_object_prefix is None
        or model.geom(i).name.startswith(probe_object_prefix + "_")
    }
    if not probe_ids:
        raise ValueError(
            f"No collider matches the requested probe object: {probe_object_prefix}"
        )
    for ident in sorted(probe_ids):
        geom = model.geom(ident)
        if geom.type[0] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        asset_mesh = int(geom.dataid[0])
        start_vertex = model.mesh_vertadr[asset_mesh]
        stop_vertex = start_vertex + model.mesh_vertnum[asset_mesh]
        points = (
            model.mesh_vert[start_vertex:stop_vertex]
            @ data.geom_xmat[ident].reshape(3, 3).T
            + data.geom_xpos[ident]
        )
        positions.append(points[np.argmax(points[:, 2])])
    if not positions:
        raise ValueError("No mesh collider available for the actual tarsus probe")
    top = max(positions, key=lambda point: point[2])
    for depth in (0.05, 0.1, 0.2):
        data.qpos[root : root + 3] = original + top - tarsus_pos - [0, 0, depth]
        mujoco.mj_forward(model, data)
        hits = {
            int(g)
            for c in data.contact
            if tarsus in c.geom
            for g in c.geom
            if int(g) in probe_ids
        }
        if hits:
            break
    else:
        raise ValueError(
            "The controlled real tarsus probe did not contact an asset collider"
        )
    if snapshot:
        from mujoco import mjrf
        from scripts.assets.render_physics_evidence import capture_state

        camera = model.camera("overview")
        if walking_contact_pose is not None:
            pose, contact_point, fly_center = walking_contact_pose
            data.qpos[:] = pose
            top = (contact_point + fly_center) / 2
            position = top + [-12, -8, 3]
            camera.fovy[0] = 34
        else:
            position = top + [2.5, -6, 4]
        forward = top - position
        forward /= np.linalg.norm(forward)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        camera.pos[:] = position
        mujoco.mju_mat2Quat(camera.quat, np.column_stack((right, up, -forward)).ravel())
        mujoco.mj_forward(model, data)
        context = mjrf.Context(
            mjrf.ContextConfig(
                graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN,
                software_rendering=False,
            )
        )
        capture_state(context, model, data, snapshot)
    return {
        **walking_report,
        "controlled_tarsus_contacts": [model.geom(i).name for i in sorted(hits)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--duration", default=0.25, type=float)
    parser.add_argument(
        "--snapshot",
        type=Path,
        help="Filament view of walking contact when an approach is requested",
    )
    parser.add_argument(
        "--approach-start-mm", nargs=3, type=float, metavar=("X", "Y", "Z")
    )
    parser.add_argument(
        "--probe-object", help="Restrict the controlled contact to this instance ID"
    )
    args = parser.parse_args()
    if args.output.exists() or (args.snapshot and args.snapshot.exists()):
        parser.error("Use new output paths")
    result = rollout(
        args.scene.resolve(),
        args.duration,
        args.snapshot,
        args.approach_start_mm,
        args.probe_object,
    )
    with args.output.open("x") as file:
        json.dump(result, file, indent=2)
