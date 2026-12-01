"""Build a pinned elastic leaf shell and validate a load/unload cycle."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import Delaunay
import trimesh

from scripts.assets.build_physics_asset import vector


def shell(visual):
    mesh = trimesh.load_mesh(visual)
    lower, upper = mesh.bounds
    x, y = np.meshgrid(
        np.linspace(lower[0], upper[0], 23), np.linspace(lower[1], upper[1], 13)
    )
    xy = np.column_stack((x.ravel(), y.ravel()))
    origins = np.column_stack((xy, np.full(len(xy), upper[2] + 1)))
    points, _, _ = mesh.ray.intersects_location(
        origins, np.broadcast_to([0, 0, -1], origins.shape), multiple_hits=False
    )
    points = points[np.lexsort((points[:, 1], points[:, 0]))]
    faces = Delaunay(points[:, :2]).simplices
    edges = points[faces][:, :, :2] - points[faces][:, [1, 2, 0], :2]
    max_edge = 1.5 * np.linalg.norm((upper - lower)[:2] / [22, 12])
    faces = faces[(np.linalg.norm(edges, axis=2) < max_edge).all(axis=1)]
    mesh = trimesh.Trimesh(points, faces, process=False)
    mesh = max(mesh.split(only_watertight=False), key=lambda part: part.area)
    points, faces = mesh.vertices.copy(), mesh.faces.copy()
    points -= [*points.mean(0)[:2], points[:, 2].min() - 15]
    base = np.where(points[:, 0] <= points[:, 0].min() + (upper[0] - lower[0]) * 0.08)[
        0
    ]
    return points, faces, base


def component(visual):
    points, faces, base = shell(visual)
    root = ET.Element("mujoco")
    world = ET.SubElement(root, "worldbody")
    flex = ET.SubElement(
        world,
        "flexcomp",
        name="elastic_leaf",
        type="direct",
        dim="2",
        point=vector(points.ravel()),
        element=vector(faces.ravel()),
        mass="2",
        radius=".2",
        rgba=".46 .31 .15 1",
    )
    ET.SubElement(flex, "pin", id=vector(base))
    ET.SubElement(flex, "contact", friction="0 0 0")
    ET.SubElement(
        flex,
        "elasticity",
        young="3e6",
        poisson=".3",
        thickness=".4",
        damping=".04",
        elastic2d="both",
    )
    return flex, int(np.argmax(points[:, 0])), base


def fixture(flex):
    root = ET.Element("mujoco")
    ET.SubElement(
        root, "option", gravity="0 0 -9810", timestep=".0002", integrator="discrete"
    )
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(
        world,
        "geom",
        name="ground",
        type="plane",
        size="400 400 1",
        priority="1",
        friction="0 0 0",
        solref=".001 1",
        solimp=".98 .99 .001",
    )
    ET.SubElement(
        world,
        "light",
        directional="true",
        pos="-200 -300 500",
        dir=".4 .6 -1",
        intensity="80000",
    )
    ET.SubElement(
        world,
        "camera",
        name="overview",
        pos="0 -570 410",
        xyaxes="1 0 0 0 .58 .82",
        fovy="40",
    )
    world.append(flex)
    return root


def exercise(root, tip, base, dt):
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.option.timestep = dt
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pins = data.flexvert_xpos[base].copy()
    body = model.body(f"elastic_leaf_{tip}").id
    block = round(0.01 / dt)
    trace = []
    contacts = 0
    pin_error = 0.0
    min_vertex_z = float(data.flexvert_xpos[:, 2].min())
    for step in range(850):
        # Let gravity settle, ramp a downward force up and back down, then recover.
        force = 1250 * max(0, 1 - abs(step - 460) / 60)
        data.xfrc_applied[body, 2] = -force
        mujoco.mj_step(model, data, nstep=block)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise ValueError("Nonfinite deformable state")
        contacts += int(data.ncon > 0)
        pin_error = max(
            pin_error, float(np.max(np.abs(pins - data.flexvert_xpos[base])))
        )
        min_vertex_z = min(min_vertex_z, float(data.flexvert_xpos[:, 2].min()))
        trace.append((data.time, force, data.flexvert_xpos[tip, 2]))
    trace = np.asarray(trace)
    rest = float(trace[399, 2])
    deflection = rest - float(trace[400:521, 2].min())
    recovery = abs(rest - float(trace[-1, 2]))
    if pin_error > 1e-7 or deflection < 0.5 or recovery > max(0.5, 0.1 * deflection):
        raise ValueError(
            f"Deformation failed: {pin_error=}, {deflection=}, {recovery=}"
        )
    if not contacts:
        raise ValueError("No shell-floor contact during load cycle")
    if min_vertex_z < -0.25:
        raise ValueError(
            f"Leaf shell tunneled through the floor: {min_vertex_z=}, {contacts=}"
        )
    return trace, {
        "tip_deflection_mm": deflection,
        "recovery_error_mm": recovery,
        "max_pin_error_mm": pin_error,
        "min_vertex_z_mm": min_vertex_z,
        "frames_with_contacts": contacts,
    }


def build(visual, output):
    flex, tip, base = component(visual)
    root = fixture(flex)
    trace, metrics = exercise(root, tip, base, 0.0002)
    _, fine = exercise(root, tip, base, 0.0001)
    delta = abs(metrics["tip_deflection_mm"] - fine["tip_deflection_mm"])
    if delta > max(0.25, 0.05 * fine["tip_deflection_mm"]):
        raise ValueError(f"Timestep-halving changed deflection by {delta:.3f} mm")
    output.mkdir(parents=True, exist_ok=False)
    ET.ElementTree(root).write(output / "scene.xml", encoding="unicode")
    np.savetxt(
        output / "force-deflection.csv",
        trace,
        delimiter=",",
        header="time_s,force_g_mm_s2,tip_z_mm",
        comments="",
    )
    (output / "deformation.json").write_text(
        json.dumps(
            {
                "material_provenance": "estimated",
                "mass_g": 2,
                "thickness_mm": 0.4,
                "young_pa": 3e6,
                "poisson": 0.3,
                "damping_s": 0.04,
                "tip_vertex": tip,
                "pinned_vertices": base.tolist(),
                "coarse": metrics,
                "fine": fine,
                "timestep_deflection_delta_mm": delta,
            },
            indent=2,
        )
        + "\n"
    )
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.plot(trace[400:521, 1] * 1e-6, trace[399, 2] - trace[400:521, 2])
    ax.set(xlabel="Applied force (N)", ylabel="Downward tip deflection (mm)")
    fig.savefig(output / "force-deflection.png", dpi=160)
    plt.close(fig)


def bake(visual, output):
    from scipy.spatial.transform import Rotation

    points, faces, _ = shell(visual)
    flex, _, _ = component(visual)
    flex.remove(flex.find("pin"))
    root = fixture(flex)
    root.find("./worldbody/geom").set("friction", ".6 .02 .01")
    candidates = []
    for angles in ([0, 0], [15, 0], [0, -25]):
        start = Rotation.from_euler("xy", angles, degrees=True).apply(points)
        start[:, 2] += 3 - start[:, 2].min()
        flex.set("point", vector(start.ravel()))
        model = mujoco.MjSpec.from_string(
            ET.tostring(root, encoding="unicode")
        ).compile()
        data = mujoco.MjData(model)
        mujoco.mj_step(model, data, nstep=20000)
        mujoco.mj_forward(model, data)
        settled = data.flexvert_xpos.copy()
        data.qvel.reshape(-1, 3)[:, 0] += 2
        mujoco.mj_step(model, data, nstep=5000)
        mujoco.mj_forward(model, data)
        drift = float(np.linalg.norm(data.flexvert_xpos - settled, axis=1).max())
        if np.isfinite(settled).all() and drift <= 0.5 and settled[:, 2].min() > -0.25:
            candidates.append((float(settled[:, 2].mean()), angles, drift, settled))
    if not candidates:
        raise ValueError("No unpinned leaf pose passed the disturbance check")
    _, angles, drift, vertices = min(candidates, key=lambda candidate: candidate[0])
    vertices[:, :2] -= (vertices[:, :2].min(0) + vertices[:, :2].max(0)) / 2
    vertices[:, 2] -= vertices[:, 2].min()
    output.mkdir(parents=True, exist_ok=False)
    component_xml = ET.Element("mujoco")
    assets = ET.SubElement(component_xml, "asset")
    body = ET.SubElement(
        ET.SubElement(component_xml, "worldbody"), "body", name="settled_leaf"
    )
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.export(output / "surface.obj")
    ET.SubElement(assets, "mesh", name="surface", file="surface.obj")
    ET.SubElement(
        body,
        "geom",
        name="surface",
        type="mesh",
        mesh="surface",
        rgba=".46 .31 .15 1",
        mass="0",
        contype="0",
        conaffinity="0",
    )
    for index, triangle in enumerate(mesh.triangles):
        # Each upper collision face uses the exact three rendered vertices.
        prism = trimesh.convex.convex_hull(
            np.vstack([triangle, triangle - [0, 0, 0.15]])
        )
        name = f"leaf_collision_{index}"
        prism.export(output / f"{name}.obj")
        ET.SubElement(assets, "mesh", name=name, file=f"{name}.obj")
        ET.SubElement(
            body,
            "geom",
            name=name,
            type="mesh",
            mesh=name,
            rgba="0 0 0 0",
            group="3",
            mass="0",
            castshadow="false",
        )
    ET.ElementTree(component_xml).write(output / "scene.xml", encoding="unicode")
    model = mujoco.MjSpec.from_file(str(output / "scene.xml")).compile()
    if model.nflex or model.njnt:
        raise ValueError("Baked leaf must be fixed")
    data = mujoco.MjData(model)
    model.geom_rgba[:, 3] = 1
    mujoco.mj_forward(model, data)
    groups = np.eye(6, dtype=np.uint8)
    errors = []
    bounds = mesh.bounds
    for xy in np.random.default_rng(0).uniform(bounds[0, :2], bounds[1, :2], (500, 2)):
        origin = np.array([*xy, bounds[1, 2] + 1])
        down = np.array([0.0, 0.0, -1.0])
        visual_hit = mujoco.mj_ray(model, data, origin, down, groups[0], True, -1, None)
        if visual_hit >= 0:
            collider_hit = mujoco.mj_ray(
                model, data, origin, down, groups[3], True, -1, None
            )
            if collider_hit < 0:
                raise ValueError("Visible shell has no collision at a sampled location")
            errors.append(abs(visual_hit - collider_hit))
    if not errors or max(errors) > 0.001:
        raise ValueError("Baked visual and collision surfaces disagree")
    (output / "bake.json").write_text(
        json.dumps(
            {
                "passing_poses": len(candidates),
                "initial_tilt_deg": angles,
                "max_drift_after_disturbance_mm": drift,
                "collision_parts": len(faces),
                "bounds_mm": mesh.bounds.tolist(),
                "surface_ray_hits": len(errors),
                "max_top_surface_error_mm": max(errors),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--visual", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bake", action="store_true")
    args = parser.parse_args()
    (bake if args.bake else build)(args.visual, args.output)
