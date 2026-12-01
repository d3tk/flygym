"""Measure physical first contact at representative walkable patch points."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import trimesh
import yaml

from flygym.compose.physics import ContactParams
from scripts.assets.build_physics_asset import cavity_probes, walkable_patches


def cavity_clearance(visual, compound):
    from shapely import distance, points, polygons, union_all

    def footprint(mesh):
        triangles = mesh.triangles[:, :, :2]
        ab = triangles[:, 1] - triangles[:, 0]
        ac = triangles[:, 2] - triangles[:, 0]
        nondegenerate = np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]) > 1e-12
        return union_all(polygons(triangles[nondegenerate]))

    hull = visual.convex_hull
    origins, _ = cavity_probes(visual, hull)
    if not len(origins):
        raise ValueError("No overhead peel-cavity probes found")
    probes = points(origins[:, :2])
    boundary = distance(probes, footprint(hull).boundary)
    report = {"probe_count": len(origins)}
    for name, surface in (("visual", visual), ("collider", compound)):
        diameters = 2 * np.minimum(boundary, distance(probes, footprint(surface)))
        report[name] = {
            "minimum_mm": float(diameters.min()),
            "median_mm": float(np.median(diameters)),
            "maximum_mm": float(diameters.max()),
        }
    return report


def probe(bundle, seed=0):
    manifest = yaml.safe_load((bundle / "manifest.yaml").read_text())
    name = manifest["name"]
    collider = manifest["collision"]["selected_baseline"]
    spec = mujoco.MjSpec.from_file(str(bundle / f"{collider}-static.xml"))
    visual = trimesh.load_mesh(bundle / "high/visual.obj")
    regions = manifest["collision"]["walkable_patch_bounds_normalized"]
    patches = walkable_patches(visual, regions, seed)
    body = spec.worldbody.add_body(name="tarsus_proxy")
    body.add_freejoint()
    params = ContactParams()
    radius = 0.05
    body.add_geom(
        name="tarsus_proxy",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[radius, 0, 0],
        mass=1e-6,
        margin=params.margin,
        solref=params.get_solref_tuple(),
        solimp=params.get_solimp_tuple(),
        priority=1,
        friction=[
            params.sliding_friction,
            params.torsional_friction,
            params.rolling_friction,
        ],
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    proxy = model.geom("tarsus_proxy").id
    collider_ids = {
        i
        for i in range(model.ngeom)
        if model.geom(i).name.startswith(f"{name}_collision")
    }
    outcomes = {}
    for patch, points in patches.items():
        # Probe the upper portion of the designated surface, where a vertical approach is possible.
        point = points[np.argsort(points[:, 2])[int(0.9 * len(points))]]
        ray_start = np.array([[*point[:2], visual.bounds[1, 2] + 1]])
        hit, _, _ = visual.ray.intersects_location(
            ray_start, [[0, 0, -1]], multiple_hits=False
        )
        if len(hit) != 1:
            raise ValueError(f"No visible surface under patch point {patch}")
        surface_z = float(hit[0, 2])
        contact_at = None
        for z in np.arange(surface_z + 3, surface_z - 3, -0.025):
            data.qpos[:3] = [*point[:2], z + radius]
            mujoco.mj_forward(model, data)
            if any(
                proxy in c.geom and collider_ids.intersection(c.geom)
                for c in data.contact
            ):
                contact_at = float(z)
                break
        offset = None if contact_at is None else contact_at - surface_z
        outcomes[patch] = {
            "xy_mm": point[:2].tolist(),
            "visual_surface_z_mm": surface_z,
            "probe_bottom_at_contact_z_mm": contact_at,
            "offset_mm": offset,
            "passed": offset is not None and abs(offset) <= 0.25,
        }
    report = {
        "asset": name,
        "collision_method": collider,
        "radius_mm": radius,
        "patches": outcomes,
    }

    if name == "banana_peel":
        compound = trimesh.util.concatenate(
            [
                trimesh.load_mesh(bundle / Path(spec.mesh(geom.meshname).file))
                for geom in spec.geoms
                if geom.name.startswith(f"{name}_collision")
            ]
        )
        report["overhead_cavity_clear_diameter_mm"] = cavity_clearance(visual, compound)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = probe(args.bundle.resolve())
    with args.output.open("x") as report:
        json.dump(result, report, indent=2)
    if not all(patch["passed"] for patch in result["patches"].values()):
        raise SystemExit("At least one physical patch probe exceeded 0.25 mm")
