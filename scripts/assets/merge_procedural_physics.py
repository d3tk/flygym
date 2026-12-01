"""Add validated rigid assets and collision terrain to an existing procedural scene."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from shapely.geometry import Polygon
import yaml
import trimesh

from flygym.compose.fly.neuromechfly import DEFAULT_MUJOCO_GLOBALS_PATH
from flygym.compose.physics import ContactParams
from flygym.utils.mjcf import set_mujoco_globals
from scripts.assets.build_physics_asset import (
    collision_parts,
    distance_statistics,
    walkable_patches,
)
from scripts.assets.build_physics_scene import (
    ASSETS,
    attach_assets,
    settle,
    support_height,
)
from scripts.assets.procedural_scenes import heights_at, rectangle


def import_scene(source, stage):
    tree = ET.parse(source / "scene.xml")
    for element in tree.findall(".//*[@file]"):
        original = (source / element.attrib["file"]).resolve(strict=True)
        relative = original.relative_to(source.parent.resolve())
        copied = stage / "procedural" / relative
        copied.parent.mkdir(parents=True, exist_ok=True)
        if not copied.exists():
            shutil.copyfile(original, copied)
        element.set("file", str(copied))
    return tree.getroot()


def add_prop_colliders(root, stage, layout, prop_ids):
    catalog = {item["id"]: item for item in layout["objects"]}
    assets = root.find("asset")
    world = root.find("worldbody")
    cache = {}
    results = {}
    for prop in dict.fromkeys(prop_ids):
        if catalog.get(prop, {}).get("asset") not in {"rock", "branch"}:
            raise ValueError(
                f"{prop} is not a supported rock or branch instance in this scene"
            )
        body = world.find(f"body[@name='{prop}']")
        if body is None:
            raise ValueError(f"No procedural body for prop {prop}")
        visual_geom = body.find("geom[@type='mesh']")
        if visual_geom is None:
            raise ValueError(f"No visual mesh for prop {prop}")
        mesh = assets.find(f"mesh[@name='{visual_geom.attrib['mesh']}']")
        stem = (mesh.attrib["file"], mesh.get("scale", "1 1 1"))
        if stem not in cache:
            visual = trimesh.load_mesh(mesh.attrib["file"])
            visual.apply_scale(list(map(float, stem[1].split())))
            patch = {"upper_surface": [[0, 0, 0.5], [1, 1, 1]]}
            samples = walkable_patches(visual, patch, seed=0)["upper_surface"]
            for resolution in ([24, 24, 16], [26, 26, 17], [30, 30, 20], [40, 40, 24]):
                parts = collision_parts(
                    "patch-refined",
                    visual,
                    {
                        "patch_divisions": resolution,
                        "background_divisions": [7, 7, 4],
                        "walkable_patches": patch,
                        "patch_thickness_mm": 0.15,
                    },
                    seed=0,
                )
                errors = distance_statistics(samples, trimesh.util.concatenate(parts))
                if errors["p95_mm"] <= 0.25:
                    break
            else:
                raise ValueError(
                    f"Collision fit misses the 0.25 mm prop patch target for {prop}"
                )
            resource_dir = stage / "prop-collision" / f"mesh-{len(cache):02d}"
            resource_dir.mkdir(parents=True)
            mesh_names = []
            for index, part in enumerate(parts):
                path = resource_dir / f"{index:04d}.obj"
                part.export(path)
                mesh_name = f"prop_proxy_{len(cache):02d}_{index:04d}"
                ET.SubElement(assets, "mesh", name=mesh_name, file=str(path))
                mesh_names.append(mesh_name)
            cache[stem] = mesh_names, errors
        mesh_names, errors = cache[stem]
        transform = {
            key: visual_geom.attrib[key]
            for key in ("pos", "quat", "euler", "axisangle", "xyaxes", "zaxis")
            if key in visual_geom.attrib
        }
        for index, mesh_name in enumerate(mesh_names):
            ET.SubElement(
                body,
                "geom",
                name=f"{prop}_collision_{index:04d}",
                type="mesh",
                mesh=mesh_name,
                mass="0",
                group="3",
                rgba="0 0 0 0",
                contype="1",
                conaffinity="1",
                friction="0.8 0.005 0.0001",
                castshadow="false",
                **transform,
            )
        results[prop] = {"parts": len(mesh_names), "upper_surface_error_mm": errors}
    return results


def terrain_alignment(model, size):
    data = mujoco.MjData(model)
    terrain_ids = [model.geom(name).id for name in ("terrain", "ground_plane")]
    model.geom_group[:] = 0
    model.geom_group[terrain_ids] = [4, 5]
    model.geom_rgba[terrain_ids, 3] = 1
    mujoco.mj_forward(model, data)
    masks = np.eye(6, dtype=np.uint8)[4:]
    heightfield = model.geom_dataid[terrain_ids[1]]
    top = model.geom_pos[terrain_ids[1], 2] + model.hfield_size[heightfield, 2] + 1
    points = np.random.default_rng(0).uniform(-0.49, 0.49, (500, 2)) * size
    distances = [
        [
            mujoco.mj_ray(
                model,
                data,
                np.array([*xy, top]),
                np.array([0.0, 0.0, -1.0]),
                mask,
                True,
                -1,
                None,
            )
            for xy in points
        ]
        for mask in masks
    ]
    if np.any(np.asarray(distances) < 0):
        raise ValueError("A terrain alignment probe missed its surface")
    errors = np.abs(np.subtract(*distances))
    if errors.max() > 0.01:
        raise ValueError(f"Terrain render/collision discrepancy: {errors.max():.4g} mm")
    return {
        "samples": len(points),
        "max_mm": float(errors.max()),
        "p95_mm": float(np.percentile(errors, 95)),
    }


def build(
    source,
    library,
    output,
    assets,
    seed,
    dynamic=False,
    solid_props=(),
    *,
    placement_focus=None,
):
    if output.exists():
        raise FileExistsError(output)
    layout = json.loads((source / "layout.json").read_text())
    if not layout.get("visual_only"):
        raise ValueError("Expected a visual-only procedural scene")
    size = np.asarray(layout["active_area_mm"], dtype=float)
    raw = layout.get("heightfield_mm")
    heights = (
        np.asarray(raw, dtype=float) if (source / "terrain.obj").is_file() else None
    )
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Expected finite positive procedural terrain dimensions")
    if heights is not None and (
        heights.ndim != 2
        or min(heights.shape) < 2
        or heights.shape[0] != heights.shape[1]
        or not np.isfinite(heights).all()
    ):
        raise ValueError("Expected a finite square procedural height grid")
    spawn = list(layout["spawn_locations"][0]["xyz_mm"])
    if heights is not None:
        spawn[2] = (
            float(heights_at(heights, 1, [np.asarray(spawn[:2]) / size])[0]) + 0.7
        )
    else:
        spawn[2] = 0.7

    rng = np.random.default_rng(seed)
    arena = Polygon(rectangle([0, 0], size))
    occupied = [Polygon(rectangle(spawn[:2], [16, 16]))]
    occupied.extend(
        Polygon(obj["footprint_xy_mm"]).convex_hull
        for obj in layout["objects"]
        if len(obj.get("footprint_xy_mm", [])) >= 3
    )
    occupied.extend(
        Polygon(surface["polygon_xy_mm"]).convex_hull
        for surface in layout.get("support_surfaces", [])
        if surface.get("z_mm", 0) > 0
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "scene"
        stage.mkdir()
        root = import_scene(source, stage)
        prop_reports = add_prop_colliders(root, stage, layout, solid_props)
        xml = ET.tostring(root, encoding="unicode")
        versions, registry = {}, {}
        for name in dict.fromkeys(assets):
            if name not in ASSETS:
                raise ValueError(f"Unknown validated asset: {name}")
            if name not in registry:
                bundle = library / name
                metadata = yaml.safe_load((bundle / "manifest.yaml").read_text())
                cache = json.loads((bundle / "cache.json").read_text())
                if metadata["collision"]["walkable_validation"] != "passed":
                    raise ValueError(f"Unvalidated collider for {name}")
                for file, digest in cache["outputs"].items():
                    path = (bundle / file).resolve()
                    if (
                        not path.is_relative_to(bundle.resolve())
                        or hashlib.sha256(path.read_bytes()).hexdigest() != digest
                    ):
                        raise ValueError(f"Modified asset resource: {name}/{file}")
                versions[name] = cache["key"]
                registry[name] = metadata
                shutil.copytree(bundle, stage / "assets" / name)

        def propose():
            placements = []
            footprints = occupied.copy()
            for name in assets:
                diameter = np.linalg.norm(registry[name]["geometry"]["dimensions_mm"])
                candidates = (
                    rng.uniform(-size / 2, size / 2, (500, 2))
                    if placement_focus is not None
                    else None
                )
                if candidates is not None:
                    order = np.argsort(
                        np.linalg.norm(candidates - placement_focus, axis=1)
                    )
                    candidates = candidates[order]
                for i in range(500):
                    xy = (
                        rng.uniform(-size / 2, size / 2)
                        if candidates is None
                        else candidates[i]
                    )
                    corners = rectangle(xy, [diameter, diameter])
                    footprint = Polygon(corners)
                    if arena.contains(footprint) and all(
                        footprint.distance(other) >= 4 for other in footprints
                    ):
                        break
                else:
                    raise ValueError(f"No clear space for {name} in {source.name}")
                footprints.append(footprint)
                yaw = rng.uniform(-np.pi, np.pi)
                placements.append(
                    {
                        "id": f"physics_{len(placements):02}",
                        "asset": name,
                        "mobility": "dynamic" if dynamic else "static",
                        "initial_pos_mm": [
                            *xy,
                            support_height(heights, 1, corners / size) + 3,
                        ],
                        "initial_quat_wxyz": [
                            float(np.cos(yaw / 2)),
                            0,
                            0,
                            float(np.sin(yaw / 2)),
                        ],
                    }
                )

            return placements

        def compose(settling):
            world = mujoco.MjSpec.from_string(xml)
            set_mujoco_globals(world, DEFAULT_MUJOCO_GLOBALS_PATH)
            world.stat.extent = float(max(size))
            if dynamic:
                world.memory = 256 * 1024**2
            world.visual.map.zfar = 100
            contact = ContactParams()
            ground = dict(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[*size / 2, 1])
            if heights is not None:
                low = float(heights.min())
                span = max(float(np.ptp(heights)), 1e-6)
                world.add_hfield(
                    name="physics_terrain",
                    nrow=heights.shape[0],
                    ncol=heights.shape[1],
                    size=[*size / 2, span, 1],
                    userdata=((heights - low) / span).ravel(),
                )
                ground = dict(
                    type=mujoco.mjtGeom.mjGEOM_HFIELD,
                    hfieldname="physics_terrain",
                    pos=[0, 0, low],
                )
            world.worldbody.add_geom(
                name="ground_plane",
                **ground,
                rgba=[0, 0, 0, 0],
                group=3,
                castshadow=False,
                priority=1,
                condim=6,
                friction=[1, 0.02, 0.01],
                solref=contact.get_solref_tuple(),
                solimp=contact.get_solimp_tuple(),
            )
            attach_assets(world, registry, stage / "assets", placements, settling)
            return world

        failures = []
        for _ in range(8):
            try:
                placements = propose()
                metrics = settle(compose(True), placements, float(max(size)))
                if any(
                    np.any(np.abs(item["settled_pos_mm"][:2]) >= size / 2)
                    for item in placements
                ):
                    raise ValueError("An asset settled outside the procedural terrain")
                break
            except ValueError as error:
                failures.append(str(error))
        else:
            raise ValueError(
                f"Could not place and settle assets in {source.name}: {failures}"
            )
        root = ET.fromstring(compose(False).to_xml())
        for tag in root.findall(".//*[@file]"):
            tag.set("file", str(Path(tag.attrib["file"]).relative_to(stage)))
        ET.ElementTree(root).write(stage / "scene.xml", encoding="unicode")
        model = mujoco.MjSpec.from_file(str(stage / "scene.xml")).compile()
        alignment = terrain_alignment(model, size) if heights is not None else None
        (stage / "scene-spec.json").write_text(
            json.dumps({"spawn_mm": spawn, "seed": seed}, indent=2)
        )
        (stage / "scene-report.json").write_text(
            json.dumps(
                {
                    "source_scene": source.name,
                    "source_scene_sha256": hashlib.sha256(
                        (source / "scene.xml").read_bytes()
                    ).hexdigest(),
                    "terrain_alignment": alignment,
                    "spawn_world_mm": spawn,
                    "instances": placements,
                    "asset_versions": versions,
                    "settling": metrics,
                    "rejected_attempts": failures,
                    "terrain_collision": "displacement_heightfield"
                    if heights is not None
                    else "plane",
                    "original_props": [item["id"] for item in layout["objects"]],
                    "solid_props": prop_reports,
                },
                indent=2,
            )
        )
        shutil.copyfile(source / "layout.json", stage / "procedural-layout.json")
        attribution = source.parent / "ATTRIBUTION.md"
        if attribution.is_file():
            shutil.copyfile(attribution, stage / attribution.name)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--asset", action="append", choices=sorted(ASSETS), required=True
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dynamic",
        action="store_true",
        help="Keep the added objects movable after settling",
    )
    parser.add_argument(
        "--solid-prop",
        action="append",
        default=[],
        metavar="ID",
        help="Fit a static collider to a named procedural rock or branch",
    )
    args = parser.parse_args()
    build(
        args.source.resolve(),
        args.library.resolve(),
        args.output.resolve(),
        args.asset,
        args.seed,
        args.dynamic,
        args.solid_prop,
    )
