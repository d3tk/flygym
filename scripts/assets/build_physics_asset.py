"""Build and validate rigid components from a calibrated textured bundle."""

import argparse
import hashlib
import json
from importlib.metadata import version as package_version
from pathlib import Path
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import trimesh
import yaml

from flygym.compose.fly import NeuroMechFly
from flygym.compose.physics import ContactParams
from flygym.compose.world import FlatGroundWorld
from flygym.utils.math import Rotation3D


DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2] / "asset_library/physics_assets.json"
)


def vector(values):
    return " ".join(map(str, values))


def surface_error(source, target, seed):
    points, _ = trimesh.sample.sample_surface(source, 2048, seed=seed)
    return distance_statistics(points, target)


def distance_statistics(points, target):
    # Proximity queries allocate candidate triangles per point, so bound batch size.
    distances = np.concatenate(
        [
            trimesh.proximity.closest_point(target, chunk)[1]
            for chunk in np.array_split(points, max(1, int(np.ceil(len(points) / 128))))
        ]
    )
    return {
        "median_mm": float(np.median(distances)),
        "p95_mm": float(np.percentile(distances, 95)),
        "p99_mm": float(np.percentile(distances, 99)),
        "max_mm": float(distances.max()),
        "fraction_over_0_1_mm": float(np.mean(distances > 0.1)),
        "fraction_over_0_25_mm": float(np.mean(distances > 0.25)),
    }


def walkable_patches(visual, regions, seed):
    points, face_ids = trimesh.sample.sample_surface(visual, 16384, seed=seed)
    coordinates = (points - visual.bounds[0]) / visual.extents
    result = {}
    for name, (low, high) in regions.items():
        selected = np.all((coordinates >= low) & (coordinates <= high), axis=1)
        selected &= visual.face_normals[face_ids, 2] > 0.15
        if selected.sum() < 32:
            raise ValueError(f"Insufficient walkable samples for patch {name}")
        result[name] = points[selected]
    return result


def cavity_probes(visual, hull):
    xy = (
        np.array(
            np.meshgrid(
                np.linspace(*visual.bounds[:, 0], 25)[1:-1],
                np.linspace(*visual.bounds[:, 1], 25)[1:-1],
            )
        )
        .reshape(2, -1)
        .T
    )
    points = np.column_stack([xy, np.full(len(xy), visual.bounds[1, 2] + 1)])
    rays = np.broadcast_to([0, 0, -1], points.shape)
    mask = ~visual.ray.intersects_any(points, rays) & hull.ray.intersects_any(
        points, rays
    )
    return points[mask], rays[mask]


def primitive_collider(method, radii):
    if method == "box":
        return method, radii, trimesh.creation.box(extents=2 * radii)
    if method == "capsule":
        radius = max(radii[:2])
        half_length = radii[2] - radius
        if half_length > 0:
            return (
                method,
                [radius, half_length],
                trimesh.creation.capsule(
                    radius=radius, height=2 * half_length, count=[48, 48]
                ),
            )
    mesh = trimesh.creation.icosphere(subdivisions=4)
    if method == "ellipsoid":
        mesh.vertices *= radii
        return method, radii, mesh
    radius = max(radii)
    mesh.vertices *= radius
    return "sphere", [radius], mesh


def collision_parts(method, visual, settings, seed):
    if method == "hull":
        return [visual.convex_hull]
    if method == "patch-refined":
        triangles = (visual.triangles - visual.bounds[0]) / visual.extents
        lower, upper = triangles.min(axis=1), triangles.max(axis=1)
        fine = np.zeros(len(triangles), dtype=bool)
        for low, high in settings["walkable_patches"].values():
            fine |= np.all((upper >= low) & (lower <= high), axis=1)
        parts = []
        for mask, key in ((fine, "patch_divisions"), (~fine, "background_divisions")):
            if not mask.any():
                continue
            region = visual.submesh([np.flatnonzero(mask)], append=True)
            divisions = np.maximum(
                1, np.ceil(np.asarray(settings[key]) * region.extents / visual.extents)
            ).astype(int)
            parts.extend(
                collision_parts(
                    "patch-compound",
                    region,
                    {**settings, "patch_divisions": divisions},
                    seed,
                )
            )
        return parts
    if method in {"leaf", "patch-compound"}:
        if method == "leaf":
            divisions = np.ones(3, dtype=int)
            divisions[visual.extents.argmax()] = 16
            thickness = settings["thickness_mm"]
        else:
            divisions = np.asarray(settings["patch_divisions"])
            thickness = settings["patch_thickness_mm"]
        normalized = (visual.triangles_center - visual.bounds[0]) / np.where(
            visual.extents > 0, visual.extents, 1
        )
        cells = np.minimum((normalized * divisions).astype(int), divisions - 1)
        _, labels = np.unique(cells, axis=0, return_inverse=True)
        parts = []
        for label in range(labels.max() + 1):
            mask = labels == label
            triangles = visual.triangles[mask]
            normals = visual.face_normals[mask, None, :]
            # Thicken behind the visible face before taking the local convex hull.
            points = np.concatenate([triangles, triangles - thickness * normals])
            if np.linalg.matrix_rank(points.reshape(-1, 3) - points[0, 0]) == 3:
                parts.append(trimesh.convex.convex_hull(points.reshape(-1, 3)))
        if not parts:
            raise ValueError(f"No valid convex parts for {method}")
        return parts

    import coacd

    count = int(method.removeprefix("coacd-"))
    coacd.set_log_level("warn")
    # Normalized threshold is dimensionless in CoACD's default mode.
    parts = coacd.run_coacd(
        coacd.Mesh(visual.vertices, visual.faces),
        threshold=0.025,
        max_convex_hull=count,
        seed=seed,
        resolution=1000,
        mcts_iterations=40,
        decimate=True,
    )
    return [trimesh.Trimesh(vertices, faces) for vertices, faces in parts]


def check_physics(spec, name, gravity, timestep):
    fixture = mujoco.MjSpec()
    fixture.option.gravity = gravity
    fixture.option.timestep = timestep
    contact = ContactParams()
    fixture.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[200, 200, 1],
        priority=1,
        friction=spec.geom(f"{name}_collision").friction,
        solref=contact.get_solref_tuple(),
        solimp=contact.get_solimp_tuple(),
    )
    frame = fixture.worldbody.add_frame(pos=[0, 0, 5])
    fixture.attach(spec, prefix="test_", frame=frame)
    start = time.perf_counter()
    model = fixture.compile()
    compile_seconds = time.perf_counter() - start
    data = mujoco.MjData(model)
    body = model.body(f"test_{name}")
    colliders = {
        i
        for i in range(model.ngeom)
        if model.geom(i).name.startswith(f"test_{name}_collision")
    }
    floor = model.geom("floor").id
    contacts = 0
    penetration = 0.0
    for _ in range(round(1 / timestep)):
        mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise ValueError("Dynamic drop produced nonfinite state")
        for contact in data.contact:
            if floor not in contact.geom or not colliders.intersection(contact.geom):
                raise ValueError("Unexpected contact in single-object fixture")
            contacts += 1
            penetration = max(penetration, -contact.dist)
    if not contacts or penetration > 1 or np.linalg.norm(data.qvel) > 1:
        raise ValueError(
            f"Drop failed: {contacts=}, {penetration=}, velocity={data.qvel}"
        )

    step_samples = []
    for _ in range(3):
        start = time.perf_counter()
        mujoco.mj_step(model, data, nstep=10000)
        step_samples.append((time.perf_counter() - start) / 10000)
    step_seconds = float(np.median(step_samples))
    x_before = data.qpos[0]
    data.xfrc_applied[body.id, 0] = float(body.mass[0]) * abs(gravity[2]) * 4
    mujoco.mj_step(model, data, nstep=round(0.02 / timestep))
    displacement = float(data.qpos[0] - x_before)
    if not np.isfinite(data.qpos).all() or displacement <= 0.1:
        raise ValueError("Dynamic asset did not respond to lateral force")
    return {
        "compile_seconds": compile_seconds,
        "median_settled_step_seconds": step_seconds,
        "settled_step_seconds_samples": step_samples,
        "floor_contacts": contacts,
        "max_penetration_mm": penetration,
        "push_displacement_mm": displacement,
    }


def tool_versions(settings):
    versions = {
        package: package_version(package)
        for package in ("mujoco", "numpy", "scipy", "trimesh", "rtree")
    }
    if any(method.startswith("coacd-") for method in settings["methods"]):
        versions["coacd"] = package_version("coacd")
    return versions


def build(bundle, output, config=DEFAULT_CONFIG, seed=0):
    manifest = json.loads((bundle / "manifest.json").read_text())
    name = manifest["name"]
    settings = json.loads(config.read_text())[name]
    width = float(settings["target_mm"])
    mass = float(settings["mass_g"])
    if not np.isfinite([width, mass]).all() or width <= 0 or mass <= 0:
        raise ValueError("Expected positive finite width and mass")
    root = ET.parse(bundle / "high.xml").getroot()
    files = {Path(element.attrib["file"]) for element in root.findall(".//*[@file]")}
    for path in files:
        if (
            not (bundle / path).resolve().is_relative_to(bundle)
            or path.is_absolute()
            or ".." in path.parts
        ):
            raise ValueError(f"Resource path must be relative to the bundle: {path}")
    inputs = sorted(files | {Path("manifest.json"), Path("high.xml")})
    hashes = {
        str(path): hashlib.sha256((bundle / path).read_bytes()).hexdigest()
        for path in inputs
    }
    versions = tool_versions(settings)
    key = hashlib.sha256(
        json.dumps(
            {
                "inputs": hashes,
                "settings": settings,
                "versions": versions,
                "seed": seed,
                "builder": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if output.exists():
        cached = json.loads((output / "cache.json").read_text())
        if cached["key"] != key or any(
            hashlib.sha256((output / path).read_bytes()).hexdigest() != digest
            for path, digest in cached["outputs"].items()
        ):
            raise ValueError(f"Stale or modified output. Use a new directory: {output}")
        return
    mesh_file = Path(root.find("./asset/mesh").attrib["file"])
    visual = trimesh.load_mesh(bundle / mesh_file)
    if visual.is_empty or not np.isfinite(visual.vertices).all():
        raise ValueError("Expected a finite nonempty visual mesh")
    dimension = visual.extents[0] if settings["axis"] == "x" else visual.extents.max()
    if not np.isclose(dimension, width, rtol=0.05):
        raise ValueError("Visual mesh width differs from calibrated width")
    patches = walkable_patches(visual, settings["walkable_patches"], seed)
    cavity = (
        cavity_probes(visual, visual.convex_hull) if name == "banana_peel" else None
    )
    center = visual.bounds.mean(axis=0)
    radii = visual.extents / 2
    inertia = mass / 5 * (np.sum(radii**2) - radii**2)

    fly = NeuroMechFly()
    world = fly.mjcf_root
    gravity = world.option.gravity.copy()
    timestep = world.option.timestep
    version = mujoco.__version__
    if version != "4.0.1":
        raise ValueError(f"Physics validation requires MuJoCo 4.0.1; found {version}")
    report = {
        "mujoco": version,
        "tool_versions": versions,
        "gravity_mm_s2": gravity.tolist(),
        "timestep_s": timestep,
        "variants": {},
    }
    empty_spec = mujoco.MjSpec()
    empty_spec.option.gravity = gravity
    empty_spec.option.timestep = timestep
    empty_spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[200, 200, 1])
    empty = empty_spec.compile()
    empty_data = mujoco.MjData(empty)
    start = time.perf_counter()
    mujoco.mj_step(empty, empty_data, nstep=10000)
    report["no_object_step_seconds"] = (time.perf_counter() - start) / 10000
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "asset"
        stage.mkdir()
        for path in sorted(files):
            (stage / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(bundle / path, stage / path)
        metadata = {
            "name": name,
            "units": {"length": "mm", "mass": "g", "time": "s"},
            "source": {
                field: manifest[field]
                for field in (
                    "source_url",
                    "license",
                    "source_files",
                    "attribution",
                    "archive_sha256",
                )
                if field in manifest
            },
            "resource_sha256": {
                str(path): hashlib.sha256((stage / path).read_bytes()).hexdigest()
                for path in sorted(files)
            },
            "geometry": {
                "dimensions_mm": visual.extents.tolist(),
                "target_mm": width,
                "target_axis": settings["axis"],
                "dimension_provenance": settings["dimension_provenance"],
                "dimension_basis": settings.get(
                    "dimension_basis", manifest["source_url"]
                ),
                "watertight": bool(visual.is_watertight),
                "visual_triangles": len(visual.faces),
                "degenerate_faces": int(
                    np.count_nonzero(~visual.nondegenerate_faces())
                ),
                "source_to_mm_scale": manifest["source_to_mm_scale"],
                "source_origin": manifest["source_origin"],
                **{
                    field: manifest[field]
                    for field in (
                        "imported_geometry",
                        "imported_frame_to_mm_matrix",
                        "imported_frame",
                    )
                    if field in manifest
                },
            },
            "physics": {
                "mass_g": mass,
                "mass_provenance": "estimated",
                "friction": settings["friction"],
                "thickness_mm": settings.get("thickness_mm"),
                "friction_provenance": "estimated",
                "inertia_g_mm2": inertia.tolist(),
                "inertia_basis": "uniform bounding ellipsoid",
            },
        }
        asset = root.find("asset")
        body = root.find("./worldbody/body")
        collider = body.find(f"geom[@name='{name}_collision']")
        body.remove(collider)
        attrs = dict(
            mass="0",
            contype="1",
            conaffinity="1",
            group="3",
            rgba="0 0 0 0",
            castshadow="false",
            friction=vector(settings["friction"]),
        )
        for method in settings["methods"]:
            primitive = method in {"sphere", "ellipsoid", "box", "capsule"}
            if primitive:
                shape, size, surface = primitive_collider(method, radii)
                surface.apply_translation(center)
                parts = [surface]
            else:
                parts = collision_parts(method, visual, settings, seed)
            mesh = trimesh.util.concatenate(parts)
            geoms = []
            for index, part in enumerate(parts):
                geom_name = f"{name}_collision" + (f"_{index}" if index else "")
                if primitive:
                    geoms.append(
                        ET.SubElement(
                            body,
                            "geom",
                            name=geom_name,
                            type=shape,
                            size=vector(size),
                            pos=vector(center),
                            **attrs,
                        )
                    )
                else:
                    file = f"{method}-{index:03}.obj"
                    part.export(stage / file)
                    mesh_name = f"{method}_{index:03}"
                    ET.SubElement(asset, "mesh", name=mesh_name, file=file)
                    geoms.append(
                        ET.SubElement(
                            body,
                            "geom",
                            name=geom_name,
                            type="mesh",
                            mesh=mesh_name,
                            **attrs,
                        )
                    )
            static = stage / f"{method}-static.xml"
            ET.ElementTree(root).write(static, encoding="unicode")
            if mujoco.MjSpec.from_file(str(static)).compile().njnt:
                raise ValueError(f"Static component contains a joint: {method}")
            inertial = ET.SubElement(
                body,
                "inertial",
                mass=str(mass),
                pos=vector(center),
                diaginertia=vector(inertia),
            )
            joint = ET.SubElement(body, "freejoint")
            dynamic = stage / f"{method}-dynamic.xml"
            ET.ElementTree(root).write(dynamic, encoding="unicode")
            spec = mujoco.MjSpec.from_file(str(dynamic))
            spec.meshdir = spec.texturedir = str(stage.resolve())
            try:
                metrics = check_physics(spec, name, gravity, timestep)
            except ValueError as error:
                metrics = {"physics_error": str(error)}
            patch_errors = {
                patch: distance_statistics(points, mesh)
                for patch, points in patches.items()
            }
            gap = {}
            if cavity is not None and len(cavity[0]):
                blocked = mesh.ray.intersects_any(*cavity)
                gap = {"ray_count": len(blocked), "blocked_count": int(blocked.sum())}
            report["variants"][method] = {
                **metrics,
                "walkable_surface": patch_errors,
                "cavity_probes": gap,
                "geometry_pass": all(
                    values["p95_mm"] <= 0.25 for values in patch_errors.values()
                )
                and (cavity is None or (bool(gap) and gap["blocked_count"] == 0)),
                "visual_to_collision": surface_error(visual, mesh, seed),
                "collision_to_visual": surface_error(mesh, visual, seed),
                "collider_count": len(parts),
                "parts": [
                    {
                        "triangles": len(part.faces),
                        "volume_mm3": float(part.volume),
                        "convex": bool(part.is_convex),
                    }
                    for part in parts
                ],
            }
            body.remove(joint)
            body.remove(inertial)
            for geom in geoms:
                body.remove(geom)
            for element in list(asset.findall("mesh")):
                if element.get("name", "").startswith(f"{method}_"):
                    asset.remove(element)
        passing = {
            method: metrics
            for method, metrics in report["variants"].items()
            if "physics_error" not in metrics
        }
        if not passing:
            raise ValueError(
                f"No stable collision candidate for {name}: {report['variants']}"
            )
        eligible = {
            method: metrics
            for method, metrics in passing.items()
            if metrics["geometry_pass"]
        }
        selected = min(
            passing, key=lambda method: passing[method]["visual_to_collision"]["p95_mm"]
        )
        if eligible:
            selected = min(
                eligible,
                key=lambda method: eligible[method]["median_settled_step_seconds"],
            )
        metadata["collision"] = {
            "selected_baseline": selected,
            "walkable_validation": "passed" if eligible else "failed",
            "walkable_patch_bounds_normalized": settings["walkable_patches"],
        }
        if name == "polyhaven_apple" and "hull" in settings["methods"]:
            report["fly_world"] = check_fly(
                stage, fly, name, gravity, visual.convex_hull
            )
        (stage / "manifest.yaml").write_text(yaml.safe_dump(metadata, sort_keys=False))
        (stage / "diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")
        output_hashes = {
            str(path.relative_to(stage)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(stage.rglob("*"))
            if path.is_file()
        }
        (stage / "cache.json").write_text(
            json.dumps({"key": key, "outputs": output_hashes}, indent=2)
        )
        stage.rename(output)


def check_fly(stage, fly, name, gravity, hull):
    fly_world = FlatGroundWorld()
    fly_world.add_fly(fly, (120, 0, 0.7), Rotation3D("quat", [1, 0, 0, 0]))
    world_spec = fly_world.mjcf_root
    fly_model = world_spec.compile()
    component = mujoco.MjSpec.from_file(str(stage / "hull-static.xml"))
    component.meshdir = component.texturedir = str(stage.resolve())
    frame = world_spec.worldbody.add_frame()
    world_spec.attach(component, prefix="apple_", frame=frame)
    combined = world_spec.compile()
    if (
        combined.npair != fly_model.npair
        or combined.opt.gravity.tolist() != gravity.tolist()
    ):
        raise ValueError(
            "Attaching the component changed FlyGym ground pairs or gravity"
        )
    ground_pair = world_spec.pair("nmf/lf_tarsus5-ground_plane-ground")
    tarsus = ground_pair.geomname1
    apple_geom = f"apple_{name}_collision"
    combined_data = mujoco.MjData(combined)
    mujoco.mj_forward(combined, combined_data)
    # Deliberately overlap the hull's top and the tarsus for a contact-only probe.
    top = hull.vertices[np.argmax(hull.vertices[:, 2])]
    frame.pos = combined_data.geom(tarsus).xpos - top + [0, 0, 0.1]
    world_spec.add_pair(
        name="apple-tarsus-probe",
        geomname1=tarsus,
        geomname2=apple_geom,
        friction=ground_pair.friction,
        solref=ground_pair.solref,
        solimp=ground_pair.solimp,
        margin=ground_pair.margin,
    )
    probe = world_spec.compile()
    probe_data = mujoco.MjData(probe)
    mujoco.mj_forward(probe, probe_data)
    pair = {probe.geom(tarsus).id, probe.geom(apple_geom).id}
    if not any(set(contact.geom) == pair for contact in probe_data.contact):
        raise ValueError("No contact between the apple hull and the paired tarsus")
    return {
        "preserved_ground_pairs": combined.npair,
        "explicit_tarsus_contact": tarsus,
        "baseline_mass_g": float(fly_model.body_mass.sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    build(args.bundle.resolve(), args.output.resolve(), args.config, args.seed)
