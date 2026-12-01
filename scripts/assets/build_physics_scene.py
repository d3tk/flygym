"""Build a portable rigid scene from a validated JSON scene specification."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw

from flygym.compose.physics import ContactParams
from flygym.compose.fly.neuromechfly import DEFAULT_MUJOCO_GLOBALS_PATH
from flygym.utils.mjcf import set_mujoco_globals
from scripts.assets.procedural_scenes import heights_at, inside, rectangle, separated


TEMPLATES = {
    "kitchen": {"extent": 1000, "color": [0.26, 0.24, 0.21, 1]},
    "outdoor": {"extent": 1600, "color": [0.23, 0.30, 0.17, 1]},
}
ASSETS = {"polyhaven_apple", "banana_peel", "dry_quiver_leaf"}
LIGHTING = {"daylight": [1, 1, 1], "warm": [1, 0.80, 0.63]}
REQUIRED = {"version", "template", "seed", "objects"}
OPTIONAL = {
    "spawn_mm",
    "lighting",
    "deformation",
    "asset_versions",
    "terrain",
    "camera",
}


def validate_scene(spec):
    if not isinstance(spec, dict) or not REQUIRED <= spec.keys() <= REQUIRED | OPTIONAL:
        raise ValueError(
            f"Scene requires {sorted(REQUIRED)} and allows {sorted(OPTIONAL)}"
        )
    if type(spec["version"]) is not int or spec["version"] != 1:
        raise ValueError("version must be 1")
    if not isinstance(spec["template"], str) or spec["template"] not in TEMPLATES:
        raise ValueError(f"template must be one of {sorted(TEMPLATES)}")
    if type(spec["seed"]) is not int or not 0 <= spec["seed"] < 2**32:
        raise ValueError("seed must be a 32-bit unsigned integer")
    extent = TEMPLATES[spec["template"]]["extent"]
    spawn = np.asarray(spec.get("spawn_mm", [0, 0, 0.7]), dtype=float)
    if (
        spawn.shape != (3,)
        or not np.isfinite(spawn).all()
        or max(abs(spawn[:2])) >= extent / 2
        or not 0.5 <= spawn[2] <= 3
    ):
        raise ValueError(
            "spawn_mm must be a finite [x, y, z] inside the scene, with z in [0.5, 3]"
        )
    if (
        not isinstance(spec.get("lighting", "daylight"), str)
        or spec.get("lighting", "daylight") not in LIGHTING
    ):
        raise ValueError(f"lighting must be one of {sorted(LIGHTING)}")
    if spec.get("camera", "overview") not in ("overview", "low_angle"):
        raise ValueError("camera must be overview or low_angle")
    if spec.get("terrain", "flat") not in ("flat", "rolling"):
        raise ValueError("terrain must be flat or rolling")
    if "deformation" in spec and spec["deformation"] not in (
        "settled_leaf",
        "pinned_leaf",
    ):
        raise ValueError(
            "deformation must identify a settled leaf or the pinned benchmark"
        )
    # shortcut: offline leaf bake uses a plane; upgrade to bake against the scene heightfield.
    if (
        spec.get("deformation") == "settled_leaf"
        and spec.get("terrain", "flat") != "flat"
    ):
        raise ValueError("The current settled leaf bundle was baked for flat terrain")
    if "deformation" in spec and not separated(
        spawn_box := rectangle(spawn[:2], [10, 10]), rectangle([0, 260], [450, 200])
    ):
        raise ValueError(f"spawn overlaps the pinned leaf: {spawn_box.tolist()}")
    if not isinstance(spec["objects"], list) or not 1 <= len(spec["objects"]) <= 12:
        raise ValueError("objects must contain 1–12 entries")
    for i, item in enumerate(spec["objects"]):
        if not isinstance(item, dict) or not {
            "asset",
            "count",
            "mobility",
        } <= item.keys() <= {"asset", "count", "mobility", "region_mm"}:
            raise ValueError(
                f"objects[{i}] requires asset, count, and mobility and allows region_mm"
            )
        if not isinstance(item["asset"], str) or item["asset"] not in ASSETS:
            raise ValueError(f"objects[{i}].asset must be one of {sorted(ASSETS)}")
        if type(item["count"]) is not int or not 1 <= item["count"] <= 12:
            raise ValueError(f"objects[{i}].count must be 1–12")
        if item["mobility"] not in ("static", "dynamic"):
            raise ValueError(f"objects[{i}].mobility must be static or dynamic")
        if "region_mm" in item:
            region = np.asarray(item["region_mm"], dtype=float)
            if (
                region.shape != (2, 2)
                or not np.isfinite(region).all()
                or np.any(abs(region) > extent / 2)
                or np.any(region[0] >= region[1])
            ):
                raise ValueError(
                    f"objects[{i}].region_mm must be ordered corners inside the scene"
                )
    if sum(item["count"] for item in spec["objects"]) > 12:
        raise ValueError("A scene may have at most 12 object instances")
    if "asset_versions" in spec:
        names = {item["asset"] for item in spec["objects"]}
        if "deformation" in spec:
            names.add(spec["deformation"])
        versions = spec["asset_versions"]
        if (
            not isinstance(versions, dict)
            or versions.keys() != names
            or any(
                not isinstance(value, str)
                or len(value) != 64
                or any(char not in "0123456789abcdef" for char in value)
                for value in versions.values()
            )
        ):
            raise ValueError(
                "asset_versions must pin each selected asset to a SHA-256 identifier"
            )
    return spec


def terrain_heights(spec):
    if spec.get("terrain", "flat") == "flat":
        return None
    extent = TEMPLATES[spec["template"]]["extent"]
    x, y = np.meshgrid(
        np.linspace(-extent / 2, extent / 2, 81),
        np.linspace(-extent / 2, extent / 2, 81),
    )
    # Long wavelengths keep drops and fly spawn on gentle slopes.
    heights = 4 * np.sin(x / 150) + 3 * np.cos(y / 110) + 2 * np.sin((x + y) / 80)
    return heights - heights.min()


def support_height(heights, extent, footprint):
    if heights is None:
        return 0.0
    center = (footprint / extent + 0.5) * (len(heights) - 1)
    x0, y0 = np.maximum(0, np.floor(center.min(0)).astype(int))
    x1, y1 = np.minimum(len(heights) - 1, np.ceil(center.max(0)).astype(int))
    return float(heights[y0 : y1 + 1, x0 : x1 + 1].max())


def place(spec, registry, rng, tilt=0):
    extent = TEMPLATES[spec["template"]]["extent"]
    heights = terrain_heights(spec)
    arena = rectangle(np.zeros(2), [extent, extent])
    spawn = rectangle(spec.get("spawn_mm", [0, 0, 0.7])[:2], [10, 10])
    occupied = [spawn]
    if "deformation" in spec:
        occupied.append(rectangle([0, 260], [450, 200]))
    placements = []
    for item in spec["objects"]:
        bounds = registry[item["asset"]]["geometry"]["dimensions_mm"]
        # A square enclosing the full object also leaves space for large rolls during settling.
        diameter = float(np.linalg.norm(bounds))
        low, high = item.get("region_mm", [[-extent / 2] * 2, [extent / 2] * 2])
        for _ in range(item["count"]):
            for _ in range(80):
                xy = rng.uniform(low, high)
                polygon = rectangle(xy, [diameter, diameter])
                if inside(polygon, arena).all() and all(
                    separated(polygon, other) for other in occupied
                ):
                    break
            else:
                raise ValueError(
                    f"No non-overlapping placement for {item['asset']} in its region"
                )
            occupied.append(polygon)
            yaw = rng.uniform(-np.pi, np.pi)
            # Start tall slender props on their side so a balanced tip is never the default.
            pitch = np.pi / 2 if bounds[2] > 2 * max(bounds[:2]) else tilt
            cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
            cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
            placements.append(
                {
                    "id": f"object_{len(placements):02}",
                    "asset": item["asset"],
                    "mobility": item["mobility"],
                    "initial_pos_mm": [
                        *xy,
                        5.0
                        + support_height(heights, extent, polygon)
                        + abs(np.sin(pitch)) * bounds[0] / 2,
                    ],
                    "initial_quat_wxyz": [
                        float(cy * cp),
                        float(-sy * sp),
                        float(cy * sp),
                        float(sy * cp),
                    ],
                }
            )
    return placements


def assemble(spec, registry, resources, placements, settling):
    world = mujoco.MjSpec()
    set_mujoco_globals(world, DEFAULT_MUJOCO_GLOBALS_PATH)
    template = TEMPLATES[spec["template"]]
    extent = template["extent"]
    world.stat.extent = extent
    world.visual.map.znear = 0.000001
    world.visual.map.zfar = 10
    contact = ContactParams()
    heights = terrain_heights(spec)
    ground = {"type": mujoco.mjtGeom.mjGEOM_PLANE, "size": [extent / 2, extent / 2, 1]}
    if heights is not None:
        height = float(heights.max())
        world.add_hfield(
            name="terrain",
            nrow=len(heights),
            ncol=len(heights),
            size=[extent / 2, extent / 2, height, 1],
            userdata=(heights / height).ravel(),
        )
        ground = {"type": mujoco.mjtGeom.mjGEOM_HFIELD, "hfieldname": "terrain"}
    world.worldbody.add_geom(
        name="ground_plane",
        **ground,
        rgba=template["color"],
        priority=1,
        condim=6,
        friction=[1, 0.02, 0.01],
        solref=contact.get_solref_tuple(),
        solimp=contact.get_solimp_tuple(),
    )
    world.worldbody.add_light(
        name="key",
        pos=[-extent, -extent, extent],
        dir=[1, 1, -2],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=LIGHTING[spec.get("lighting", "daylight")],
        intensity=80000,
    )
    camera = dict(
        pos=[0, -extent, extent * 0.85], xyaxes=[1, 0, 0, 0, 0.65, 0.76], fovy=45
    )
    if spec.get("camera") == "low_angle":
        camera = dict(
            pos=[0, -extent * 0.65, extent * 0.15],
            xyaxes=[1, 0, 0, 0, 0.225, 0.974],
            fovy=50,
        )
    world.worldbody.add_camera(name="overview", **camera)
    attach_assets(world, registry, resources, placements, settling)
    if not settling and "deformation" in spec:
        variant = spec["deformation"]
        bundle = resources / variant
        lift = support_height(heights, extent, rectangle([0, 260], [450, 200]))
        if variant == "settled_leaf":
            root = ET.parse(bundle / "scene.xml").getroot()
            for item in root.findall(".//*[@file]"):
                path = (bundle / item.attrib["file"]).resolve(strict=True)
                if not path.is_relative_to(bundle.resolve()):
                    raise ValueError(f"Leaf resource escapes bundle: {path}")
                item.set("file", str(path))
            child = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
            frame = world.worldbody.add_frame(pos=[0, 260, lift])
            world.attach(child, prefix="demo_", frame=frame)
        else:
            demo = ET.parse(bundle / "scene.xml")
            flex = demo.find("./worldbody/flexcomp")
            flex.set("pos", f"0 260 {lift}")
            child_xml = ET.Element("mujoco")
            ET.SubElement(child_xml, "worldbody").append(flex)
            child = mujoco.MjSpec.from_string(
                ET.tostring(child_xml, encoding="unicode")
            )
            world.attach(child, prefix="demo_", frame=world.worldbody.add_frame())
            world.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
            world.option.noslip_iterations = 0
    return world


def attach_assets(world, registry, resources, placements, settling):
    for item in placements:
        asset = item["asset"]
        method = registry[asset]["collision"]["selected_baseline"]
        mobility = "dynamic" if settling else item["mobility"]
        directory = resources / asset
        child_xml = ET.parse(directory / f"{method}-{mobility}.xml")
        for element in child_xml.findall(".//*[@file]"):
            path = (directory / element.attrib["file"]).resolve()
            if not path.is_relative_to(directory.resolve()):
                raise ValueError(f"Resource escapes the asset bundle: {path}")
            element.set("file", str(path))
        child = mujoco.MjSpec.from_string(
            ET.tostring(child_xml.getroot(), encoding="unicode")
        )
        pose = "initial" if settling else "settled"
        frame = world.worldbody.add_frame(
            pos=item[f"{pose}_pos_mm"], quat=item[f"{pose}_quat_wxyz"]
        )
        world.attach(child, prefix=f"{item['id']}_", frame=frame)


def settle(world, placements, extent):
    model = world.compile()
    data = mujoco.MjData(model)
    dt = model.opt.timestep
    consecutive = 0
    anchor = None
    block = round(0.01 / dt)
    for _ in range(500):
        mujoco.mj_step(model, data, nstep=block)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise ValueError("Nonfinite settling state")
        velocities = data.qvel.reshape(-1, 6)
        poses = data.qpos.reshape(-1, 7)
        if not (
            np.all(np.linalg.norm(velocities[:, :3], axis=1) <= 2)
            and np.all(np.linalg.norm(velocities[:, 3:], axis=1) <= 0.2)
        ):
            consecutive, anchor = 0, None
            continue
        if anchor is None:
            anchor = poses.copy()
        translation = np.linalg.norm(poses[:, :3] - anchor[:, :3], axis=1)
        quat_dot = np.abs(np.sum(poses[:, 3:] * anchor[:, 3:], axis=1))
        if np.any(translation > 0.1) or np.any(quat_dot < np.cos(0.01 / 2)):
            consecutive, anchor = 0, poses.copy()
            continue
        consecutive += 1
        if consecutive == 21:
            break
    else:
        raise ValueError(
            f"Objects failed to settle in 5 seconds: {velocities.tolist()}"
        )
    mujoco.mj_forward(model, data)
    penetration = max((-c.dist for c in data.contact), default=0)
    if penetration > 0.25:
        raise ValueError(f"Settled penetration exceeds 0.25 mm: {penetration:.3f}")
    for item in placements:
        body = data.body(f"{item['id']}_{item['asset']}")
        if (
            max(abs(body.xpos[:2])) > extent / 2
            or not -extent / 2 < body.xpos[2] < extent
        ):
            raise ValueError(f"{item['id']} left the settling arena")
        item["settled_pos_mm"] = body.xpos.tolist()
        item["settled_quat_wxyz"] = body.xquat.tolist()
    if not data.ncon:
        raise ValueError("Settled scene has no rigid contacts")
    settle_seconds = float(data.time)
    rest = data.qpos.reshape(-1, 7).copy()
    data.qvel.reshape(-1, 6)[:, [0, 3]] += [2, 0.12]
    mujoco.mj_step(model, data, nstep=round(0.5 / dt))
    perturbed = data.qpos.reshape(-1, 7)
    offset = np.linalg.norm(perturbed[:, :3] - rest[:, :3], axis=1).max()
    rotation = (
        2
        * np.arccos(
            np.clip(np.abs(np.sum(perturbed[:, 3:] * rest[:, 3:], axis=1)), 0, 1)
        ).max()
    )
    if not np.isfinite(perturbed).all() or offset > 5 or rotation > 0.15:
        raise ValueError(
            f"Resting pose failed stability check: {offset:.3g} mm, {rotation:.3g} rad"
        )
    return {
        "duration_s": settle_seconds,
        "disturbance_translation_mm": float(offset),
        "disturbance_rotation_rad": float(rotation),
        "max_penetration_mm": float(penetration),
        "hold_seconds": 0.2,
        "max_drift_mm": 0.1,
        "max_drift_radians": 0.01,
    }


def layout_image(spec, placements, output):
    extent = TEMPLATES[spec["template"]]["extent"]
    image = Image.new("RGB", (800, 800), "#eef0e7")
    draw = ImageDraw.Draw(image)

    def pixel(xy):
        x, y = xy
        return (400 + 800 * x / extent, 400 - 800 * y / extent)

    for item in placements:
        start = pixel(item["initial_pos_mm"][:2])
        end = pixel(item["settled_pos_mm"][:2])
        draw.line([start, end], fill="#47617b", width=2)
        x, y = end
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill="#1c4255")
        draw.text((x + 8, y - 7), item["asset"], fill="#182123")
    x, y = pixel(spec.get("spawn_mm", [0, 0, 0.7])[:2])
    draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill="#d04b32")
    draw.text((x + 7, y + 3), "fly spawn", fill="#182123")
    image.save(output)


def build(spec, library, output):
    validate_scene(spec)
    if output.exists():
        raise FileExistsError(output)
    names = sorted({item["asset"] for item in spec["objects"]})
    registry, versions = {}, {}
    for name in names:
        manifest = library / name / "manifest.yaml"
        registry[name] = yaml.safe_load(manifest.read_text())
        if registry[name]["collision"]["walkable_validation"] != "passed":
            raise ValueError(f"Asset {name} has no approved contact-patch collider")
        cache = json.loads((manifest.parent / "cache.json").read_text())
        versions[name] = cache["key"]
        for relative, digest in cache["outputs"].items():
            path = (manifest.parent / relative).resolve()
            if (
                not path.is_relative_to(manifest.parent.resolve())
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest
            ):
                raise ValueError(f"Modified asset resource: {name}/{relative}")
    if "deformation" in spec:
        variant = spec["deformation"]
        bundle = library / variant
        if variant == "pinned_leaf":
            versions[variant] = hashlib.sha256(
                (bundle / "scene.xml").read_bytes()
            ).hexdigest()
        else:
            digest = hashlib.sha256()
            for file in sorted(bundle.iterdir()):
                if file.is_file():
                    digest.update(file.name.encode())
                    digest.update(hashlib.sha256(file.read_bytes()).digest())
            versions[variant] = digest.hexdigest()
    if "asset_versions" in spec and spec["asset_versions"] != versions:
        raise ValueError("Resolved asset versions differ from the scene specification")
    spec = {**spec, "asset_versions": versions}
    rng = np.random.default_rng(spec["seed"])
    extent = TEMPLATES[spec["template"]]["extent"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / "scene"
        resources = stage / "assets"
        for name in names:
            shutil.copytree(library / name, resources / name)
        if "deformation" in spec:
            variant = spec["deformation"]
            shutil.copytree(library / variant, resources / variant)
        failures = []
        for tilt in (0, 0.2, -0.2, 0.45, -0.45, 0.65, -0.65, 0):
            try:
                placements = place(spec, registry, rng, tilt=tilt)
                settled = settle(
                    assemble(spec, registry, resources, placements, True),
                    placements,
                    extent,
                )
                break
            except ValueError as error:
                failures.append(str(error))
        else:
            raise ValueError(
                f"Seed {spec['seed']} exhausted placement and settling attempts: {failures}"
            )
        world = assemble(spec, registry, resources, placements, False)
        tree = ET.fromstring(world.to_xml())
        compiler = tree.find("compiler")
        for key in ("meshdir", "texturedir", "assetdir"):
            compiler.attrib.pop(key, None)
        for element in tree.findall(".//*[@file]"):
            path = Path(element.attrib["file"])
            element.set(
                "file",
                str(path.relative_to(stage)) if path.is_absolute() else str(path),
            )
        ET.ElementTree(tree).write(stage / "scene.xml", encoding="unicode")
        mujoco.MjSpec.from_file(str(stage / "scene.xml")).compile()
        spawn = list(spec.get("spawn_mm", [0, 0, 0.7]))
        heights = terrain_heights(spec)
        if heights is not None:
            spawn[2] += float(heights_at(heights, extent, [spawn[:2]])[0])
        report = {
            **({"spawn_world_mm": spawn} if heights is not None else {}),
            "settling": settled,
            "rejected_attempts": failures,
            "instances": placements,
            "asset_versions": versions,
        }
        (stage / "scene-spec.json").write_text(json.dumps(spec, indent=2) + "\n")
        (stage / "scene-report.json").write_text(json.dumps(report, indent=2) + "\n")
        layout_image(spec, placements, stage / "layout.png")
        stage.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(
        json.loads(args.spec.read_text()), args.library.resolve(), args.output.resolve()
    )
