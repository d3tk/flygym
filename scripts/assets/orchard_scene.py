"""Seeded, walking-accessible orchard scene; independent of FlyVis and fly dynamics."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image


SPAWN = np.array([-165.0, -140.0, 0.8])
LANE_START = np.array([-185.0, -140.0])
LANE_END = np.array([185.0, -140.0])
LANE_HALF_WIDTH = 12.0


def segment_distance(point, start, end):
    delta = end - start
    t = np.clip(np.dot(point - start, delta) / np.dot(delta, delta), 0, 1)
    return float(np.linalg.norm(point - start - t * delta))


def validate_layout(layout):
    objects = layout["objects"]
    for i, obj in enumerate(objects):
        xy = np.array(obj["xy_mm"])
        radius = obj["radius_mm"]
        assert np.all(np.abs(xy) + radius <= 195 + 1e-8), obj["id"]
        assert segment_distance(xy, LANE_START, LANE_END) >= radius + LANE_HALF_WIDTH, (
            obj["id"]
        )
        for previous in objects[:i]:
            distance = np.linalg.norm(xy - np.array(previous["xy_mm"]))
            assert distance >= radius + previous["radius_mm"] + 2 - 1e-8, (
                obj["id"],
                previous["id"],
            )
    assert len({o["id"] for o in objects}) == len(objects)


def generate_layout(seed, geometry):
    rng = np.random.default_rng(seed)
    objects = []

    def place(kind, radius, parameters, index):
        for _ in range(5000):
            if kind == "apple":
                xy = np.array([rng.uniform(-135, 135), rng.uniform(-10, 130)])
            elif objects and rng.random() < 0.7:
                anchor = objects[int(rng.integers(0, min(len(objects), 3)))]["xy_mm"]
                xy = np.array(anchor) + rng.normal(0, 75, 2)
            else:
                xy = rng.uniform(-180, 180, 2)
            if np.any(np.abs(xy) + radius > 195):
                continue
            if segment_distance(xy, LANE_START, LANE_END) < radius + LANE_HALF_WIDTH:
                continue
            if any(
                np.linalg.norm(xy - p["xy_mm"]) < radius + p["radius_mm"] + 2
                for p in objects
            ):
                continue
            objects.append(
                {
                    "id": f"orchard_{kind}_{index}",
                    "kind": kind,
                    "xy_mm": xy.tolist(),
                    "radius_mm": float(radius),
                    "yaw_rad": float(rng.uniform(-np.pi, np.pi)),
                    **parameters,
                }
            )
            return
        raise ValueError(f"Could not place {kind}; constraints are too dense")

    for i in range(int(rng.integers(1, 4))):
        scale = float(rng.uniform(0.7, 1.0))
        place(
            "apple",
            geometry["apple"]["radius_mm"] * scale,
            {"scale": scale, "odor_strength": float(rng.uniform(0.7, 1.3))},
            i,
        )
    for i in range(int(rng.integers(8, 13))):
        scale = float(rng.uniform(0.55, 1.3))
        place("rock", geometry["rock"]["radius_mm"] * scale, {"scale": scale}, i)
    for i in range(int(rng.integers(5, 9))):
        length = float(rng.uniform(20, 48))
        radius = float(rng.uniform(0.4, 0.85))
        place(
            "twig",
            length / 2 + radius,
            {"length_mm": length, "thickness_mm": radius},
            i,
        )
    for i in range(12):
        radius = float(rng.uniform(2.5, 5.5))
        height = float(rng.uniform(0.2, 0.5))
        place("mound", radius, {"height_mm": height}, i)
    layout = {
        "schema_version": 1,
        "seed": int(seed),
        "active_area_mm": [400, 400],
        "units": {"length": "mm", "mass": "kg", "time": "s"},
        "spawn_mm": SPAWN.tolist(),
        "walking_lane": {
            "start_mm": LANE_START.tolist(),
            "end_mm": LANE_END.tolist(),
            "half_width_mm": LANE_HALF_WIDTH,
        },
        "objects": objects,
        "ground_uv_offset": rng.uniform(0, 0.6, 2).tolist(),
        "sun_direction": [-0.4, float(rng.uniform(-0.5, 0.2)), -1.0],
        "sun_intensity": float(rng.uniform(45000, 65000)),
        "ambient_intensity": 10000,
        "odor_model": "Independent isotropic Gaussian sources; arbitrary concentration units, no transport/neural coupling",
        "odor_sigma_mm": 65.0,
        "food_regions": [],
    }
    for obj in objects:
        if obj["kind"] == "apple":
            dims = np.array(geometry["apple"]["dimensions_mm"]) * obj["scale"]
            layout["food_regions"].append(
                {
                    "object": obj["id"],
                    "odor_position_mm": [*obj["xy_mm"], float(dims[2] / 2)],
                    "strength": obj["odor_strength"],
                    "basis": "Semantic fruit-associated source; no exposed-flesh/decomposition simulation",
                }
            )
    validate_layout(layout)
    return layout


def terrain_grid(layout):
    """One shared elevation grid for rendered terrain, collision and placement."""
    if "frozen_heights_mm" in layout.get("terrain", {}):
        return np.asarray(layout["terrain"]["frozen_heights_mm"], dtype=float)
    axis = np.linspace(-200, 200, 401)
    x, y = np.meshgrid(axis, axis)
    if "source_heights_mm" in layout.get("terrain", {}):
        z = np.asarray(layout["terrain"]["source_heights_mm"], dtype=float).copy()
    else:
        z = None
    rng = np.random.default_rng(layout["seed"] + 90210)
    phases = rng.uniform(0, 2 * np.pi, 4)
    z = (
        z
        if z is not None
        else (
            4
            + 2 * np.sin(x / 48 + phases[0]) * np.cos(y / 61 + phases[1])
            + 0.45 * np.sin(x / 8 + phases[2]) * np.cos(y / 11 + phases[3])
        )
    )
    # Supported level pads blend smoothly into the terrain beneath each object.
    for item in layout["objects"]:
        cx, cy = item["xy_mm"]
        radius = item["radius_mm"]
        height = z[int(round(cy + 200)), int(round(cx + 200))]
        distance = np.hypot(x - cx, y - cy)
        weight = np.clip((radius + 8 - distance) / 8, 0, 1)
        weight = weight * weight * (3 - 2 * weight)
        z = z * (1 - weight) + height * weight
    # Taper to the surrounding plane; only the spawn patch is flat, not the lane.
    edge = np.clip((200 - np.maximum(abs(x), abs(y))) / 15, 0, 1)
    z *= edge * edge * (3 - 2 * edge)
    distance = np.hypot(x - SPAWN[0], y - SPAWN[1])
    spawn_blend = np.clip((distance - 5) / 12, 0, 1)
    spawn_blend = spawn_blend * spawn_blend * (3 - 2 * spawn_blend)
    spawn_z = (
        z[int(SPAWN[1] + 200), int(SPAWN[0] + 200)]
        if "source_heights_mm" in layout.get("terrain", {})
        else 0
    )
    z = z * spawn_blend + spawn_z * (1 - spawn_blend)
    return z


def displacement_terrain(layout, path, amplitude_mm):
    """Sample source height using the exact UVs assigned to the ground mesh."""
    if not np.isfinite(amplitude_mm) or amplitude_mm <= 0:
        raise ValueError("Displacement amplitude must be finite and positive")
    image = np.asarray(Image.open(path))
    if image.ndim != 2 or image.dtype.kind != "u":
        raise ValueError("Expected an unsigned grayscale displacement image")
    image = image.astype(float) / np.iinfo(image.dtype).max
    width, depth = layout.get("active_area_mm", [400, 400])
    n = layout.get("terrain_grid_points", 401)
    x, y = np.meshgrid(
        np.linspace(-width / 2, width / 2, n), np.linspace(-depth / 2, depth / 2, n)
    )
    tile_mm = layout.get("material_scales_mm", {}).get("ground_source_tile", 1300)
    u = (x / tile_mm + layout["ground_uv_offset"][0]) % 1
    v = (y / tile_mm + layout["ground_uv_offset"][1]) % 1
    px, py = u * image.shape[1] - 0.5, (1 - v) * image.shape[0] - 0.5
    ix, iy = np.floor(px).astype(int), np.floor(py).astype(int)
    dx, dy = px - ix, py - iy
    h, w = image.shape
    sampled = (1 - dy) * (
        (1 - dx) * image[iy % h, ix % w] + dx * image[iy % h, (ix + 1) % w]
    ) + dy * (
        (1 - dx) * image[(iy + 1) % h, ix % w] + dx * image[(iy + 1) % h, (ix + 1) % w]
    )
    layout["terrain"].update(
        source_heights_mm=(sampled * amplitude_mm).tolist(),
        source="Poly Haven Brown Mud Leaves 01 displacement, 2K PNG",
        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        amplitude_mm=amplitude_mm,
        scale_basis="Assumed full black-to-white relief, not calibrated scan height",
        description="Source displacement aligned to visual UVs; support/spawn pads and edge blend retained",
    )
    return layout


def terrain_visual_mesh(path, heights, offset, tile_mm=1300, extent_mm=(400, 400)):
    """Explicit UVs keep height, albedo and normals registered in world space."""
    n = heights.shape[0]
    width, depth = extent_mm
    x, y = np.meshgrid(
        np.linspace(-width / 2, width / 2, n), np.linspace(-depth / 2, depth / 2, n)
    )
    vertices = np.column_stack([x.ravel(), y.ravel(), heights.ravel()]).tolist()
    uv = np.column_stack(
        [x.ravel() / tile_mm + offset[0], y.ravel() / tile_mm + offset[1]]
    ).tolist()
    faces = []
    for row in range(n - 1):
        for col in range(n - 1):
            a = row * n + col
            faces += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    obj_file(path, vertices, uv, faces)


def terrain_height(layout, xy):
    if "terrain" not in layout:
        return 0.0
    z = terrain_grid(layout)
    x, y = np.clip(np.asarray(xy) + 200, 0, 400)
    ix, iy = min(int(x), 399), min(int(y), 399)
    dx, dy = x - ix, y - iy
    # Use the same cell diagonal as MuJoCo's heightfield triangles.
    if dy <= dx:
        return float(
            z[iy, ix]
            + dx * (z[iy, ix + 1] - z[iy, ix])
            + dy * (z[iy + 1, ix + 1] - z[iy, ix + 1])
        )
    return float(
        z[iy, ix]
        + dy * (z[iy + 1, ix] - z[iy, ix])
        + dx * (z[iy + 1, ix + 1] - z[iy + 1, ix])
    )


def add_terrain(layout):
    # Keep fruit placement/lighting fixed for the flat/undulating comparison.
    counts = {"rock": 0, "twig": 0}
    kept = []
    for item in layout["objects"]:
        kind = item["kind"]
        if kind == "mound":
            continue
        if kind in counts:
            counts[kind] += 1
            if counts[kind] > {"rock": 3, "twig": 2}[kind]:
                continue
        kept.append(item)
    layout["objects"] = kept
    layout["terrain"] = {
        "type": "heightfield",
        "grid_spacing_mm": 1,
        "extent_mm": [400, 400],
        "spawn_plateau_radius_mm": 5,
        "description": "Seeded broad undulations and fine ridges; shared visual/contact elevation",
    }
    for source in layout["food_regions"]:
        source["odor_position_mm"][2] += terrain_height(
            layout, source["odor_position_mm"][:2]
        )
    validate_layout(layout)
    return layout


def odor_at(points, layout):
    points = np.asarray(points, dtype=float)
    if points.shape[-1] != 3 or not np.isfinite(points).all():
        raise ValueError("Expected finite (...,3) points")
    sources = layout["food_regions"]
    positions = np.array([s["odor_position_mm"] for s in sources])
    delta = points[..., None, :] - positions
    return np.exp(
        -np.sum(delta * delta, axis=-1) / (2 * layout["odor_sigma_mm"] ** 2)
    ) * np.array([s["strength"] for s in sources])


def obj_file(path, vertices, uv, faces):
    lines = [f"v {x:.8f} {y:.8f} {z:.8f}" for x, y, z in vertices]
    lines += [f"vt {u:.8f} {v:.8f}" for u, v in uv]
    lines += ["f " + " ".join(f"{i + 1}/{i + 1}" for i in face) for face in faces]
    path.write_text("\n".join(lines) + "\n")


def ground_mesh(
    path,
    offset,
    terrain_hole=False,
    tile_mm=1300,
    half_extent_mm=3000,
    hole_extent_mm=(400, 400),
):
    if terrain_hole:
        # A real hole avoids coplanar background faces at zero-height terrain.
        outer = [
            (-half_extent_mm, -half_extent_mm),
            (half_extent_mm, -half_extent_mm),
            (half_extent_mm, half_extent_mm),
            (-half_extent_mm, half_extent_mm),
        ]
        hx, hy = np.asarray(hole_extent_mm) / 2
        inner = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
        vertices = [[x, y, z] for z in [0, -0.2] for x, y in outer + inner]
        faces = []
        for i in range(4):
            j = (i + 1) % 4
            faces += [
                [i, j, j + 4],
                [i, j + 4, i + 4],
                [i + 8, j + 12, j + 8],
                [i + 8, i + 12, j + 12],
                [i, i + 8, j + 8],
                [i, j + 8, j],
                [i + 4, j + 12, i + 12],
                [i + 4, j + 4, j + 12],
            ]
        uv = [
            [x / tile_mm + offset[0], y / tile_mm + offset[1]] for x, y, z in vertices
        ]
        obj_file(path, vertices, uv, faces)
        return
    vertices = [
        [-half_extent_mm, -half_extent_mm, 0],
        [half_extent_mm, -half_extent_mm, 0],
        [half_extent_mm, half_extent_mm, 0],
        [-half_extent_mm, half_extent_mm, 0],
        [-half_extent_mm, -half_extent_mm, -0.2],
        [half_extent_mm, -half_extent_mm, -0.2],
        [half_extent_mm, half_extent_mm, -0.2],
        [-half_extent_mm, half_extent_mm, -0.2],
    ]
    uv = [[x / tile_mm + offset[0], y / tile_mm + offset[1]] for x, y, z in vertices]
    faces = [
        [0, 1, 2],
        [0, 2, 3],
        [4, 6, 5],
        [4, 7, 6],
        [0, 4, 5],
        [0, 5, 1],
        [1, 5, 6],
        [1, 6, 2],
        [2, 6, 7],
        [2, 7, 3],
        [3, 7, 4],
        [3, 4, 0],
    ]
    obj_file(path, vertices, uv, faces)


def twig_mesh(path, length, radius):
    vertices = []
    uv = []
    faces = []
    n = 16
    for t in [0.0, 1.0]:
        for i in range(n + 1):
            angle = 2 * np.pi * i / n
            vertices.append(
                [(t - 0.5) * length, radius * np.cos(angle), radius * np.sin(angle)]
            )
            uv.append([i / n * 2 * np.pi * radius / 12, t * length / 12])
    for i in range(n):
        a = i
        b = i + n + 1
        faces.extend([[a, b + 1, b], [a, a + 1, b + 1]])
    for t, ring in [(0.0, 0), (1.0, n + 1)]:
        center = len(vertices)
        vertices.append([(t - 0.5) * length, 0, 0])
        uv.append([0.5, t * length / 12])
        for i in range(n):
            faces.append(
                [center, ring + i + 1, ring + i]
                if t == 0
                else [center, ring + i, ring + i + 1]
            )
    obj_file(path, vertices, uv, faces)


def geometry_info(bundle):
    manifest = json.loads((bundle / "manifest.json").read_text())
    points = []
    for line in (bundle / "medium/visual.obj").read_text().splitlines():
        if line.startswith("v "):
            points.append([float(x) for x in line.split()[1:4]])
    radius = max(
        np.linalg.norm(np.array(points)[:, :2], axis=1).max(),
        max(manifest["dimensions_mm"][:2]) / 2,
    )
    return {"dimensions_mm": manifest["dimensions_mm"], "radius_mm": float(radius)}


def material(assets, name, folder):
    mat = ET.SubElement(assets, "material", name=name, roughness="1", metallic="0")
    for role in ["rgb", "normal", "roughness"]:
        ET.SubElement(
            assets,
            "texture",
            name=f"{name}_{role}",
            type="2d",
            file=f"resources/{folder}/{folder}_{role}.png",
        )
        ET.SubElement(mat, "layer", role=role, texture=f"{name}_{role}")


def camera(world, name, pos, target, fovy):
    pos = np.array(pos, dtype=float)
    forward = np.array(target) - pos
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    ET.SubElement(
        world,
        "camera",
        name=name,
        pos=" ".join(map(str, pos)),
        xyaxes=" ".join(map(str, [*right, *up])),
        fovy=str(fovy),
    )


def compose(layout, geometry, output):
    root = ET.Element("mujoco", model="orchard_environment")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    for name in ["apple", "rock", "ground", "bark"]:
        material(assets, "orchard_" + name, name)
    ET.SubElement(
        assets,
        "texture",
        name="orchard_ambient_cube",
        type="cube",
        builtin="flat",
        width="16",
        height="16",
        rgb1=".6 .68 .8",
    )
    ET.SubElement(
        world,
        "light",
        name="orchard_sun",
        directional="true",
        pos="-300 -400 700",
        dir=" ".join(map(str, layout["sun_direction"])),
        intensity=str(layout["sun_intensity"]),
        diffuse="1 .94 .84",
    )
    ET.SubElement(
        world,
        "light",
        name="orchard_ambient",
        type="image",
        texture="orchard_ambient_cube",
        intensity=str(layout["ambient_intensity"]),
    )
    ground_mesh(
        output / "resources/ground.obj",
        layout["ground_uv_offset"],
        terrain_hole="terrain" in layout,
    )
    ET.SubElement(
        assets, "mesh", name="orchard_ground_mesh", file="resources/ground.obj"
    )
    ET.SubElement(
        world,
        "geom",
        name="orchard_ground_visual",
        type="mesh",
        mesh="orchard_ground_mesh",
        castshadow="false",
        material="orchard_ground",
        contype="0",
        conaffinity="0",
        mass="0",
    )
    if "terrain" in layout:
        heights = terrain_grid(layout)
        maximum = float(heights.max())
        ET.SubElement(
            assets,
            "hfield",
            name="orchard_terrain",
            nrow="401",
            ncol="401",
            size=f"200 200 {maximum} 1",
            elevation=" ".join(
                f"{v:.8f}" for v in (np.flipud(heights) / maximum).ravel()
            ),
        )
        ET.SubElement(
            world,
            "geom",
            name="orchard_terrain_collision",
            type="hfield",
            hfield="orchard_terrain",
            material="orchard_ground"
            if "source_heights_mm" not in layout["terrain"]
            else "",
            rgba="1 1 1 1"
            if "source_heights_mm" not in layout["terrain"]
            else "0 0 0 0",
            mass="0",
        )
        if "source_heights_mm" in layout["terrain"]:
            terrain_visual_mesh(
                output / "resources/terrain_visual.obj",
                heights,
                layout["ground_uv_offset"],
            )
            ET.SubElement(
                assets,
                "mesh",
                name="orchard_displaced_mesh",
                file="resources/terrain_visual.obj",
            )
            ET.SubElement(
                world,
                "geom",
                name="orchard_displaced_visual",
                type="mesh",
                mesh="orchard_displaced_mesh",
                material="orchard_ground",
                contype="0",
                conaffinity="0",
                mass="0",
            )
    for item in layout["objects"]:
        name = item["id"]
        kind = item["kind"]
        x, y = item["xy_mm"]
        yaw = item["yaw_rad"]
        z = (
            0
            if kind in ["apple", "rock"]
            else item["thickness_mm"]
            if kind == "twig"
            else item["height_mm"] / 2
        )
        body = ET.SubElement(
            world,
            "body",
            name=name,
            pos=f"{x} {y} {z + terrain_height(layout, [x, y])}",
            quat=f"{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}",
        )
        if kind in ["apple", "rock"]:
            scale = item["scale"]
            dimensions = np.array(geometry[kind]["dimensions_mm"]) * scale
            ET.SubElement(
                assets,
                "mesh",
                name=name + "_mesh",
                file=f"resources/{kind}/{kind}_visual.obj",
                scale=f"{scale} {scale} {scale}",
            )
            ET.SubElement(
                body,
                "geom",
                name=name + "_visual",
                type="mesh",
                mesh=name + "_mesh",
                material="orchard_" + kind,
                contype="0",
                conaffinity="0",
                mass="0",
            )
            ET.SubElement(
                body,
                "geom",
                name=name + "_collision",
                type="ellipsoid",
                size=" ".join(map(str, dimensions / 2)),
                pos=f"0 0 {dimensions[2] / 2}",
                mass=str(0.18 * scale**3 if kind == "apple" else 0.0008 * scale**3),
                friction="1 .005 .0001",
                rgba="0 0 0 0",
                castshadow="false",
            )
        elif kind == "twig":
            length = item["length_mm"]
            radius = item["thickness_mm"]
            file = f"resources/{name}.obj"
            twig_mesh(output / file, length, radius)
            ET.SubElement(assets, "mesh", name=name + "_mesh", file=file)
            ET.SubElement(
                body,
                "geom",
                name=name + "_visual",
                type="mesh",
                mesh=name + "_mesh",
                material="orchard_bark",
                contype="0",
                conaffinity="0",
                mass="0",
            )
            ET.SubElement(
                body,
                "geom",
                name=name + "_collision",
                type="capsule",
                fromto=f"{-length / 2} 0 0 {length / 2} 0 0",
                size=str(radius),
                mass=".00005",
                rgba="0 0 0 0",
                castshadow="false",
            )
        else:
            # Small smooth soil bumps; texture microstructure itself remains visual-only.
            ET.SubElement(
                body,
                "geom",
                name=name + "_visual",
                type="ellipsoid",
                size=f"{item['radius_mm']} {item['radius_mm']} {item['height_mm'] / 2}",
                rgba=".19 .13 .08 1",
                contype="0",
                conaffinity="0",
                mass="0",
            )
            ET.SubElement(
                body,
                "geom",
                name=name + "_collision",
                type="ellipsoid",
                size=f"{item['radius_mm']} {item['radius_mm']} {item['height_mm'] / 2}",
                mass=".00005",
                rgba="0 0 0 0",
                castshadow="false",
            )
    for i, region in enumerate(layout["food_regions"]):
        ET.SubElement(
            world,
            "site",
            name=f"orchard_food_{i}",
            pos=" ".join(map(str, region["odor_position_mm"])),
            size="1",
            rgba="0 0 0 0",
            group="5",
        )
    camera(world, "orchard_overview", [360, -580, 450], [0, 10, 15], 40)
    camera(world, "orchard_low", [-270, -360, 130], [0, 20, 20], 50)
    spawn = np.array(layout["spawn_mm"])
    camera(world, "orchard_fly_close", spawn + [-18, -24, 12], spawn + [5, 6, 2], 50)
    ET.indent(root)
    (output / "environment.xml").write_text(ET.tostring(root, encoding="unicode"))


def prepare_resources(apple, rock, materials, output):
    resources = output / "resources"
    resources.mkdir()
    for name, bundle in [("apple", apple), ("rock", rock)]:
        folder = resources / name
        folder.mkdir()
        shutil.copy2(bundle / "medium/visual.obj", folder / f"{name}_visual.obj")
        for role in ["rgb", "normal", "roughness"]:
            shutil.copy2(bundle / "low" / f"{role}.png", folder / f"{name}_{role}.png")
    for name, source, size in [
        ("ground", "brown_mud_leaves_01", 2048),
        ("bark", "tree_bark_03", 512),
    ]:
        folder = resources / name
        folder.mkdir()
        for role in ["rgb", "normal", "roughness"]:
            image = Image.open(materials / source / f"{role}.png").convert("RGB")
            image.thumbnail((size, size), Image.Resampling.LANCZOS)
            if role == "normal":
                a = np.array(image).astype(float) / 127.5 - 1
                a /= np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)
                image = Image.fromarray(
                    np.clip((a + 1) * 127.5, 0, 255).astype(np.uint8)
                )
            image.save(folder / f"{name}_{role}.png")
    return {"apple": geometry_info(apple), "rock": geometry_info(rock)}


def build(apple, rock, materials, output, seed, terrain=False, displacement_mm=None):
    output.mkdir(parents=True, exist_ok=False)
    geometry = prepare_resources(apple, rock, materials, output)
    layout = generate_layout(seed, geometry)
    terrain = terrain or displacement_mm is not None
    if terrain:
        add_terrain(layout)
    if displacement_mm is not None:
        displacement = materials / "brown_mud_leaves_01/displacement.png"
        displacement_terrain(layout, displacement, displacement_mm)
        shutil.copy2(displacement, output / "resources/ground/source_displacement.png")
        layout["spawn_mm"][2] = 0.8 + terrain_height(layout, SPAWN[:2])
        for source in layout["food_regions"]:
            item = next(o for o in layout["objects"] if o["id"] == source["object"])
            source["odor_position_mm"][2] = geometry["apple"]["dimensions_mm"][
                2
            ] * item["scale"] / 2 + terrain_height(layout, item["xy_mm"])
    layout["geometry"] = geometry
    layout["numpy_version"] = np.__version__
    layout["sources"] = [
        {
            "id": name,
            "source_url": "https://polyhaven.com/a/" + name,
            "license": "CC0-1.0",
        }
        for name in ["food_apple_01", "rock_09", "brown_mud_leaves_01", "tree_bark_03"]
    ]
    layout["physical_assumptions"] = (
        "Static objects; bounding ellipsoid fruit/rock proxies; capsule twigs; assumed friction/mass; "
        + (
            "continuous heightfield ground"
            if terrain
            else "flat ground plus small ellipsoid bumps"
        )
    )
    layout["material_scales_mm"] = {
        "ground_source_tile": 1300,
        "bark_source_tile": 1000,
        "bark_art_directed_twig_tile": 12,
    }
    (output / "layout.json").write_text(json.dumps(layout, indent=2))
    compose(layout, geometry, output)
    records = {
        str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in output.rglob("*")
        if p.is_file()
    }
    (output / "SHA256.json").write_text(json.dumps(records, indent=2))
    return layout


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apple", type=Path, required=True)
    p.add_argument("--rock", type=Path, required=True)
    p.add_argument("--materials", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--terrain",
        action="store_true",
        help="Continuous uneven ground with reduced clutter",
    )
    p.add_argument(
        "--displacement-mm",
        type=float,
        help="Source displacement full black-to-white height in mm (implies --terrain)",
    )
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    build(a.apple, a.rock, a.materials, a.output, a.seed, a.terrain, a.displacement_mm)
