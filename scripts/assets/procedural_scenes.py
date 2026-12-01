"""One seeded, constrained scene sampler with kitchen, waste and forest recipes."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from scipy.ndimage import label
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from scripts.assets.design_scenes import build_design, placement, plot_layout, vertices
from scripts.assets.orchard_scene import displacement_terrain, obj_file

EXTRA = [
    "banana",
    "bun",
    "bark_debris",
    "moss",
    "stump2",
    "rotten_apple",
    "orange_slice",
    "banana_peel",
    "waste_apple",
    "waste_banana",
    "orange_peel",
]
POSES = {"kiwi": 90, "avocado": 90, "waste_banana": 90}


def inside(points, polygon, margin=0):
    points = np.asarray(points)
    polygon = np.asarray(polygon)
    result = np.ones(points.shape[:-1], bool)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        edge = b - a
        delta = points - a
        result &= (
            edge[0] * delta[..., 1] - edge[1] * delta[..., 0]
            >= margin * np.linalg.norm(edge) - 1e-8
        )
    return result


def separated(a, b, gap=4):
    a, b = np.asarray(a), np.asarray(b)
    for polygon in (a, b):
        for edge in np.roll(polygon, -1, axis=0) - polygon:
            axis = np.array([-edge[1], edge[0]])
            norm = np.linalg.norm(axis)
            if norm < 1e-10:
                continue
            axis /= norm
            if (a @ axis).max() + gap <= (b @ axis).min() or (b @ axis).max() + gap <= (
                a @ axis
            ).min():
                return True
    return False


def rectangle(center, size, yaw=0):
    hx, hy = np.asarray(size) / 2
    points = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    angle = np.deg2rad(yaw)
    matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return points @ matrix.T + center


def heights_at(heights, extent, points):
    points = np.asarray(points)
    n = len(heights)
    fraction = (points / extent + 0.5) * (n - 1)
    valid = np.all((fraction >= 0) & (fraction <= n - 1), axis=-1)
    fraction = np.clip(fraction, 0, n - 1)
    cell = np.minimum(fraction.astype(int), n - 2)
    delta = fraction - cell
    x, y = cell[..., 0], cell[..., 1]
    dx, dy = delta[..., 0], delta[..., 1]
    z00 = heights[y, x]
    z10 = heights[y, x + 1]
    z01 = heights[y + 1, x]
    z11 = heights[y + 1, x + 1]
    z = np.where(
        dy <= dx,
        z00 + dx * (z10 - z00) + dy * (z11 - z10),
        z00 + dy * (z01 - z00) + dx * (z11 - z01),
    )
    return np.where(valid, z, 0.0)


def seated(points, item, surface, heights, extent):
    pose = placement(points, item, 0)
    rotation = Rotation.from_quat(np.roll(pose["quat_wxyz"], -1))
    world = rotation.apply(points * item["scale"]) + pose["body_pos_mm"]
    support = (
        heights_at(heights, extent, world[:, :2])
        if surface["id"] == "ground"
        else np.full(len(world), surface["z_mm"])
    )
    burial_fraction = item.get("burial_fraction", 0.0)
    if not 0 <= burial_fraction < 1:
        raise ValueError("Burial fraction must be in [0, 1)")
    burial_depth = float(np.ptp(world[:, 2]) * burial_fraction)
    lift = float(np.max(support - world[:, 2])) - burial_depth
    pose["body_pos_mm"][2] += lift
    pose["bounds_xyz_mm"][0][2] += lift
    pose["bounds_xyz_mm"][1][2] += lift
    pose["support_verification"] = {
        "method": "vertical vertex seating with optional burial; no dynamics/stability test",
        "burial_depth_mm": burial_depth,
        "min_vertex_gap_mm": float(np.min(world[:, 2] + lift - support)),
    }
    return pose


def reachable(design, heights, config):
    width, depth = design["active_area_mm"]
    step = config["access_grid_mm"]
    clearance = config["agent_clearance_mm"]
    x = np.arange(-width / 2 + step / 2, width / 2, step)
    y = np.arange(-depth / 2 + step / 2, depth / 2, step)
    xx, yy = np.meshgrid(x, y)
    points = np.stack([xx, yy], axis=-1)
    spawns = []
    approaches = []
    for surface in design["support_surfaces"]:
        free = inside(points, surface["polygon_xy_mm"], clearance)
        if surface["id"] == "counter":
            for other in design["support_surfaces"]:
                if other["id"] == "board":
                    free &= ~inside(points, other["polygon_xy_mm"], -clearance)
        for item in design["objects"]:
            free &= ~inside(points, item["footprint_xy_mm"], -clearance)
        components, count = label(free)
        if count == 0:
            raise ValueError("No free spawn surface")
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        component = components == int(np.argmax(sizes))
        desired = np.array(surface["spawn_target_mm"])
        dist = np.sum((points - desired) ** 2, axis=-1)
        dist[~component] = np.inf
        index = np.unravel_index(np.argmin(dist), dist.shape)
        xy = points[index]
        z = (
            float(heights_at(heights, np.array([width, depth]), xy))
            if surface["id"] == "ground"
            else surface["z_mm"]
        )
        spawn = {
            "id": surface["id"] + "_spawn",
            "support": surface["id"],
            "xyz_mm": [*xy.tolist(), z + 0.8],
        }
        spawns.append(spawn)
        for item in design["objects"]:
            if item.get("resource") and item["support"] == surface["id"]:
                near = (
                    inside(points, item["footprint_xy_mm"], -(clearance + 15))
                    & component
                )
                if not near.any():
                    raise ValueError("Resource has no connected approach")
                dist = np.sum((points - np.array(item["xy_mm"])) ** 2, axis=-1)
                dist[~near] = np.inf
                goal = points[np.unravel_index(np.argmin(dist), dist.shape)]
                approaches.append(
                    {
                        "resource": item["id"],
                        "spawn": spawn["id"],
                        "xy_mm": goal.tolist(),
                    }
                )
    return spawns, approaches


def setup(template, extent, rng):
    width, depth = extent
    surface_id = "counter" if template["surface"] == "countertop" else "ground"
    surfaces = [
        {
            "id": surface_id,
            "z_mm": 0,
            "polygon_xy_mm": rectangle([0, 0], extent).tolist(),
            "spawn_target_mm": [0, -depth / 2 + 45],
        }
    ]
    structures = []
    anchors = {}
    if surface_id == "counter":
        center = np.array([rng.uniform(-140, 20), rng.uniform(-40, 55)])
        yaw = float(rng.uniform(-15, 15))
        board_size = np.array([420.0, 280.0])
        polygon = rectangle(center, board_size, yaw)
        front = rectangle(center, [1, board_size[1] - 50], yaw)[0:2].mean(axis=0)
        surfaces.append(
            {
                "id": "board",
                "z_mm": 12,
                "polygon_xy_mm": polygon.tolist(),
                "spawn_target_mm": front.tolist(),
            }
        )
        structures = [
            {
                "id": "countertop",
                "size_mm": [width, depth, 35],
                "pos_mm": [0, 0, -17.5],
                "material": "soil",
            },
            {
                "id": "cutting_board",
                "size_mm": [420, 280, 12],
                "pos_mm": [*center.tolist(), 6],
                "euler_deg": [0, 0, yaw],
                "material": "board",
            },
        ]
        anchors["preparation"] = [center]
        anchors["storage"] = [
            np.array(
                [width * 0.3 if center[0] < 0 else -width * 0.3, rng.uniform(-100, 130)]
            )
        ]
    else:
        count = int(rng.integers(1, 3))
        anchors["compost"] = [
            rng.uniform(-0.18, 0.18, 2) * extent for _ in range(count)
        ]
    return surfaces, structures, anchors


def lighting(mode, rng, extent):
    if mode == "artificial":
        direction = [float(rng.uniform(-0.2, 0.2)), -0.1, -1]
        color = [1, 0.8, 0.62]
        intensity = float(rng.uniform(30000, 45000))
    elif mode == "window":
        direction = [-0.6, -0.8, -0.8]
        color = [1, 0.95, 0.86]
        intensity = float(rng.uniform(40000, 60000))
    else:
        direction = [
            float(rng.uniform(-0.8, 0.8)),
            float(rng.uniform(-0.8, 0.8)),
            -(0.4 if mode == "low_sun" else 0.9),
        ]
        color = [1, 0.93, 0.83]
        intensity = float(rng.uniform(35000, 65000))
    structures = []
    if mode == "dappled_daylight":
        for i in range(28):
            target = rng.uniform(-0.5, 0.5, 2) * extent
            z = 2200.0
            xy = target - np.array(direction[:2]) * z / abs(direction[2])
            structures.append(
                {
                    "id": f"canopy_leaf_{i}",
                    "type": "ellipsoid",
                    "size_mm": [
                        float(rng.uniform(45, 110)),
                        float(rng.uniform(30, 75)),
                        2,
                    ],
                    "pos_mm": [*xy.tolist(), z],
                    "euler_deg": [0, 0, float(rng.uniform(0, 360))],
                    "rgba": [0.15, 0.3, 0.09, 1],
                    "purpose": "procedural overhead leaf shadow caster; not a ground item",
                }
            )
    return direction, color, intensity, structures


def candidate_anchor(group, objects, anchors, extent, registry, rng, shadow):
    kind = group["anchor"]
    sigma = group["sigma_mm"]
    wood = [
        o for o in objects if o["asset"] in ("stump", "stump2", "branch", "bark_debris")
    ]
    if kind == "backdrop":
        return np.array(
            [rng.choice([-1, 1]) * (extent[0] / 2 + 330), extent[1] / 2 + 220]
        ), None
    if kind == "shelter":
        source = wood[int(rng.integers(len(wood)))]
        hull = np.array(source["footprint_xy_mm"])
        point = hull[np.argmax(hull @ shadow)]
        return point + shadow * rng.uniform(8, 85) + np.array(
            [-shadow[1], shadow[0]]
        ) * rng.normal(0, sigma), source["id"]
    if kind == "food":
        pool = [np.array(o["xy_mm"]) for o in objects if o.get("resource")]
    elif kind == "wood":
        pool = [np.array(o["xy_mm"]) for o in wood]
    elif kind == "edge":
        edge = rng.uniform(-0.4, 0.4, 2) * extent
        edge[int(rng.integers(2))] *= 1.1
        return edge, None
    else:
        pool = anchors.get(kind, [np.zeros(2)])
    return np.array(pool[int(rng.integers(len(pool)))]) + rng.normal(0, sigma, 2), None


def generate(config, name, seed, registry, images):
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    template = config["templates"][name]
    extent = np.array(template["extent_mm"], float)
    required = {a for g in template["groups"] for a in g["pool"]}
    if not required <= registry.keys():
        raise ValueError(
            f"Missing required assets: {sorted(required - registry.keys())}"
        )
    for attempt in range(24):
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, template["rng_stream"], attempt])
        )
        ground = str(rng.choice(template["ground_choices"]))
        mode = str(rng.choice(template["lighting_choices"]))
        relief = float(rng.uniform(*template["terrain_relief_mm"]))
        wetness = float(
            rng.uniform(0.2, 0.8)
            if name == "outdoor_waste"
            else rng.uniform(0.05, 0.45)
        )
        uv = rng.uniform(0.16, 0.84, 2)
        n = config["preview_grid_points"]
        if template["surface"] == "countertop":
            heights = np.zeros((n, n))
        else:
            source = {
                "active_area_mm": extent.tolist(),
                "terrain_grid_points": n,
                "terrain": {},
                "ground_uv_offset": uv.tolist(),
                "material_scales_mm": {
                    "ground_source_tile": 1260
                    if ground == "leaves_forest_ground"
                    else 1300
                },
            }
            displacement_terrain(source, images[ground], relief)
            heights = np.array(source["terrain"]["source_heights_mm"])
            x, y = np.meshgrid(
                np.linspace(-extent[0] / 2, extent[0] / 2, n),
                np.linspace(-extent[1] / 2, extent[1] / 2, n),
            )
            edge = np.clip(
                np.minimum(extent[0] / 2 - abs(x), extent[1] / 2 - abs(y)) / 75, 0, 1
            )
            heights *= edge * edge * (3 - 2 * edge)
        surfaces, structures, anchors = setup(template, extent, rng)
        direction, color, intensity, canopy = lighting(mode, rng, extent)
        structures += canopy
        if name == "kitchen":
            structures += [
                {
                    "id": "backsplash",
                    "size_mm": [extent[0], 12, 300],
                    "pos_mm": [0, extent[1] / 2 + 6, 150],
                    "rgba": [0.83, 0.84, 0.82, 1],
                },
                {
                    "id": "window_panel",
                    "size_mm": [360, 2, 150],
                    "pos_mm": [0, extent[1] / 2 - 1, 205],
                    "rgba": [0.67, 0.81, 0.91, 1],
                    "roughness": 0.15,
                    "castshadow": False,
                },
            ]
            for i, (size, pos) in enumerate(
                [
                    ([375, 12, 10], [0, extent[1] / 2 - 5, 125]),
                    ([375, 12, 10], [0, extent[1] / 2 - 5, 285]),
                    ([10, 12, 170], [-182, extent[1] / 2 - 5, 205]),
                    ([10, 12, 170], [182, extent[1] / 2 - 5, 205]),
                ]
            ):
                structures.append(
                    {
                        "id": f"window_frame_{i}",
                        "size_mm": size,
                        "pos_mm": pos,
                        "rgba": [0.38, 0.3, 0.2, 1],
                    }
                )
        if name == "kitchen" and mode == "window":
            structures = [s for s in structures if s["id"] != "backsplash"]
            side = (extent[0] - 360) / 2
            for i, (size, pos) in enumerate(
                [
                    ([extent[0], 12, 125], [0, extent[1] / 2 + 6, 62.5]),
                    ([extent[0], 12, 15], [0, extent[1] / 2 + 6, 292.5]),
                    ([side, 12, 160], [-180 - side / 2, extent[1] / 2 + 6, 205]),
                    ([side, 12, 160], [180 + side / 2, extent[1] / 2 + 6, 205]),
                ]
            ):
                structures.append(
                    {
                        "id": f"wall_section_{i}",
                        "size_mm": size,
                        "pos_mm": pos,
                        "rgba": [0.83, 0.84, 0.82, 1],
                    }
                )
        objects = []
        failed = False
        shadow = np.array(direction[:2])
        shadow /= np.linalg.norm(shadow)
        for group in template["groups"]:
            count = int(rng.integers(group["count"][0], group["count"][1] + 1))
            names = list(group["pool"])
            weights = np.array(list(group["pool"].values()), float)
            weights /= weights.sum()
            surface = next(s for s in surfaces if s["id"] == group["support"])
            for _ in range(count):
                for trial in range(1200):
                    asset = str(rng.choice(names, p=weights))
                    xy, anchor_id = candidate_anchor(
                        group, objects, anchors, extent, registry, rng, shadow
                    )
                    scale = (
                        float(rng.uniform(0.95, 1.05))
                        if asset
                        not in ("stump", "stump2", "branch", "bark_debris", "rock")
                        else 1.0
                    )
                    yaw = float(rng.uniform(-180, 180))
                    item = {
                        "id": "".join(part[0].upper() for part in asset.split("_"))
                        + str(len(objects) + 1),
                        "asset": asset,
                        "xy_mm": xy.tolist(),
                        "scale": scale,
                        "euler_deg": [POSES.get(asset, 0), 0, yaw],
                        "support": surface["id"],
                        "group": group["name"],
                        "resource": group.get("resource", False),
                        "backdrop": group.get("backdrop", False),
                    }
                    pose = placement(
                        registry[asset].get("hull_points", registry[asset]["points"]),
                        item,
                        0,
                    )
                    polygon = np.array(pose["footprint_xy_mm"])
                    if (
                        not item["backdrop"]
                        and not inside(polygon, surface["polygon_xy_mm"], 8).all()
                    ):
                        continue
                    if surface["id"] == "counter" and any(
                        not separated(polygon, s["polygon_xy_mm"], 5)
                        for s in surfaces
                        if s["id"] == "board"
                    ):
                        continue
                    if any(
                        not separated(polygon, o["footprint_xy_mm"], 4) for o in objects
                    ):
                        continue
                    if "burial_fraction" in group:
                        # Separate stream preserves the sampled layout when burial changes.
                        burial_rng = np.random.default_rng(
                            np.random.SeedSequence(
                                [
                                    seed,
                                    template["rng_stream"],
                                    attempt,
                                    991,
                                    len(objects),
                                ]
                            )
                        )
                        item["burial_fraction"] = float(
                            burial_rng.uniform(*group["burial_fraction"])
                        )
                    pose = seated(
                        registry[asset]["points"], item, surface, heights, extent
                    )
                    item.update(pose)
                    item["cluster_anchor"] = anchor_id
                    if group.get("fermentation_proxy"):
                        item["fermentation_proxy"] = True
                    objects.append(item)
                    break
                else:
                    failed = True
                    break
            if failed:
                break
        if failed:
            continue
        design = dict(
            id=f"{name}_seed_{seed:04d}",
            title=f"{template['title']} — seed {seed}",
            description="Seeded visual template; no fly rollout or dynamics validation.",
            template=name,
            seed=seed,
            generation_attempt=attempt,
            active_area_mm=extent.tolist(),
            surface=template["surface"],
            ground=ground,
            ground_folder=ground
            if template["surface"] == "countertop"
            else "leaves"
            if ground == "leaves_forest_ground"
            else "ground",
            displacement_mm=relief,
            heightfield_mm=heights.tolist(),
            uv_offset=uv.tolist(),
            ground_roughness=1 if name == "kitchen" else 1 - 0.65 * wetness,
            sun_direction=direction,
            sun_color=color,
            sun_intensity=intensity,
            ambient_intensity=10000,
            clear_color=[0.8, 0.81, 0.8] if name == "kitchen" else [0.65, 0.75, 0.85],
            structures=structures,
            support_surfaces=surfaces,
            objects=objects,
            environment_parameters={
                "lighting_mode": mode,
                "wetness_appearance": wetness,
                "leaf_density_class": "dense"
                if ground == "leaves_forest_ground"
                else "sparse"
                if name != "kitchen"
                else "none",
                "height_grid_spacing_mm": (extent / (n - 1)).tolist(),
            },
            constraints=template["constraints"],
            reproducibility={
                "template_version": config["version"],
                "seed": seed,
                "rng_stream": template["rng_stream"],
                "template_sha256": hashlib.sha256(
                    json.dumps(template, sort_keys=True).encode()
                ).hexdigest(),
                "asset_set_sha256": hashlib.sha256(
                    json.dumps(
                        {k: v["digest"] for k, v in sorted(registry.items())},
                        sort_keys=True,
                    ).encode()
                ).hexdigest(),
                "numpy_version": np.__version__,
            },
        )
        try:
            spawns, approaches = reachable(design, heights, config)
        except ValueError:
            continue
        design["spawn_locations"] = spawns
        design["resource_approaches"] = approaches
        design["accessibility_scope"] = (
            f"Planar {config['access_grid_mm']} mm grid with {config['agent_clearance_mm']} mm clearance; separate support levels; no locomotion or slope validation"
        )
        design["odor_sources"] = [
            {
                "object": o["id"],
                "position_mm": [
                    *o["xy_mm"],
                    float((np.array(o["bounds_xyz_mm"])[:, 2]).mean()),
                ],
                "strength_arbitrary": float(rng.uniform(0.7, 1.3)),
                "model": "uncalibrated semantic point source; no neural/plume coupling",
            }
            for o in objects
            if o["resource"]
        ]
        spawn = spawns[0]["xyz_mm"]
        resources = [o for o in objects if o["resource"]]
        focus = (
            min(
                resources,
                key=lambda o: np.linalg.norm(np.array(o["xy_mm"]) - spawn[:2]),
            )
            if resources
            else next(o for o in objects if o["asset"] == "branch")
        )
        target = [
            *focus["xy_mm"],
            float(np.mean(np.array(focus["bounds_xyz_mm"])[:, 2])),
        ]
        max_height = max(
            [o["bounds_xyz_mm"][1][2] for o in objects]
            + [300 if name == "kitchen" else 0]
        )
        overview = [
            extent[0] * 0.8,
            -extent[1] * 1.15,
            max(max(extent) * 0.9, max_height + 250),
        ]
        design["overview"] = {
            "pos_mm": overview,
            "target_mm": [0, extent[1] * 0.08, 30],
            "fovy_deg": 48,
        }
        low = [spawn[0], spawn[1], spawn[2] + 18]
        design["ground_view"] = {"pos_mm": low, "target_mm": target}
        design["detail_view"] = {
            "pos_mm": [target[0] + 150, target[1] - 180, target[2] + 110],
            "target_mm": target,
        }
        design["camera_path"] = [
            {"time_fraction": 0, "pos_mm": overview, "target_mm": [0, 0, 30]},
            {
                "time_fraction": 0.35,
                "pos_mm": [spawn[0], spawn[1], max_height + 200],
                "target_mm": target,
            },
            {
                "time_fraction": 0.7,
                "pos_mm": [spawn[0], spawn[1], spawn[2] + 60],
                "target_mm": target,
            },
            {"time_fraction": 1, "pos_mm": low, "target_mm": target},
        ]
        return design
    raise ValueError(f"Unable to satisfy {name} constraints for seed {seed}")


def resource_files(base, library, sources, output):
    shutil.copytree(base / "resources", output / "resources")
    for name in [*EXTRA, "rock"]:
        source = library / ("rock_native" if name == "rock" else name)
        folder = output / "resources" / name
        folder.mkdir(exist_ok=True)
        shutil.copy2(source / "high/visual.obj", folder / f"{name}_visual.obj")
        for role in ["rgb", "normal", "roughness"]:
            shutil.copy2(
                source / "medium" / f"{role}.png", folder / f"{name}_{role}.png"
            )
        shutil.copy2(source / "manifest.json", folder / "manifest.json")
    shutil.copy2(
        sources / "leaves_forest_ground/displacement.png",
        output / "resources/leaves/source_displacement.png",
    )
    rng = np.random.default_rng(1701)
    n = 512
    y, x = np.mgrid[:n, :n]
    noise = rng.normal(0, 1, (n, n))
    for name, color, rough in [
        ("counter_quartz", [215, 211, 203], 0.35),
        ("counter_dark", [53, 58, 60], 0.28),
        ("counter_oak", [172, 122, 72], 0.55),
        ("board", [186, 139, 87], 0.65),
        ("cup", [224, 233, 236], 0.18),
    ]:
        folder = output / "resources" / name
        folder.mkdir(exist_ok=True)
        grain = (
            np.sin(y * 0.12 + np.sin(x * 0.015) * 3) * 8 + noise * 3
            if name in ("board", "counter_oak")
            else noise * 6
        )
        rgb = np.clip(np.array(color) + grain[:, :, None], 0, 255).astype(np.uint8)
        Image.fromarray(rgb).save(folder / f"{name}_rgb.png")
        Image.new("RGB", (2, 2), (128, 128, 255)).save(folder / f"{name}_normal.png")
        Image.new("RGB", (2, 2), (int(255 * rough),) * 3).save(
            folder / f"{name}_roughness.png"
        )
    n = 32
    points = []
    uv = []
    for radius, z in [(35, 0), (35, 45), (32, 45), (32, 3)]:
        for i in range(n):
            angle = 2 * np.pi * i / n
            points.append([radius * np.cos(angle), radius * np.sin(angle), z])
            uv.append([i / n, z / 45])
    points += [[0, 0, 0], [0, 0, 3]]
    uv += [[0.5, 0], [0.5, 1]]
    faces = []
    for i in range(n):
        j = (i + 1) % n
        for ring in range(3):
            a = ring * n + i
            b = ring * n + j
            faces.extend([[a, b, b + n], [a, b + n, a + n]])
        faces.extend([[4 * n, j, i], [4 * n + 1, 3 * n + i, 3 * n + j]])
    obj_file(output / "resources/cup/cup_visual.obj", points, uv, faces)


def load_registry(resources):
    result = {}
    for folder in sorted(resources.iterdir()):
        mesh = folder / (folder.name + "_visual.obj")
        if not mesh.exists():
            continue
        digest = hashlib.sha256()
        for path in sorted(folder.iterdir()):
            if path.is_file():
                digest.update(path.name.encode())
                digest.update(path.read_bytes())
        points = vertices(mesh)
        result[folder.name] = {
            "points": points,
            "hull_points": points[ConvexHull(points).vertices],
            "digest": digest.hexdigest(),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["base-preview", "library", "sources", "templates", "output"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    resource_files(a.base_preview, a.library, a.sources, a.output)
    registry = load_registry(a.output / "resources")
    config = json.loads(a.templates.read_text())
    images = {
        "brown_mud_leaves_01": a.output / "resources/ground/source_displacement.png",
        "leaves_forest_ground": a.output / "resources/leaves/source_displacement.png",
    }
    index = []
    credits = []
    seen = set()
    for path in (a.output / "resources").glob("*/manifest.json"):
        m = json.loads(path.read_text())
        if m.get("attribution") and m["source_url"] not in seen:
            credits.append(
                m["attribution"]
                + "\nChanges: source converted to MuJoCo meshes/LODs and material maps; selected collection objects and any size calibration recorded in manifest.\n"
            )
            seen.add(m["source_url"])
    (a.output / "ATTRIBUTION.md").write_text("\n\n".join(credits))
    for name in config["templates"]:
        for seed in a.seeds:
            design = generate(config, name, seed, registry, images)
            manifest = build_design(design, a.base_preview, a.sources, a.output)
            plot_layout(manifest, a.output / design["id"])
            index.append(
                {
                    "id": design["id"],
                    "template": name,
                    "seed": seed,
                    "objects": len(design["objects"]),
                    "generation_attempt": design["generation_attempt"],
                }
            )
            print("Generated", index[-1], flush=True)
    (a.output / "scenes.json").write_text(json.dumps(index, indent=2))
