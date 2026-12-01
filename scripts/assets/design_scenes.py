"""Assemble environment-only design previews and exact projected item footprints."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from scripts.assets.orchard_scene import (
    camera,
    displacement_terrain,
    ground_mesh,
    material,
    terrain_visual_mesh,
    twig_mesh,
)

LIBRARY = {
    "kiwi": "food_kiwi_01",
    "avocado": "food_avocado_01",
    "stump": "tree_stump_01",
    "branch": "dry_branches_medium_01",
}
COLORS = {
    "apple": "#c54c38",
    "kiwi": "#9b783d",
    "avocado": "#417c3c",
    "rock": "#808895",
    "twig": "#aa763d",
    "stump": "#60432b",
    "branch": "#825b3c",
    "banana": "#d9bb48",
    "bun": "#b98c55",
    "bark_debris": "#755235",
    "moss": "#4f813d",
    "stump2": "#6d543b",
    "rotten_apple": "#865f3a",
    "orange_slice": "#e88b35",
    "banana_peel": "#d1af4f",
    "waste_apple": "#8c714b",
    "waste_banana": "#a58a52",
    "orange_peel": "#d99842",
    "cup": "#8ca7bc",
}


def vertices(path):
    return np.array(
        [
            [float(v) for v in line.split()[1:4]]
            for line in path.read_text().splitlines()
            if line.startswith("v ")
        ]
    )


def placement(points, item, ground_z):
    rotation = Rotation.from_euler(
        "xyz", item.get("euler_deg", [0, 0, 0]), degrees=True
    )
    transformed = rotation.apply(points * item.get("scale", 1))
    lo, hi = transformed.min(axis=0), transformed.max(axis=0)
    center = (lo + hi) / 2
    pos = np.array([*item["xy_mm"], ground_z]) - np.array([center[0], center[1], lo[2]])
    world = transformed + pos
    hull = world[ConvexHull(world[:, :2]).vertices, :2]
    return dict(
        body_pos_mm=pos.tolist(),
        quat_wxyz=np.roll(rotation.as_quat(), 1).tolist(),
        footprint_xy_mm=hull.tolist(),
        bounds_xyz_mm=[world.min(axis=0).tolist(), world.max(axis=0).tolist()],
    )


def polygons_overlap(a, b):
    for polygon in (a, b):
        for edge in np.roll(polygon, -1, axis=0) - polygon:
            axis = np.array([-edge[1], edge[0]])
            if (
                np.dot(a, axis).max() <= np.dot(b, axis).min()
                or np.dot(b, axis).max() <= np.dot(a, axis).min()
            ):
                return False
    return True


def prepare_resources(reference, library, sources, output):
    resources = output / "resources"
    resources.mkdir()
    for asset in ["apple", "rock", "bark", "ground"]:
        shutil.copytree(reference / "resources" / asset, resources / asset)
    for asset, name in LIBRARY.items():
        dest = resources / asset
        dest.mkdir()
        lod = "high"
        shutil.copy2(library / name / lod / "visual.obj", dest / f"{asset}_visual.obj")
        for role in ["rgb", "normal", "roughness"]:
            shutil.copy2(
                library / name / "medium" / f"{role}.png", dest / f"{asset}_{role}.png"
            )
        shutil.copy2(library / name / "manifest.json", dest / "manifest.json")
    dest = resources / "leaves"
    dest.mkdir()
    for role in ["rgb", "normal", "roughness"]:
        Image.open(sources / "leaves_forest_ground" / f"{role}.jpg").convert(
            "RGB"
        ).save(dest / f"leaves_{role}.png")


def build_design(design, reference, sources, output):
    folder = output / design["id"]
    folder.mkdir()
    width, depth = design.get("active_area_mm", [400, 400])
    countertop = design.get("surface") == "countertop"
    leaves = design["ground"] == "leaves_forest_ground"
    tile = width if countertop else 1260 if leaves else 1300
    ground_folder = design.get("ground_folder", "leaves" if leaves else "ground")
    if "heightfield_mm" in design:
        heights = np.asarray(design["heightfield_mm"])
    else:
        displacement = (
            sources / "leaves_forest_ground/displacement.png"
            if leaves
            else reference / "resources/ground/source_displacement.png"
        )
        terrain = {
            "terrain": {},
            "ground_uv_offset": design["uv_offset"],
            "active_area_mm": [width, depth],
            "material_scales_mm": {"ground_source_tile": tile},
        }
        displacement_terrain(terrain, displacement, design.get("displacement_mm", 3))
        heights = np.asarray(terrain["terrain"]["source_heights_mm"])
        n = len(heights)
        x, y = np.meshgrid(
            np.linspace(-width / 2, width / 2, n), np.linspace(-depth / 2, depth / 2, n)
        )
        blend = np.clip(np.minimum(width / 2 - abs(x), depth / 2 - abs(y)) / 15, 0, 1)
        heights = heights * blend * blend * (3 - 2 * blend)
    if not countertop:
        terrain_visual_mesh(
            folder / "terrain.obj",
            heights,
            design["uv_offset"],
            tile_mm=tile,
            extent_mm=(width, depth),
        )
        ground_mesh(
            folder / "background.obj",
            design["uv_offset"],
            terrain_hole=True,
            tile_mm=tile,
            half_extent_mm=30000,
            hole_extent_mm=(width, depth),
        )
    root = ET.Element("mujoco", model=design["id"])
    ET.SubElement(root, "statistic", extent="500", center="0 0 20")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "map", znear=".0001", zfar="100")
    ET.SubElement(visual, "headlight", active="0")
    assets = ET.SubElement(root, "asset")
    world = ET.SubElement(root, "worldbody")
    used = {"bark" if o["asset"] == "twig" else o["asset"] for o in design["objects"]}
    used |= {
        x["material"]
        for x in design.get("structures", [])
        if x.get("material") and x["material"] != "soil"
    }
    for asset in sorted(used):
        material(assets, asset, asset)
    material(assets, "soil", ground_folder)
    soil = assets.find('material[@name="soil"]')
    soil.set("roughness", str(design.get("ground_roughness", 1)))
    for element in assets.findall(".//*[@file]"):
        element.set("file", "../" + element.get("file"))
    ET.SubElement(
        assets,
        "texture",
        name="ambient",
        type="cube",
        builtin="flat",
        width="16",
        height="16",
        rgb1=".64 .7 .8",
    )
    ET.SubElement(
        world,
        "light",
        name="sun",
        directional="true",
        pos="-300 -400 700",
        dir=" ".join(map(str, design["sun_direction"])),
        intensity=str(design["sun_intensity"]),
        diffuse=" ".join(map(str, design.get("sun_color", [1, 0.94, 0.84]))),
    )
    ET.SubElement(
        world,
        "light",
        name="fill",
        type="image",
        texture="ambient",
        intensity=str(design.get("ambient_intensity", 10000)),
    )
    for name in [] if countertop else ["terrain", "background"]:
        ET.SubElement(assets, "mesh", name=name, file=name + ".obj")
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="mesh",
            mesh=name,
            material="soil",
            contype="0",
            conaffinity="0",
            mass="0",
            castshadow="false" if name == "background" else "true",
        )
    for structure in design.get("structures", []):
        mat = structure.get("material")
        if not mat:
            mat = "structure_" + structure["id"]
            ET.SubElement(
                assets,
                "material",
                name=mat,
                rgba=" ".join(map(str, structure.get("rgba", [0.8, 0.8, 0.8, 1]))),
                roughness=str(structure.get("roughness", 0.7)),
                metallic="0",
            )
        quat = np.roll(
            Rotation.from_euler(
                "xyz", structure.get("euler_deg", [0, 0, 0]), degrees=True
            ).as_quat(),
            1,
        )
        ET.SubElement(
            world,
            "geom",
            name=structure["id"],
            type=structure.get("type", "box"),
            size=" ".join(map(str, np.array(structure["size_mm"]) / 2)),
            pos=" ".join(map(str, structure["pos_mm"])),
            quat=" ".join(map(str, quat)),
            material=mat,
            castshadow="true" if structure.get("castshadow", True) else "false",
            mass="0",
            contype="0",
            conaffinity="0",
        )
    objects = []
    for item in design["objects"]:
        item = dict(item)
        asset = item["asset"]
        name = item["id"]
        if asset == "twig":
            mesh = folder / f"{name}.obj"
            twig_mesh(mesh, item["length_mm"], item["radius_mm"])
            file = mesh.name
            mat = "bark"
        else:
            mesh = output / "resources" / asset / f"{asset}_visual.obj"
            file = f"../resources/{asset}/{asset}_visual.obj"
            mat = asset
        points = vertices(mesh)
        keys = ("body_pos_mm", "quat_wxyz", "footprint_xy_mm", "bounds_xyz_mm")
        if all(k in item for k in keys):
            pose = {k: item[k] for k in keys}
        else:
            ix, iy = np.clip(
                np.round(
                    (np.array(item["xy_mm"]) / [width, depth] + 0.5)
                    * (len(heights) - 1)
                ),
                0,
                len(heights) - 1,
            ).astype(int)
            base_z = (
                float(heights[iy, ix])
                if np.all(abs(np.array(item["xy_mm"])) <= [width / 2, depth / 2])
                else 0.0
            )
            pose = placement(points, item, base_z)
        ET.SubElement(
            assets,
            "mesh",
            name=name + "_mesh",
            file=file,
            scale=" ".join([str(item.get("scale", 1))] * 3),
        )
        body = ET.SubElement(
            world,
            "body",
            name=name,
            pos=" ".join(map(str, pose["body_pos_mm"])),
            quat=" ".join(map(str, pose["quat_wxyz"])),
        )
        ET.SubElement(
            body,
            "geom",
            name=name + "_visual",
            type="mesh",
            mesh=name + "_mesh",
            material=mat,
            mass="0",
            contype="0",
            conaffinity="0",
        )
        objects.append(dict(item, **pose))
    for i, a in enumerate(objects):
        for b in objects[:i]:
            assert not polygons_overlap(
                np.array(a["footprint_xy_mm"]), np.array(b["footprint_xy_mm"])
            ), f"Overlapping footprints: {a['id']}, {b['id']} in {design['id']}"
    overview = design.get(
        "overview",
        {"pos_mm": [400, -560, 420], "target_mm": [0, 40, 20], "fovy_deg": 42},
    )
    camera(
        world,
        "overview",
        overview["pos_mm"],
        overview["target_mm"],
        overview["fovy_deg"],
    )
    view = design.get(
        "ground_view", {"pos_mm": [0, -200, 14], "target_mm": [0, 70, 20]}
    )
    camera(world, "ground_view", view["pos_mm"], view["target_mm"], 55)
    view = design.get(
        "detail_view", {"pos_mm": [-135, -100, 65], "target_mm": [-25, 70, 40]}
    )
    camera(world, "detail", view["pos_mm"], view["target_mm"], 50)
    ET.indent(root)
    ET.ElementTree(root).write(folder / "scene.xml", encoding="unicode")
    manifest = dict(
        design,
        objects=objects,
        active_area_mm=[width, depth],
        units={"length": "mm"},
        visual_only=True,
        terrain=dict(
            source=design["ground"],
            tile_mm=tile,
            assumed_black_white_relief_mm=design.get("displacement_mm", 3),
            actual_range_mm=[float(heights.min()), float(heights.max())],
            normal_map_enabled=True,
        ),
        camera_path=[
            {
                "time_fraction": 0,
                "pos_mm": overview["pos_mm"],
                "target_mm": overview["target_mm"],
            },
            {
                "time_fraction": 0.3,
                "pos_mm": [270, -340, 200],
                "target_mm": [0, 45, 25],
            },
            {"time_fraction": 0.65, "pos_mm": [0, -200, 14], "target_mm": [0, 50, 18]},
            {"time_fraction": 1, "pos_mm": [0, -65, 18], "target_mm": [0, 85, 25]},
        ],
        scope="Environment visual design only: no fly, simulation stepping, controller or collision validation. Backdrops keep native physical scale; the declared study area is a reference boundary.",
    )
    if "camera_path" in design:
        manifest["camera_path"] = design["camera_path"]
    (folder / "layout.json").write_text(json.dumps(manifest, indent=2))
    with (folder / "placements.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "id",
                "asset",
                "center_x_mm",
                "center_y_mm",
                "body_x_mm",
                "body_y_mm",
                "body_z_mm",
                "scale",
                "backdrop",
            ]
        )
        for o in objects:
            writer.writerow(
                [
                    o["id"],
                    o["asset"],
                    *o["xy_mm"],
                    *o["body_pos_mm"],
                    o.get("scale", 1),
                    o.get("backdrop", False),
                ]
            )
    return manifest


def plot_layout(manifest, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle, Patch

    width, depth = manifest.get("active_area_mm", [400, 400])
    hx, hy = width / 2, depth / 2
    for context in [False, True]:
        fig, ax = plt.subplots(figsize=(9, 8))
        used = set()
        for surface in manifest.get("support_surfaces", []):
            if surface["id"] == "board":
                ax.add_patch(
                    Polygon(
                        surface["polygon_xy_mm"],
                        facecolor="#ddc7a5",
                        edgecolor="#654c32",
                        alpha=0.4,
                    )
                )
                center = np.array(surface["polygon_xy_mm"]).mean(axis=0)
                ax.text(*center, "Preparation board", fontsize=8)
        for obj in manifest["objects"]:
            asset = obj["asset"]
            used.add(asset)
            points = np.array(obj["footprint_xy_mm"])
            ax.add_patch(
                Polygon(
                    points,
                    closed=True,
                    facecolor=COLORS[asset],
                    edgecolor="black",
                    alpha=0.7,
                    lw=0.8,
                )
            )
            x, y = obj["xy_mm"]
            ax.plot(x, y, "k+", ms=4)
            if asset != "moss" and (context or (abs(x) < hx and abs(y) < hy)):
                ax.annotate(
                    obj["id"],
                    (x, y),
                    xytext=(4, 5),
                    textcoords="offset points",
                    fontsize=8,
                )
        moss = [o for o in manifest["objects"] if o["asset"] == "moss"]
        for anchor in {o.get("cluster_anchor") for o in moss}:
            group = [o for o in moss if o.get("cluster_anchor") == anchor]
            if group:
                xy = np.mean([o["xy_mm"] for o in group], axis=0)
                if context or (abs(xy[0]) < hx and abs(xy[1]) < hy):
                    ax.annotate(f"Moss: {len(group)} clumps", xy, fontsize=8)
        for spawn in manifest.get("spawn_locations", []):
            ax.plot(*spawn["xyz_mm"][:2], marker="*", color="#176ab5", ms=10)
            ax.annotate(
                spawn["id"],
                spawn["xyz_mm"][:2],
                fontsize=8,
                xytext=(3, -12),
                textcoords="offset points",
            )
        ax.add_patch(
            Rectangle(
                (-hx, -hy),
                width,
                depth,
                fill=False,
                edgecolor="black",
                linestyle="--",
                lw=1.5,
            )
        )
        if context:
            points = np.concatenate(
                [np.array(o["footprint_xy_mm"]) for o in manifest["objects"]]
                + [np.array([[-hx - 20, -hy - 20], [hx + 20, hy + 20]])]
            )
            lo, hi = points.min(axis=0) - 30, points.max(axis=0) + 30
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(lo[1], hi[1])
        else:
            ax.set_xlim(-hx - 20, hx + 20)
            ax.set_ylim(-hy - 20, hy + 20)
            tick = 50 if max(width, depth) <= 500 else 100
            ax.set_xticks(np.arange(-hx, hx + 1, tick))
            ax.set_yticks(np.arange(-hy, hy + 1, tick))
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)
        ax.set(
            xlabel="x (mm)",
            ylabel="y (mm)",
            title=manifest["title"]
            + (" — full context" if context else " — item layout"),
        )
        ax.legend(
            handles=[
                Patch(facecolor=COLORS[k], label=k, alpha=0.7) for k in sorted(used)
            ],
            loc="upper left",
            fontsize=8,
        )
        fig.text(
            0.5,
            0.015,
            f"Rendered mesh footprints; crosses mark item centers. Study area: {width} × {depth} mm. Blue stars: proposed spawns.",
            ha="center",
            fontsize=8,
        )
        fig.tight_layout(rect=[0, 0.035, 1, 1])
        fig.savefig(
            folder / ("layout_context.png" if context else "layout_xy.png"), dpi=160
        )
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["reference", "library", "sources", "designs", "output"]:
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    prepare_resources(a.reference, a.library, a.sources, a.output)
    designs = json.loads(a.designs.read_text())
    for design in designs["designs"]:
        manifest = build_design(design, a.reference, a.sources, a.output)
        plot_layout(manifest, a.output / design["id"])
        print("Built", design["id"], flush=True)
