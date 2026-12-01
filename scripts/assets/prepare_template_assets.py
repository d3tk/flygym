"""Prepare authenticated food downloads and native-scale CC0 template assets."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import shutil
import stat
import zipfile

import numpy as np
from PIL import Image
import trimesh

from scripts.assets.fetch_orchard_assets import download, get

POLY = {
    "banana": ("bananas", "bananas_b"),
    "bun": ("hamburger_buns", "hamburger_buns_01"),
    "bark_debris": ("bark_debris_01", "bark_debris_01_a"),
    "moss": ("moss_01", "moss_01_c_LOD0"),
    "stump2": ("tree_stump_02", None),
}
FOOD = {
    "rotten_apple": (
        "rotten_apple_new_game_ready.zip",
        "12d4ca9aaac0442b831b9b1aaea9641e",
        None,
        100.0,
    ),
    "orange_slice": (
        "orange_slice_free.zip",
        "98514894eb7d4c029a3ae29c976fed05",
        None,
        None,
    ),
    "banana_peel": ("banana_peel.zip", "6837ff9043d94451926b22987f3dacde", None, 180.0),
    "waste_apple": (
        "rotten_dirty_organic_waste.zip",
        "531416470faa4711b8c6849061c34357",
        "Apple_Rotten_GEO",
        None,
    ),
    "waste_banana": (
        "rotten_dirty_organic_waste.zip",
        "531416470faa4711b8c6849061c34357",
        "Banana_Peel_GEO",
        None,
    ),
    "orange_peel": (
        "rotten_dirty_organic_waste.zip",
        "531416470faa4711b8c6849061c34357",
        "Orange_Peel_GEO",
        None,
    ),
}


def subset(gltf, name):
    result = copy.deepcopy(gltf)
    if name is None:
        return result
    assert not result.get("animations") and not result.get("skins"), (
        "Static reference meshes only"
    )
    nodes = result["nodes"]
    selected = next(i for i, n in enumerate(nodes) if n.get("name") == name)
    parents = {child: i for i, n in enumerate(nodes) for child in n.get("children", [])}
    keep = set()

    def descendants(i):
        keep.add(i)
        for child in nodes[i].get("children", []):
            descendants(child)

    descendants(selected)
    parent = selected
    while parent in parents:
        parent = parents[parent]
        keep.add(parent)
    indexes = sorted(keep)
    mapping = {old: new for new, old in enumerate(indexes)}
    result["nodes"] = [nodes[i] for i in indexes]
    for node in result["nodes"]:
        if "children" in node:
            node["children"] = [mapping[i] for i in node["children"] if i in keep]
    meshes = sorted({n["mesh"] for n in result["nodes"] if "mesh" in n})
    mesh_map = {old: new for new, old in enumerate(meshes)}
    result["meshes"] = [result["meshes"][i] for i in meshes]
    for node in result["nodes"]:
        if "mesh" in node:
            node["mesh"] = mesh_map[node["mesh"]]
    for scene in result["scenes"]:
        scene["nodes"] = [mapping[i] for i in scene.get("nodes", []) if i in keep]
    return result


def native_dimensions(path):
    scene = trimesh.load(path, force="scene", process=False, skip_materials=True)
    points = []
    for name in scene.graph.nodes_geometry:
        matrix, geometry = scene.graph[name]
        points.append(
            trimesh.transform_points(scene.geometry[geometry].vertices, matrix)
        )
    dims = np.ptp(np.concatenate(points), axis=0) * 1000
    return dims[[0, 2, 1]]


def extract(archive, folder):
    with zipfile.ZipFile(archive) as bundle:
        if sum(i.file_size for i in bundle.infolist()) > 1_000_000_000:
            raise ValueError("Asset archive exceeds 1 GB")
        for item in bundle.infolist():
            if not (folder / item.filename).resolve().is_relative_to(
                folder.resolve()
            ) or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Unsafe archive member")
        bundle.extractall(folder)


def texture_maps(gltf, folder):
    material = gltf["materials"][0]
    pbr = material.get("pbrMetallicRoughness", {})
    spec = material.get("extensions", {}).get("KHR_materials_pbrSpecularGlossiness", {})

    def image(binding):
        path = (
            folder / gltf["images"][gltf["textures"][binding["index"]]["source"]]["uri"]
        )
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Unsafe texture path")
        return Image.open(path)

    base = image(pbr.get("baseColorTexture") or spec["diffuseTexture"]).convert("RGB")
    factor = np.array(
        pbr.get("baseColorFactor", spec.get("diffuseFactor", [1, 1, 1, 1]))
    )[:3]
    color = np.array(base) / 255.0
    linear = (
        np.where(color <= 0.04045, color / 12.92, ((color + 0.055) / 1.055) ** 2.4)
        * factor
    )
    color = np.where(
        linear <= 0.0031308,
        linear * 12.92,
        1.055 * np.maximum(linear, 0) ** (1 / 2.4) - 0.055,
    )
    Image.fromarray(np.uint8(np.clip(color, 0, 1) * 255)).save(folder / "rgb.png")
    if material.get("normalTexture"):
        image(material["normalTexture"]).convert("RGB").save(folder / "normal.png")
    else:
        Image.new("RGB", (2, 2), (128, 128, 255)).save(folder / "normal.png")
    if pbr.get("metallicRoughnessTexture"):
        rough = (
            np.array(image(pbr["metallicRoughnessTexture"]).convert("RGB"))[:, :, 1]
            / 255
            * pbr.get("roughnessFactor", 1)
        )
    elif spec.get("specularGlossinessTexture"):
        gloss = (
            np.array(image(spec["specularGlossinessTexture"]).convert("RGBA"))[:, :, 3]
            / 255
        )
        rough = 1 - gloss * spec.get("glossinessFactor", 1)
    else:
        rough = np.full((2, 2), pbr.get("roughnessFactor", 0.8))
    Image.fromarray(np.uint8(np.clip(rough, 0.04, 1) * 255)).convert("RGB").save(
        folder / "roughness.png"
    )
    return {"rgb": "rgb.png", "normal": "normal.png", "roughness": "roughness.png"}


def write_spec(folder, name, maps, source_url, license_name, basis, extra):
    dims = native_dimensions(folder / "model.gltf")
    target = extra.get("canonical_longest_mm")
    width = float(dims[0] * (target / max(dims) if target else 1))
    spec = dict(
        name=name,
        kind="reference",
        source_url=source_url,
        license=license_name,
        mesh="model.gltf",
        maps=maps,
        width_mm=width,
        mass_kg=1.0,
        friction=[1, 0.005, 0.0001],
        physics_basis="Unused placeholder; visual-only template previews",
        texture_basis=basis,
        source_dimensions_mm=dims.tolist(),
        scale_basis="Native glTF metre-to-mm conversion"
        if not target
        else f"Explicit category calibration: longest dimension {target} mm; source units not physically plausible",
        **extra,
    )
    (folder / "spec.json").write_text(json.dumps(spec, indent=2))
    print(name, "source mm", dims.tolist(), "target width mm", width, flush=True)


def prepare_food(downloads, output, alias):
    file, uid, selected, target = FOOD[alias]
    folder = output / alias
    folder.mkdir()
    archive = downloads / file
    extract(archive, folder)
    gltf = subset(json.loads((folder / "scene.gltf").read_text()), selected)
    if len(gltf["materials"]) != 1:
        raise ValueError("Food asset needs atlas baking")
    (folder / "model.gltf").write_text(json.dumps(gltf))
    maps = texture_maps(gltf, folder)
    credit = (folder / "license.txt").read_text()
    assert "CC-BY-4.0" in credit, "Review unexpected source license"
    write_spec(
        folder,
        alias,
        maps,
        "https://sketchfab.com/3d-models/" + uid,
        "CC-BY-4.0",
        "Source maps; packed roughness/specular-glossiness converted; nonphysical emission omitted",
        dict(
            selected_object=selected,
            canonical_longest_mm=target,
            archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
            attribution=credit,
        ),
    )


def prepare(downloads, output, native_rock):
    output.mkdir(parents=True, exist_ok=False)
    for alias, (name, selected) in POLY.items():
        folder = output / alias
        folder.mkdir()
        files = json.loads(get("https://api.polyhaven.com/files/" + name))
        asset = files["gltf"]["2k"]["gltf"]
        records = [download(asset, folder / "original.gltf")]
        for relative, record in asset["include"].items():
            if not (folder / relative).resolve().is_relative_to(folder.resolve()):
                raise ValueError("Unsafe source path")
            records.append(download(record, folder / relative))
        gltf = subset(json.loads((folder / "original.gltf").read_text()), selected)
        (folder / "model.gltf").write_text(json.dumps(gltf))
        maps = {}
        for role, key in [
            ("rgb", "Diffuse"),
            ("normal", "nor_gl"),
            ("roughness", "Rough"),
        ]:
            path = folder / (role + ".jpg")
            records.append(download(files[key]["2k"]["jpg"], path))
            maps[role] = path.name
        if alias == "moss":
            record = files["Alpha"]["2k"].get("png") or files["Alpha"]["2k"]["jpg"]
            records.append(download(record, folder / "opacity.png"))
        write_spec(
            folder,
            alias,
            maps,
            "https://polyhaven.com/a/" + name,
            "CC0-1.0",
            "Source albedo, normal and roughness",
            dict(selected_object=selected, source_files=records),
        )
    for alias in FOOD:
        prepare_food(downloads, output, alias)
    folder = output / "rock_native"
    shutil.copytree(native_rock, folder)
    gltf = json.loads((folder / "rock.gltf").read_text())
    (folder / "model.gltf").write_text(json.dumps(gltf))
    write_spec(
        folder,
        "rock_native",
        {"rgb": "rgb.jpg", "normal": "normal.jpg", "roughness": "roughness.jpg"},
        "https://polyhaven.com/a/rock_09",
        "CC0-1.0",
        "Original maps",
        {},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["downloads", "output"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--native-rock", type=Path)
    parser.add_argument("--only-food", choices=sorted(FOOD))
    a = parser.parse_args()
    if a.only_food:
        a.output.mkdir(parents=True, exist_ok=False)
        prepare_food(a.downloads, a.output, a.only_food)
    elif a.native_rock is None:
        parser.error("--native-rock is required for the full template library")
    else:
        prepare(a.downloads, a.output, a.native_rock)
