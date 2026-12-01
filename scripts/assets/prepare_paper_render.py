"""Give an exported paper arena the comparison scene's lighting and normalized cameras."""

import argparse
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def prepare(arena, reference, output, name):
    output.mkdir(parents=True, exist_ok=False)
    layout = json.loads((reference / "layout.json").read_text())
    root = ET.parse(arena).getroot()
    original = ET.parse(reference / "scene.xml").getroot()
    assets = root.find("asset")
    world = root.find("worldbody")
    parents = {c: p for p in root.iter() for c in p}
    for light in list(root.iter("light")):
        parents[light].remove(light)
    for body in list(world.iter("body")):
        if "odor_source_marker_" in body.get("name", ""):
            parents[body].remove(body)
    for texture in list(assets.findall("texture")):
        if texture.get("type") == "skybox":
            assets.remove(texture)
    ambient = copy.deepcopy(original.find("./asset/texture[@name='ambient']"))
    ambient.set("name", "comparison_ambient")
    assets.append(ambient)
    for light in original.findall("./worldbody/light"):
        light = copy.deepcopy(light)
        if light.get("texture") == "ambient":
            light.set("texture", "comparison_ambient")
        world.append(light)
    scale = 100 / float(layout["active_area_mm"][0])
    for camera in original.findall("./worldbody/camera"):
        camera = copy.deepcopy(camera)
        camera.set(
            "pos", " ".join(map(str, np.fromstring(camera.get("pos"), sep=" ") * scale))
        )
        world.append(camera)
    old = root.find("visual")
    if old is not None:
        root.remove(old)
    root.append(copy.deepcopy(original.find("visual")))
    old = root.find("statistic")
    if old is not None:
        root.remove(old)
    ET.SubElement(
        root, "statistic", extent=str(500 * scale), center=f"0 0 {20 * scale}"
    )
    for pose in layout["camera_path"]:
        for key in ["pos_mm", "target_mm"]:
            pose[key] = (np.array(pose[key]) * scale).tolist()
    layout.update(
        id=name,
        title=name,
        active_area_mm=[100, 100],
        objects=[],
        scope="Paper arena only; fly and invisible odor markers omitted; same lighting, image resolution and normalized camera path as outdoor-waste comparison",
    )
    variant = output / "2048"
    variant.mkdir()
    ET.ElementTree(root).write(variant / "scene.xml")
    (output / "layout.json").write_text(json.dumps(layout, indent=2))
    (output / "comparison.json").write_text(
        json.dumps(
            dict(
                source_arena=str(arena),
                camera_scale=scale,
                notes=layout["scope"],
                texture_quality="Original procedural checker texture; no resizing",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arena", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--name", required=True)
    a = p.parse_args()
    prepare(a.arena, a.reference, a.output, a.name)
