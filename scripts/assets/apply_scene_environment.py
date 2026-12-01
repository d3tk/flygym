"""Prepare textured sky assets or apply one environment preset to a scene package."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np


BANK = Path(__file__).resolve().parents[2] / "asset_library/environments"
# HDRI, ambient multiplier and tint, direct multiplier and direction, sky exposure.
OUTDOOR = {
    "daylight": (
        "qwantani_noon_puresky",
        1.0,
        (1, 1, 1),
        1.0,
        (-0.35, -0.4, -0.85),
        0.60,
    ),
    "partly-cloudy": (
        "kloppenheim_05_puresky",
        0.90,
        (0.95, 0.98, 1),
        0.55,
        (-0.35, -0.4, -0.85),
        0.55,
    ),
    "overcast": (
        "overcast_soil_puresky",
        0.75,
        (0.90, 0.95, 1),
        0.10,
        (-0.35, -0.4, -0.85),
        0.48,
    ),
    "sunrise": (
        "qwantani_dawn_puresky",
        0.35,
        (1, 0.90, 0.80),
        0.25,
        (-0.60, -0.78, -0.19),
        0.30,
    ),
    "sunset": (
        "qwantani_sunset_puresky",
        0.40,
        (1, 0.85, 0.75),
        0.30,
        (-0.60, -0.78, -0.15),
        0.32,
    ),
    "dusk": (
        "qwantani_dusk_1_puresky",
        0.12,
        (0.70, 0.80, 1),
        0,
        (-0.60, -0.78, -0.15),
        0.16,
    ),
    "moonlit-night": (
        "qwantani_moon_noon_puresky",
        0.02,
        (0.85, 0.92, 1),
        0,
        (-0.25, -0.5, -0.83),
        0.16,
    ),
    "dark-night": (
        "qwantani_night_puresky",
        0.005,
        (0.90, 0.95, 1),
        0,
        (-0.25, -0.5, -0.83),
        0.08,
    ),
}


def panorama_to_cube(source, output, size=256, exposure=0.60):
    """Sample a spherical photograph onto the six OpenGL cube faces."""
    from PIL import Image
    from scipy.ndimage import map_coordinates

    if source.suffix.lower() == ".hdr":
        import imageio_ffmpeg

        with source.open("rb") as stream:
            header = stream.read(4096)
        dimensions = re.search(rb"(?m)^-Y (\d+) \+X (\d+)$", header)
        if dimensions is None:
            raise ValueError(f"Unsupported Radiance HDR orientation: {source}")
        height, width = map(int, dimensions.groups())
        raw = subprocess.check_output(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-v",
                "error",
                "-i",
                str(source),
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gbrpf32le",
                "pipe:1",
            ]
        )
        image = (
            np.frombuffer(raw, "<f4")
            .reshape(3, height, width)[[2, 0, 1]]
            .transpose(1, 2, 0)
        )
        # Set visible sky exposure independently of the lighting multipliers.
        scale = exposure / np.quantile(image[: height // 2].max(axis=-1), 0.90)
        linear = np.maximum(0, image * scale)
        image = np.round(
            255
            * np.clip(
                np.where(
                    linear < 0.0031308,
                    12.92 * linear,
                    1.055 * linear ** (1 / 2.4) - 0.055,
                ),
                0,
                1,
            )
        ).astype(np.uint8)
    else:
        with Image.open(source) as image:
            image.thumbnail((3072, 1536), Image.Resampling.LANCZOS)
            image = np.asarray(image.convert("RGB"))
    if image.shape[1] != 2 * image.shape[0]:
        raise ValueError("Expected a 2:1 equirectangular panorama")
    height, width = image.shape[:2]
    u, v = np.meshgrid(
        2 * (np.arange(size) + 0.5) / size - 1, 2 * (np.arange(size) + 0.5) / size - 1
    )
    one = np.ones_like(u)
    directions = [
        (one, -v, -u),
        (-one, -v, u),
        (u, one, v),
        (u, -one, -v),
        (u, -v, one),
        (-u, -v, -one),
    ]
    cube = []
    # Wrap horizontally, and clamp the pole rows to avoid mixing north and south.
    image = np.concatenate((image[:, -1:], image, image[:, :1]), axis=1)
    for x, y, z in directions:
        longitude = np.arctan2(x, -z)
        latitude = np.arcsin(y / np.sqrt(x * x + y * y + z * z))
        row = (0.5 - latitude / np.pi) * height - 0.5
        col = (longitude / (2 * np.pi) + 0.5) * width + 0.5
        cube.append(
            np.stack(
                [
                    map_coordinates(image[..., c], [row, col], order=1, mode="nearest")
                    for c in range(3)
                ],
                axis=-1,
            )
        )
    Image.fromarray(np.concatenate(cube)).save(output, optimize=True)


def apply(scene, output, preset=None, *, seed=None):
    tree = ET.parse(scene / "scene.xml")
    assets, world = tree.find("asset"), tree.find("worldbody")
    fill, key = world.find("light[@name='fill']"), world.find("light[@name='sun']")
    texture = assets.find("texture[@name='ambient']")
    if fill is None or key is None or texture is None:
        raise ValueError(
            "Expected a procedural scene with sun, fill, and ambient assets"
        )
    kitchen = any(
        world.find(f"geom[@name='{name}']") is not None
        for name in ("backsplash", "window_panel")
    )
    if preset is None:
        if seed is None:
            raise ValueError("Give a preset or an environment seed")
        preset = (
            "kitchen"
            if kitchen
            else str(np.random.default_rng(seed).choice(list(OUTDOOR)))
        )
    if (preset == "kitchen") != kitchen:
        raise ValueError(
            "Use kitchen on a kitchen scene and sky presets on outdoor scenes"
        )
    if preset == "kitchen":
        ambient, sun, color, direction = (
            12000,
            23000,
            (1, 0.96, 0.87),
            (0.45, -0.7, -0.65),
        )
        hdri, forest, moon = None, False, 0
    else:
        hdri, fill_scale, color, sun_scale, direction, _ = OUTDOOR[preset]
        forest = tree.getroot().get("model", "").startswith("forest")
        ambient = 20000 * fill_scale * (0.7 if forest else 1)
        sun = 36500 * sun_scale * (0.55 if forest else 1)
        moon = (
            36500 * 0.004 * (0.55 if forest else 1) if preset == "moonlit-night" else 0
        )
    source = BANK / f"{preset}.png"
    if not source.is_file():
        raise FileNotFoundError(source)
    shutil.copytree(scene, output)
    environment = output / "environment"
    environment.mkdir()
    shutil.copyfile(source, environment / source.name)
    fill.set("intensity", str(ambient))
    key.attrib.update(
        intensity=str(sun),
        diffuse=" ".join(map(str, color)),
        dir=" ".join(map(str, direction)),
    )
    if preset == "kitchen":
        for geom in list(world.findall("geom")):
            if geom.get("name", "").startswith(("backsplash", "window_")):
                if geom.get("contype") != "0" or geom.get("conaffinity") != "0":
                    raise ValueError("Backdrop would replace a collision geom")
                world.remove(geom)
        half_width = 1200
        bottom, top = -500, 1100
        corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        lines = ["vt 1 0", "vt 0 0", "vt 0 1", "vt 1 1"]
        for i, (x, y) in enumerate(corners):
            lines.extend(
                f"v {x * half_width} {y * half_width} {z}" for z in (bottom, top)
            )
            a, b = 2 * i + 1, 2 * ((i + 1) % len(corners)) + 1
            lines.extend([f"f {a}/1 {b + 1}/3 {b}/2", f"f {a}/1 {a + 1}/4 {b + 1}/3"])
        (environment / "backdrop.obj").write_text("\n".join(lines) + "\n")
        ET.SubElement(
            assets,
            "texture",
            name="environment_backdrop",
            type="2d",
            colorspace="sRGB",
            file=f"environment/{source.name}",
        )
        # Legacy RGB material keeps the plate out of the surface texture sweep.
        ET.SubElement(
            assets,
            "material",
            name="environment_backdrop",
            texture="environment_backdrop",
            roughness="1",
        )
        ET.SubElement(
            assets,
            "mesh",
            name="environment_backdrop",
            file="environment/backdrop.obj",
            inertia="shell",
        )
        ET.SubElement(
            world,
            "geom",
            name="environment_backdrop",
            type="mesh",
            mesh="environment_backdrop",
            material="environment_backdrop",
            contype="0",
            conaffinity="0",
            mass="0",
            castshadow="false",
        )
        for name, z, color in [
            ("floor", bottom - 2, ".45 .41 .35 1"),
            ("ceiling", top + 2, ".82 .8 .74 1"),
        ]:
            ET.SubElement(
                world,
                "geom",
                name=f"environment_backdrop_{name}",
                type="box",
                size=f"{half_width} {half_width} 2",
                pos=f"0 0 {z}",
                rgba=color,
                contype="0",
                conaffinity="0",
                mass="0",
                castshadow="false",
            )
    else:
        fields = dict(
            file=f"environment/{source.name}",
            gridsize="6 1",
            gridlayout="RLUDFB",
            colorspace="sRGB",
        )
        texture.attrib.clear()
        tint = " ".join(map(str, color))
        texture.attrib.update(
            name="ambient",
            type="cube",
            builtin="flat",
            rgb1=tint,
            rgb2=tint,
            width="16",
        )
        key.set("active", "true" if sun else "false")
        key.set("castshadow", "true" if sun and preset != "overcast" else "false")
        if moon:
            ET.SubElement(
                world,
                "light",
                name="moon",
                type="directional",
                dir=" ".join(map(str, direction)),
                diffuse="1 .98 .95",
                intensity=str(moon),
                castshadow="true",
            )
        ET.SubElement(
            assets, "texture", name="environment_sky", type="skybox", **fields
        )
    tree.write(output / "scene.xml", encoding="unicode")
    report = output / "scene-report.json"
    if report.exists():
        data = json.loads(report.read_text())
        data["environment"] = {
            "preset": preset,
            "ambient_intensity": ambient,
            "sun_intensity": sun,
            "moon_intensity": moon,
            "hdri_id": hdri,
            "forest_canopy_attenuation": forest,
            "selection_seed": seed,
        }
        report.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cube = commands.add_parser("cube")
    cube.add_argument("panorama", type=Path)
    cube.add_argument("output", type=Path)
    cube.add_argument("--exposure", type=float, default=0.60)
    scene_parser = commands.add_parser("apply")
    scene_parser.add_argument("scene", type=Path)
    scene_parser.add_argument("output", type=Path)
    select = scene_parser.add_mutually_exclusive_group(required=True)
    select.add_argument("--preset", choices=[*OUTDOOR, "kitchen"])
    select.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.command == "cube":
        panorama_to_cube(args.panorama, args.output, exposure=args.exposure)
    else:
        apply(args.scene, args.output, args.preset, seed=args.seed)
