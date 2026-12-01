"""Small single-material mesh asset contract, expressed in FlyGym millimetres."""

import math
import re
import xml.etree.ElementTree as ET

import numpy as np


def validate_spec(spec):
    if not re.fullmatch("[a-z][a-z0-9_]*", spec["name"]):
        raise ValueError("name must be a lowercase identifier")
    if spec["kind"] not in [
        "reference",
        "synthetic_reconstruction",
        "photographic_reconstruction",
    ]:
        raise ValueError("Unknown source kind")
    if "keep_largest_component" in spec and not isinstance(
        spec["keep_largest_component"], bool
    ):
        raise ValueError("keep_largest_component must be a boolean")
    for key in ["width_mm", "mass_kg"]:
        if not math.isfinite(spec[key]) or spec[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if len(spec["friction"]) != 3 or any(
        not math.isfinite(x) or x < 0 for x in spec["friction"]
    ):
        raise ValueError("friction must contain three finite nonnegative values")
    if not {"rgb"} <= spec["maps"].keys() or not spec["maps"].keys() <= {
        "rgb",
        "normal",
        "roughness",
    }:
        raise ValueError("Expected RGB and optional OpenGL normal/roughness maps")
    for key in ["license", "source_url", "physics_basis", "texture_basis"]:
        if not spec.get(key):
            raise ValueError(f"Missing {key}")


def asset_xml(spec, lod, dimensions, maps):
    """Return an includeable asset/body fragment; visual and collision stay separate."""
    validate_spec(spec)
    name = spec["name"]
    root = ET.Element("mujoco")
    assets = ET.SubElement(root, "asset")
    ET.SubElement(assets, "mesh", name=f"{name}_mesh", file=f"{lod}/visual.obj")
    mat = ET.SubElement(
        assets, "material", name=f"{name}_material", roughness="1", metallic="0"
    )
    for role, path in maps.items():
        texname = f"{name}_{role}"
        ET.SubElement(assets, "texture", name=texname, type="2d", file=path)
        ET.SubElement(mat, "layer", role=role, texture=texname)
    world = ET.SubElement(root, "worldbody")
    body = ET.SubElement(world, "body", name=name)
    # Static by default; callers add a freejoint when a movable apple is desired.
    ET.SubElement(
        body,
        "geom",
        name=f"{name}_visual",
        type="mesh",
        mesh=f"{name}_mesh",
        material=f"{name}_material",
        contype="0",
        conaffinity="0",
        mass="0",
        group="1",
    )
    radii = [float(x) / 2 for x in dimensions]
    ET.SubElement(
        body,
        "geom",
        name=f"{name}_collision",
        type="ellipsoid",
        size=" ".join(map(str, radii)),
        pos=f"0 0 {radii[2]}",
        mass=str(spec["mass_kg"]),
        friction=" ".join(map(str, spec["friction"])),
        rgba="0 0 0 0",
        castshadow="false",
        group="3",
    )
    return ET.tostring(root, encoding="unicode")


def calibrate_vertices(points, width_mm, up_axis="Z"):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected an Nx3 vertex array")
    if up_axis not in ["Y", "Z"]:
        raise ValueError("Expected Y or Z up")
    if up_axis == "Y":
        points = points[:, [0, 2, 1]] * [1, -1, 1]
    if (
        points.ndim != 2
        or points.shape[1] != 3
        or not np.isfinite(points).all()
        or np.any(np.ptp(points, axis=0) <= 0)
    ):
        raise ValueError("Expected finite nondegenerate 3D vertices")
    if not np.isfinite(width_mm) or width_mm <= 0:
        raise ValueError("Width must be finite and positive")
    factor = width_mm / np.ptp(points[:, 0])
    origin = (points.min(0) + points.max(0)) / 2
    origin[2] = points[:, 2].min()
    return (points - origin) * factor, float(factor), origin
