"""Place existing encounters across a recorded clear-path approach, without steering."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from scripts.assets import obstacle_encounters as encounters
from scripts.assets.orchard_scene import terrain_height


def track_intercept(trace, x):
    candidates = np.flatnonzero(trace["x_mm"] >= x)
    if not len(candidates) or candidates[0] == 0:
        raise ValueError("Trace must approach and cross the requested x coordinate")
    hi = int(candidates[0])
    lo = hi - 1
    weight = (x - trace["x_mm"][lo]) / (trace["x_mm"][hi] - trace["x_mm"][lo])
    y = (1 - weight) * trace["y_mm"][lo] + weight * trace["y_mm"][hi]
    a, b = max(0, hi - 25), min(len(trace) - 1, hi + 25)
    yaw = float(
        np.arctan2(
            trace["y_mm"][b] - trace["y_mm"][a], trace["x_mm"][b] - trace["x_mm"][a]
        )
    )
    return np.array([x, float(y)]), yaw


def align(output, trace_path):
    trace = np.genfromtxt(trace_path, delimiter=",", names=True)
    xy, yaw = track_intercept(trace, float(encounters.OBSTACLE_XY[0]))
    for name, (kind, height) in encounters.CASES.items():
        folder = output / name
        layout = json.loads((folder / "layout.json").read_text())
        info = layout["encounter"]
        info["xy_mm"] = xy.tolist()
        info["placement"] = (
            "Intercept of recorded clear-path track; no gait/physics changes"
        )
        info["approach_yaw_rad"] = yaw
        info["approach_trace"] = str(trace_path)
        root = ET.parse(folder / "environment.xml").getroot()
        body = root.find('./worldbody/body[@name="encounter_obstacle"]')
        if body is not None:
            ground = terrain_height(layout, xy)
            if kind == "rock":
                angle = yaw
                z = ground
                dimensions = np.array(info["dimensions_mm"])
                half_x = (
                    abs(np.cos(angle)) * dimensions[0]
                    + abs(np.sin(angle)) * dimensions[1]
                ) / 2
            else:
                angle = yaw + np.pi / 2
                direction = np.array([np.cos(angle), np.sin(angle)])
                z = (
                    max(
                        terrain_height(layout, xy + v * direction)
                        for v in np.linspace(-6, 6, 25)
                    )
                    + height / 2
                )
                half_x = 6 * abs(np.cos(angle)) + height / 2
            body.set("pos", f"{xy[0]} {xy[1]} {z}")
            body.set("quat", f"{np.cos(angle / 2)} 0 0 {np.sin(angle / 2)}")
            info["base_terrain_z_mm"] = ground
            info["far_side_x_mm"] = float(xy[0] + half_x)
        (folder / "layout.json").write_text(json.dumps(layout, indent=2))
        ET.indent(root)
        ET.ElementTree(root).write(folder / "environment.xml", encoding="unicode")
    print("Placed encounters at", xy.tolist(), "approach yaw", yaw, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--controller", choices=encounters.CONTROLLERS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    encounters.prepare(args.source.resolve(), args.output.resolve())
    align(args.output.resolve(), args.trace.resolve())
    encounters.CONTROLLERS = (args.controller,)
    for case in encounters.CASES:
        encounters.run_case(args.output.resolve() / case, 4.0)
