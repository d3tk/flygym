"""Plan and record the first benchmark trajectory for a seeded procedural scene."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import shapely
from shapely.geometry import MultiPoint, Polygon

from scripts.assets.check_physics_scene_fly import rollout
from scripts.assets.merge_procedural_physics import build
from scripts.assets.procedural_scenes import heights_at
from scripts.assets.tour_orchard import steering


def run(
    source,
    library,
    output,
    duration,
    route_seed=0,
    drawn_route=None,
    until_finish=False,
):
    if until_finish and drawn_route is None:
        raise ValueError("--until-finish requires --route")
    output.mkdir(parents=True, exist_ok=False)
    layout = json.loads((source / "layout.json").read_text())
    scene = output / "scene"
    surface_id = layout["spawn_locations"][0]["support"]
    preferred = np.asarray(layout["spawn_locations"][0]["xyz_mm"][:2])
    supported = [item for item in layout["objects"] if item["support"] == surface_id]
    pool = [item for item in supported if item["resource"]] or supported
    centers = np.asarray([item["xy_mm"] for item in pool])
    to_spawn = np.linalg.norm(centers - preferred, axis=1)
    separation = np.linalg.norm(centers[:, None] - centers, axis=-1)
    neighborhood = np.sort(separation, axis=1)[:, :3].mean(axis=1)
    focus = centers[np.argmin(neighborhood + 0.25 * to_spawn)]
    build(
        source.resolve(),
        library.resolve(),
        scene.resolve(),
        ["polyhaven_apple"],
        layout["seed"],
        placement_focus=focus,
    )
    model = mujoco.MjModel.from_xml_path(str(scene / "scene.xml"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ground = model.geom("ground_plane").id
    down = np.array([0.0, 0.0, -1.0])
    apple_parts = []
    for i in range(model.ngeom):
        geom = model.geom(i)
        if geom.name.startswith("physics_00") and "_collision" in geom.name:
            mesh = model.mesh(geom.dataid.item())
            start = mesh.vertadr.item()
            vertices = model.mesh_vert[start : start + mesh.vertnum.item()]
            apple_parts.append(
                vertices @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i]
            )
    vertices = np.concatenate(apple_parts)
    apple = dict(
        id="physics_00",
        asset="polyhaven_apple",
        resource=True,
        xy_mm=vertices[:, :2].mean(axis=0).tolist(),
        footprint_xy_mm=list(MultiPoint(vertices[:, :2]).convex_hull.exterior.coords),
        collision_footprints_xy_mm=[
            list(MultiPoint(part[:, :2]).convex_hull.exterior.coords)
            for part in apple_parts
        ],
        bounds_xyz_mm=[vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()],
    )
    objects = layout["objects"] + [apple]
    polygons = [Polygon(item["footprint_xy_mm"]).buffer(0) for item in objects]
    support = Polygon(layout["support_surfaces"][0]["polygon_xy_mm"])
    blocked = polygons + [
        Polygon(surface["polygon_xy_mm"]) for surface in layout["support_surfaces"][1:]
    ]
    walkable = support.buffer(-12).difference(shapely.union_all(blocked).buffer(12))
    x0, y0, x1, y1 = support.bounds
    terrain = layout.get("heightfield_mm")
    if terrain is not None:
        heights = np.asarray(terrain)
        extent = np.asarray(layout["active_area_mm"])
        offsets = np.array([[0, 0], [-2.5, 0], [2.5, 0], [0, -2.5], [0, 2.5]])

        def level(points):
            samples = heights_at(heights, extent, points[..., None, :] + offsets)
            return np.ptp(samples, axis=-1) <= 1.75

    else:

        def level(points):
            return np.ones(points.shape[:-1], dtype=bool)

    region_size = 75
    geometry_flags = []
    if drawn_route is not None:
        definition = json.loads(drawn_route.read_text())
        if definition.get("scene") not in (None, source.name):
            raise ValueError(
                f"This route belongs to {definition['scene']}, not {source.name}"
            )
        origin = np.asarray(definition.get("start_xy_mm"), dtype=float)
        goals = np.asarray(definition.get("waypoints_mm"), dtype=float)
        if (
            origin.shape != (2,)
            or goals.ndim != 2
            or goals.shape[1] != 2
            or not len(goals)
            or not np.isfinite(origin).all()
            or not np.isfinite(goals).all()
        ):
            raise ValueError("Draw a start and at least one finite x-y waypoint")
        waypoints = np.vstack([origin, goals])
        for i, (start, finish) in enumerate(
            zip(waypoints[:-1], waypoints[1:], strict=True), 1
        ):
            if np.array_equal(start, finish):
                raise ValueError(f"Segment {i} has duplicate endpoints")
            segment = shapely.LineString([start, finish])
            issue = None
            if not support.covers(segment):
                issue = "outside the support surface"
            elif not walkable.covers(segment):
                issue = "obstacle or edge clearance"
            else:
                count = 1 + int(np.ceil(segment.length / 2.5))
                if not level(np.linspace(start, finish, count)).all():
                    issue = "steep terrain"
            if issue:
                if not until_finish:
                    raise ValueError(f"Segment {i} crosses {issue}")
                geometry_flags.append({"segment": i, "issue": issue})
        if not support.covers(shapely.Point(origin)):
            raise ValueError("Start lies outside the support surface")
        selected = []
        targets = []
    else:
        x, y = np.meshgrid(np.arange(x0 + 2.5, x1, 5), np.arange(y0 + 2.5, y1, 5))
        xy = np.column_stack((x.ravel(), y.ravel()))
        free = shapely.contains_xy(walkable, *xy.T)
        free &= level(xy)
        edges = []
        indices = np.arange(len(xy)).reshape(x.shape)
        for a, b in ((indices[:, :-1], indices[:, 1:]), (indices[:-1], indices[1:])):
            a, b = a.ravel(), b.ravel()
            mask = free[a] & free[b]
            a, b = a[mask], b[mask]
            valid = shapely.covers(
                walkable, shapely.linestrings(xy[np.stack([a, b], axis=1)])
            ) & level((xy[a] + xy[b]) / 2)
            edges.append(np.stack([a[valid], b[valid]]))
        a, b = np.concatenate(edges, axis=1)
        graph = coo_matrix(
            (np.full(len(a), 5.0), (a, b)), shape=(len(xy), len(xy))
        ).tocsr()
        # Start in open terrain near the encounter cluster.
        preferred = (focus + apple["xy_mm"]) / 2
        if route_seed:
            preferred += np.random.default_rng(route_seed).uniform(-70, 70, 2)
        obstacle_distance = shapely.distance(
            shapely.points(xy), shapely.union_all(blocked)
        )
        permitted_spawn = free & (obstacle_distance >= 45)
        if not permitted_spawn.any():
            raise ValueError("The support has no open, reachable start cell")
        origin_index = np.argmin(
            np.where(
                permitted_spawn,
                np.linalg.norm(xy - preferred, axis=1),
                np.inf,
            )
        )
        origin = xy[origin_index]
        open_region = (obstacle_distance >= 45) & (
            np.linalg.norm(xy - origin, axis=1) >= 65
        )
        points = shapely.points(xy)
        encounters = [shapely.distance(points, polygon) for polygon in polygons]
        candidates = [
            (index, (dist >= 14) & (dist <= 19))
            for index, dist in enumerate(encounters)
        ]
        selected = []
        route = [int(origin_index)]
        targets = []

        def connect(mask, label, limit=np.inf):
            distance, predecessors = dijkstra(
                graph, directed=False, indices=route[-1], return_predecessors=True
            )
            target = int(np.argmin(np.where(mask, distance, np.inf)))
            if (
                not mask[target]
                or not np.isfinite(distance[target])
                or distance[target] > limit
            ):
                return False
            segment = [target]
            while segment[-1] != route[-1]:
                segment.append(int(predecessors[segment[-1]]))
            nodes = segment[::-1]
            cursor = 0
            while cursor < len(nodes) - 1:
                end = min(cursor + 22, len(nodes) - 1)
                while end > cursor + 1:
                    pair = xy[[nodes[cursor], nodes[end]]]
                    count = 1 + int(np.ceil(np.linalg.norm(pair[1] - pair[0]) / 2.5))
                    if (
                        walkable.covers(shapely.LineString(pair))
                        and level(np.linspace(*pair, count)).all()
                    ):
                        break
                    end -= 1
                route.append(nodes[end])
                cursor = end
            targets.append(dict(region=label, xy_mm=xy[target].tolist()))
            return True

        open_waypoint = None
        if connect(open_region, "open ground", 145):
            open_waypoint = route[-1]
        first = None
        if connect(candidates[-1][1], apple["id"]):
            selected.append(len(objects) - 1)
            first = xy[route[-1]] - apple["xy_mm"]
        for _ in range(3 - len(selected)):
            ranked = sorted(
                (i for i, _ in candidates if i not in selected),
                key=lambda i: (not objects[i]["resource"], encounters[i][route[-1]]),
            )
            for i in ranked:
                if connect(candidates[i][1], objects[i]["id"], 420):
                    selected.append(i)
                    break
        if first is not None:
            other_side = (xy - apple["xy_mm"]) @ first < 0
            connect(candidates[-1][1] & other_side, "opposite apple approach")
        grid_regions = np.floor(xy / region_size)
        region_interiors = (
            np.linalg.norm(xy - (grid_regions + 0.5) * region_size, axis=1) <= 25
        )
        while len(visited := np.unique(grid_regions[route], axis=0)) < 5:
            new_region = (
                (grid_regions[:, None] != visited[None, :]).any(axis=2).all(axis=1)
            )
            if not connect(
                new_region & region_interiors & (obstacle_distance >= 45),
                "additional open region",
                250,
            ):
                break
        if open_waypoint is not None:
            revisit = np.linalg.norm(xy - xy[open_waypoint], axis=1) <= 20
            if not revisit[route[-1]]:
                connect(revisit, "revisit open ground")
        fresh_ground = np.linalg.norm(xy - xy[route[-1]], axis=1) >= 50
        unused = ~np.isin(np.arange(len(xy)), route)
        connect(open_region & fresh_ground & unused, "finish in open ground", 175)
        waypoints = xy[route]
        if len(waypoints) < 2:
            raise ValueError("No reachable route from the planned start")
    (output / "object_map.json").write_text(
        json.dumps(
            dict(
                objects=objects,
                scene=source.name,
                route_seed=route_seed,
                surfaces=layout["support_surfaces"],
                spawn_xy_mm=origin.tolist(),
                finish_xy_mm=waypoints[-1].tolist(),
                waypoints_mm=waypoints[1:].tolist(),
                encounter_regions=targets,
                path_length_mm=float(
                    np.linalg.norm(np.diff(waypoints, axis=0), axis=1).sum()
                ),
            ),
            indent=2,
        )
        + "\n"
    )

    def draw(name, actual=None):
        fig, ax = plt.subplots(figsize=(9, 8))
        for i, surface in enumerate(layout["support_surfaces"]):
            ax.fill(
                *np.asarray(surface["polygon_xy_mm"]).T,
                color="#c2ae8e" if i else "#ded5bf",
            )

        for i, (item, polygon) in enumerate(zip(objects, polygons, strict=True)):
            for part in shapely.get_parts(polygon):
                ax.fill(
                    *part.exterior.xy,
                    color="#9b512d" if item["resource"] else "#586748",
                )
            if i in selected:
                ax.plot(*polygon.buffer(25).exterior.xy, color="#ad8953", lw=0.7)
        ax.plot(*waypoints.T, ".-", color="#214f96", label="Planned")
        ax.scatter(*origin, marker="*", s=110, color="#182436", label="Start")
        ax.scatter(*waypoints[-1], marker="s", color="#214f96", label="Finish")
        if actual is not None:
            ax.plot(*actual.T, color="#c32362", linewidth=1.2, label="Actual")
        ax.set(
            title=source.name,
            aspect="equal",
            xlabel="X (mm)",
            ylabel="Y (mm)",
            xlim=(x0, x1),
            ylim=(y0, y1),
        )
        ax.legend()
        fig.savefig(output / name, dpi=145, bbox_inches="tight")
        plt.close(fig)

    draw("scene_map.png")
    spawn = np.array([*origin, 100.0])
    if model.geom_type[ground] == mujoco.mjtGeom.mjGEOM_HFIELD:
        hit = mujoco.mj_rayHfield(model, data, ground, spawn, down)
        assert hit >= 0
        spawn[2] -= hit
    else:
        spawn[2] = data.geom_xpos[ground, 2]
    spawn[2] += 0.7
    waypoint = 1
    reached = set()
    arrival_s = None
    first_step_s = None
    samples, poses, cameras = [], [], []
    controls = None
    camera_names = []
    tilt_run = 0
    worst_tilt_run = 0
    stop = np.zeros(2)
    controls_recorded = 0
    stop_reason = "time_limit"
    progress_waypoint = 0
    best_distance = np.inf
    last_progress_s = 0.0

    def guide(data):
        nonlocal waypoint, arrival_s, first_step_s
        if first_step_s is None:
            first_step_s = data.time
        thorax = data.body("walker/c_thorax")
        if waypoint == len(waypoints):
            return stop
        if np.linalg.norm(thorax.xpos[:2] - waypoints[waypoint]) < 5:
            reached.add(waypoint)
            waypoint += 1
            if waypoint == len(waypoints):
                arrival_s = float(data.time - first_step_s)
                return stop
        yaw = np.arctan2(thorax.xmat[3], thorax.xmat[0])
        return steering(thorax.xpos[:2], yaw, waypoints[waypoint])

    def observe(step, sim):
        nonlocal tilt_run, worst_tilt_run, controls, controls_recorded, stop_reason
        nonlocal progress_waypoint, best_distance, last_progress_s
        data = sim.mj_data
        thorax = data.body("walker/c_thorax")
        tilt_run = tilt_run + 1 if thorax.xmat[8] < np.cos(0.8) else 0
        worst_tilt_run = max(tilt_run, worst_tilt_run)
        if step == 0:
            model = sim.mj_model
            controls = np.empty((round(duration / sim.timestep), model.nu))
            camera_names.extend(model.camera(i).name for i in range(model.ncam))
        else:
            controls[step - 1] = data.ctrl
            controls_recorded = step
        t = step * sim.timestep
        if step % round(0.01 / sim.timestep) == 0:
            mujoco.mj_kinematics(sim.mj_model, data)
            mujoco.mj_camlight(sim.mj_model, data)
            samples.append([step * sim.timestep, *thorax.xpos])
            poses.append(data.qpos.copy())
            cameras.append(np.column_stack((data.cam_xpos, data.cam_xmat)))
            if until_finish:
                if arrival_s is not None:
                    stop_reason = "finished"
                    return True
                if not support.covers(shapely.Point(thorax.xpos[:2])):
                    stop_reason = "left_support"
                    return True
                distance = np.linalg.norm(thorax.xpos[:2] - waypoints[waypoint])
                if waypoint != progress_waypoint or distance < best_distance - 3:
                    progress_waypoint, best_distance, last_progress_s = (
                        waypoint,
                        distance,
                        t,
                    )
                if t - last_progress_s >= 10:
                    stop_reason = "no_waypoint_progress"
                    return True
        if step and step % round(10 / sim.timestep) == 0:
            print(
                f"{step * sim.timestep:.0f} s: {len(reached)}/{len(waypoints) - 1} waypoints",
                flush=True,
            )
        if tilt_run * sim.timestep >= 1:
            stop_reason = "fell"
            raise ValueError("Body tilt exceeded 0.8 rad for one second")

    error = None
    try:
        report = rollout(
            scene,
            duration,
            start_world_mm=spawn,
            steering_callback=guide,
            step_callback=observe,
        )
    except ValueError as exc:
        error = str(exc)
        report = {}
    actual = np.asarray(samples).reshape(-1, 4)
    draw("trajectory_validation.png", actual[:, 1:3])
    np.savetxt(
        output / "trajectory.csv",
        actual,
        delimiter=",",
        header="time_s,x_mm,y_mm,z_mm",
        comments="",
    )
    traveled = actual[:, 1:3]
    positions = shapely.points(traveled)
    visits = []
    for item, polygon in zip(objects, polygons, strict=True):
        close = shapely.distance(positions, polygon) <= 25
        if close.sum() < 25:
            continue
        offsets = traveled[close] - item["xy_mm"]
        unit = offsets / np.maximum(
            np.linalg.norm(offsets, axis=1, keepdims=True), 1e-9
        )
        angles = np.arctan2(unit[:, 1], unit[:, 0])
        span = (
            2 * np.pi
            - np.diff(np.r_[np.sort(angles), np.min(angles) + 2 * np.pi]).max()
        )
        visits.append(
            dict(
                object=item["id"],
                seconds=0.01 * close.sum(),
                approach_span_deg=float(np.degrees(span)),
            )
        )
    en_route = traveled if arrival_s is None else traveled[actual[:, 0] <= arrival_s]
    if len(en_route) >= 501:
        windows = np.lib.stride_tricks.sliding_window_view(en_route, 501, axis=0)
        stationary = np.linalg.norm(np.ptp(windows, axis=-1), axis=1) < 5
    else:
        stationary = np.empty(0, dtype=bool)
    regions = len(np.unique(np.floor(traveled / region_size), axis=0))
    final_time = float(actual[-1, 0]) if len(actual) else 0
    checks = dict(
        waypoints=len(reached) / (len(waypoints) - 1) >= 0.8,
        regions=regions >= 4,
        encounters=len(visits) >= 3,
        angles=any(visit["approach_span_deg"] >= 60 for visit in visits),
        movement=not stationary.any(),
        completed=(stop_reason == "finished") if until_finish else final_time >= 90,
        falls=not error and worst_tilt_run <= 2500,
    )
    passed = all(checks.values())
    if until_finish:
        passed = checks["completed"] and checks["movement"] and checks["falls"]
    report.update(
        passed=passed,
        source_layout_sha256=hashlib.sha256(
            (source / "layout.json").read_bytes()
        ).hexdigest(),
        scene_sha256=hashlib.sha256((scene / "scene.xml").read_bytes()).hexdigest(),
        region_grid_mm=region_size,
        encounter_distance_mm=25,
        min_encounter_s=0.25,
        min_approach_span_deg=60,
        stuck_window_s=5,
        stuck_min_displacement_mm=5,
        checks=checks,
        error=error,
        end_s=final_time,
        arrival_s=arrival_s,
        stop_reason=stop_reason if until_finish else None,
        planned_geometry_flags=geometry_flags,
        actual_path_length_mm=float(
            np.linalg.norm(np.diff(traveled, axis=0), axis=1).sum()
        ),
        last_xy_mm=traveled[-1].tolist() if len(traveled) else None,
        distinct_regions=regions,
        encounters=visits,
        waypoints_reached=sorted(reached),
        planned_waypoints=len(waypoints) - 1,
        stationary_windows=int(stationary.sum()),
        worst_tilt_steps=worst_tilt_run,
    )
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    if passed:
        np.savez_compressed(
            output / "replay.npz",
            time_s=actual[:, 0],
            qpos=poses,
            camera_pose=cameras,
            camera_names=camera_names,
            controls=controls[:controls_recorded],
            spawn_mm=spawn,
        )
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--duration", type=float, default=90)
    parser.add_argument("--route-seed", type=int, default=0)
    parser.add_argument("--route", type=Path, help="JSON exported by the route editor")
    parser.add_argument(
        "--until-finish",
        action="store_true",
        help="Stop on finish, stall, fall, or duration limit",
    )
    args = parser.parse_args()
    try:
        passed = run(
            args.source,
            args.library,
            args.output,
            args.duration,
            args.route_seed,
            args.route,
            args.until_finish,
        )
    except (ValueError, OSError) as error:
        report = args.output / "validation.json"
        if (
            args.output.is_dir()
            and not report.exists()
            and not isinstance(error, FileExistsError)
        ):
            report.write_text(
                json.dumps({"passed": False, "error": str(error)}, indent=2) + "\n"
            )
        raise
    raise SystemExit(not passed)
