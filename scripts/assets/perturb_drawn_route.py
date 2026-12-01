"""Generate seeded forest route variations within a corridor around a drawn path."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
import shapely

from scripts.assets.procedural_scenes import heights_at


def generate(layout, object_map, route, output):
    drawn = np.array([route["start_xy_mm"], *route["waypoints_mm"]])
    support, *raised = [
        shapely.Polygon(surface["polygon_xy_mm"]) for surface in object_map["surfaces"]
    ]
    obstacles = raised + [
        shapely.Polygon(item["footprint_xy_mm"]).buffer(0)
        for item in object_map["objects"]
    ]
    walkable = support.buffer(-12).difference(shapely.union_all(obstacles).buffer(12))
    original = shapely.LineString(drawn)
    a, b, c, d = support.bounds
    x, y = np.meshgrid(np.arange(a + 2.5, c, 5), np.arange(b + 2.5, d, 5))
    xy = np.column_stack((x.ravel(), y.ravel()))
    heights = np.asarray(layout["heightfield_mm"])
    extent = np.asarray(layout["active_area_mm"])
    h0 = heights_at(heights, extent, xy)
    local_relief = np.zeros(len(xy))
    for offset in ((2.5, 0), (-2.5, 0), (0, 2.5), (0, -2.5)):
        dz = np.abs(heights_at(heights, extent, xy + offset) - h0)
        local_relief = np.maximum(local_relief, dz)
    deviation = shapely.distance(shapely.points(xy), original)
    valid = shapely.contains_xy(walkable, *xy.T) & (deviation <= 140)
    nodes = np.arange(len(xy)).reshape(x.shape)
    edges = []
    for left, right in (
        (nodes[:, :-1], nodes[:, 1:]),
        (nodes[:-1, :], nodes[1:, :]),
        (nodes[:-1, :-1], nodes[1:, 1:]),
        (nodes[:-1, 1:], nodes[1:, :-1]),
    ):
        mask = valid[left] & valid[right]
        edges.append(np.stack((left[mask], right[mask])))
    u, v = np.concatenate(edges, axis=1)
    clear = shapely.covers(walkable, shapely.linestrings(xy[np.stack((u, v), axis=1)]))
    u, v = u[clear], v[clear]
    length = np.linalg.norm(xy[u] - xy[v], axis=1)
    grade = np.abs(h0[u] - h0[v]) / length
    rough = np.maximum(local_relief[u], local_relief[v]) / 2.5

    endpoints = []
    for point in drawn[[0, -1]]:
        order = np.argsort(np.linalg.norm(xy - point, axis=1))
        near = order[valid[order]][:20]
        endpoints.append(
            next(i for i in near if walkable.covers(shapely.LineString([point, xy[i]])))
        )
    start, finish = endpoints

    output.mkdir(parents=True, exist_ok=False)
    for seed, slope_weight in enumerate((32, 58, 85), 1):
        noise = gaussian_filter(
            np.random.default_rng(seed).standard_normal(x.shape), 3
        ).ravel()
        noise /= noise.std()
        midpoint_deviation = (deviation[u] + deviation[v]) / 2
        weights = (
            length
            * (
                1
                + 0.006 * midpoint_deviation**1.5
                + slope_weight * (grade**2 + rough**2)
            )
            * np.exp(0.13 * (noise[u] + noise[v]) / 2)
        )
        graph = coo_matrix((weights, (u, v)), shape=(len(xy), len(xy))).tocsr()
        costs, prev = dijkstra(
            graph, directed=False, indices=start, return_predecessors=True
        )
        if not np.isfinite(costs[finish]):
            raise ValueError("No connected path between the drawn endpoints")
        path = [finish]
        while path[-1] != start:
            path.append(prev[path[-1]])
        grid_path = xy[path[::-1]]
        grid_line = shapely.LineString([drawn[0], *grid_path, drawn[-1]])
        points = np.array(grid_line.simplify(3).coords)
        if not walkable.covers(shapely.LineString(points)):
            points = np.asarray(grid_line.simplify(0).coords)
        geometry = shapely.LineString(points)
        (output / f"variant-{seed}-route.json").write_text(
            json.dumps(
                dict(
                    scene=route["scene"],
                    start_xy_mm=drawn[0].tolist(),
                    waypoints_mm=points[1:].tolist(),
                    perturbation_seed=seed,
                    sampled_max_offset_mm=float(
                        shapely.distance(shapely.points(grid_path), original).max()
                    ),
                    length_mm=geometry.length,
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("layout", "object_map", "route", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    generate(
        *(
            json.loads(path.read_text())
            for path in (args.layout, args.object_map, args.route)
        ),
        args.output,
    )
