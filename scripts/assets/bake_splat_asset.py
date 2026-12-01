"""Bake an RGB atlas from a colored TSDF mesh for the FlyGym asset importer."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image


def bake(source, output):
    surface = o3d.io.read_triangle_mesh(str(source))
    if surface.is_empty() or not surface.has_vertex_colors():
        raise ValueError("Expected a colored triangle surface from TSDF fusion")
    surface.remove_duplicated_vertices()
    surface.remove_duplicated_triangles()
    surface.remove_degenerate_triangles()
    surface.remove_non_manifold_edges()
    surface.remove_unreferenced_vertices()
    if len(surface.triangles) > 20_000:
        surface = surface.simplify_quadric_decimation(20_000)
    mesh = o3d.t.geometry.TriangleMesh.from_legacy(surface)
    mesh.compute_uvatlas(size=1024, gutter=3)
    baked = mesh.bake_vertex_attr_textures(1024, {"colors"}, update_material=False)
    rgb = np.rint(np.clip(baked["colors"].numpy(), 0, 1) * 255).astype(np.uint8)
    if not np.ptp(rgb):
        raise ValueError("The baked atlas has no color variation")
    output.mkdir(parents=True, exist_ok=False)
    Image.fromarray(rgb).save(output / "rgb.png")
    triangles = mesh.triangle.indices.numpy() + 1
    uv = mesh.triangle.texture_uvs.numpy().reshape(-1, 2)
    with (output / "mesh.obj").open("w") as stream:
        for vertex in mesh.vertex.positions.numpy():
            stream.write("v {:.9f} {:.9f} {:.9f}\n".format(*vertex))
        for u, v in uv:
            stream.write(f"vt {u:.9f} {v:.9f}\n")
        for face, (a, b, c) in enumerate(triangles):
            i = 1 + 3 * face
            stream.write(f"f {a}/{i} {b}/{i + 1} {c}/{i + 2}\n")
    spec = dict(
        name="synthetic_splat_apple",
        kind="synthetic_reconstruction",
        license="CC0-1.0",
        source_url="https://huggingface.co/datasets/dxgl/multiview-datasets",
        mesh="mesh.obj",
        mesh_up_axis="Y",
        keep_largest_component=True,
        maps={"rgb": "rgb.png"},
        width_mm=100,
        mass_kg=0.18,
        friction=[0.8, 0.005, 0.0001],
        semantics=["fruit", "ground-supported"],
        physics_basis="Assumed 100 mm width, 180 g mass and nominal friction",
        texture_basis="RGB baked from the fused splat render colors",
        extraction={
            "method": "Open3D TSDF fusion of rendered Splatfacto RGB and depth"
        },
    )
    (output / "spec.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bake(args.source, args.output)
