"""Extract a colored apple mesh by fusing Splatfacto depth from training cameras."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d
import torch
from nerfstudio.utils.eval_utils import eval_setup
import trimesh


def export(config, output):
    _, pipeline, checkpoint, _ = eval_setup(config, test_mode="test")
    cameras = pipeline.datamanager.train_dataset.cameras
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=0.0025,
        sdf_trunc=0.0125,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    low, high = np.array([-0.3, -0.1, -0.3]), np.array([0.3, 0.5, 0.3])
    start = perf_counter()
    views = 0
    with torch.inference_mode():
        for i in range(len(cameras)):
            camera = cameras[i : i + 1]
            result = pipeline.model.get_outputs_for_camera(camera.to(pipeline.device))
            depth = result["depth"].squeeze().cpu().numpy().copy()
            alpha = result["accumulation"].squeeze().cpu().numpy()
            rgb = np.rint(result["rgb"].clamp(0, 1).cpu().numpy() * 255).astype(
                np.uint8
            )
            fx, fy, cx, cy = (
                getattr(camera, key).item() for key in ("fx", "fy", "cx", "cy")
            )
            h, w = depth.shape
            yy, xx = np.indices((h, w))
            c2w = np.eye(4)
            c2w[:3] = camera.camera_to_worlds[0].numpy()
            c2w[:3, 1:3] *= -1
            unprojected = np.stack(
                ((xx + 0.5 - cx) / fx, (yy + 0.5 - cy) / fy, np.ones_like(depth)),
                axis=-1,
            )
            xyz = (unprojected * depth[..., None]) @ c2w[:3, :3].T + c2w[:3, 3]
            valid = (
                (alpha >= 0.8)
                & np.isfinite(depth)
                & (depth > 0)
                & ((xyz >= low) & (xyz <= high)).all(axis=-1)
            )
            if not valid.any():
                continue
            depth[~valid] = 0
            intrinsic = o3d.camera.PinholeCameraIntrinsic(
                w, h, fx, fy, cx - 0.5, cy - 0.5
            )
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.ascontiguousarray(rgb)),
                o3d.geometry.Image(np.ascontiguousarray(depth, dtype=np.float32)),
                depth_scale=1.0,
                depth_trunc=5.0,
                convert_rgb_to_intensity=False,
            )
            volume.integrate(rgbd, intrinsic, np.linalg.inv(c2w))
            views += 1
    mesh = volume.extract_triangle_mesh()
    if mesh.is_empty():
        raise ValueError("Splat depth did not yield a surface inside the apple volume")
    mesh.compute_vertex_normals()
    output.mkdir(parents=True, exist_ok=False)
    path = output / "mesh.ply"
    if not o3d.io.write_triangle_mesh(str(path), mesh):
        raise RuntimeError("Could not write fused mesh")
    geometry = trimesh.load_mesh(path, process=False)
    counts = np.bincount(geometry.edges_unique_inverse)
    metrics = dict(
        checkpoint=str(checkpoint),
        integrated_views=views,
        extraction_s=perf_counter() - start,
        voxel_length=0.0025,
        sdf_truncation=0.0125,
        min_alpha=0.8,
        vertices=len(geometry.vertices),
        faces=len(geometry.faces),
        boundary_edges=int((counts == 1).sum()),
        nonmanifold_edges=int((counts > 2).sum()),
        watertight=geometry.is_watertight,
        bounds=geometry.bounds.tolist(),
        mesh_bytes=path.stat().st_size,
    )
    (output / "mesh-metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.config, args.output)
