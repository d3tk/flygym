"""Build three UV-preserving mesh/texture LODs and MJCF from a single-material mesh.

Run with Blender 4.5's bpy Python environment, not the FlyGym runtime environment.
"""

import argparse
import hashlib
import json
from pathlib import Path

import bpy

# bpy initializes Blender's native modules before bmesh can be imported.
import bmesh
import numpy as np
from PIL import Image
from mathutils import Matrix

from asset_spec import asset_xml, calibrate_vertices, validate_spec


def inspect_mesh(mesh):
    points = np.asarray([vertex.co[:] for vertex in mesh.vertices])
    if not len(points) or not np.isfinite(points).all() or not mesh.polygons:
        raise ValueError("Expected finite source vertices and faces")
    topology = bmesh.new()
    try:
        topology.from_mesh(mesh)
        remaining = set(topology.verts)
        islands = 0
        while remaining:
            islands += 1
            pending = [remaining.pop()]
            while pending:
                vertex = pending.pop()
                for edge in vertex.link_edges:
                    neighbor = edge.other_vert(vertex)
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        pending.append(neighbor)
        mesh.calc_loop_triangles()
        return {
            "bounds": [points.min(0).tolist(), points.max(0).tolist()],
            "dimensions": np.ptp(points, axis=0).tolist(),
            "vertices": len(points),
            "triangles": len(mesh.loop_triangles),
            "uv_layers": len(mesh.uv_layers),
            "islands": islands,
            "boundary_edges": sum(edge.is_boundary for edge in topology.edges),
            "non_manifold_edges": sum(not edge.is_manifold for edge in topology.edges),
            "inconsistent_winding_edges": sum(
                edge.is_manifold and not edge.is_contiguous for edge in topology.edges
            ),
            "degenerate_faces": sum(face.calc_area() == 0 for face in topology.faces),
        }
    finally:
        topology.free()


def build(spec_path, output):
    spec = json.loads(spec_path.read_text())
    validate_spec(spec)
    source = spec_path.parent
    mesh_path = (source / spec["mesh"]).resolve(strict=True)
    maps = {
        role: (source / path).resolve(strict=True)
        for role, path in spec["maps"].items()
    }
    output.mkdir(parents=True, exist_ok=False)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if mesh_path.suffix.lower() in [".gltf", ".glb"]:
        bpy.ops.import_scene.gltf(filepath=str(mesh_path))
    elif mesh_path.suffix.lower() == ".obj":
        bpy.ops.wm.obj_import(filepath=str(mesh_path), forward_axis="Y", up_axis="Z")
    else:
        raise ValueError(
            "Expected an exported textured OBJ or glTF; splat PLY is not a surface mesh"
        )
    objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if "source_object" in spec:
        objects = [obj for obj in objects if obj.name == spec["source_object"]]
    if not objects:
        raise ValueError("No mesh objects")
    for obj in objects:
        transform = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = transform
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.join()
    obj = bpy.context.object
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    imported_geometry = inspect_mesh(obj.data)
    lean = Matrix.Identity(4)
    if "lean_y_degrees" in spec:
        lean = Matrix.Rotation(np.deg2rad(spec["lean_y_degrees"]), 4, "Y")
        obj.matrix_world = lean
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if not obj.data.uv_layers:
        raise ValueError("Mesh needs UVs and a baked colour texture before import")
    if len(obj.data.materials) > 1:
        raise ValueError("Bake multiple materials to one atlas before import")
    cleanup = {"enabled": bool(spec.get("keep_largest_component", False))}
    if cleanup["enabled"]:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        original_faces = len(bm.faces)
        span = np.ptp(np.array([v.co[:] for v in bm.verts]), axis=0).max()
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=float(span * 1e-7))
        remaining = set(bm.verts)
        components = []
        while remaining:
            group = {remaining.pop()}
            queue = list(group)
            while queue:
                vertex = queue.pop()
                for edge in vertex.link_edges:
                    other = edge.other_vert(vertex)
                    if other in remaining:
                        remaining.remove(other)
                        group.add(other)
                        queue.append(other)
            faces = {face for vertex in group for face in vertex.link_faces}
            components.append((sum(face.calc_area() for face in faces), group))
        area, keep = max(components, key=lambda item: item[0])
        total = sum(item[0] for item in components)
        if total <= 0 or area / total < 0.5:
            bm.free()
            raise ValueError(
                "Reconstruction has no dominant surface component; inspect before import"
            )
        bmesh.ops.delete(
            bm, geom=[v for v in bm.verts if v not in keep], context="VERTS"
        )
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(obj.data)
        obj.data.normals_split_custom_set([(0, 0, 0)] * len(obj.data.loops))
        for face in obj.data.polygons:
            face.use_smooth = True
        bm.free()
        cleanup.update(
            components_before=len(components),
            retained_area_fraction=area / total,
            faces_before=original_faces,
            faces_after=len(obj.data.polygons),
            basis="Coincident vertices welded; largest surface-area component kept; face winding/normals recomputed; no holes filled",
        )
        assert len(obj.data.polygons) > 0
    points = np.array([v.co[:] for v in obj.data.vertices])
    if "target_longest_mm" in spec:
        raw_extents = np.ptp(points, axis=0)
        spec["width_mm"] = float(
            spec["target_longest_mm"] * raw_extents[0] / raw_extents.max()
        )
    calibrated, factor, origin = calibrate_vertices(
        points, spec["width_mm"], spec.get("mesh_up_axis", "Z")
    )
    rotation = Matrix.Identity(4)
    if spec.get("mesh_up_axis", "Z") == "Y":
        rotation = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0))).to_4x4()
    # Apply through Blender so imported custom normals rotate with the vertices.
    normalization = (
        Matrix.Scale(factor, 4) @ Matrix.Translation((-origin).tolist()) @ rotation
    )
    obj.matrix_world = normalization
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    np.testing.assert_allclose(
        np.array([v.co[:] for v in obj.data.vertices]), calibrated, atol=1e-4, rtol=0
    )
    dimensions = np.ptp(calibrated, axis=0).tolist()
    tri = obj.modifiers.new("triangulate", "TRIANGULATE")
    bpy.ops.object.modifier_apply(modifier=tri.name)
    count = len(obj.data.polygons)
    lods = {}
    for name, target, size in [
        ("high", count, 2048),
        ("medium", min(2000, max(4, count // 3)), 1024),
        ("low", min(500, max(4, count // 10)), 512),
    ]:
        folder = output / name
        folder.mkdir()
        clone = obj.copy()
        clone.data = obj.data.copy()
        bpy.context.collection.objects.link(clone)
        bpy.ops.object.select_all(action="DESELECT")
        clone.select_set(True)
        bpy.context.view_layer.objects.active = clone
        if target < count:
            mod = clone.modifiers.new("lod", "DECIMATE")
            mod.ratio = target / count
            bpy.ops.object.modifier_apply(modifier=mod.name)
        bpy.ops.wm.obj_export(
            filepath=str(folder / "visual.obj"),
            export_selected_objects=True,
            export_materials=False,
            forward_axis="Y",
            up_axis="Z",
            export_triangulated_mesh=True,
        )
        texture_paths = {}
        texture_sizes = {}
        # shortcut: reuse the source normal atlas; rebake per LOD when normal-map error matters.
        for role, path in maps.items():
            image = Image.open(path).convert("RGB")
            image.thumbnail((size, size), Image.Resampling.LANCZOS)
            if role == "normal":
                values = np.asarray(image).astype(float) / 127.5 - 1
                values /= np.maximum(
                    np.linalg.norm(values, axis=-1, keepdims=True), 1e-8
                )
                image = Image.fromarray(
                    np.clip((values + 1) * 127.5, 0, 255).astype(np.uint8)
                )
            image.save(folder / f"{role}.png")
            texture_sizes[role] = list(image.size)
            texture_paths[role] = f"{name}/{role}.png"
        fragment = asset_xml(spec, name, dimensions, texture_paths)
        (output / f"{name}.xml").write_text(fragment)
        lods[name] = {
            "triangles": len(clone.data.polygons),
            "dimensions_mm": np.ptp(
                np.array([v.co[:] for v in clone.data.vertices]), axis=0
            ).tolist(),
            "texture_max_px": size,
            "texture_sizes_px": texture_sizes,
            "fragment": f"{name}.xml",
            "visual_mesh": f"{name}/visual.obj",
        }
        bpy.data.objects.remove(clone, do_unlink=True)
    manifest = {
        **spec,
        "schema_version": 1,
        "cleanup": cleanup,
        "units": {"length": "mm", "mass": "kg", "time": "s"},
        "dimensions_mm": dimensions,
        "source_to_mm_scale": float(factor),
        "source_origin": origin.tolist(),
        "imported_geometry": imported_geometry,
        "imported_frame_to_mm_matrix": [list(row) for row in normalization @ lean],
        "imported_frame": "World-space mesh after Blender import and before asset normalization",
        "lods": lods,
        "blender": bpy.app.version_string,
        "collision": {
            "type": "ellipsoid",
            "radii_mm": (np.array(dimensions) / 2).tolist(),
            "basis": "Bounding-box approximation including stem; not surface-accurate",
        },
        "material_limit": "One UV atlas, RGB + optional OpenGL normal and roughness; metallic=0",
        "input_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [spec_path, mesh_path, *maps.values()]
        },
        "output_sha256": {
            str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in output.rglob("*")
            if p.is_file()
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"dimensions_mm": dimensions, "lods": lods}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    build(args.spec.resolve(), args.output.resolve())
