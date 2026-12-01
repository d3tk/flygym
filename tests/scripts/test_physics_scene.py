"""Behavioral checks for the offline scene authoring and settling entry points."""

import json

import mujoco
import numpy as np
import pytest
import trimesh

from scripts.assets.author_physics_scene import draft
from scripts.assets.build_physics_asset import collision_parts, primitive_collider
from scripts.assets.build_physics_scene import (
    assemble,
    place,
    settle,
    terrain_heights,
    validate_scene,
)
from scripts.assets.procedural_scenes import heights_at


def scene():
    return {
        "version": 1,
        "template": "kitchen",
        "seed": 8,
        "objects": [{"asset": "polyhaven_apple", "count": 1, "mobility": "static"}],
    }


def test_draft_repairs_invalid_proposal():
    spec = scene()
    replies = iter(["{}", json.dumps(spec)])
    observed = []

    def provider(_, payload):
        observed.append(payload.get("repair"))
        return next(replies)

    result, attempts = draft("An apple on the counter", spec["seed"], provider)
    assert result == spec
    assert observed[0] is None
    assert "error" in observed[1]
    assert attempts[-1]["validation"] == "passed"


def test_draft_bounds_retries():
    with pytest.raises(ValueError, match="failed scene validation"):
        draft("Unknown template", 0, lambda *_: '{"seed":0}')


def test_seeded_placement_and_impossible_region():
    spec = validate_scene(scene())
    registry = {"polyhaven_apple": {"geometry": {"dimensions_mm": [100, 98, 88]}}}
    initial = place(spec, registry, np.random.default_rng(8))
    assert initial == place(spec, registry, np.random.default_rng(8))
    assert initial != place(spec, registry, np.random.default_rng(9))
    spec["objects"][0]["region_mm"] = [[-1, -1], [1, 1]]
    with pytest.raises(ValueError, match="No non-overlapping placement"):
        place(spec, registry, np.random.default_rng(8))


def test_invalid_scene_fields():
    spec = scene()
    spec["objects"][0]["asset"] = "../untrusted"
    with pytest.raises(ValueError, match=r"objects\[0\].asset"):
        validate_scene(spec)
    spec = scene()
    spec["objects"][0]["count"] = 100
    with pytest.raises(ValueError, match=r"objects\[0\].count"):
        validate_scene(spec)


def test_settling_reports_timeout_and_records_pose(tmp_path):
    directory = tmp_path / "polyhaven_apple"
    directory.mkdir()
    xml = (
        '<mujoco><worldbody><body name="polyhaven_apple"><freejoint/>'
        '<geom type="sphere" size="3" mass="1" pos="0 0 3"/>'
        "</body></worldbody></mujoco>"
    )
    (directory / "sphere-dynamic.xml").write_text(xml)
    spec = scene()
    registry = {
        "polyhaven_apple": {
            "geometry": {"dimensions_mm": [6, 6, 6]},
            "collision": {"selected_baseline": "sphere"},
        }
    }
    placements = place(spec, registry, np.random.default_rng(8))
    world = assemble(spec, registry, tmp_path, placements, True)
    result = settle(world, placements, 1000)
    assert 0.2 <= result["duration_s"] < 5.0
    assert placements[0]["settled_pos_mm"][2] == pytest.approx(0, abs=0.1)
    world = mujoco.MjSpec.from_string(xml)
    world.option.gravity = [0, 0, -9810]
    with pytest.raises(ValueError, match="failed to settle"):
        settle(world, placements, 1000)


def test_version_pins_match_the_selected_assets():
    spec = scene()
    spec["deformation"] = "pinned_leaf"
    spec["asset_versions"] = {"polyhaven_apple": "0" * 64}
    with pytest.raises(ValueError, match="must pin each selected asset"):
        validate_scene(spec)
    spec["asset_versions"]["pinned_leaf"] = "1" * 64
    assert validate_scene(spec) == spec


def test_patch_refinement_keeps_background_geometry():
    left = trimesh.creation.icosphere(subdivisions=2)
    right = left.copy()
    right.apply_translation([8, 0, 0])
    visual = trimesh.util.concatenate([left, right])
    settings = {
        "walkable_patches": {"left": [[0, 0, 0], [0.3, 1, 1]]},
        "patch_divisions": [20, 4, 4],
        "background_divisions": [1, 1, 1],
        "patch_thickness_mm": 0.05,
    }
    parts = collision_parts("patch-refined", visual, settings, seed=0)
    assert sum(part.bounds[1, 0] < 4 for part in parts) > 1
    assert sum(part.bounds[0, 0] > 4 for part in parts) == 1
    assert all(part.is_convex and part.volume > 0 for part in parts)


def test_rolling_ground_matches_native_mujoco_rays(tmp_path):
    spec = {**scene(), "terrain": "rolling"}
    validate_scene(spec)
    compiled = assemble(spec, {}, tmp_path, [], False)
    model = mujoco.MjSpec.from_string(compiled.to_xml()).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    samples = np.array([[0.0, 0.0], [1.2, 7.5], [-33.0, 47.0], [78.5, -131.2]])
    expected = heights_at(terrain_heights(spec), 1000, samples)
    actual = [
        50
        - mujoco.mj_ray(
            model,
            data,
            np.array([*xy, 50]),
            np.array([0.0, 0.0, -1.0]),
            None,
            True,
            -1,
            None,
        )
        for xy in samples
    ]
    np.testing.assert_allclose(actual, expected, atol=3e-5, rtol=0)


@pytest.mark.parametrize("shape", ["sphere", "ellipsoid", "box", "capsule"])
def test_primitive_surface_matches_native_bounds(shape):
    radii = np.array([1.0, 1.5, 3.0])
    geom_type, size, mesh = primitive_collider(shape, radii)
    model = mujoco.MjSpec.from_string(
        '<mujoco><worldbody><geom type="'
        + geom_type
        + '" size="'
        + " ".join(map(str, size))
        + '"/></worldbody></mujoco>'
    ).compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for axis in np.eye(3):
        hit = mujoco.mj_ray(model, data, axis * 10, -axis, None, True, -1, None)
        np.testing.assert_allclose(
            10 - hit, (mesh.bounds[1] @ axis), atol=0.006, rtol=0
        )


def test_scene_camera_preset(tmp_path):
    spec = {**scene(), "camera": "low_angle"}
    validate_scene(spec)
    camera = assemble(spec, {}, tmp_path, [], False).compile().camera("overview")
    assert camera.fovy[0] == 50
    assert camera.pos[2] == 150


def test_merge_procedural_scene_keeps_visual_terrain(tmp_path):
    from scripts.assets.merge_procedural_physics import build
    from scripts.assets.orchard_scene import terrain_visual_mesh

    source = tmp_path / "previews" / "forest"
    source.mkdir(parents=True)
    heights = np.array([[0, 0.2, 0], [0.1, 0.2, 0.3], [0.2, 0.4, 0.5]])
    terrain_visual_mesh(source / "terrain.obj", heights, [0, 0], extent_mm=(120, 100))
    (source / "scene.xml").write_text(
        '<mujoco><asset><mesh name="ground" file="terrain.obj"/></asset>'
        '<worldbody><geom name="terrain" type="mesh" mesh="ground" contype="0" conaffinity="0"/>'
        '<geom name="decoration" type="sphere" size="1" contype="0" conaffinity="0"/>'
        "</worldbody></mujoco>"
    )
    (source / "layout.json").write_text(
        json.dumps(
            {
                "visual_only": True,
                "active_area_mm": [120, 100],
                "heightfield_mm": heights.tolist(),
                "spawn_locations": [{"xyz_mm": [0, 0, 1]}],
                "objects": [],
            }
        )
    )
    library = tmp_path / "library"
    bundle = library / "polyhaven_apple"
    bundle.mkdir(parents=True)
    (bundle / "manifest.yaml").write_text(
        json.dumps(
            {
                "geometry": {"dimensions_mm": [6, 6, 6]},
                "collision": {
                    "selected_baseline": "test",
                    "walkable_validation": "passed",
                },
            }
        )
    )
    (bundle / "cache.json").write_text(json.dumps({"key": "test", "outputs": {}}))
    (bundle / "test-dynamic.xml").write_text(
        '<mujoco><worldbody><body name="polyhaven_apple"><freejoint/>'
        '<geom name="apple_collision" type="box" size="3 3 3" mass="1" pos="0 0 3"/>'
        "</body></worldbody></mujoco>"
    )
    (bundle / "test-static.xml").write_text(
        (bundle / "test-dynamic.xml").read_text().replace("<freejoint/>", "")
    )
    output = tmp_path / "merged"
    build(source, library, output, ["polyhaven_apple"], seed=3)
    model = mujoco.MjSpec.from_file(str(output / "scene.xml")).compile()
    assert model.geom("ground_plane").type[0] == mujoco.mjtGeom.mjGEOM_HFIELD
    assert not model.geom("terrain").contype[0]
    assert not model.geom("decoration").contype[0]
    report = json.loads((output / "scene-report.json").read_text())
    assert report["terrain_alignment"]["max_mm"] < 0.01


def test_procedural_rocks_share_collision_resources(tmp_path):
    import xml.etree.ElementTree as ET
    from scripts.assets.merge_procedural_physics import add_prop_colliders

    source = tmp_path / "rock.obj"
    trimesh.creation.icosphere(subdivisions=1).export(source)
    root = ET.fromstring(
        f'<mujoco><asset><mesh name="rock" file="{source}"/></asset><worldbody>'
        '<body name="R1"><geom type="mesh" mesh="rock" contype="0" conaffinity="0"/></body>'
        '<body name="R2" pos="4 0 0"><geom type="mesh" mesh="rock" contype="0" conaffinity="0"/></body>'
        "</worldbody></mujoco>"
    )
    layout = {"objects": [{"id": "R1", "asset": "rock"}, {"id": "R2", "asset": "rock"}]}
    report = add_prop_colliders(root, tmp_path, layout, ["R1", "R2"])
    assert report["R1"] == report["R2"]
    assert len(root.findall("./asset/mesh")) == report["R1"]["parts"] + 1
    assert all(
        body.find("geom").get("contype") == "0"
        for body in root.findall("./worldbody/body")
    )


def test_tall_slender_prop_starts_on_its_side():
    spec = scene()
    registry = {"polyhaven_apple": {"geometry": {"dimensions_mm": [3, 3, 80]}}}
    item = place(spec, registry, np.random.default_rng(4))[0]
    orientation = np.empty(9)
    mujoco.mju_quat2Mat(orientation, np.array(item["initial_quat_wxyz"]))
    assert abs(orientation.reshape(3, 3)[2, 2]) < 1e-10
    assert item["initial_pos_mm"][2] > 1.5
