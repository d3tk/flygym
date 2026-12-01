"""Check fidelity selection and shared-resource crowd construction without a GPU."""

import importlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


@pytest.mark.parametrize("copies", [1, 100])
def test_mesh_and_texture_choices_are_independent_and_shared(
    tmp_path, monkeypatch, copies
):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    benchmark = importlib.import_module("scripts.assets.benchmark_fidelity")
    asset_spec = importlib.import_module("scripts.assets.asset_spec")
    spec = {
        "name": "apple",
        "kind": "reference",
        "width_mm": 100,
        "mass_kg": 0.18,
        "friction": [0.8, 0.005, 0.0001],
        "maps": {"rgb": "rgb", "normal": "normal", "roughness": "roughness"},
        "license": "CC0-1.0",
        "source_url": "https://example.org/apple",
        "physics_basis": "test",
        "texture_basis": "test",
    }
    (tmp_path / "manifest.json").write_text(json.dumps(spec))
    obj = "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nvt 0 0\nvt 1 0\nvt 0 1\nvt 1 1\nf 1/1 3/3 2/2\nf 1/1 2/2 4/4\nf 1/1 4/4 3/3\nf 2/2 3/3 4/4\n"
    for i, lod in enumerate(["high", "medium", "low"]):
        folder = tmp_path / lod
        folder.mkdir()
        mesh = (
            obj.replace("v 1 0 0", f"v {i + 1} 0 0")
            .replace("v 0 1 0", f"v 0 {i + 1} 0")
            .replace("v 0 0 1", f"v 0 0 {i + 1}")
        )
        (folder / "visual.obj").write_text(mesh)
        for role in spec["maps"]:
            Image.new("RGB", (4, 4), (10 * (i + 1),) * 3).save(folder / f"{role}.png")
        (tmp_path / f"{lod}.xml").write_text(
            asset_spec.asset_xml(
                spec, lod, [100, 100, 100], {r: f"{lod}/{r}.png" for r in spec["maps"]}
            )
        )
    model = benchmark.make_model(tmp_path, "high", "low", copies)
    assert model.nmesh == 1 and model.ntex == 3
    assert model.ngeom == 2 * copies + 1
    np.testing.assert_array_equal(np.unique(model.tex_data), [30])
    assert model.mesh_facenum[0] == 4
    assert (
        np.ptp(model.mesh_vert, axis=0).max() < 2
    )  # High mesh, not the larger low fixture.
    spec["dimensions_mm"] = [100, 100, 100]
    spec["lods"] = {k: {} for k in ["high", "medium", "low"]}
    (tmp_path / "manifest.json").write_text(json.dumps(spec))
    preset_builder = importlib.import_module("scripts.assets.make_fidelity_presets")
    output = tmp_path.parent / f"presets-{copies}"
    presets = preset_builder.build(tmp_path, output)
    assert len(presets) == 9
    import xml.etree.ElementTree as ET

    fragment = ET.fromstring((output / "mesh-high_maps-low.xml").read_text())
    assert fragment.find("./asset/mesh").get("file") == "high/visual.obj"
    assert {t.get("file") for t in fragment.findall("./asset/texture")} == {
        f"low/{r}.png" for r in spec["maps"]
    }
    with pytest.raises(ValueError):
        preset_builder.build(tmp_path, tmp_path / "nested")
    with pytest.raises(FileExistsError):
        preset_builder.build(tmp_path, output)
    with pytest.raises(ValueError):
        benchmark.make_model(tmp_path, "high", "low", 2)
