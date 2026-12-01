"""Import a source specification and build a physics-ready asset in one command."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import tempfile
from urllib.parse import unquote

from scripts.assets import build_physics_asset


def source_files(spec_path):
    spec = json.loads(spec_path.read_text())
    root = spec_path.parent
    paths = {Path(spec["mesh"]), *(Path(name) for name in spec["maps"].values())}
    mesh = root / spec["mesh"]
    if mesh.suffix == ".gltf":
        document = json.loads(mesh.read_text())
        paths.update(
            Path(spec["mesh"]).parent / unquote(item["uri"])
            for key in ("buffers", "images")
            for item in document.get(key, [])
            if "uri" in item and not item["uri"].startswith("data:")
        )
    for path in paths:
        if not (root / path).resolve().is_relative_to(root):
            raise ValueError(f"Source resource outside source directory: {path}")
    return {
        str(path): hashlib.sha256((root / path).read_bytes()).hexdigest()
        for path in sorted(paths)
    }


def process(spec, blender, output, config, seed):
    scripts = Path(__file__).resolve().parent
    sources = source_files(spec)
    importer = json.loads(
        subprocess.check_output(
            [
                str(blender),
                "-c",
                (
                    "import bpy,json,numpy,platform,PIL; "
                    "print(json.dumps(dict(blender=bpy.app.version_string, python=platform.python_version(), "
                    "numpy=numpy.__version__, pillow=PIL.__version__)))"
                ),
            ],
            text=True,
        )
    )
    asset_name = json.loads(spec.read_text())["name"]
    settings = json.loads(config.read_text())[asset_name]
    identity = {
        "sources": sources,
        "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "importer": importer,
        "physics_tools": build_physics_asset.tool_versions(settings),
        "runtime": [platform.system(), platform.machine(), platform.python_version()],
        "seed": seed,
        "code": {
            file: hashlib.sha256((scripts / file).read_bytes()).hexdigest()
            for file in (
                "process_physics_asset.py",
                "import_mesh.py",
                "asset_spec.py",
                "build_physics_asset.py",
            )
        },
    }
    if output.exists():
        if json.loads((output / "source-cache.json").read_text()) != identity:
            raise ValueError(
                "Source, tools or importer have changed. Use a new output directory."
            )
        cache = json.loads((output / "cache.json").read_text())
        for file, digest in cache["outputs"].items():
            path = (output / file).resolve()
            if (
                not path.is_relative_to(output)
                or hashlib.sha256(path.read_bytes()).hexdigest() != digest
            ):
                raise ValueError(f"Modified cached artifact: {file}")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        folder = Path(temporary)
        normalized = folder / "normalized"
        subprocess.run(
            [
                str(blender),
                str(scripts / "import_mesh.py"),
                str(spec),
                "--output",
                str(normalized),
            ],
            check=True,
        )
        output_stage = folder / "physics"
        build_physics_asset.build(normalized, output_stage, config, seed)
        (output_stage / "source-cache.json").write_text(
            json.dumps(identity, indent=2) + "\n"
        )
        output_stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-spec", type=Path, required=True)
    parser.add_argument("--blender-python", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=build_physics_asset.DEFAULT_CONFIG
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    process(
        args.source_spec.resolve(),
        args.blender_python.absolute(),
        args.output.resolve(),
        args.config.resolve(),
        args.seed,
    )
