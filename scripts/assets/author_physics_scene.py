"""Draft a reviewable scene spec, or build a saved spec locally."""

import argparse
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import yaml

from scripts.assets.build_physics_asset import DEFAULT_CONFIG

from scripts.assets.build_physics_scene import (
    ASSETS,
    LIGHTING,
    TEMPLATES,
    build,
    place,
    validate_scene,
)


def openai_provider(model, instructions, payload):
    request = Request(
        "https://api.openai.com/v1/responses",
        data=json.dumps(
            {
                "model": model,
                "instructions": instructions,
                "input": json.dumps(payload),
                "text": {"format": {"type": "json_object"}},
                "max_output_tokens": 1600,
                "store": False,
            }
        ).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urlopen(request, timeout=60) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"Scene provider returned HTTP {error.code}") from error
    except URLError as error:
        raise RuntimeError("Could not connect to the scene provider") from error
    parts = [
        part["text"]
        for item in result.get("output", [])
        if item["type"] == "message"
        for part in item["content"]
        if part["type"] == "output_text"
    ]
    if result.get("status") != "completed" or not parts:
        raise RuntimeError("Scene provider did not return a complete proposal")
    return "".join(parts)


def draft(brief, seed, provider, registry=None):
    instructions = (
        "Propose a JSON scene specification using only the supplied catalog. "
        "Required top-level fields are version (1), template, seed, and objects. "
        "Optional fields are spawn_mm (a three-coordinate array) lighting, terrain (flat or rolling), and camera (overview or low_angle). "
        "Each objects entry has asset, count, mobility (static or dynamic), and optional "
        "region_mm (two [x,y] corners with increasing coordinates). "
        "A scene has 1 to 12 instances total. If supported, deformation may be settled_leaf. "
        "Give objects wide, disjoint placement regions or omit regions for seeded placement. "
        "Return one JSON object with no narrative."
    )
    catalog = json.loads(DEFAULT_CONFIG.read_text())
    payload = {
        "brief": brief,
        "seed": seed,
        "catalog": {
            name: (
                registry[name]["geometry"]["dimensions_mm"]
                if registry is not None
                else {"target_dimension_mm": catalog[name]["target_mm"]}
            )
            for name in sorted(ASSETS)
        },
        "templates": {name: value["extent"] for name, value in TEMPLATES.items()},
        "lighting": sorted(LIGHTING),
    }
    proposals = []
    for _ in range(2):
        raw = provider(instructions, payload)
        try:
            spec = json.loads(raw)
            if not isinstance(spec, dict) or spec.get("seed") != seed:
                raise ValueError("Proposal must use the requested seed")
            validate_scene(spec)
            if registry is not None:
                place(spec, registry, np.random.default_rng(seed))
        except (ValueError, TypeError) as error:
            proposals.append({"proposal": raw, "error": str(error)})
            payload["repair"] = proposals[-1]
        else:
            proposals.append({"proposal": raw, "validation": "passed"})
            return spec, proposals
    raise ValueError(f"Provider failed scene validation: {proposals[-1]['error']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    propose = commands.add_parser("draft")
    propose.add_argument("--brief", required=True, type=Path)
    propose.add_argument("--seed", required=True, type=int)
    propose.add_argument("--output", required=True, type=Path)
    propose.add_argument(
        "--fixture", type=Path, help="Read an offline provider response"
    )
    propose.add_argument(
        "--library", type=Path, help="Check placement against built assets"
    )
    make = commands.add_parser("build")
    make.add_argument("--spec", required=True, type=Path)
    make.add_argument("--library", required=True, type=Path)
    make.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "build":
        build(
            json.loads(args.spec.read_text()),
            args.library.resolve(),
            args.output.resolve(),
        )
        return
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be a 32-bit unsigned integer")
    log = args.output.with_suffix(".draft.json")
    if log == args.output or log.exists() or args.output.exists():
        raise FileExistsError(args.output)
    brief = args.brief.read_text()
    if args.fixture:
        raw = args.fixture.read_text()
        model = "offline fixture"

        def provider(_instructions, _payload):
            return raw
    else:
        model = os.environ.get("FLYGYM_SCENE_MODEL")
        if not model or not os.environ.get("OPENAI_API_KEY"):
            parser.error("Set FLYGYM_SCENE_MODEL and OPENAI_API_KEY, or pass --fixture")

        def provider(instructions, payload):
            return openai_provider(model, instructions, payload)

    registry = None
    if args.library:
        registry = {
            name: yaml.safe_load((args.library / name / "manifest.yaml").read_text())
            for name in sorted(ASSETS)
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        spec, proposals = draft(brief, args.seed, provider, registry)
    except (RuntimeError, ValueError) as error:
        with log.open("x") as handle:
            json.dump(
                {"brief": brief, "model": model, "error": str(error)}, handle, indent=2
            )
        raise
    with log.open("x") as handle:
        json.dump(
            {"brief": brief, "model": model, "proposals": proposals}, handle, indent=2
        )
    with args.output.open("x") as handle:
        json.dump(spec, handle, indent=2)


if __name__ == "__main__":
    main()
