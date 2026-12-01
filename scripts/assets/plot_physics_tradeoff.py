"""Plot settled CPU step cost versus designated contact-patch error."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter


def plot(library, output):
    reports = sorted(library.glob("*/diagnostics.json"))
    if not reports:
        raise ValueError(f"No asset diagnostics under {library}")
    figure, axes = plt.subplots(
        len(reports),
        1,
        figsize=(8, 3 * len(reports)),
        squeeze=False,
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for path, axis in zip(reports, axes[:, 0], strict=True):
        report = json.loads(path.read_text())
        for method, metrics in report["variants"].items():
            if "median_settled_step_seconds" not in metrics:
                continue
            cost = metrics["median_settled_step_seconds"] * 1e6
            p95 = max(patch["p95_mm"] for patch in metrics["walkable_surface"].values())
            axis.scatter(
                cost, p95, color="#217a61" if metrics["geometry_pass"] else "#bd542f"
            )
            axis.annotate(
                f"{method} ({metrics['collider_count']})",
                (cost, p95),
                xytext=(-7, -6) if metrics["geometry_pass"] else (7, 5),
                va="top" if metrics["geometry_pass"] else "baseline",
                ha="right" if metrics["geometry_pass"] else "left",
                textcoords="offset points",
                fontsize=8,
            )
        axis.axvline(
            1e6 * report["no_object_step_seconds"],
            color="#78909c",
            ls=":",
            label="No-object cost",
        )
        axis.axhline(0.25, color="#4f5a61", ls="--", label="Contact-patch target")
        axis.set(
            xscale="log",
            yscale="log",
            ylabel="Worst contact-patch p95 (mm)",
            title=path.parent.name.replace("_", " ").capitalize(),
        )
        axis.margins(y=0.15)
        for tick_axis in (axis.xaxis, axis.yaxis):
            tick_axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            tick_axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            tick_axis.set_minor_formatter(NullFormatter())
        axis.grid(True, which="major", color="#b9c6cd", alpha=0.25)
    axes[0, 0].legend(loc="upper right", fontsize=8)
    axes[-1, 0].set_xlabel("Median CPU step (μs)")
    figure.savefig(output, dpi=180)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.library, args.output)
