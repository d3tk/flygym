"""Plot matched FlyVis fidelity against integrated seconds per observation."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("flyvis_summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("profiles", type=Path, nargs="+")
    args = parser.parse_args()
    summary = json.loads(args.flyvis_summary.read_text())
    metrics = {row["variant"]: row for row in summary["metrics"]}
    by_collider = {False: [], True: []}
    seen = set()
    for path in args.profiles:
        row = json.loads(path.read_text())
        variant = Path(row["scene"]).name
        key = (variant, row["asset_collisions"])
        if row["mode"] != "full" or variant not in metrics or key in seen:
            parser.error(f"Expected a unique matching full-pipeline profile: {path}")
        seen.add(key)
        by_collider[key[1]].append((variant, row["observations_per_s"]))
    normalize = all(
        metrics[variant]["normalized_rmse"] is not None for variant, _ in seen
    )
    metric = "normalized_rmse" if normalize else "activation_rmse"
    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    for collision, rows in by_collider.items():
        if not rows:
            continue
        rows.sort(key=lambda row: 1000 / row[1])
        x = [1000 / rate for _, rate in rows]
        y = [metrics[variant][metric] for variant, _ in rows]
        ax.plot(
            x,
            y,
            "o-",
            label="Active object colliders" if collision else "Decorative objects",
        )
        for (variant, _), xi, yi in zip(rows, x, y, strict=True):
            ax.annotate(
                metrics[variant]["label"],
                (xi, yi),
                xytext=(4, 5 if collision else -12),
                textcoords="offset points",
            )
    ax.set(
        xlabel="Full pipeline wall time per eye observation (ms)",
        ylabel="RMSE / naturalistic baseline"
        if normalize
        else "FlyVis RMSE vs. reference",
    )
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(args.output, dpi=180)
