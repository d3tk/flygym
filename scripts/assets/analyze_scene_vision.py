"""Run one pretrained FlyVis checkpoint on a matched eye capture."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def mean_neuron_correlation(values, baseline):
    correlations = []
    for start in range(0, values.shape[-1], 512):
        stop = start + 512
        left = values[..., start:stop].astype(np.float64)
        right = baseline[..., start:stop].astype(np.float64)
        left -= left.mean(axis=0)
        right -= right.mean(axis=0)
        covariance = np.einsum("tei,tei->ei", left, right)
        scale = np.sqrt(
            np.einsum("tei,tei->ei", left, left)
            * np.einsum("tei,tei->ei", right, right)
        )
        variable = scale > 0
        correlations.extend(np.clip(covariance[variable] / scale[variable], -1, 1))
    return float(np.mean(correlations)) if correlations else None


def analyze(capture, output, checkpoint, *, natural_controls=()):
    import flyvis
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    import torch

    from flygym.vision.flyvis_interface import FlyVisVision, _cell_type_name

    meta = json.loads((capture / "comparison.json").read_text())
    variants, reference = meta["variants"], meta["reference"]
    natural_controls = natural_controls or meta.get("natural_controls", [])
    labels = {
        "checker": "Checker + black",
        "0": "Color only",
        "random-noise": "Random noise",
        "albedo": "Albedo only",
        "albedo-normal": "Albedo + normals",
        "albedo-roughness": "Albedo + roughness",
    }
    output.mkdir(parents=True, exist_ok=False)
    vision = FlyVisVision(checkpoint, meta["visual_dt_s"])
    cell_types = np.array(
        [_cell_type_name(t) for t in vision.vision_network.connectome.nodes.type[:]]
    )
    types = sorted(set(cell_types))

    def activity(tag, source=None):
        print(f"Running FlyVis for {tag}", flush=True)
        with np.load(source or capture / tag / "eyes.npz") as stimulus:
            readouts, time = stimulus["readouts"], stimulus["time_s"]
            samples = stimulus["rgb"]
            eyes = samples[len(samples) // 2]
        luminance = readouts.max(axis=-1)
        if tag == "random-noise":
            rng = np.random.default_rng(0)
            mean = luminance.mean(axis=(0, 2), keepdims=True)
            std = luminance.std(axis=(0, 2), keepdims=True)
            luminance = np.clip(rng.normal(mean, std, size=luminance.shape), 0, 1)
            eyes = None
        network = vision.vision_network
        stimuli = torch.as_tensor(
            vision.retina_mapper.flygym_to_flyvis(luminance),
            dtype=torch.float32,
            device=flyvis.device,
        )
        with torch.no_grad():
            gray = torch.full_like(stimuli[0], 0.5)
            initial_state = network.fade_in_state(
                t_fade_in=1.0, dt=vision.dt, initial_frames=gray.unsqueeze(1)
            )
            network.setup_step_by_step_simulation(
                dt=vision.dt,
                initial_state=initial_state,
                as_states=False,
                num_samples=2,
            )
            network.forward_one_step(gray)
            values = (
                torch.stack([network.forward_one_step(frame) for frame in stimuli])
                .cpu()
                .numpy()
            )
            network.cleanup_step_by_step_simulation()
        if not np.isfinite(values).all() or values.shape != (
            len(time),
            2,
            len(cell_types),
        ):
            raise ValueError(f"Invalid FlyVis output for {tag}: {values.shape}")
        np.savez_compressed(
            output / f"{tag}-activity.npz",
            activity=values,
            cell_type=cell_types,
            time_s=time,
        )
        return values, time, eyes

    baseline, timeline, reference_eyes = activity(reference)
    natural_rmse = []
    for index, source in enumerate(natural_controls):
        values, time, _ = activity(f"natural-{index}", source)
        np.testing.assert_array_equal(time, timeline)
        natural_rmse.append(float(np.sqrt(np.mean((values - baseline) ** 2))))
    norm = float(np.median(natural_rmse)) if natural_rmse else None
    encounter = open_ground = None
    if meta.get("trajectory"):
        import shapely

        source = Path(meta["trajectory"]).parent
        path = np.loadtxt(source / "trajectory.csv", delimiter=",", skiprows=1)
        if meta.get("preview_frames") is not None:
            path = path[: len(timeline)]
        np.testing.assert_allclose(path[:, 0], timeline)
        points = shapely.points(path[:, 1:3])
        objects = json.loads((source / "object_map.json").read_text())["objects"]
        distance = np.min(
            [
                shapely.distance(points, shapely.Polygon(item["footprint_xy_mm"]))
                for item in objects
            ],
            axis=0,
        )
        encounter = distance <= 25
        open_ground = distance >= 45
        variants = [*variants, "random-noise"]
    bins = np.unique(np.quantile(baseline, np.linspace(0, 1, 101)))
    bins = np.r_[-np.inf, bins, np.inf]
    p_ref = np.histogram(baseline, bins=bins)[0] / baseline.size
    sample_cols = []
    summaries, cell_rows = [], []
    fig, (errors_ax, time_ax, dist_ax) = plt.subplots(
        1, 3, figsize=(14, 4.1), constrained_layout=True
    )
    distribution_x = np.linspace(0, 100, 101)
    for tag in variants:
        values, time, eyes = (
            (baseline, timeline, reference_eyes)
            if tag == reference
            else activity(
                tag, capture / reference / "eyes.npz" if tag == "random-noise" else None
            )
        )
        np.testing.assert_array_equal(time, timeline)
        label = labels.get(tag, f"{tag} px")
        if eyes is not None:
            sample_cols.append((label, eyes))
        delta = values - baseline
        error_curve = np.sqrt(np.mean(delta**2, axis=(1, 2)))
        p = np.histogram(values, bins=bins)[0] / values.size
        summary = {
            "variant": tag,
            "label": label,
            "activation_rmse": float(np.sqrt(np.mean(delta**2))),
            "mean_neuron_pearson_r": mean_neuron_correlation(values, baseline),
            "normalized_rmse": float(np.sqrt(np.mean(delta**2)) / norm)
            if norm
            else None,
            "activation_mae": float(np.mean(abs(delta))),
            "abs_difference_p95": float(np.quantile(abs(delta), 0.95)),
            "histogram_total_variation": float(np.abs(p - p_ref).sum() / 2),
        }
        if encounter is not None:
            for name, mask in (("encounter", encounter), ("open", open_ground)):
                summary[f"{name}_frames"] = int(mask.sum())
                summary[f"{name}_rmse"] = (
                    float(np.sqrt(np.mean(error_curve[mask] ** 2)))
                    if mask.any()
                    else None
                )
        for cell_type in types:
            left = values[..., cell_types == cell_type]
            right = baseline[..., cell_types == cell_type]
            q = np.quantile(left, [0.05, 0.5, 0.95])
            cell_rows.append(
                [tag, cell_type, float(np.sqrt(np.mean((left - right) ** 2))), *q]
            )
        print(summary, flush=True)
        summaries.append(summary)
        time_ax.plot(time, error_curve, label=label)
        dist_ax.plot(
            distribution_x, np.quantile(values, distribution_x / 100), label=label
        )
    errors_ax.barh(
        [s["label"] for s in summaries], [s["activation_rmse"] for s in summaries]
    )
    errors_ax.invert_yaxis()
    errors_ax.set_xlabel("Activation RMSE vs. reference")
    time_ax.set(xlabel="Time (s)", ylabel="Activation RMSE")
    dist_ax.set(xlabel="Activation percentile", ylabel="Activation")
    time_ax.legend(fontsize=8)
    for ax in (errors_ax, time_ax, dist_ax):
        ax.grid(alpha=0.25, axis="x")
    fig.savefig(output / "activation-comparison.png", dpi=150)
    plt.close(fig)
    with (output / "cell-types.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "cell_type", "rmse", "p05", "median", "p95"])
        writer.writerows(cell_rows)

    from PIL import ImageDraw

    h, w = sample_cols[0][1].shape[1:3]
    sheet = Image.new("RGB", (w * len(sample_cols), h * 2 + 24), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, eyes) in enumerate(sample_cols):
        draw.text((i * w + 5, 5), label, fill="black")
        for j, eye in enumerate(eyes):
            sheet.paste(Image.fromarray(eye), (i * w, 24 + j * h))
    sheet.save(output / "eye-comparison.png")
    weights = checkpoint / "best_chkpt"
    (output / "summary.json").write_text(
        json.dumps(
            {
                **meta,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                "flyvis_device": str(flyvis.device),
                "eye_frames": len(timeline),
                "cells_per_eye": len(cell_types),
                "initialization": "shared gray",
                "ranking_by_rmse": [
                    s["variant"]
                    for s in sorted(summaries, key=lambda s: -s["activation_rmse"])
                ],
                "metrics": summaries,
                "natural_trajectory_rmse": natural_rmse,
                "natural_trajectory_baseline_median_rmse": norm,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--natural-control", type=Path, action="append", default=[])
    args = parser.parse_args()
    analyze(
        args.capture.resolve(),
        args.output.resolve(),
        args.checkpoint.resolve(),
        natural_controls=args.natural_control,
    )
