"""Summarize the three Stage 5 comparisons and plot the seed 42 GCN histories."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


RESULTS = Path(__file__).resolve().parents[2] / "result/stage_5_result"
LABELS = {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}
SEEDS = (42, 43, 44)


def read_run(root, dataset, variant, device, seed):
    path = root / dataset / variant / device / f"seed-{seed}" / "metrics.json"
    return json.loads(path.read_text())


def stats(runs, metric):
    values = [run[metric] for run in runs]
    return {"mean": mean(values), "sample_sd": stdev(values)}


def summarize(root):
    summary = {"cpu_seeds": list(SEEDS), "mps_seed": SEEDS[0], "datasets": {}}
    for name in LABELS:
        variants = {}
        for variant in ("gcn", "features_only"):
            runs = [read_run(root, name, variant, "cpu", seed) for seed in SEEDS]
            variants[variant] = {
                "test_accuracy": stats(runs, "test_accuracy"),
                "test_macro_f1": stats(runs, "test_macro_f1"),
                "selected_epochs": [run["selected_epoch"] for run in runs],
            }
        cpu = read_run(root, name, "gcn", "cpu", SEEDS[0])
        mps_path = root / name / "gcn" / "mps" / f"seed-{SEEDS[0]}" / "metrics.json"
        if mps_path.is_file():
            mps = read_run(root, name, "gcn", "mps", SEEDS[0])
            variants["device_comparison"] = {
                "cpu_seconds": cpu["training_seconds"],
                "mps_seconds": mps["training_seconds"],
                "cpu_over_mps": cpu["training_seconds"] / mps["training_seconds"],
                "cpu_accuracy": cpu["test_accuracy"],
                "mps_accuracy": mps["test_accuracy"],
            }
        summary["datasets"][name] = variants
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def plot_curves(root):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.edgecolor": "#AEBCCA", "axes.labelcolor": "#24374B",
        "xtick.color": "#24374B", "ytick.color": "#24374B",
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig, axes = plt.subplots(3, 2, figsize=(8.3, 7.3), sharex=True, sharey="col")
    train_color, val_color, checkpoint_color = "#13567C", "#A34912", "#657587"
    for (name, label), row in zip(LABELS.items(), axes):
        folder = root / name / "gcn" / "cpu" / f"seed-{SEEDS[0]}"
        with (folder / "history.csv").open(newline="") as stream:
            records = list(csv.DictReader(stream))
        epoch = [int(record["epoch"]) for record in records]
        best = read_run(root, name, "gcn", "cpu", SEEDS[0])["selected_epoch"]
        for ax, metric, title in zip(row, ("loss", "accuracy"), ("Cross-entropy loss", "Accuracy")):
            for split, color in (("train", train_color), ("validation", val_color)):
                values = [float(record[f"{split}_{metric}"]) for record in records]
                ax.plot(epoch, values, color=color, lw=1.7)
                ax.scatter(best, values[best - 1], color=color, s=16, zorder=4)
            ax.axvline(best, color=checkpoint_color, lw=1, ls="--")
            ax.set_title(f"{label}  |  {title}", loc="left", fontsize=10.5, fontweight="bold")
            ax.grid(axis="y", color="#D3DFE8", linewidth=0.6)
            ax.set_xlim(1, epoch[-1] + max(3, epoch[-1] * 0.025))
        row[0].set_ylim(bottom=0)
        row[1].set_ylim(0, 1.05)
        row[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for axis in axes[-1]:
        axis.set_xlabel("Epoch")
    handles = [
        Line2D([], [], color=train_color, lw=2, label="Training"),
        Line2D([], [], color=val_color, lw=2, label="Validation"),
        Line2D([], [], color=checkpoint_color, lw=1, ls="--", label="Selected checkpoint"),
    ]
    fig.legend(handles=handles, loc="upper center", ncols=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=1.6, w_pad=1.9)
    fig.savefig(root / "learning_curves.png", dpi=220, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    summarize(args.results_dir)
    plot_curves(args.results_dir)


if __name__ == "__main__":
    main()
