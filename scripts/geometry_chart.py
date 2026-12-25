#!/usr/bin/env python3
"""Draw the main-split against out-of-range-split chart from the score files."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MAIN_COLOR = "#2f6f9f"
OUT_COLOR = "#c77c2b"
MODEL_LABELS = {
    "gaussian-process": "Gaussian process\n16 design numbers",
    "transolver": "Transolver",
    "meshgraphnet": "MeshGraphNet",
}


def load(scores, split, model):
    return json.loads((scores / f"{split}_test_{model}.json").read_text())


def bars(ax, models, main_values, out_values, ymax, title):
    x = np.arange(len(models))
    width = 0.34
    ax.bar(x - width / 2, main_values, width, color=MAIN_COLOR,
           label="Main split (50 test cars)")
    ax.bar(x + width / 2, out_values, width, color=OUT_COLOR,
           label="Out-of-range split (97 test cars)")
    box = dict(facecolor="white", edgecolor="none", pad=0.6)
    for i in range(len(models)):
        ax.text(x[i] - width / 2, main_values[i] + 0.25, f"{main_values[i]:.2f}",
                ha="center", va="bottom", fontsize=8.2, color=MAIN_COLOR,
                bbox=box, zorder=4)
        ax.text(x[i] + width / 2, out_values[i] + 0.25, f"{out_values[i]:.2f}",
                ha="center", va="bottom", fontsize=8.2, color=OUT_COLOR,
                bbox=box, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([MODEL_LABELS[m] for m in models], fontsize=8.8)
    ax.set_ylim(0, ymax)
    ax.set_title(title, fontsize=10.5, loc="left", pad=10)
    ax.grid(axis="y", color="#dddddd", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", labelsize=8.2)
    ax.tick_params(axis="x", length=0, pad=7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    nets = ["transolver", "meshgraphnet"]
    pressure_main = [load(args.scores, "full", m)["pressure_rel_l2_percent"] for m in nets]
    pressure_out = [load(args.scores, "geometry", m)["pressure_rel_l2_percent"] for m in nets]

    models = ["gaussian-process", "transolver", "meshgraphnet"]
    drag_main = []
    drag_out = []
    for model in models:
        key = ("drag_error_counts_vs_published" if model == "gaussian-process"
               else "drag_error_counts_vs_same_points")
        drag_main.append(load(args.scores, "full", model)[key]["mean_abs"])
        drag_out.append(load(args.scores, "geometry", model)[key]["mean_abs"])

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.8, 4.1), dpi=170)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.78, bottom=0.22, wspace=0.26)
    fig.suptitle("Main split against the out-of-range split (lower is better)",
                 fontsize=12.5, x=0.07, ha="left", y=0.97)

    bars(left, nets, pressure_main, pressure_out, 19.0, "Pressure error (%)")
    left.set_xlim(-0.55, 1.78)
    for x, limit in zip(range(len(nets)), (8.0, 16.0)):
        left.hlines(limit, x - 0.48, x + 0.48, color="#333333", linestyle="--",
                    linewidth=1.1, zorder=3)
        left.text(x + 0.5, limit, f"mark {limit:.1f}%", fontsize=7.6,
                  color="#333333", va="center", ha="left")

    bars(right, models, drag_main, drag_out, 22.0, "Drag error (drag counts)")
    bar = drag_out[0]
    right.axhline(bar, color="#333333", linestyle="--", linewidth=1.1, zorder=3)
    right.text(0.02, 0.985,
               f"Dashed line: the bar, {bar:.2f} counts (Gaussian process, published drag).\n"
               "Gaussian process bars: published drag; neural bars: same-points drag.",
               transform=right.transAxes, fontsize=7.4, color="#555555",
               va="top", ha="left", linespacing=1.45)

    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.07, 0.91),
               ncol=2, frameon=False, fontsize=8.6, handlelength=1.4,
               columnspacing=1.6)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", facecolor="white")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
