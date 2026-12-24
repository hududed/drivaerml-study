#!/usr/bin/env python3
"""Draw the one chart for the picking game: rows are methods, dots are starts."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"random": "#7a7a7a", "design": "#2f6f9f", "fingerprint": "#c77c2b"}


def draw_box(ax, values, summary, y, color, cap=None):
    found = [v for v in values if v is not None]
    q1, median, q3 = summary["q1"], summary["median"], summary["q3"]
    low, high = summary["min_found"], summary["max_found"]
    ax.hlines(y, low, high, color=color, linewidth=1.6, alpha=0.75, zorder=1)
    ax.vlines([low, high], y - 0.12, y + 0.12, color=color, linewidth=1.6, zorder=1)
    if None not in (q1, q3):
        width = max(q3 - q1, 0.8)
        ax.barh(y, width, left=q1, height=0.42, color=color, alpha=0.20,
                edgecolor=color, linewidth=1.4, zorder=2)
    if median is not None:
        ax.vlines(median, y - 0.27, y + 0.27, color=color, linewidth=2.6, zorder=4)
    rng = np.random.default_rng(7)
    jitter = rng.uniform(-0.13, 0.13, len(found))
    ax.scatter(found, y + jitter, s=26, color=color, alpha=0.72,
               edgecolors="white", linewidths=0.6, zorder=5)
    if cap is not None:
        missing = [v for v in values if v is None]
        if missing:
            ax.scatter([cap] * len(missing), y - 0.02 + rng.uniform(-0.08, 0.08, len(missing)),
                       marker=">", s=55, facecolors="none", edgecolors=color,
                       linewidths=1.5, zorder=5)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    data = json.loads(args.results.read_text())
    methods = data["methods"]
    random_full = methods["random"]["simulated"]["runs"]
    random_values = [row["cars"] for row in random_full]
    random_summary = methods["random"]["simulated"]["summary_full"]
    random_theory = methods["random"]["theory"]
    design = methods["design_16"]
    fingerprint = methods["fingerprint"]

    fig, ax = plt.subplots(figsize=(10.6, 4.2), dpi=200)
    fig.subplots_adjust(left=0.185, right=0.79, top=0.82, bottom=0.19)
    rows = [
        ("Random\n(20 starts)", random_values, random_summary,
         COLORS["random"], None),
        ("Gaussian process\n16 design numbers", [r["cars"] for r in design["runs"]],
         design["summary"], COLORS["design"], data["game"]["max_cars"]),
        ("Gaussian process\nshape fingerprint",
         [r["cars"] for r in fingerprint["runs"]], fingerprint["summary"],
         COLORS["fingerprint"], data["game"]["max_cars"]),
    ]
    for y, (label, values, summary, color, cap) in enumerate(rows):
        draw_box(ax, values, summary, y, color, cap)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    ax.invert_yaxis()

    count = data["game"]["pool_cars"]
    ax.set_title(f"Cars needed to find one of the five lowest-drag cars (out of {count})",
                 fontsize=12, loc="left", pad=14)
    ax.set_xlabel("Cars picked, including the 10 random starting cars (lower is better)",
                  fontsize=9.5)
    ax.set_xlim(0, 215)
    ax.set_ylim(2.55, -0.9)
    ax.set_xticks(range(0, 221, 20))
    ax.grid(axis="x", color="#dddddd", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.tick_params(axis="x", labelsize=8.5)

    ax.axvline(30, color="#333333", linestyle="--", linewidth=1.0, zorder=1)
    ax.text(31.5, -0.68, "pass mark: 30", fontsize=8.4, color="#333333",
            va="center")
    ax.axvline(random_theory["mean"], color=COLORS["random"], linestyle=":",
               linewidth=1.5, zorder=1)
    ax.text(random_theory["mean"] + 2.5, -0.68,
            f"random theory mean {random_theory['mean']:.1f}", fontsize=8.4,
            color=COLORS["random"], va="center")

    fp = fingerprint["summary"]
    labels = [
        (f"median {random_summary['median']:.0f}\n"
         f"IQR {random_summary['q1']:.0f} to {random_summary['q3']:.0f}",
         COLORS["random"]),
        (f"median {design['summary']['median']:.0f}\n"
         f"IQR {design['summary']['q1']:.0f} to {design['summary']['q3']:.0f}\n"
         f"{design['summary']['found_by_30']} of {design['summary']['runs']} found by 30",
         COLORS["design"]),
        (f"median {fp['median']:.0f}\n"
         f"IQR {fp['q1']:.0f} to {fp['q3']:.0f}\n"
         f"{fp['found_by_cap']} of {fp['runs']} found by {fp['cap_cars']}\n"
         f"{fp['censored_after_cap']} not found by {fp['cap_cars']}",
         COLORS["fingerprint"]),
    ]
    for y, (label, color) in enumerate(labels):
        ax.text(1.025, y, label, transform=ax.get_yaxis_transform(),
                fontsize=8.6, color=color, va="center", ha="left", linespacing=1.35)

    fig.text(0.008, 0.012,
             "Box: middle half of starts and median bar. Dots: individual starts. "
             "Open triangles: runs with no winner found by 60 cars. "
             "Random simulated over the full pool; exact theory median 52, IQR 23 to 97.",
             fontsize=7.4, color="#555555")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
