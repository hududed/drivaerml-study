#!/usr/bin/env python3
"""Draw the two charts that only the Computers & Fluids version has. Needs results/ alone.

    python3 scripts/figures_cf.py

They take the place of the four pictures that carry the datasets' CC BY-SA licence.
The car is an outline drawn from the coordinates below. It is not traced from
DrivAerML or from any other car, and no chart here plots a published drag value.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as Outline

import figures
from figures import BLUE, FILL, GREY, INK, MUTED, ORANGE, REPO, RULE, WIDTH

BODY = "#e9edf1"
GLASS = "#c9d6e2"
# Design numbers in the order of the dataset's table.
NAMES = ["Vehicle length", "Vehicle width", "Vehicle height", "Front overhang", "Front planview",
         "Hood angle", "Approach angle", "Windscreen angle", "Greenhouse tapering",
         "Backlight angle", "Decklid height", "Rear-end tapering", "Rear overhang",
         "Rear diffuser angle", "Ride height", "Pitch"]


def rounded(corners):
    """A closed outline through (x, y, radius) corners, each one rounded off."""
    points = np.array([c[:2] for c in corners], float)
    codes, path = [], []
    for i, (_, _, radius) in enumerate(corners):
        here = points[i]
        ends = []
        for other in (points[i - 1], points[(i + 1) % len(points)]):
            step = other - here
            length = np.hypot(*step)
            ends.append(here + step / length * min(radius, 0.499 * length))
        path += [ends[0], here, ends[1]]
        codes += [Outline.LINETO if path[:-3] else Outline.MOVETO, Outline.CURVE3, Outline.CURVE3]
    return Outline(path + [path[0]], codes + [Outline.CLOSEPOLY])


def label(ax, number, at):
    ax.add_patch(Circle(at, 0.135, facecolor=BLUE, edgecolor="white", linewidth=0.6, zorder=6))
    ax.text(*at, str(number), color="white", fontsize=6.3, fontweight="bold", ha="center",
            va="center_baseline", zorder=7)


def span(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="<|-|>", mutation_scale=5, linewidth=0.8,
                                 color=INK, shrinkA=0, shrinkB=0, zorder=5))


def guide(ax, x, y):
    ax.plot(x, y, color=GREY, linewidth=0.5, linestyle=(0, (3, 2)), zorder=4)


def side_view(ax):
    """Metres, nose at the left, road at height 0."""
    front, rear, wheel = 0.92, 3.66, 0.325
    ax.plot([-0.75, 5.45], [0, 0], color=INK, linewidth=0.8)
    body = [(0.10, 0.22, 0.10), (0.00, 0.50, 0.12), (0.16, 0.73, 0.16), (1.22, 0.95, 0.20),
            (2.02, 1.42, 0.42), (2.95, 1.42, 0.60), (3.82, 1.08, 0.18), (4.52, 1.05, 0.08),
            (4.62, 0.78, 0.12), (4.56, 0.40, 0.10), (4.10, 0.22, 0.10)]
    ax.add_patch(PathPatch(rounded(body), facecolor=BODY, edgecolor=INK, linewidth=1.0, zorder=2))
    for glass in ([(1.42, 0.98, 0.04), (2.06, 1.35, 0.10), (2.46, 1.36, 0.03), (2.46, 0.98, 0.03)],
                  [(2.55, 0.98, 0.03), (2.55, 1.36, 0.03), (2.92, 1.35, 0.20), (3.62, 1.06, 0.06),
                   (3.52, 0.98, 0.04)]):
        ax.add_patch(PathPatch(rounded(glass), facecolor=GLASS, edgecolor="none", zorder=3))
    for x in (front, rear):
        ax.add_patch(Circle((x, wheel), wheel + 0.055, facecolor="white", edgecolor=INK,
                            linewidth=0.8, zorder=3))
        ax.add_patch(Rectangle((x - 0.45, -0.10), 0.9, 0.295, facecolor="white", edgecolor="none",
                               zorder=3))
        ax.add_patch(Circle((x, wheel), wheel, facecolor="#5a6067", edgecolor=INK, linewidth=0.6,
                            zorder=4))
        ax.add_patch(Circle((x, wheel), 0.19, facecolor="#d5d9dd", edgecolor="none", zorder=4))
    ax.plot([-0.75, 5.45], [0, 0], color=INK, linewidth=0.8, zorder=5)

    below = -0.24
    for x in (0.0, front, rear, 4.62):
        guide(ax, [x, x], [-0.36, -0.03])
    for number, a, b in ((4, 0.0, front), (1, front, rear), (13, rear, 4.62)):
        span(ax, (a, below), (b, below))
        label(ax, number, ((a + b) / 2, below))
    guide(ax, [2.5, 5.2], [1.42, 1.42])
    span(ax, (5.05, 0.0), (5.05, 1.42))
    label(ax, 3, (5.05, 0.71))
    span(ax, (2.29, 0.0), (2.29, 0.22))
    label(ax, 15, (2.55, 0.115))
    # Short arrows where a corner or an edge moves.
    for number, (x, y), (dx, dy), at in (
            (6, (1.10, 0.93), (0.0, 0.17), (1.10, 1.25)),
            (8, (1.72, 1.24), (-0.13, 0.13), (1.47, 1.49)),
            (10, (3.48, 1.215), (0.10, 0.16), (3.66, 1.52)),
            (11, (4.30, 1.06), (0.0, 0.17), (4.30, 1.38)),
            (7, (0.13, 0.27), (-0.13, -0.12), (-0.17, 0.115)),
            (14, (4.44, 0.33), (0.10, -0.15), (4.66, 0.135))):
        span(ax, (x - dx, y - dy), (x + dx, y + dy))
        label(ax, number, at)
    ax.add_patch(FancyArrowPatch((-0.36, 0.52), (-0.36, 0.98), connectionstyle="arc3,rad=-0.35",
                                 arrowstyle="<|-|>", mutation_scale=5, linewidth=0.8, color=INK,
                                 zorder=5))
    label(ax, 16, (-0.62, 0.75))
    ax.text(-0.75, 1.72, "From the side", fontsize=7.3, color=MUTED, va="center")


def top_view(ax):
    """Metres, seen from above, the car's middle line at 0."""
    half = [(0.0, 0.42, 0.25), (0.22, 0.80, 0.35), (1.0, 0.90, 0.6), (3.5, 0.90, 0.7),
            (4.50, 0.78, 0.18), (4.62, 0.55, 0.25)]
    outline = half + [(x, -y, r) for x, y, r in reversed(half)]
    ax.add_patch(PathPatch(rounded(outline), facecolor=BODY, edgecolor=INK, linewidth=1.0))
    ax.add_patch(PathPatch(rounded([(1.28, 0.70, 0.12), (3.78, 0.62, 0.16), (3.86, 0.0, 0.6),
                                    (3.78, -0.62, 0.16), (1.28, -0.70, 0.12), (1.16, 0.0, 0.7)]),
                           facecolor=GLASS, edgecolor="none"))
    ax.add_patch(PathPatch(rounded([(2.02, 0.58, 0.10), (3.02, 0.55, 0.10), (3.02, -0.55, 0.10),
                                    (2.02, -0.58, 0.10)]), facecolor=BODY, edgecolor="none"))
    for side in (1, -1):
        for corner, end in (((1.28, 0.70), (2.02, 0.58)), ((3.78, 0.62), (3.02, 0.55))):
            ax.plot([corner[0], end[0]], [side * corner[1], side * end[1]], color=BODY, linewidth=2.2)
        guide(ax, [2.6, 5.2], [side * 0.90, side * 0.90])
    span(ax, (5.05, -0.90), (5.05, 0.90))
    label(ax, 2, (5.05, 0.0))
    for number, (x, y), (dx, dy), at in ((5, (0.10, 0.62), (0.15, -0.10), (-0.17, 0.80)),
                                         (9, (2.52, 0.565), (0.0, 0.17), (2.78, 0.565)),
                                         (12, (4.44, 0.80), (0.05, 0.17), (4.66, 1.09))):
        span(ax, (x - dx, y - dy), (x + dx, y + dy))
        label(ax, number, at)
    ax.text(-0.75, 1.17, "From above", fontsize=7.3, color=MUTED, va="center")


def design_numbers(results, out):
    effects = figures.load_json(results / "effects.json")["effects"]
    height = 3.62
    fig = plt.figure(figsize=(WIDTH, height))
    metres = 6.25  # metres across the left part, which is 3.7 inches wide
    scale = 3.7 / metres

    def view(bottom, low, high):
        ax = fig.add_axes([0.0, bottom / height, 3.7 / WIDTH, (high - low) * scale / height])
        ax.set_xlim(-0.78, metres - 0.78)
        ax.set_ylim(low, high)
        ax.axis("off")
        return ax

    side_view(view(1.86, -0.42, 1.85))
    top_view(view(0.28, -1.05, 1.32))
    fig.text(0.0, 0.965, "A. Where each number acts", fontsize=9, fontweight="bold", va="center")

    ax = fig.add_axes([0.795, 0.115, 0.20, 0.755])
    order = sorted(range(len(NAMES)), key=lambda i: -abs(effects[i]["fixed_area"]))
    ax.axvline(0, color=INK, linewidth=0.7, zorder=1)
    for row, i in enumerate(order):
        effect = effects[i]
        ax.axhline(row, color=RULE, linewidth=0.5, zorder=0)
        ax.plot(effect["fixed_area_95"], [row, row], color=BLUE, linewidth=1.6, zorder=2)
        ax.plot(effect["fixed_area"], row, "o", color=BLUE, markersize=4.6, zorder=4,
                markeredgewidth=0)
        ax.plot(effect["own_area"], row, "s", markerfacecolor="white", markeredgecolor=ORANGE,
                markersize=4.0, markeredgewidth=1.0, zorder=3)
        ax.text(-0.85, row, NAMES[i], transform=ax.get_yaxis_transform(), va="center",
                fontsize=7.3)
        ax.text(-0.91, row, str(i + 1), transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=6.8, color=BLUE, fontweight="bold")
    ax.set_ylim(len(NAMES) - 0.4, -0.6)
    ax.set_xlim(-10, 26)
    ax.set_yticks([])
    ax.set_xticks([-10, 0, 10, 20])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Change in drag (counts)", labelpad=2)
    fig.text(0.60, 0.965, "B. How much each one moves drag", fontsize=9, fontweight="bold",
             va="center")
    for x, marker, face, edge, text in ((0.612, "o", BLUE, BLUE, "fixed area"),
                                        (0.735, "s", "white", ORANGE, "each car's own area")):
        fig.add_artist(plt.Line2D([x], [0.905], marker=marker, markersize=4.4, linestyle="none",
                                  markerfacecolor=face, markeredgecolor=edge))
        fig.text(x + 0.014, 0.905, text, fontsize=7.3, va="center")
    figures.save(fig, out, "design_numbers.png")


def error_spread(results, out):
    """Error of each test car, for two simple models on the three main lists."""
    import summarize
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.7), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.80, bottom=0.11, wspace=0.06)
    rng = np.random.default_rng(1)
    for ax, (prefix, title, _) in zip(axes, summarize.DATASETS.values()):
        for place, (model, color, name) in enumerate((("linear", ORANGE, "Straight-line fit"),
                                                      ("gaussian-process", BLUE,
                                                       "Gaussian process"))):
            score = f"{prefix}full_test_{model}"
            predicted, true, _ = summarize.drags(score)
            error = predicted - true
            if place == 0:
                spread = true.std()
                ax.axhspan(-spread, spread, color=FILL, zorder=0)
                for edge in (-spread, spread):
                    ax.axhline(edge, color=GREY, linewidth=0.6, linestyle=(0, (4, 2)), zorder=1)
            ax.scatter(place + rng.uniform(-0.2, 0.2, len(error)), error, s=12, color=color,
                       linewidths=0, alpha=0.8, zorder=3)
            ax.text(place, 82, f"explains {100 * summarize.explained(score):.0f}%", color=color,
                    ha="center", va="center", fontsize=7.5)
        ax.axhline(0, color=INK, linewidth=0.7, zorder=2)
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(-90, 92)
        ax.set_xticks([0, 1], ["Straight-line fit", "Gaussian process"])
        ax.tick_params(axis="x", length=0)
        ax.spines["bottom"].set_visible(False)
        ax.set_title(title, pad=5, fontweight="bold")
        if ax is not axes[0]:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
    axes[0].set_ylabel("Predicted minus published drag (counts)")
    fig.add_artist(Polygon([[0.012, 0.945], [0.040, 0.945], [0.040, 0.985], [0.012, 0.985]],
                           facecolor=FILL, edgecolor=GREY, linewidth=0.6))
    fig.text(0.048, 0.965, "how much drag itself varies between the test cars "
             "(one standard deviation each way)", fontsize=7.5, va="center")
    figures.save(fig, out, "error_spread.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=REPO / "results")
    parser.add_argument("--out", type=Path, default=REPO / "paper/cf/figures")
    parser.add_argument("--format", choices=["png", "pdf"], default="pdf")
    args = parser.parse_args()
    figures.FORMAT = args.format
    args.out.mkdir(parents=True, exist_ok=True)
    design_numbers(args.results, args.out)
    error_spread(args.results, args.out)


if __name__ == "__main__":
    main()
