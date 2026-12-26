#!/usr/bin/env python3
"""Draw every figure in results/figures/ from saved results. Nothing is trained.

    python3 scripts/figures.py --data-dir DATA

DATA holds the dataset tables (manifest.json or splits/manifest.json,
geo_parameters_all.csv, force_mom_constref_all.csv) and, for the two car
pictures, run_419/, run_293/ and run_439/ as fetch_cars.py writes them.
--cars-dir names another folder for the cars. Without --data-dir only the eight
figures that need the results folder alone are drawn. The leaderboard chart
related_work_drag_error.png is a saved picture. --format pdf draws the charts as
vector files for paper/main.tex; the two car pictures stay as PNG.

All figures are 6.5 inches wide (one page of text) at 300 dpi, with one typeface
and one palette, so they can go into a document at full width without scaling.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#222222"
MUTED = "#666666"
GREY = "#999999"
RULE = "#dddddd"
FILL = "#f4f4f4"
BLUE = "#2b5f8a"
ORANGE = "#c26e26"
PRESSURE = LinearSegmentedColormap.from_list(
    "pressure", ["#12304a", BLUE, "#9dbcd3", "#eeeeee", "#e6b48b", ORANGE, "#6e3a0d"])

WIDTH = 6.5
U_INF = 38.889

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "savefig.dpi": 300, "figure.facecolor": "white",
    "pdf.fonttype": 42,
})

REPO = Path(__file__).resolve().parent.parent
FORMAT = "png"


def load_json(path):
    return json.loads(path.read_text())


def save(fig, out, name):
    path = (out / name).with_suffix(f".{FORMAT}")
    fig.savefig(path, metadata={"CreationDate": None} if FORMAT == "pdf" else None)
    plt.close(fig)
    print(f"wrote {path}")


def canvas(height):
    """A blank drawing area measured in inches."""
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, title, body, accent=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor=FILL, edgecolor="none"))
    lines = [(title, {"fontweight": "bold", "fontsize": 8, "color": accent or INK})]
    lines += [(line, {"fontsize": 7.3}) for line in body]
    step = 0.145
    top = y + h / 2 + step * (len(lines) - 1) / 2
    for i, (text, style) in enumerate(lines):
        ax.text(x + w / 2, top - i * step, text, ha="center", va="center", **style)


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8,
                                 linewidth=0.9, color=MUTED, shrinkA=0, shrinkB=0))


def pipeline(results, out):
    scores = results / "scores"
    full = {m: load_json(scores / f"full_test_{m}.json")
            for m in ("gaussian-process", "transolver", "meshgraphnet")}
    game = load_json(results / "picking_game.json")["methods"]
    gp = full["gaussian-process"]["drag_error_counts_vs_published"]["mean_abs"]
    tr, mg = full["transolver"], full["meshgraphnet"]
    key = "drag_error_counts_vs_same_points"

    fig, ax = canvas(2.45)
    box(ax, 0.0, 0.05, 1.35, 2.15, "DrivAerML",
        ["484 finished", "simulations", "", "400 training", "34 validation", "50 test"])
    rows = [
        (1.53, "Transolver, MeshGraphNet", ["surface points \u2192 pressure,",
                                            "wall friction \u2192 drag"], INK,
         "50 test cars",
         [f"pressure error {tr['pressure_rel_l2_percent']:.2f}% and "
          f"{mg['pressure_rel_l2_percent']:.2f}%: pass",
          f"drag error {tr[key]['mean_abs']:.2f} and {mg[key]['mean_abs']:.2f} counts: miss"]),
        (0.79, "Gaussian process", ["16 design numbers", "\u2192 drag"], BLUE,
         f"Drag error {gp:.2f} counts on 50 test cars",
         [f"picking game: median {game['design_16']['summary']['median']:.0f} cars"]),
        (0.05, "Shape fingerprint + GP", ["shape only \u2192 48 numbers",
                                          "\u2192 16 \u2192 drag"], ORANGE,
         "Shape only, no design numbers",
         [f"picking game: median {game['fingerprint']['summary']['median']:.0f} cars"]),
    ]
    for y, name, body, accent, result, detail in rows:
        box(ax, 1.62, y, 1.95, 0.67, name, body, accent)
        box(ax, 3.84, y, 2.66, 0.67, result, detail)
        arrow(ax, (1.38, y + 0.335), (1.59, y + 0.335))
        arrow(ax, (3.60, y + 0.335), (3.81, y + 0.335))
    for x, text in ((0.675, "Data"), (2.595, "Model"), (5.17, "Result")):
        ax.text(x, 2.33, text, ha="center", va="center", fontsize=9, fontweight="bold")
    save(fig, out, "pipeline.png")


def picking_game_steps(results, out):
    game = load_json(results / "picking_game.json")["game"]
    first, size = game["first_round_random_cars"], game["round_size"]
    fig, ax = canvas(1.55)
    steps = [
        ("1. Start", [f"reveal the drag of", f"{first} random cars", f"out of {game['pool_cars']}"]),
        ("2. Choose", ["the picker names", f"the {size} cars it", "expects most from"]),
        ("3. Reveal", ["look up their drag", "in the finished", "simulations"]),
        ("4. Stop?", ["stop at the first of", "the 5 lowest-drag", "cars and count"]),
    ]
    w, gap = 1.43, 0.26
    for i, (title, body) in enumerate(steps):
        x = i * (w + gap)
        box(ax, x, 0.55, w, 0.92, title, body)
        if i:
            arrow(ax, (x - gap + 0.03, 1.01), (x - 0.03, 1.01))
    back, forward = 3 * (w + gap) + w / 2, (w + gap) + w / 2
    ax.plot([back, back, forward], [0.55, 0.34, 0.34], color=MUTED, linewidth=0.9)
    arrow(ax, (forward, 0.34), (forward, 0.53))
    ax.text((back + forward) / 2, 0.19,
            f"no winner yet: choose again, up to {game['max_cars']} cars",
            ha="center", va="center", fontsize=7.3, color=MUTED)
    save(fig, out, "picking_game_steps.png")


def picking_game(results, out):
    data = load_json(results / "picking_game.json")
    methods = data["methods"]
    cap = data["game"]["max_cars"]
    theory = methods["random"]["theory"]
    rows = [
        ("Blind random picking", [r["cars"] for r in methods["random"]["simulated"]["runs"]],
         methods["random"]["simulated"]["summary_full"], GREY),
        ("GP, 16 design numbers", [r["cars"] for r in methods["design_16"]["runs"]],
         methods["design_16"]["summary"], BLUE),
        ("GP, shape fingerprint", [r["cars"] for r in methods["fingerprint"]["runs"]],
         methods["fingerprint"]["summary"], ORANGE),
    ]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    fig.subplots_adjust(left=0.215, right=0.82, top=0.98, bottom=0.17)
    rng = np.random.default_rng(7)
    for y, (_, values, s, color) in enumerate(rows):
        ax.hlines(y, s["min_found"], s["max_found"], color=color, linewidth=0.9)
        ax.barh(y, max(s["q3"] - s["q1"], 0.8), left=s["q1"], height=0.46, color=color,
                alpha=0.25, zorder=2)
        ax.vlines(s["median"], y - 0.29, y + 0.29, color=color, linewidth=2.2, zorder=4)
        found = [v for v in values if v is not None]
        ax.scatter(found, y + rng.uniform(-0.15, 0.15, len(found)), s=13, color=color,
                   edgecolors="white", linewidths=0.4, zorder=5)
        missing = len(values) - len(found)
        if missing:
            ax.scatter([cap] * missing, y + rng.uniform(-0.1, 0.1, missing), marker=">",
                       s=28, facecolors="none", edgecolors=color, linewidths=1.0, zorder=5)
        note = f"median {s['median']:.0f}"
        if y:
            note += f"\n{s['found_by_30']} of {s['runs']} by 30"
        if missing:
            note += f"\n{missing} not found by {cap}"
        ax.text(1.03, y, note, transform=ax.get_yaxis_transform(), va="center",
                fontsize=7.3, color=INK if color == GREY else color, linespacing=1.3)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.tick_params(axis="y", length=0, pad=5)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(2.55, -0.75)
    ax.set_xlim(0, 210)
    ax.set_xticks(range(0, 201, 20))
    ax.set_xlabel("Cars picked before a winner, including the 10 random start cars "
                  "(lower is better)")
    for x, style, text in ((30, "--", "pass mark 30"),
                           (theory["mean"], ":", f"random mean, theory {theory['mean']:.1f}")):
        ax.axvline(x, color=INK, linestyle=style, linewidth=0.8, zorder=1)
        ax.text(x + 1.5, -0.62, text, fontsize=7, va="center")
    save(fig, out, "picking_game.png")


def geometry_split(results, out):
    scores = results / "scores"

    def value(split, model, key):
        return load_json(scores / f"{split}_test_{model}.json")[key]

    names = {"gaussian-process": "Gaussian\nprocess", "transolver": "Transolver",
             "meshgraphnet": "Mesh-\nGraphNet"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.8),
                                      gridspec_kw={"width_ratios": [2, 3]})
    fig.subplots_adjust(left=0.065, right=0.995, top=0.82, bottom=0.14, wspace=0.2)

    def bars(ax, models, values, ymax, title):
        x = np.arange(len(models))
        for split, offset, color, label in (("full", -0.19, BLUE, "Main split, 50 test cars"),
                                            ("geometry", 0.19, ORANGE,
                                             "Out-of-range split, 97 test cars")):
            heights = [values(split, m) for m in models]
            ax.bar(x + offset, heights, 0.36, color=color, label=label)
            for xi, h in zip(x + offset, heights):
                ax.text(xi, h - ymax * 0.015, f"{h:.2f}", ha="center", va="top",
                        fontsize=7, color="white", zorder=4)
        ax.set_xticks(x, [names[m] for m in models])
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, ymax)
        ax.set_title(title, pad=6)

    bars(left, ["transolver", "meshgraphnet"],
         lambda s, m: value(s, m, "pressure_rel_l2_percent"), 19.0, "Pressure error (%)")
    for x, limit in enumerate((8.0, 16.0)):
        left.hlines(limit, x - 0.42, x + 0.42, color=INK, linestyle="--", linewidth=0.8)
        left.text(x - 0.42, limit + 0.25, f"mark {limit:.0f}%", fontsize=7, va="bottom")
    bars(right, ["gaussian-process", "transolver", "meshgraphnet"],
         lambda s, m: value(s, m, "drag_error_counts_vs_published" if m == "gaussian-process"
                            else "drag_error_counts_vs_same_points")["mean_abs"],
         19.0, "Drag error (counts, 1 count = 0.001 Cd)")
    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=2,
               frameon=False, handlelength=1.2)
    save(fig, out, "geometry_split.png")


def cost_front(rows):
    """The best-for-its-cost line: a model is on it if nothing that trains as fast
    or faster has a lower error, to two decimals."""
    front = []
    for point in sorted((float(r["training_hours"]), float(r["drag_error_counts"])) for r in rows):
        if not front or point[1] < front[-1][1]:
            front.append(point)
    return front


def cost_zoom(zoom, rows, front):
    """The models between 2 and 3 counts, each named."""
    ticks = [0.01 / 3600, 1 / 3600, 1 / 60, 1, 24, 1000]
    names = ["0.01 s", "1 s", "1 min", "1 h", "1 day", "1,000 h"]
    zoom.step([h for h, _ in front] + [20000], [e for _, e in front] + [front[-1][1]],
              where="post", color=ORANGE, linewidth=1.3, zorder=2)
    # Name, then where its label goes (hours, counts) and how it is aligned.
    labels = {
        "Quadratic fit (this study)": ("Quadratic fit", 1.7e-6, 2.86, "left"),
        "Gaussian process (this study)": ("Gaussian process", 0.0045, 2.87, "center"),
        "Stochos DIM-GP": ("Stochos DIM-GP", 0.5, 2.93, "center"),
        "Stochos Point Transformer": ("Stochos Point Transformer", 7.34, 2.63, "center"),
        "NVIDIA CANTO": ("NVIDIA CANTO", 700, 2.88, "center"),
        "ISLA with potential flow": ("ISLA with\npotential flow", 17000, 2.53, "right"),
        "GeoTransolver, 10 networks": ("GeoTransolver", 17000, 2.39, "right"),
        "ISLA, 9 networks": ("ISLA", 2000, 2.10, "center"),
        "PhysicsX, 5 networks": ("PhysicsX", 60, 2.34, "right"),
        "Transolver, 5 large networks": ("Transolver, 5 large networks", 60, 2.19, "right"),
    }
    for row in rows:
        x, y = float(row["training_hours"]), float(row["drag_error_counts"])
        if not 2.0 <= y <= 3.0:
            continue
        name, at_x, at_y, side = labels[row["model"]]
        own = row["group"] == "study"
        zoom.scatter(x, y, s=34, color=BLUE if own else GREY, edgecolors="white",
                     linewidths=0.6, zorder=4 if own else 3)
        zoom.annotate(f"{name} {y:.2f}", (x, y), xytext=(at_x, at_y), ha=side, va="center",
                      fontsize=7.5, color=BLUE if own else INK,
                      fontweight="bold" if own else "normal",
                      arrowprops={"arrowstyle": "-", "color": GREY, "linewidth": 0.6,
                                  "shrinkA": 1, "shrinkB": 3})
    zoom.text(3e-4, 2.68, "0.01 s to 359 h: 0.56 counts better", ha="center", va="center",
              fontsize=7.5, color=ORANGE)
    zoom.set_xscale("log")
    zoom.set_xlim(1e-6, 20000)
    zoom.set_xticks(ticks, names)
    zoom.minorticks_off()
    zoom.set_ylim(2.0, 3.0)
    zoom.grid(color=RULE, linewidth=0.6)
    zoom.set_axisbelow(True)
    zoom.set_xlabel("Training time on the hardware each model used (log scale)")
    zoom.set_ylabel("Drag error (counts)")


def training_cost(results, out):
    with open(results / "training_cost.csv") as handle:
        rows = list(csv.DictReader(handle))
    # Where each number sits beside its point, in points of the page.
    offsets = [(-16, -11), (-3, -15), (-22, 1), (13, -9), (4, 11), (-10, 8),
               (0, 9), (0, 9), (0, 9), (0, 9), (0, 9), (0, 9), (-13, 3)]
    height, top = 8.3, 4.6  # inches: the whole figure, and panel A with its list
    fig = plt.figure(figsize=(WIDTH, height))
    ticks = [0.01 / 3600, 1 / 3600, 1 / 60, 1, 24, 1000]
    names = ["0.01 s", "1 s", "1 min", "1 h", "1 day", "1,000 h"]

    def up(fraction):  # a height within panel A's part, as a fraction of the figure
        return (height - top + fraction * top) / height

    def spent(hours):
        if hours < 1e-4:
            return f"{hours * 3600:.2f} s"
        if hours < 0.02:
            return f"{hours * 3600:.0f} s"
        return f"{hours:.0f} h" if hours >= 10 else f"{hours:.1f} h"

    ax = fig.add_axes([0.085, up(0.44), 0.89, 0.51 * top / height])
    fig.text(0.02, up(0.975), "A. All thirteen models", fontsize=9, fontweight="bold")
    front = cost_front(rows)
    ax.step([h for h, _ in front] + [3000], [e for _, e in front] + [front[-1][1]],
            where="post", color=ORANGE, linewidth=1.3, zorder=2)
    ax.text(3e-5, 1.5, "best for its cost (Pareto front)", color=ORANGE, fontsize=7.5)
    for number, (row, offset) in enumerate(zip(rows, offsets), 1):
        x, y = float(row["training_hours"]), float(row["drag_error_counts"])
        own = row["group"] == "study"
        ax.scatter(x, y, s=34, color=BLUE if own else GREY, edgecolors="white",
                   linewidths=0.6, zorder=4 if own else 3)
        ax.annotate(str(number), (x, y), xytext=offset, textcoords="offset points",
                    ha="center", va="center", fontsize=7.5,
                    fontweight="bold" if own else "normal",
                    arrowprops={"arrowstyle": "-", "color": RULE, "linewidth": 0.7,
                                "shrinkA": 4, "shrinkB": 3})
        column, line = divmod(number - 1, 7)
        fig.text(0.02 + 0.51 * column, up(0.305 - 0.040 * line),
                 f"{number}. {row['model'].replace(' (this study)', '')}: {y:.2f}, {spent(x)}",
                 fontsize=7.3, color=BLUE if own else INK,
                 fontweight="bold" if own else "normal")
    ax.set_xscale("log")
    ax.set_xlim(1e-6, 3000)
    ax.set_xticks(ticks, names)
    ax.minorticks_off()
    ax.set_ylim(0, 14.5)
    ax.grid(color=RULE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Training time on the hardware each model used (log scale)")
    ax.set_ylabel("Drag error (counts, lower is better)")
    zoom = fig.add_axes([0.085, 0.083, 0.89, 2.75 / height])
    fig.text(0.02, up(0.0), "B. Zoom: drag error 2 to 3 counts", fontsize=9, fontweight="bold")
    cost_zoom(zoom, rows, front)
    fig.text(0.02, 0.008, "Blue: this study. Grey: public leaderboard. Orange: best for its cost. "
             "Times on different hardware show scale only.", fontsize=7, color=MUTED)
    save(fig, out, "training_cost.png")
    if FORMAT == "pdf":  # the zoom alone, for the paper
        fig = plt.figure(figsize=(WIDTH, 3.0))
        cost_zoom(fig.add_axes([0.085, 0.145, 0.89, 0.835]), rows, front)
        save(fig, out, "training_cost_zoom.png")


LIST_NAMES = {"full": "full", "medium": "medium", "scarce": "scarce",
              "super_scarce": "super scarce", "geometry": "geometry", "high_drag": "high drag",
              "low_drag": "low drag", "rear_separation": "rear separation",
              "image_wake": "image wake"}


def lists_overview(results, out):
    """The Gaussian process beside every leaderboard entry on 24 official lists."""
    import summarize
    rows = summarize.list_rows(summarize.leaderboard())
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.95))
    fig.subplots_adjust(left=0.165, right=0.99, top=0.82, bottom=0.145, wspace=0.62)
    for ax, title in zip(axes, ("DrivAerML", "AhmedML", "WindsorML")):
        mine = [r for r in rows if r["data"] == title]
        for y, r in enumerate(mine):
            ax.hlines(y, r["entries"][0], r["entries"][-1], color=RULE, linewidth=0.9, zorder=1)
            ax.scatter(r["entries"], [y] * len(r["entries"]), s=11, color=GREY, linewidths=0,
                       alpha=0.75, zorder=2)
            ax.vlines(r["median"], y - 0.3, y + 0.3, color=INK, linewidth=1.3, zorder=3)
            ax.scatter(r["error"], y, s=30, color=BLUE, edgecolors="white", linewidths=0.6,
                       zorder=4)
        ax.set_yticks(range(len(mine)), [f"{LIST_NAMES[r['list']]}, {r['train']}" for r in mine])
        ax.set_ylim(len(mine) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.set_xscale("log")
        ax.set_xlim(1.7, 130)
        ax.set_xticks([2, 5, 10, 20, 50, 100], ["2", "5", "10", "20", "50", "100"])
        ax.minorticks_off()
        ax.grid(axis="x", color=RULE, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.set_title(title, pad=5, fontweight="bold")
    fig.text(0.58, 0.02, "Mean drag error in counts, log scale (lower is better)", fontsize=8,
             ha="center")
    for x, marker, size, color, text in ((0.012, "o", 30, BLUE, "Gaussian process (this study)"),
                                         (0.312, "o", 13, GREY, "leaderboard entry"),
                                         (0.492, "|", 60, INK, "middle (median) entry")):
        fig.add_artist(plt.Line2D([x], [0.965], marker=marker, markersize=size ** 0.5, color=color,
                                  linestyle="none", markeredgewidth=1.3 if marker == "|" else 0))
        fig.text(x + 0.014, 0.965, text, fontsize=7.5, va="center")
    fig.text(0.995, 0.965, "labels: list, training cars", fontsize=7.5, va="center", ha="right",
             color=MUTED)
    save(fig, out, "lists_overview.png")


def predicted_drag(results, out):
    """Predicted against published drag on each main test list, two simple models."""
    import summarize
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.75))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.80, bottom=0.17, wspace=0.27)
    for ax, (prefix, title, _) in zip(axes, summarize.DATASETS.values()):
        shown = []
        for model, color, marker in (("linear", ORANGE, "s"), ("gaussian-process", BLUE, "o")):
            name = f"{prefix}full_test_{model}"
            predicted, true, _ = summarize.drags(name)
            ax.scatter(true, predicted, s=13, color=color, marker=marker, linewidths=0, alpha=0.85)
            ax.text(0.04, 0.955 if model == "linear" else 0.875,
                    f"explains {100 * summarize.explained(name):.0f}%", color=color,
                    transform=ax.transAxes, fontsize=7.5, va="top")
            shown += [predicted, true]
        low, high = np.min(shown) - 8, np.max(shown) + 8
        ax.plot([low, high], [low, high], color=INK, linewidth=0.7, zorder=0)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal")
        ax.xaxis.set_major_locator(plt.MultipleLocator(50))
        ax.yaxis.set_major_locator(plt.MultipleLocator(50))
        ax.set_title(title, pad=5, fontweight="bold")
        ax.grid(color=RULE, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Predicted drag (counts)")
    axes[1].set_xlabel("Published drag of each test car (counts)")
    for x, marker, color, text in ((0.012, "s", ORANGE, "straight-line fit"),
                                   (0.20, "o", BLUE, "Gaussian process")):
        fig.add_artist(plt.Line2D([x], [0.965], marker=marker, markersize=4.5, color=color,
                                  linestyle="none", markeredgewidth=0))
        fig.text(x + 0.014, 0.965, text, fontsize=7.5, va="center")
    fig.text(0.99, 0.965, "on the black line, the prediction is exact", fontsize=7.5,
             va="center", ha="right", color=MUTED)
    save(fig, out, "predicted_drag.png")


def picking_more(results, out):
    """Share of 200 starts that have found a winner, against cars picked."""
    import summarize
    games = summarize.picks()
    styles = {"improvement": (BLUE, "-", "Gaussian process, Expected Improvement"),
              "line": (ORANGE, "-", "straight-line fit, lowest predicted"),
              "forest": ("#5b8c5a", "-", "random forest, lowest predicted"),
              "fingerprint": (BLUE, ":", "Gaussian process on the shape fingerprint")}
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.6), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.75, bottom=0.165, wspace=0.09)
    counts = np.arange(0, 61)
    for ax, (data, title) in zip(axes, (("drivaerml", "DrivAerML"), ("ahmedml", "AhmedML"),
                                        ("windsorml-complete", "WindsorML"))):
        game = games[data]
        ax.plot(counts, [100 * summarize.blind_by(game["pool_cars"], c) for c in counts],
                color=GREY, linewidth=1.3, linestyle="--", label="blind picking, exact")
        for name, (color, line, label) in styles.items():
            if name not in game["pickers"]:
                continue
            cars = np.array([np.inf if c is None else c for c in game["pickers"][name]["cars"]])
            ax.plot(counts, [100 * (cars <= c).mean() for c in counts], color=color,
                    linestyle=line, linewidth=1.4, label=label)
        ax.axvline(game["mark"], color=INK, linewidth=0.7, linestyle=(0, (4, 3)))
        ax.text(game["mark"] + 1, 3, f"mark {game['mark']}", fontsize=7)
        ax.set_title(f"{title}, {game['pool_cars']} cars", pad=5)
        ax.set_xlim(0, 60)
        ax.set_ylim(0, 102)
        ax.set_xticks(range(0, 61, 10))
        ax.grid(color=RULE, linewidth=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Starts with a winner (%)")
    axes[1].set_xlabel("Cars picked, including the 10 random start cars")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [1, 2, 3, 4, 0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left",
               bbox_to_anchor=(0.0, 1.015), ncol=2, frameon=False, handlelength=2.0,
               columnspacing=1.6, labelspacing=0.3)
    save(fig, out, "picking_more.png")


class Tables:
    def __init__(self, data):
        path = data / "manifest.json"
        self.manifest = load_json(path if path.exists() else data / "splits/manifest.json")
        with open(data / "force_mom_constref_all.csv") as handle:
            self.drag = {int(r["run"]): float(r["cd"]) * 1000 for r in csv.DictReader(handle)}
        with open(data / "geo_parameters_all.csv") as handle:
            rows = csv.DictReader(handle, skipinitialspace=True)
            self.design = {int(r["Run"]): {k: float(v) for k, v in r.items() if k != "Run"}
                           for r in rows}

    def runs(self, split):
        return sorted(int(name.split("_")[1]) for name in self.manifest[split])


def split_traps(tables, out):
    fig = plt.figure(figsize=(WIDTH, 3.35))
    top = fig.add_axes([0.2, 0.47, 0.775, 0.43])
    rows = [("full_train", "All 400 training cars", GREY, 6),
            ("medium_train", "Official 133-car set", BLUE, 8),
            ("scarce_train", "Official 67-car set", BLUE, 10),
            ("super_scarce_train", "Official 11-car set", BLUE, 16)]
    rng = np.random.default_rng(1)
    for y, (split, _, color, size) in enumerate(rows):
        values = [tables.drag[r] for r in tables.runs(split)]
        top.scatter(values, y + rng.uniform(-0.18, 0.18, len(values)), s=size, color=color,
                    alpha=0.8, linewidths=0)
    top.set_yticks(range(4), [r[1] for r in rows])
    top.invert_yaxis()
    top.tick_params(axis="y", length=0)
    top.spines["left"].set_visible(False)
    top.set_xlim(200, 366)
    top.set_xlabel("Published drag (counts, 1 count = 0.001 Cd)")
    fig.text(0.01, 0.965, "A. The smaller official training sets are not random",
             fontsize=9, fontweight="bold", va="center")

    test = set(tables.runs("geometry_test"))
    seen = len(test & set(tables.runs("full_train")))
    bottom = fig.add_axes([0.2, 0.05, 0.775, 0.14])
    bottom.barh(0, seen, color=BLUE)
    bottom.barh(0, len(test) - seen, left=seen, color=RULE)
    bottom.text(seen / 2, 0, f"{seen} also in the main training set", ha="center",
                va="center", color="white", fontsize=7.5)
    bottom.text(seen + (len(test) - seen) / 2, 0, f"{len(test) - seen} not", ha="center",
                va="center", fontsize=7.5)
    bottom.set_xlim(0, len(test))
    bottom.axis("off")
    fig.text(0.19, 0.12, f"{len(test)} out-of-range\ntest cars", ha="right", va="center",
             fontsize=7.5)
    fig.text(0.01, 0.245, "B. A model trained on the main split has seen most out-of-range "
             "test cars", fontsize=9, fontweight="bold", va="center")
    save(fig, out, "split_traps.png")


def surface_pressure(cars, out):
    from render import load_car, render_view
    car = load_car(cars, 419, pressure=True)
    cp = car["pressure"] / (0.5 * U_INF * U_INF)
    norm = TwoSlopeNorm(vmin=-1.2, vcenter=0.0, vmax=1.0)
    rgb = PRESSURE(norm(np.clip(cp, -1.2, 1.0)))[:, :3]
    image = render_view(car["position"], car["normal"], rgb, phi_deg=45, elev_deg=12,
                        width=1500, shade=0.10)
    height = WIDTH * image.height / image.width
    total = height + 0.62
    fig = plt.figure(figsize=(WIDTH, total))
    ax = fig.add_axes([0, 0.62 / total, 1, height / total])
    ax.imshow(image)
    ax.set_axis_off()
    bar = fig.add_axes([0.2, 0.43 / total, 0.6, 0.1 / total])
    colorbar = fig.colorbar(ScalarMappable(norm=norm, cmap=PRESSURE), cax=bar,
                            orientation="horizontal", extend="both",
                            ticks=[-1.2, -0.8, -0.4, 0.0, 0.5, 1.0])
    colorbar.outline.set_linewidth(0.5)
    colorbar.set_label("Pressure coefficient Cp (no units): blue is suction, "
                       "orange is higher pressure", labelpad=3)
    print(f"run_419 Cp range {cp.min():.2f} to {cp.max():.2f}")
    save(fig, out, "surface_pressure.png")


def shape_comparison(cars, tables, out):
    from render import load_car, render_view
    runs = [419, 293, 439]
    loaded = {r: load_car(cars, r) for r in runs}
    points = np.vstack([loaded[r]["position"] for r in runs])
    limits = (points[:, 0].min() - 0.06, points[:, 0].max() + 0.06,
              points[:, 2].min() - 0.04, points[:, 2].max() + 0.04)
    images = {}
    for r in runs:
        position = loaded[r]["position"]
        grey = np.tile([0.72, 0.73, 0.74], (len(position), 1))
        images[r] = render_view(position, loaded[r]["normal"], grey, phi_deg=0, elev_deg=0,
                                width=1300, shade=0.42,
                                light=(-0.2, -0.8, 0.55), limits=limits)

    def change(run, name, more, less):
        value = tables.design[run][name]
        return f"{abs(value):.0f} mm {more if value > 0 else less}"

    lowest = min(tables.runs("full_train"), key=tables.drag.get)
    highest = max(tables.runs("full_train"), key=tables.drag.get)
    assert (lowest, highest) == (419, 439)
    labels = {
        419: ("lowest drag of the 400",
              [change(419, "Vehicle_Length", "longer", "shorter"),
               change(419, "Vehicle_Width", "wider", "narrower"),
               change(419, "Vehicle_Height", "taller", "lower")]),
        293: ("middle of the range",
              [change(293, "Vehicle_Length", "longer", "shorter"),
               change(293, "Vehicle_Height", "taller", "lower"),
               "rear overhang " + change(293, "Rear_Overhang", "longer", "shorter")]),
        439: ("highest drag of the 400",
              [change(439, "Vehicle_Height", "taller", "lower"),
               "front overhang " + change(439, "Front_Overhang", "longer", "shorter"),
               "rear overhang " + change(439, "Rear_Overhang", "longer", "shorter")]),
    }
    image_height = WIDTH * images[419].height / images[419].width
    panel = image_height + 0.34
    total = 3 * panel + 0.2
    fig = plt.figure(figsize=(WIDTH, total))
    for i, r in enumerate(runs):
        bottom = total - (i + 1) * panel
        ax = fig.add_axes([0, bottom / total, 1, image_height / total])
        ax.imshow(images[r])
        ax.set_axis_off()
        note, changes = labels[r]
        fig.text(0.01, (bottom + image_height + 0.23) / total,
                 f"run_{r}: {tables.drag[r]:.0f} drag counts, {note}",
                 fontsize=9, fontweight="bold", va="center")
        fig.text(0.01, (bottom + image_height + 0.07) / total, ", ".join(changes),
                 fontsize=7.5, va="center")
    scale = fig.add_axes([0, 0, 1, 0.2 / total])
    scale.set_xlim(limits[0], limits[1])
    scale.set_ylim(0, 1)
    scale.axis("off")
    scale.plot([limits[0] + 0.1, limits[0] + 1.1], [0.8, 0.8], color=INK, linewidth=1.5)
    scale.text(limits[0] + 0.6, 0.62, "1 m", ha="center", va="top", fontsize=7.5)
    save(fig, out, "shape_comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--cars-dir", type=Path)
    parser.add_argument("--results", type=Path, default=REPO / "results")
    parser.add_argument("--out", type=Path, default=REPO / "results/figures")
    parser.add_argument("--format", choices=["png", "pdf"], default="png")
    args = parser.parse_args()
    global FORMAT
    FORMAT = args.format
    args.out.mkdir(parents=True, exist_ok=True)

    pipeline(args.results, args.out)
    picking_game_steps(args.results, args.out)
    picking_game(args.results, args.out)
    geometry_split(args.results, args.out)
    training_cost(args.results, args.out)
    lists_overview(args.results, args.out)
    predicted_drag(args.results, args.out)
    picking_more(args.results, args.out)
    if args.data_dir:
        tables = Tables(args.data_dir)
        cars = args.cars_dir or args.data_dir
        split_traps(tables, args.out)
        if FORMAT == "pdf":
            return
        surface_pressure(cars, args.out)
        shape_comparison(cars, tables, args.out)


if __name__ == "__main__":
    main()
