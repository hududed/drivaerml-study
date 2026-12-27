#!/usr/bin/env python3
"""Turn the saved scores into tables. Nothing is trained or scored here.

    python3 scripts/summarize.py

Reads results/ and writes results/more_models.md, results/repeats.md, and the
tables and numbers that paper/main.tex reads from paper/generated/. Needs numpy.
"""

import csv
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
SCORES = RESULTS / "scores"
TEX = REPO / "paper/generated"

SHARED = ["full", "medium", "scarce", "super_scarce", "geometry", "high_drag", "low_drag"]
# Score-file prefix, name, the lists, and the key in the leaderboard files.
DATASETS = {
    "drivaerml": ("", "DrivAerML", SHARED + ["rear_separation"]),
    "ahmedml": ("ahmedml_", "AhmedML", SHARED + ["image_wake"]),
    "windsorml-complete": ("windsorml-complete_", "WindsorML", SHARED + ["image_wake"]),
}
MODELS = {"gaussian-process": "Gaussian process", "quadratic": "Quadratic fit",
          "linear": "Straight-line fit", "random-forest": "Random forest",
          "nearest-neighbours": "Nearest neighbours"}
PICKERS = {"improvement": "Gaussian process, Expected Improvement",
           "lowest": "Gaussian process, lowest predicted",
           "line": "Straight-line fit, lowest predicted",
           "forest": "Random forest, lowest predicted",
           "fingerprint": "Gaussian process on the shape fingerprint"}
NETS = {"transolver": "Transolver", "meshgraphnet": "MeshGraphNet"}
UNMARKED = {("drivaerml", "full"), ("drivaerml", "geometry")}  # no mark was set on these


def load(path):
    return json.loads(path.read_text())


def score(name):
    return load(SCORES / f"{name}.json")


def published_error(name):
    return score(name)["drag_error_counts_vs_published"]["mean_abs"]


def drags(name):
    cars = sorted(score(name)["cars"], key=lambda c: c["run"])
    return (1000 * np.array([c["cd"] for c in cars]),
            1000 * np.array([c["cd_published"] for c in cars]), [c["run"] for c in cars])


def explained(name):
    predicted, true, _ = drags(name)
    return 1 - ((predicted - true) ** 2).sum() / ((true - true.mean()) ** 2).sum()


def gap_range(first, second, draws=10000):
    """Mean of first minus second over the same cars, and its 95% range."""
    gap = np.asarray(first) - np.asarray(second)
    rng = np.random.default_rng(0)
    means = gap[rng.integers(0, len(gap), size=(draws, len(gap)))].mean(1)
    return float(gap.mean()), *(float(v) for v in np.percentile(means, [2.5, 97.5]))


def leaderboard():
    ours = load(RESULTS / "leaderboard_drivaerml.json")["lists"]
    others = load(RESULTS / "leaderboard_other_datasets.json")["lists"]
    boards = {("drivaerml", name): v for name, v in ours.items()}
    for key, v in others.items():
        data, name = key.split("/")
        boards[("windsorml-complete" if data == "windsorml" else data, name)] = v
    return boards


def mean_spread(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else float("nan")


def list_rows(boards):
    """The Gaussian process on all 24 lists beside the leaderboard."""
    rows = []
    for data, (prefix, title, lists) in DATASETS.items():
        for name in lists:
            result, board = score(f"{prefix}{name}_test_gaussian-process"), boards[(data, name)]
            error = result["drag_error_counts_vs_published"]["mean_abs"]
            entries = [v for k, v in board["errors"].items() if "canto-drivaerml" not in k]
            marked = (data, name) not in UNMARKED
            row = {"data": title, "list": name, "test": result["number_of_cars"],
                   "train": result.get("train_cars", {"full": 400, "geometry": 339}.get(name)),
                   "error": error, "median": board["median"], "entries": sorted(entries),
                   "mark": board["median"] + 0.5 if marked else None,
                   "passed": error <= board["median"] + 0.5 if marked else None,
                   "place": 1 + sum(v < error for v in entries), "of": len(entries) + 1}
            if data == "windsorml-complete":
                row["first"] = published_error(f"windsorml_{name}_test_gaussian-process")
            if "truth" in board:
                predicted, _, runs = drags(f"{prefix}{name}_test_gaussian-process")
                true = 1000 * np.array([board["truth"][str(n)] for n in runs])
                row["against_leaderboard_truth"] = float(np.abs(predicted - true).mean())
            rows.append(row)
    return rows


def repeats():
    """The five trainings of each network: seed 0 is the first run."""
    out = {}
    for net in NETS:
        runs = {0: score(f"full_test_{net}")}
        for seed in range(1, 5):
            path = SCORES / f"full_test_{net}-seed{seed}.json"
            if path.exists():
                runs[seed] = load(path)
        columns = {
            "pressure": [r["pressure_rel_l2_percent"] for r in runs.values()],
            "friction": [r["friction_rel_l2_percent"] for r in runs.values()],
            "same": [r["drag_error_counts_vs_same_points"]["mean_abs"] for r in runs.values()],
            "published": [r["drag_error_counts_vs_published"]["mean_abs"] for r in runs.values()],
        }
        cars = [sorted(r["cars"], key=lambda c: c["run"]) for r in runs.values()]
        average = np.mean([[c["cd"] for c in run] for run in cars], axis=0)
        out[net] = {"seeds": list(runs), "columns": columns, "average_of_all": {
            "same": 1000 * float(np.abs(average - [c["cd_points"] for c in cars[0]]).mean()),
            "published": 1000 * float(np.abs(average - [c["cd_published"] for c in cars[0]]).mean())}}
    return out


def markdown_table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + [
        "| " + " | ".join(str(v) for v in row) + " |" for row in rows]


def picks():
    games = load(RESULTS / "picking_more.json")["datasets"]
    complete = load(RESULTS / "picking_more_windsorml.json")["datasets"]["windsorml-complete"]
    return {"drivaerml": games["drivaerml"], "ahmedml": games["ahmedml"],
            "windsorml-complete": complete, "windsorml": games["windsorml"]}


def write_more_models(rows, games):
    marked = [r for r in rows if r["mark"] is not None]
    passes = {d: (sum(r["passed"] for r in marked if r["data"] == d),
                  sum(1 for r in marked if r["data"] == d)) for d in ("AhmedML", "WindsorML")}
    base = np.abs(np.subtract(*drags("full_test_gaussian-process")[:2]))
    gaps = {m: gap_range(np.abs(np.subtract(*drags(f"full_test_{m}")[:2])), base)
            for m in MODELS if m != "gaussian-process"}
    lines = [
        "# Two more datasets, more simple models, more picking starts (26 Dec 2026)", "",
        "Read time for the first part: about 2 minutes.", "", "## The answer", "",
        "**The simple model's close result on DrivAerML does not carry over to two simpler car "
        f"shapes. It passes its mark on {passes['AhmedML'][0]} of {passes['AhmedML'][1]} lists of "
        f"AhmedML and {passes['WindsorML'][0]} of {passes['WindsorML'][1]} lists of WindsorML. "
        "Picking the next car still works on all three datasets, and almost any simple model "
        "does it.**", "",
        "- **On DrivAerML the Gaussian process is not special.** A quadratic fit, which trains in "
        f"about 0.01 seconds, has {published_error('full_test_quadratic'):.2f} counts of error on "
        f"the 50 test cars against {published_error('full_test_gaussian-process'):.2f}.",
        "- **Why the datasets differ.** On DrivAerML a plain straight-line fit already explains "
        f"{100 * explained('full_test_linear'):.0f}% of the differences in drag between test cars. "
        f"On AhmedML it explains {100 * explained('ahmedml_full_test_linear'):.0f}% and on "
        f"WindsorML {100 * explained('windsorml-complete_full_test_linear'):.0f}%. The less drag "
        "follows the design numbers in a straight line, the further the simple model falls "
        "behind the networks, which learn from the whole surface.",
        "- **Picking.** From 200 new random starts, one of the five lowest-drag cars is found "
        f"after a median of {games['drivaerml']['pickers']['improvement']['summary']['median']:.0f}, "
        f"{games['ahmedml']['pickers']['improvement']['summary']['median']:.0f} and "
        f"{games['windsorml-complete']['pickers']['improvement']['summary']['median']:.0f} cars on "
        "the three datasets, against 52, 52 and 36 for blind picking. All three pass. The "
        "median of a straight-line fit is as low or lower, though on WindsorML it takes longer "
        "from the harder starts (143 of 200 done by 30 cars, against 167).",
        "", "![Predicted against published drag on three datasets](figures/predicted_drag.png)", "",
        "*Every car of each main test list. The closer to the black line, the better. Published "
        "drag is from DrivAerML, AhmedML and WindsorML (Ashton and others, 2024), and this chart "
        "keeps their licence, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*",
        "", "The rules and marks were committed in [PASS_MARKS.md](../PASS_MARKS.md) before any of "
        "these scores.", "",
        "**One correction.** WindsorML was scored twice. Its summary table leaves out one of the "
        "seven design numbers, which we found after the first scores. Both sets are below; the "
        "simple model misses all eight marks either way.", "", "---", "", "## The Gaussian process on 24 lists",
        "", "Mean absolute drag error in counts (0.001 of Cd), lower is better. The mark is 0.5 "
        "counts above the median leaderboard entry. No mark was set on DrivAerML's `full` and "
        "`geometry` lists. Place counts the Gaussian process among the entries.", ""]
    lines += markdown_table(
        ["Dataset", "List", "Training cars", "Test cars", "Gaussian process", "Leaderboard median",
         "Mark: at most", "Result", "Place"],
        [[r["data"], r["list"], r["train"], r["test"],
          f"{r['error']:.2f}" + (f" (first score {r['first']:.2f})" if "first" in r else ""),
          f"{r['median']:.2f}", "-" if r["mark"] is None else f"{r['mark']:.2f}",
          "-" if r["mark"] is None else ("pass" if r["passed"] else "**miss**"),
          f"{r['place']} of {r['of']}"] for r in rows])
    windsor = [r for r in rows if r["data"] == "WindsorML"]
    lines += ["", "On WindsorML the leaderboard scores its entries against drag added up from the "
              "surface data, not the published drag. Against that drag the Gaussian process has "
              + ", ".join(f"{r['against_leaderboard_truth']:.2f} ({r['list']})" for r in windsor)
              + " counts, which changes no result.", "",
              "## Five simple models on every list", ""]
    table = []
    for data, (prefix, title, lists) in DATASETS.items():
        for name in lists:
            values = [published_error(f"{prefix}{name}_test_{m}") for m in MODELS]
            table.append([title, name] + [f"**{v:.2f}**" if v == min(values) else f"{v:.2f}"
                                          for v in values])
    lines += markdown_table(["Dataset", "List"] + list(MODELS.values()), table)
    lines += ["", "The lowest error in each row is bold. WindsorML's first scores, without the "
              "missing column, are in `scores/windsorml_*`.", "",
              "On DrivAerML's main list, each model's error minus the Gaussian process's, with the "
              "95% range from redrawing the 50 test cars 10,000 times:", ""]
    predicted, true, runs = drags("full_test_gaussian-process")
    best = load(RESULTS / "leaderboard_drivaerml.json")["best_entry_full"]["cd"]
    lead = gap_range(np.abs(predicted - true),
                     np.abs(1000 * np.array([best[str(n)] for n in runs]) - true))
    lines += [f"- {MODELS[m]}: {g[0]:+.2f} (from {g[1]:+.2f} to {g[2]:+.2f})"
              + (", level" if g[1] <= 0 <= g[2] else ", clearly worse") for m, g in gaps.items()]
    swing = load(RESULTS / "few_cars.json")["sizes"]["11"]
    spread = {m: "{:.1f} to {:.1f}".format(*swing[m]["middle_90"]) for m in ("gaussian-process", "linear")}
    lines += ["", "The `super_scarce` rows say little about the models, because the result depends on "
              "which few cars are used. Over 100 random draws of 11 of DrivAerML's 400 training cars, "
              "scored on the training cars left over, the Gaussian process has a median of "
              f"{swing['gaussian-process']['median']:.1f} counts (middle 90%: "
              f"{spread['gaussian-process']}) and the straight-line fit {swing['linear']['median']:.1f} "
              f"({spread['linear']}). This check was not planned in advance ([few_cars.json](few_cars.json))."]
    lines += ["", f"The best leaderboard entry (five large Transolvers, 2.19 counts) leads the Gaussian "
              f"process by {lead[0]:.2f} counts, with a range from {lead[1]:.2f} to {lead[2]:.2f}.",
              "", "## The picking game from 200 new starts", "",
              "Cars picked before the first of the five lowest-drag cars is found. The range is "
              "the median's, from redrawing the 200 starts. Blind picking is worked out exactly.", ""]
    table = []
    names = {"drivaerml": "DrivAerML, 400 cars", "ahmedml": "AhmedML, 399 cars",
             "windsorml-complete": "WindsorML, 276 cars",
             "windsorml": "WindsorML, first run, a design number missing"}
    for data, game in games.items():
        for picker, found in game["pickers"].items():
            s = found["summary"]
            table.append([names[data], PICKERS[picker], f"{s['median']:.0f}",
                          f"{s['median_95'][0]:.0f} to {s['median_95'][1]:.0f}", game["mark"],
                          f"{s['found_by_mark']} of {s['runs']}"])
        blind = game["random_theory"]
        table.append([names[data], "Blind picking", blind["median"], "-", game["mark"],
                      f"{100 * blind_by(game['pool_cars'], game['mark']):.0f} in 100"])
    lines += markdown_table(["Pool", "Picker", "Median cars", "95% range", "Mark",
                             "Starts that find one by the mark"], table)
    lines += ["", "Only the first picker has a mark, and it passes on all three datasets. On "
              "WindsorML the range of its median reaches past the mark of 20, so that pass is "
              "narrow. The shape fingerprint's median here is 24; its recorded result in the first "
              "game, from 20 starts, stays 35."]
    (RESULTS / "more_models.md").write_text("\n".join(lines) + "\n")
    return passes, gaps


def blind_by(pool, count, winners=5):
    miss = 1.0
    for i in range(winners):
        miss *= (pool - count - i) / (pool - i)
    return 1 - miss


def write_repeats(found):
    count = min(len(v["seeds"]) for v in found.values())
    count = {5: "five"}.get(count, count)
    lines = ["# Each neural model trained five times (26 Dec 2026)", "",
             "Read time: about 1 minute.", "", "## The answer", ""]
    text = []
    for net, v in found.items():
        c = {k: mean_spread(x) for k, x in v["columns"].items()}
        text.append(f"{NETS[net]} has a pressure error of {c['pressure'][0]:.2f}% (spread "
                    f"{c['pressure'][1]:.2f}) and a drag error of {c['same'][0]:.2f} counts (spread "
                    f"{c['same'][1]:.2f}) on the same points")
    lines += [f"**Over {count} trainings that differ only in their random seed, " + "; ".join(text)
              + ". No run of either network passes its drag mark, the Gaussian process's 2.76 counts.**"
              if all(min(v["columns"]["same"]) >= 2.757 for v in found.values()) else
              f"**Over {count} trainings that differ only in their random seed, " + "; ".join(text)
              + ".**", "",
              "The spread is the standard deviation over the runs. The rule was committed in "
              "[PASS_MARKS.md](../PASS_MARKS.md) before the first repeat ran. The recorded pass or "
              "fail of the first run (seed 0) does not change.", ""]
    if all(v["columns"]["same"][0] == min(v["columns"]["same"]) for v in found.values()):
        lines += ["**The first run was a lucky one.** For both networks it has the lowest drag error on "
                  "the same points of all the runs, so one training alone made them look slightly "
                  "better than they are.", ""]
    for net, v in found.items():
        c = v["columns"]
        limit = 8.0 if net == "transolver" else 16.0
        good = [p <= limit if net == "transolver" else p < limit for p in c["pressure"]]
        rows = [[seed, f"{c['pressure'][i]:.2f}%", f"{c['friction'][i]:.2f}%",
                 f"{c['same'][i]:.2f}", f"{c['published'][i]:.2f}"]
                for i, seed in enumerate(v["seeds"])]
        rows.append(["**mean**"] + [f"**{mean_spread(c[k])[0]:.2f}{u}**" for k, u in
                                    (("pressure", "%"), ("friction", "%"), ("same", ""), ("published", ""))])
        rows.append(["spread"] + [f"{mean_spread(c[k])[1]:.2f}" for k in
                                  ("pressure", "friction", "same", "published")])
        a = v["average_of_all"]
        rows.append(["average of the runs' predictions", "-", "-", f"{a['same']:.2f}",
                     f"{a['published']:.2f}"])
        lines += [f"## {NETS[net]}", ""]
        lines += markdown_table(["Seed", "Pressure error", "Wall friction error",
                                 "Drag error, same points", "Drag error, published"], rows)
        lines += ["", f"{sum(good)} of {len(good)} runs pass the pressure mark; "
                  f"{sum(s < 2.757 for s in c['same'])} of {len(good)} pass the drag mark "
                  "(under 2.76).", ""]
    (RESULTS / "repeats.md").write_text("\n".join(lines).rstrip("\n") + "\n")


def duration(hours):
    seconds = 3600 * hours
    if seconds < 1:
        return f"{seconds:.2f} s"
    if seconds < 60:
        return f"{seconds:.0f} s"
    return f"{hours:.0f} h" if hours >= 10 else f"{hours:.1f} h"


def tex_escape(text):
    return str(text).replace("_", r"\_").replace("%", r"\%")


def tex_table(name, spec, header, rows):
    """A booktabs table body. A row given as None is a thin rule."""
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [r"\midrule" if row is None else " & ".join(str(v) for v in row) + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TEX / f"{name}.tex").write_text("\n".join(lines) + "\n")


def write_tex(rows, games, found, passes, gaps):
    TEX.mkdir(parents=True, exist_ok=True)
    listed, last = [], None
    for r in rows:
        if last and r["data"] != last:
            listed.append(None)
        listed.append([r["data"] if r["data"] != last else "", tex_escape(r["list"]), r["train"],
                       r["test"], f"{r['error']:.2f}", f"{r['first']:.2f}" if "first" in r else "",
                       f"{r['entries'][0]:.2f}", f"{r['median']:.2f}",
                       "--" if r["mark"] is None else f"{r['mark']:.2f}",
                       "--" if r["mark"] is None else ("pass" if r["passed"] else r"\textbf{miss}"),
                       f"{r['place']} of {r['of']}"])
        last = r["data"]
    tex_table("lists", "llrrrrrrrll", ["Dataset", "List", "Train", "Test", "GP", "First score",
              "Best entry", "Median", "Mark", "Result", "Place"], listed)

    simple = []
    for i, (data, (prefix, title, lists)) in enumerate(DATASETS.items()):
        if i:
            simple.append(None)
        for j, name in enumerate(lists):
            values = [published_error(f"{prefix}{name}_test_{m}") for m in MODELS]
            simple.append([title if not j else "", tex_escape(name)] +
                          [rf"\textbf{{{v:.2f}}}" if v == min(values) else f"{v:.2f}" for v in values])
    tex_table("simple", "llrrrrr", ["Dataset", "List", "Gaussian process", "Quadratic", "Line",
                                    "Random forest", "Nearest neighbours"], simple)

    main = []
    for m, title in MODELS.items():
        cells = [title]
        for prefix, _, _ in DATASETS.values():
            cells += [f"{published_error(f'{prefix}full_test_{m}'):.2f}",
                      f"{explained(f'{prefix}full_test_{m}'):.2f}"]
        g = gaps.get(m)
        cells.append("--" if g is None else f"${g[0]:+.2f}$ (${g[1]:+.2f}$ to ${g[2]:+.2f}$)")
        main.append(cells)
    tex_table("simple_main", "lrrrrrrl",
              ["", r"\multicolumn{2}{c}{DrivAerML}", r"\multicolumn{2}{c}{AhmedML}",
               r"\multicolumn{2}{c}{WindsorML}", r"DrivAerML error minus \\ Model & Error & $R^2$ & "
               r"Error & $R^2$ & Error & $R^2$ & the GP's (95\% range)"], main)

    picked = []
    titles = {"drivaerml": "DrivAerML (400)", "ahmedml": "AhmedML (399)",
              "windsorml-complete": "WindsorML (276)"}
    for data, title in titles.items():
        game = games[data]
        if picked:
            picked.append(None)
        for i, (picker, v) in enumerate(game["pickers"].items()):
            s = v["summary"]
            picked.append([title if not i else "", PICKERS[picker], f"{s['median']:.0f}",
                           f"{s['median_95'][0]:.0f} to {s['median_95'][1]:.0f}",
                           f"{s['found_by_mark']} of {s['runs']}"])
        picked.append(["", "Blind picking, exact", game["random_theory"]["median"], "--",
                       f"{100 * blind_by(game['pool_cars'], game['mark']):.0f} in 100"])
    tex_table("picking", "llrlr", ["Pool (cars)", "Picker", "Median", r"95\% range",
                                   "Found by the mark"], picked)

    runs = []
    for net, v in found.items():
        c = v["columns"]
        if runs:
            runs.append(None)
        for i, seed in enumerate(v["seeds"]):
            runs.append([NETS[net] if not i else "", f"seed {seed}" + (" (first run)" if not i else "")]
                        + [f"{c[k][i]:.2f}" for k in ("pressure", "friction", "same", "published")])
        runs.append(["", r"\textbf{mean $\pm$ spread}"] + [
            rf"\textbf{{{mean_spread(c[k])[0]:.2f} $\pm$ {mean_spread(c[k])[1]:.2f}}}"
            for k in ("pressure", "friction", "same", "published")])
        runs.append(["", "average prediction", "--", "--",
                     f"{v['average_of_all']['same']:.2f}", f"{v['average_of_all']['published']:.2f}"])
    tex_table("repeats", "llrrrr", ["Model", "Run", r"Pressure (\%)", r"Friction (\%)",
                                    "Drag, same points", "Drag, published"], runs)

    tried = load(RESULTS / "gp_candidates.json")
    listed = [[tex_escape(c["title"]).replace("Matern", r"Mat\'ern"), f"{c['cross_validation_400']:.3f}",
               f"{c['validation_34']:.3f}", f"{c['held_out_434']:.3f}"]
              for c in tried["candidates"].values()]
    chosen = list(tried["candidates"]).index(tried["chosen"])
    listed[chosen] = [rf"\textbf{{{v}}}" for v in listed[chosen]]
    tex_table("candidates", "lrrr", ["Model", "10-fold, 400 cars", "Validation, 34 cars",
                                     "All 434"], listed)

    with open(RESULTS / "training_cost.csv") as handle:
        costs = sorted(csv.DictReader(handle), key=lambda r: float(r["drag_error_counts"]))
    tex_table("cost", "llrr", ["Model", "Source", "Drag error (counts)", "Training time"],
              [[r["model"].replace(" (this study)", ""),
                "this study" if r["group"] == "study" else "leaderboard",
                r["drag_error_counts"], duration(float(r["training_hours"]))] for r in costs])

    numbers = {"Runs": min(len(v["seeds"]) for v in found.values()),
               "AhmedPasses": passes["AhmedML"][0], "WindsorPasses": passes["WindsorML"][0]}
    for net, short in (("transolver", "Tr"), ("meshgraphnet", "Mg")):
        c, a = found[net]["columns"], found[net]["average_of_all"]
        for key, word in (("pressure", "Pressure"), ("same", "Same"), ("published", "Published")):
            mean, spread = mean_spread(c[key])
            numbers[f"{short}{word}"] = f"{mean:.2f}"
            numbers[f"{short}{word}Sd"] = f"{spread:.2f}"
        limit = 8.0 if net == "transolver" else 16.0
        numbers[f"{short}PressurePasses"] = sum(
            p <= limit if net == "transolver" else p < limit for p in c["pressure"])
        numbers[f"{short}DragPasses"] = sum(s < 2.757 for s in c["same"])
        numbers[f"{short}SameBest"] = f"{min(c['same']):.2f}"
        numbers[f"{short}AverageSame"] = f"{a['same']:.2f}"
        numbers[f"{short}AveragePublished"] = f"{a['published']:.2f}"
    (TEX / "numbers.tex").write_text("".join(
        rf"\newcommand{{\n{k}}}{{{v}}}" + "\n" for k, v in numbers.items()))


def main():
    rows, games, found = list_rows(leaderboard()), picks(), repeats()
    passes, gaps = write_more_models(rows, games)
    write_repeats(found)
    write_tex(rows, games, found, passes, gaps)
    for r in rows:
        print(r["data"], r["list"], r["train"], r["test"], round(r["error"], 2), round(r["median"], 2),
              r["passed"], f"{r['place']} of {r['of']}")
    for m, g in gaps.items():
        print(m, [round(v, 2) for v in g])
    for net, v in found.items():
        print(net, v["seeds"], {k: [round(x, 2) for x in mean_spread(c)] for k, c in v["columns"].items()},
              v["average_of_all"])


if __name__ == "__main__":
    main()
