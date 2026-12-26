#!/usr/bin/env python3
"""The judge: the only script that reads the test cars.

    judge.py simple --split full --on val|test
    judge.py net --run-dir runs/NAME --on val|test
    judge.py baseline --split medium
    judge.py chosen --split full|medium|scarce
    judge.py tables --data drivaerml|ahmedml|windsorml|windsorml-complete --on val|test
    judge.py table --out results.md

--on val may be run any number of times and is what tuning looks at. --on test
runs once for each model: if the score file exists, the judge refuses.

Pressure score: relative L2 error of each car's surface pressure over all its
thinned points, averaged over cars. Drag is scored two ways:
  - against the drag added up from the true fields on the same thinned points
    (the main score for a model that predicts fields; the thinning blur cancels);
  - against the published drag (the car's whole surface).
Errors are in drag counts (0.001 of Cd). "Local" adds up the size of the error at
every point, so that errors of opposite sign do not cancel.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import study

REPO_SCORES = Path(__file__).resolve().parent.parent / "results" / "scores"
SIMPLE = ("gaussian-process", "random-forest")
# The official lists where only the Gaussian process is scored, on published drag.
OTHER_LISTS = ["medium", "scarce", "super_scarce", "high_drag", "low_drag",
               "rear_separation"]
# The candidate picked by scripts/gp_candidates.py, by the rule in results/gp_candidates.md.
CHOICE = REPO_SCORES.parent / "gp_candidates.json"
CHOSEN = "gaussian-process-chosen"

# The pass marks. PASS_MARKS.md says the same in words; neither changes after the
# first training run.
PRESSURE_MARKS = {"transolver": ("<=", 8.0), "meshgraphnet": ("<", 16.0)}


def test_runs(split):
    return study.run_numbers(study.manifest()[f"{split}_test"])


def cars_for(split, on):
    return test_runs(split) if on == "test" else study.tuning_runs(split, "val")


def score_path(split, on, name):
    return study.RUNS / "judge" / f"{split}_{on}_{name}.json"


def refuse_second_look(split, on, name):
    path = score_path(split, on, name)
    if on == "test" and (path.exists() or (REPO_SCORES / path.name).exists()):
        sys.exit(f"refused: {name} already has its one {split} test score ({path.name})")


def save(split, on, name, result):
    path = score_path(split, on, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "cars"}, indent=2))


def true_drag(car):
    pressure, friction, _ = study.drag_parts(car, car["pressure"], car["shear"])
    return pressure + friction


def counts(values):
    values = np.asarray(values) * 1000
    return {"mean_abs": round(float(np.abs(values).mean()), 3),
            "max_abs": round(float(np.abs(values).max()), 3),
            "mean_signed": round(float(values.mean()), 3)}


def drag_summary(cars):
    return {
        "drag_error_counts_vs_same_points": counts([c["cd"] - c["cd_points"] for c in cars]),
        "drag_error_counts_vs_published": counts([c["cd"] - c["cd_published"] for c in cars]),
    }


def score_simple(split, on):
    import simple_model

    for name in SIMPLE:
        refuse_second_look(split, on, name)
    predictors = simple_model.fit(split)
    runs = cars_for(split, on)
    published = study.published_cd(runs)
    on_points = {n: float(true_drag(study.load_car(n)).sum()) for n in runs}
    for name, predict in predictors.items():
        cars = [{"run": n, "cd": float(cd), "cd_points": on_points[n],
                 "cd_published": published[n]} for n, cd in zip(runs, predict(runs))]
        save(split, on, name, {"model": name, "split": split, "on": on,
                               "number_of_cars": len(cars), **drag_summary(cars), "cars": cars})


def score_baseline(split):
    """One test score of the Gaussian process on published drag. Needs no car files."""
    import simple_model

    name = "gaussian-process"
    refuse_second_look(split, "test", name)
    predict = simple_model.fit(split)[name]
    runs = test_runs(split)
    published = study.published_cd(runs)
    cars = [{"run": n, "cd": float(cd), "cd_published": published[n]}
            for n, cd in zip(runs, predict(runs))]
    save(split, "test", name, {
        "model": name, "split": split, "on": "test", "number_of_cars": len(cars),
        "train_cars": len(study.tuning_runs(split, "train")),
        "drag_error_counts_vs_published": counts([c["cd"] - c["cd_published"] for c in cars]),
        "cars": cars,
    })


def score_chosen(split, fingerprint):
    """One test score of the picked candidate on published drag. Needs no car files."""
    import gp_candidates

    refuse_second_look(split, "test", CHOSEN)
    key = json.loads(CHOICE.read_text())["chosen"]
    if key == "matern":
        sys.exit("refused: the pick is the current model, which already has its test score")
    train = gp_candidates.load(study.tuning_runs(split, "train"), fingerprint)
    runs = test_runs(split)
    new = gp_candidates.load(runs, fingerprint, targets=False)
    started = time.perf_counter()
    predict = gp_candidates.CANDIDATES[key][1](train)
    seconds = time.perf_counter() - started
    published = study.published_cd(runs)
    cars = [{"run": n, "cd": float(drag) / 1000, "cd_published": published[n]}
            for n, drag in zip(runs, predict(new))]
    save(split, "test", CHOSEN, {
        "model": CHOSEN, "candidate": key, "split": split, "on": "test",
        "number_of_cars": len(cars), "train_cars": len(train["drag"]),
        "fit_seconds": round(seconds, 1),
        "drag_error_counts_vs_published": counts([c["cd"] - c["cd_published"] for c in cars]),
        "cars": cars,
    })


def score_tables(data, on):
    """Every simple model on every official list of one dataset, on published drag."""
    import simple_models

    for split in simple_models.LISTS[data]:
        prefix = "" if data == "drivaerml" else f"{data}_"
        train = simple_models.cars(data, split, "train")
        cars = simple_models.cars(data, split, on, judge=True)
        for name, fit in simple_models.MODELS.items():
            path = score_path(prefix + split, on, name)
            if on == "test" and (path.exists() or (REPO_SCORES / path.name).exists()):
                print(f"passed over: {path.name} has its one test score")
                continue
            started = time.perf_counter()
            predict, chosen = fit(train["design"], train["cd"])
            seconds = time.perf_counter() - started
            rows = [{"run": n, "cd": float(cd), "cd_published": float(true)}
                    for n, cd, true in zip(cars["runs"], predict(cars["design"]), cars["cd"])]
            save(prefix + split, on, name, {
                "model": name, "data": data, "split": split, "on": on,
                "number_of_cars": len(rows), "train_cars": len(train["runs"]),
                "cars_left_out": train["left_out"] + cars["left_out"],
                "settings_chosen": chosen, "fit_seconds": round(seconds, 2),
                "drag_error_counts_vs_published":
                    counts([r["cd"] - r["cd_published"] for r in rows]),
                "cars": rows,
            })


def score_net(run_dir, on):
    import nets

    device = torch.device("cuda")
    state = torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    name, split, config = state["name"], state["split"], state["config"]
    if on == "test" and (state["epoch"] < state["epochs"] or state["smoke"]):
        sys.exit("refused: only a finished, full run gets a test score")
    model = nets.build(name, config).to(device)
    seed = state.get("seed", 0)
    if seed:  # a repeat training has its own one test score, beside the first run's
        name = f"{name}-seed{seed}"
    refuse_second_look(split, on, name)
    model.load_state_dict(state["model"])

    cars = []
    for n in cars_for(split, on):
        car = study.load_car(n)
        torch.manual_seed(n)
        order = torch.randperm(len(car["position"]))
        pressure, shear = nets.predict(model, car, order, config["points"], state["stats"], device)
        back = torch.argsort(order)
        pressure, shear = pressure[back], shear[back]
        pressure_part, friction_part, _ = study.drag_parts(car, pressure, shear)
        predicted, true = pressure_part + friction_part, true_drag(car)
        cars.append({"run": n,
                     "pressure_rel_l2": nets.relative_l2(pressure, car["pressure"]),
                     "friction_rel_l2": nets.relative_l2(shear, car["shear"]),
                     "cd": float(predicted.sum()), "cd_points": float(true.sum()),
                     "cd_published": study.published_cd([n])[n],
                     "local_drag_error": float((predicted - true).abs().sum())})

    net = np.abs([c["cd"] - c["cd_points"] for c in cars])
    local = np.array([c["local_drag_error"] for c in cars])
    save(split, on, name, {
        "model": name, "split": split, "on": on, "number_of_cars": len(cars),
        "epochs": state["epoch"], "seed": seed, "config": config,
        "pressure_rel_l2_percent": round(100 * float(np.mean([c["pressure_rel_l2"] for c in cars])), 3),
        "friction_rel_l2_percent": round(100 * float(np.mean([c["friction_rel_l2"] for c in cars])), 3),
        **drag_summary(cars),
        "local_drag_error_counts_mean": round(1000 * float(local.mean()), 3),
        "share_of_local_error_left_in_net_percent": round(100 * float(net.sum() / local.sum()), 2),
        "cars": cars,
    })


def table(out, scores_dir):
    """Write every score found as one results table, with pass or fail."""
    found = {}
    for path in sorted(scores_dir.glob("*.json")):
        result = json.loads(path.read_text())
        if result.get("seed") or result.get("data"):
            continue  # repeats and the later simple models are tabulated by summarize.py
        found[(result["split"], result["on"], result["model"])] = result

    lines = ["# Scores", "", "Written by `scripts/judge.py table` from the files in `scores/`. "
             "Drag errors are mean absolute errors in drag counts (0.001 of Cd).", ""]
    titles = {("full", "test"): "Main split: 50 test cars",
              ("full", "val"): "Main split: 34 validation cars (used for tuning)",
              ("geometry", "test"): "Out-of-range split: 97 `geometry_test` cars",
              ("geometry", "val"): "Out-of-range split: 48 `geometry_val` cars (simple model selection only)"}
    for (split, on), title in titles.items():
        rows = [r for (s, o, _), r in found.items() if (s, o) == (split, on)]
        if not rows:
            continue
        bar = None
        if all((split, "val", n) in found for n in SIMPLE):
            chosen = min(SIMPLE, key=lambda n: found[(split, "val", n)]
                         ["drag_error_counts_vs_published"]["mean_abs"])
            if (split, on, chosen) in found:
                bar = found[(split, on, chosen)]["drag_error_counts_vs_published"]["mean_abs"]
        lines += [f"## {title}", "",
                  "| Model | Pressure error | Drag, same points | Drag, published | "
                  "Local drag error | Pressure mark | Drag mark |",
                  "|---|---|---|---|---|---|---|"]
        for result in rows:
            name = result["model"]
            same = result.get("drag_error_counts_vs_same_points", {}).get("mean_abs")
            published = result["drag_error_counts_vs_published"]["mean_abs"]
            pressure = result.get("pressure_rel_l2_percent")
            local = result.get("local_drag_error_counts_mean")
            pressure_mark = drag_mark = "-"
            if name in PRESSURE_MARKS and split in ("full", "geometry") and on == "test":
                sign, limit = PRESSURE_MARKS[name]
                passed = pressure <= limit if sign == "<=" else pressure < limit
                pressure_mark = f"{sign} {limit}%: {'pass' if passed else 'FAIL'}"
                if bar is not None:
                    drag_mark = f"below {bar:.2f}: {'pass' if same < bar else 'FAIL'}"
            elif name in SIMPLE and bar is not None and result is found.get((split, on, chosen)):
                drag_mark = "the bar to beat"
            lines.append(
                f"| {name} | {'-' if pressure is None else f'{pressure:.2f}%'} | "
                f"{'-' if same is None else f'{same:.2f}'} | "
                f"{published:.2f} | {'-' if local is None else f'{local:.1f}'} | "
                f"{pressure_mark} | {drag_mark} |")
        lines.append("")
    out.write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    simple = commands.add_parser("simple")
    simple.add_argument("--split", choices=["full", "geometry"], required=True)
    simple.add_argument("--on", choices=["val", "test"], required=True)
    baseline = commands.add_parser("baseline")
    baseline.add_argument("--split", choices=OTHER_LISTS, required=True)
    chosen = commands.add_parser("chosen")
    chosen.add_argument("--split", choices=["full", "medium", "scarce"], required=True)
    chosen.add_argument("--fingerprint", type=Path,
                        help="fingerprints.csv, only for a pick that reads the fingerprint")
    tables = commands.add_parser("tables")
    tables.add_argument("--data", required=True,
                        choices=["drivaerml", "ahmedml", "windsorml", "windsorml-complete"])
    tables.add_argument("--on", choices=["val", "test"], required=True)
    net = commands.add_parser("net")
    net.add_argument("--run-dir", type=Path, required=True)
    net.add_argument("--on", choices=["val", "test"], required=True)
    tabulate = commands.add_parser("table")
    tabulate.add_argument("--out", type=Path, required=True)
    tabulate.add_argument("--scores", type=Path, default=study.RUNS / "judge")
    args = parser.parse_args()

    if args.command == "simple":
        score_simple(args.split, args.on)
    elif args.command == "baseline":
        score_baseline(args.split)
    elif args.command == "chosen":
        score_chosen(args.split, args.fingerprint)
    elif args.command == "tables":
        score_tables(args.data, args.on)
    elif args.command == "net":
        score_net(args.run_dir, args.on)
    else:
        table(args.out, args.scores)


if __name__ == "__main__":
    main()
