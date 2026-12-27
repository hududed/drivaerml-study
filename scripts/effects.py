#!/usr/bin/env python3
"""What the simple fits learned: how each design number moves drag, and how much is size.

    STUDY_DATA=DATA python3 scripts/effects.py

Uses the 400 cars of DrivAerML's main training list and no test car. DATA is the
folder fetch_cars.py writes (its --count 0 fetches the tables alone). Writes
results/effects.json and paper/generated/effects.tex.

DrivAerML publishes drag twice: divided by one fixed reference area, which every
model in this study predicts, and divided by each car's own frontal area. The
ratio of the two gives the frontal area.
"""

import csv
import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import simple_models
import study

REPO = Path(__file__).resolve().parent.parent


def own_area_drag(runs):
    with open(study.DATA / "force_mom_all.csv") as handle:
        table = {int(r["run"]): float(r["cd"]) for r in csv.DictReader(handle)}
    return np.array([1000 * table[n] for n in runs])


def slopes(x, y):
    """Counts of drag per standard deviation of each design number."""
    return LinearRegression().fit(StandardScaler().fit_transform(x), y).coef_


def slope_ranges(x, y, draws=10000):
    """95% range of each slope, from redrawing the cars."""
    rng = np.random.default_rng(0)
    scaled = StandardScaler().fit_transform(x)
    found = [LinearRegression().fit(scaled[i], y[i]).coef_
             for i in rng.integers(0, len(y), (draws, len(y)))]
    return np.percentile(found, [2.5, 97.5], axis=0)


def held_out(fit, x, y):
    """Mean absolute error and share of variance explained, over 10 folds."""
    predicted = np.empty(len(y))
    for train, test in KFold(10, shuffle=True, random_state=0).split(x):
        predicted[test] = fit(x[train], y[train])[0](x[test])
    left = predicted - y
    return {"mean_abs": round(float(np.abs(left).mean()), 3),
            "explained": round(float(1 - (left**2).sum() / ((y - y.mean()) ** 2).sum()), 4)}


def main():
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    with open(study.DATA / "geo_parameters_all.csv") as handle:
        names = next(csv.reader(handle, skipinitialspace=True))[1:]
    cars = simple_models.cars("drivaerml", "full", "train")
    x, fixed = cars["design"], 1000 * cars["cd"]
    own = own_area_drag(cars["runs"])
    area = (study.A_REF * fixed / own)[:, None]

    by_fixed, by_own = slopes(x, fixed), slopes(x, own)
    low, high = slope_ranges(x, fixed)
    between = np.abs(np.corrcoef(x.T) - np.eye(len(names))).max()
    result = {
        "cars": len(fixed), "largest_correlation": round(float(between), 3),
        "spread": {"fixed_area": round(float(fixed.std()), 2),
                   "own_area": round(float(own.std()), 2)},
        "effects": [{"name": name, "sd": round(float(x[:, i].std()), 3),
                     "fixed_area": round(float(by_fixed[i]), 2),
                     "fixed_area_95": [round(float(low[i]), 2), round(float(high[i]), 2)],
                     "own_area": round(float(by_own[i]), 2)} for i, name in enumerate(names)],
        "held_out": {
            "fixed_area": {"line_on_area": held_out(simple_models.linear, area, fixed),
                           "line": held_out(simple_models.linear, x, fixed),
                           "gaussian_process": held_out(simple_models.gaussian_process, x, fixed)},
            "own_area": {"line_on_area": held_out(simple_models.linear, area, own),
                         "line": held_out(simple_models.linear, x, own),
                         "gaussian_process": held_out(simple_models.gaussian_process, x, own)}},
    }
    (REPO / "results/effects.json").write_text(json.dumps(result, indent=1) + "\n")

    effect = {e["name"]: e for e in result["effects"]}
    held = result["held_out"]
    tex = {"eCorrelation": f"{between:.2f}",
           "eSpreadFixed": f"{fixed.std():.1f}", "eSpreadOwn": f"{own.std():.1f}",
           "eAreaExplains": f"{100 * held['fixed_area']['line_on_area']['explained']:.0f}",
           "eGpExplains": f"{100 * held['fixed_area']['gaussian_process']['explained']:.0f}",
           "eGpError": f"{held['fixed_area']['gaussian_process']['mean_abs']:.2f}",
           "eGpOwnExplains": f"{100 * held['own_area']['gaussian_process']['explained']:.0f}",
           "eGpOwnError": f"{held['own_area']['gaussian_process']['mean_abs']:.2f}"}
    for short, name in (("Width", "Vehicle_Width"), ("Ride", "Vehicle_Ride_Height"),
                        ("Height", "Vehicle_Height"), ("Rear", "Rear_Overhang"),
                        ("Pitch", "Vehicle_Pitch")):
        tex[f"e{short}"] = f"${effect[name]['fixed_area']:+.1f}$"
        tex[f"e{short}Own"] = f"${effect[name]['own_area']:+.1f}$"
    (REPO / "paper/generated/effects.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in tex.items()))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
