#!/usr/bin/env python3
"""The car-picking game again: 200 new starts, three datasets and five pickers.

    python3 scripts/picking_more.py --fingerprint DATA/fingerprints.csv \
        --out results/picking_more.json

The rules are those of picking.py: 10 random cars, then 5 per round, up to 60, and
count the cars until the first of the five lowest-drag ones. The starts are numbers
20 to 219, so none of the first game's 20 starts (0 to 19) is used again. The pool
is each dataset's official full training list. The rule and the marks are in
PASS_MARKS.md, written before this was run.

Pickers:
  improvement   the first game's picker: a Gaussian process and Expected Improvement
  lowest        the same Gaussian process, taking the five lowest predicted drags
  line          a straight-line (ridge) fit, taking the five lowest predicted drags
  forest        a random forest, taking the five lowest predicted drags
  fingerprint   improvement, on the learned shape fingerprint (DrivAerML only)
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

import picking
import simple_models

FIRST_START, STARTS = 20, 200
INITIAL, ROUND, CAP, WINNERS = 10, 5, 60, 5
# The share of the pool the first game's mark allowed: 30 of 400 cars.
MARKS = {"drivaerml": 30, "ahmedml": 30, "windsorml": 20, "windsorml-complete": 20}


def lowest(predicted, size):
    return [int(i) for i in np.argsort(predicted, kind="stable")[:size]]


def gp_lowest(x, y, candidates, size):
    gp, _ = picking.fit_gp(x, y)
    return lowest(gp.predict(candidates), size)


def line_lowest(x, y, candidates, size):
    return lowest(Ridge(alpha=1.0).fit(x, y).predict(candidates), size)


def forest_lowest(x, y, candidates, size):
    forest = RandomForestRegressor(n_estimators=200, random_state=0).fit(x, y)
    return lowest(forest.predict(candidates), size)


PICKERS = {"improvement": picking.improvement_picks, "lowest": gp_lowest,
           "line": line_lowest, "forest": forest_lowest}


def one_start(start, x, drag, winners, choose):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    with threadpool_limits(1):
        return picking.run_game(x, drag, winners, [start], INITIAL, ROUND, CAP, choose)[0]


def median_range(values):
    """95% range of the median, from redrawing the starts 10,000 times. None is over 60."""
    numbers = np.array([np.inf if v is None else v for v in values])
    rng = np.random.default_rng(0)
    drawn = np.sort(rng.choice(numbers, size=(10000, len(numbers))), axis=1)
    medians = drawn[:, (len(numbers) - 1) // 2]  # the lower middle one, so never "over 60" and a half
    low, high = np.percentile(medians, [2.5, 97.5], method="nearest")
    return [None if np.isinf(v) else float(v) for v in (low, high)]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fingerprint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", nargs="+", choices=MARKS,
                        default=["drivaerml", "ahmedml", "windsorml"])
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()

    numbers = range(FIRST_START, FIRST_START + STARTS)
    output = {"game": {"first_start": FIRST_START, "starts": STARTS, "seed_base": 20261224,
                       "first_round_random_cars": INITIAL, "round_size": ROUND, "max_cars": CAP,
                       "winners": WINNERS, "marks": MARKS}, "datasets": {}}
    for data in args.data:
        pool = simple_models.cars(data, "full", "train")
        drag = 1000 * pool["cd"]
        winners = {int(i) for i in np.argsort(drag)[:WINNERS]}
        inputs = {name: picking.design_features(pool["design"]) for name in PICKERS}
        choosers = dict(PICKERS)
        if data == "drivaerml" and args.fingerprint:
            inputs["fingerprint"], _ = picking.fingerprint_features(args.fingerprint,
                                                                    pool["runs"], 16)
            choosers["fingerprint"] = picking.improvement_picks
        found = {"pool_cars": len(drag), "lowest_five": [pool["runs"][i] for i in
                                                         np.argsort(drag)[:WINNERS]],
                 "mark": MARKS[data],
                 "random_theory": picking.random_theory(len(drag), WINNERS), "pickers": {}}
        for name, choose in choosers.items():
            started = time.perf_counter()
            rows = Parallel(n_jobs=args.jobs)(
                delayed(one_start)(s, inputs[name], drag, winners, choose) for s in numbers)
            cars = [r["cars"] for r in rows]
            summary = picking.summarize(cars, CAP)
            summary["median_95"] = median_range(cars)
            summary["found_by_mark"] = sum(c is not None and c <= MARKS[data] for c in cars)
            found["pickers"][name] = {"summary": summary, "cars": cars}
            print(f"{data} {name}: median {summary['median']} {summary['median_95']}, "
                  f"by {MARKS[data]}: {summary['found_by_mark']} of {STARTS} "
                  f"({time.perf_counter() - started:.0f} s)", flush=True)
        output["datasets"][data] = found
    args.out.write_text(json.dumps(output, indent=1) + "\n")


if __name__ == "__main__":
    main()
