#!/usr/bin/env python3
"""How much does the error swing with the choice of a few training cars?

    STUDY_DATA=DATA python3 scripts/few_cars.py

Draws 11, 67 or 133 of DrivAerML's 400 main training cars at random, 100 times
each, fits the Gaussian process and the straight-line fit on them, and scores
both on the training cars left over. No validation or test car is read. This
check was not planned in PASS_MARKS.md and has no mark. A few minutes on a laptop.
"""

import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.exceptions import ConvergenceWarning

import simple_models

OUT = Path(__file__).resolve().parent.parent / "results/few_cars.json"
DRAWS = 100


def one(job):
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    size, seed = job
    pool = simple_models.cars("drivaerml", "full", "train")
    order = np.random.default_rng(seed).permutation(len(pool["cd"]))
    kept, rest = order[:size], order[size:]
    errors = {}
    for name in ("gaussian-process", "linear"):
        predict, _ = simple_models.MODELS[name](pool["design"][kept], pool["cd"][kept])
        errors[name] = float(1000 * np.abs(predict(pool["design"][rest]) - pool["cd"][rest]).mean())
    return size, errors


def main():
    jobs = [(size, seed) for size in (11, 67, 133) for seed in range(DRAWS)]
    with ProcessPoolExecutor(8) as pool:
        done = list(pool.map(one, jobs))
    out = {"what": "Mean absolute drag error in counts on the main training cars left out, over "
                   f"{DRAWS} random draws of the cars fitted on", "sizes": {}}
    for size in (11, 67, 133):
        errors = {m: [e[m] for s, e in done if s == size] for m in ("gaussian-process", "linear")}
        out["sizes"][size] = {
            **{m: {"median": round(float(np.median(v)), 2),
                   "middle_90": [round(float(x), 2) for x in np.percentile(v, [5, 95])],
                   "lowest": round(min(v), 2), "highest": round(max(v), 2)}
               for m, v in errors.items()},
            "draws_where_the_line_is_closer": int(np.sum(
                np.array(errors["linear"]) < np.array(errors["gaussian-process"])))}
        print(size, out["sizes"][size])
    OUT.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
