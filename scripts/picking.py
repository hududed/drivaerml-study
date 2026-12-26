#!/usr/bin/env python3
"""The car-picking game: a replay over the 400 official training cars.

Drag is hidden until a car is picked. Each start picks 10 random cars, then 5
cars per round by Expected Improvement on a Gaussian process with the constant
liar trick, up to 60 cars. The game is repeated from 20 random starts, with the
same starts shared by every method.

Methods:
  random        draws without replacement (theory mean 401/6 = 66.83)
  design_16     Gaussian process on the 16 design numbers
  fingerprint   Gaussian process on the learned shape fingerprint (48 numbers,
                reduced by PCA to 16 components on the 400 shapes, no drag)

Constant liar: after choosing a car in a round, the Gaussian process is refitted
with that car's drag set to the best drag seen so far, so the next pick is not
tempted by the same point. All five picks in a round are revealed together.

Cars needed is the position in the picking order of the first of the five
lowest-drag cars. A run that has not found one by 60 cars is censored (>60).
"""

import argparse
import csv
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def load_pool(data_dir):
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    runs = sorted(int(name.split("_")[1]) for name in manifest["full_train"])
    with open(data_dir / "force_mom_constref_all.csv") as handle:
        drag_table = {int(row["run"]): float(row["cd"]) * 1000
                      for row in csv.DictReader(handle)}
    with open(data_dir / "geo_parameters_all.csv") as handle:
        rows = csv.reader(handle, skipinitialspace=True)
        next(rows)
        design_table = {int(row[0]): [float(v) for v in row[1:]] for row in rows}
    drag = np.array([drag_table[n] for n in runs])
    design = np.array([design_table[n] for n in runs])
    return runs, drag, design, manifest


def design_features(design):
    return StandardScaler().fit_transform(design)


def fingerprint_features(path, runs, components):
    table = {}
    with open(path) as handle:
        rows = csv.DictReader(handle)
        columns = [c for c in rows.fieldnames if c != "run"]
        for row in rows:
            table[int(row["run"])] = [float(row[c]) for c in columns]
    missing = [n for n in runs if n not in table]
    if missing:
        raise SystemExit(f"fingerprint file is missing {len(missing)} cars, e.g. run {missing[0]}")
    raw = np.array([table[n] for n in runs])
    scaled = StandardScaler().fit_transform(raw)
    pca = PCA(n_components=components, random_state=0)
    reduced = pca.fit_transform(scaled)
    info = {"raw_dimensions": raw.shape[1], "components": components,
            "variance_explained": round(float(pca.explained_variance_ratio_.sum()), 4)}
    return reduced, info


def kernel(dimensions):
    return (ConstantKernel(1.0, (1e-3, 1e3))
            * Matern(length_scale=np.ones(dimensions), length_scale_bounds=(1e-2, 1e3), nu=2.5)
            + WhiteKernel(1e-2, (1e-6, 1e1)))


def fit_gp(x, y):
    mean, std = float(y.mean()), float(y.std())
    if std < 1e-12:
        std = 1.0
    target = (y - mean) / std
    gp = GaussianProcessRegressor(kernel=kernel(x.shape[1]), normalize_y=False,
                                  n_restarts_optimizer=0, random_state=0)
    gp.fit(x, target)
    return gp, target


def expected_improvement(mu, sigma, best):
    sigma = np.maximum(sigma, 1e-12)
    gain = best - mu
    z = gain / sigma
    return gain * norm.cdf(z) + sigma * norm.pdf(z)


def pick_batch(gp, x_observed, target_observed, x_candidates, size):
    """Five Expected Improvement picks, each pretending the last is the best so far."""
    chosen = []
    best = float(target_observed.min())
    x_augmented = x_observed
    y_augmented = target_observed
    model = gp
    for _ in range(size):
        mu, sigma = model.predict(x_candidates, return_std=True)
        score = expected_improvement(mu, sigma, best)
        if chosen:
            score[chosen] = -np.inf
        index = int(np.argmax(score))
        chosen.append(index)
        x_augmented = np.vstack([x_augmented, x_candidates[index:index + 1]])
        y_augmented = np.append(y_augmented, best)
        model = GaussianProcessRegressor(kernel=gp.kernel_, optimizer=None,
                                         normalize_y=False, random_state=0)
        model.fit(x_augmented, y_augmented)
    return chosen


def summarize(values, cap):
    """Summary of censored cars-needed values (None means not found by cap)."""
    total = len(values)
    found = sorted(v for v in values if v is not None)
    censored = total - len(found)
    if not censored and found:
        q1, median, q3 = [round(float(v), 1) for v in np.percentile(found, [25, 50, 75])]
    else:
        def order_quantile(prob):
            rank = math.ceil(prob * total)
            return found[rank - 1] if rank <= len(found) else None
        q1, median, q3 = order_quantile(0.25), order_quantile(0.5), order_quantile(0.75)
    return {
        "runs": total,
        "cap_cars": cap,
        "found_by_cap": len(found),
        "censored_after_cap": censored,
        "median": median,
        "q1": q1,
        "q3": q3,
        "min_found": found[0] if found else None,
        "max_found": found[-1] if found else None,
        "found_by_30": sum(1 for v in found if v <= 30),
        "found_by_60": sum(1 for v in found if v <= 60),
    }


def random_theory(n=400, winners=5):
    total = math.comb(n, winners)

    def survival(k):
        return math.comb(n - k, winners) / total if k < n else 0.0

    def quantile(prob):
        for k in range(1, n + 1):
            if 1.0 - survival(k) >= prob:
                return k
        return n

    return {
        "mean": round((n + 1) / (winners + 1), 3),
        "median": quantile(0.5),
        "q1": quantile(0.25),
        "q3": quantile(0.75),
        "q10": quantile(0.10),
        "q90": quantile(0.90),
        "chance_by_30": round(1.0 - survival(30), 4),
        "chance_by_60": round(1.0 - survival(60), 4),
    }


def improvement_picks(x_observed, y_observed, x_candidates, size):
    gp, target = fit_gp(x_observed, y_observed)
    return pick_batch(gp, x_observed, target, x_candidates, size)


def run_game(x, drag, winner_set, starts, initial, round_size, max_cars,
             choose=improvement_picks):
    """Play once for each start (a number of starts, or the start numbers themselves)."""
    n = len(drag)
    rounds = (max_cars - initial) // round_size
    results = []
    for start in range(starts) if isinstance(starts, int) else starts:
        rng = np.random.default_rng(20261224 + start)
        initial_indices = rng.permutation(n)[:initial]
        observed = list(initial_indices)
        cars_needed = None
        for position, index in enumerate(initial_indices, 1):
            if int(index) in winner_set:
                cars_needed = position
                break
        if cars_needed is None:
            remaining = np.setdiff1d(np.arange(n), np.array(observed), assume_unique=False)
            for _ in range(rounds):
                known = np.array(observed)
                picks = choose(x[known], drag[known], x[remaining], round_size)
                picked = remaining[picks]
                remaining = np.delete(remaining, picks)
                for offset, index in enumerate(picked, 1):
                    if int(index) in winner_set:
                        cars_needed = len(observed) + offset
                        break
                observed.extend(int(i) for i in picked)
                if cars_needed is not None:
                    break
        results.append({"start": start, "cars": cars_needed,
                        "found_by_60": cars_needed is not None and cars_needed <= max_cars,
                        "found_by_30": cars_needed is not None and cars_needed <= 30})
    return results


def run_random_full(drag, winner_set, starts, initial, max_cars):
    n = len(drag)
    rows = []
    for start in range(starts):
        rng = np.random.default_rng(20261224 + start)
        first = rng.permutation(n)[:initial]
        remaining = np.setdiff1d(np.arange(n), first)
        order = np.concatenate([first, rng.permutation(remaining)])
        position = next(i for i, index in enumerate(order, 1) if int(index) in winner_set)
        rows.append({"start": start, "cars": int(position),
                     "cars_in_protocol": int(position) if position <= max_cars else None,
                     "found_by_60": bool(position <= max_cars),
                     "found_by_30": bool(position <= 30)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="folder with manifest.json, geo_parameters_all.csv and force_mom_constref_all.csv")
    parser.add_argument("--fingerprint", type=Path,
                        help="fingerprints.csv written by fingerprint.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--starts", type=int, default=20)
    parser.add_argument("--initial", type=int, default=10)
    parser.add_argument("--round-size", type=int, default=5)
    parser.add_argument("--max-cars", type=int, default=60)
    parser.add_argument("--pca-components", type=int, default=16)
    args = parser.parse_args()

    runs, drag, design, _ = load_pool(args.data_dir)
    order = np.argsort(drag)
    lowest_five = [runs[i] for i in order[:5]]
    winners = np.argsort(drag)[:5]
    winner_set = set(int(i) for i in winners)
    print(f"pool {len(runs)} cars; lowest five drag runs {lowest_five}; "
          f"drag {drag.min():.1f} to {drag.max():.1f} counts", flush=True)

    output = {
        "game": {"pool_cars": len(runs), "pool_split": "full_train",
                 "first_round_random_cars": args.initial, "round_size": args.round_size,
                 "max_cars": args.max_cars, "starts": args.starts,
                 "seed_base": 20261224, "winner_rule": "five lowest published drag cars",
                 "cars_needed_rule": "position in picking order of the first winner",
                 "lowest_five_drag_runs": lowest_five},
        "methods": {},
    }

    random_rows = run_random_full(drag, winner_set, args.starts, args.initial, args.max_cars)
    protocol = [row["cars_in_protocol"] for row in random_rows]
    full = [row["cars"] for row in random_rows]
    output["methods"]["random"] = {
        "theory": random_theory(len(runs), 5),
        "simulated": {"runs": random_rows,
                      "summary_protocol_60": summarize(protocol, args.max_cars),
                      "summary_full": summarize(full, len(runs))},
    }
    print(f"random: theory mean {output['methods']['random']['theory']['mean']}, "
          f"median {output['methods']['random']['theory']['median']}; simulated median "
          f"{output['methods']['random']['simulated']['summary_full']['median']}", flush=True)

    x_design = design_features(design)
    started = time.perf_counter()
    rows = run_game(x_design, drag, winner_set, args.starts, args.initial,
                    args.round_size, args.max_cars)
    output["methods"]["design_16"] = {
        "features": "16 design numbers, standardized on the 400-car pool",
        "runs": rows,
        "summary": summarize([r["cars"] for r in rows], args.max_cars),
    }
    print(f"design_16: {output['methods']['design_16']['summary']} "
          f"({time.perf_counter() - started:.1f} s)", flush=True)

    if args.fingerprint:
        x_fingerprint, info = fingerprint_features(args.fingerprint, runs, args.pca_components)
        started = time.perf_counter()
        rows = run_game(x_fingerprint, drag, winner_set, args.starts, args.initial,
                        args.round_size, args.max_cars)
        output["methods"]["fingerprint"] = {
            "features": f"{info['raw_dimensions']} shape numbers, standardized and reduced by "
                        f"PCA to {info['components']} components on the 400-car pool",
            "preprocessing": info,
            "runs": rows,
            "summary": summarize([r["cars"] for r in rows], args.max_cars),
        }
        print(f"fingerprint: {output['methods']['fingerprint']['summary']} "
              f"({time.perf_counter() - started:.1f} s)", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
