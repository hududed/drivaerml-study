#!/usr/bin/env python3
"""Can the simple model do better? Candidates scored on training and validation cars.

    python3 scripts/gp_candidates.py --fingerprint DATA/fingerprints.csv \
        --out results/gp_candidates.json

Every candidate is a Gaussian process, or an average of a few, fitted on
published drag. Each one is scored on the same 434 held-out cars:

  - the 400 training cars by 10-fold cross-validation, where a car is predicted
    by a model that was fitted without it (same folds for every candidate);
  - the 34 validation cars, predicted by a model fitted on the 400.

The rule that picks one candidate is in results/gp_candidates.md. This script
reads no test car: study.py refuses to hand them out, and judge.py gives the
chosen model its one test score.
"""

import argparse
import csv
import json
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from joblib import Parallel, delayed
from scipy.optimize import minimize
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Kernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

import study

FOLDS = 10
TIE = 0.02  # counts
BAG = 10
BAG_SHARE = 0.8
DESIGN = 16


class Slice(Kernel):
    """A kernel that sees only some of the input columns."""

    def __init__(self, kernel, start, stop):
        self.kernel, self.start, self.stop = kernel, start, stop

    def get_params(self, deep=True):
        return {"kernel": self.kernel, "start": self.start, "stop": self.stop}

    @property
    def hyperparameters(self):
        return self.kernel.hyperparameters

    @property
    def theta(self):
        return self.kernel.theta

    @theta.setter
    def theta(self, value):
        self.kernel.theta = value

    @property
    def bounds(self):
        return self.kernel.bounds

    def clone_with_theta(self, theta):
        return Slice(self.kernel.clone_with_theta(theta), self.start, self.stop)

    def __eq__(self, other):
        return (type(self) is type(other) and self.kernel == other.kernel
                and (self.start, self.stop) == (other.start, other.stop))

    def __call__(self, X, Y=None, eval_gradient=False):
        Y = None if Y is None else Y[:, self.start:self.stop]
        return self.kernel(X[:, self.start:self.stop], Y, eval_gradient=eval_gradient)

    def diag(self, X):
        return self.kernel.diag(X[:, self.start:self.stop])

    def is_stationary(self):
        return self.kernel.is_stationary()


def smooth(name, dimensions):
    """The two kernels compared here, with one length per input."""
    lengths, bounds = np.ones(dimensions), (1e-1, 1e3)
    if name == "rbf":
        return RBF(length_scale=lengths, length_scale_bounds=bounds)
    return Matern(length_scale=lengths, length_scale_bounds=bounds, nu=2.5)


def scaled(kernel):
    return ConstantKernel(1.0, (1e-3, 1e3)) * kernel


def noise():
    return WhiteKernel(1e-2, (1e-6, 1e1))


def standardizer(x):
    mean, std = x.mean(0), x.std(0)
    return lambda values: (values - mean) / std


def single(kernel, x, y, restarts=4, seed=0):
    """One Gaussian process with the settings of simple_model.py."""
    model = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                     n_restarts_optimizer=restarts, random_state=seed)
    return model.fit(x, y).predict


# Each candidate: fit(cars) -> predict(cars). "cars" is a dict of arrays with one
# row per car: design (16 numbers), fingerprint (48), drag, lift (front, rear).

def plain(name):
    def fit(cars):
        scale = standardizer(cars["design"])
        predict = single(scaled(smooth(name, DESIGN)) + noise(), scale(cars["design"]),
                         cars["drag"])
        return lambda new: predict(scale(new["design"]))
    return fit


def linear_mean(name):
    """A straight-line fit first, then a Gaussian process on what is left over."""
    def fit(cars):
        scale = standardizer(cars["design"])
        x = scale(cars["design"])
        line = LinearRegression().fit(x, cars["drag"])
        rest = single(scaled(smooth(name, DESIGN)) + noise(), x,
                      cars["drag"] - line.predict(x))
        return lambda new: line.predict(scale(new["design"])) + rest(scale(new["design"]))
    return fit


def with_fingerprint(shared_length):
    """The 16 design numbers and the 48-number shape fingerprint together."""
    def joined(cars):
        return np.hstack([cars["design"], cars["fingerprint"]])

    def fit(cars):
        x = joined(cars)
        scale = standardizer(x)
        if shared_length:
            shape = Slice(Matern(length_scale=10.0, length_scale_bounds=(1e-1, 1e3), nu=2.5),
                          DESIGN, x.shape[1])
            kernel = (scaled(Slice(smooth("matern", DESIGN), 0, DESIGN)) + scaled(shape)
                      + noise())
        else:
            kernel = scaled(smooth("matern", x.shape[1])) + noise()
        predict = single(kernel, scale(x), cars["drag"], restarts=1)
        return lambda new: predict(scale(joined(new)))
    return fit


def bag(name):
    """Ten Gaussian processes, each fitted on a random 80% of the cars, averaged."""
    def fit(cars):
        scale = standardizer(cars["design"])
        x, y = scale(cars["design"]), cars["drag"]
        rng = np.random.default_rng(0)
        members = []
        for seed in range(BAG):
            chosen = rng.permutation(len(y))[:round(BAG_SHARE * len(y))]
            members.append(single(scaled(smooth(name, DESIGN)) + noise(), x[chosen], y[chosen],
                                  restarts=1, seed=seed))
        return lambda new: np.mean([m(scale(new["design"])) for m in members], axis=0)
    return fit


def average(*fits):
    def fit(cars):
        members = [f(cars) for f in fits]
        return lambda new: np.mean([m(new) for m in members], axis=0)
    return fit


def drag_and_lift(name, starts=3):
    """Drag, front lift and rear lift learned together.

    One smooth kernel over the design numbers is shared by the three outputs. A
    3 x 3 matrix says how strongly they move together, and each has its own noise.
    """
    def correlation(a, b, log_lengths):
        a, b = a / log_lengths.exp(), b / log_lengths.exp()
        squared = ((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T).clamp_min(0)
        if name == "rbf":
            return torch.exp(-0.5 * squared)
        r = torch.sqrt(5 * squared + 1e-12)
        return (1 + r + r * r / 3) * torch.exp(-r)

    rows, columns = np.tril_indices(3)
    pairs = len(rows)

    def unpack(theta):
        lower = torch.zeros(3, 3, dtype=torch.float64).index_put(
            (torch.as_tensor(rows), torch.as_tensor(columns)), theta[DESIGN:DESIGN + pairs])
        return theta[:DESIGN], lower @ lower.T, theta[DESIGN + pairs:].exp()

    def fit(cars):
        scale = standardizer(cars["design"])
        x = torch.as_tensor(scale(cars["design"]))
        y = np.column_stack([cars["drag"], cars["lift"]])
        mean, std = y.mean(0), y.std(0)
        target = torch.as_tensor(((y - mean) / std).T.reshape(-1))
        n = len(x)

        def factor(theta):
            log_lengths, together, noises = unpack(theta)
            k = torch.kron(together, correlation(x, x, log_lengths))
            return torch.linalg.cholesky(k + torch.diag(noises.repeat_interleave(n) + 1e-10))

        def loss(values):
            theta = torch.tensor(values, dtype=torch.float64, requires_grad=True)
            try:
                lower = factor(theta)
            except torch.linalg.LinAlgError:
                return 1e10, np.zeros_like(values)
            white = torch.linalg.solve_triangular(lower, target[:, None], upper=False)
            value = 0.5 * (white ** 2).sum() + torch.log(torch.diagonal(lower)).sum()
            value.backward()
            return float(value.detach()), theta.grad.numpy()

        bounds = ([(np.log(1e-1), np.log(1e3))] * DESIGN + [(-30.0, 30.0)] * pairs
                  + [(np.log(1e-6), np.log(1e1))] * 3)
        rng = np.random.default_rng(0)
        best = None
        for start in range(starts):
            first = np.concatenate([np.full(DESIGN, np.log(3.0)), np.eye(3)[rows, columns],
                                    np.full(3, np.log(1e-2))])
            if start:
                first[:DESIGN] = rng.uniform(np.log(1.0), np.log(30.0), DESIGN)
            found = minimize(loss, first, jac=True, method="L-BFGS-B", bounds=bounds,
                             options={"maxiter": 300})
            if best is None or found.fun < best.fun:
                best = found
        with torch.no_grad():
            theta = torch.as_tensor(best.x)
            log_lengths, together, _ = unpack(theta)
            weights = torch.cholesky_solve(target[:, None], factor(theta))[:, 0].reshape(3, n)

        def predict(new):
            with torch.no_grad():
                k = correlation(torch.as_tensor(scale(new["design"])), x, log_lengths)
                return (k @ (together[0] @ weights)).numpy() * std[0] + mean[0]
        return predict
    return fit


# Simplest first: the tie rule takes the earlier one.
CANDIDATES = {
    "matern": ("Current model: Matern 5/2, one length per design number", plain("matern")),
    "rbf": ("RBF, one length per design number", plain("rbf")),
    "matern-linear": ("Linear mean, then Matern 5/2 on the rest", linear_mean("matern")),
    "rbf-linear": ("Linear mean, then RBF on the rest", linear_mean("rbf")),
    "matern-lift": ("Drag and lift together, Matern 5/2", drag_and_lift("matern")),
    "rbf-lift": ("Drag and lift together, RBF", drag_and_lift("rbf")),
    "average-4": ("Average of the first four", average(plain("matern"), plain("rbf"),
                                                       linear_mean("matern"),
                                                       linear_mean("rbf"))),
    "matern-bag": ("Bag of 10, Matern 5/2", bag("matern")),
    "rbf-bag": ("Bag of 10, RBF", bag("rbf")),
    "matern-shape-shared": ("Design numbers + fingerprint, one length for the fingerprint",
                            with_fingerprint(shared_length=True)),
    "matern-shape": ("Design numbers + fingerprint, one length for each of the 64 numbers",
                     with_fingerprint(shared_length=False)),
}


def load(runs, fingerprint=None, targets=True):
    """The arrays a candidate needs, one row per car. Drag and lift are in counts."""
    table = study.design_numbers(runs)
    cars = {"design": np.array([table[n] for n in runs])}
    if targets:
        with open(study.DATA / "force_mom_constref_all.csv") as handle:
            forces = {int(r["run"]): r for r in csv.DictReader(handle)}
        cars["drag"] = 1000 * np.array([float(forces[n]["cd"]) for n in runs])
        cars["lift"] = 1000 * np.array([[float(forces[n][k]) for k in ("clf", "clr")]
                                        for n in runs])
    if fingerprint:
        with open(fingerprint) as handle:
            shapes = {int(r["run"]): [float(v) for k, v in r.items() if k != "run"]
                      for r in csv.DictReader(handle)}
        cars["fingerprint"] = np.array([shapes[n] for n in runs])
    return cars


def rows_of(cars, index):
    return {name: values[index] for name, values in cars.items()}


def job(key, train, held_out):
    """Fit one candidate on some cars and predict others, on one processor core."""
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        started = time.perf_counter()
        predict = CANDIDATES[key][1](train)
        seconds = time.perf_counter() - started
        return predict(held_out), seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fingerprint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()

    train_runs = study.tuning_runs("full", "train")
    val_runs = study.tuning_runs("full", "val")
    train, val = load(train_runs, args.fingerprint), load(val_runs, args.fingerprint)
    folds = list(KFold(FOLDS, shuffle=True, random_state=0).split(train_runs))

    tasks, where = [], []
    for key in CANDIDATES:
        for fold, (kept, left_out) in enumerate(folds):
            tasks.append(delayed(job)(key, rows_of(train, kept), rows_of(train, left_out)))
            where.append((key, fold))
        tasks.append(delayed(job)(key, train, val))
        where.append((key, "val"))
    done = dict(zip(where, Parallel(n_jobs=args.jobs, verbose=5)(tasks)))

    results, errors = {}, {}
    for key, (title, _) in CANDIDATES.items():
        predicted = np.empty(len(train_runs))
        for fold, (_, left_out) in enumerate(folds):
            predicted[left_out] = done[(key, fold)][0]
        cross = np.abs(predicted - train["drag"])
        check = np.abs(done[(key, "val")][0] - val["drag"])
        errors[key] = np.concatenate([cross, check])
        results[key] = {
            "title": title,
            "cross_validation_400": round(float(cross.mean()), 3),
            "validation_34": round(float(check.mean()), 3),
            "held_out_434": round(float(errors[key].mean()), 3),
            "fit_seconds_one_core": round(done[(key, "val")][1], 1),
        }
    for key in results:
        gap = errors[key] - errors["matern"]
        results[key]["against_current"] = round(float(gap.mean()), 3)
        results[key]["against_current_standard_error"] = round(
            float(gap.std(ddof=1) / np.sqrt(len(gap))), 3)

    lowest = min(r["held_out_434"] for r in results.values())
    chosen = next(k for k, r in results.items() if r["held_out_434"] <= lowest + TIE)
    args.out.write_text(json.dumps({"folds": FOLDS, "tie_counts": TIE, "chosen": chosen,
                                    "candidates": results}, indent=2) + "\n")
    for key, r in results.items():
        print(f"{key:20s} cv {r['cross_validation_400']:.3f}  val {r['validation_34']:.3f}  "
              f"all {r['held_out_434']:.3f}  vs current {r['against_current']:+.3f} "
              f"+- {r['against_current_standard_error']:.3f}  "
              f"{r['fit_seconds_one_core']:.0f} s")
    print("chosen:", chosen)


if __name__ == "__main__":
    main()
