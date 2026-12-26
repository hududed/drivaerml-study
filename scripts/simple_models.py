"""Five simple models from design numbers to drag, on three public datasets.

The Gaussian process and the random forest are those of simple_model.py with no
setting changed. The other three show whether the result is special to them. Any
setting a model needs is chosen on its own training cars by cross-validation.

The datasets are DrivAerML and two others by the same authors: AhmedML (a plain
car-like block) and WindsorML (a simplified car). fetch_tables.py downloads them.

WindsorML's summary table leaves out one of its seven design parameters,
ratio_length_front_rear. "windsorml" is that table as published; "windsorml-complete" adds the
missing column from each simulation's own file.
"""

import csv
import json

import numpy as np
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import simple_model
import study

DRAG_FILE = {"drivaerml": "force_mom_constref_all.csv", "ahmedml": "force_mom_all.csv",
             "windsorml": "force_mom_all.csv", "windsorml-complete": "force_mom_all.csv"}
DESIGN_FILE = {"windsorml-complete": "geo_parameters_complete.csv"}
SHARED = ["full", "medium", "scarce", "super_scarce", "geometry", "high_drag", "low_drag"]
LISTS = {"drivaerml": SHARED + ["rear_separation"], "ahmedml": SHARED + ["image_wake"],
         "windsorml": SHARED + ["image_wake"], "windsorml-complete": SHARED + ["image_wake"]}
NEIGHBOURS = [1, 2, 3, 5, 7, 10, 15]


def folder(data):
    return study.DATA if data == "drivaerml" else study.DATA / data.split("-")[0]


def read_tables(data):
    """{run: design numbers} and {run: drag coefficient} for every simulation."""
    with open(folder(data) / DESIGN_FILE.get(data, "geo_parameters_all.csv")) as handle:
        rows = csv.reader(handle, skipinitialspace=True)
        next(rows)
        design = {int(row[0]): [float(v) for v in row[1:]] for row in rows}
    with open(folder(data) / DRAG_FILE[data]) as handle:
        drag = {int(r["run"]): float(r["cd"])
                for r in csv.DictReader(handle, skipinitialspace=True)}
    return design, drag


def cars(data, split, part, judge=False):
    """Design numbers and drag of one part of an official list, one row per car.

    AhmedML publishes no design numbers for run_500, so that car is left out.
    """
    if part == "test" and not judge:
        raise ValueError("only judge.py may read test cars")
    lists = json.loads((folder(data) / "splits/manifest.json").read_text())
    design, drag = read_tables(data)
    named = study.run_numbers(lists[f"{split}_{part}"])
    runs = [n for n in named if n in design]
    return {"runs": runs, "left_out": [n for n in named if n not in design],
            "design": np.array([design[n] for n in runs]), "cd": np.array([drag[n] for n in runs])}


def scaled(model):
    return make_pipeline(StandardScaler(), model)


def gaussian_process(x, y):
    return scaled(simple_model.gaussian_process(x.shape[1])).fit(x, y).predict, {}


def random_forest(x, y):
    return scaled(simple_model.random_forest()).fit(x, y).predict, {}


def linear(x, y):
    """Ordinary least squares: drag is a straight-line sum of the design numbers."""
    return scaled(LinearRegression()).fit(x, y).predict, {}


def quadratic(x, y):
    """A quadratic response surface: every number, square and product of two numbers.

    The ridge penalty is chosen by leave-one-out cross-validation.
    """
    ridge = RidgeCV(alphas=np.logspace(-4, 4, 17))
    model = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                          StandardScaler(), ridge).fit(x, y)
    return model.predict, {"ridge_penalty": float(ridge.alpha_)}


def nearest_neighbours(x, y):
    """The average drag of the k most similar cars, closer ones counting for more."""
    folds = KFold(min(10, len(y)), shuffle=True, random_state=0)
    smallest = min(len(kept) for kept, _ in folds.split(x))
    errors = {k: -cross_val_score(scaled(KNeighborsRegressor(k, weights="distance")), x, y,
                                  cv=folds, scoring="neg_mean_absolute_error").mean()
              for k in NEIGHBOURS if k <= smallest}
    k = min(errors, key=errors.get)
    return (scaled(KNeighborsRegressor(k, weights="distance")).fit(x, y).predict,
            {"neighbours": k})


# Each one: fit(design numbers, drag) -> (predict, settings it chose).
MODELS = {"gaussian-process": gaussian_process, "quadratic": quadratic, "linear": linear,
          "random-forest": random_forest, "nearest-neighbours": nearest_neighbours}
