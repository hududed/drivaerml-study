"""Drag from the 16 design numbers alone: a Gaussian process and a random forest.

Fitted on the training cars' published drag. Which of the two counts as "the
simple model" is decided on the validation cars.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

import study


def inputs(runs):
    table = study.design_numbers(runs)
    return np.array([table[n] for n in runs])


def gaussian_process(dimensions):
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * Matern(length_scale=np.ones(dimensions), length_scale_bounds=(1e-1, 1e3), nu=2.5)
              + WhiteKernel(1e-2, (1e-6, 1e1)))
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=4,
                                    random_state=0)


def random_forest():
    return RandomForestRegressor(n_estimators=1000, random_state=0)


def fit(split):
    """Return {name: predict(runs) -> drag} fitted on the split's training cars."""
    train = study.tuning_runs(split, "train")
    x = inputs(train)
    mean, std = x.mean(0), x.std(0)
    scaled = (x - mean) / std
    y = np.array([study.published_cd(train)[n] for n in train])

    models = {"gaussian-process": gaussian_process(x.shape[1]), "random-forest": random_forest()}
    fitted = {}
    for name, model in models.items():
        model.fit(scaled, y)
        fitted[name] = lambda runs, model=model: model.predict((inputs(runs) - mean) / std)
    return fitted
