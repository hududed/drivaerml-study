"""What every script shares: the official splits, a car's files and how drag adds up.

This module hands out training and validation cars only. The test cars are read
by judge.py and nowhere else.
"""

import csv
import json
import os
from pathlib import Path

import torch

DATA = Path(os.environ.get("STUDY_DATA", "data"))
RUNS = Path(os.environ.get("STUDY_RUNS", "runs"))
U_INF = 38.889  # m/s, Ashton et al. 2024
A_REF = 2.17  # m^2, constant reference frontal area
DYNAMIC = 0.5 * U_INF**2 * A_REF  # fields are divided by density


def manifest(data=DATA):
    return json.loads((data / "splits/manifest.json").read_text())


def run_numbers(names):
    return sorted(int(name.split("_")[1]) for name in names)


def tuning_runs(split, part, data=DATA):
    """Car numbers of the training or validation part of a split."""
    if part not in ("train", "val"):
        raise ValueError("only judge.py may read test cars")
    return run_numbers(manifest(data)[f"{split}_{part}"])


def geometry_holdout(data=DATA):
    """The 34 geometry_train cars held out for neural progress reports.

    Chosen with seed 0, the trainer's own seed, as recorded in PASS_MARKS.md.
    """
    runs = tuning_runs("geometry", "train", data)
    generator = torch.Generator().manual_seed(0)
    picked = torch.randperm(len(runs), generator=generator)[:34].tolist()
    return sorted(runs[i] for i in picked)


def training_runs(split, part, data=DATA):
    """Neural training and progress-report validation cars for a split.

    On the geometry split, 34 of the 339 geometry_train cars are held out for
    progress reports, leaving 305 to train on. The simple model still uses all
    339 through tuning_runs, as recorded in PASS_MARKS.md.
    """
    if part not in ("train", "val"):
        raise ValueError("only judge.py may read test cars")
    if split != "geometry":
        return tuning_runs(split, part, data)
    train = tuning_runs("geometry", "train", data)
    held = geometry_holdout(data)
    if part == "val":
        return held
    kept = set(held)
    return [n for n in train if n not in kept]


def published_cd(runs, data=DATA):
    with open(data / "force_mom_constref_all.csv") as handle:
        table = {int(r["run"]): float(r["cd"]) for r in csv.DictReader(handle)}
    return {n: table[n] for n in runs}


def design_numbers(runs, data=DATA):
    """The 16 numbers each car's shape was generated from."""
    with open(data / "geo_parameters_all.csv") as handle:
        rows = csv.reader(handle, skipinitialspace=True)
        next(rows)
        table = {int(row[0]): [float(v) for v in row[1:]] for row in rows}
    return {n: table[n] for n in runs}


def load_car(run, data=DATA, with_area=True):
    """The thinned surface of one car as float32 tensors, one row per point."""
    def load(name):
        path = data / f"run_{run}" / f"{name}.pt"
        tensor = torch.load(path, map_location="cpu", weights_only=True)
        return tensor.float().reshape(len(tensor), -1)

    car = {"position": load("surface_position_vtp"), "normal": load("surface_normal_vtp"),
           "pressure": load("surface_pressure"), "shear": load("surface_wallshearstress")}
    if with_area:
        car["area"] = load("surface_area_vtp")
    return car


def drag_parts(car, pressure, shear):
    """Each point's share of Cd from pressure and from friction, in float64.

    The stored area of a thinned point is already ten times its native cell's, so
    the sums need no rescaling.
    """
    weighted = car["normal"].double() * car["area"].double()
    # Divergence theorem: positive when the normals point out of the car.
    volume = float((car["position"].double() * weighted).sum() / 3)
    into_body = -1.0 if volume > 0 else 1.0
    pressure_part = into_body * pressure.double().reshape(-1) * weighted[:, 0] / DYNAMIC
    friction_part = -shear[:, 0].double() * car["area"].double().reshape(-1) / DYNAMIC
    return pressure_part, friction_part, volume
