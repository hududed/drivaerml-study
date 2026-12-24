#!/usr/bin/env python3
"""Recompute each downloaded car's drag from its thinned surface points.

The stored fields are OpenFOAM time averages for incompressible flow, so
pressure and wall shear stress are kinematic (divided by density, m^2/s^2).
The thinned copy is a tenth of the native cells, and each stored area is already
ten times its native cell's area, so the sums need no rescaling. Which tenth was
kept adds noise; se_percent is that noise's standard error for each car.

    force = sum(pressure * outward_into_body_normal * area) - sum(shear * area)
    Cd    = force_x / (0.5 * U^2 * A_ref)

Cd is compared with force_mom_constref_all.csv (A_ref = 2.17 m^2).
"""

import argparse
import csv
import json
import os
from pathlib import Path

import torch

U_INF = 38.889  # m/s, Ashton et al. 2024
A_REF = 2.17  # m^2, constant reference frontal area
LIMIT_PERCENT = 2.0


def load(folder, name):
    return torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=True).double()


def car_forces(folder):
    position = load(folder, "surface_position_vtp")
    normal = load(folder, "surface_normal_vtp")
    area = load(folder, "surface_area_vtp").reshape(-1)
    pressure = load(folder, "surface_pressure").reshape(-1)
    shear = load(folder, "surface_wallshearstress")
    points = len(area)
    assert position.shape == normal.shape == shear.shape == (points, 3)
    assert pressure.shape == (points,)
    weighted = normal * area[:, None]
    # Divergence theorem: positive when the normals point out of the car.
    enclosed_volume = float((position * weighted).sum() / 3)
    into_body = -1.0 if enclosed_volume > 0 else 1.0
    dynamic = 0.5 * U_INF**2 * A_REF
    pressure_x = into_body * pressure * weighted[:, 0] / dynamic
    friction_x = -shear[:, 0] * area / dynamic
    # Standard error of a total estimated from a random tenth of the cells.
    standard_error = float((0.9 * ((pressure_x + friction_x) ** 2).sum()).sqrt())
    pressure_cd, friction_cd = float(pressure_x.sum()), float(friction_x.sum())
    return {"points": points, "enclosed_volume_m3": enclosed_volume,
            "area_m2": float(area.sum()),
            "cd_pressure": pressure_cd, "cd_friction": friction_cd,
            "cd": pressure_cd + friction_cd, "standard_error": standard_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("STUDY_DATA", "data")))
    parser.add_argument("--out", type=Path, default=Path("drag_check.csv"))
    args = parser.parse_args()

    cars = json.loads((args.data / "cars.json").read_text())["cars"]
    with open(args.data / "force_mom_constref_all.csv") as handle:
        published = {int(r["run"]): float(r["cd"]) for r in csv.DictReader(handle)}

    rows = []
    for car in cars:
        n = car["run"]
        row = {"run": n, **car_forces(args.data / f"run_{n}")}
        row["cd_published"] = published[n]
        row["error_percent"] = 100 * (row["cd"] - published[n]) / published[n]
        row["se_percent"] = 100 * row.pop("standard_error") / published[n]
        row["within_2_percent"] = abs(row["error_percent"]) <= LIMIT_PERCENT
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in row.items()})
    for row in rows:
        print(f"run_{row['run']}: points {row['points']} "
              f"volume {row['enclosed_volume_m3']:.2f} m3 area {row['area_m2']:.2f} m2  "
              f"Cd {row['cd']:.5f} (p {row['cd_pressure']:.5f} f {row['cd_friction']:.5f}) "
              f"published {row['cd_published']:.5f} error {row['error_percent']:+.2f}% "
              f"(noise {row['se_percent']:.2f}%)")
    passed = sum(r["within_2_percent"] for r in rows)
    print(f"{passed}/{len(rows)} cars within {LIMIT_PERCENT}%")
    raise SystemExit(0 if passed == len(rows) else 1)


if __name__ == "__main__":
    main()
