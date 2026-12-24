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
from pathlib import Path

import study

LIMIT_PERCENT = 2.0


def car_forces(run, data):
    car = study.load_car(run, data)
    pressure_x, friction_x, volume = study.drag_parts(car, car["pressure"], car["shear"])
    # Standard error of a total estimated from a random tenth of the cells.
    standard_error = float((0.9 * ((pressure_x + friction_x) ** 2).sum()).sqrt())
    pressure_cd, friction_cd = float(pressure_x.sum()), float(friction_x.sum())
    return {"points": len(car["area"]), "enclosed_volume_m3": volume,
            "area_m2": float(car["area"].double().sum()),
            "cd_pressure": pressure_cd, "cd_friction": friction_cd,
            "cd": pressure_cd + friction_cd, "standard_error": standard_error}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=study.DATA)
    parser.add_argument("--out", type=Path, default=Path("drag_check.csv"))
    parser.add_argument("--tuning-cars", action="store_true",
                        help="every training and validation car of the full split, "
                             "in place of the five")
    args = parser.parse_args()

    if args.tuning_cars:
        runs = sorted(study.tuning_runs("full", "train", args.data)
                      + study.tuning_runs("full", "val", args.data))
    else:
        cars = json.loads((args.data / "cars.json").read_text())["cars"]
        runs = [car["run"] for car in cars]
    with open(args.data / "force_mom_constref_all.csv") as handle:
        published = {int(r["run"]): float(r["cd"]) for r in csv.DictReader(handle)}

    rows = []
    for n in runs:
        row = {"run": n, **car_forces(n, args.data)}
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
    for row in [] if args.tuning_cars else rows:
        print(f"run_{row['run']}: points {row['points']} "
              f"volume {row['enclosed_volume_m3']:.2f} m3 area {row['area_m2']:.2f} m2  "
              f"Cd {row['cd']:.5f} (p {row['cd_pressure']:.5f} f {row['cd_friction']:.5f}) "
              f"published {row['cd_published']:.5f} error {row['error_percent']:+.2f}% "
              f"(noise {row['se_percent']:.2f}%)")
    errors = [r["error_percent"] for r in rows]
    print(f"difference from published: mean {sum(errors) / len(errors):+.2f}%, "
          f"root mean square {(sum(e * e for e in errors) / len(errors)) ** 0.5:.2f}%, "
          f"largest {max(errors, key=abs):+.2f}%")
    passed = sum(r["within_2_percent"] for r in rows)
    print(f"{passed}/{len(rows)} cars within {LIMIT_PERCENT}%")
    raise SystemExit(0 if passed == len(rows) else 1)


if __name__ == "__main__":
    main()
