#!/usr/bin/env python3
"""Download the design numbers, drag and official lists of the two other datasets.

    python3 scripts/fetch_tables.py --data DATA

Small tables only, under 1 MB in all, into DATA/ahmedml and DATA/windsorml. Both
datasets are by Ashton and others and are licensed CC BY-SA 4.0. Standard library only.

WindsorML's summary table of design numbers leaves out ratio_length_front_rear, one of
its seven parameters. It is in each simulation's own file, so those 350 small files are
read and written together as DATA/windsorml/geo_parameters_complete.csv.
"""

import argparse
import csv
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fetch_cars import download, download_retrying

# Dataset repository, revision, and the folder its current official lists are in.
SOURCES = {
    "ahmedml": ("neashton/ahmedml", "02688c727cdb8dc8678e28abc6bbbb7e93c5fa15", "splits"),
    "windsorml": ("neashton/windsorml", "ba7e66955650b2ff0482517f256d84c1eda815e7", "splits/v2"),
}


def complete_windsor(folder):
    repo, revision, _ = SOURCES["windsorml"]

    def one(run):
        path = folder / "per_run" / f"geo_parameters_{run}.csv"
        download_retrying(repo, revision, f"run_{run}/geo_parameters_{run}.csv", path)
        with open(path) as handle:
            return {"run": run, **next(csv.DictReader(handle, skipinitialspace=True))}

    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(one, range(350)))
    with open(folder / "geo_parameters_complete.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{folder / 'geo_parameters_complete.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("STUDY_DATA", "data")))
    args = parser.parse_args()
    for name, (repo, revision, lists) in SOURCES.items():
        for source, target in (("force_mom_all.csv", "force_mom_all.csv"),
                               ("geo_parameters_all.csv", "geo_parameters_all.csv"),
                               (f"{lists}/manifest.json", "splits/manifest.json")):
            download(repo, revision, source, args.data / name / target)
            print(f"{args.data / name / target}")
    complete_windsor(args.data / "windsorml")


if __name__ == "__main__":
    main()
