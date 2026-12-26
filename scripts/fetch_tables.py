#!/usr/bin/env python3
"""Download the design numbers, drag and official lists of the two other datasets.

    python3 scripts/fetch_tables.py --data DATA

Small tables only, under 1 MB in all, into DATA/ahmedml and DATA/windsorml. Both
datasets are by Ashton and others and are licensed CC BY-SA 4.0. Standard library only.
"""

import argparse
import os
from pathlib import Path

from fetch_cars import download

# Dataset repository, revision, and the folder its current official lists are in.
SOURCES = {
    "ahmedml": ("neashton/ahmedml", "02688c727cdb8dc8678e28abc6bbbb7e93c5fa15", "splits"),
    "windsorml": ("neashton/windsorml", "ba7e66955650b2ff0482517f256d84c1eda815e7", "splits/v2"),
}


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


if __name__ == "__main__":
    main()
