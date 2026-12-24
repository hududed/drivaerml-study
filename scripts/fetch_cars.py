#!/usr/bin/env python3
"""Download the surface files of a few DrivAerML cars from the thinned copy.

Standard library only. Re-running it skips files already present with the right
checksum and resumes partial ones.
"""

import argparse
import csv
import hashlib
import json
import os
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
ORIGINAL = "neashton/drivaerml"
ORIGINAL_REV = "5d448b209bf654503c64ce7261c34fa125f46392"
THINNED = "mistralai/DrivAerML_subsampled_10x"
THINNED_REV = "a7c662e06e169396427c12e54c6d0d11d5b84dd0"

TABLES = [
    "force_mom_constref_all.csv",
    "force_mom_all.csv",
    "geo_parameters_all.csv",
    "splits/manifest.json",
]
CAR_FILES = [
    "geo_ref_{n}.csv",
    "surface_position_vtp.pt",
    "surface_normal_vtp.pt",
    "surface_area_vtp.pt",
    "surface_pressure.pt",
    "surface_wallshearstress.pt",
    "surface_position_stl_resampled100k.pt",
    "surface_normal_stl_resampled100k.pt",
]


def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def tree(repo, rev, folder=""):
    """Map path -> entry for one folder of a dataset repository."""
    suffix = f"/{folder}" if folder else ""
    return {e["path"]: e for e in get_json(f"{HF}/api/datasets/{repo}/tree/{rev}{suffix}")}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(repo, rev, path, dest, entry=None):
    """Fetch one file, resuming a partial download, and verify it."""
    expected_hash = (entry or {}).get("lfs", {}).get("oid")
    expected_size = (entry or {}).get("size")
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        if expected_hash is None or sha256(dest) == expected_hash:
            return
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    have = partial.stat().st_size if partial.exists() else 0
    if expected_size is not None and have >= expected_size:
        have = 0
    request = urllib.request.Request(f"{HF}/datasets/{repo}/resolve/{rev}/{path}")
    if have:
        request.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(request, timeout=120) as response:
        mode = "ab" if response.status == 206 else "wb"
        with open(partial, mode) as handle:
            for block in iter(lambda: response.read(1 << 20), b""):
                handle.write(block)
    if expected_size is not None and partial.stat().st_size != expected_size:
        raise RuntimeError(f"{path}: got {partial.stat().st_size} bytes, expected {expected_size}")
    if expected_hash is not None and sha256(partial) != expected_hash:
        partial.unlink()
        raise RuntimeError(f"{path}: checksum mismatch")
    os.replace(partial, dest)


def pick_cars(data, count):
    """Cars from the official training split, spread evenly over published drag.

    The validation and test cars are left untouched.
    """
    train = set(json.loads((data / "splits/manifest.json").read_text())["full_train"])
    with open(data / "force_mom_constref_all.csv") as handle:
        drag = sorted((float(r["cd"]), int(r["run"])) for r in csv.DictReader(handle)
                      if f"run_{r['run']}" in train)
    return [drag[round(i * (len(drag) - 1) / max(count - 1, 1))][1] for i in range(count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("STUDY_DATA", "data")))
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()

    original = {**tree(ORIGINAL, ORIGINAL_REV), **tree(ORIGINAL, ORIGINAL_REV, "splits")}
    for name in TABLES:
        download(ORIGINAL, ORIGINAL_REV, name, args.data / name, original.get(name))

    cars = pick_cars(args.data, args.count)
    summary = {"thinned_revision": THINNED_REV, "original_revision": ORIGINAL_REV, "cars": []}
    for n in cars:
        run = f"run_{n}"
        listing = tree(THINNED, THINNED_REV, run)
        sizes = {}
        for template in CAR_FILES:
            name = template.format(n=n)
            path = f"{run}/{name}"
            download(THINNED, THINNED_REV, path, args.data / path, listing[path])
            sizes[name] = listing[path]["size"]
        summary["cars"].append({"run": n, "bytes": sum(sizes.values()), "files": sizes})
        print(f"{run}: {sum(sizes.values()) / 1e6:.1f} MB", flush=True)
    (args.data / "cars.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
