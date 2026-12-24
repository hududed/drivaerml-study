#!/usr/bin/env python3
"""Download the surface files of DrivAerML cars from the thinned copy.

By default five training cars spread over the drag range; with --all every car in
the official split lists (484 cars, about 20 GB). Standard library only.
Re-running it skips files already present with the right checksum and resumes
partial ones, so it can be stopped at any time.
"""

import argparse
import csv
import hashlib
import http.client
import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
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


def use_interface(name):
    """Send this script's HTTPS through one network interface (Linux).

    For a machine with two networks where the default one is the slower. It binds
    this process's sockets only and changes no system setting.
    """
    def connect(address, timeout, source_address=None):
        family, kind, protocol, _, target = socket.getaddrinfo(
            *address, family=socket.AF_INET, type=socket.SOCK_STREAM)[0]
        sock = socket.socket(family, kind, protocol)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, name.encode())
        sock.settimeout(timeout)
        sock.connect(target)
        return sock

    class Connection(http.client.HTTPSConnection):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._create_connection = connect

    class Handler(urllib.request.HTTPSHandler):
        def https_open(self, request):
            return self.do_open(Connection, request, context=self._context)

    urllib.request.install_opener(urllib.request.build_opener(Handler))


def open_url(request, timeout=120):
    """urlopen that waits out rate limits and passing network errors."""
    for attempt in range(8):
        try:
            return urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise
            wait = error.headers.get("Retry-After", "")
            time.sleep(int(wait) if wait.isdigit() else min(300, 10 * 2**attempt))
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(min(300, 10 * 2**attempt))
    return urllib.request.urlopen(request, timeout=timeout)


def tree(repo, rev, folder="", recursive=False):
    """Map path -> entry for a folder of a dataset repository, following pages."""
    suffix = f"/{folder}" if folder else ""
    url = f"{HF}/api/datasets/{repo}/tree/{rev}{suffix}"
    if recursive:
        url += "?recursive=true&limit=1000"
    entries = {}
    while url:
        with open_url(url, timeout=60) as response:
            entries.update({e["path"]: e for e in json.load(response)})
            following = re.search(r'<([^>]+)>;\s*rel="next"', response.headers.get("Link", ""))
        url = following.group(1) if following else None
    return entries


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
    with open_url(request) as response:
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


def download_retrying(*arguments):
    """A connection that drops halfway is resumed from the partial file."""
    for attempt in range(5):
        try:
            return download(*arguments)
        except (OSError, RuntimeError):
            if attempt == 4:
                raise
            time.sleep(5 * 2**attempt)


def official_cars(data):
    """Every car named in any official split list."""
    manifest = json.loads((data / "splits/manifest.json").read_text())
    names = {name for split in manifest.values() if isinstance(split, list) for name in split}
    return sorted(int(name.split("_")[1]) for name in names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("STUDY_DATA", "data")))
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--all", action="store_true", help="every car in the official splits")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--interface", help="network interface to download through")
    args = parser.parse_args()
    if args.interface:
        use_interface(args.interface)

    original = {**tree(ORIGINAL, ORIGINAL_REV), **tree(ORIGINAL, ORIGINAL_REV, "splits")}
    for name in TABLES:
        download(ORIGINAL, ORIGINAL_REV, name, args.data / name, original.get(name))

    if args.all:
        cars, record = official_cars(args.data), args.data / "all_cars.json"
        listing = tree(THINNED, THINNED_REV, recursive=True)
    else:
        cars, record = pick_cars(args.data, args.count), args.data / "cars.json"
        listing = {}
        for n in cars:
            listing.update(tree(THINNED, THINNED_REV, f"run_{n}"))

    def fetch(n):
        sizes = {}
        for template in CAR_FILES:
            name = template.format(n=n)
            path = f"run_{n}/{name}"
            download_retrying(THINNED, THINNED_REV, path, args.data / path, listing[path])
            sizes[name] = listing[path]["size"]
        return {"run": n, "bytes": sum(sizes.values()), "files": sizes}

    started = time.monotonic()
    summary = {"thinned_revision": THINNED_REV, "original_revision": ORIGINAL_REV, "cars": []}
    with ThreadPoolExecutor(args.workers if args.all else 1) as pool:
        for car in pool.map(fetch, cars):
            summary["cars"].append(car)
            done = len(summary["cars"])
            print(f"{done}/{len(cars)} run_{car['run']}: {car['bytes'] / 1e6:.1f} MB "
                  f"({time.monotonic() - started:.0f} s)", flush=True)
    record.write_text(json.dumps(summary, indent=2) + "\n")
    total = sum(car["bytes"] for car in summary["cars"])
    print(f"done: {len(cars)} cars, {total / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
