#!/usr/bin/env python3
"""Diagnosis: recompute one car's drag from the original, unthinned surface.

Tells apart a wrong formula from noise added by thinning. It downloads the car's
native surface file (about 660 MB), which the study itself does not use.

    uv run --no-project --with vtk==9.7.1 --with numpy drag_full_mesh.py 439
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from fetch_cars import ORIGINAL, ORIGINAL_REV, download, tree

U_INF, A_REF = 38.889, 2.17


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int)
    parser.add_argument("--data", type=Path, default=Path(os.environ.get("STUDY_DATA", "data")))
    args = parser.parse_args()

    name = f"run_{args.run}/boundary_{args.run}.vtp"
    listing = tree(ORIGINAL, ORIGINAL_REV, f"run_{args.run}")
    path = args.data / "native" / name
    download(ORIGINAL, ORIGINAL_REV, name, path, listing[name])

    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    cells = reader.GetOutput().GetCellData()
    pressure = vtk_to_numpy(cells.GetArray("pMeanTrim")).astype(np.float64)
    shear = vtk_to_numpy(cells.GetArray("wallShearStressMeanTrim")).astype(np.float64)

    # Area vector of each polygon (length = area, direction = face normal).
    mesh = reader.GetOutput()
    points = vtk_to_numpy(mesh.GetPoints().GetData()).astype(np.float64)
    polys = mesh.GetPolys()
    offsets = vtk_to_numpy(polys.GetOffsetsArray())
    ids = vtk_to_numpy(polys.GetConnectivityArray())
    sizes = np.diff(offsets)
    following = np.arange(1, len(ids) + 1)
    following[offsets[1:] - 1] = offsets[:-1]
    origin = np.repeat(points[ids[offsets[:-1]]], sizes, axis=0)
    cross = np.cross(points[ids] - origin, points[ids[following]] - origin)
    area_vector = 0.5 * np.add.reduceat(cross, offsets[:-1], axis=0)
    centres = np.add.reduceat(points[ids], offsets[:-1], axis=0) / sizes[:, None]
    area = np.linalg.norm(area_vector, axis=1)

    volume = (centres * area_vector).sum() / 3
    into_body = -1.0 if volume > 0 else 1.0
    dynamic = 0.5 * U_INF**2 * A_REF
    cd_pressure = into_body * (pressure * area_vector[:, 0]).sum() / dynamic
    cd_friction = (-shear[:, 0] * area).sum() / dynamic
    with open(args.data / "force_mom_constref_all.csv") as handle:
        published = next(float(r["cd"]) for r in csv.DictReader(handle) if int(r["run"]) == args.run)
    cd = cd_pressure + cd_friction
    print(json.dumps({
        "run": args.run, "cells": int(len(area)), "area_m2": round(float(area.sum()), 3),
        "enclosed_volume_m3": round(float(volume), 3),
        "cd_pressure": round(float(cd_pressure), 5), "cd_friction": round(float(cd_friction), 5),
        "cd": round(float(cd), 5), "cd_published": round(published, 5),
        "error_percent": round(float(100 * (cd / published - 1)), 3),
    }, indent=2))


if __name__ == "__main__":
    main()
