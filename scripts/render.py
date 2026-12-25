"""Draw one car's thinned surface points as a picture (used by figures.py)."""

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import (binary_dilation, binary_erosion, binary_fill_holes,
                           distance_transform_edt, generate_binary_structure)


def load_car(cars, run, pressure=False):
    def load(name):
        path = cars / f"run_{run}" / f"{name}.pt"
        return torch.load(path, map_location="cpu", weights_only=True).float().numpy()

    car = {"position": load("surface_position_vtp").reshape(-1, 3),
           "normal": load("surface_normal_vtp").reshape(-1, 3)}
    if pressure:
        car["pressure"] = load("surface_pressure").reshape(-1)
    return car


def render_view(position, normal, colours, phi_deg, elev_deg, width, radius,
                shade, light=(-0.4, -0.7, 0.55), limits=None, pad=0.05, hide=10):
    """Orthographic point splat, nearest point wins, drawn at twice the size.

    position and normal are (N, 3) in metres, colours is (N, 3) in 0..1.
    limits is (left, right, bottom, top) in metres, to draw cars at one scale.
    """
    phi, elev = np.deg2rad(phi_deg), np.deg2rad(elev_deg)

    def rotate(v):
        x = v[:, 0] * np.cos(phi) - v[:, 1] * np.sin(phi)
        y = v[:, 0] * np.sin(phi) + v[:, 1] * np.cos(phi)
        return x, y, v[:, 2]

    x, y, z = rotate(position)
    depth = -y * np.cos(elev) + z * np.sin(elev)
    h, v = x, y * np.sin(elev) + z * np.cos(elev)
    nx, ny, nz = rotate(normal)
    lx, ly, lz = np.array(light) / np.linalg.norm(light)
    bright = 1.0 - shade + shade * np.clip(-(nx * lx + ny * ly + nz * lz), 0, 1)
    # The stored normals point into the car, so the visible outer surface has
    # a negative value here. Culling the rest keeps the far side from showing.
    keep = -ny * np.cos(elev) + nz * np.sin(elev) < 0.03
    h, v, depth = h[keep], v[keep], depth[keep]
    colour = np.clip(colours[keep] * bright[keep, None], 0, 1)

    if limits is None:
        margin = pad * max(np.ptp(h), np.ptp(v))
        limits = (h.min() - margin, h.max() + margin, v.min() - margin, v.max() + margin)
    left, right, bottom, top = limits
    w = width * 2
    scale = w / (right - left)
    height = int(np.ceil((top - bottom) * scale))
    col = np.clip(((h - left) * scale).astype(np.int64), 0, w - 1)
    row = np.clip(((top - v) * scale).astype(np.int64), 0, height - 1)

    # The points are sparse enough for the far side and the inside to show
    # through. Drop any point well behind the nearest one around its pixel.
    front = np.full(w * height, -np.inf)
    for dr in range(-hide, hide + 1):
        for dc in range(-hide, hide + 1):
            index = (np.clip(row + dr, 0, height - 1) * w + np.clip(col + dc, 0, w - 1))
            np.maximum.at(front, index, depth)
    seen = depth >= front[row * w + col] - 0.16
    col, row, depth, colour = col[seen], row[seen], depth[seen], colour[seen]

    order = np.argsort(depth)  # far to near, so a higher rank is nearer
    col, row, colour = col[order], row[order], colour[order]
    nearest = np.full(w * height, -1, dtype=np.int64)
    rank = np.arange(len(order))
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            index = (np.clip(row + dr, 0, height - 1) * w + np.clip(col + dc, 0, w - 1))
            np.maximum.at(nearest, index, rank)
    nearest = nearest.reshape(height, w)
    covered = nearest >= 0
    image = np.ones((height, w, 3))
    image[covered] = colour[nearest[covered]]

    # Fill pinholes left by the splat with the closest covered colour.
    structure = generate_binary_structure(2, 2)
    grown = binary_dilation(covered, structure=structure, iterations=12)
    solid = binary_erosion(binary_fill_holes(grown), structure=structure, iterations=12)
    fill = solid & ~covered
    _, (near_row, near_col) = distance_transform_edt(~covered, return_indices=True)
    image[fill] = image[near_row[fill], near_col[fill]]

    picture = Image.fromarray((image * 255).astype(np.uint8), "RGB")
    return picture.resize((width, round(height * width / w)), Image.LANCZOS)
