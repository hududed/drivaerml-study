"""Draw one car's thinned surface points as a picture (used by figures.py).

The thinned data has points but no mesh faces, so each point is drawn as a small
flat disc lying on the surface, wide enough to reach its neighbours, and the
discs are sorted by depth pixel by pixel.
"""

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import (binary_closing, distance_transform_edt,
                           generate_binary_structure, label)
from scipy.spatial import cKDTree


def load_car(cars, run, pressure=False):
    def load(name):
        path = cars / f"run_{run}" / f"{name}.pt"
        return torch.load(path, map_location="cpu", weights_only=True).float().numpy()

    car = {"position": load("surface_position_vtp").reshape(-1, 3),
           "normal": load("surface_normal_vtp").reshape(-1, 3)}
    if pressure:
        car["pressure"] = load("surface_pressure").reshape(-1)
    return car


def render_view(position, normal, colours, phi_deg, elev_deg, width,
                shade, light=(-0.4, -0.7, 0.55), limits=None, pad=0.05):
    """Orthographic view of the visible surface, drawn at twice the size.

    position and normal are (N, 3) in metres, colours is (N, 3) in 0..1.
    limits is (left, right, bottom, top) in metres, to draw cars at one scale.
    """
    phi, elev = np.deg2rad(phi_deg), np.deg2rad(elev_deg)

    def camera(vectors):
        """Rows of (across, up, towards the viewer)."""
        x = vectors[:, 0] * np.cos(phi) - vectors[:, 1] * np.sin(phi)
        y = vectors[:, 0] * np.sin(phi) + vectors[:, 1] * np.cos(phi)
        z = vectors[:, 2]
        return (x, y * np.sin(elev) + z * np.cos(elev),
                -y * np.cos(elev) + z * np.sin(elev))

    # How far apart the points are around each one; coarse on flat panels.
    spacing = cKDTree(position).query(position, k=7, workers=-1)[0][:, -1]

    h, v, depth = camera(position)
    nh, nv, nd = camera(normal)
    lx, ly, lz = np.array(light) / np.linalg.norm(light)
    x = normal[:, 0] * np.cos(phi) - normal[:, 1] * np.sin(phi)
    y = normal[:, 0] * np.sin(phi) + normal[:, 1] * np.cos(phi)
    bright = 1.0 - shade + shade * np.clip(-(x * lx + y * ly + normal[:, 2] * lz), 0, 1)
    # The stored normals point into the car, so the visible outer surface has
    # a negative value here. Back faces are left out.
    keep = nd < 0.03
    h, v, depth, nh, nv, nd = (a[keep] for a in (h, v, depth, nh, nv, nd))
    colour = np.clip(colours[keep] * bright[keep, None], 0, 1)

    if limits is None:
        margin = pad * max(np.ptp(h), np.ptp(v))
        limits = (h.min() - margin, h.max() + margin, v.min() - margin, v.max() + margin)
    left, right, bottom, top = limits
    w = width * 2
    scale = w / (right - left)
    height = int(np.ceil((top - bottom) * scale))
    across = (h - left) * scale
    down = (top - v) * scale
    col = np.floor(across).astype(np.int64)
    row = np.floor(down).astype(np.int64)
    disc = np.clip(spacing[keep] * scale, 1.5, 0.035 * scale)  # radius in pixels
    # Depth change per pixel across each disc, limited for near edge-on ones.
    facing = np.minimum(nd, -0.25)
    slope_col = -nh / facing / scale
    slope_row = nv / facing / scale

    def footprint():
        """For each pixel offset: the discs reaching it, where and how deep."""
        order = np.argsort(-disc)
        size = disc[order]
        reach = int(np.ceil(size[0]))
        for dr in range(-reach, reach + 1):
            for dc in range(-reach, reach + 1):
                count = np.searchsorted(-size, -np.hypot(dr, dc), side="right")
                if not count:
                    continue
                i = order[:count]
                r, c = row[i] + dr, col[i] + dc
                inside = (r >= 0) & (r < height) & (c >= 0) & (c < w)
                i, r, c = i[inside], r[inside], c[inside]
                off_col = c + 0.5 - across[i]
                off_row = r + 0.5 - down[i]
                z = depth[i] + slope_col[i] * off_col + slope_row[i] * off_row
                # Measured in 3D, so a disc seen at a slant looks as narrow as it is.
                deep = (z - depth[i]) * scale
                distance = (off_col**2 + off_row**2 + deep**2) / disc[i] ** 2
                on_disc = distance <= 1.0
                yield i[on_disc], (r * w + c)[on_disc], z[on_disc], distance[on_disc]

    front = np.full(w * height, -np.inf)
    for _, pixel, z, _ in footprint():
        np.maximum.at(front, pixel, z)
    # Blend the discs that lie on the front surface; anything behind is hidden.
    total = np.zeros(w * height)
    mixed = np.zeros((w * height, 3))
    for i, pixel, z, distance in footprint():
        on_top = z >= front[pixel] - 0.012
        i, pixel = i[on_top], pixel[on_top]
        weight = np.exp(-6.0 * distance[on_top]) + 1e-6
        np.add.at(total, pixel, weight)
        for channel in range(3):
            np.add.at(mixed[:, channel], pixel, weight * colour[i, channel])
    covered = total.reshape(height, w) > 0
    image = np.ones((height, w, 3))
    image[covered] = mixed[covered.ravel()] / total[covered.ravel(), None]

    # Close any pinholes left between discs with the nearest covered colour.
    structure = generate_binary_structure(2, 2)
    fill = binary_closing(covered, structure=structure, iterations=4) & ~covered
    holes, _ = label(~covered)
    fill |= ~covered & (np.bincount(holes.ravel())[holes] < 600)
    _, (near_row, near_col) = distance_transform_edt(~covered, return_indices=True)
    image[fill] = image[near_row[fill], near_col[fill]]

    picture = Image.fromarray((image * 255).astype(np.uint8), "RGB")
    return picture.resize((width, round(height * width / w)), Image.LANCZOS)
