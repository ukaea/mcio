"""Place cell and surface numbers on a rasterised slice."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .csgeval import CSGEvaluator, UnsupportedSurfaceError, unique_surfaces
from .slice import SliceResult


@dataclass
class Label:
    """A number to draw at a point (u, v) of the slice."""

    u: float
    v: float
    text: str
    solid_index: int


def cell_labels(
    result: SliceResult,
    numbers: dict[int, int],
    min_pixels: int = 30,
    max_labels: int = 400,
) -> list[Label]:
    """One label per cell, at the owned pixel nearest the cell's centroid.

    Parameters
    ----------
    result : SliceResult
        Rasterised slice.
    numbers : dict[int, int]
        Cell number of each solid index.
    min_pixels : int, optional
        Cells covering fewer pixels are not labelled, by default 30
    max_labels : int, optional
        Only the largest cells are labelled, by default 400
    """
    owner = result.owner
    w = result.window
    flat = owner.ravel()
    inside = flat >= 0
    if not inside.any():
        return []
    ids = flat[inside]
    pix = np.flatnonzero(inside)
    rows, cols = np.divmod(pix, owner.shape[1])

    order = np.argsort(ids, kind="stable")
    ids_sorted = ids[order]
    unique_ids, starts, counts = np.unique(
        ids_sorted, return_index=True, return_counts=True
    )
    keep = counts >= min_pixels
    unique_ids, starts, counts = unique_ids[keep], starts[keep], counts[keep]
    biggest = np.argsort(-counts)[:max_labels]

    labels = []
    for k in biggest:
        solid = int(unique_ids[k])
        if solid not in numbers:
            continue
        sel = order[starts[k] : starts[k] + counts[k]]
        r, c = rows[sel], cols[sel]
        r_mean, c_mean = r.mean(), c.mean()
        nearest = np.argmin((r - r_mean) ** 2 + (c - c_mean) ** 2)
        labels.append(
            Label(
                u=w.u_min + (c[nearest] + 0.5) * w.du,
                v=w.v_min + (r[nearest] + 0.5) * w.dv,
                text=str(numbers[solid]),
                solid_index=solid,
            )
        )
    return labels


def surface_labels(
    result: SliceResult,
    volumes: Callable[[int], Any],
    evaluator: CSGEvaluator | None = None,
    min_pixels: int = 8,
    max_labels: int = 400,
) -> list[Label]:
    """Surface numbers along the cell boundaries of a slice.

    Each boundary pixel is given the surface of its cell nearest to it, and each
    surface is labelled once per cell, at the middle of its boundary pixels.

    Parameters
    ----------
    result : SliceResult
        Rasterised slice.
    volumes : Callable[[int], Any]
        Returns the CSG volume of the cell of a solid index (None if there is
        none).
    evaluator : CSGEvaluator, optional
        Evaluator to reuse, by default a new one
    min_pixels : int, optional
        Surfaces bounding fewer boundary pixels are not labelled, by default 8
    max_labels : int, optional
        Maximum number of labels, by default 400
    """
    evaluator = evaluator or CSGEvaluator()
    owner = result.owner
    w = result.window

    # pixels with a neighbour of another cell (or of no cell), on both sides
    boundary = np.zeros(owner.shape, dtype=bool)
    across = owner[:, :-1] != owner[:, 1:]
    boundary[:, :-1] |= across
    boundary[:, 1:] |= across
    across = owner[:-1, :] != owner[1:, :]
    boundary[:-1, :] |= across
    boundary[1:, :] |= across
    boundary &= owner >= 0
    rows, cols = np.nonzero(boundary)
    if rows.size == 0:
        return []
    cells = owner[rows, cols]

    h = 0.25 * min(w.du, w.dv)
    candidates: list[tuple[int, Label]] = []
    for solid in np.unique(cells):
        volume = volumes(int(solid))
        if volume is None:
            continue
        sel = cells == solid
        r, c = rows[sel], cols[sel]
        u = w.u_min + (c + 0.5) * w.du
        v = w.v_min + (r + 0.5) * w.dv
        x, y, z = _plane_points(w, u, v)
        surfaces = [s for s in unique_surfaces(volume) if s.number is not None]
        if not surfaces:
            continue
        try:
            distances = np.array(
                [evaluator.distance_estimate(s, x, y, z, h) for s in surfaces]
            )
        except UnsupportedSurfaceError:
            continue
        nearest = np.argmin(distances, axis=0)
        for k, surface in enumerate(surfaces):
            on_surface = np.flatnonzero(nearest == k)
            if on_surface.size < min_pixels:
                continue
            # the boundary pixel nearest the middle of this surface's pixels
            uu, vv = u[on_surface], v[on_surface]
            mid = np.argmin((uu - uu.mean()) ** 2 + (vv - vv.mean()) ** 2)
            candidates.append(
                (
                    on_surface.size,
                    Label(
                        float(uu[mid]), float(vv[mid]), str(surface.number), int(solid)
                    ),
                )
            )

    candidates.sort(key=lambda item: -item[0])
    # a surface shared by two cells is labelled once where the labels coincide
    labels: list[Label] = []
    placed: set[tuple[str, int, int]] = set()
    for _, label in candidates:
        key = (label.text, round(label.u / (10 * w.du)), round(label.v / (10 * w.dv)))
        if key in placed:
            continue
        placed.add(key)
        labels.append(label)
        if len(labels) >= max_labels:
            break
    return labels


def _plane_points(w, u: np.ndarray, v: np.ndarray):
    """x, y, z arrays of points (u, v) on the slice plane."""
    coords = [None, None, None]
    a_u, a_v = w.axes
    coords[a_u], coords[a_v] = u, v
    coords[w.axis] = np.full(u.shape, w.offset)
    return coords[0], coords[1], coords[2]
