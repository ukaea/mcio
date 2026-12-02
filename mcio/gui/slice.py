"""Rasterise a 2D slice through the CSG cells, and check it for errors.

Each pixel of the slice is tested against the CSG volume of every split solid
whose bounding box crosses the slice. Three kinds of error are found:

- **overlap**: the pixel is inside two or more different cells (drawn red)
- **leak**: the pixel is inside a split solid's CSG but outside that split
  solid's CAD bounding box, i.e. the CSG covers space the CAD does not, such as
  a torus half-space reaching round to the far side of its axis (drawn magenta).
  Leaks are only found in leak check mode, which tests every split solid over
  the whole slice rather than only over its bounding box.
- **self overlap**: two split solids of the same cell overlap; MCNP takes the
  union so this is not an error, but it often goes with a leak (drawn orange)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .csgeval import CSGEvaluator, UnsupportedSurfaceError

# the two in-plane axes (u, v) for slices normal to x, y and z
PLANE_AXES: dict[int, tuple[int, int]] = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
AXIS_NAMES = "xyz"


@dataclass
class SliceWindow:
    """A slice plane and the window of it to rasterise.

    Attributes
    ----------
    axis : int
        Axis normal to the plane, 0 = x, 1 = y, 2 = z.
    offset : float
        Position of the plane along the axis.
    u_min, u_max, v_min, v_max : float
        Extent of the window in the in-plane axes (see ``PLANE_AXES``).
    nu, nv : int
        Number of pixels along u and v.
    """

    axis: int
    offset: float
    u_min: float
    u_max: float
    v_min: float
    v_max: float
    nu: int
    nv: int

    @property
    def du(self) -> float:
        return (self.u_max - self.u_min) / self.nu

    @property
    def dv(self) -> float:
        return (self.v_max - self.v_min) / self.nv

    @property
    def axes(self) -> tuple[int, int]:
        return PLANE_AXES[self.axis]

    def pixel_centres(
        self, i0: int, i1: int, j0: int, j1: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """x, y, z of the pixel centres of columns i0:i1 and rows j0:j1, flattened
        row by row."""
        u = self.u_min + (np.arange(i0, i1) + 0.5) * self.du
        v = self.v_min + (np.arange(j0, j1) + 0.5) * self.dv
        uu, vv = np.meshgrid(u, v)
        coords = [None, None, None]
        a_u, a_v = self.axes
        coords[a_u] = uu.ravel()
        coords[a_v] = vv.ravel()
        coords[self.axis] = np.full(uu.size, self.offset)
        return coords[0], coords[1], coords[2]

    def point(self, u: float, v: float) -> tuple[float, float, float]:
        """x, y, z of a point on the plane."""
        coords = [0.0, 0.0, 0.0]
        a_u, a_v = self.axes
        coords[a_u], coords[a_v], coords[self.axis] = u, v, self.offset
        return coords[0], coords[1], coords[2]


@dataclass
class CSGEntry:
    """The CSG volume of one split solid, with the cell (solid) it belongs to.

    Attributes
    ----------
    solid_index : int
        Index of the solid (and so the cell) in the session.
    split_index : int
        Index of the split solid within the solid.
    volume : Any
        MCIO volume of the split solid.
    bbox : np.ndarray
        CAD bounding box of the split solid, (x_min, x_max, y_min, y_max, z_min,
        z_max).
    check_leak : bool
        Whether leak check mode tests this entry over the whole window. Void
        cells are bounded by their octree box, so they are not tested.
    """

    solid_index: int
    split_index: int
    volume: Any
    bbox: np.ndarray
    check_leak: bool = True


@dataclass
class SliceResult:
    """Result of rasterising a slice.

    Attributes
    ----------
    window : SliceWindow
        The window rasterised.
    owner : np.ndarray
        (nv, nu) solid index of the first cell found at each pixel, -1 if none.
    count : np.ndarray
        (nv, nu) number of different cells at each pixel.
    self_overlap : np.ndarray
        (nv, nu) True where split solids of the same cell overlap.
    leak : np.ndarray
        (nv, nu) True where a split solid's CSG lies outside its CAD bounding box.
    unsupported : list[int]
        Solid indices which could not be evaluated.
    n_entries : int
        Number of split solids evaluated.
    """

    window: SliceWindow
    owner: np.ndarray
    count: np.ndarray
    self_overlap: np.ndarray
    leak: np.ndarray
    unsupported: list[int] = field(default_factory=list)
    n_entries: int = 0

    @property
    def overlap(self) -> np.ndarray:
        """(nv, nu) True where two or more cells overlap."""
        return self.count >= 2


def _pixel_range(lo: float, hi: float, origin: float, step: float, n: int):
    """Index range [i0, i1) of the pixels whose centres lie within [lo, hi]."""
    i0 = int(np.floor((lo - origin) / step - 0.5)) + 1
    i1 = int(np.floor((hi - origin) / step - 0.5)) + 1
    return max(i0, 0), min(i1, n)


def rasterise(
    entries: list[CSGEntry],
    window: SliceWindow,
    leak_check: bool = False,
    tolerance: float = 1e-4,
    evaluator: CSGEvaluator | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> SliceResult:
    """Rasterise the CSG of split solids on a slice window.

    Parameters
    ----------
    entries : list[CSGEntry]
        Split solid volumes to draw.
    window : SliceWindow
        Plane and window to rasterise.
    leak_check : bool, optional
        Test every split solid over the whole window (slow for large models,
        use with isolated solids), finding where the CSG lies outside the CAD
        bounding box, by default False
    tolerance : float, optional
        Bounding boxes are grown by this (relative to their size, plus the same
        absolute value) before they are compared with the plane, by default 1e-4
    evaluator : CSGEvaluator, optional
        Evaluator to reuse (keeps its surface cache), by default a new one
    cancelled : Callable[[], bool], optional
        Called between split solids; when it returns True the rasterising stops
        and the partial result is returned.

    Returns
    -------
    SliceResult
        Owner, overlap and leak images of the window.
    """
    evaluator = evaluator or CSGEvaluator()
    shape = (window.nv, window.nu)
    owner = np.full(shape, -1, dtype=np.int32)
    count = np.zeros(shape, dtype=np.uint16)
    stamp = np.full(shape, -1, dtype=np.int32)
    self_overlap = np.zeros(shape, dtype=bool)
    leak = np.zeros(shape, dtype=bool)
    unsupported: set[int] = set()

    a_u, a_v = window.axes
    n_evaluated = 0
    # the split solids of each cell must be next to each other for the counting
    entries = sorted(entries, key=lambda e: e.solid_index)
    for entry in entries:
        if cancelled and cancelled():
            break
        b = entry.bbox
        size = np.array([b[1] - b[0], b[3] - b[2], b[5] - b[4]])
        grow = tolerance * (np.max(size) + 1.0)
        lo = np.array([b[0], b[2], b[4]]) - grow
        hi = np.array([b[1], b[3], b[5]]) + grow

        crosses_plane = lo[window.axis] <= window.offset <= hi[window.axis]
        if leak_check and entry.check_leak:
            i0, i1, j0, j1 = 0, window.nu, 0, window.nv
        else:
            if not crosses_plane:
                continue
            i0, i1 = _pixel_range(lo[a_u], hi[a_u], window.u_min, window.du, window.nu)
            j0, j1 = _pixel_range(lo[a_v], hi[a_v], window.v_min, window.dv, window.nv)
        if i0 >= i1 or j0 >= j1:
            continue

        x, y, z = window.pixel_centres(i0, i1, j0, j1)
        try:
            mask = evaluator.inside(entry.volume, x, y, z)
        except UnsupportedSurfaceError:
            unsupported.add(entry.solid_index)
            continue
        n_evaluated += 1
        if not mask.any():
            continue

        mask = mask.reshape(j1 - j0, i1 - i0)
        rows, cols = np.nonzero(mask)
        rows = rows + j0
        cols = cols + i0

        if leak_check and entry.check_leak:
            if not crosses_plane:
                outside = np.ones(rows.size, dtype=bool)
            else:
                u = window.u_min + (cols + 0.5) * window.du
                v = window.v_min + (rows + 0.5) * window.dv
                outside = (u < lo[a_u]) | (u > hi[a_u]) | (v < lo[a_v]) | (v > hi[a_v])
            leak[rows[outside], cols[outside]] = True

        # count each cell once per pixel, however many of its split solids cover it
        cell = entry.solid_index
        seen_before = stamp[rows, cols] == cell
        self_overlap[rows[seen_before], cols[seen_before]] = True
        new_rows, new_cols = rows[~seen_before], cols[~seen_before]
        count[new_rows, new_cols] += 1
        stamp[new_rows, new_cols] = cell
        free = owner[new_rows, new_cols] < 0
        owner[new_rows[free], new_cols[free]] = cell

    return SliceResult(
        window=window,
        owner=owner,
        count=count,
        self_overlap=self_overlap,
        leak=leak,
        unsupported=sorted(unsupported),
        n_entries=n_evaluated,
    )


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs of True along each row of a 2D mask: (start, end) columns, end
    exclusive, and the row of each run."""
    padded = np.zeros((mask.shape[0], mask.shape[1] + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    change = np.diff(padded, axis=1)
    start_rows, starts = np.nonzero(change == 1)
    _, ends = np.nonzero(change == -1)
    return starts, ends, start_rows


def cell_boundaries(
    owner: np.ndarray,
    window: SliceWindow,
    n_solids: int | None = None,
    void_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Lines between the cells of a rasterised slice, along the pixel edges.

    Parameters
    ----------
    owner : np.ndarray
        (nv, nu) cell at each pixel, -1 for none.
    window : SliceWindow
        The window the owner image covers.
    n_solids : int, optional
        Cells numbered from this on are void cells; the edges between two void
        cells (the octree boxes) are left out, by default all edges are drawn
    void_only : bool, optional
        With ``n_solids``, give only the edges between two void cells instead,
        by default False

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        u and v coordinates of the line ends, in pairs, with the pixel edges in
        a straight run joined into one line.
    """
    left, right = owner[:, :-1], owner[:, 1:]
    vertical = left != right
    below, above = owner[:-1, :], owner[1:, :]
    horizontal = below != above
    if n_solids is not None:
        void_vertical = (left >= n_solids) & (right >= n_solids)
        void_horizontal = (below >= n_solids) & (above >= n_solids)
        if void_only:
            vertical &= void_vertical
            horizontal &= void_horizontal
        else:
            vertical &= ~void_vertical
            horizontal &= ~void_horizontal

    # edges between columns i and i + 1, joined down each column
    starts, ends, cols = _runs(vertical.T)
    x = window.u_min + (cols + 1) * window.du
    vu = np.column_stack([x, x])
    vv = np.column_stack(
        [window.v_min + starts * window.dv, window.v_min + ends * window.dv]
    )
    # edges between rows j and j + 1, joined along each row
    starts, ends, rows = _runs(horizontal)
    y = window.v_min + (rows + 1) * window.dv
    hu = np.column_stack(
        [window.u_min + starts * window.du, window.u_min + ends * window.du]
    )
    hv = np.column_stack([y, y])
    return (
        np.concatenate([vu.ravel(), hu.ravel()]),
        np.concatenate([vv.ravel(), hv.ravel()]),
    )


def bboxes_array(entries: list[CSGEntry]) -> np.ndarray:
    """(n, 6) array of the entries' bounding boxes."""
    if not entries:
        return np.zeros((0, 6))
    return np.array([e.bbox for e in entries], dtype=float)
