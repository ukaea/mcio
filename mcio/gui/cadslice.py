"""A filled 2D slice of the CAD, from the mesh, drawn in the same style as the
CSG slice so the two can be compared side by side.

Each solid's section is filled row by row with the even-odd rule: along a row of
pixel centres, the section's edges are crossed in pairs, and the pixels between
each pair are inside. Pixels inside two or more solids are where the CAD itself
overlaps (an interference in the STEP file).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .outline import section_segments
from .slice import SliceWindow


@dataclass
class CadSliceResult:
    """A rasterised CAD slice.

    Attributes
    ----------
    window : SliceWindow
        The window rasterised.
    owner : np.ndarray
        (nv, nu) solid index at each pixel, -1 for none, -2 where solids overlap.
    count : np.ndarray
        (nv, nu) number of solids at each pixel.
    spans : tuple of np.ndarray
        Row, first column, end column (exclusive) and solid of each filled span.
    """

    window: SliceWindow
    owner: np.ndarray
    count: np.ndarray
    spans: tuple = ()

    def solids_at(self, i: int, j: int) -> list[int]:
        """Solids covering the pixel in column i of row j."""
        if not self.spans:
            return []
        rows, c0, c1, sid = self.spans
        inside = (rows == j) & (c0 <= i) & (c1 > i)
        return sorted({int(s) for s in sid[inside]})

    @property
    def overlap(self) -> np.ndarray:
        """(nv, nu) True where two or more solids overlap."""
        return self.count >= 2


def rasterise_mesh(
    vertices: np.ndarray,
    solid_ids: np.ndarray,
    window: SliceWindow,
    visible: np.ndarray | None = None,
    solid_bboxes: np.ndarray | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> CadSliceResult:
    """Fill the sections of the solids on a slice window.

    Parameters
    ----------
    vertices : np.ndarray
        (n, 3, 3) triangle corners.
    solid_ids : np.ndarray
        (n,) solid index of each triangle.
    window : SliceWindow
        Plane and window to rasterise.
    visible : np.ndarray, optional
        Bool per solid, only these solids are filled, by default all
    solid_bboxes : np.ndarray, optional
        (n_solids, 6) bounding boxes; solids clear of the window are skipped
        before the mesh is cut, by default no culling
    cancelled : Callable[[], bool], optional
        When it returns True the fill stops and an empty result is returned.

    Returns
    -------
    CadSliceResult
        Owner and count images of the window.
    """
    shape = (window.nv, window.nu)
    owner = np.full(shape, -1, dtype=np.int64)
    count = np.zeros(shape, dtype=np.int32)
    empty = CadSliceResult(window, owner, count)

    if solid_bboxes is not None and len(solid_bboxes):
        a_u, a_v = window.axes
        b = solid_bboxes
        near = (
            (b[:, 2 * window.axis] <= window.offset)
            & (b[:, 2 * window.axis + 1] >= window.offset)
            & (b[:, 2 * a_u + 1] >= window.u_min)
            & (b[:, 2 * a_u] <= window.u_max)
            & (b[:, 2 * a_v + 1] >= window.v_min)
            & (b[:, 2 * a_v] <= window.v_max)
        )
        visible = near if visible is None else (visible & near)
        if not visible.any():
            return empty

    segments, sids = section_segments(
        vertices, solid_ids, window, visible, clip_u=False
    )
    if cancelled and cancelled():
        return empty
    if sids.size == 0:
        return empty

    # rows whose pixel centre v is in [v_a, v_b) of each segment (half open, so a
    # vertex shared by two segments is crossed once)
    va, vb = segments[:, 0, 1], segments[:, 1, 1]
    ua, ub = segments[:, 0, 0], segments[:, 1, 0]
    swap = va > vb
    va, vb = np.where(swap, vb, va), np.where(swap, va, vb)
    ua, ub = np.where(swap, ub, ua), np.where(swap, ua, ub)
    keep = vb > va
    va, vb, ua, ub, sids = va[keep], vb[keep], ua[keep], ub[keep], sids[keep]

    j0 = np.ceil((va - window.v_min) / window.dv - 0.5).astype(np.int64)
    j1 = np.ceil((vb - window.v_min) / window.dv - 0.5).astype(np.int64)
    j0 = np.clip(j0, 0, window.nv)
    j1 = np.clip(j1, 0, window.nv)
    n_rows = j1 - j0
    has = n_rows > 0
    if not has.any():
        return empty
    va, vb, ua, ub, sids = va[has], vb[has], ua[has], ub[has], sids[has]
    j0, n_rows = j0[has], n_rows[has]

    # one crossing per (segment, row)
    seg = np.repeat(np.arange(sids.size), n_rows)
    offsets = np.arange(seg.size) - np.repeat(np.cumsum(n_rows) - n_rows, n_rows)
    row = j0[seg] + offsets
    v = window.v_min + (row + 0.5) * window.dv
    t = (v - va[seg]) / (vb[seg] - va[seg])
    u = ua[seg] + t * (ub[seg] - ua[seg])
    sid = sids[seg]

    if cancelled and cancelled():
        return empty

    # sort by solid, row and u; pair up the crossings of each (solid, row)
    order = np.lexsort((u, row, sid))
    u, row, sid = u[order], row[order], sid[order]
    key_change = np.ones(u.size, dtype=bool)
    key_change[1:] = (row[1:] != row[:-1]) | (sid[1:] != sid[:-1])
    group_start = np.maximum.accumulate(np.where(key_change, np.arange(u.size), 0))
    rank = np.arange(u.size) - group_start
    start = rank % 2 == 0
    # a start needs an end in its own group (an open section leaves one alone)
    has_end = np.zeros(u.size, dtype=bool)
    has_end[:-1] = start[:-1] & ~key_change[1:]
    s = np.flatnonzero(has_end)
    e = s + 1

    c0 = np.ceil((u[s] - window.u_min) / window.du - 0.5).astype(np.int64)
    c1 = np.ceil((u[e] - window.u_min) / window.du - 0.5).astype(np.int64)
    c0 = np.clip(c0, 0, window.nu)
    c1 = np.clip(c1, 0, window.nu)
    span = c1 > c0
    rows, c0, c1, span_sid = row[s][span], c0[span], c1[span], sid[s][span]

    # count with a running sum along each row; the owner is the sum of the solid
    # indices, exact where one solid covers the pixel
    diff = np.zeros((window.nv, window.nu + 1), dtype=np.int32)
    np.add.at(diff, (rows, c0), 1)
    np.add.at(diff, (rows, c1), -1)
    ids = np.zeros((window.nv, window.nu + 1), dtype=np.int64)
    np.add.at(ids, (rows, c0), span_sid)
    np.add.at(ids, (rows, c1), -span_sid)
    count = np.cumsum(diff, axis=1)[:, : window.nu]
    id_sum = np.cumsum(ids, axis=1)[:, : window.nu]

    # where solids overlap the sum is meaningless, solids_at() finds them
    owner = np.where(count == 1, id_sum, np.where(count >= 2, -2, -1))
    return CadSliceResult(window, owner, count, (rows, c0, c1, span_sid))
