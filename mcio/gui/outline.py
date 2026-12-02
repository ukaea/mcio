"""Where the CAD mesh crosses a slice plane: the outline drawn over the CSG slice,
and the segments the 2D CAD slice is filled from."""

from __future__ import annotations

import numpy as np

from .slice import SliceWindow


def section_segments(
    vertices: np.ndarray,
    solid_ids: np.ndarray,
    window: SliceWindow,
    visible: np.ndarray | None = None,
    clip_u: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Segments where the mesh triangles cross the slice plane.

    Parameters
    ----------
    vertices : np.ndarray
        (n, 3, 3) triangle corners.
    solid_ids : np.ndarray
        (n,) solid index of each triangle.
    window : SliceWindow
        Slice plane and window; segments above or below the window are dropped.
    visible : np.ndarray, optional
        Bool per solid, only these solids are used, by default all
    clip_u : bool, optional
        Also drop the segments left or right of the window, by default True. The
        fill needs them, as a solid's section can start left of the window.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (m, 2, 2) segment ends as (u, v), and the (m,) solid index of each.
    """
    axis = window.axis
    a_u, a_v = window.axes
    d = vertices[:, :, axis] - window.offset
    crosses = (d.min(axis=1) < 0) & (d.max(axis=1) > 0)
    if visible is not None:
        crosses &= visible[solid_ids]
    vv = vertices[:, :, a_v]
    crosses &= (vv.max(axis=1) >= window.v_min) & (vv.min(axis=1) <= window.v_max)
    if clip_u:
        uu = vertices[:, :, a_u]
        crosses &= (uu.max(axis=1) >= window.u_min) & (uu.min(axis=1) <= window.u_max)
    idx = np.flatnonzero(crosses)
    if idx.size == 0:
        return np.zeros((0, 2, 2)), np.zeros(0, dtype=np.int64)

    tri = vertices[idx].astype(np.float64)
    dd = d[idx].astype(np.float64)
    ends = []
    edge_crosses = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        da, db = dd[:, a], dd[:, b]
        crossing = (da * db) < 0
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(crossing, da / (da - db), 0.0)
        ends.append(tri[:, a] + (tri[:, b] - tri[:, a]) * t[:, None])
        edge_crosses.append(crossing)
    ends = np.stack(ends, axis=1)  # (n, 3 edges, 3)
    edge_crosses = np.stack(edge_crosses, axis=1)
    two = edge_crosses.sum(axis=1) == 2
    ends, edge_crosses = ends[two], edge_crosses[two]
    order = np.argsort(~edge_crosses, axis=1, kind="stable")[:, :2]
    pairs = ends[np.arange(ends.shape[0])[:, None], order]  # (m, 2, 3)
    return pairs[:, :, [a_u, a_v]], solid_ids[idx[two]].astype(np.int64)


def mesh_outline(
    vertices: np.ndarray,
    solid_ids: np.ndarray,
    window: SliceWindow,
    visible: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The outline of the mesh on the slice, for drawing as line pairs.

    Parameters
    ----------
    vertices : np.ndarray
        (n, 3, 3) triangle corners.
    solid_ids : np.ndarray
        (n,) solid index of each triangle.
    window : SliceWindow
        Slice plane and window; segments outside the window are dropped.
    visible : np.ndarray, optional
        Bool per solid, only these solids are outlined, by default all

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        u and v coordinates of the segment ends, in pairs (2 * n_segments,).
    """
    segments, _ = section_segments(vertices, solid_ids, window, visible)
    return segments[:, :, 0].ravel(), segments[:, :, 1].ravel()
