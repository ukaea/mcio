"""Mesh tallies on a 2D slice: where the slice plane cuts the mesh box, its outline
and the lines between its voxels, in the colour of the tally. Used by both the 2D
CAD view and the 2D CSG view, which draw it over their slice."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg

# the plane axis -> the model axes shown along the view's x and y
PLANE_AXES = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
# the most voxel lines drawn in each direction; a finer mesh shows every nth line
MAX_LINES = 400
Z_VALUE = 8


def _lines(edges: np.ndarray, other: tuple[float, float], vertical: bool) -> np.ndarray:
    """Segment end points (pairs) of lines at the edges across the other range."""
    n = len(edges)
    out = np.empty((2 * n, 2))
    if vertical:
        out[0::2, 0] = out[1::2, 0] = edges
        out[0::2, 1], out[1::2, 1] = other
    else:
        out[0::2, 1] = out[1::2, 1] = edges
        out[0::2, 0], out[1::2, 0] = other
    return out


class TallySliceLines:
    """The mesh tallies on one plot.

    Parameters
    ----------
    plot : pg.PlotWidget
        The plot of a 2D view, which keeps its own range: the items are left out
        of its auto range.
    """

    def __init__(self, plot: pg.PlotWidget) -> None:
        self.plot = plot
        self._items: list = []

    def clear(self) -> None:
        for item in self._items:
            self.plot.removeItem(item)
        self._items = []

    def set(self, overlays: list[dict], axis: int, offset: float) -> None:
        """Draw the mesh tallies cut by the plane (the other overlays are not
        drawn here).

        Parameters
        ----------
        overlays : list[dict]
            The shown tallies: ``name``, ``rgb`` and, for a mesh, ``box`` of the
            lower corner, upper corner and voxels.
        axis : int
            Normal of the slice plane (0 x, 1 y, 2 z).
        offset : float
            Position of the plane along the axis.
        """
        self.clear()
        a_u, a_v = PLANE_AXES[axis]
        for overlay in overlays:
            box = overlay.get("box")
            if box is None:
                continue
            lower, upper, dims = (np.asarray(b, dtype=float) for b in box)
            if not lower[axis] <= offset <= upper[axis]:
                continue
            rgb = tuple(overlay["rgb"])
            u0, u1 = lower[a_u], upper[a_u]
            v0, v1 = lower[a_v], upper[a_v]

            # the lines between the voxels, every nth when there are very many
            segments = []
            for a, vertical in ((a_u, True), (a_v, False)):
                n = int(dims[a])
                step = max(1, -(-n // MAX_LINES))
                edges = np.linspace(lower[a], upper[a], n + 1)[1:-1:step]
                if edges.size:
                    segments.append(
                        _lines(edges, (v0, v1) if vertical else (u0, u1), vertical)
                    )
            if segments:
                points = np.concatenate(segments)
                grid = pg.PlotDataItem(
                    points[:, 0],
                    points[:, 1],
                    connect="pairs",
                    pen=pg.mkPen((*rgb, 120), width=1),
                )
                grid.setZValue(Z_VALUE)
                self.plot.addItem(grid, ignoreBounds=True)
                self._items.append(grid)

            outline = pg.PlotDataItem(
                [u0, u1, u1, u0, u0],
                [v0, v0, v1, v1, v0],
                pen=pg.mkPen((*rgb, 255), width=2),
            )
            outline.setZValue(Z_VALUE + 0.1)
            self.plot.addItem(outline, ignoreBounds=True)
            self._items.append(outline)

            label = pg.TextItem(overlay["name"], color=rgb, anchor=(0, 1))
            label.setPos(u0, v1)
            label.setZValue(Z_VALUE + 0.2)
            self.plot.addItem(label, ignoreBounds=True)
            self._items.append(label)
