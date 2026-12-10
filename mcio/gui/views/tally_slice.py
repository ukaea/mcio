"""Mesh tallies on a 2D slice: where the slice plane cuts the mesh, its outline
and the lines between its voxels, in the colour of the tally. Used by both the 2D
CAD view and the 2D CSG view, which draw it over their slice."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF

from ..meshes import PLANE_AXES, MeshGrid, sample_plane

# the most voxel lines drawn in each direction; a finer mesh shows every nth line
MAX_LINES = 400
# pixels along the longer side of the picture of a cylindrical mesh's lines
CYLINDER_PIXELS = 1400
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
            The shown tallies: ``name``, ``rgb`` and, for a mesh, ``box`` the
            ``MeshGrid``.
        axis : int
            Normal of the slice plane (0 x, 1 y, 2 z).
        offset : float
            Position of the plane along the axis.
        """
        self.clear()
        for overlay in overlays:
            mesh = overlay.get("box")
            if mesh is None:
                continue
            lower, upper = mesh.bounds()
            if not lower[axis] <= offset <= upper[axis]:
                continue
            rgb = tuple(overlay["rgb"])
            if mesh.is_cylindrical:
                window = self._draw_cylinder(mesh, axis, offset, rgb)
            else:
                window = self._draw_rectilinear(mesh, axis, rgb)
            if window is None:
                continue
            label = pg.TextItem(overlay["name"], color=rgb, anchor=(0, 1))
            label.setPos(window[0], window[3])
            label.setZValue(Z_VALUE + 0.2)
            self.plot.addItem(label, ignoreBounds=True)
            self._items.append(label)

    def _draw_rectilinear(self, mesh: MeshGrid, axis: int, rgb: tuple) -> tuple:
        """The lines between the voxels, every nth when there are very many, and
        the outline of the mesh across the plane."""
        a_u, a_v = PLANE_AXES[axis]
        lower, upper = mesh.bounds()
        u0, u1 = lower[a_u], upper[a_u]
        v0, v1 = lower[a_v], upper[a_v]
        segments = []
        for a, vertical in ((a_u, True), (a_v, False)):
            edges = mesh.edges[a]
            step = max(1, -(-(len(edges) - 1) // MAX_LINES))
            edges = edges[1:-1:step]
            if edges.size:
                segments.append(_lines(edges, (v0, v1) if vertical else (u0, u1), vertical))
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
        return u0, u1, v0, v1

    def _draw_cylinder(
        self, mesh: MeshGrid, axis: int, offset: float, rgb: tuple
    ) -> tuple | None:
        """The bin boundaries of a cylindrical mesh across the plane, drawn as
        a picture of the boundary pixels (the circles and rays are not straight
        lines in the plane)."""
        sample = sample_plane(mesh, axis, offset, pixels=CYLINDER_PIXELS)
        if sample is None:
            return None
        lines = sample.lines()
        if not lines.any():
            return None
        image = np.zeros((*lines.shape, 4), dtype=np.ubyte)
        image[lines] = (*rgb, 210)
        item = pg.ImageItem(image, axisOrder="col-major")
        u0, u1, v0, v1 = sample.window
        item.setRect(QRectF(u0, v0, u1 - u0, v1 - v0))
        item.setZValue(Z_VALUE)
        self.plot.addItem(item, ignoreBounds=True)
        self._items.append(item)
        return sample.window
