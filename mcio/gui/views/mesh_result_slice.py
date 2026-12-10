"""Mesh tally results on a 2D slice: the values (or relative errors) of a result
read from a meshtal or statepoint file, coloured and drawn as a picture over the
slice. Used by both the 2D CAD view and the 2D CSG view, so the CAD and the CSG
can be compared with the same result under them."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QRectF

from ..meshes import MeshResult, PlaneSample, sample_plane

# pixels along the longer side of the picture of a result
IMAGE_PIXELS = 900
# below the tally mesh lines of the views, over their slices
Z_VALUE = 6
# how many decades the colours cover when the lower limit is left automatic
AUTO_DECADES = 8

COLORMAPS = ("viridis", "plasma", "inferno", "magma", "cividis", "CET-L4", "CET-D1")


@dataclass
class ResultLayer:
    """A mesh result and how it is drawn.

    Attributes
    ----------
    result : MeshResult
        The values and the mesh.
    visible : bool
        Whether the layer is drawn.
    energy : int | None
        The energy bin drawn, None for the total.
    quantity : str
        "value" or "error" (the relative error).
    colormap : str
        Name of a ``COLORMAPS`` colour map.
    log : bool
        Whether the colours follow the log of the values (values of zero or
        less are not drawn).
    vmin, vmax : float | None
        The values at the ends of the colour map, None to take them from the
        whole result.
    opacity : float
        0 (see through) to 1.
    """

    result: MeshResult
    visible: bool = True
    energy: int | None = None
    quantity: str = "value"
    colormap: str = "viridis"
    log: bool = True
    vmin: float | None = None
    vmax: float | None = None
    opacity: float = 0.75
    _ranges: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def name(self) -> str:
        return self.result.name

    def data(self) -> np.ndarray:
        """The (n0, n1, n2) values being drawn."""
        return self.result.field_of(self.energy, self.quantity)

    def limits(self) -> tuple[float, float]:
        """The values at the ends of the colour map: those given, else the range
        of the whole result being drawn."""
        key = (self.energy, self.quantity, self.log)
        if key not in self._ranges:
            self._ranges[key] = value_range(self.data(), self.log)
        low, high = self._ranges[key]
        low = low if self.vmin is None else self.vmin
        high = high if self.vmax is None else self.vmax
        return low, high


def value_range(data: np.ndarray, log: bool) -> tuple[float, float]:
    """The range of the values to colour. With ``log`` only the values above
    zero count and the range is at most ``AUTO_DECADES`` decades."""
    finite = data[np.isfinite(data)]
    if log:
        finite = finite[finite > 0]
    if finite.size == 0:
        return 0.0, 1.0
    low, high = float(finite.min()), float(finite.max())
    if log:
        low = max(low, high * 10.0**-AUTO_DECADES)
    if high <= low:
        high = low * 10 if log else low + 1.0
    return low, high


def colour_image(
    data: np.ndarray,
    colormap: str,
    log: bool,
    low: float,
    high: float,
    opacity: float,
) -> np.ndarray:
    """Colour a 2D array.

    Parameters
    ----------
    data : np.ndarray
        (n_u, n_v) values, NaN where nothing is drawn.
    colormap : str
        Name of the colour map.
    log : bool
        Whether the colours follow the log of the values.
    low, high : float
        The values at the ends of the colour map.
    opacity : float
        0 (see through) to 1.

    Returns
    -------
    np.ndarray
        (n_u, n_v, 4) unsigned bytes. NaN, and values of zero or less on a log
        scale, are fully transparent.
    """
    drawn = np.isfinite(data)
    if log:
        drawn &= data > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.log10(np.where(drawn, data, 1.0))
        low, high = np.log10(max(low, 1e-300)), np.log10(max(high, 1e-300))
    else:
        values = np.where(drawn, data, 0.0)
    span = high - low if high > low else 1.0
    fraction = np.clip((values - low) / span, 0.0, 1.0)
    colours = pg.colormap.get(colormap).map(fraction.ravel(), mode="byte")
    image = np.asarray(colours, dtype=np.ubyte).reshape(*data.shape, 4).copy()
    image[..., 3] = np.where(drawn, int(round(255 * np.clip(opacity, 0.0, 1.0))), 0)
    return image


class MeshResultSlice:
    """The mesh results on one plot.

    Parameters
    ----------
    plot : pg.PlotWidget
        The plot of a 2D view, which keeps its own range: the pictures are left
        out of its auto range.
    """

    def __init__(self, plot: pg.PlotWidget) -> None:
        self.plot = plot
        self._items: list = []
        # the last plane sampled of each result, as changing the colours does
        # not change the plane
        self._samples: dict[int, tuple[tuple, PlaneSample | None]] = {}

    def clear(self) -> None:
        for item in self._items:
            self.plot.removeItem(item)
        self._items = []

    def set(self, layers: list[ResultLayer], axis: int, offset: float) -> None:
        """Draw the shown results cut by the plane.

        Parameters
        ----------
        layers : list[ResultLayer]
            The results; those not visible, or not cut by the plane, are not drawn.
        axis : int
            Normal of the slice plane (0 x, 1 y, 2 z).
        offset : float
            Position of the plane along the axis.
        """
        self.clear()
        live = {id(layer.result) for layer in layers}
        self._samples = {k: v for k, v in self._samples.items() if k in live}
        for order, layer in enumerate(layers):
            if not layer.visible:
                continue
            sample = self._sample(layer, axis, offset)
            if sample is None:
                continue
            data = layer.result.plane_image(sample, layer.energy, layer.quantity)
            low, high = layer.limits()
            image = colour_image(
                data, layer.colormap, layer.log, low, high, layer.opacity
            )
            item = pg.ImageItem(image, axisOrder="col-major")
            u0, u1, v0, v1 = sample.window
            item.setRect(QRectF(u0, v0, u1 - u0, v1 - v0))
            item.setZValue(Z_VALUE + order * 0.01)
            self.plot.addItem(item, ignoreBounds=True)
            self._items.append(item)

    def _sample(
        self, layer: ResultLayer, axis: int, offset: float
    ) -> PlaneSample | None:
        key = (axis, round(float(offset), 9))
        cached = self._samples.get(id(layer.result))
        if cached is not None and cached[0] == key:
            return cached[1]
        sample = sample_plane(layer.result.grid, axis, offset, pixels=IMAGE_PIXELS)
        self._samples[id(layer.result)] = (key, sample)
        return sample
