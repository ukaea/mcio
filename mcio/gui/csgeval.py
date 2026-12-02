"""Point evaluation of MCIO CSG volumes.

MCIO has no point-in-cell test, so this module evaluates volumes from the
surfaces' MCNP cards. The MCNP surface definitions are a stable, documented
interface, so the evaluation does not depend on the names of the attributes
inside the MCIO surface classes.

Each surface becomes a function ``f(x, y, z)`` of numpy arrays, with the MCNP
sense: ``f < 0`` is the negative (``-``) side and ``f > 0`` the positive side.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

SurfaceFunction = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


class UnsupportedSurfaceError(Exception):
    """A surface (or macrobody) which cannot be evaluated."""


def parse_mcnp_surface_card(card: str) -> tuple[str, list[float], bool]:
    """Split an MCNP surface card into its type and parameters.

    Parameters
    ----------
    card : str
        Card text, e.g. ``'12  PX  1.5'``; the number may be ``None`` when the
        surface has not been numbered yet. Continuation lines are allowed.

    Returns
    -------
    tuple[str, list[float], bool]
        Upper case surface type, parameters and whether a transform number is
        present.
    """
    tokens = card.split()
    if len(tokens) < 2:
        raise UnsupportedSurfaceError(f"cannot parse surface card {card!r}")
    tokens = tokens[1:]  # drop the surface number (or None)
    has_transform = False
    if tokens[0].lstrip("-").isdigit():
        has_transform = True
        tokens = tokens[1:]
    surface_type = tokens[0].upper()
    try:
        params = [float(t) for t in tokens[1:]]
    except ValueError as e:
        raise UnsupportedSurfaceError(f"cannot parse surface card {card!r}") from e
    return surface_type, params, has_transform


def _plane_from_three_points(p: list[float]) -> SurfaceFunction:
    """Plane through three points with the MCNP rule for its sense."""
    p1, p2, p3 = np.array(p[0:3]), np.array(p[3:6]), np.array(p[6:9])
    normal = np.cross(p2 - p1, p3 - p1)
    d = float(normal @ p1)
    # MCNP: the origin is on the negative side; if the plane contains the origin,
    # (0, 0, inf) is positive, then (0, inf, 0), then (inf, 0, 0)
    scale = np.linalg.norm(normal)
    if abs(d) > 1e-12 * max(scale, 1.0):
        sign = 1.0 if -d < 0 else -1.0
    elif abs(normal[2]) > 1e-12 * scale:
        sign = 1.0 if normal[2] > 0 else -1.0
    elif abs(normal[1]) > 1e-12 * scale:
        sign = 1.0 if normal[1] > 0 else -1.0
    else:
        sign = 1.0 if normal[0] > 0 else -1.0
    a, b, c = sign * normal
    d = sign * d
    return lambda x, y, z: a * x + b * y + c * z - d


def _cone(
    axis: int, centre: tuple[float, float, float], t_sq: float, sheet: float
) -> SurfaceFunction:
    """Cone parallel to an axis; one sheet only if ``sheet`` is +1 or -1."""

    def f(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        coords = (x - centre[0], y - centre[1], z - centre[2])
        along = coords[axis]
        others = [coords[i] for i in range(3) if i != axis]
        value = others[0] ** 2 + others[1] ** 2 - t_sq * along**2
        if sheet:
            # points beyond the apex, on the other sheet, are outside
            value = np.where(along * sheet > 0, value, np.abs(value) + 1.0)
        return value

    return f


def _torus(
    axis: int, centre: tuple[float, float, float], a: float, b: float, c: float
) -> SurfaceFunction:
    """Elliptical torus about an axis (MCNP TX/TY/TZ)."""

    def f(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        coords = (x - centre[0], y - centre[1], z - centre[2])
        along = coords[axis]
        others = [coords[i] for i in range(3) if i != axis]
        radial = np.sqrt(others[0] ** 2 + others[1] ** 2)
        return along**2 / b**2 + (radial - a) ** 2 / c**2 - 1.0

    return f


def surface_function_from_card(card: str) -> SurfaceFunction:
    """Build the function of a surface from its MCNP card.

    Parameters
    ----------
    card : str
        MCNP surface card.

    Returns
    -------
    SurfaceFunction
        Function of numpy arrays ``x, y, z``, negative on the ``-`` side.

    Raises
    ------
    UnsupportedSurfaceError
        If the surface type is not known or the surface has a transform.
    """
    t, p, has_transform = parse_mcnp_surface_card(card)
    if has_transform:
        raise UnsupportedSurfaceError("surfaces with transforms are not supported")

    axis_of = {"X": 0, "Y": 1, "Z": 2}

    if t in ("PX", "PY", "PZ"):
        i, v = axis_of[t[1]], p[0]
        return lambda x, y, z: (x, y, z)[i] - v
    if t == "P" and len(p) == 4:
        a, b, c, d = p
        return lambda x, y, z: a * x + b * y + c * z - d
    if t in ("P", "P3P") and len(p) == 9:
        return _plane_from_three_points(p)
    if t == "SO":
        r = p[0]
        return lambda x, y, z: x**2 + y**2 + z**2 - r**2
    if t == "S":
        x0, y0, z0, r = p
        return lambda x, y, z: (x - x0) ** 2 + (y - y0) ** 2 + (z - z0) ** 2 - r**2
    if t in ("SX", "SY", "SZ"):
        i, v, r = axis_of[t[1]], p[0], p[1]

        def sphere_on_axis(x, y, z):
            coords = [x, y, z]
            coords[i] = coords[i] - v
            return coords[0] ** 2 + coords[1] ** 2 + coords[2] ** 2 - r**2

        return sphere_on_axis
    if t in ("C/X", "C/Y", "C/Z"):
        i = axis_of[t[2]]
        c1, c2, r = p

        def cylinder_parallel(x, y, z):
            others = [c for j, c in enumerate((x, y, z)) if j != i]
            return (others[0] - c1) ** 2 + (others[1] - c2) ** 2 - r**2

        return cylinder_parallel
    if t in ("CX", "CY", "CZ"):
        i, r = axis_of[t[1]], p[0]

        def cylinder_on_axis(x, y, z):
            others = [c for j, c in enumerate((x, y, z)) if j != i]
            return others[0] ** 2 + others[1] ** 2 - r**2

        return cylinder_on_axis
    if t in ("K/X", "K/Y", "K/Z"):
        i = axis_of[t[2]]
        sheet = p[4] if len(p) > 4 else 0.0
        return _cone(i, (p[0], p[1], p[2]), p[3], sheet)
    if t in ("KX", "KY", "KZ"):
        i = axis_of[t[1]]
        centre = [0.0, 0.0, 0.0]
        centre[i] = p[0]
        sheet = p[2] if len(p) > 2 else 0.0
        return _cone(i, tuple(centre), p[1], sheet)
    if t == "SQ":
        a, b, c, d, e, f_, g, x0, y0, z0 = p
        return lambda x, y, z: (
            a * (x - x0) ** 2
            + b * (y - y0) ** 2
            + c * (z - z0) ** 2
            + 2 * d * (x - x0)
            + 2 * e * (y - y0)
            + 2 * f_ * (z - z0)
            + g
        )
    if t == "GQ":
        a, b, c, d, e, f_, g, h, j, k = p
        return lambda x, y, z: (
            a * x**2
            + b * y**2
            + c * z**2
            + d * x * y
            + e * y * z
            + f_ * z * x
            + g * x
            + h * y
            + j * z
            + k
        )
    if t in ("TX", "TY", "TZ"):
        i = axis_of[t[1]]
        return _torus(i, (p[0], p[1], p[2]), p[3], p[4], p[5])
    if t == "RPP":
        x0, x1, y0, y1, z0, z1 = p

        def rpp(x, y, z):
            # negative inside: the largest signed distance to the six faces
            return np.maximum.reduce([x0 - x, x - x1, y0 - y, y - y1, z0 - z, z - z1])

        return rpp
    raise UnsupportedSurfaceError(f"surface type {t} is not supported")


class CSGEvaluator:
    """Evaluate MCIO volumes at points, caching one function per surface.

    The cache is keyed on the surface object, so it must be cleared (or a new
    evaluator made) if the surfaces of the volumes are changed.
    """

    def __init__(self) -> None:
        self._functions: dict[int, tuple[Any, SurfaceFunction]] = {}

    def surface_function(self, surface: Any) -> SurfaceFunction:
        """Function of an MCIO surface (or macrobody), from its MCNP card."""
        key = id(surface)
        cached = self._functions.get(key)
        if cached is not None and cached[0] is surface:
            return cached[1]
        function = surface_function_from_card(surface.mcnp_card.as_string)
        # keep a reference to the surface, so its id cannot be reused
        self._functions[key] = (surface, function)
        return function

    def surface_value(
        self, surface: Any, x: np.ndarray, y: np.ndarray, z: np.ndarray
    ) -> np.ndarray:
        """Value of a surface's function at points."""
        return self.surface_function(surface)(x, y, z)

    def inside(
        self, volume: Any, x: np.ndarray, y: np.ndarray, z: np.ndarray
    ) -> np.ndarray:
        """Whether each point is inside an MCIO volume.

        Parameters
        ----------
        volume : HalfVolume | And | Or
            MCIO volume (a cell's ``volume`` or a split solid's ``volume``).
        x, y, z : np.ndarray
            1D arrays of the point coordinates, all the same length.

        Returns
        -------
        np.ndarray
            Boolean array, True inside the volume.
        """
        x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
        result = np.zeros(x.shape, dtype=bool)
        self._inside(volume, x, y, z, np.arange(x.size), result)
        return result

    def _inside(
        self,
        volume: Any,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        index: np.ndarray,
        out: np.ndarray,
    ) -> None:
        """Set ``out[index]`` to whether the points at ``index`` are inside."""
        if index.size == 0:
            return
        # Volume wraps a Boolean (and keeps its physical volume)
        while type(volume).__name__ == "Volume":
            volume = volume.boolean
        sub_booleans = getattr(volume, "sub_booleans", None)
        if sub_booleans is None:
            # half volume
            f = self.surface_value(volume.surface, x[index], y[index], z[index])
            out[index] = f < 0 if volume.direction == "-" else f > 0
            return

        is_and = type(volume).__name__ == "And"
        if is_and:
            # short circuit: only points still inside are tested against the
            # next half space
            remaining = index
            for sub in sub_booleans:
                part = np.zeros(out.shape, dtype=bool)
                self._inside(sub, x, y, z, remaining, part)
                remaining = remaining[part[remaining]]
                if remaining.size == 0:
                    break
            out[index] = False
            out[remaining] = True
        else:
            remaining = index
            out[index] = False
            for sub in sub_booleans:
                part = np.zeros(out.shape, dtype=bool)
                self._inside(sub, x, y, z, remaining, part)
                out[remaining[part[remaining]]] = True
                remaining = remaining[~part[remaining]]
                if remaining.size == 0:
                    break

    def distance_estimate(
        self, surface: Any, x: np.ndarray, y: np.ndarray, z: np.ndarray, h: float
    ) -> np.ndarray:
        """Approximate distance of points from a surface, ``|f| / |grad f|``.

        Parameters
        ----------
        surface : Surface
            MCIO surface.
        x, y, z : np.ndarray
            Point coordinates.
        h : float
            Step used for the finite difference gradient.
        """
        f = self.surface_function(surface)
        f0 = f(x, y, z)
        gx = (f(x + h, y, z) - f(x - h, y, z)) / (2 * h)
        gy = (f(x, y + h, z) - f(x, y - h, z)) / (2 * h)
        gz = (f(x, y, z + h) - f(x, y, z - h)) / (2 * h)
        grad = np.sqrt(gx**2 + gy**2 + gz**2)
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.abs(f0) / grad
        return np.where(np.isfinite(d), d, np.abs(f0))


def unique_surfaces(volume: Any) -> list[Any]:
    """Surfaces of a volume, without repeats, in order of first use."""
    seen: dict[int, Any] = {}
    for surface in volume.surfaces:
        seen.setdefault(id(surface), surface)
    return list(seen.values())
