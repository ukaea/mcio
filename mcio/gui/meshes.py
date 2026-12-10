"""Mesh geometry and mesh results of the GUI.

This module has no Qt in it. A :class:`MeshGrid` is the geometry of a rectilinear
(Cartesian) or cylindrical mesh, either the one a mesh tally of the tally json
would make or the one of a mesh read from a result file, and a
:class:`MeshResult` is a grid with the values of a tally on it. The 2D views cut a
mesh with :func:`sample_plane` to draw its voxel lines and its values.

The cylindrical mesh is as MCNP and OpenMC define it: it has an origin (the
centre of its base), an axis, and a vector from which the angle is measured
anticlockwise looking down the axis towards the origin. Its three directions are
the radius, the height along the axis (from the origin) and the angle, in
radians.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RECTILINEAR = "rectilinear"
CYLINDRICAL = "cylindrical"

# the plane axis -> the model axes shown along the view's x and y
PLANE_AXES = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
# the number of pixels along the longest side of a plane sampled for drawing
SAMPLE_PIXELS = 900


def edges_from_intervals(
    lower: float, upper: list[float], bins: list[int]
) -> np.ndarray:
    """Bin edges from coarse intervals, as the MCNP IMESH/IINTS entries.

    Parameters
    ----------
    lower : float
        Start of the first coarse interval.
    upper : list[float]
        Upper bound of each coarse interval.
    bins : list[int]
        Number of equal bins in each coarse interval.

    Returns
    -------
    np.ndarray
        Every bin edge, from ``lower`` to the last upper bound.

    Raises
    ------
    ValueError
        If there is not a bin count for each interval, a count is below one, or
        the bounds do not increase.
    """
    upper = [float(u) for u in upper]
    bins = [int(b) for b in bins]
    if not upper:
        raise ValueError("give at least one upper bound")
    if len(upper) != len(bins):
        raise ValueError(
            f"there are {len(upper)} upper bounds but {len(bins)} numbers of bins, "
            "give one number of bins for each upper bound"
        )
    edges = [float(lower)]
    for bound, n_bins in zip(upper, bins):
        if n_bins < 1:
            raise ValueError("each interval needs at least one bin")
        if not bound > edges[-1]:
            raise ValueError("the upper bounds must increase from the lower bound")
        edges.extend(np.linspace(edges[-1], bound, n_bins + 1)[1:].tolist())
    return np.array(edges)


def _unit(vector) -> np.ndarray:
    v = np.asarray(vector, dtype=float)
    return v / np.linalg.norm(v)


@dataclass
class MeshGrid:
    """The geometry of a rectilinear or cylindrical mesh.

    Attributes
    ----------
    kind : str
        ``RECTILINEAR`` or ``CYLINDRICAL``.
    edges : tuple[np.ndarray, np.ndarray, np.ndarray]
        The bin edges of the three directions: x, y and z for a rectilinear
        mesh, and radius, height along the axis and angle (radians, from the
        vector) for a cylindrical one.
    origin : np.ndarray
        Centre of the base of a cylindrical mesh.
    axis : np.ndarray
        Direction of the axis of a cylindrical mesh.
    vector : np.ndarray
        Direction from which the angle of a cylindrical mesh is measured.
    """

    kind: str
    edges: tuple[np.ndarray, np.ndarray, np.ndarray]
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    vector: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))

    @classmethod
    def rectilinear(cls, x_edges, y_edges, z_edges) -> MeshGrid:
        return cls(
            RECTILINEAR,
            tuple(np.asarray(e, dtype=float) for e in (x_edges, y_edges, z_edges)),
        )

    @classmethod
    def cylindrical(
        cls,
        r_edges,
        height_edges,
        theta_edges,
        origin=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, 1.0),
        vector=(1.0, 0.0, 0.0),
    ) -> MeshGrid:
        """A cylindrical mesh.

        Raises
        ------
        ValueError
            If the axis or the vector has no length, or they are parallel.
        """
        axis = np.asarray(axis, dtype=float)
        vector = np.asarray(vector, dtype=float)
        if not np.linalg.norm(axis) or not np.linalg.norm(vector):
            raise ValueError("the axis and the vector need a direction")
        if np.linalg.norm(np.cross(axis, vector)) < 1e-9 * np.linalg.norm(
            axis
        ) * np.linalg.norm(vector):
            raise ValueError("the vector must not be parallel to the axis")
        return cls(
            CYLINDRICAL,
            tuple(
                np.asarray(e, dtype=float) for e in (r_edges, height_edges, theta_edges)
            ),
            np.asarray(origin, dtype=float),
            axis,
            vector,
        )

    @property
    def is_cylindrical(self) -> bool:
        return self.kind == CYLINDRICAL

    @property
    def shape(self) -> tuple[int, int, int]:
        """Number of bins in each direction."""
        return tuple(len(e) - 1 for e in self.edges)

    @property
    def n_cells(self) -> int:
        return int(np.prod(self.shape))

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The unit axis and the two unit vectors of a cylindrical mesh's
        angle: the first is where the angle is zero, the second at a quarter
        turn."""
        axis = _unit(self.axis)
        first = np.asarray(self.vector, dtype=float)
        first = first - np.dot(first, axis) * axis
        first /= np.linalg.norm(first)
        return axis, first, np.cross(axis, first)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper corner of the axis aligned box around the mesh (for
        a cylinder, around the whole circle at its largest radius)."""
        if not self.is_cylindrical:
            return (
                np.array([e[0] for e in self.edges]),
                np.array([e[-1] for e in self.edges]),
            )
        axis = _unit(self.axis)
        r_max = self.edges[0][-1]
        h_min, h_max = self.edges[1][0], self.edges[1][-1]
        # the circle of radius r about the axis reaches r*sqrt(1 - a_i^2) along
        # each axis i
        reach = r_max * np.sqrt(np.clip(1.0 - axis**2, 0.0, 1.0))
        ends = np.array([self.origin + h_min * axis, self.origin + h_max * axis])
        return ends.min(axis=0) - reach, ends.max(axis=0) + reach

    def cell_indices(self, points) -> tuple[np.ndarray, np.ndarray]:
        """The mesh bin of each point.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            The (n, 3) bin indices (valid where the point is inside) and a
            boolean array of whether each point is inside the mesh.
        """
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if self.is_cylindrical:
            axis, first, second = self.basis()
            d = points - self.origin
            height = d @ axis
            radial = d - np.outer(height, axis)
            coords = (
                np.linalg.norm(radial, axis=1),
                height,
                np.mod(np.arctan2(radial @ second, radial @ first), 2 * np.pi),
            )
        else:
            coords = tuple(points[:, i] for i in range(3))
        inside = np.ones(len(points), dtype=bool)
        index = np.empty((len(points), 3), dtype=np.intp)
        for i, (edges, values) in enumerate(zip(self.edges, coords)):
            inside &= (values >= edges[0]) & (values <= edges[-1])
            index[:, i] = np.clip(
                np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2
            )
        return index, inside

    def corner_points(self) -> np.ndarray:
        """The corners of the mesh bins as an (n0 + 1, n1 + 1, n2 + 1, 3) array
        (the shape of a structured grid), in the model's coordinates."""
        e0, e1, e2 = self.edges
        if not self.is_cylindrical:
            grid = np.meshgrid(e0, e1, e2, indexing="ij")
            return np.stack(grid, axis=-1)
        axis, first, second = self.basis()
        r, h, t = np.meshgrid(e0, e1, e2, indexing="ij")
        return (
            self.origin
            + h[..., None] * axis
            + (r * np.cos(t))[..., None] * first
            + (r * np.sin(t))[..., None] * second
        )

    def describe(self) -> str:
        """One line about the mesh, for the GUI."""
        n = self.shape
        if self.is_cylindrical:
            e = self.edges
            return (
                f"cylindrical, {n[0]} radial x {n[1]} height x {n[2]} angular bins = "
                f"{self.n_cells}; radius to {e[0][-1]:.4g}, height {e[1][0]:.4g} to "
                f"{e[1][-1]:.4g}, {np.degrees(e[2][-1]):.4g} degrees; origin "
                f"({self.origin[0]:.4g}, {self.origin[1]:.4g}, {self.origin[2]:.4g}) cm"
            )
        lower, upper = self.bounds()
        return (
            f"{n[0]} x {n[1]} x {n[2]} = {self.n_cells} voxels (x {lower[0]:.4g} to "
            f"{upper[0]:.4g}, y {lower[1]:.4g} to {upper[1]:.4g}, z {lower[2]:.4g} "
            f"to {upper[2]:.4g} cm)"
        )


@dataclass
class PlaneSample:
    """A mesh sampled over a plane.

    Attributes
    ----------
    index : np.ndarray
        (n_u, n_v, 3) mesh bin of each pixel (valid where ``inside``).
    inside : np.ndarray
        (n_u, n_v) whether each pixel is inside the mesh.
    window : tuple[float, float, float, float]
        u_min, u_max, v_min, v_max of the pixels in the plane.
    """

    index: np.ndarray
    inside: np.ndarray
    window: tuple[float, float, float, float]

    def lines(self) -> np.ndarray:
        """(n_u, n_v) boolean array of the pixels next to a pixel in another
        mesh bin, or outside the mesh: the voxel lines of the mesh."""
        key = (
            self.index[..., 0] * 1_000_003
            + self.index[..., 1] * 1009
            + self.index[..., 2]
        )
        key = np.where(self.inside, key, -1)
        edge = np.zeros(key.shape, dtype=bool)
        different_u = key[1:, :] != key[:-1, :]
        different_v = key[:, 1:] != key[:, :-1]
        edge[1:, :] |= different_u
        edge[:-1, :] |= different_u
        edge[:, 1:] |= different_v
        edge[:, :-1] |= different_v
        return edge & self.inside


def sample_plane(
    grid: MeshGrid,
    axis: int,
    offset: float,
    pixels: int = SAMPLE_PIXELS,
    window: tuple[float, float, float, float] | None = None,
) -> PlaneSample | None:
    """Cut a mesh with the plane normal to a model axis.

    Parameters
    ----------
    grid : MeshGrid
        The mesh.
    axis : int
        Normal of the plane (0 x, 1 y, 2 z).
    offset : float
        Position of the plane along the axis.
    pixels : int
        Pixels along the longer side of the window.
    window : tuple, optional
        u_min, u_max, v_min, v_max to sample, by default the bounds of the mesh.

    Returns
    -------
    PlaneSample | None
        The mesh bin of each pixel, None when the plane misses the mesh.
    """
    lower, upper = grid.bounds()
    if not lower[axis] <= offset <= upper[axis]:
        return None
    a_u, a_v = PLANE_AXES[axis]
    if window is None:
        window = (lower[a_u], upper[a_u], lower[a_v], upper[a_v])
    u_min, u_max, v_min, v_max = window
    du, dv = u_max - u_min, v_max - v_min
    if du <= 0 or dv <= 0:
        return None
    scale = pixels / max(du, dv)
    n_u, n_v = max(1, round(du * scale)), max(1, round(dv * scale))
    u = u_min + (np.arange(n_u) + 0.5) * du / n_u
    v = v_min + (np.arange(n_v) + 0.5) * dv / n_v
    uu, vv = np.meshgrid(u, v, indexing="ij")
    points = np.empty((n_u * n_v, 3))
    points[:, a_u] = uu.ravel()
    points[:, a_v] = vv.ravel()
    points[:, axis] = offset
    index, inside = grid.cell_indices(points)
    return PlaneSample(
        index.reshape(n_u, n_v, 3), inside.reshape(n_u, n_v), tuple(window)
    )


def _voxel_volumes(grid: MeshGrid) -> np.ndarray:
    """Volume (cm3) of each mesh bin, with the shape of the mesh."""
    d0, d1, d2 = (np.diff(e) for e in grid.edges)
    if grid.is_cylindrical:
        r = grid.edges[0]
        d0 = 0.5 * (r[1:] ** 2 - r[:-1] ** 2)
    return d0[:, None, None] * d1[None, :, None] * d2[None, None, :]


@dataclass
class MeshResult:
    """The values of a mesh tally on its mesh, read from a result file.

    Attributes
    ----------
    name : str
        Name shown in the GUI.
    path : str
        File the result was read from.
    grid : MeshGrid
        The mesh.
    particle : str
        Particle tallied, empty when not known.
    energy_edges : np.ndarray
        Energy bin edges in MeV, empty when the tally has no energy bins.
    values : np.ndarray
        (n_energy, n0, n1, n2) value in each energy bin (no rows when the tally
        has no energy bins).
    errors : np.ndarray
        The relative error of ``values``.
    total : np.ndarray
        (n0, n1, n2) value summed over the energy bins.
    total_errors : np.ndarray
        The relative error of ``total``.
    units : str
        Text for the units of the values.
    visible : bool
        Whether the result is drawn. Not part of the file.
    """

    name: str
    path: str
    grid: MeshGrid
    particle: str = ""
    energy_edges: np.ndarray = field(default_factory=lambda: np.zeros(0))
    values: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0, 0)))
    errors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0, 0)))
    total: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    total_errors: np.ndarray = field(default_factory=lambda: np.zeros((0, 0, 0)))
    units: str = ""
    visible: bool = True

    @property
    def n_energy(self) -> int:
        return int(self.values.shape[0])

    def energy_labels(self) -> list[str]:
        """Names of the energy choices: the total, then each energy bin."""
        labels = ["Total"]
        for low, high in zip(self.energy_edges[:-1], self.energy_edges[1:]):
            labels.append(f"{low:.4g} to {high:.4g} MeV")
        return labels[: 1 + self.n_energy]

    def field_of(self, energy: int | None, quantity: str = "value") -> np.ndarray:
        """The (n0, n1, n2) values or relative errors of the total (``energy``
        None) or of one energy bin."""
        if quantity == "error":
            return self.total_errors if energy is None else self.errors[energy]
        return self.total if energy is None else self.values[energy]

    def describe(self) -> str:
        """Text about the result, for the GUI."""
        lines = [self.name, self.grid.describe()]
        if self.n_energy:
            lines.append(
                f"{self.n_energy} energy bins, {self.energy_edges[0]:.4g} to "
                f"{self.energy_edges[-1]:.4g} MeV"
            )
        else:
            lines.append("one energy bin")
        if self.particle:
            lines.append(f"particle: {self.particle}")
        if self.units:
            lines.append(f"units: {self.units}")
        finite = self.total[np.isfinite(self.total)]
        if finite.size:
            lines.append(f"total: {finite.min():.3g} to {finite.max():.3g}")
        lines.append(self.path)
        return "\n".join(lines)

    def plane_image(
        self,
        sample: PlaneSample,
        energy: int | None,
        quantity: str = "value",
    ) -> np.ndarray:
        """The values (or errors) on a sampled plane as an (n_u, n_v) array,
        NaN outside the mesh."""
        data = self.field_of(energy, quantity)
        i, j, k = sample.index[..., 0], sample.index[..., 1], sample.index[..., 2]
        image = data[i, j, k].astype(float)
        image[~sample.inside] = np.nan
        return image


def divide_by_volume(grid: MeshGrid, *arrays: np.ndarray) -> list[np.ndarray]:
    """Arrays whose last three axes are the mesh bins, divided by the volume of
    each bin."""
    volume = _voxel_volumes(grid)
    return [a / volume for a in arrays]
