"""Tallies in the GUI: reading and writing the tally json of ``mcio decompose -t``,
matching a tally to solids, and the mesh of a mesh tally.

This module has no Qt in it. The json is the one the MCIO API reads (see
``Decomposer.tallies_from_json``): each key is a label matched, as a substring,
against the joined structure path of every solid, and its value holds the tally
data with a ``tally_type``. The GUI only reads the geometry it needs to draw; it
does not build MCIO tallies.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mcio.gui.meshes import MeshGrid, edges_from_intervals

MESH = "fluencemeshtally"
CYLINDRICAL_MESH = "fluencecylindricalmeshtally"
VOLUME_FLUENCE = "volumefluencetally"
ENERGY_DEPOSITION = "energydepositiontally"
PULSE_HEIGHT = "pulseheighttally"
SURFACE_FLUENCE = "surfacefluencetally"
SURFACE_CURRENT = "surfacecurrent"

# the tally types of the json, with the name shown in the GUI
TALLY_TYPES: dict[str, str] = {
    MESH: "Mesh flux (rectilinear)",
    CYLINDRICAL_MESH: "Mesh flux (cylindrical)",
    VOLUME_FLUENCE: "Cell flux",
    ENERGY_DEPOSITION: "Energy deposition",
    PULSE_HEIGHT: "Pulse height",
    SURFACE_FLUENCE: "Surface flux",
    SURFACE_CURRENT: "Surface current",
}
# tallies over the cells of the matched solids
CELL_TYPES = (VOLUME_FLUENCE, ENERGY_DEPOSITION, PULSE_HEIGHT)
# the json cannot name surfaces, so these are listed but cannot be drawn
SURFACE_TYPES = (SURFACE_FLUENCE, SURFACE_CURRENT)
# the types the GUI adds (the others can be read from a json)
ADDABLE_TYPES = (MESH, CYLINDRICAL_MESH, VOLUME_FLUENCE, ENERGY_DEPOSITION, PULSE_HEIGHT)

DEFAULT_PARTICLES = ["neutron"]
DEFAULT_RESOLUTION = 10.0

# one colour per tally, repeating after the last
PALETTE: list[tuple[int, int, int]] = [
    (0, 130, 202),  # blue
    (201, 36, 44),  # red
    (0, 111, 69),  # green
    (214, 150, 0),  # amber
    (124, 58, 237),  # violet
    (13, 148, 136),  # teal
    (219, 39, 119),  # pink
    (100, 116, 139),  # slate
]

# the mesh parameters, as the API names them. A rectilinear mesh starts at the
# lower corner and each axis has one or more coarse intervals, which end at the
# values of the _max list and are divided into the matching number of _bins
RECT_SCALARS = ("x_min", "y_min", "z_min")
RECT_LISTS = ("x_max", "y_max", "z_max", "x_bins", "y_bins", "z_bins")
# a cylindrical mesh has the origin and directions, then the same for the
# radius, height and angle (theta, in radians)
CYL_SCALARS = ("x0", "y0", "z0")
CYL_VECTORS = ("axis", "vector")
CYL_LISTS = (
    "radial_max",
    "radial_bins",
    "height_max",
    "height_bins",
    "theta_max",
    "theta_bins",
)
BOUND_KEYS = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
# the older keys for the number of bins
LEGACY_INTERVAL_KEYS = {"x_ints": "x_bins", "y_ints": "y_bins", "z_ints": "z_bins"}
PARAM_KEYS = (*RECT_SCALARS, *RECT_LISTS, *CYL_SCALARS, *CYL_VECTORS, *CYL_LISTS)
# the json keys the GUI handles itself; any others are kept and written back
KNOWN_KEYS = {
    "tally_type",
    "comment",
    "particles",
    "energies",
    "resolution",
    "extension",
    *PARAM_KEYS,
    *LEGACY_INTERVAL_KEYS,
}

# the mesh a type of tally has when it has no parameters
DEFAULT_RECTILINEAR: dict = {
    "x_min": 0.0,
    "y_min": 0.0,
    "z_min": 0.0,
    "x_max": [1.0],
    "y_max": [1.0],
    "z_max": [1.0],
    "x_bins": [1],
    "y_bins": [1],
    "z_bins": [1],
}
DEFAULT_CYLINDER: dict = {
    "x0": 0.0,
    "y0": 0.0,
    "z0": 0.0,
    "axis": [0.0, 0.0, 1.0],
    "vector": [1.0, 0.0, 0.0],
    "radial_max": [1.0],
    "radial_bins": [1],
    "height_max": [1.0],
    "height_bins": [1],
    "theta_max": [math.tau],
    "theta_bins": [1],
}


def group_structures() -> dict[int, list[float]]:
    """The FISPACT group structures of ``mcio.data`` (energy bounds in MeV),
    keyed by the number of groups."""
    from mcio.data import GROUP_STRUCTURES

    return GROUP_STRUCTURES


def group_description(groups: int) -> str:
    """Text for a group structure: its groups and energy range."""
    bounds = group_structures().get(groups)
    if not bounds:
        return f"{groups} groups"
    return f"{groups} groups, {min(bounds):.3g} to {max(bounds):.3g} MeV"


def matching_group_structure(energies: list[float] | None) -> int | None:
    """The group structure whose bounds are these energies, None if none is."""
    if not energies:
        return None
    for groups, bounds in group_structures().items():
        if len(bounds) == len(energies) and np.allclose(
            bounds, energies, rtol=1e-9, atol=0.0
        ):
            return groups
    return None


@dataclass
class TallySpec:
    """A tally as the json defines it.

    Attributes
    ----------
    label : str
        Matched as a substring of the joined structure path of each solid. The
        key of the tally in the json.
    tally_type : str
        One of ``TALLY_TYPES``.
    comment : str
        Name of the tally, written to the MCNP and OpenMC output. Empty for none.
    particles : list[str]
        Particles to tally.
    group_structure : int | None
        Number of groups of the ``mcio.data.GROUP_STRUCTURES`` energy bins, None
        for none.
    energies : list[float] | None
        Energy bounds in MeV when not from a group structure.
    resolution : float | None
        Voxel size (cm) of a rectilinear mesh tally over the bounding box of the
        matched solids. None when the mesh is given in ``params``.
    extension : float
        Distance (cm) the mesh is grown beyond the bounding box, only used with
        ``resolution``.
    params : dict
        The explicit mesh of a mesh tally, with the keys of the API: the lower
        corner and, for each axis, lists of coarse interval upper bounds and
        bins (rectilinear), or the origin, axis, vector and lists of radial,
        height and theta (radians) upper bounds and bins (cylindrical). Empty
        for a rectilinear mesh from a ``resolution``.
    visible : bool
        Whether the tally is drawn. Not part of the json.
    extra : dict
        Any other json entries (a multiplier or dose factors, ...), kept and
        written back unchanged.
    """

    label: str
    tally_type: str = MESH
    comment: str = ""
    particles: list[str] = field(default_factory=lambda: list(DEFAULT_PARTICLES))
    group_structure: int | None = None
    energies: list[float] | None = None
    resolution: float | None = DEFAULT_RESOLUTION
    extension: float = 0.0
    params: dict = field(default_factory=dict)
    visible: bool = True
    extra: dict = field(default_factory=dict)

    @property
    def is_mesh(self) -> bool:
        return self.tally_type in (MESH, CYLINDRICAL_MESH)

    @property
    def is_cylindrical(self) -> bool:
        return self.tally_type == CYLINDRICAL_MESH

    @property
    def type_name(self) -> str:
        return TALLY_TYPES.get(self.tally_type, self.tally_type)

    @property
    def display_name(self) -> str:
        return self.comment or self.label

    def energy_bounds(self) -> list[float] | None:
        """Energy bounds (MeV) of the tally: the group structure, else the
        energies, else None."""
        if self.group_structure is not None:
            return list(group_structures()[self.group_structure])
        return list(self.energies) if self.energies else None

    @property
    def n_groups(self) -> int:
        """Number of energy bins, 0 when the tally has none."""
        bounds = self.energy_bounds()
        return max(len(bounds) - 1, 0) if bounds else 0

    def to_json_data(self, bounds: np.ndarray | None = None) -> dict:
        """The value of the tally in the json.

        Parameters
        ----------
        bounds : np.ndarray | None
            Bounding box (x_min, x_max, y_min, y_max, z_min, z_max) of the
            matched solids. A mesh with an extension is written with explicit
            bounds from it, as the json cannot grow a ``resolution`` mesh.
        """
        data: dict = {"tally_type": self.tally_type}
        if self.comment:
            data["comment"] = self.comment
        if self.particles != DEFAULT_PARTICLES:
            data["particles"] = list(self.particles)
        energies = self.energy_bounds()
        if energies:
            data["energies"] = energies
        if self.is_mesh:
            if self.resolution and not self.extension:
                data["resolution"] = self.resolution
            elif self.resolution and bounds is not None:
                # the json cannot grow a resolution mesh, so write the grown one
                grid = mesh_geometry(self, bounds)
                for i, axis in enumerate("xyz"):
                    data[f"{axis}_min"] = float(grid.edges[i][0])
                    data[f"{axis}_max"] = float(grid.edges[i][-1])
                    data[f"{axis}_bins"] = int(len(grid.edges[i]) - 1)
            elif self.resolution:
                data["resolution"] = self.resolution
            else:
                data.update(_params_to_json(self.params))
        data.update(self.extra)
        return data

    @classmethod
    def from_json_data(cls, label: str, data: dict) -> TallySpec:
        """Build a tally from a json entry.

        Raises
        ------
        ValueError
            If the entry has no usable ``tally_type``.
        """
        if not isinstance(data, dict) or "tally_type" not in data:
            raise ValueError(f"tally '{label}' has no tally_type")
        tally_type = str(data["tally_type"]).lower()
        if tally_type not in TALLY_TYPES:
            raise ValueError(
                f"tally '{label}' has unknown tally_type '{data['tally_type']}', "
                "should be one of " + ", ".join(TALLY_TYPES)
            )
        energies = data.get("energies")
        group = matching_group_structure(energies)
        extra = {k: v for k, v in data.items() if k not in KNOWN_KEYS}
        resolution = data.get("resolution")
        params: dict = {}
        if tally_type == MESH:
            explicit = _params_from_json(data, RECT_SCALARS, RECT_LISTS)
            if resolution is not None or not explicit:
                # a resolution replaces the bounds, as in the API
                if resolution is None:
                    resolution = DEFAULT_RESOLUTION
            else:
                params = {**DEFAULT_RECTILINEAR, **explicit}
                resolution = None
        elif tally_type == CYLINDRICAL_MESH:
            params = {
                **DEFAULT_CYLINDER,
                **_params_from_json(data, CYL_SCALARS, CYL_LISTS, CYL_VECTORS),
            }
            resolution = None
        else:
            resolution = None
        return cls(
            label=str(label),
            tally_type=tally_type,
            comment=str(data.get("comment") or ""),
            particles=list(data.get("particles") or DEFAULT_PARTICLES),
            group_structure=group,
            energies=None if group is not None or not energies else list(energies),
            resolution=None if resolution is None else float(resolution),
            extension=float(data.get("extension", 0.0)),
            params=params,
            extra=extra,
        )


def _as_list(value) -> list:
    """A number or a list of numbers, as a list."""
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _params_from_json(
    data: dict,
    scalars: tuple[str, ...],
    lists: tuple[str, ...],
    vectors: tuple[str, ...] = (),
) -> dict:
    """The mesh parameters present in a json entry, a number or a list read as
    a list, and the older ``_ints`` keys read as ``_bins``."""
    data = dict(data)
    for old, new in LEGACY_INTERVAL_KEYS.items():
        if old in data and new not in data:
            data[new] = data[old]
    params: dict = {}
    for key in scalars:
        if key in data:
            params[key] = float(data[key])
    for key in vectors:
        if key in data:
            params[key] = [float(v) for v in data[key]]
    for key in lists:
        if key in data:
            numbers = _as_list(data[key])
            if key.endswith("_bins"):
                params[key] = [int(v) for v in numbers]
            else:
                params[key] = [float(v) for v in numbers]
    return params


def _params_to_json(params: dict) -> dict:
    """Mesh parameters as written to the json: one coarse interval as a plain
    number, several as a list."""
    out: dict = {}
    for key, value in params.items():
        if key in CYL_VECTORS:
            out[key] = [float(v) for v in value]
        elif isinstance(value, (list, tuple)):
            out[key] = value[0] if len(value) == 1 else list(value)
        else:
            out[key] = value
    return out


def load_tallies(path: str | Path) -> list[TallySpec]:
    """Read the tallies of a tally json.

    Raises
    ------
    ValueError
        If the file is not a json object of tallies.
    OSError, json.JSONDecodeError
        If the file cannot be read.
    """
    with open(path) as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("a tally json is an object of label: tally data")
    return [TallySpec.from_json_data(label, entry) for label, entry in data.items()]


def save_tallies(
    path: str | Path,
    specs: list[TallySpec],
    bounds_of: Callable[[TallySpec], np.ndarray | None] | None = None,
) -> list[str]:
    """Write tallies to a tally json.

    The json has one entry per label, so a second tally with a label already
    written is left out.

    Parameters
    ----------
    path : str | Path
        File to write.
    specs : list[TallySpec]
        Tallies to write.
    bounds_of : callable, optional
        Takes a tally and returns the bounding box of its solids (or None), for
        meshes with an extension.

    Returns
    -------
    list[str]
        Labels left out because an earlier tally has the same label.
    """
    out: dict = {}
    skipped: list[str] = []
    for spec in specs:
        if spec.label in out:
            skipped.append(spec.label)
            continue
        bounds = bounds_of(spec) if bounds_of is not None else None
        out[spec.label] = spec.to_json_data(bounds)
    with open(path, "w") as handle:
        json.dump(out, handle, indent=4)
        handle.write("\n")
    return skipped


def match_solids(label: str, joined_structures: list[str]) -> list[int]:
    """Indices of the solids with the label in their joined structure path, as
    ``Decomposer.filter_by_label`` finds them."""
    if not label:
        return []
    return [i for i, joined in enumerate(joined_structures) if label in joined]


def union_bbox(boxes: np.ndarray, indices: list[int]) -> np.ndarray | None:
    """Bounding box (x_min, x_max, y_min, y_max, z_min, z_max) of some solids,
    None for no solids."""
    if not indices:
        return None
    sub = boxes[np.asarray(indices, dtype=int)]
    return np.array(
        [
            sub[:, 0].min(),
            sub[:, 1].max(),
            sub[:, 2].min(),
            sub[:, 3].max(),
            sub[:, 4].min(),
            sub[:, 5].max(),
        ]
    )


def mesh_geometry(spec: TallySpec, bounds: np.ndarray | None) -> MeshGrid | None:
    """The voxels of a mesh tally.

    A rectilinear mesh with a ``resolution`` is made from the bounding box of
    the matched solids (as the API does, plus the extension), otherwise the mesh
    comes from the parameters of the tally. None when the mesh cannot be worked
    out (no solids match, or a bound or the number of bins is not valid).
    """
    try:
        if spec.is_cylindrical:
            p = {**DEFAULT_CYLINDER, **spec.params}
            return MeshGrid.cylindrical(
                edges_from_intervals(0.0, p["radial_max"], p["radial_bins"]),
                edges_from_intervals(0.0, p["height_max"], p["height_bins"]),
                edges_from_intervals(0.0, p["theta_max"], p["theta_bins"]),
                origin=(p["x0"], p["y0"], p["z0"]),
                axis=p["axis"],
                vector=p["vector"],
            )
        if spec.resolution:
            if bounds is None:
                return None
            edges = []
            for i in range(3):
                lower = float(bounds[2 * i]) - spec.extension
                upper = float(bounds[2 * i + 1]) + spec.extension
                n = max(1, math.ceil((upper - lower) / spec.resolution))
                edges.append(edges_from_intervals(lower, [upper], [n]))
            return MeshGrid.rectilinear(*edges)
        p = {**DEFAULT_RECTILINEAR, **spec.params}
        return MeshGrid.rectilinear(
            *[
                edges_from_intervals(p[f"{a}_min"], p[f"{a}_max"], p[f"{a}_bins"])
                for a in "xyz"
            ]
        )
    except (TypeError, ValueError, KeyError, IndexError):
        return None


@dataclass
class ResolvedTally:
    """A tally matched to a model: its solids and, for a mesh, its voxels."""

    spec: TallySpec
    solids: list[int]
    bounds: np.ndarray | None
    mesh: MeshGrid | None

    @property
    def n_voxels(self) -> int:
        return 0 if self.mesh is None else self.mesh.n_cells

    def describe(self) -> str:
        """Text for the tally panel."""
        spec = self.spec
        lines = [f"{spec.type_name}, label '{spec.label}'"]
        if not self.solids and spec.label:
            lines.append("no solid in the open model has this label")
        else:
            lines.append(f"{len(self.solids)} solids")
        if spec.is_mesh and self.mesh is not None:
            lines.append(self.mesh.describe())
        elif spec.is_mesh and self.solids:
            lines.append("the mesh bounds are not defined")
        if spec.tally_type in SURFACE_TYPES:
            lines.append("the json cannot name surfaces, so this tally is not drawn")
        if spec.group_structure is not None:
            lines.append(group_description(spec.group_structure))
        elif spec.n_groups:
            lines.append(f"{spec.n_groups} energy groups (custom)")
        else:
            lines.append("one energy bin (no energies)")
        lines.append("particles: " + ", ".join(spec.particles))
        return "\n".join(lines)


def resolve(
    spec: TallySpec, joined_structures: list[str], boxes: np.ndarray | None
) -> ResolvedTally:
    """Match a tally to a model.

    Parameters
    ----------
    spec : TallySpec
        The tally.
    joined_structures : list[str]
        The joined structure path of every solid.
    boxes : np.ndarray | None
        (n_solids, 6) bounding boxes of the solids.
    """
    solids = match_solids(spec.label, joined_structures)
    bounds = union_bbox(boxes, solids) if boxes is not None else None
    mesh = mesh_geometry(spec, bounds) if spec.is_mesh else None
    return ResolvedTally(spec, solids, bounds, mesh)
