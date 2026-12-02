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

MESH = "fluencemeshtally"
VOLUME_FLUENCE = "volumefluencetally"
ENERGY_DEPOSITION = "energydepositiontally"
PULSE_HEIGHT = "pulseheighttally"
SURFACE_FLUENCE = "surfacefluencetally"
SURFACE_CURRENT = "surfacecurrent"

# the tally types of the json, with the name shown in the GUI
TALLY_TYPES: dict[str, str] = {
    MESH: "Mesh flux",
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
ADDABLE_TYPES = (MESH, VOLUME_FLUENCE, ENERGY_DEPOSITION, PULSE_HEIGHT)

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

# the mesh bounds, as the API names them
BOUND_KEYS = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
INTERVAL_KEYS = ("x_ints", "y_ints", "z_ints")
# the json keys the GUI handles itself; any others are kept and written back
KNOWN_KEYS = {
    "tally_type",
    "comment",
    "particles",
    "energies",
    "resolution",
    "extension",
    *BOUND_KEYS,
    *INTERVAL_KEYS,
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
        Voxel size (cm) of a mesh tally over the bounding box of the matched
        solids. None when the bounds and intervals are given in ``extra``.
    extension : float
        Distance (cm) the mesh is grown beyond the bounding box, only used with
        ``resolution``.
    visible : bool
        Whether the tally is drawn. Not part of the json.
    extra : dict
        Any other json entries (mesh bounds and intervals, a multiplier or dose
        factors, ...), kept and written back unchanged.
    """

    label: str
    tally_type: str = MESH
    comment: str = ""
    particles: list[str] = field(default_factory=lambda: list(DEFAULT_PARTICLES))
    group_structure: int | None = None
    energies: list[float] | None = None
    resolution: float | None = DEFAULT_RESOLUTION
    extension: float = 0.0
    visible: bool = True
    extra: dict = field(default_factory=dict)

    @property
    def is_mesh(self) -> bool:
        return self.tally_type == MESH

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
                lower, upper, dims = mesh_geometry(self, bounds)
                for i, axis in enumerate("xyz"):
                    data[f"{axis}_min"] = float(lower[i])
                    data[f"{axis}_max"] = float(upper[i])
                    data[f"{axis}_ints"] = int(dims[i])
            elif self.resolution:
                data["resolution"] = self.resolution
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
        explicit = {k: data[k] for k in (*BOUND_KEYS, *INTERVAL_KEYS) if k in data}
        resolution = data.get("resolution")
        if tally_type == MESH:
            if resolution is None and not explicit:
                resolution = DEFAULT_RESOLUTION
            if resolution is None:
                # explicit bounds and intervals, written back as they are (a
                # resolution replaces them, as in the API)
                extra.update(explicit)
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
            extra=extra,
        )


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


def mesh_geometry(
    spec: TallySpec, bounds: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Lower corner, upper corner and number of voxels of a mesh tally.

    From the bounding box of the matched solids when the tally has a
    ``resolution`` (as the API does, plus the extension), otherwise from the
    explicit bounds and intervals of the tally. None when the mesh cannot be
    worked out (no solids match, or a bound is missing).
    """
    if spec.resolution:
        if bounds is None:
            return None
        lower = np.array([bounds[0], bounds[2], bounds[4]]) - spec.extension
        upper = np.array([bounds[1], bounds[3], bounds[5]]) + spec.extension
        dims = np.array(
            [max(1, math.ceil((u - lo) / spec.resolution)) for lo, u in zip(lower, upper)]
        )
        return lower, upper, dims
    extra = spec.extra
    try:
        lower = np.array([float(extra.get(f"{a}_min", 0.0)) for a in "xyz"])
        upper = np.array([float(extra.get(f"{a}_max", 1.0)) for a in "xyz"])
        dims = np.array([_first_int(extra.get(f"{a}_ints", 1)) for a in "xyz"])
    except (TypeError, ValueError):
        return None
    if np.any(upper <= lower) or np.any(dims < 1):
        return None
    return lower, upper, dims


def _first_int(value) -> int:
    """The API uses the first entry when the intervals are a list."""
    if isinstance(value, (list, tuple)):
        value = value[0]
    return int(value)


@dataclass
class ResolvedTally:
    """A tally matched to a model: its solids and, for a mesh, its voxels."""

    spec: TallySpec
    solids: list[int]
    bounds: np.ndarray | None
    mesh: tuple[np.ndarray, np.ndarray, np.ndarray] | None

    @property
    def n_voxels(self) -> int:
        return 0 if self.mesh is None else int(np.prod(self.mesh[2]))

    def describe(self) -> str:
        """Text for the tally panel."""
        spec = self.spec
        lines = [f"{spec.type_name}, label '{spec.label}'"]
        if not self.solids and spec.label:
            lines.append("no solid in the open model has this label")
        else:
            lines.append(f"{len(self.solids)} solids")
        if spec.is_mesh and self.mesh is not None:
            lower, upper, dims = self.mesh
            lines.append(
                f"{dims[0]} x {dims[1]} x {dims[2]} = {self.n_voxels} voxels "
                f"(x {lower[0]:.4g} to {upper[0]:.4g}, y {lower[1]:.4g} to "
                f"{upper[1]:.4g}, z {lower[2]:.4g} to {upper[2]:.4g} cm)"
            )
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
