"""Readers of mesh tally results: the MCNP ``meshtal`` file and OpenMC statepoint
files. This module has no Qt in it.

The ``meshtal`` reader reads the default column layout (``OUT=COL``, also written
by ``OUT=CF``) of rectangular and cylindrical meshes. The OpenMC reader reads the
tallies of a statepoint (``statepoint.N.h5``) which have a mesh filter on a
regular, rectilinear or cylindrical mesh, with optional particle and energy
filters. It reads the HDF5 file directly, so does not need OpenMC installed, only
``h5py``.

Both give :class:`~mcio.gui.meshes.MeshResult` instances. OpenMC scores a flux in
each voxel as a track length, so by default the flux is divided by the volume of
the voxel to give the same quantity as an MCNP ``FMESH4`` tally.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .meshes import MeshGrid, MeshResult, divide_by_volume

# a value in a column of a meshtal file which stands for "Total"
_TOTAL = 1.0e99
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
# MCNP can write a three digit exponent without the E, as 1.234-100
_NO_E = re.compile(r"^([-+]?\d*\.?\d+)([-+]\d{3})$")
# the meshtal file starts each mesh tally with this line
_TALLY_START = re.compile(r"(?im)^[ \t]*Mesh Tally Number[ \t]+(\d+)[ \t]*$")
_PARTICLE = re.compile(r"(?i)^\s*(\w+)\s+mesh tally")

UNITS_FMESH = "per cm2 per source particle (FMESH)"
UNITS_FLUX = "flux per cm2 per source particle"
UNITS_SCORE = "per source particle"


def _numbers(text: str) -> list[float]:
    return [float(x) for x in _NUMBER.findall(text)]


def _to_floats(tokens: list[str]) -> np.ndarray:
    """The tokens of a data table as numbers, a "Total" being 1e99."""
    try:
        return np.array(tokens, dtype=float)
    except ValueError:
        pass
    values = []
    for token in tokens:
        if token.lower() == "total":
            values.append(_TOTAL)
            continue
        match = _NO_E.match(token)
        values.append(float(f"{match.group(1)}E{match.group(2)}" if match else token))
    return np.array(values)


def is_hdf5(path: str | Path) -> bool:
    """Whether a file is an HDF5 file (a statepoint) rather than text."""
    with open(path, "rb") as handle:
        return handle.read(8) == b"\x89HDF\r\n\x1a\n"


def load_mesh_results(path: str | Path) -> tuple[list[MeshResult], list[str]]:
    """Read the mesh tally results of a ``meshtal`` or OpenMC statepoint file.

    Returns
    -------
    tuple[list[MeshResult], list[str]]
        The results read, and a message for each tally which was skipped.

    Raises
    ------
    ValueError
        If the file has no mesh tally results this reader can use.
    OSError
        If the file cannot be read.
    """
    if is_hdf5(path):
        return read_statepoint(path)
    return read_meshtal(path)


# ----------------------------------------------------------------------- MCNP


def read_meshtal(path: str | Path) -> tuple[list[MeshResult], list[str]]:
    """Read the mesh tallies of an MCNP ``meshtal`` file.

    Returns
    -------
    tuple[list[MeshResult], list[str]]
        The results and a message for each tally which was skipped.

    Raises
    ------
    ValueError
        If the file has no mesh tally which can be read.
    """
    text = Path(path).read_text(errors="replace")
    pieces = _TALLY_START.split(text)
    # [text before, number, text, number, text, ...]
    results: list[MeshResult] = []
    skipped: list[str] = []
    for number, body in zip(pieces[1::2], pieces[2::2]):
        try:
            results.append(_parse_meshtal_tally(int(number), body, str(path)))
        except ValueError as e:
            skipped.append(f"mesh tally {number}: {e}")
    if not results:
        reason = "; ".join(skipped) if skipped else "no 'Mesh Tally Number' found"
        raise ValueError(f"no mesh tally can be read from {path}: {reason}")
    return results, skipped


def _parse_meshtal_tally(number: int, body: str, path: str) -> MeshResult:
    head, found, rest = body.partition("Tally bin boundaries:")
    if not found:
        raise ValueError("no 'Tally bin boundaries' section")

    particle = ""
    comments = []
    for line in head.splitlines():
        match = _PARTICLE.match(line)
        if match:
            particle = match.group(1).lower()
        elif line.strip() and "modified by" not in line.lower():
            comments.append(line.strip())

    boundaries: dict[str, list[float]] = {}
    cylinder: list[float] = []
    key = None
    lines = rest.splitlines()
    position = 0
    while position < len(lines):
        line = lines[position]
        low = line.lower().strip()
        label = re.match(
            r"^\s*(x|y|z|r|theta|energy|time)\s+(?:direction|bin boundaries)"
            r"(?:\s*\(\w+\))?\s*:\s*(.*)$",
            line,
            re.IGNORECASE,
        )
        if "origin at" in low:
            cylinder = _numbers(line.lower().split("origin at", 1)[1])
            key = None
        elif label:
            key = label.group(1).lower()
            boundaries[key] = _numbers(label.group(2))
        elif key and low and not re.search(r"[a-z]", low):
            # the list of bounds carries on over the next line
            boundaries[key].extend(_numbers(line))
        elif low:
            break
        position += 1
    data_lines = lines[position:]

    cylindrical = "r" in boundaries or "theta" in boundaries
    names = ("r", "z", "theta") if cylindrical else ("x", "y", "z")
    edges = [np.array(boundaries.get(name, [])) for name in names]
    if any(len(e) < 2 for e in edges):
        raise ValueError("the mesh bin boundaries are incomplete")

    header = next(
        (i for i, ln in enumerate(data_lines) if "result" in ln.lower()), None
    )
    if header is None:
        raise ValueError(
            "no column of results, only the default column layout is read (OUT=COL)"
        )
    columns = (
        data_lines[header]
        .replace("Rel Error", "RelError")
        .replace("Rslt * Vol", "RsltVol")
        .lower()
        .split()
    )
    table = _to_floats(" ".join(data_lines[header + 1 :]).split())
    if table.size == 0 or table.size % len(columns):
        raise ValueError("the table of results does not match its columns")
    table = table.reshape(-1, len(columns))

    coordinates = ("r", "z", "th") if cylindrical else ("x", "y", "z")
    try:
        index_columns = [
            columns.index(name if name != "th" else "th")
            if name in columns
            else columns.index("theta")
            for name in coordinates
        ]
        result_column = columns.index("result")
    except ValueError as e:
        raise ValueError(f"missing a column of the results table ({e})") from e
    error_column = columns.index("relerror") if "relerror" in columns else None

    shape = tuple(len(e) - 1 for e in edges)
    cell = np.empty((len(table), 3), dtype=np.intp)
    for i, (column, bounds) in enumerate(zip(index_columns, edges)):
        cell[:, i] = np.clip(
            np.searchsorted(bounds, table[:, column], side="right") - 1, 0, shape[i] - 1
        )

    rows = np.ones(len(table), dtype=bool)
    if "time" in columns:
        times = table[:, columns.index("time")]
        keep = times >= _TOTAL if np.any(times >= _TOTAL) else np.ones_like(rows)
        if len(np.unique(times[keep])) > 1:
            raise ValueError("time bins are not supported")
        rows = keep

    energy_edges = np.array(boundaries.get("energy", []))
    energy_bin = np.full(len(table), -1, dtype=np.intp)
    is_total = np.ones(len(table), dtype=bool)
    if "energy" in columns:
        energies = table[:, columns.index("energy")]
        is_total = energies >= _TOTAL
        listed = np.unique(energies[~is_total & rows])
        if len(energy_edges) < 2 and listed.size:
            energy_edges = np.concatenate([[0.0], listed])
        if listed.size:
            # an energy in the table is the upper bound of its bin
            upper = energy_edges[1:]
            bin_of_value = np.abs(upper[None, :] - listed[:, None]).argmin(axis=1)
            energy_bin[~is_total] = bin_of_value[
                np.searchsorted(listed, energies[~is_total])
            ]
    n_energy = max(len(energy_edges) - 1, 0) if (~is_total & rows).any() else 0
    if not n_energy:
        energy_edges = np.zeros(0)

    result = table[:, result_column]
    error = (
        table[:, error_column]
        if error_column is not None
        else np.full(len(table), np.nan)
    )
    values = np.zeros((n_energy, *shape))
    errors = np.full((n_energy, *shape), np.nan)
    total = np.full(shape, np.nan)
    total_errors = np.full(shape, np.nan)

    take = rows & is_total
    total[tuple(cell[take].T)] = result[take]
    total_errors[tuple(cell[take].T)] = error[take]
    take = rows & ~is_total
    if n_energy and take.any():
        values[(energy_bin[take], *cell[take].T)] = result[take]
        errors[(energy_bin[take], *cell[take].T)] = error[take]
    if np.isnan(total).all() and n_energy:
        total = values.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            total_errors = np.sqrt(((errors * values) ** 2).sum(axis=0)) / total
    if n_energy == 0 and np.isnan(total).all():
        raise ValueError("no results found")

    if cylindrical:
        # the angles are written as fractions of a turn
        edges[2] = edges[2] * 2.0 * np.pi
        origin = axis = vector = None
        if len(cylinder) >= 3:
            origin = cylinder[0:3]
        if len(cylinder) >= 6:
            axis = cylinder[3:6]
        if len(cylinder) >= 9:
            vector = cylinder[6:9]
        grid = MeshGrid.cylindrical(
            *edges,
            origin=origin if origin is not None else (0.0, 0.0, 0.0),
            axis=axis if axis is not None else (0.0, 0.0, 1.0),
            vector=vector if vector is not None else (1.0, 0.0, 0.0),
        )
    else:
        grid = MeshGrid.rectilinear(*edges)

    label = f"meshtal tally {number}"
    if particle:
        label += f" ({particle})"
    if comments:
        label += f": {' '.join(comments)}"
    return MeshResult(
        name=label,
        path=path,
        grid=grid,
        particle=particle,
        energy_edges=energy_edges,
        values=values,
        errors=errors,
        total=total,
        total_errors=total_errors,
        units=UNITS_FMESH,
    )


# --------------------------------------------------------------------- OpenMC


def _text(value) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _id_of(name: str) -> int:
    return int(name.split()[-1])


def _statepoint_grid(group) -> MeshGrid | None:
    """The mesh of a statepoint's mesh group, None for a kind which is not read."""
    kind = _text(group["type"][()])
    if kind == "regular":
        dimension = np.atleast_1d(group["dimension"][()]).astype(int)
        if len(dimension) != 3:
            return None
        lower = np.asarray(group["lower_left"][()], dtype=float)
        upper = np.asarray(group["upper_right"][()], dtype=float)
        return MeshGrid.rectilinear(
            *[np.linspace(lower[i], upper[i], dimension[i] + 1) for i in range(3)]
        )
    if kind == "rectilinear":
        return MeshGrid.rectilinear(
            group["x_grid"][()], group["y_grid"][()], group["z_grid"][()]
        )
    if kind == "cylindrical":
        origin = group["origin"][()] if "origin" in group else np.zeros(3)
        # the angles of OpenMC are in radians from the x axis, about the z axis
        return MeshGrid.cylindrical(
            group["r_grid"][()],
            group["z_grid"][()],
            group["phi_grid"][()],
            origin=origin,
        )
    return None


def read_statepoint(
    path: str | Path, per_volume: bool = True
) -> tuple[list[MeshResult], list[str]]:
    """Read the mesh tallies of an OpenMC statepoint file.

    Parameters
    ----------
    path : str | Path
        The statepoint file.
    per_volume : bool, optional
        Divide a ``flux`` score by the volume of each voxel, as an MCNP
        ``FMESH4`` tally is, by default True. Other scores are left as they are.

    Returns
    -------
    tuple[list[MeshResult], list[str]]
        One result for each particle and score of each mesh tally, and a
        message for each tally which was skipped.

    Raises
    ------
    ValueError
        If the file has no mesh tally which can be read.
    ImportError
        If h5py is not installed.
    """
    try:
        import h5py
    except ImportError as e:  # pragma: no cover - h5py comes with OpenMC
        raise ImportError(
            "reading an OpenMC statepoint needs h5py (pip install h5py)"
        ) from e

    results: list[MeshResult] = []
    skipped: list[str] = []
    with h5py.File(path, "r") as handle:
        tallies = handle.get("tallies")
        if tallies is None or not any(k.startswith("tally ") for k in tallies):
            raise ValueError(f"{path} has no tallies")

        grids = {}
        for name, group in tallies.get("meshes", {}).items():
            grid = _statepoint_grid(group)
            if grid is not None:
                grids[_id_of(name)] = grid

        filters = {}
        for name, group in tallies.get("filters", {}).items():
            filters[_id_of(name)] = (
                _text(group["type"][()]),
                group["bins"][()],
                int(group["n_bins"][()]),
            )

        for name, group in tallies.items():
            if not name.startswith("tally "):
                continue
            number = _id_of(name)
            try:
                results.extend(
                    _statepoint_tally(path, number, group, filters, grids, per_volume)
                )
            except ValueError as e:
                skipped.append(f"tally {number}: {e}")
    if not results:
        reason = "; ".join(skipped) if skipped else "no tally has a mesh filter"
        raise ValueError(f"no mesh tally can be read from {path}: {reason}")
    return results, skipped


def _statepoint_tally(
    path, number: int, group, filters: dict, grids: dict, per_volume: bool
) -> list[MeshResult]:
    """The results of one tally of a statepoint, one for each particle and
    score."""
    filter_ids = [int(i) for i in np.atleast_1d(group["filters"][()])]
    if "mesh" not in [filters[i][0] for i in filter_ids if i in filters]:
        raise ValueError("no mesh filter")

    grid = None
    particles: list[str] = []
    energy_edges = np.zeros(0)
    axes: list[str] = []  # what each filter is, in the order of the tally's filters
    sizes: list[int] = []
    for filter_id in filter_ids:
        kind, bins, n_bins = filters[filter_id]
        if kind == "mesh":
            mesh_id = int(np.atleast_1d(bins)[0])
            if mesh_id not in grids:
                raise ValueError(
                    "its mesh is not a regular, rectilinear or cylindrical mesh"
                )
            grid = grids[mesh_id]
            axes.append("mesh")
            sizes.append(grid.n_cells)
        elif kind == "particle":
            particles = [_text(b) for b in np.atleast_1d(bins)]
            axes.append("particle")
            sizes.append(len(particles))
        elif kind == "energy":
            # OpenMC energies are in eV
            energy_edges = np.asarray(bins, dtype=float) * 1e-6
            axes.append("energy")
            sizes.append(len(energy_edges) - 1)
        elif n_bins == 1:
            # such as the dose function filter, which does not split the results
            axes.append("other")
            sizes.append(1)
        else:
            raise ValueError(f"it has a {kind} filter with {n_bins} bins")

    raw = group["results"][()]
    realizations = int(group["n_realizations"][()])
    scores = [_text(s) for s in np.atleast_1d(group["score_bins"][()])]
    if raw.shape[0] != int(np.prod(sizes)) or raw.shape[1] % len(scores):
        raise ValueError("the results do not match the filters")

    mean = raw[:, :, 0] / realizations
    if realizations > 1:
        variance = (raw[:, :, 1] / realizations - mean**2) / (realizations - 1)
        std = np.sqrt(np.maximum(variance, 0.0))
    else:
        std = np.zeros_like(mean)

    name = _text(group["name"][()]) if "name" in group else ""
    n_energy = len(energy_edges) - 1 if len(energy_edges) > 1 else 0
    out = []
    # the scores of the first nuclide are the first columns of the results
    for i_score, score in enumerate(scores):
        for i_particle in range(max(len(particles), 1)):
            arrays = []
            for column in (mean, std):
                data = column[:, i_score].reshape(sizes)
                data_axes = list(axes)
                if "particle" in axes:
                    data = np.take(data, i_particle, axis=axes.index("particle"))
                    data_axes.remove("particle")
                arrays.append(_mesh_array(data, data_axes, grid))
            values, std_values = arrays

            units = UNITS_SCORE
            if per_volume and score == "flux":
                values, std_values = divide_by_volume(grid, values, std_values)
                units = UNITS_FLUX
            with np.errstate(invalid="ignore", divide="ignore"):
                relative = np.where(values != 0.0, std_values / np.abs(values), np.nan)
                if n_energy:
                    total = values.sum(axis=0)
                    # the energy bins are taken to be independent
                    total_relative = np.where(
                        total != 0.0,
                        np.sqrt((std_values**2).sum(axis=0)) / np.abs(total),
                        np.nan,
                    )
                else:
                    total, total_relative = values[0], relative[0]
                    values = np.zeros((0, *grid.shape))
                    relative = np.zeros((0, *grid.shape))

            label = f"statepoint tally {number}"
            if name:
                label += f" '{name}'"
            if particles:
                label += f" ({particles[i_particle]})"
            if len(scores) > 1:
                label += f" {score}"
            out.append(
                MeshResult(
                    name=label,
                    path=str(path),
                    grid=grid,
                    particle=particles[i_particle] if particles else "",
                    energy_edges=energy_edges if n_energy else np.zeros(0),
                    values=values,
                    errors=relative,
                    total=total,
                    total_errors=total_relative,
                    units=units,
                )
            )
    return out


def _mesh_array(data: np.ndarray, axes: list[str], grid: MeshGrid) -> np.ndarray:
    """Tally data as an (n_energy, n0, n1, n2) array on the mesh.

    Parameters
    ----------
    data : np.ndarray
        One value per bin of each filter, in the order of the filters. The first
        filter changes slowest, and within the mesh filter the first direction
        of the mesh changes fastest.
    axes : list[str]
        What each axis of ``data`` is: "mesh", "energy" or "other" (a filter
        with one bin).
    grid : MeshGrid
        The mesh of the mesh filter.

    Returns
    -------
    np.ndarray
        The data with an energy axis (of length one without an energy filter)
        and the directions of ``grid``. OpenMC orders the directions of a
        cylindrical mesh radius, angle, height, where the grid is radius,
        height, angle.
    """
    n0, n1, n2 = grid.shape
    # the size of each direction in the order the file has them
    if grid.is_cylindrical:
        file_sizes = {"d0": n0, "d1": n2, "d2": n1}
    else:
        file_sizes = {"d0": n0, "d1": n1, "d2": n2}

    labels: list[str] = []
    shape: list[int] = []
    for label, size in zip(axes, data.shape):
        if label == "mesh":
            # the last direction changes slowest
            labels += ["d2", "d1", "d0"]
            shape += [file_sizes["d2"], file_sizes["d1"], file_sizes["d0"]]
        else:
            labels.append(label)
            shape.append(size)
    data = data.reshape(shape)

    others = [i for i, label in enumerate(labels) if label in ("other",)]
    energy = [labels.index("energy")] if "energy" in labels else []
    order = [
        *others,
        *energy,
        labels.index("d0"),
        labels.index("d1"),
        labels.index("d2"),
    ]
    data = np.transpose(data, order)
    data = data.reshape(
        (
            data.shape[0] if energy else 1,
            file_sizes["d0"],
            file_sizes["d1"],
            file_sizes["d2"],
        )
        if not others
        else (-1, file_sizes["d0"], file_sizes["d1"], file_sizes["d2"])
    )
    if grid.is_cylindrical:
        # the grid is radius, height, angle
        data = np.swapaxes(data, 2, 3)
    return data
