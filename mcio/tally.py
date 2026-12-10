"""Tally definitions for MCNP and OpenMC output.

Contains the :class:`Tally` base class, cell/surface tallies (current, surface
and volume fluence, energy deposition, pulse height) and rectilinear and
cylindrical mesh fluence tallies, each able to produce an MCNP card and an
OpenMC tally.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

try:
    import openmc
except:
    pass

from mcio import logger

from .checkvals import isnumeric
from .formatting import formatting
from .geometric import BoundingBox
from .mcnp import MCNP_PARTICLE_DESIGNATORS, MCNPCard, MCNPTallyParameters
from .openmcparams import OpenMCTallyParameters

if TYPE_CHECKING:
    from .cell import Cell
    from .surface import Surface


class Tally:
    """Base class for all tallies.

    Parameters
    ----------
    energies : list[float], optional
        Energy bin boundaries in MeV, by default None
    dose_conversion_factors : list[list[float]], optional
        Pair ``[energies, factors]`` defining an energy-dependent response
        function (energies in MeV), by default None
    comment : str, optional
        Tally comment, also used as the OpenMC tally name, by default None
    particles : list[str], optional
        Particle names to tally, by default ['neutron']
    """

    def __init__(
        self,
        energies: list[float] | None = None,
        dose_conversion_factors: list[list[float]] | np.ndarray | None = None,
        comment: str | None = None,
        particles: list[str] = ["neutron"],
    ) -> None:
        """Initialise the Tally base class."""
        self.number: int | None = None
        self.comment: str | None = comment
        self.energies: list[float] | None = energies
        self.dose_conversion_factors: list[list[float]] | np.ndarray | None = (
            dose_conversion_factors
        )
        self.particles: list[str] = particles
        self.mcnp_tally_designator: int | None = None
        self.openmc_tally_score: list[str] | None = None
        self.mcnp: MCNPTallyParameters = MCNPTallyParameters()
        self.openmc_params: OpenMCTallyParameters = OpenMCTallyParameters()

    @classmethod
    def from_dict(cls, tally_type_label: str, tally_data: dict[str, Any]) -> Tally:
        """Construct a tally of the named type from a dictionary of arguments.

        Parameters
        ----------
        tally_type_label : str
            Tally type key, e.g. ``'volumefluencetally'``.
        tally_data : dict[str, Any]
            Keyword arguments passed to the tally constructor.

        Returns
        -------
        Tally
            The constructed tally.

        Raises
        ------
        KeyError
            If ``tally_type_label`` is not a known tally type.
        """
        # available tally type lookup
        TALLY_TYPES = {
            # "fluencemeshtally" is kept as the name used before the mesh tally was
            # split into rectilinear and cylindrical versions
            "fluencemeshtally": RectilinearFluenceMesh,
            "rectilinearfluencemesh": RectilinearFluenceMesh,
            "fluencecylindricalmeshtally": FluenceCylindricalMeshTally,
            "surfacecurrent": SurfaceCurrent,
            "surfacefluencetally": SurfaceFluenceTally,
            "volumefluencetally": VolumeFluenceTally,
            "energydepositiontally": EnergyDepositionTally,
            "pulseheighttally": PulseHeightTally,
        }

        if tally_type_label not in TALLY_TYPES:
            msg = (
                f"tally type from json {TALLY_TYPES} not available, should be "
                + ", ".join(TALLY_TYPES)
            )
            logger.data(msg)
            raise KeyError(msg)

        # special case for mcnp only variables
        if "multiplier" in tally_data:
            mcnp_multiplier = tally_data["multiplier"]
            del tally_data["multiplier"]
        else:
            mcnp_multiplier = None

        # set up tally
        tally = TALLY_TYPES[tally_type_label](**tally_data)
        tally.mcnp.multiplier = mcnp_multiplier

        # return tally
        return tally


class CellOrSurfaceTally(Tally):
    """Base class for tallies over a list of cells or surfaces.

    Parameters
    ----------
    cells : list[Cell], optional
        Cells to tally over, by default None
    surfaces : list[Surface], optional
        Surfaces to tally over (used only if no cells are given), by default
        None
    comment : str, optional
        Tally comment, by default None
    **kwargs : Any
        Passed to :class:`Tally`.
    """

    def __init__(
        self,
        cells: list[Cell] | None = None,
        surfaces: list[Surface] | None = None,
        comment: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialise the CellOrSurfaceTally."""
        super().__init__(**kwargs)

        self.cells: list[Cell] | None = cells
        self.surfaces: list[Surface] | None = surfaces
        self.comment: str | None = comment

    @property
    def target_numbers(self) -> list[str]:
        """Cell (or, if no cells, surface) numbers as strings.

        Raises
        ------
        Exception
            If neither cells nor surfaces are set.
        """
        if self.cells:
            numbers = [f"{cell.number}" for cell in self.cells]
        elif self.surfaces:
            numbers = [f"{surface.number}" for surface in self.surfaces]
        else:
            msg = "no surfaces or cells passed to tally..."
            raise Exception(msg)
        return numbers

    @property
    def mcnp_card(self) -> MCNPCard:
        """MCNP tally card with its sub-cards.

        Includes cell/surface flag, comment, energy, multiplier, divisor and
        dose function (DE/DF) cards where set.

        Raises
        ------
        Exception
            If ``dose_conversion_factors`` is not a two-item list, tuple or
            ndarray.
        """

        particles = ",".join(
            [MCNP_PARTICLE_DESIGNATORS[p].upper() for p in self.particles]
        )
        mcnp_card = MCNPCard(
            f"F{self.number}{self.mcnp_tally_designator}:{particles}",
            [self.target_numbers],
        )

        # case for cell or surface flags
        if self.mcnp.cell_flags:
            cell_numbers = [cell.number for cell in self.mcnp.cell_flags]
            mcnp_card.add_subcard(
                MCNPCard(
                    f"CF{self.number}{self.mcnp_tally_designator}",
                    [[f"{cell_number}" for cell_number in cell_numbers]],
                )
            )
        if self.mcnp.surface_flags:
            surface_numbers = [surface.number for surface in self.mcnp.surface_flags]
            mcnp_card.add_subcard(
                MCNPCard(
                    f"SF{self.number}{self.mcnp_tally_designator}",
                    [[f"{surface_number}" for surface_number in surface_numbers]],
                )
            )

        # # comment
        if self.comment:
            mcnp_card.add_subcard(
                MCNPCard(
                    f"FC{self.number}{self.mcnp_tally_designator}", [[self.comment]]
                )
            )

        # energy
        if self.energies:
            mcnp_card.add_subcard(
                MCNPCard(
                    f"E{self.number}{self.mcnp_tally_designator}",
                    [[f"{e:.{formatting.MCNP_DP}}" for e in self.energies]],
                )
            )

        # multiplier
        if self.mcnp.multiplier:
            if isinstance(self.mcnp.multiplier, (list, tuple)):
                multiplier_as_string = [
                    f"{v:.{formatting.MCNP_DP}}" if isinstance(v, float) else f"{v}"
                    for v in self.mcnp.multiplier
                ]
            else:
                multiplier_as_string = [
                    f"{self.mcnp.multiplier:.{formatting.MCNP_DP}e}"
                ]
            mcnp_card.add_subcard(
                MCNPCard(
                    f"FM{self.number}{self.mcnp_tally_designator}",
                    [multiplier_as_string],
                )
            )

        # tally divisor
        if self.mcnp.tally_divisor:
            if isinstance(self.mcnp.tally_divisor, (list, tuple)):
                divisor_as_string = [
                    f"{v:.{formatting.MCNP_DP}}" if isinstance(v, float) else f"{v}"
                    for v in self.mcnp.tally_divisor
                ]
                if len(self.mcnp.tally_divisor) != len(self.target_numbers):
                    logger.warning(
                        f"Number of tally divisors does not match number of cells/surface for tally {self.number}."
                    )
            else:
                divisor_as_string = [
                    f"{self.mcnp.tally_divisor:.{formatting.MCNP_DP}e} "
                    * len(self.target_numbers)
                ]
            mcnp_card.add_subcard(
                MCNPCard(
                    f"SD{self.number}{self.mcnp_tally_designator}", [divisor_as_string]
                )
            )

        if self.dose_conversion_factors:
            # check format of dose conversion factors
            if (
                isinstance(self.dose_conversion_factors, (list, tuple, np.ndarray))
                and len(self.dose_conversion_factors) == 2
            ):
                # check dose interpolation method
                if self.mcnp.dose_interpolation.lower() not in {
                    "log-log",
                    "log-linear",
                    "linear-log",
                    "linear-linear",
                }:
                    logger.warning(
                        f"dose_interpolations for MCNP should be one of: 'log-log', 'log-linear', 'linear-log', 'linear-linear'. Not '{self.mcnp.dose_interpolation}'. Defaulted to 'log-log'"
                    )
                    mcnp_interpolation = "log-log"
                else:
                    mcnp_interpolation = self.mcnp.dose_interpolation
                a_interpolation = mcnp_interpolation[:3].upper()
                b_interpolation = mcnp_interpolation.split("-")[1][:3].upper()
                rows_de_df = [
                    [
                        f"de{self.number}{self.mcnp_tally_designator: <{formatting.MCNP_EXP + 3}}",
                        f"df{self.number}{self.mcnp_tally_designator}",
                    ]
                ]
                rows_de_df.append(
                    [
                        f"{a_interpolation: <{formatting.MCNP_EXP + 6}}",
                        f"{b_interpolation}",
                    ]
                )
                for energy, dose_factor in zip(*self.dose_conversion_factors):
                    rows_de_df.append(
                        [
                            f"{energy:.{formatting.MCNP_EXP}e}",
                            f"{dose_factor:.{formatting.MCNP_EXP}e}",
                        ]
                    )

                mcnp_card.add_subcard(MCNPCard("#", rows_de_df))
            else:
                msg = f"dose_conversion_factors should be a 2d list, tuple of numpy ndarray type, not {type(self.dose_conversion_factors)}"
                raise Exception(msg)

        return mcnp_card

    @property
    def openmc_tally(self) -> openmc.Tally:
        """OpenMC tally with particle, cell/surface, energy and dose filters.

        Energies are converted from MeV to eV.

        Raises
        ------
        Exception
            If neither cells nor surfaces are set, or if
            ``dose_conversion_factors`` is badly formatted.
        """
        filters = []

        particle_filter = openmc.ParticleFilter(bins=self.particles)
        filters.append(particle_filter)

        # the name is set below from the comment, only when there is one
        openmc_tally = openmc.Tally()
        openmc_tally.scores = self.openmc_tally_score

        if self.cells:
            cell_or_surface_filter = openmc.CellFilter(
                [cell.openmc_cell for cell in self.cells]
            )
            filters.append(cell_or_surface_filter)

            # assign volume if available
            if all(cell.mcnp.volume is not None for cell in self.cells):
                openmc_tally.volume = sum([cell.mcnp.volume for cell in self.cells])

        elif self.surfaces:
            cell_or_surface_filter = openmc.SurfaceFilter(
                [surface.openmc_surface for surface in self.surfaces]
            )
            filters.append(cell_or_surface_filter)
        else:
            msg = f"no surfaces or cells passed to tally {self.number}"
            raise Exception(msg)

        # Comment/name
        if self.comment:
            openmc_tally.name = self.comment

        # Energy
        if self.energies:
            energy_filter = openmc.EnergyFilter([e * 1e6 for e in self.energies])
            filters.append(energy_filter)

        if self.dose_conversion_factors:
            # check format of dose conversion factors
            if (
                isinstance(self.dose_conversion_factors, (list, tuple, np.ndarray))
                and len(self.dose_conversion_factors) == 2
            ):
                dose_filter = openmc.EnergyFunctionFilter(
                    [e * 1e6 for e in self.dose_conversion_factors[0]],
                    self.dose_conversion_factors[1],
                )
                # check dose interpolation method
                if self.openmc_params.dose_interpolation.lower() not in {
                    "log-log",
                    "log-linear",
                    "linear-log",
                    "linear-linear",
                    "histogram",
                    "quadratic",
                    "cubic",
                }:
                    logger.warning(
                        f"dose_interpolations for OpenMC should be one of: 'log-log', 'log-linear', 'linear-log', 'linear-linear', 'histogram', 'quadratic', 'cubic'. Not '{self.openmc_params.dose_interpolation}'. Defaulted to 'linear-linear'"
                    )
                    openmc_interpolation = "linear-linear"
                else:
                    openmc_interpolation = self.openmc_params.dose_interpolation
                dose_filter.interpolation = openmc_interpolation
                filters.append(dose_filter)
            else:
                msg = f"dose_conversion_factors should be a 2d list, tuple of numpy ndarray type, not {type(self.dose_conversion_factors)}"
                raise Exception(msg)

        openmc_tally.filters = filters

        return openmc_tally


class SurfaceCurrent(CellOrSurfaceTally):
    """Surface current tally (MCNP F1, OpenMC ``current``).

    Parameters
    ----------
    **kwargs : Any
        Passed to :class:`CellOrSurfaceTally`.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialise the SurfaceCurrent."""
        super().__init__(**kwargs)
        self.mcnp_tally_designator = 1
        self.openmc_tally_score = ["current"]
        logger.warning(
            "The MCNP surface current tally tallies total current while OpenMC tallies net current."
        )


class SurfaceFluenceTally(CellOrSurfaceTally):
    """Surface fluence tally (MCNP F2, OpenMC ``flux``).

    Parameters
    ----------
    **kwargs : Any
        Passed to :class:`CellOrSurfaceTally`.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialise the SurfaceFluenceTally."""
        super().__init__(**kwargs)
        self.mcnp_tally_designator = 2
        self.openmc_tally_score = ["flux"]


class VolumeFluenceTally(CellOrSurfaceTally):
    """Cell volume fluence tally (MCNP F4, OpenMC ``flux``).

    Parameters
    ----------
    **kwargs : Any
        Passed to :class:`CellOrSurfaceTally`.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialise the VolumeFluenceTally."""
        super().__init__(**kwargs)
        self.mcnp_tally_designator = 4
        self.openmc_tally_score = ["flux"]


class EnergyDepositionTally(CellOrSurfaceTally):
    """Energy deposition tally (MCNP F6, OpenMC ``heating``).

    Parameters
    ----------
    **kwargs : Any
        Passed to :class:`CellOrSurfaceTally`.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialise the EnergyDepositionTally."""
        super().__init__(**kwargs)
        self.mcnp_tally_designator = 6
        self.openmc_tally_score = ["heating"]


class PulseHeightTally(CellOrSurfaceTally):
    """Pulse height tally (MCNP F8, OpenMC ``pulse-height``).

    Parameters
    ----------
    **kwargs : Any
        Passed to :class:`CellOrSurfaceTally`.
    """

    def __init__(self, **kwargs: Any) -> None:
        """Initialise the PulseHeightTally."""
        super().__init__(**kwargs)
        self.mcnp_tally_designator = 8
        self.openmc_tally_score = ["pulse-height"]


def _grid_from_coarse_intervals(
    lower: float, upper_bounds: list[float], bins: list[int]
) -> list[float]:
    """Mesh bin edges from MCNP style coarse intervals.

    Parameters
    ----------
    lower : float
        Lower bound of the first coarse interval.
    upper_bounds : list[float]
        Upper bound of each coarse interval.
    bins : list[int]
        Number of equal bins in each coarse interval.

    Returns
    -------
    list[float]
        Every bin edge, from ``lower`` to the last upper bound.

    Raises
    ------
    Exception
        If there is not one bin count per coarse interval.
    """
    if len(upper_bounds) != len(bins):
        msg = (
            f"mesh needs a number of bins for each coarse interval, but there are "
            f"{len(upper_bounds)} upper bounds and {len(bins)} bin counts"
        )
        raise Exception(msg)

    edges = [float(lower)]
    for upper_bound, n_bins in zip(upper_bounds, bins):
        # n_bins equal bins between the previous edge and this upper bound
        edges.extend(np.linspace(edges[-1], upper_bound, int(n_bins) + 1)[1:].tolist())

    return edges


class RectilinearFluenceMesh(Tally):
    """Rectilinear Cartesian mesh fluence tally (MCNP FMESH, OpenMC mesh filter).

    The mesh starts at the lower corner (``x_min``, ``y_min``, ``z_min``) and,
    along each axis, is divided into one or more coarse intervals which end at
    the values in ``x_max``, ``y_max`` and ``z_max``. The matching entry of
    ``x_bins``, ``y_bins`` or ``z_bins`` gives the number of equal mesh bins in
    each coarse interval, as for the MCNP IMESH/IINTS, JMESH/JINTS and
    KMESH/KINTS entries. Lengths are in cm and energies in MeV.

    Parameters
    ----------
    x_min : float, optional
        Lower x bound of the mesh, by default 0
    x_max : float or list[float], optional
        Upper x bound of each coarse interval in x (absolute coordinates), by
        default 1
    y_min : float, optional
        Lower y bound of the mesh, by default 0
    y_max : float or list[float], optional
        Upper y bound of each coarse interval in y (absolute coordinates), by
        default 1
    z_min : float, optional
        Lower z bound of the mesh, by default 0
    z_max : float or list[float], optional
        Upper z bound of each coarse interval in z (absolute coordinates), by
        default 1
    x_bins : int or list[int], optional
        Number of mesh bins in each coarse interval in x, one entry per entry
        of ``x_max``, by default 1
    y_bins : int or list[int], optional
        Number of mesh bins in each coarse interval in y, one entry per entry
        of ``y_max``, by default 1
    z_bins : int or list[int], optional
        Number of mesh bins in each coarse interval in z, one entry per entry
        of ``z_max``, by default 1
    **kwargs : Any
        Passed to :class:`Tally`.
    """

    def __init__(
        self,
        x_min: float = 0,
        x_max: float | list[float] = 1,
        y_min: float = 0,
        y_max: float | list[float] = 1,
        z_min: float = 0,
        z_max: float | list[float] = 1,
        x_bins: int | list[int] = 1,
        y_bins: int | list[int] = 1,
        z_bins: int | list[int] = 1,
        **kwargs: Any,
    ) -> None:
        """Initialise the RectilinearFluenceMesh."""
        super().__init__(**kwargs)

        # MCNP tally type 4 is a track length (fluence) tally
        self.mcnp_tally_designator = 4
        self.openmc_tally_score = ["flux"]

        # the lower corner of the mesh
        self.x_min: float = x_min
        self.y_min: float = y_min
        self.z_min: float = z_min

        # the coarse interval upper bounds (a single value is stored as a list)
        self.x_max: float | list[float] = x_max
        self.y_max: float | list[float] = y_max
        self.z_max: float | list[float] = z_max

        # the number of bins in each coarse interval (a single value is stored
        # as a list)
        self.x_bins: list[int] = x_bins
        self.y_bins: list[int] = y_bins
        self.z_bins: list[int] = z_bins

    @property
    def x_max(self):
        """Upper x bound of each coarse interval, always held as a list."""
        return self._x_max

    @x_max.setter
    def x_max(self, x_max):
        self._x_max = [x_max] if isnumeric(x_max) else x_max

    @property
    def y_max(self):
        """Upper y bound of each coarse interval, always held as a list."""
        return self._y_max

    @y_max.setter
    def y_max(self, y_max):
        self._y_max = [y_max] if isnumeric(y_max) else y_max

    @property
    def z_max(self):
        """Upper z bound of each coarse interval, always held as a list."""
        return self._z_max

    @z_max.setter
    def z_max(self, z_max):
        self._z_max = [z_max] if isnumeric(z_max) else z_max

    @property
    def x_bins(self):
        """Number of bins in each coarse interval in x, always held as a list."""
        return self._x_bins

    @x_bins.setter
    def x_bins(self, x_bins):
        self._x_bins = [x_bins] if isnumeric(x_bins) else x_bins

    @property
    def y_bins(self):
        """Number of bins in each coarse interval in y, always held as a list."""
        return self._y_bins

    @y_bins.setter
    def y_bins(self, y_bins):
        self._y_bins = [y_bins] if isnumeric(y_bins) else y_bins

    @property
    def z_bins(self):
        """Number of bins in each coarse interval in z, always held as a list."""
        return self._z_bins

    @z_bins.setter
    def z_bins(self, z_bins):
        self._z_bins = [z_bins] if isnumeric(z_bins) else z_bins

    @classmethod
    def from_bounding_box(
        cls, bounding_box: BoundingBox, resolution: float, extension: float= 0.0,
        **kwargs
    ) -> RectilinearFluenceMesh:
        """Mesh covering a bounding box, extended on every side.

        Each axis is a single coarse interval, divided into the number of bins
        which gives a bin width of at most ``resolution``.

        Parameters
        ----------
        bounding_box : BoundingBox
            The box to cover.
        resolution : float
            Maximum bin width in cm.
        extension : float
            Distance in cm by which the mesh extends beyond the box on every
            side.
        **kwargs : Any
            Passed to the constructor (e.g. ``particles``, ``energies``).

        Returns
        -------
        RectilinearFluenceMesh
            The mesh tally.
        """
        return cls(
            x_min=bounding_box.x_min - extension,
            x_max=bounding_box.x_max + extension,
            x_bins=math.ceil(((2 * extension) + bounding_box.x_length) / resolution),
            y_min=bounding_box.y_min - extension,
            y_max=bounding_box.y_max + extension,
            y_bins=math.ceil(((2 * extension) + bounding_box.y_length) / resolution),
            z_min=bounding_box.z_min - extension,
            z_max=bounding_box.z_max + extension,
            z_bins=math.ceil(((2 * extension) + bounding_box.z_length) / resolution),
            **kwargs,
        )

    @property
    def mcnp_card(self) -> MCNPCard:
        """MCNP FMESH card with comment, dose function and multiplier sub-cards.

        The mesh is written as a rectilinear (``geom = rec``) mesh. The origin
        is the lower corner of the mesh and the IMESH, JMESH and KMESH entries
        are the upper bounds of the coarse intervals in x, y and z.

        Raises
        ------
        Exception
            If ``dose_conversion_factors`` is not a two-item list, tuple or
            ndarray.
        """
        rows = [["geom = rec"]]

        # lower corner of the mesh
        rows.append(
            [
                f"origin = {self.x_min:.{formatting.MCNP_EXP}e} {self.y_min:.{formatting.MCNP_EXP}e} {self.z_min:.{formatting.MCNP_EXP}e}"
            ]
        )

        # i mesh and ints are the x coarse interval upper bounds and the
        # number of bins in each interval
        rows.append(
            [
                "imesh",
                *[f"{v:.{formatting.MCNP_EXP}e}" for v in self._x_max],
                "iints",
                *[f"{int(x_bin)}" for x_bin in self._x_bins],
            ]
        )
        # j mesh and ints are the y coarse interval upper bounds and the
        # number of bins in each interval
        rows.append(
            [
                "jmesh",
                *[f"{v:.{formatting.MCNP_EXP}e}" for v in self._y_max],
                "jints",
                *[f"{int(y_bin)}" for y_bin in self._y_bins],
            ]
        )
        # k mesh and ints are the z coarse interval upper bounds and the
        # number of bins in each interval
        rows.append(
            [
                "kmesh",
                *[f"{v:.{formatting.MCNP_EXP}e}" for v in self._z_max],
                "kints",
                *[f"{int(z_bin)}" for z_bin in self._z_bins],
            ]
        )

        particles = " ".join(
            [MCNP_PARTICLE_DESIGNATORS[p.lower()].upper() for p in self.particles]
        )

        if self.energies:
            rows.append(["emesh"])
            rows.append([*[f"{v:.{formatting.MCNP_DP}e}" for v in self.energies]])

        mcnp_card = MCNPCard(
            f"FMESH{self.number}{self.mcnp_tally_designator}:{particles}", rows
        )

        # comment
        if self.comment:
            mcnp_card.add_subcard(
                MCNPCard(
                    f"FC{self.number}{self.mcnp_tally_designator}", [[self.comment]]
                )
            )

        if self.dose_conversion_factors:
            # check format of dose conversion factors
            if (
                isinstance(self.dose_conversion_factors, (list, tuple, np.ndarray))
                and len(self.dose_conversion_factors) == 2
            ):
                # check dose interpolation method
                if self.mcnp.dose_interpolation.lower() not in {
                    "log-log",
                    "log-linear",
                    "linear-log",
                    "linear-linear",
                }:
                    logger.warning(
                        f"dose_interpolations for MCNP should be one of: 'log-log', 'log-linear', 'linear-log', 'linear-linear'. Not '{self.mcnp.dose_interpolation}'. Defaulted to 'log-log'"
                    )
                    mcnp_interpolation = "log-log"
                else:
                    mcnp_interpolation = self.mcnp.dose_interpolation
                a_interpolation = mcnp_interpolation[:3].upper()
                b_interpolation = mcnp_interpolation.split("-")[1][:3].upper()
                rows_de_df = [
                    [
                        f"de{self.number}{self.mcnp_tally_designator: <{formatting.MCNP_EXP + 3}}",
                        f"df{self.number}{self.mcnp_tally_designator}",
                    ]
                ]
                rows_de_df.append(
                    [
                        f"{a_interpolation: <{formatting.MCNP_EXP + 6}}",
                        f"{b_interpolation}",
                    ]
                )
                for energy, dose_factor in zip(*self.dose_conversion_factors):
                    rows_de_df.append(
                        [
                            f"{energy:.{formatting.MCNP_EXP}e}",
                            f"{dose_factor:.{formatting.MCNP_EXP}e}",
                        ]
                    )

                mcnp_card.add_subcard(MCNPCard("#", rows_de_df))
            else:
                msg = f"dose_conversion_factors should be a 2d list, tuple of numpy ndarray type, not {type(self.dose_conversion_factors)}"
                raise Exception(msg)

        # multiplier
        if self.mcnp.multiplier:
            if isinstance(self.mcnp.multiplier, (list, tuple)):
                multiplier_as_string = [
                    f"{v:.{formatting.MCNP_DP}}" if isinstance(v, float) else f"{v}"
                    for v in self.mcnp.multiplier
                ]
            else:
                multiplier_as_string = [
                    f"{self.mcnp.multiplier:.{formatting.MCNP_DP}e}"
                ]
            mcnp_card.add_subcard(
                MCNPCard(
                    f"FM{self.number}{self.mcnp_tally_designator}",
                    [multiplier_as_string],
                )
            )

        return mcnp_card

    @property
    def openmc_tally(self) -> openmc.Tally:
        """OpenMC tally on a rectilinear mesh with particle, energy and dose filters.

        The mesh is an ``openmc.RegularMesh`` when each axis is a single coarse
        interval, and an ``openmc.RectilinearMesh`` otherwise, so that every coarse
        interval is meshed as in MCNP. Energies are converted from MeV to eV.

        Raises
        ------
        Exception
            If the number of bins and coarse intervals differ along an axis, or
            ``dose_conversion_factors`` is badly formatted.
        """
        filters = []

        if len(self._x_max) == len(self._y_max) == len(self._z_max) == 1:
            # one coarse interval per axis is a regular mesh
            mesh = openmc.RegularMesh()
            mesh.dimension = [self._x_bins[0], self._y_bins[0], self._z_bins[0]]
            mesh.lower_left = [self.x_min, self.y_min, self.z_min]
            mesh.upper_right = [self._x_max[-1], self._y_max[-1], self._z_max[-1]]
        else:
            # several coarse intervals need the edges of every bin
            mesh = openmc.RectilinearMesh()
            mesh.x_grid = _grid_from_coarse_intervals(self.x_min, self._x_max, self._x_bins)
            mesh.y_grid = _grid_from_coarse_intervals(self.y_min, self._y_max, self._y_bins)
            mesh.z_grid = _grid_from_coarse_intervals(self.z_min, self._z_max, self._z_bins)

        mesh_filter = openmc.MeshFilter(mesh)

        particle_filter = openmc.ParticleFilter(
            self.particles
        )  # doesn't work for all openmc particles

        filters.extend([particle_filter, mesh_filter])

        openmc_tally = openmc.Tally()
        openmc_tally.scores = self.openmc_tally_score

        # Comment/name
        if self.comment:
            openmc_tally.name = self.comment

        # Energy
        if self.energies:
            energy_filter = openmc.EnergyFilter([e * 1e6 for e in self.energies])
            filters.append(energy_filter)

        if self.dose_conversion_factors:
            # check format of dose conversion factors
            if (
                isinstance(self.dose_conversion_factors, (list, tuple, np.ndarray))
                and len(self.dose_conversion_factors) == 2
            ):
                dose_filter = openmc.EnergyFunctionFilter(
                    [e * 1e6 for e in self.dose_conversion_factors[0]],
                    self.dose_conversion_factors[1],
                )
                # check dose interpolation method
                if self.openmc_params.dose_interpolation.lower() not in {
                    "log-log",
                    "log-linear",
                    "linear-log",
                    "linear-linear",
                    "histogram",
                    "quadratic",
                    "cubic",
                }:
                    logger.warning(
                        f"dose_interpolations for OpenMC should be one of: 'log-log', 'log-linear', 'linear-log', 'linear-linear', 'histogram', 'quadratic', 'cubic'. Not '{self.openmc_params.dose_interpolation}'. Defaulted to 'log-log'"
                    )
                    openmc_interpolation = "log-log"
                else:
                    openmc_interpolation = self.openmc_params.dose_interpolation
                dose_filter.interpolation = openmc_interpolation
                filters.append(dose_filter)
            else:
                msg = f"dose_conversion_factors should be a 2d list, tuple of numpy ndarray type, not {type(self.dose_conversion_factors)}"
                raise Exception(msg)

        openmc_tally.filters = filters

        return openmc_tally



class FluenceCylindricalMeshTally(Tally):
    """Cylindrical mesh fluence tally (MCNP FMESH ``geom = cyl``, OpenMC mesh filter).

    The mesh is a cylinder whose base is centred on (``x0``, ``y0``, ``z0``)
    and whose axis points along ``axis``. Radius and height are measured from
    that origin and the angle is measured from ``vector``, anticlockwise when
    looking down the axis towards the origin. Along each of the radial, height
    and angular directions the mesh is divided into one or more coarse
    intervals ending at the values in ``radial_max``, ``height_max`` and
    ``theta_max``. The matching entry of ``radial_bins``, ``height_bins`` or
    ``theta_bins`` gives the number of equal mesh bins in each coarse interval,
    as for the MCNP IMESH/IINTS, JMESH/JINTS and KMESH/KINTS entries. Lengths
    are in cm, angles in radians and energies in MeV.

    Parameters
    ----------
    x0 : float, optional
        x coordinate of the centre of the base of the cylinder, by default 0
    y0 : float, optional
        y coordinate of the centre of the base of the cylinder, by default 0
    z0 : float, optional
        z coordinate of the centre of the base of the cylinder, by default 0
    theta_max : float or list[float], optional
        Upper angle of each coarse interval in radians, measured from
        ``vector``, up to a full turn (2 pi), by default 2 pi
    theta_bins : int or list[int], optional
        Number of mesh bins in each angular coarse interval, one entry per
        entry of ``theta_max``, by default 1
    height_max : float or list[float], optional
        Upper bound of each coarse interval along the axis, measured from the
        origin, by default 1
    height_bins : int or list[int], optional
        Number of mesh bins in each height coarse interval, one entry per entry
        of ``height_max``, by default 1
    radial_max : float or list[float], optional
        Upper radius of each coarse interval, measured from the axis (the first
        interval starts at a radius of zero), by default 1
    radial_bins : int or list[int], optional
        Number of mesh bins in each radial coarse interval, one entry per entry
        of ``radial_max``, by default 1
    axis : list[float], optional
        Direction of the axis of the cylinder (MCNP AXS), by default
        (0, 0, 1). OpenMC meshes only support the z axis.
    vector : list[float], optional
        Direction from which the angle is measured (MCNP VEC), which must not
        be parallel to ``axis``, by default (1, 0, 0). OpenMC meshes only
        support the x axis.
    **kwargs : Any
        Passed to :class:`Tally`.
    """

    def __init__(
        self,
        x0: float = 0.0,
        y0: float = 0.0,
        z0: float = 0.0,
        theta_max: float | list[float] = math.tau,
        theta_bins: int | list[int] = 1,
        height_max: float | list[float] = 1,
        height_bins: int | list[int] = 1,
        radial_max: float | list[float] = 1,
        radial_bins: int | list[int] = 1,
        axis: list[int] = (0, 0, 1),
        vector: list[int] = (1, 0, 0),
        **kwargs: Any,
    ) -> None:
        """Initialise the FluenceCylindricalMeshTally."""
        super().__init__(**kwargs)

        # MCNP tally type 4 is a track length (fluence) tally
        self.mcnp_tally_designator = 4
        self.openmc_tally_score = ["flux"]

        # the centre of the base of the cylinder
        self.x0 = x0
        self.y0 = y0
        self.z0 = z0

        # the coarse interval upper bounds and the number of bins in each
        # interval (a single value is stored as a list). The angles are in
        # radians
        self.theta_max: float = theta_max
        self.theta_bins: int | list[int] = theta_bins

        self.height_max: float | list[float] = height_max
        self.height_bins: int | list[int] = height_bins

        self.radial_max: float | list[float] = radial_max
        self.radial_bins: int | list[int] = radial_bins

        # the direction of the axis and the direction from which the angle is
        # measured
        self.axis = axis
        self.vector = vector

    @property
    def theta_max(self):
        """Upper angle of each coarse interval in radians, always held as a list."""
        return self._theta_max

    @theta_max.setter
    def theta_max(self, theta_max):
        self._theta_max = [theta_max] if isnumeric(theta_max) else theta_max

    @property
    def height_max(self):
        """Upper bound of each height coarse interval, always held as a list."""
        return self._height_max

    @height_max.setter
    def height_max(self, height_max):
        self._height_max = [height_max] if isnumeric(height_max) else height_max

    @property
    def radial_max(self):
        """Upper radius of each radial coarse interval, always held as a list."""
        return self._radial_max

    @radial_max.setter
    def radial_max(self, radial_max):
        self._radial_max = [radial_max] if isnumeric(radial_max) else radial_max

    @property
    def theta_bins(self):
        """Number of bins in each angular coarse interval, always held as a list."""
        return self._theta_bins

    @theta_bins.setter
    def theta_bins(self, theta_bins):
        self._theta_bins = [theta_bins] if isnumeric(theta_bins) else theta_bins

    @property
    def height_bins(self):
        """Number of bins in each height coarse interval, always held as a list."""
        return self._height_bins

    @height_bins.setter
    def height_bins(self, height_bins):
        self._height_bins = [height_bins] if isnumeric(height_bins) else height_bins

    @property
    def radial_bins(self):
        """Number of bins in each radial coarse interval, always held as a list."""
        return self._radial_bins

    @radial_bins.setter
    def radial_bins(self, radial_bins):
        self._radial_bins = [radial_bins] if isnumeric(radial_bins) else radial_bins

    @classmethod
    def from_bounding_box(
        cls, bounding_box: BoundingBox, resolution_theta: float, 
        resolution_height: float, resolution_radial: float, extension: float=0.0,
        **kwargs
    ) -> FluenceCylindricalMeshTally:
        """Mesh covering a bounding box, extended on every side.

        The axis is the z axis through the centre of the box in x and y. The
        mesh covers a full turn and its radius reaches the larger half width of
        the box in x and y, and its height covers the box in z, each plus the
        extension. Each direction is a single coarse interval.

        Parameters
        ----------
        bounding_box : BoundingBox
            The box to cover.
        resolution_theta : float
            Maximum angular bin width in radians.
        resolution_height : float
            Maximum height bin width in cm.
        resolution_radial : float
            Maximum radial bin width in cm.
        extension : float
            Distance in cm by which the mesh extends beyond the box.
        **kwargs : Any
            Passed to the constructor (e.g. ``particles``, ``energies``).

        Returns
        -------
        FluenceCylindricalMeshTally
            The mesh tally.
        """
        return cls(
            x0=bounding_box.x_mid,
            y0=bounding_box.y_mid,
            z0=bounding_box.z_min - extension,
            theta_max=math.tau,
            theta_bins=math.ceil(math.tau / resolution_theta),
            height_max = bounding_box.z_max + extension,
            height_bins = math.ceil(((2.0 * extension) + bounding_box.z_length) / resolution_height),
            radial_max = (max(bounding_box.x_length, bounding_box.y_length) / 2.0 ) + extension,
            radial_bins = math.ceil(((max(bounding_box.x_length, bounding_box.y_length) / 2.0 ) + extension) / resolution_radial),
            **kwargs
        )

    @property
    def mcnp_card(self) -> MCNPCard:
        """MCNP FMESH card with comment, dose function and multiplier sub-cards.

        The mesh is written as a cylindrical (``geom = cyl``) mesh. The origin
        is the centre of the base of the cylinder, AXS the direction of the
        axis, VEC the direction from which the angle is measured, and the
        IMESH, JMESH and KMESH entries the upper bounds of the radial, height
        and angular coarse intervals. The angles are written as fractions of a
        turn (0 to 1), as MCNP requires, converted from the radians of
        ``theta_max``.

        Raises
        ------
        Exception
            If ``dose_conversion_factors`` is not a two-item list, tuple or
            ndarray.
        """
        rows = [["geom = cyl"]]

        # centre of the base of the cylinder
        rows.append(
            [
                f"origin = {self.x0:.{formatting.MCNP_EXP}e} {self.y0:.{formatting.MCNP_EXP}e} {self.z0:.{formatting.MCNP_EXP}e}"
            ]
        )

        # direction of the axis of the cylinder
        rows.append(
            [
                f"axs = " + " ".join([f"{v:.{formatting.MCNP_EXP}e}" for v in self.axis])
            ]
        )

        # direction from which the angle is measured
        rows.append(
            [
                f"vec = " + " ".join([f"{v:.{formatting.MCNP_EXP}e}" for v in self.vector])
            ]
        )

        # i mesh and ints are the radial coarse interval upper bounds (the first
        # interval starts at the axis) and the number of bins in each interval
        rows.append(
            [
                "imesh",
                *[f"{v:.{formatting.MCNP_EXP}e}" for v in self._radial_max],
                "iints",
                *[f"{int(radial_bin)}" for radial_bin in self._radial_bins],
            ]
        )

        # j mesh and ints are the upper bounds along the axis, measured from the
        # origin, and the number of bins in each interval
        rows.append(
            [
                "jmesh",
                *[f"{v:.{formatting.MCNP_EXP}e}" for v in self._height_max],
                "jints",
                *[f"{int(radial_bin)}" for radial_bin in self._height_bins],
            ]
        )

        # k mesh and ints are the angular coarse interval upper bounds and the
        # number of bins in each interval. MCNP takes the angles in revolutions
        # (0 to 1), not radians or degrees, so convert from radians
        rows.append(
            [
                "kmesh",
                *[f"{v/(2.0 * math.pi):.{formatting.MCNP_EXP}e}" for v in self._theta_max],
                "kints",
                *[f"{int(radial_bin)}" for radial_bin in self._theta_bins],
            ]
        )

        particles = " ".join(
            [MCNP_PARTICLE_DESIGNATORS[p.lower()].upper() for p in self.particles]
        )

        if self.energies:
            rows.append(["emesh"])
            rows.append([*[f"{v:.{formatting.MCNP_DP}e}" for v in self.energies]])

        mcnp_card = MCNPCard(
            f"FMESH{self.number}{self.mcnp_tally_designator}:{particles}", rows
        )

        # comment
        if self.comment:
            mcnp_card.add_subcard(
                MCNPCard(
                    f"FC{self.number}{self.mcnp_tally_designator}", [[self.comment]]
                )
            )

        if self.dose_conversion_factors:
            # check format of dose conversion factors
            if (
                isinstance(self.dose_conversion_factors, (list, tuple, np.ndarray))
                and len(self.dose_conversion_factors) == 2
            ):
                # check dose interpolation method
                if self.mcnp.dose_interpolation.lower() not in {
                    "log-log",
                    "log-linear",
                    "linear-log",
                    "linear-linear",
                }:
                    logger.warning(
                        f"dose_interpolations for MCNP should be one of: 'log-log', 'log-linear', 'linear-log', 'linear-linear'. Not '{self.mcnp.dose_interpolation}'. Defaulted to 'log-log'"
                    )
                    mcnp_interpolation = "log-log"
                else:
                    mcnp_interpolation = self.mcnp.dose_interpolation
                a_interpolation = mcnp_interpolation[:3].upper()
                b_interpolation = mcnp_interpolation.split("-")[1][:3].upper()
                rows_de_df = [
                    [
                        f"de{self.number}{self.mcnp_tally_designator: <{formatting.MCNP_EXP + 3}}",
                        f"df{self.number}{self.mcnp_tally_designator}",
                    ]
                ]
                rows_de_df.append(
                    [
                        f"{a_interpolation: <{formatting.MCNP_EXP + 6}}",
                        f"{b_interpolation}",
                    ]
                )
                for energy, dose_factor in zip(*self.dose_conversion_factors):
                    rows_de_df.append(
                        [
                            f"{energy:.{formatting.MCNP_EXP}e}",
                            f"{dose_factor:.{formatting.MCNP_EXP}e}",
                        ]
                    )

                mcnp_card.add_subcard(MCNPCard("#", rows_de_df))
            else:
                msg = f"dose_conversion_factors should be a 2d list, tuple of numpy ndarray type, not {type(self.dose_conversion_factors)}"
                raise Exception(msg)

        # multiplier
        if self.mcnp.multiplier:
            if isinstance(self.mcnp.multiplier, (list, tuple)):
                multiplier_as_string = [
                    f"{v:.{formatting.MCNP_DP}}" if isinstance(v, float) else f"{v}"
                    for v in self.mcnp.multiplier
                ]
            else:
                multiplier_as_string = [
                    f"{self.mcnp.multiplier:.{formatting.MCNP_DP}e}"
                ]
            mcnp_card.add_subcard(
                MCNPCard(
                    f"FM{self.number}{self.mcnp_tally_designator}",
                    [multiplier_as_string],
                )
            )

        return mcnp_card

    @property
    def openmc_tally(self) -> openmc.Tally:
        """OpenMC tally on a cylindrical mesh with particle, energy and dose filters.

        The radial, height and angular grids start at zero, relative to the origin
        of the mesh, and contain every bin edge of every coarse interval. Energies
        are converted from MeV to eV.

        OpenMC cylindrical meshes can only have their axis along z and measure the
        angle from the x axis, so any other ``axis`` or ``vector`` is not supported.

        Raises
        ------
        Exception
            If ``axis`` is not along +z, ``vector`` is not along +x, the number of
            bins and coarse intervals differ along a direction, or
            ``dose_conversion_factors`` is badly formatted.
        """
        # openmc meshes cannot be rotated
        for name, direction, openmc_direction in (
            ("axis", self.axis, (0.0, 0.0, 1.0)),
            ("vector", self.vector, (1.0, 0.0, 0.0)),
        ):
            unit_direction = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
            if not np.allclose(unit_direction, openmc_direction):
                msg = (
                    f"OpenMC cylindrical meshes only support {name} = {openmc_direction}, "
                    f"not {tuple(direction)}"
                )
                raise Exception(msg)

        filters = []

        # the mesh grids are relative to the origin of the mesh. The radial and
        # angular grids start at zero, as for MCNP, and the angles are already in
        # radians
        mesh = openmc.CylindricalMesh(
            r_grid=_grid_from_coarse_intervals(0.0, self._radial_max, self._radial_bins),
            z_grid=_grid_from_coarse_intervals(0.0, self._height_max, self._height_bins),
            phi_grid=_grid_from_coarse_intervals(0.0, self._theta_max, self._theta_bins),
            origin=(self.x0, self.y0, self.z0),
        )

        mesh_filter = openmc.MeshFilter(mesh)

        particle_filter = openmc.ParticleFilter(
            self.particles
        )  # doesn't work for all openmc particles

        filters.extend([particle_filter, mesh_filter])

        openmc_tally = openmc.Tally()
        openmc_tally.scores = self.openmc_tally_score

        # Comment/name
        if self.comment:
            openmc_tally.name = self.comment

        # Energy
        if self.energies:
            energy_filter = openmc.EnergyFilter([e * 1e6 for e in self.energies])
            filters.append(energy_filter)

        if self.dose_conversion_factors:
            # check format of dose conversion factors
            if (
                isinstance(self.dose_conversion_factors, (list, tuple, np.ndarray))
                and len(self.dose_conversion_factors) == 2
            ):
                dose_filter = openmc.EnergyFunctionFilter(
                    [e * 1e6 for e in self.dose_conversion_factors[0]],
                    self.dose_conversion_factors[1],
                )
                # check dose interpolation method
                if self.openmc_params.dose_interpolation.lower() not in {
                    "log-log",
                    "log-linear",
                    "linear-log",
                    "linear-linear",
                    "histogram",
                    "quadratic",
                    "cubic",
                }:
                    logger.warning(
                        f"dose_interpolations for OpenMC should be one of: 'log-log', 'log-linear', 'linear-log', 'linear-linear', 'histogram', 'quadratic', 'cubic'. Not '{self.openmc_params.dose_interpolation}'. Defaulted to 'log-log'"
                    )
                    openmc_interpolation = "log-log"
                else:
                    openmc_interpolation = self.openmc_params.dose_interpolation
                dose_filter.interpolation = openmc_interpolation
                filters.append(dose_filter)
            else:
                msg = f"dose_conversion_factors should be a 2d list, tuple of numpy ndarray type, not {type(self.dose_conversion_factors)}"
                raise Exception(msg)

        openmc_tally.filters = filters

        return openmc_tally