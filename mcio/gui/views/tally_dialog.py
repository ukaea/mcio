"""The dialog to add or edit a tally: its type, label, particles, energy bins (a
FISPACT group structure or custom bounds) and, for a mesh, its voxel size or its
bin boundaries (rectilinear), or its radial, height and angular bins
(cylindrical)."""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Callable

import numpy as np
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from ..tallies import (
    ADDABLE_TYPES,
    CYLINDRICAL_MESH,
    DEFAULT_CYLINDER,
    DEFAULT_RECTILINEAR,
    MESH,
    TALLY_TYPES,
    TallySpec,
    group_description,
    group_structures,
    mesh_geometry,
)

ENERGY_NONE = "none"
ENERGY_GROUPS = "groups"
ENERGY_CUSTOM = "custom"

# how a rectilinear mesh is defined
MESH_VOXELS = "voxels"
MESH_BOUNDARIES = "boundaries"


def parse_numbers(text: str, name: str, integers: bool = False) -> list:
    """Numbers from text separated by commas, spaces or new lines.

    Raises
    ------
    ValueError
        If a value is not a number (or not a whole number when ``integers``), or
        there are none.
    """
    pieces = [v for v in re.split(r"[,\s]+", text.strip()) if v]
    if not pieces:
        raise ValueError(f"give {name}")
    try:
        if integers:
            values = [float(v) for v in pieces]
            if any(v != int(v) for v in values):
                raise ValueError
            return [int(v) for v in values]
        return [float(v) for v in pieces]
    except ValueError:
        kind = "whole numbers" if integers else "numbers"
        raise ValueError(f"{name} must be {kind} separated by commas") from None


def format_numbers(values) -> str:
    """Numbers as the text the fields show."""
    return ", ".join(f"{v:g}" for v in values)


def parse_energies(text: str) -> list[float]:
    """Energy bounds from text separated by commas, spaces or new lines.

    Raises
    ------
    ValueError
        If a value is not a number, there are fewer than two, or they do not
        increase.
    """
    values = [float(v) for v in re.split(r"[,\s]+", text.strip()) if v]
    if len(values) < 2:
        raise ValueError("give at least two energy bounds")
    if any(b <= a for a, b in zip(values, values[1:])) or values[0] < 0:
        raise ValueError("energy bounds must be positive and increase")
    return values


class TallyDialog(QDialog):
    """Add or edit one tally.

    Parameters
    ----------
    spec : TallySpec
        The tally to edit, or the starting values of a new one (copied).
    describe : Callable[[TallySpec], str] | None
        Text about a tally shown under the label (the solids it matches and the
        voxels of its mesh), refreshed as the fields change.
    bounds_of : Callable[[TallySpec], np.ndarray | None] | None
        The bounding box (x_min, x_max, y_min, y_max, z_min, z_max) of the
        solids a tally matches, used to start a mesh from the size of the
        solids.
    labels : list[str] | None
        When several items are given a tally each, their labels, shown instead
        of the label field.
    title : str
        Window title.
    """

    def __init__(
        self,
        spec: TallySpec,
        describe: Callable[[TallySpec], str] | None = None,
        bounds_of: Callable[[TallySpec], np.ndarray | None] | None = None,
        labels: list[str] | None = None,
        title: str = "Tally",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(460)
        self._spec = copy.deepcopy(spec)
        self._describe = describe
        self._bounds_of = bounds_of
        self._labels = labels or []

        form = QFormLayout()

        self.type = QComboBox()
        types = list(ADDABLE_TYPES)
        if spec.tally_type not in types:
            types.append(spec.tally_type)
        for key in types:
            self.type.addItem(TALLY_TYPES[key], key)
        self.type.setCurrentIndex(self.type.findData(spec.tally_type))
        form.addRow("Type", self.type)

        self.label = QLineEdit(spec.label)
        self.label.setToolTip(
            "Matched as text inside the structure path of each solid (the key of "
            "the tally json), so 'Blanket' also matches 'Blanket_2'"
        )
        if self._labels:
            self.label.setText("; ".join(self._labels))
            self.label.setReadOnly(True)
        form.addRow("Label", self.label)

        self.comment = QLineEdit(spec.comment)
        self.comment.setPlaceholderText("optional, the name in the MCNP and OpenMC files")
        form.addRow("Name", self.comment)

        self.particles = QLineEdit(", ".join(spec.particles))
        self.particles.setToolTip("neutron, photon, ... separated by commas")
        form.addRow("Particles", self.particles)

        self.energy_mode = QComboBox()
        self.energy_mode.addItem("One bin (no energies)", ENERGY_NONE)
        self.energy_mode.addItem("Group structure", ENERGY_GROUPS)
        self.energy_mode.addItem("Custom bounds (MeV)", ENERGY_CUSTOM)
        form.addRow("Energy bins", self.energy_mode)

        self.groups = QComboBox()
        for groups in group_structures():
            self.groups.addItem(group_description(groups), groups)
        form.addRow("Group structure", self.groups)

        self.custom = QLineEdit()
        self.custom.setPlaceholderText("e.g. 0, 1e-6, 0.1, 1, 14.1 (MeV)")
        form.addRow("Bounds (MeV)", self.custom)

        self.mesh_mode = QComboBox()
        self.mesh_mode.addItem("Voxel size over the solids", MESH_VOXELS)
        self.mesh_mode.addItem("Bin boundaries", MESH_BOUNDARIES)
        self.mesh_mode.setToolTip(
            "A voxel size gives equal bins over the bounding box of the matched "
            "solids. Bin boundaries give the mesh in one or more coarse intervals "
            "per axis, each with its own number of bins"
        )
        form.addRow("Mesh from", self.mesh_mode)

        self.resolution = QDoubleSpinBox()
        self.resolution.setDecimals(4)
        self.resolution.setRange(1e-4, 1e6)
        self.resolution.setSuffix(" cm")
        self.resolution.setToolTip("Voxel size of the mesh over the matched solids")
        form.addRow("Voxel size", self.resolution)

        self.extension = QDoubleSpinBox()
        self.extension.setDecimals(4)
        self.extension.setRange(0.0, 1e6)
        self.extension.setSuffix(" cm")
        self.extension.setToolTip(
            "Grow the mesh beyond the matched solids. A mesh with an extension is "
            "saved with its bounds written out"
        )
        form.addRow("Extension", self.extension)

        # a rectilinear mesh with boundaries: the lower corner and, for each axis,
        # the upper bound of every coarse interval and its number of bins
        self.rect_fields: dict[str, QLineEdit] = {}
        rect = QGridLayout()
        for column, text in enumerate(("Lower", "Upper bounds (cm)", "Bins")):
            rect.addWidget(QLabel(text), 0, column + 1)
        for row, axis in enumerate("xyz", start=1):
            rect.addWidget(QLabel(axis.upper()), row, 0)
            for column, key in enumerate((f"{axis}_min", f"{axis}_max", f"{axis}_bins")):
                edit = QLineEdit()
                self.rect_fields[key] = edit
                rect.addWidget(edit, row, column + 1)
        self.rect_fields["x_max"].setToolTip(
            "The end of each coarse interval, from the lower bound. Several values, "
            "separated by commas, give a mesh that is finer in some places"
        )
        self.rect_fields["x_bins"].setToolTip(
            "The number of equal bins in each coarse interval, one for each upper bound"
        )
        self.rect_widget = QWidget()
        self.rect_widget.setLayout(rect)
        rect.setContentsMargins(0, 0, 0, 0)
        form.addRow("Boundaries", self.rect_widget)

        # a cylindrical mesh: the origin and directions, then the bins of the
        # radius, the height from the origin and the angle from the vector
        self.cyl_fields: dict[str, QLineEdit] = {}
        for key, label, tip in (
            ("origin", "Origin (cm)", "The centre of the base of the cylinder: x, y, z"),
            ("axis", "Axis", "Direction of the axis, as x, y, z (MCNP AXS)"),
            (
                "vector",
                "Angle from",
                "Direction where the angle is zero (MCNP VEC), not parallel to the axis. "
                "The angle increases anticlockwise looking down the axis towards the origin",
            ),
        ):
            edit = QLineEdit()
            edit.setToolTip(tip)
            self.cyl_fields[key] = edit
            form.addRow(label, edit)
        cyl = QGridLayout()
        for column, text in enumerate(("Upper bounds", "Bins")):
            cyl.addWidget(QLabel(text), 0, column + 1)
        for row, (key, text) in enumerate(
            (
                ("radial", "Radius (cm)"),
                ("height", "Height (cm)"),
                ("theta", "Angle (degrees)"),
            ),
            start=1,
        ):
            cyl.addWidget(QLabel(text), row, 0)
            for column, name in enumerate((f"{key}_max", f"{key}_bins")):
                edit = QLineEdit()
                self.cyl_fields[name] = edit
                cyl.addWidget(edit, row, column + 1)
        self.cyl_fields["radial_max"].setToolTip(
            "The end of each coarse interval from the axis. Several values, separated "
            "by commas, give a finer mesh in some places"
        )
        self.cyl_fields["height_max"].setToolTip("Measured along the axis from the origin")
        self.cyl_fields["theta_max"].setToolTip(
            "Measured from the angle vector, up to 360 degrees"
        )
        self.cyl_widget = QWidget()
        self.cyl_widget.setLayout(cyl)
        cyl.setContentsMargins(0, 0, 0, 0)
        form.addRow("Bins", self.cyl_widget)

        self._voxel_rows = [
            (self.resolution, form.labelForField(self.resolution)),
            (self.extension, form.labelForField(self.extension)),
        ]
        self._rect_rows = [(self.rect_widget, form.labelForField(self.rect_widget))]
        self._cyl_rows = [
            (self.cyl_widget, form.labelForField(self.cyl_widget)),
            *[
                (self.cyl_fields[k], form.labelForField(self.cyl_fields[k]))
                for k in ("origin", "axis", "vector")
            ],
        ]
        self._mode_rows = [(self.mesh_mode, form.labelForField(self.mesh_mode))]
        self._group_rows = [
            (self.groups, form.labelForField(self.groups)),
        ]
        self._custom_rows = [(self.custom, form.labelForField(self.custom))]

        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color: #475569; background: transparent;")

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(self.info)
        layout.addWidget(buttons)

        self._load(spec)
        self.type.currentIndexChanged.connect(self._refresh)
        self.energy_mode.currentIndexChanged.connect(self._refresh)
        self.mesh_mode.currentIndexChanged.connect(self._mode_changed)
        for widget in (
            self.label,
            self.particles,
            self.custom,
            *self.rect_fields.values(),
            *self.cyl_fields.values(),
        ):
            widget.textChanged.connect(self._refresh)
        for widget in (self.groups,):
            widget.currentIndexChanged.connect(self._refresh)
        for widget in (self.resolution, self.extension):
            widget.valueChanged.connect(self._refresh)
        self._refresh()

    # ----------------------------------------------------------------- fields

    def _load(self, spec: TallySpec) -> None:
        self.resolution.setValue(spec.resolution or 10.0)
        self.extension.setValue(spec.extension)
        explicit = spec.is_mesh and not spec.is_cylindrical and spec.resolution is None
        self.mesh_mode.setCurrentIndex(
            self.mesh_mode.findData(MESH_BOUNDARIES if explicit else MESH_VOXELS)
        )
        # both kinds of mesh have their fields filled, so the type can change
        for cylindrical in (False, True):
            if spec.params and spec.is_cylindrical == cylindrical:
                self._fill_mesh_fields(spec.params, cylindrical)
            else:
                self._fill_mesh_fields({}, cylindrical)
                self._seed_boundaries(spec, cylindrical)
        if spec.group_structure is not None:
            self.energy_mode.setCurrentIndex(self.energy_mode.findData(ENERGY_GROUPS))
            self.groups.setCurrentIndex(self.groups.findData(spec.group_structure))
        elif spec.energies:
            self.energy_mode.setCurrentIndex(self.energy_mode.findData(ENERGY_CUSTOM))
            self.custom.setText(", ".join(f"{e:g}" for e in spec.energies))

    def _fill_mesh_fields(self, params: dict, cylindrical: bool) -> None:
        """Show mesh parameters (the keys of the API) in the boundary fields."""
        if cylindrical:
            c = {**DEFAULT_CYLINDER, **params}
            fields = self.cyl_fields
            fields["origin"].setText(format_numbers([c["x0"], c["y0"], c["z0"]]))
            fields["axis"].setText(format_numbers(c["axis"]))
            fields["vector"].setText(format_numbers(c["vector"]))
            for key in ("radial", "height"):
                fields[f"{key}_max"].setText(format_numbers(c[f"{key}_max"]))
                fields[f"{key}_bins"].setText(format_numbers(c[f"{key}_bins"]))
            fields["theta_max"].setText(
                format_numbers([round(math.degrees(t), 9) for t in c["theta_max"]])
            )
            fields["theta_bins"].setText(format_numbers(c["theta_bins"]))
        else:
            r = {**DEFAULT_RECTILINEAR, **params}
            for axis in "xyz":
                self.rect_fields[f"{axis}_min"].setText(format_numbers([r[f"{axis}_min"]]))
                self.rect_fields[f"{axis}_max"].setText(format_numbers(r[f"{axis}_max"]))
                self.rect_fields[f"{axis}_bins"].setText(format_numbers(r[f"{axis}_bins"]))

    def _seed_boundaries(self, spec: TallySpec, cylindrical: bool) -> None:
        """Start the boundary fields from the bounding box of the matched
        solids, when there is one (a new mesh begins as the size of its solids)."""
        bounds = self._bounds_of(spec) if self._bounds_of is not None else None
        if bounds is None:
            return
        if cylindrical:
            centre = [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2]
            radius = 0.5 * math.hypot(bounds[1] - bounds[0], bounds[3] - bounds[2])
            height = bounds[5] - bounds[4]
            self._fill_mesh_fields(
                {
                    "x0": centre[0],
                    "y0": centre[1],
                    "z0": bounds[4],
                    "radial_max": [round(radius, 6)],
                    "radial_bins": [10],
                    "height_max": [round(height, 6)],
                    "height_bins": [10],
                },
                True,
            )
            return
        trial = copy.deepcopy(spec)
        trial.tally_type = MESH
        trial.resolution = self.resolution.value()
        trial.extension = self.extension.value()
        grid = mesh_geometry(trial, bounds)
        if grid is None:
            return
        params = {}
        for i, axis in enumerate("xyz"):
            params[f"{axis}_min"] = float(grid.edges[i][0])
            params[f"{axis}_max"] = [float(grid.edges[i][-1])]
            params[f"{axis}_bins"] = [len(grid.edges[i]) - 1]
        self._fill_mesh_fields(params, False)

    def _mode_changed(self, *_) -> None:
        """Moving to bin boundaries starts them from the voxels of the mesh."""
        if self.mesh_mode.currentData() == MESH_BOUNDARIES:
            self._seed_boundaries(self._current(), False)
        self._refresh()

    def _read_mesh_params(self, cylindrical: bool) -> dict:
        """The mesh parameters (the keys of the API) in the boundary fields.

        Raises
        ------
        ValueError
            If a field is not valid.
        """
        if cylindrical:
            f = {k: v.text() for k, v in self.cyl_fields.items()}
            origin = parse_numbers(f["origin"], "the origin")
            axis = parse_numbers(f["axis"], "the axis")
            vector = parse_numbers(f["vector"], "the angle direction")
            if len(origin) != 3 or len(axis) != 3 or len(vector) != 3:
                raise ValueError("the origin, axis and angle direction each need three numbers")
            return {
                "x0": origin[0],
                "y0": origin[1],
                "z0": origin[2],
                "axis": axis,
                "vector": vector,
                "radial_max": parse_numbers(f["radial_max"], "the radius bounds"),
                "radial_bins": parse_numbers(f["radial_bins"], "the radial bins", True),
                "height_max": parse_numbers(f["height_max"], "the height bounds"),
                "height_bins": parse_numbers(f["height_bins"], "the height bins", True),
                "theta_max": [
                    math.radians(t) for t in parse_numbers(f["theta_max"], "the angle bounds")
                ],
                "theta_bins": parse_numbers(f["theta_bins"], "the angle bins", True),
            }
        params: dict = {}
        for axis in "xyz":
            lower = parse_numbers(self.rect_fields[f"{axis}_min"].text(), f"the {axis} lower bound")
            if len(lower) != 1:
                raise ValueError(f"the {axis} lower bound is one number")
            params[f"{axis}_min"] = lower[0]
            params[f"{axis}_max"] = parse_numbers(
                self.rect_fields[f"{axis}_max"].text(), f"the {axis} upper bounds"
            )
            params[f"{axis}_bins"] = parse_numbers(
                self.rect_fields[f"{axis}_bins"].text(), f"the {axis} bins", True
            )
        return params

    def _current(self) -> TallySpec:
        """The tally as the fields now describe it (the energies of a bad custom
        entry are left empty)."""
        spec = copy.deepcopy(self._spec)
        spec.tally_type = self.type.currentData()
        spec.label = self.label.text().strip() if not self._labels else spec.label
        spec.comment = self.comment.text().strip()
        particles = [p.lower() for p in re.split(r"[,\s]+", self.particles.text()) if p]
        spec.particles = particles or ["neutron"]
        mode = self.energy_mode.currentData()
        spec.group_structure = None
        spec.energies = None
        if mode == ENERGY_GROUPS:
            spec.group_structure = self.groups.currentData()
        elif mode == ENERGY_CUSTOM:
            try:
                spec.energies = parse_energies(self.custom.text())
            except ValueError:
                spec.energies = None
        spec.resolution = None
        spec.extension = 0.0
        spec.params = {}
        if spec.is_cylindrical:
            try:
                spec.params = self._read_mesh_params(True)
            except ValueError:
                spec.params = {}
        elif spec.is_mesh:
            if self.mesh_mode.currentData() == MESH_VOXELS:
                spec.resolution = self.resolution.value()
                spec.extension = self.extension.value()
            else:
                try:
                    spec.params = self._read_mesh_params(False)
                except ValueError:
                    spec.params = {}
        return spec

    def _mesh_error(self) -> str | None:
        """What is wrong with the mesh the fields give, None when it is valid."""
        spec = self._current()
        if not spec.is_mesh or spec.resolution:
            return None
        try:
            params = self._read_mesh_params(spec.is_cylindrical)
        except ValueError as e:
            return str(e)
        spec.params = params
        if mesh_geometry(spec, None) is None:
            if spec.is_cylindrical:
                return (
                    "the mesh is not valid: each radius, height and angle bound must "
                    "increase with a bin for each, the angle is up to 360 degrees, and "
                    "the angle direction must not be parallel to the axis"
                )
            return (
                "the mesh is not valid: the upper bounds of each axis must increase "
                "from the lower bound, with a bin for each"
            )
        if spec.is_cylindrical and any(t > 2 * math.pi + 1e-9 for t in params["theta_max"]):
            return "the angle is at most 360 degrees"
        return None

    def _refresh(self, *_) -> None:
        mode = self.energy_mode.currentData()
        kind = self.type.currentData()
        rectilinear = kind == MESH
        cylindrical = kind == CYLINDRICAL_MESH
        voxels = rectilinear and self.mesh_mode.currentData() == MESH_VOXELS
        for rows, shown in (
            (self._mode_rows, rectilinear),
            (self._voxel_rows, voxels),
            (self._rect_rows, rectilinear and not voxels),
            (self._cyl_rows, cylindrical),
        ):
            for widget, label in rows:
                widget.setVisible(shown)
                label.setVisible(shown)
        for widget, label in self._group_rows:
            widget.setVisible(mode == ENERGY_GROUPS)
            label.setVisible(mode == ENERGY_GROUPS)
        for widget, label in self._custom_rows:
            widget.setVisible(mode == ENERGY_CUSTOM)
            label.setVisible(mode == ENERGY_CUSTOM)
        if self._describe is None:
            return
        spec = self._current()
        if self._labels:
            self.info.setText(f"One tally for each of {len(self._labels)} items")
        else:
            self.info.setText(self._describe(spec))

    # ----------------------------------------------------------------- result

    def _accept(self) -> None:
        if not self._labels and not self.label.text().strip():
            QMessageBox.warning(self, "Tally", "Give the tally a label.")
            return
        if self.energy_mode.currentData() == ENERGY_CUSTOM:
            try:
                parse_energies(self.custom.text())
            except ValueError as e:
                QMessageBox.warning(self, "Energy bounds", str(e))
                return
        error = self._mesh_error()
        if error:
            QMessageBox.warning(self, "Mesh", error)
            return
        self.accept()

    def spec(self) -> TallySpec:
        """The tally the dialog describes."""
        return self._current()
