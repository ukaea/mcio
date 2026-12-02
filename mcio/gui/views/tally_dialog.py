"""The dialog to add or edit a tally: its type, label, particles, energy bins (a
FISPACT group structure or custom bounds) and, for a mesh, its voxel size."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from ..tallies import (
    ADDABLE_TYPES,
    BOUND_KEYS,
    INTERVAL_KEYS,
    TALLY_TYPES,
    TallySpec,
    group_description,
    group_structures,
)

ENERGY_NONE = "none"
ENERGY_GROUPS = "groups"
ENERGY_CUSTOM = "custom"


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
        labels: list[str] | None = None,
        title: str = "Tally",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(460)
        self._spec = copy.deepcopy(spec)
        self._describe = describe
        self._labels = labels or []
        # a mesh given its own bounds and intervals has no voxel size to edit
        self._explicit_mesh = spec.resolution is None and any(
            k in spec.extra for k in (*BOUND_KEYS, *INTERVAL_KEYS)
        )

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

        self._mesh_rows = [
            (self.resolution, form.labelForField(self.resolution)),
            (self.extension, form.labelForField(self.extension)),
        ]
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
        for widget in (self.label, self.particles, self.custom):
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
        if spec.group_structure is not None:
            self.energy_mode.setCurrentIndex(self.energy_mode.findData(ENERGY_GROUPS))
            self.groups.setCurrentIndex(self.groups.findData(spec.group_structure))
        elif spec.energies:
            self.energy_mode.setCurrentIndex(self.energy_mode.findData(ENERGY_CUSTOM))
            self.custom.setText(", ".join(f"{e:g}" for e in spec.energies))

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
        if spec.is_mesh:
            if not self._explicit_mesh:
                spec.resolution = self.resolution.value()
            spec.extension = self.extension.value()
        else:
            spec.resolution = None
            spec.extension = 0.0
        return spec

    def _refresh(self, *_) -> None:
        mode = self.energy_mode.currentData()
        is_mesh = self.type.currentData() == "fluencemeshtally"
        sized = is_mesh and not self._explicit_mesh
        for widget, label in self._mesh_rows:
            widget.setVisible(sized)
            label.setVisible(sized)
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
        self.accept()

    def spec(self) -> TallySpec:
        """The tally the dialog describes."""
        return self._current()
