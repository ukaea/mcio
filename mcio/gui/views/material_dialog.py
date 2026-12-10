"""Dialog to choose the material of some solids: one from the materials json, void,
or a copy of one with a different name, density or composition."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..materials import DENSITY_UNITS, FRACTION_TYPES, MaterialAssignments

VOID = "__void__"


class MaterialDialog(QDialog):
    """Choose a material, and change its density or composition if wanted.

    After ``exec()`` returns accepted, ``key`` is the material chosen (None for
    void); when the density, composition or name were changed it is a new copy,
    already added to ``assignments``.
    """

    def __init__(
        self,
        assignments: MaterialAssignments,
        current: str | None,
        n_solids: int,
        parent: QWidget | None = None,
        start: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Material")
        self.resize(520, 560)
        self.assignments = assignments
        self.key: str | None = current
        # "copy" or "new" while a material is being made, otherwise None
        self._creating: str | None = None

        layout = QVBoxLayout(self)
        what = (
            "no solids (a material is only added)"
            if n_solids == 0
            else "the selected solid"
            if n_solids == 1
            else f"{n_solids} selected solids"
        )
        layout.addWidget(QLabel(f"Material of {what}"))

        self.choice = QComboBox()
        self.choice.addItem("Void (no material)", VOID)
        for key, label in assignments.labels():
            self.choice.addItem(label, key)
        form = QFormLayout()
        pick = QHBoxLayout()
        pick.addWidget(self.choice, 1)
        self.copy_button = QPushButton("Copy")
        self.copy_button.setToolTip(
            "Make a new material from the chosen one, with its own name and number"
        )
        self.copy_button.clicked.connect(self.start_copy)
        self.new_button = QPushButton("New…")
        self.new_button.setToolTip("Make a new material from nothing")
        self.new_button.clicked.connect(self.start_new)
        pick.addWidget(self.copy_button)
        pick.addWidget(self.new_button)
        form.addRow("Material", pick)

        self.name = QLineEdit()
        form.addRow("Name", self.name)
        density_row = QHBoxLayout()
        self.density = QDoubleSpinBox()
        self.density.setDecimals(6)
        self.density.setRange(0.0, 1e6)
        self.density.setSingleStep(0.01)
        self.unit = QComboBox()
        self.unit.addItems(DENSITY_UNITS)
        density_row.addWidget(self.density, 1)
        density_row.addWidget(self.unit)
        form.addRow("Density", density_row)
        self.fraction_type = QComboBox()
        self.fraction_type.addItems(FRACTION_TYPES)
        self.fraction_type.setToolTip("ao: atom fractions, wo: weight fractions")
        form.addRow("Fractions", self.fraction_type)
        layout.addLayout(form)

        layout.addWidget(QLabel("Composition (element, isotope or zaid, and fraction)"))
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Component", "Fraction"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        layout.addWidget(self.table, 1)
        rows = QHBoxLayout()
        add = QPushButton("Add component")
        add.clicked.connect(lambda: self._add_row("", 0.0))
        remove = QPushButton("Remove selected")
        remove.clicked.connect(self._remove_rows)
        rows.addWidget(add)
        rows.addWidget(remove)
        rows.addStretch(1)
        layout.addLayout(rows)

        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setStyleSheet("color: #6b7280;")
        layout.addWidget(self.note)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.choice.currentIndexChanged.connect(lambda _: self._show_choice())
        for signal in (
            self.name.textEdited,
            self.density.valueChanged,
            self.unit.currentIndexChanged,
            self.fraction_type.currentIndexChanged,
            self.table.itemChanged,
        ):
            signal.connect(lambda *_: self._update_note())

        index = self.choice.findData(VOID if current is None else current)
        self.choice.setCurrentIndex(max(index, 0))
        self._show_choice()
        if start == "copy":
            self.start_copy()
        elif start == "new":
            self.start_new()

    # ---------------------------------------------------------------- showing

    def _base_key(self) -> str | None:
        key = self.choice.currentData()
        return None if key == VOID else key

    def _show_choice(self) -> None:
        self._creating = None
        self.copy_button.setEnabled(self._base_key() is not None)
        key = self._base_key()
        material = None if key is None else self.assignments.materials[key]
        editable = material is not None
        for widget in (self.name, self.density, self.unit, self.fraction_type):
            widget.setEnabled(editable)
        self.table.setEnabled(editable)
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        if material is not None:
            self.name.setText(material.name or key)
            self.density.setValue(float(material.density))
            self.unit.setCurrentText(material.density_unit)
            self.fraction_type.setCurrentText(material.fraction_type)
            for component, fraction in material.composition.items():
                self._add_row(component, fraction)
        else:
            self.name.clear()
            self.density.setValue(0.0)
        self.table.blockSignals(False)
        self._update_note()

    def start_copy(self) -> None:
        """Start a new material as a copy of the chosen one: it is made when the
        dialog is accepted, even if nothing is changed."""
        if self._base_key() is None:
            return
        self._creating = "copy"
        self.name.setText(f"{self.name.text().strip() or 'material'} copy")
        self.name.setFocus()
        self.name.selectAll()
        self._update_note()

    def start_new(self) -> None:
        """Start a new material with an empty composition (it is made when the
        dialog is accepted)."""
        self._creating = "new"
        for widget in (self.name, self.density, self.unit, self.fraction_type):
            widget.setEnabled(True)
        self.table.setEnabled(True)
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        self.table.blockSignals(False)
        self.name.setText("new material")
        self.density.setValue(1.0)
        self.unit.setCurrentText(DENSITY_UNITS[0])
        self.fraction_type.setCurrentText(FRACTION_TYPES[0])
        self._add_row("", 0.0)
        self.name.setFocus()
        self.name.selectAll()
        self._update_note()

    def _add_row(self, component: str, fraction: float) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QTableWidgetItem(str(component)))
        self.table.setItem(row, 1, QTableWidgetItem(f"{float(fraction):g}"))

    def _remove_rows(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for row in rows:
            self.table.removeRow(row)
        self._update_note()

    # --------------------------------------------------------------- changes

    def _composition(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for row in range(self.table.rowCount()):
            name_item, fraction_item = self.table.item(row, 0), self.table.item(row, 1)
            name = (name_item.text() if name_item else "").strip()
            if not name:
                continue
            text = (fraction_item.text() if fraction_item else "").strip()
            try:
                out[name] = float(text)
            except ValueError as e:
                raise ValueError(
                    f"the fraction of {name} is not a number: {text!r}"
                ) from e
        return out

    def _changed(self) -> bool:
        if self._creating is not None:
            return True
        key = self._base_key()
        if key is None:
            return False
        material = self.assignments.materials[key]
        try:
            composition = self._composition()
        except ValueError:
            return True
        return (
            self.name.text().strip() != (material.name or key)
            or abs(self.density.value() - float(material.density)) > 1e-12
            or self.unit.currentText() != material.density_unit
            or self.fraction_type.currentText() != material.fraction_type
            or composition != {k: float(v) for k, v in material.composition.items()}
        )

    def _update_note(self) -> None:
        if self._creating == "new":
            self.note.setText(
                "A new material is made, with the next free material number, "
                "and given to the solids."
            )
        elif self._creating == "copy":
            self.note.setText(
                "A copy of this material is made, with the next free material "
                "number, and given to the solids. The original is left as it is."
            )
        elif self._base_key() is None:
            self.note.setText("The cells of the solids will be void.")
        elif self._changed():
            self.note.setText(
                "Changed: a copy of this material is made with the changes and a "
                "new material number; the original is left as it is for the "
                "other solids."
            )
        else:
            self.note.setText("")

    def _accept(self) -> None:
        key = self._base_key()
        if self._creating != "new" and (key is None or not self._changed()):
            self.key = key
            self.accept()
            return
        try:
            composition = self._composition()
            if not composition:
                raise ValueError("the composition is empty")
            name = self.name.text().strip() or "material"
            self.key = self.assignments.add_copy(
                None if self._creating == "new" else key,
                name,
                self.density.value(),
                self.unit.currentText(),
                composition,
                self.fraction_type.currentText(),
            )
        except Exception as e:  # noqa: BLE001 - shown to the user
            QMessageBox.warning(self, "Material not valid", f"{type(e).__name__}: {e}")
            return
        self.accept()
