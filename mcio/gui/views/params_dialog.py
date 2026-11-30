"""Editor for the decomposition parameters, built from DecompositionParameters."""

from __future__ import annotations

import json
import os

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from mcio.decomposeparams import DecompositionParameters


class ParametersDialog(QDialog):
    """Table of every decomposition parameter, its value (as JSON) and description."""

    def __init__(
        self, params: DecompositionParameters, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Decomposition parameters")
        self.resize(980, 640)
        self.params = params

        layout = QVBoxLayout(self)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter parameters…")
        self.search.textChanged.connect(self._filter)
        layout.addWidget(self.search)

        definitions = params._definitions()
        self.table = QTableWidget(len(definitions), 3)
        self.table.setHorizontalHeaderLabels(["parameter", "value", "description"])
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.Interactive)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setColumnWidth(1, 260)
        self._original: dict[str, str] = {}
        for row, (name, definition) in enumerate(definitions):
            value = json.dumps(getattr(params, name))
            self._original[name] = value
            name_item = QTableWidgetItem(name)
            name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
            desc_item = QTableWidgetItem(str(getattr(params, definition)))
            desc_item.setFlags(desc_item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 0, name_item)
            self.table.setItem(row, 1, QTableWidgetItem(value))
            self.table.setItem(row, 2, desc_item)
        layout.addWidget(self.table, 1)

        buttons = QHBoxLayout()
        load = QPushButton("Load…")
        load.setObjectName("secondary")
        load.clicked.connect(self._load)
        save = QPushButton("Save as…")
        save.setObjectName("secondary")
        save.clicked.connect(self._save_as)
        defaults = QPushButton("Defaults")
        defaults.setObjectName("secondary")
        defaults.clicked.connect(self._defaults)
        cancel = QPushButton("Cancel")
        cancel.setObjectName("secondary")
        cancel.clicked.connect(self.reject)
        ok = QPushButton("Apply")
        ok.clicked.connect(self._apply)
        for b in (load, save, defaults):
            buttons.addWidget(b)
        buttons.addStretch(1)
        buttons.addWidget(cancel)
        buttons.addWidget(ok)
        layout.addLayout(buttons)

    def _filter(self, text: str) -> None:
        text = text.lower()
        for row in range(self.table.rowCount()):
            name = self.table.item(row, 0).text().lower()
            desc = self.table.item(row, 2).text().lower()
            self.table.setRowHidden(
                row, bool(text) and text not in name and text not in desc
            )

    def _show(self, params: DecompositionParameters) -> None:
        for row in range(self.table.rowCount()):
            name = self.table.item(row, 0).text()
            self.table.item(row, 1).setText(json.dumps(getattr(params, name)))

    def _collect(self) -> DecompositionParameters:
        """Parameters with the values in the table; raises ValueError on a bad value."""
        params = DecompositionParameters()
        for row in range(self.table.rowCount()):
            name = self.table.item(row, 0).text()
            text = self.table.item(row, 1).text().strip()
            try:
                value = json.loads(text)
            except ValueError:
                value = text  # a plain string
            try:
                setattr(params, name, value)
            except Exception as e:
                raise ValueError(f"{name}: {e}") from e
        return params

    def _apply(self) -> None:
        try:
            self.params = self._collect()
        except ValueError as e:
            QMessageBox.warning(self, "Invalid parameter", str(e))
            return
        self.accept()

    def _defaults(self) -> None:
        self._show(DecompositionParameters())

    def _load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load parameters", "", "JSON (*.json)"
        )
        if path:
            try:
                self._show(DecompositionParameters.read(path))
            except Exception as e:  # noqa: BLE001 - shown to the user
                QMessageBox.warning(self, "Could not read parameters", str(e))

    def _save_as(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save parameters", "decompose_parameters.json", "JSON (*.json)"
        )
        if path:
            try:
                self._collect().write(os.fspath(path))
            except ValueError as e:
                QMessageBox.warning(self, "Invalid parameter", str(e))
