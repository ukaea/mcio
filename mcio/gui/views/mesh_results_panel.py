"""The mesh results panel: mesh tally results read from MCNP meshtal files and
OpenMC statepoints, with a check box each to show or hide it on the 2D CAD and CSG
views, and the energy bin, colours, limits and opacity of the one selected."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSlider,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..meshreaders import load_mesh_results
from .mesh_result_slice import COLORMAPS, ResultLayer

QUANTITY_VALUE = "value"
QUANTITY_ERROR = "error"
OPACITY_STEPS = 100


def parse_limit(text: str) -> float | None:
    """A colour limit from text, None for blank (the range of the result).

    Raises
    ------
    ValueError
        If the text is not a number.
    """
    text = text.strip()
    return float(text) if text else None


class MeshResultsPanel(QWidget):
    """The mesh results loaded from files.

    Signals
    -------
    changed()
        A result was added or removed, or its visibility or colours changed, so
        the slices should be drawn again.
    message(str)
        Something for the log.
    """

    changed = Signal()
    message = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        title = QLabel("Mesh results")
        title.setObjectName("panelTitle")
        layout.addWidget(title)

        self.list = QTreeWidget()
        self.list.setColumnCount(2)
        self.list.setHeaderLabels(["Result", "Mesh"])
        self.list.setRootIsDecorated(False)
        self.list.setUniformRowHeights(True)
        self.list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.list.header().setStretchLastSection(False)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        layout.addWidget(self.list, 1)

        file_row = QHBoxLayout()
        self.btn_load = QPushButton("Load…")
        self.btn_load.setToolTip(
            "Read the mesh tallies of an MCNP meshtal file or an OpenMC statepoint "
            "(.h5) and draw them under the 2D slices"
        )
        self.btn_remove = QPushButton("Remove")
        self.btn_show = QPushButton("Show all")
        self.btn_hide = QPushButton("Hide all")
        for button in (self.btn_load, self.btn_remove, self.btn_show, self.btn_hide):
            file_row.addWidget(button)
        layout.addLayout(file_row)

        form = QFormLayout()
        self.energy = QComboBox()
        form.addRow("Energy", self.energy)
        self.quantity = QComboBox()
        self.quantity.addItem("Value", QUANTITY_VALUE)
        self.quantity.addItem("Relative error", QUANTITY_ERROR)
        form.addRow("Show", self.quantity)
        self.colormap = QComboBox()
        for name in COLORMAPS:
            self.colormap.addItem(name)
        form.addRow("Colours", self.colormap)
        self.log = QCheckBox("Log scale")
        form.addRow("", self.log)
        limits = QHBoxLayout()
        self.vmin = QLineEdit()
        self.vmax = QLineEdit()
        for edit, hint in ((self.vmin, "lowest"), (self.vmax, "highest")):
            edit.setPlaceholderText(f"{hint} (auto)")
            limits.addWidget(edit)
        form.addRow("Limits", limits)
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(0, OPACITY_STEPS)
        form.addRow("Opacity", self.opacity)
        layout.addLayout(form)

        self.bar = QLabel()
        self.bar.setFixedHeight(14)
        self.bar.setScaledContents(True)
        layout.addWidget(self.bar)
        self.range_text = QLabel("")
        self.range_text.setStyleSheet("color: #475569; background: transparent;")
        layout.addWidget(self.range_text)

        self.details = QLabel("")
        self.details.setWordWrap(True)
        self.details.setStyleSheet("color: #475569; background: transparent;")
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.details.setMinimumHeight(110)
        self.details.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        layout.addWidget(self.details)

        self.layers: list[ResultLayer] = []
        self._start_dir = ""
        self._updating = False

        self.list.itemChanged.connect(self._item_changed)
        self.list.itemSelectionChanged.connect(self._show_selected)
        self.btn_load.clicked.connect(lambda: self.load_dialog())
        self.btn_remove.clicked.connect(self.remove_selected)
        self.btn_show.clicked.connect(lambda: self.set_all_visible(True))
        self.btn_hide.clicked.connect(lambda: self.set_all_visible(False))
        self.energy.currentIndexChanged.connect(self._controls_changed)
        self.quantity.currentIndexChanged.connect(self._quantity_changed)
        self.colormap.currentIndexChanged.connect(self._controls_changed)
        self.log.toggled.connect(self._controls_changed)
        self.vmin.editingFinished.connect(self._controls_changed)
        self.vmax.editingFinished.connect(self._controls_changed)
        self.opacity.valueChanged.connect(self._controls_changed)
        self._show_selected()

    # ----------------------------------------------------------------- files

    def set_start_dir(self, folder: str) -> None:
        """Where the file dialog starts, until a file is loaded."""
        self._start_dir = folder

    def load_dialog(self, path: str | None = None) -> bool:
        """Add the mesh results of a file (asks for the file if no path)."""
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Load mesh results (MCNP meshtal or OpenMC statepoint)",
                self._start_dir,
                "Mesh results (meshtal* *.h5 *.msht *.m);;All files (*)",
            )
            if not path:
                return False
        return self.load(path)

    def load(self, path: str) -> bool:
        """Add the mesh results of a file. Returns whether any were read."""
        try:
            results, skipped = load_mesh_results(path)
        except Exception as e:  # noqa: BLE001 - shown to the user
            QMessageBox.critical(
                self,
                "Could not read the mesh results",
                f"{path}\n\n{type(e).__name__}: {e}",
            )
            return False
        self._start_dir = str(Path(path).parent)
        for text in skipped:
            self.message.emit(f"mesh results: {text}")
        if not results:
            QMessageBox.information(
                self,
                "Mesh results",
                "No mesh tallies could be read from the file.\n\n" + "\n".join(skipped),
            )
            return False
        self.layers.extend(ResultLayer(result) for result in results)
        self._rebuild(select=len(self.layers) - len(results))
        self.message.emit(f"{len(results)} mesh results from {path}")
        self.changed.emit()
        return True

    def remove_selected(self) -> None:
        row = self._row()
        if row is None:
            return
        del self.layers[row]
        self._rebuild()
        self.changed.emit()

    def set_all_visible(self, visible: bool) -> None:
        for layer in self.layers:
            layer.visible = visible
        self._rebuild(select=self._row())
        self.changed.emit()

    # ------------------------------------------------------------------ list

    def _row(self) -> int | None:
        rows = [self.list.indexOfTopLevelItem(i) for i in self.list.selectedItems()]
        return rows[0] if rows else None

    def _rebuild(self, select: int | None = None) -> None:
        self._updating = True
        try:
            self.list.clear()
            for layer in self.layers:
                item = QTreeWidgetItem(
                    [layer.name, layer.result.grid.describe().split(";")[0]]
                )
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(0, Qt.Checked if layer.visible else Qt.Unchecked)
                item.setToolTip(0, layer.result.describe())
                self.list.addTopLevelItem(item)
            for column in range(2):
                self.list.resizeColumnToContents(column)
            if select is not None and 0 <= select < len(self.layers):
                self.list.topLevelItem(select).setSelected(True)
        finally:
            self._updating = False
        self._show_selected()

    def _item_changed(self, item: QTreeWidgetItem, _column: int) -> None:
        if self._updating:
            return
        row = self.list.indexOfTopLevelItem(item)
        if 0 <= row < len(self.layers):
            self.layers[row].visible = item.checkState(0) == Qt.Checked
            self.changed.emit()

    # -------------------------------------------------------------- controls

    def _show_selected(self) -> None:
        """Show the settings of the selected result in the controls."""
        row = self._row()
        layer = self.layers[row] if row is not None else None
        controls = (
            self.energy,
            self.quantity,
            self.colormap,
            self.log,
            self.vmin,
            self.vmax,
            self.opacity,
        )
        for widget in controls:
            widget.setEnabled(layer is not None)
        self.btn_remove.setEnabled(layer is not None)
        self.btn_show.setEnabled(bool(self.layers))
        self.btn_hide.setEnabled(bool(self.layers))
        if layer is None:
            self.details.setText(
                "Load an MCNP meshtal file or an OpenMC statepoint (.h5) to draw its "
                "mesh tallies under the 2D CAD and CSG slices."
                if not self.layers
                else "Select a result to change how it is drawn."
            )
            self.bar.clear()
            self.range_text.setText("")
            return
        self._updating = True
        try:
            self.energy.clear()
            for i, text in enumerate(layer.result.energy_labels()):
                self.energy.addItem(text, None if i == 0 else i - 1)
            self.energy.setCurrentIndex(0 if layer.energy is None else layer.energy + 1)
            self.quantity.setCurrentIndex(self.quantity.findData(layer.quantity))
            self.colormap.setCurrentIndex(
                max(self.colormap.findText(layer.colormap), 0)
            )
            self.log.setChecked(layer.log)
            self.vmin.setText("" if layer.vmin is None else f"{layer.vmin:g}")
            self.vmax.setText("" if layer.vmax is None else f"{layer.vmax:g}")
            self.opacity.setValue(round(layer.opacity * OPACITY_STEPS))
        finally:
            self._updating = False
        self.details.setText(layer.result.describe())
        self._show_range(layer)

    def _quantity_changed(self, *_) -> None:
        """Errors are drawn on a linear scale and values on a log one."""
        if self._updating:
            return
        row = self._row()
        if row is not None:
            self._updating = True
            self.log.setChecked(self.quantity.currentData() == QUANTITY_VALUE)
            self._updating = False
            # limits for one quantity do not suit the other
            self.vmin.clear()
            self.vmax.clear()
        self._controls_changed()

    def _controls_changed(self, *_) -> None:
        if self._updating:
            return
        row = self._row()
        if row is None:
            return
        layer = self.layers[row]
        try:
            layer.vmin = parse_limit(self.vmin.text())
            layer.vmax = parse_limit(self.vmax.text())
        except ValueError:
            QMessageBox.warning(
                self, "Limits", "The limits must be numbers (or blank)."
            )
            self.vmin.setText("" if layer.vmin is None else f"{layer.vmin:g}")
            self.vmax.setText("" if layer.vmax is None else f"{layer.vmax:g}")
            return
        layer.energy = self.energy.currentData()
        layer.quantity = self.quantity.currentData()
        layer.colormap = self.colormap.currentText()
        layer.log = self.log.isChecked()
        layer.opacity = self.opacity.value() / OPACITY_STEPS
        self._show_range(layer)
        self.changed.emit()

    def _show_range(self, layer: ResultLayer) -> None:
        """The colour bar and the values at its ends."""
        low, high = layer.limits()
        colours = pg.colormap.get(layer.colormap).map(
            np.linspace(0, 1, 256), mode="byte"
        )
        image = np.ascontiguousarray(np.tile(colours[None, :, :3], (1, 1, 1))).astype(
            np.uint8
        )
        qimage = QImage(image.data, 256, 1, 256 * 3, QImage.Format_RGB888)
        self.bar.setPixmap(QPixmap.fromImage(qimage.copy()))
        units = (
            layer.result.units if layer.quantity == QUANTITY_VALUE else "relative error"
        )
        scale = "log" if layer.log else "linear"
        self.range_text.setText(f"{low:.3g} to {high:.3g} ({scale}) {units}".strip())
