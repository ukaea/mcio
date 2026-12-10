"""The tallies panel: the tallies of the model with a check box each to show or
hide it in the 3D view, and buttons to add, edit, remove, load and save them."""

from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QIcon, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..tallies import (
    CELL_TYPES,
    MESH,
    PALETTE,
    ResolvedTally,
    TallySpec,
    load_tallies,
    resolve,
    save_tallies,
)
from .tally_dialog import TallyDialog


def _swatch(rgb: tuple[int, int, int]) -> QIcon:
    pixmap = QPixmap(12, 12)
    pixmap.fill(QColor(*rgb))
    return QIcon(pixmap)


class TallyPanel(QWidget):
    """The tallies of the model.

    Signals
    -------
    changed()
        The tallies, their visibility or the model they are matched to changed,
        so the overlays should be drawn again.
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

        title = QLabel("Tallies")
        title.setObjectName("panelTitle")
        layout.addWidget(title)

        self.list = QTreeWidget()
        self.list.setColumnCount(3)
        self.list.setHeaderLabels(["Tally", "Type", "Energy"])
        self.list.setRootIsDecorated(False)
        self.list.setUniformRowHeights(True)
        self.list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.list.header().setStretchLastSection(False)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        layout.addWidget(self.list, 1)

        show_row = QHBoxLayout()
        self.btn_show = QPushButton("Show all")
        self.btn_hide = QPushButton("Hide all")
        show_row.addWidget(self.btn_show)
        show_row.addWidget(self.btn_hide)
        layout.addLayout(show_row)

        edit_row = QHBoxLayout()
        self.btn_add = QPushButton("Add…")
        self.btn_edit = QPushButton("Edit…")
        self.btn_remove = QPushButton("Remove")
        for button in (self.btn_add, self.btn_edit, self.btn_remove):
            edit_row.addWidget(button)
        layout.addLayout(edit_row)

        file_row = QHBoxLayout()
        self.btn_load = QPushButton("Load json…")
        self.btn_save = QPushButton("Save json…")
        file_row.addWidget(self.btn_load)
        file_row.addWidget(self.btn_save)
        layout.addLayout(file_row)

        self.details = QLabel("")
        self.details.setWordWrap(True)
        self.details.setStyleSheet("color: #475569; background: transparent;")
        self.details.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.details.setMinimumHeight(90)
        self.details.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        layout.addWidget(self.details)

        self.specs: list[TallySpec] = []
        self.resolved: list[ResolvedTally] = []
        self._joined: list[str] = []
        self._boxes: np.ndarray | None = None
        self._start_dir = ""
        self._updating = False

        self.list.itemChanged.connect(self._item_changed)
        self.list.itemSelectionChanged.connect(self._show_details)
        self.list.itemDoubleClicked.connect(lambda *_: self.edit_selected())
        self.btn_show.clicked.connect(lambda: self.set_all_visible(True))
        self.btn_hide.clicked.connect(lambda: self.set_all_visible(False))
        self.btn_add.clicked.connect(lambda: self.add_dialog())
        self.btn_edit.clicked.connect(self.edit_selected)
        self.btn_remove.clicked.connect(self.remove_selected)
        self.btn_load.clicked.connect(lambda: self.load_dialog())
        self.btn_save.clicked.connect(self.save_dialog)
        self._update_buttons()

    # ------------------------------------------------------------------ model

    def set_session(self, session) -> None:
        """Match the tallies to the solids of a model (None for no model)."""
        if session is None:
            self._joined, self._boxes = [], None
        else:
            self._joined = ["".join(s.structure or []) for s in session.solids]
            self._boxes = np.array([s.bbox for s in session.solids], dtype=float)
        self._start_dir = "" if session is None else str(session.cache_dir.parent)
        self._rebuild()
        if session is not None:
            for spec, resolved in zip(self.specs, self.resolved):
                self.message.emit(
                    f"tally '{spec.display_name}': {len(resolved.solids)} solids"
                    + (f", {resolved.n_voxels} voxels" if spec.is_mesh else "")
                    + ("" if resolved.solids else " (no solid has this label)")
                )

    def resolve(self, spec: TallySpec) -> ResolvedTally:
        """The tally matched to the open model."""
        return resolve(spec, self._joined, self._boxes)

    def describe(self, spec: TallySpec) -> str:
        """Text about a tally, for the dialog."""
        return self.resolve(spec).describe()

    def bounds_of(self, spec: TallySpec) -> np.ndarray | None:
        return self.resolve(spec).bounds

    # ------------------------------------------------------------------ list

    def _rebuild(self) -> None:
        self._updating = True
        try:
            selected = self._selected_rows()
            self.list.clear()
            self.resolved = [self.resolve(s) for s in self.specs]
            for row, (spec, resolved) in enumerate(zip(self.specs, self.resolved)):
                rgb = PALETTE[row % len(PALETTE)]
                item = QTreeWidgetItem(
                    [
                        spec.display_name,
                        spec.type_name,
                        f"{spec.n_groups} groups" if spec.n_groups else "1 bin",
                    ]
                )
                item.setFlags(
                    Qt.ItemIsEnabled
                    | Qt.ItemIsSelectable
                    | Qt.ItemIsUserCheckable
                )
                item.setCheckState(0, Qt.Checked if spec.visible else Qt.Unchecked)
                item.setIcon(0, _swatch(rgb))
                item.setToolTip(0, resolved.describe())
                if self._joined and not resolved.solids:
                    # nothing to draw for this model
                    item.setForeground(0, QBrush(QColor("#9ca3af")))
                self.list.addTopLevelItem(item)
            for row in selected:
                if row < self.list.topLevelItemCount():
                    self.list.topLevelItem(row).setSelected(True)
            for column in range(3):
                self.list.resizeColumnToContents(column)
        finally:
            self._updating = False
        self._show_details()
        self._update_buttons()
        self.changed.emit()

    def _selected_rows(self) -> list[int]:
        return sorted(self.list.indexOfTopLevelItem(i) for i in self.list.selectedItems())

    def _update_buttons(self) -> None:
        have = bool(self.specs)
        selected = bool(self._selected_rows())
        self.btn_show.setEnabled(have)
        self.btn_hide.setEnabled(have)
        self.btn_edit.setEnabled(selected)
        self.btn_remove.setEnabled(selected)
        self.btn_save.setEnabled(have)

    def _show_details(self) -> None:
        rows = self._selected_rows()
        self._update_buttons()
        if len(rows) == 1 and rows[0] < len(self.resolved):
            self.details.setText(self.resolved[rows[0]].describe())
        elif rows:
            self.details.setText(f"{len(rows)} tallies selected")
        else:
            n = len(self.specs)
            self.details.setText(
                f"{n} tallies" if n else "No tallies. Add one, or load a tally json."
            )

    def _item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._updating or column != 0:
            return
        row = self.list.indexOfTopLevelItem(item)
        if 0 <= row < len(self.specs):
            self.specs[row].visible = item.checkState(0) == Qt.Checked
            self.changed.emit()

    def set_all_visible(self, visible: bool) -> None:
        for spec in self.specs:
            spec.visible = visible
        self._rebuild()

    # --------------------------------------------------------------- editing

    def add(self, specs: list[TallySpec]) -> None:
        """Add tallies and show them."""
        self.specs.extend(specs)
        self._rebuild()
        last = len(self.specs) - 1
        self.list.clearSelection()
        for row in range(len(self.specs) - len(specs), last + 1):
            self.list.topLevelItem(row).setSelected(True)
        for spec in specs:
            resolved = self.resolve(spec)
            self.message.emit(
                f"tally '{spec.display_name}' ({spec.type_name}): "
                f"{len(resolved.solids)} solids"
                + (f", {resolved.n_voxels} voxels" if spec.is_mesh else "")
            )

    def add_dialog(
        self,
        tally_type: str = MESH,
        labels: list[str] | None = None,
    ) -> bool:
        """Ask for a new tally of a type, for each of some labels (the label is
        typed when there are none). Returns whether any were added."""
        labels = labels or []
        spec = TallySpec(
            label=labels[0] if len(labels) == 1 else "",
            tally_type=tally_type,
            resolution=None if tally_type != MESH else 10.0,
        )
        if tally_type == MESH and labels:
            spec.resolution = self._default_resolution(labels[0])
        dialog = TallyDialog(
            spec,
            describe=self.describe,
            bounds_of=self.bounds_of,
            labels=labels if len(labels) > 1 else None,
            title="Add tally",
            parent=self,
        )
        if dialog.exec() != TallyDialog.Accepted:
            return False
        made = dialog.spec()
        if len(labels) > 1:
            specs = [
                replace(
                    made,
                    label=label,
                    particles=list(made.particles),
                    params=copy.deepcopy(made.params),
                    extra=dict(made.extra),
                )
                for label in labels
            ]
        else:
            specs = [made]
        self.add(specs)
        return True

    def _default_resolution(self, label: str) -> float:
        """A voxel size giving about 20 voxels across the largest side of what
        the label matches."""
        spec = TallySpec(label=label, resolution=1.0)
        bounds = self.resolve(spec).bounds
        if bounds is None:
            return 10.0
        longest = max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4])
        if longest <= 0:
            return 10.0
        size = longest / 20
        # a round number
        magnitude = 10 ** np.floor(np.log10(size))
        return float(round(size / magnitude) * magnitude)

    def edit_selected(self) -> None:
        rows = self._selected_rows()
        if len(rows) != 1:
            if rows:
                QMessageBox.information(self, "Tallies", "Select one tally to edit.")
            return
        row = rows[0]
        dialog = TallyDialog(
            self.specs[row],
            describe=self.describe,
            bounds_of=self.bounds_of,
            title="Edit tally",
            parent=self,
        )
        if dialog.exec() != TallyDialog.Accepted:
            return
        self.specs[row] = dialog.spec()
        self._rebuild()

    def remove_selected(self) -> None:
        rows = self._selected_rows()
        if not rows:
            return
        for row in reversed(rows):
            del self.specs[row]
        self._rebuild()

    # ----------------------------------------------------------------- files

    def load_dialog(self, path: str | None = None) -> None:
        """Add the tallies of a tally json (asks for the file if no path)."""
        if not path:
            path, _ = QFileDialog.getOpenFileName(
                self, "Load tallies json", self._start_dir, "Tallies (*.json);;All files (*)"
            )
            if not path:
                return
        self.load_json(path)

    def load_json(self, path: str) -> bool:
        """Add the tallies of a tally json. Returns whether it was read."""
        try:
            specs = load_tallies(path)
        except Exception as e:  # noqa: BLE001 - shown to the user
            QMessageBox.critical(
                self, "Could not load the tallies", f"{path}\n\n{type(e).__name__}: {e}"
            )
            return False
        self.message.emit(f"{len(specs)} tallies from {path}")
        self._start_dir = str(Path(path).parent)
        self.add(specs)
        unmatched = [s.label for s in specs if self._joined and not self.resolve(s).solids]
        if unmatched:
            self.message.emit(
                "no solids match the labels: " + ", ".join(f"'{u}'" for u in unmatched)
            )
        return True

    def save_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save tallies json",
            str(Path(self._start_dir) / "tallies.json"),
            "Tallies (*.json)",
        )
        if not path:
            return
        try:
            skipped = save_tallies(path, self.specs, self.bounds_of)
        except Exception as e:  # noqa: BLE001 - shown to the user
            QMessageBox.critical(
                self, "Could not save the tallies", f"{type(e).__name__}: {e}"
            )
            return
        self.message.emit(f"saved {len(self.specs) - len(skipped)} tallies to {path}")
        if skipped:
            QMessageBox.warning(
                self,
                "Tallies saved",
                "A tally json has one tally for each label, so a second tally with "
                "the same label is left out: " + ", ".join(f"'{s}'" for s in skipped),
            )

    # --------------------------------------------------------------- overlays

    def overlays(self) -> list[dict]:
        """What the 3D view draws: for each shown tally its colour and either
        the mesh (a ``MeshGrid``) or the solids of the cells tallied."""
        out = []
        for row, (spec, resolved) in enumerate(zip(self.specs, self.resolved)):
            # a mesh with its own bounds is drawn without matching a solid
            explicit_mesh = spec.is_mesh and not spec.resolution
            if not spec.visible or not (resolved.solids or explicit_mesh):
                continue
            overlay = {
                "name": spec.display_name,
                "rgb": PALETTE[row % len(PALETTE)],
                "box": None,
                "solids": None,
            }
            if spec.is_mesh and resolved.mesh is not None:
                overlay["box"] = resolved.mesh
            elif spec.tally_type in CELL_TYPES:
                overlay["solids"] = resolved.solids
            else:
                continue
            out.append(overlay)
        return out
