"""The MCIO GUI main window: ribbon, structure tree, 3D CAD view and 2D CSG view."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .ribbon import Ribbon
from .session import (
    STATUS_FAILED,
    STATUS_MISMATCH,
    STATUS_RETRIED,
    Session,
    as_path_list,
    cache_dir_for,
    cache_is_valid,
)
from .style import STATUS_COLOURS, STYLE_SHEET, glyph_icon
from .tallies import ADDABLE_TYPES, TALLY_TYPES
from .views.cad_panel import MODE_2D, MODE_3D, CadPanel
from .views.cell_card import CellCardView
from .views.csg_view import CsgView
from .views.inspector import Inspector
from .views.jobs import WorkerJob
from .views.material_dialog import MaterialDialog
from .views.mesh_result_slice import MeshResultSlice
from .views.mesh_results_panel import MeshResultsPanel
from .views.params_dialog import ParametersDialog
from .views.progress_dialog import ProgressDialog, format_seconds
from .views.tally_panel import TallyPanel
from .views.tree_view import StructureTree

SLIDER_STEPS = 1000
CLIP_STEPS = 1000
ICON_PATH = Path(__file__).resolve().parent / "resources" / "mcio.ico"


def _panel(widget: QWidget) -> QFrame:
    frame = QFrame()
    frame.setObjectName("panel")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(widget)
    return frame


class MainWindow(QMainWindow):
    """The main window of the MCIO GUI."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"MCIO GUI {__version__}")
        self.resize(1680, 980)
        self.settings = QSettings("mcio", "mcio_gui")

        self.session: Session | None = None
        # materials json given on the command line, applied once the model opens
        self.pending_materials: str | None = None
        self.job: WorkerJob | None = None
        self.selected: list[int] = []
        self.visible: list[int] | None = None
        self.colour_mode = "step"

        # panels
        self.tree = StructureTree()
        self.cad_panel = CadPanel()
        self.cad = self.cad_panel.view_3d
        self.cad2d = self.cad_panel.view_2d
        self.csg = CsgView()
        self._syncing_range = False
        # the 2D CAD view only leads once it has been given the CSG view's range
        self._cad2d_synced = False
        self.cell_card = CellCardView()
        self.tally_panel = TallyPanel()
        self.results_panel = MeshResultsPanel()
        # mesh results drawn under the tally lines of both 2D views
        for view in (self.csg, self.cad2d):
            view.mesh_results = MeshResultSlice(view.plot)
        # the left panel switches between the structure tree, the tallies and
        # the mesh results
        self.left_tabs = QTabWidget()
        self.left_tabs.setObjectName("bottomTabs")
        self.left_tabs.addTab(self.tree, "Structure")
        self.left_tabs.addTab(self.tally_panel, "Tallies")
        self.left_tabs.addTab(self.results_panel, "Mesh results")
        left = QSplitter(Qt.Vertical)
        left.addWidget(_panel(self.left_tabs))
        left.addWidget(_panel(self.cell_card))
        left.setSizes([520, 200])
        left.setChildrenCollapsible(False)
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(_panel(self.cad_panel))
        splitter.addWidget(_panel(self.csg))
        splitter.setSizes([320, 680, 680])
        splitter.setChildrenCollapsible(False)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(20000)
        self.inspector = Inspector()
        self.bottom = QTabWidget()
        self.bottom.setObjectName("bottomTabs")
        self.bottom.addTab(self.inspector, "Inspector")
        self.bottom.addTab(self.log, "Log")

        vertical = QSplitter(Qt.Vertical)
        vertical.addWidget(splitter)
        vertical.addWidget(self.bottom)
        vertical.setSizes([720, 220])
        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(vertical)
        self.setCentralWidget(central)

        # status bar
        self.status_text = QLabel("Open a STEP file to start")
        self.summary_text = QLabel("")
        self.progress = QProgressBar()
        self.progress.setFixedWidth(260)
        self.progress.hide()
        self.statusBar().addWidget(self.status_text, 1)
        self.statusBar().addPermanentWidget(self.summary_text)
        self.statusBar().addPermanentWidget(self.progress)

        self._build_actions()
        self._build_ribbon()
        self._connect()
        self._set_enabled(False)

        self._job_started = 0.0
        # the progress window of a decomposition, while it runs or shows the time
        self.job_dialog: ProgressDialog | None = None
        self._progress_lines: list[str] = []
        self._elapsed = QTimer(self)
        self._elapsed.setInterval(1000)
        self._elapsed.timeout.connect(self._tick)

    # ------------------------------------------------------------------ setup

    def _build_actions(self) -> None:
        self.act_isolate = QAction("Isolate", self, triggered=self.isolate_selection)
        self.act_hide = QAction("Hide", self, triggered=self.hide_selection)
        self.act_show_all = QAction("Show all", self, triggered=self.show_all)
        self.act_decompose_sel = QAction(
            "Decompose", self, triggered=self.decompose_selected
        )
        self.act_export = QAction(
            "Export to STEP…", self, triggered=self.export_selected_step
        )
        self.act_fit_sel = QAction(
            "Fit slice to selection", self, triggered=self.fit_slice_to_selection
        )
        self.act_clear = QAction(
            "Clear results", self, triggered=self.clear_selected_results
        )
        self.act_show_in_tree = QAction(
            "Show in structure tree", self, triggered=self.show_in_tree
        )
        self.material_menu = QMenu("Material", self)
        self.material_menu.aboutToShow.connect(self._fill_material_menu)
        self.tally_menu = QMenu("Add tally", self)
        for tally_type in ADDABLE_TYPES:
            self.tally_menu.addAction(
                f"{TALLY_TYPES[tally_type]}…",
                lambda t=tally_type: self.add_tally_for_selection(t),
            )
        self._context_actions = [
            self.act_isolate,
            self.act_hide,
            self.act_show_all,
            None,
            self.act_decompose_sel,
            self.act_clear,
            None,
            self.material_menu,
            self.tally_menu,
            None,
            self.act_fit_sel,
            self.act_export,
        ]
        self.tree.set_context_actions(self._context_actions)
        open_action = QAction(self, triggered=self.open_dialog)
        open_action.setShortcut(QKeySequence.Open)
        self.addAction(open_action)

    def _build_ribbon(self) -> None:
        ribbon = Ribbon()
        self.ribbon = ribbon
        self._session_widgets: list[QWidget] = []

        def track(widget: QWidget) -> QWidget:
            self._session_widgets.append(widget)
            return widget

        # Home
        page = ribbon.add_page("Home")
        g = page.add_group("File")
        g.add_button(
            "Open",
            glyph_icon("⤒"),
            self.open_dialog,
            "Open one or more STEP files as one model (Ctrl+O)",
        )
        track(
            g.add_button(
                "Reload",
                glyph_icon("⟳", "#0f766e"),
                self.reload_step,
                "Read the STEP file again, rebuilding the cache",
            )
        )
        g = page.add_group("Materials")
        track(
            g.add_button(
                "Load\nmaterials",
                glyph_icon("⚗", "#b45309"),
                lambda: self.load_materials(),
                "Assign materials from a json file, by solid colour or _mN_ label, "
                "as mcio decompose -m does",
            )
        )
        track(
            g.add_button(
                "Set\nmaterial",
                glyph_icon("◧", "#b45309"),
                self.edit_material,
                "Choose the material of the selected solids, or change its "
                "density or composition (right click a solid for the same)",
            )
        )
        track(
            g.add_button(
                "Copy\nmaterial",
                glyph_icon("⧉", "#b45309"),
                lambda: self.edit_material("copy"),
                "Make a new material as a copy of the chosen one, with its own "
                "name, number, density and composition",
            )
        )
        track(
            g.add_button(
                "New\nmaterial",
                glyph_icon("+", "#b45309"),
                lambda: self.edit_material("new"),
                "Make a new material from nothing: name, density and composition",
            )
        )
        g = page.add_group("Tallies")
        g.add_button(
            "Load\ntallies",
            glyph_icon("Σ", "#0082ca"),
            lambda: self.load_tallies(),
            "Load a tally json, as mcio decompose -t reads, and show the tallies "
            "over the model",
        )
        track(
            g.add_button(
                "Add\ntally",
                glyph_icon("+", "#0082ca"),
                self.add_tally_for_selection,
                "Add a tally for the selected solids or assemblies (right click "
                "a solid or assembly for the same). The Tallies tab lists them",
            )
        )
        g.add_button(
            "Load mesh\nresults",
            glyph_icon("▦", "#0082ca"),
            lambda: self.load_mesh_results(),
            "Load the mesh tallies of an MCNP meshtal file or an OpenMC "
            "statepoint (.h5) and draw them under the 2D CAD and CSG slices",
        )
        g = page.add_group("Export")
        track(
            g.add_button(
                "CSG to\nMCNP",
                glyph_icon("M", "#7c3aed"),
                self.export_mcnp,
                "Write the decomposed cells to an MCNP file, with the void "
                "cells and graveyard if the void is up to date",
            )
        )
        track(
            g.add_button(
                "CSG to\nOpenMC",
                glyph_icon("O", "#0f766e"),
                self.export_openmc,
                "Write the decomposed cells as an OpenMC model (xml files in a "
                "folder), with the void cells and graveyard if the void is up "
                "to date",
            )
        )
        track(
            g.add_button(
                "Solids to\nSTEP",
                glyph_icon("⤓", "#7c3aed"),
                self.export_selected_step,
                "Write the selected solids to a STEP file",
            )
        )

        # View
        page = ribbon.add_page("View")
        g = page.add_group("Visibility")
        track(
            g.add_button(
                "Isolate",
                glyph_icon("◎"),
                self.isolate_selection,
                "Show only the selected solids",
            )
        )
        track(
            g.add_button(
                "Hide",
                glyph_icon("◌", "#64748b"),
                self.hide_selection,
                "Hide the selected solids",
            )
        )
        track(
            g.add_button(
                "Show all",
                glyph_icon("◉", "#0f766e"),
                self.show_all,
                "Show every solid",
            )
        )
        g = page.add_group("Camera")
        track(g.add_button("Fit", glyph_icon("⛶"), self.fit_all, "Fit both views"))
        for axis, glyph in ((0, "X"), (1, "Y"), (2, "Z")):
            track(
                g.add_button(
                    f"View {glyph}",
                    glyph_icon(glyph, "#475569"),
                    lambda a=axis: self.cad.view_axis(a),
                    f"Look along {glyph}",
                )
            )
        g = page.add_group("CAD view")
        self.btn_3d = track(
            g.add_button(
                "3D",
                glyph_icon("◆", "#2563eb"),
                lambda: self.cad_panel.set_mode(MODE_3D),
                "Show the CAD in 3D",
                True,
                True,
            )
        )
        self.btn_2d = track(
            g.add_button(
                "2D\nslice",
                glyph_icon("▤", "#2563eb"),
                lambda: self.cad_panel.set_mode(MODE_2D),
                "Show the CAD on the slice plane, next to the CSG slice, with "
                "the two views moving together",
                True,
                False,
            )
        )
        g = page.add_group("Appearance")
        self.colour_combo = QComboBox()
        self.colour_combo.addItems(["STEP colour", "Status", "Material"])
        self.colour_combo.currentIndexChanged.connect(self._colour_mode_changed)
        track(g.add_small(self.colour_combo, "Colour"))
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setRange(10, 100)
        self.opacity.setValue(100)
        self.opacity.setFixedWidth(120)
        self.opacity.sliderReleased.connect(
            lambda: self.cad.set_opacity(self.opacity.value() / 100)
        )
        track(g.add_small(self.opacity, "Opacity"))
        self.show_plane = QCheckBox("Show slice plane")
        self.show_plane.setChecked(True)
        self.show_plane.toggled.connect(lambda _: self._update_section())
        track(g.add_small(self.show_plane))
        g = page.add_group("Clip 3D")
        self.clip_on = QCheckBox("Clip plane")
        self.clip_on.setToolTip(
            "Cut the 3D model and the tally meshes with a plane, to see a cross "
            "section"
        )
        self.clip_axis = QComboBox()
        self.clip_axis.addItems(["X", "Y", "Z"])
        self.clip_axis.setCurrentIndex(2)
        self.clip_pos = QSlider(Qt.Horizontal)
        self.clip_pos.setRange(0, CLIP_STEPS)
        self.clip_pos.setValue(CLIP_STEPS // 2)
        self.clip_pos.setFixedWidth(120)
        self.clip_offset = QDoubleSpinBox()
        self.clip_offset.setDecimals(3)
        self.clip_offset.setRange(-1e9, 1e9)
        self.clip_offset.setSuffix(" cm")
        self.clip_offset.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.clip_flip = QCheckBox("Keep the other side")
        for widget, label in (
            (self.clip_on, None),
            (self.clip_axis, "Axis"),
            (self.clip_pos, "Position"),
            (self.clip_offset, "At"),
            (self.clip_flip, None),
        ):
            track(g.add_small(widget, label))
        self.clip_on.toggled.connect(lambda _: self._clip_toggled())
        self.clip_axis.currentIndexChanged.connect(lambda _: self._clip_axis_changed())
        self.clip_pos.valueChanged.connect(self._clip_slider_moved)
        self.clip_offset.editingFinished.connect(self._clip_offset_typed)
        self.clip_flip.toggled.connect(lambda _: self._update_clip())

        # Decompose
        page = ribbon.add_page("Decompose")
        g = page.add_group("Run")
        track(
            g.add_button(
                "All",
                glyph_icon("▶", "#16a34a"),
                self.decompose_all,
                "Decompose every solid",
            )
        )
        track(
            g.add_button(
                "All with\nvoid",
                glyph_icon("▦", "#16a34a"),
                self.decompose_all_with_void,
                "Decompose every solid, then generate the void around them",
            )
        )
        track(
            g.add_button(
                "Selected",
                glyph_icon("▷", "#16a34a"),
                self.decompose_selected,
                "Decompose the selected solids",
            )
        )
        track(
            g.add_button(
                "Failed",
                glyph_icon("↻", "#ea580c"),
                self.decompose_failed,
                "Decompose again the solids which failed",
            )
        )
        self.stop_button = g.add_button(
            "Stop", glyph_icon("■", "#dc2626"), self.stop_job, "Stop the running job"
        )
        self.stop_button.setEnabled(False)
        g = page.add_group("Settings")
        self.cores = QSpinBox()
        self.cores.setRange(1, max(os.cpu_count() or 1, 1))
        self.cores.setValue(
            int(self.settings.value("cores", max((os.cpu_count() or 2) - 1, 1)))
        )
        self.cores.valueChanged.connect(lambda v: self.settings.setValue("cores", v))
        self.cores.setButtonSymbols(QSpinBox.PlusMinus)
        track(g.add_small(self.cores, "Cores"))
        track(
            g.add_button(
                "Parameters",
                glyph_icon("⚙", "#475569"),
                self.edit_parameters,
                "Edit the decomposition parameters",
            )
        )
        g = page.add_group("Results")
        track(
            g.add_button(
                "Clear\nselected",
                glyph_icon("✕", "#64748b"),
                self.clear_selected_results,
                "Forget the results of the selected solids",
            )
        )
        track(
            g.add_button(
                "Clear all",
                glyph_icon("✖", "#64748b"),
                self.clear_all_results,
                "Forget all the decomposition results",
            )
        )

        # CSG
        page = ribbon.add_page("CSG")
        g = page.add_group("Slice plane")
        self.axis_combo = QComboBox()
        self.axis_combo.addItems(["YZ  (x normal)", "XZ  (y normal)", "XY  (z normal)"])
        self.axis_combo.setCurrentIndex(2)
        self.axis_combo.currentIndexChanged.connect(self._axis_changed)
        track(g.add_small(self.axis_combo, "Plane"))
        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setDecimals(4)
        self.offset_spin.setRange(-1e9, 1e9)
        self.offset_spin.setKeyboardTracking(False)
        self.offset_spin.setFixedWidth(130)
        self.offset_spin.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.offset_spin.valueChanged.connect(self._offset_spin_changed)
        track(g.add_small(self.offset_spin, "Offset"))
        self.offset_slider = QSlider(Qt.Horizontal)
        self.offset_slider.setRange(0, SLIDER_STEPS)
        self.offset_slider.setFixedWidth(200)
        self.offset_slider.sliderReleased.connect(self._offset_slider_changed)
        self.offset_slider.valueChanged.connect(self._offset_slider_moving)
        track(g.add_small(self.offset_slider))
        track(
            g.add_button(
                "Fit slice",
                glyph_icon("⛶"),
                lambda: self.csg.fit(),
                "Fit the slice to the model",
            )
        )
        track(
            g.add_button(
                "To\nselection",
                glyph_icon("⌖"),
                self.fit_slice_to_selection,
                "Move the slice to the centre of the selection and fit to it",
            )
        )

        g = page.add_group("Checks")
        self.chk_overlap = track(
            g.add_button(
                "Overlaps",
                glyph_icon("!", "#dc2626"),
                self._options_changed,
                "Show overlaps in red",
                True,
                True,
            )
        )
        self.chk_leak = track(
            g.add_button(
                "Leak\ncheck",
                glyph_icon("⚠", "#c026d3"),
                self._options_changed,
                "Test every visible split solid over the whole slice, showing CSG "
                "outside the CAD bounding box in magenta (slow: isolate first)",
                True,
                False,
            )
        )
        track(
            g.add_button(
                "Next\nerror",
                glyph_icon("→", "#dc2626"),
                self.next_error,
                "Centre the slice on the next overlap or leak",
            )
        )

        g = page.add_group("Void")
        track(
            g.add_button(
                "Generate\nvoid",
                glyph_icon("▦", "#475569"),
                self.generate_void,
                "Generate MCIO's void cells around the decomposed solids",
            )
        )
        self.chk_void = track(
            g.add_button(
                "Show\nvoid",
                glyph_icon("░", "#64748b"),
                self._options_changed,
                "Draw the void cells (grey) and the graveyard (dark grey). With "
                "every solid shown, points in no cell are gaps, in cyan",
                True,
                False,
            )
        )

        g = page.add_group("Overlay")
        self.lines_combo = QComboBox()
        self.lines_combo.addItems(["CSG cells", "CAD outline", "CSG and CAD", "None"])
        self.lines_combo.setToolTip(
            "Lines over the CSG slice: the boundaries of the CSG cells, the CAD "
            "outline (amber when both are shown), both, or none"
        )
        self.lines_combo.setCurrentIndex(int(self.settings.value("lines", 0)))
        self.lines_combo.currentIndexChanged.connect(
            lambda i: (self.settings.setValue("lines", i), self._options_changed())
        )
        track(g.add_small(self.lines_combo, "Lines"))
        self.chk_cells = track(
            g.add_button(
                "Cell\nnumbers",
                glyph_icon("#", "#0f766e"),
                self._options_changed,
                "Show cell numbers",
                True,
                False,
            )
        )
        self.chk_surfaces = track(
            g.add_button(
                "Surface\nnumbers",
                glyph_icon("S", "#1d4ed8"),
                self._options_changed,
                "Show surface numbers",
                True,
                False,
            )
        )
        g = page.add_group("Resolution")
        self.quality = QComboBox()
        self.quality.addItems(["Draft", "Normal", "Fine"])
        self.quality.setCurrentIndex(1)
        self.quality.currentIndexChanged.connect(lambda _: self._options_changed())
        track(g.add_small(self.quality, "Quality"))

        # Analysis
        page = ribbon.add_page("Analysis")
        g = page.add_group("Select")
        track(
            g.add_button(
                "Failed",
                glyph_icon("✖", "#dc2626"),
                lambda: self.select_status([STATUS_FAILED]),
                "Select the solids which failed",
            )
        )
        track(
            g.add_button(
                "Retried",
                glyph_icon("↻", "#ca8a04"),
                lambda: self.select_status([STATUS_RETRIED]),
                "Select the solids which needed more than one attempt",
            )
        )
        track(
            g.add_button(
                "Volume\nmismatch",
                glyph_icon("≠", "#ea580c"),
                lambda: self.select_status([STATUS_MISMATCH]),
                "Select the solids whose decomposed volume differs from the CAD",
            )
        )
        g = page.add_group("Summary")
        self.analysis_label = QLabel("")
        self.analysis_label.setStyleSheet("background: transparent;")
        g.add_small(self.analysis_label)

        self.setMenuWidget(ribbon)

    def _connect(self) -> None:
        self.tree.selection_changed.connect(self.on_selection)
        self.tree.visibility_changed.connect(self._apply_visible)
        self.tally_panel.changed.connect(self._tallies_changed)
        self.tally_panel.message.connect(self._log)
        self.results_panel.changed.connect(self._update_slice_tallies)
        self.results_panel.message.connect(self._log)
        self.cad.solid_picked.connect(lambda i: self.tree.select_solids([i]))
        self.csg.solid_clicked.connect(self._on_csg_click)
        self.csg.status.connect(self.status_text.setText)
        self.cad2d.solid_picked.connect(lambda i: self.tree.select_solids([i]))
        self.csg.selection_requested.connect(self._select_request)
        self.cad2d.selection_requested.connect(self._select_request)
        self.cad.context_requested.connect(self._view_menu)
        self.cad2d.context_requested.connect(self._view_menu)
        self.csg.context_requested.connect(self._view_menu)
        self.cad2d.status.connect(self.status_text.setText)
        self.cad_panel.mode_changed.connect(self._cad_mode_changed)
        # the two 2D views show the same place at the same scale
        self.csg.plot.getViewBox().sigRangeChanged.connect(
            lambda *_: self._sync_range(self.csg.plot, self.cad2d.plot)
        )
        self.cad2d.plot.getViewBox().sigRangeChanged.connect(
            lambda *_: self._sync_range(self.cad2d.plot, self.csg.plot)
        )

    def _set_enabled(self, enabled: bool) -> None:
        for w in self._session_widgets:
            w.setEnabled(enabled)

    # ------------------------------------------------------------------ files

    def open_dialog(self) -> None:
        start = self.settings.value("last_dir", "")
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Open STEP files (select several to open them as one model)",
            start,
            "STEP files (*.stp *.step *.STP *.STEP);;All files (*)",
        )
        if paths:
            self.settings.setValue("last_dir", str(Path(paths[0]).parent))
            self.open_step(paths)

    def open_step(self, paths: str | list[str], rebuild: bool = False) -> None:
        """Open one or more STEP files as one model, from the cache if it is
        current, otherwise by reading them in the worker."""
        if self._busy():
            return
        paths = [str(p) for p in as_path_list(paths)]
        missing = [p for p in paths if not os.path.exists(p)]
        if missing:
            QMessageBox.critical(
                self, "File not found", "Could not find:\n" + "\n".join(missing)
            )
            return
        names = ", ".join(Path(p).name for p in paths)
        if not rebuild and cache_is_valid(paths):
            self._log(f"opening cached model {names}")
            self.open_session(cache_dir_for(paths))
            return
        self._log(
            f"reading {names} - the first open of a model reads the STEP files and caches them"
        )
        self._run_job(
            ["load", *paths],
            cwd=Path(paths[0]).parent,
            title="Loading",
            on_success=lambda cache: self.open_session(cache),
        )

    def reload_step(self) -> None:
        if self.session is not None:
            self.open_step(self.session.step_paths, rebuild=True)

    def open_session(self, cache_dir: os.PathLike) -> None:
        t0 = time.time()
        try:
            session = Session(cache_dir)
            mesh = session.mesh
        except Exception as e:  # noqa: BLE001 - shown to the user
            QMessageBox.critical(self, "Could not open the model", str(e))
            return
        self.session = session
        self.selected = []
        self.visible = None
        self.setWindowTitle(f"MCIO GUI {__version__} - {session.title}")
        self.tree.set_session(session)
        colours = self._colours()
        self.clip_on.setChecked(False)  # the old model's plane means nothing here
        self.cad.set_mesh(mesh, colours)
        self.tally_panel.set_session(session)
        self.results_panel.set_start_dir(str(session.cache_dir.parent))
        self.cad2d.set_session(session, colours)
        self.csg.set_session(session, colours)
        self.cad2d.set_plane(self.csg.axis, self.csg.offset)
        self._cad2d_synced = False
        self.cad_panel.set_mode(self.settings.value("cad_mode", MODE_3D))
        # fit once the panels have their sizes
        QTimer.singleShot(0, self.fit_all)
        self._sync_offset_controls()
        self._update_section()
        self._update_slice_tallies()
        self._set_enabled(True)
        self._update_summary()
        self._log(
            f"opened {session.n_solids} solids, {mesh.n_triangles} triangles, "
            f"in {time.time() - t0:.1f} s"
        )
        if session.results:
            self._log(
                f"restored the results of {len(session.results)} solids decomposed "
                "earlier (Clear all forgets them) - nothing is decomposed until you "
                "run it"
            )
        if session.void is not None:
            self._log(
                f"void: {session.n_void} cells"
                + ("" if session.void_is_current() else " (out of date)")
            )
        if self.pending_materials:
            path, self.pending_materials = self.pending_materials, None
            self._materials_from_command_line(path)

    # ------------------------------------------------------------- selection

    def on_selection(self, indices: list[int]) -> None:
        self.selected = indices
        self.cell_card.show_cells(self.session, indices)
        self.cad.set_highlight(indices)
        self.cad2d.set_highlight(indices)
        self.csg.set_highlight(indices)
        if self.session is not None:
            self.inspector.show_selection(self.session, indices)

    def _on_csg_click(self, index: int, info: dict) -> None:
        if self.session is None:
            return
        if index >= 0 and self.session.is_void(index):
            self.inspector.show_void_cell(self.session, index, info)
            self.cell_card.show_cells(self.session, [index])
        elif index >= 0:
            self.tree.select_solids([index])
            self.inspector.show_solid(self.session, index, info)
        else:
            x, y, z = info["point"]
            self.inspector.setHtml(f"<p>({x:.6g}, {y:.6g}, {z:.6g}) - no cell</p>")
        self.bottom.setCurrentWidget(self.inspector)

    def _select_request(self, indices: list[int], mode: str) -> None:
        """Select solids from a 2D view: "replace", "add" or "toggle"."""
        current = set(self.selected)
        if mode == "toggle":
            chosen = current ^ set(indices)
        elif mode == "add":
            chosen = current | set(indices)
        else:
            chosen = set(indices)
        self.tree.select_solids(sorted(chosen))
        if mode == "replace" and len(indices) > 1:
            self._log(f"selected {len(indices)} solids in the box")

    def _view_menu(self, index: int, pos) -> None:
        """Right click menu of the 3D and 2D views: the structure tree's menu,
        for the solid clicked (or the selection), and Show in structure tree."""
        if self.session is None:
            return
        if index >= 0 and index not in self.selected:
            self.tree.select_solids([index])
        menu = QMenu(self)
        for action in self._context_actions:
            if action is None:
                menu.addSeparator()
            elif isinstance(action, QAction):
                menu.addAction(action)
            else:
                menu.addMenu(action)
        menu.addSeparator()
        menu.addAction(self.act_show_in_tree)
        self.act_show_in_tree.setEnabled(bool(self.selected))
        menu.exec(pos)
        self.act_show_in_tree.setEnabled(True)

    # --------------------------------------------------------------- tallies

    def _tallies_changed(self) -> None:
        """Draw the tallies shown over the 3D model and on the 2D slices."""
        self.cad.set_tally_overlays(self.tally_panel.overlays())
        self._update_slice_tallies()

    def _update_slice_tallies(self) -> None:
        """Draw the mesh tallies, and the mesh results, cut by the slice plane
        on both 2D views."""
        has_model = self.session is not None
        overlays = self.tally_panel.overlays() if has_model else []
        layers = self.results_panel.layers if has_model else []
        for view in (self.csg, self.cad2d):
            view.mesh_results.set(layers, self.csg.axis, self.csg.offset)
            view.tally_lines.set(overlays, self.csg.axis, self.csg.offset)

    def load_mesh_results(self, path: str | None = None) -> None:
        """Add the mesh results of an MCNP meshtal file or an OpenMC statepoint
        (asks for the file if no path is given) and show them in the Mesh
        results tab."""
        if self.results_panel.load_dialog(path):
            self.left_tabs.setCurrentWidget(self.results_panel)

    def load_tallies(self, path: str | None = None) -> None:
        """Add the tallies of a tally json (asks for the file if no path is
        given) and show them in the Tallies tab."""
        self.tally_panel.load_dialog(path)
        if self.tally_panel.specs:
            self.left_tabs.setCurrentWidget(self.tally_panel)

    def add_tally_for_selection(self, tally_type: str = "fluencemeshtally") -> None:
        """Add a tally of a type for the selected solids and assemblies, one for
        each, labelled with its name in the structure tree."""
        labels = self.tree.selected_labels()
        if not isinstance(tally_type, str):
            tally_type = "fluencemeshtally"
        self.tally_panel.add_dialog(tally_type, labels)

    # ------------------------------------------------------------- materials

    # ----------------------------------------------------------- clipping plane

    def _clip_range(self) -> tuple[float, float]:
        """Lowest and highest coordinate of the model along the clip axis."""
        bounds = self.cad.bounds()
        if bounds is None:
            return (-1.0, 1.0)
        axis = self.clip_axis.currentIndex()
        return (bounds[2 * axis], bounds[2 * axis + 1])

    def _set_clip_offset(self, offset: float) -> None:
        """Set the position of the plane, keeping the slider and box in step."""
        low, high = self._clip_range()
        for widget in (self.clip_pos, self.clip_offset):
            widget.blockSignals(True)
        self.clip_offset.setValue(offset)
        span = high - low
        fraction = 0.5 if span <= 0 else (offset - low) / span
        self.clip_pos.setValue(round(min(max(fraction, 0.0), 1.0) * CLIP_STEPS))
        for widget in (self.clip_pos, self.clip_offset):
            widget.blockSignals(False)
        self._update_clip()

    def _clip_toggled(self) -> None:
        if self.clip_on.isChecked():
            # start in the middle of the model
            low, high = self._clip_range()
            self._set_clip_offset((low + high) / 2)
        else:
            self._update_clip()

    def _clip_axis_changed(self) -> None:
        low, high = self._clip_range()
        self._set_clip_offset((low + high) / 2)

    def _clip_slider_moved(self, value: int) -> None:
        low, high = self._clip_range()
        self._set_clip_offset(low + (high - low) * value / CLIP_STEPS)

    def _clip_offset_typed(self) -> None:
        self._set_clip_offset(self.clip_offset.value())

    def _update_clip(self) -> None:
        """Send the clipping plane to the 3D view."""
        if self.clip_on.isChecked():
            self.cad.set_clip(
                self.clip_axis.currentIndex(),
                self.clip_offset.value(),
                self.clip_flip.isChecked(),
            )
        else:
            self.cad.set_clip(None)

    def _materials_from_command_line(self, path: str) -> None:
        """Apply the materials json given on the command line, unless the model
        already has its materials from that json (which keeps any changes made
        in the GUI since; Load materials applies the json again)."""
        materials = self.session.materials
        if materials.assigned and materials.source == str(Path(path).resolve()):
            self._log(
                f"keeping the materials set from {path} in an earlier session, with "
                "any changes made since (Load materials applies the json again)"
            )
            return
        self.load_materials(path)

    def load_materials(self, path: str | None = None) -> None:
        """Assign the materials of a json to the solids (asks for the json if
        no path is given)."""
        if self.session is None:
            return
        if not path:
            start = self.settings.value(
                "materials_dir", str(self.session.cache_dir.parent)
            )
            path, _ = QFileDialog.getOpenFileName(
                self, "Load materials json", start, "Materials (*.json);;All files (*)"
            )
            if not path:
                return
        self.settings.setValue("materials_dir", str(Path(path).parent))
        try:
            counts = self.session.load_materials(path)
        except Exception as e:  # noqa: BLE001 - shown to the user
            QMessageBox.critical(
                self, "Could not load the materials", f"{type(e).__name__}: {e}"
            )
            return
        self._log(
            f"materials from {path} ({self.session.materials.method} keys): "
            f"{counts['assigned']} solids given a material, {counts['void']} void, "
            f"{counts['not found']} not found in the json (left void)"
        )
        self._materials_changed()

    def _fill_material_menu(self) -> None:
        """The material menu: void, each material, and the editor."""
        menu = self.material_menu
        menu.clear()
        if self.session is None:
            return
        keys = {self.session.materials.key_of(i) for i in self.selected}
        current = next(iter(keys)) if len(keys) == 1 else "__mixed__"
        void = menu.addAction("Void (no material)")
        void.setCheckable(True)
        void.setChecked(current is None and bool(self.selected))
        void.triggered.connect(lambda: self.set_material(None))
        if self.session.materials.materials:
            menu.addSeparator()
        for key, label in self.session.materials.labels():
            action = menu.addAction(label)
            action.setCheckable(True)
            action.setChecked(key == current)
            action.triggered.connect(lambda _=False, k=key: self.set_material(k))
        menu.addSeparator()
        menu.addAction("Edit density or composition…", lambda: self.edit_material())
        menu.addAction("Copy material…", lambda: self.edit_material("copy"))
        menu.addAction("New material…", lambda: self.edit_material("new"))
        menu.addAction("Load materials json…", lambda: self.load_materials())
        for action in menu.actions():
            if action.text().startswith(("Void", "Edit")) or action.isCheckable():
                action.setEnabled(bool(self.selected))

    def set_material(self, key: str | None) -> None:
        """Give the selected solids a material (None makes them void)."""
        if self.session is None or not self.selected:
            return
        self.session.materials.assign(self.selected, key)
        self._log(
            f"{len(self.selected)} solids now "
            + (
                "void"
                if key is None
                else self.session.materials.label_of(self.selected[0])
            )
        )
        self._materials_changed()

    def edit_material(self, start: str | None = None) -> None:
        """Open the material dialog for the selected solids. ``start`` is "copy"
        or "new" to begin with a new material (which needs no selected solids;
        without any it is only added to the materials)."""
        if self.session is None:
            return
        if not self.selected and start is None:
            QMessageBox.information(
                self, "Nothing selected", "Select solids in the tree or a view first."
            )
            return
        current = (
            self.session.materials.key_of(self.selected[0]) if self.selected else None
        )
        dialog = MaterialDialog(
            self.session.materials, current, len(self.selected), self, start=start
        )
        if dialog.exec():
            if self.selected:
                self.set_material(dialog.key)
            else:
                self._log(
                    "added "
                    + self.session.materials.label_of_key(dialog.key)
                )
                self._materials_changed()

    def _materials_changed(self) -> None:
        self.session.materials_changed()
        self.tree.update_status()
        self.cell_card.show_cells(self.session, self.selected)
        if self.selected:
            self.inspector.show_selection(self.session, self.selected)
        if self.colour_mode == "material":
            self._refresh_colours()
        self.csg.results_changed()

    def show_in_tree(self) -> None:
        """Select the solids in the structure tree and scroll to them."""
        if self.selected:
            selected = list(self.selected)
            self.tree.reveal(selected)
            self.tree.select_solids(selected)
            self.tree.reveal(selected)

    def _apply_visible(self, visible: list[int] | None) -> None:
        """Show only some solids in every view (None shows all)."""
        self.visible = visible
        for view in (self.cad, self.cad2d, self.csg):
            view.set_visible(visible)

    def _set_visible(self, visible: list[int] | None) -> None:
        """Show only some solids, and tick them in the structure tree."""
        self.tree.set_visible(visible)
        self._apply_visible(visible)

    def isolate_selection(self) -> None:
        if not self.selected:
            return
        self._set_visible(list(self.selected))
        self.cad.fit()

    def hide_selection(self) -> None:
        if self.session is None or not self.selected:
            return
        current = (
            set(range(self.session.n_solids))
            if self.visible is None
            else set(self.visible)
        )
        current -= set(self.selected)
        self._set_visible(sorted(current))

    def show_all(self) -> None:
        self._set_visible(None)

    def fit_all(self) -> None:
        self.cad.fit()
        self.csg.fit(self.visible)
        self._sync_range(self.csg.plot, self.cad2d.plot)

    def select_status(self, statuses: list[str]) -> None:
        if self.session is None:
            return
        indices = [
            i
            for i in range(self.session.n_solids)
            if self.session.status(i) in statuses
        ]
        self.tree.select_solids(indices)
        self._log(f"selected {len(indices)} solids ({', '.join(statuses)})")

    # ------------------------------------------------------------- colouring

    def _colours(self) -> np.ndarray:
        if self.session is None:
            return np.zeros((0, 3), dtype=np.uint8)
        if self.colour_mode == "status":
            out = np.zeros((self.session.n_solids, 3), dtype=np.uint8)
            for i in range(self.session.n_solids):
                out[i] = STATUS_COLOURS[self.session.status(i)]
            return out
        if self.colour_mode == "material":
            return self._material_colours()
        return self.session.colours()

    def _material_colours(self) -> np.ndarray:
        """A colour per material; void and unassigned solids are light grey."""
        out = np.full((self.session.n_solids, 3), 215, dtype=np.uint8)
        keys = sorted({k for k in self.session.materials.assigned.values() if k})
        palette = (
            np.random.default_rng(2024).uniform(0.2, 0.9, size=(max(len(keys), 1), 3))
            * 255
        ).astype(np.uint8)
        colour_of = {k: palette[n] for n, k in enumerate(keys)}
        for i, key in self.session.materials.assigned.items():
            if key in colour_of and i < self.session.n_solids:
                out[i] = colour_of[key]
        return out

    def _colour_mode_changed(self, index: int) -> None:
        self.colour_mode = {1: "status", 2: "material"}.get(index, "step")
        self._refresh_colours()

    def _refresh_colours(self) -> None:
        colours = self._colours()
        self.cad.set_colours(colours)
        self.cad2d.set_colours(colours)
        self.csg.set_colours(colours)

    # --------------------------------------------------------------- slicing

    def _axis_bounds(self) -> tuple[float, float]:
        bbox = self.session.bbox
        axis = self.csg.axis
        return bbox[2 * axis], bbox[2 * axis + 1]

    def _sync_offset_controls(self) -> None:
        if self.session is None:
            return
        lo, hi = self._axis_bounds()
        self.offset_spin.blockSignals(True)
        self.offset_spin.setValue(self.csg.offset)
        self.offset_spin.setSingleStep(max((hi - lo) / 200, 1e-6))
        self.offset_spin.blockSignals(False)
        self.offset_slider.blockSignals(True)
        frac = 0.5 if hi <= lo else (self.csg.offset - lo) / (hi - lo)
        self.offset_slider.setValue(round(float(np.clip(frac, 0, 1)) * SLIDER_STEPS))
        self.offset_slider.blockSignals(False)

    def _axis_changed(self, axis: int) -> None:
        if self.session is None:
            return
        lo, hi = self._axis_bounds_for(axis)
        self._set_plane(axis, (lo + hi) / 2)
        self._sync_offset_controls()
        self._update_section()

    def _axis_bounds_for(self, axis: int) -> tuple[float, float]:
        bbox = self.session.bbox
        return bbox[2 * axis], bbox[2 * axis + 1]

    def _set_plane(self, axis: int, offset: float) -> None:
        """Move the slice plane of the CSG view and the 2D CAD view."""
        self.csg.set_plane(axis, offset)
        self.cad2d.set_plane(axis, offset)
        self.cad_panel.update_title()
        self._update_slice_tallies()

    def _set_offset(self, offset: float) -> None:
        self._set_plane(self.csg.axis, offset)
        self._sync_offset_controls()
        self._update_section()

    def _offset_spin_changed(self, value: float) -> None:
        if self.session is not None:
            self._set_offset(value)

    def _offset_slider_value(self) -> float:
        lo, hi = self._axis_bounds()
        return lo + (hi - lo) * self.offset_slider.value() / SLIDER_STEPS

    def _offset_slider_moving(self, _value: int) -> None:
        if self.session is None:
            return
        if self.offset_slider.isSliderDown():
            # move the plane in 3D while dragging, slice when released
            self.offset_spin.blockSignals(True)
            self.offset_spin.setValue(self._offset_slider_value())
            self.offset_spin.blockSignals(False)
            self.cad.set_section(
                self.csg.axis, self._offset_slider_value(), self.session.bbox
            )
        else:
            self._set_offset(self._offset_slider_value())

    def _offset_slider_changed(self) -> None:
        if self.session is not None:
            self._set_offset(self._offset_slider_value())

    def _update_section(self) -> None:
        if self.session is None:
            return
        if self.show_plane.isChecked():
            self.cad.set_section(self.csg.axis, self.csg.offset, self.session.bbox)
        else:
            self.cad.set_section(None)

    def fit_slice_to_selection(self) -> None:
        if self.session is None or not self.selected:
            return
        boxes = np.array([self.session.solids[i].bbox for i in self.selected])
        axis = self.csg.axis
        centre = (boxes[:, 2 * axis].min() + boxes[:, 2 * axis + 1].max()) / 2
        self.csg.offset = centre
        self.cad2d.set_plane(axis, centre)
        self.cad_panel.update_title()
        self.csg.fit(self.selected)
        self._sync_offset_controls()
        self._update_section()

    def _options_changed(self) -> None:
        quality = {0: 0.5, 1: 1.0, 2: 2.0}[self.quality.currentIndex()]
        self.csg.set_options(
            show_overlaps=self.chk_overlap.isChecked(),
            leak_check=self.chk_leak.isChecked(),
            lines=["csg", "cad", "both", "none"][self.lines_combo.currentIndex()],
            cell_numbers=self.chk_cells.isChecked(),
            surface_numbers=self.chk_surfaces.isChecked(),
            show_void=self.chk_void.isChecked(),
            quality=quality,
        )
        self.cad2d.set_options(self.chk_overlap.isChecked(), quality)

    def _cad_mode_changed(self, mode: str) -> None:
        # the ribbon's buttons call back when toggled, so set them quietly
        for button, checked in (
            (self.btn_3d, mode == MODE_3D),
            (self.btn_2d, mode == MODE_2D),
        ):
            button.blockSignals(True)
            button.setChecked(checked)
            button.blockSignals(False)
        self.settings.setValue("cad_mode", mode)
        if mode == MODE_2D:
            self._sync_range(self.csg.plot, self.cad2d.plot)

    def _sync_range(self, source, target) -> None:
        """Show the same centre at the same scale in another 2D view."""
        if self._syncing_range or not target.isVisible() or not source.isVisible():
            return
        if source is self.cad2d.plot and not self._cad2d_synced:
            return
        if target is self.cad2d.plot:
            self._cad2d_synced = True
        src, dst = source.getViewBox(), target.getViewBox()
        (x0, x1), (y0, y1) = src.viewRange()
        width = max(src.width(), 1.0)
        scale = (x1 - x0) / width
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half_w = max(dst.width(), 1.0) * scale / 2
        half_h = max(dst.height(), 1.0) * scale / 2
        self._syncing_range = True
        try:
            dst.setRange(
                xRange=(cx - half_w, cx + half_w),
                yRange=(cy - half_h, cy + half_h),
                padding=0,
            )
        finally:
            self._syncing_range = False

    def next_error(self) -> None:
        if not self.csg.next_overlap():
            self.status_text.setText("no overlaps or leaks on this slice")

    # --------------------------------------------------------- decomposition

    def _busy(self) -> bool:
        if self.job is not None and self.job.is_running():
            QMessageBox.information(
                self, "Busy", "A job is already running - stop it first."
            )
            return True
        return False

    def decompose_all(self) -> None:
        if self.session is not None:
            self._decompose(list(range(self.session.n_solids)))

    def decompose_selected(self) -> None:
        if not self.selected:
            QMessageBox.information(
                self, "Nothing selected", "Select solids in the tree first."
            )
            return
        self._decompose(self.selected)

    def decompose_failed(self) -> None:
        if self.session is None:
            return
        failed = [
            i
            for i in range(self.session.n_solids)
            if self.session.status(i) == STATUS_FAILED
        ]
        if not failed:
            QMessageBox.information(self, "No failed solids", "No solid has failed.")
            return
        self._decompose(failed)

    def decompose_all_with_void(self) -> None:
        if self.session is not None:
            self._decompose(list(range(self.session.n_solids)), then_void=True)

    def _decompose(self, indices: list[int], then_void: bool = False) -> None:
        if self.session is None or not indices or self._busy():
            return
        runs = self.session.runs_dir
        stamp = time.strftime("%Y%m%d_%H%M%S")
        indices_path = runs / f"indices_{stamp}.json"
        results_path = runs / f"results_{stamp}.pkl"
        indices_path.write_text(json.dumps(sorted(set(indices))))
        cores = self.cores.value()
        self._log(f"decomposing {len(indices)} solids on {cores} cores")
        n = len(set(indices))
        self._open_progress(
            f"Decomposing {n} solid{'s' if n != 1 else ''} on "
            f"{min(cores, n)} core{'s' if min(cores, n) != 1 else ''}"
            + (", then generating the void" if then_void else "")
        )
        self._run_job(
            [
                "decompose",
                str(self.session.cache_dir),
                str(indices_path),
                str(results_path),
                "--cores",
                str(cores),
                "--params",
                str(self.session.params_path),
            ],
            cwd=runs,
            title="Decomposing",
            on_success=lambda path: self._decompose_done(path, then_void),
        )

    def _decompose_done(self, results_path: str, then_void: bool = False) -> None:
        indices = self.session.merge_results(results_path)
        self.cell_card.show_cells(self.session, self.selected)
        self.tree.update_status(indices)
        if self.colour_mode == "status":
            self._refresh_colours()
        self.csg.results_changed()
        self._update_summary()
        summary = self.session.summary()
        self._log(
            f"decomposed {len(indices)} solids: "
            + ", ".join(f"{n} {s}" for s, n in summary.items() if n)
        )
        if self.selected:
            self.inspector.show_selection(self.session, self.selected)
        # the outcome of this run, for the progress window
        counts: dict[str, int] = {}
        for i in indices:
            status = self.session.status(i)
            counts[status] = counts.get(status, 0) + 1
        self._progress_lines = [
            f"{len(indices)} solids decomposed: "
            + ", ".join(f"{n} {s}" for s, n in counts.items())
        ]
        if then_void:
            # once this job has finished
            QTimer.singleShot(0, self._void_after_decompose)
        else:
            self._warn_void_out_of_date()
            self._complete_progress(True)

    def _void_after_decompose(self) -> None:
        self.generate_void(ask=False)
        if self.job_dialog is not None and self.job_dialog.phase is None:
            # the void was not started (nothing decomposed)
            self._progress_lines.append("the void was not generated")
            self._complete_progress(True)

    def _warn_void_out_of_date(self) -> None:
        if self.session.void is not None and not self.session.void_is_current():
            self._log(
                "the void was generated around other solids - generate it again "
                "to check the decomposed solids with it"
            )

    def generate_void(self, ask: bool = True) -> None:
        """Generate MCIO's void cells around the decomposed solids (asking first
        if some solids are not decomposed, unless ``ask`` is False)."""
        if self.session is None or self._busy():
            return
        indices = self.session.decomposed_indices()
        if not indices:
            QMessageBox.information(
                self, "Nothing decomposed", "Decompose some solids first."
            )
            return
        n_other = self.session.n_solids - len(indices)
        if n_other and not ask:
            self._log(
                f"{n_other} solids failed or are not decomposed - the void fills "
                "the space they take up"
            )
        elif n_other:
            answer = QMessageBox.question(
                self,
                "Generate void",
                f"{n_other} of {self.session.n_solids} solids are not decomposed "
                "(or failed). The void will fill the space they take up. "
                "Generate it anyway?",
            )
            if answer != QMessageBox.Yes:
                return
        runs = self.session.runs_dir
        stamp = time.strftime("%Y%m%d_%H%M%S")
        indices_path = runs / f"void_indices_{stamp}.json"
        void_path = runs / f"void_{stamp}.pkl"
        indices_path.write_text(json.dumps(indices))
        self._log(f"generating the void around {len(indices)} solids")
        self._run_job(
            [
                "void",
                str(self.session.cache_dir),
                str(indices_path),
                str(void_path),
                "--params",
                str(self.session.params_path),
            ],
            cwd=runs,
            title="Generating void",
            on_success=self._void_done,
        )

    def _void_done(self, void_path: str) -> None:
        self.session.set_void(void_path)
        self._log(
            f"void: {self.session.n_void} cells around "
            f"{len(self.session.void.indices)} solids, in {self.session.void.time:.1f} s"
        )
        self.chk_void.setChecked(True)
        self._options_changed()
        self.csg.results_changed()
        self.cell_card.show_cells(self.session, self.selected)
        self._progress_lines.append(
            f"void: {self.session.n_void} cells around "
            f"{len(self.session.void.indices)} solids"
        )
        self._complete_progress(True)

    def clear_selected_results(self) -> None:
        if self.session is not None and self.selected:
            self.session.clear_results(self.selected)
            self._results_cleared(self.selected)

    def clear_all_results(self) -> None:
        if self.session is None or not self.session.results:
            return
        answer = QMessageBox.question(
            self,
            "Clear all results",
            f"Forget the results of {len(self.session.results)} solids?",
        )
        if answer == QMessageBox.Yes:
            self.session.clear_results(None)
            self._results_cleared(None)

    def _results_cleared(self, indices: list[int] | None) -> None:
        self.cell_card.show_cells(self.session, self.selected)
        self.tree.update_status(indices)
        if self.colour_mode == "status":
            self._refresh_colours()
        self.csg.results_changed()
        self._update_summary()
        self._warn_void_out_of_date()

    def edit_parameters(self) -> None:
        if self.session is None:
            return
        from mcio.decomposeparams import DecompositionParameters

        path = self.session.params_path
        params = (
            DecompositionParameters.read(str(path))
            if path.exists()
            else DecompositionParameters()
        )
        dialog = ParametersDialog(params, self)
        if dialog.exec():
            dialog.params.write(str(path))
            self._log(f"decomposition parameters saved to {path}")

    def stop_job(self) -> None:
        if self.job is not None and self.job.is_running():
            self._log("stopping…")
            self.job.stop()

    # ---------------------------------------------------------------- export

    def export_selected_step(self) -> None:
        if self.session is None or not self.selected or self._busy():
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export solids to STEP",
            "selected_solids.stp",
            "STEP files (*.stp *.step)",
        )
        if not path:
            return
        runs = self.session.runs_dir
        indices_path = runs / f"export_{time.strftime('%Y%m%d_%H%M%S')}.json"
        indices_path.write_text(json.dumps(self.selected))
        self._run_job(
            ["export", str(self.session.cache_dir), str(indices_path), path],
            cwd=runs,
            title="Exporting",
            on_success=lambda p: self._log(f"wrote {p}"),
        )

    def _export_cells(self) -> tuple[list, list] | None:
        """The decomposed cells, and the void cells if the void is current."""
        if self.session is None:
            return None
        cells = [
            self.session.results[i].cell
            for i in sorted(self.session.results)
            if self.session.results[i].cell is not None
        ]
        if not cells:
            QMessageBox.information(
                self, "Nothing to export", "No solids have been decomposed yet."
            )
            return None
        with_void = self.session.void_is_current()
        void_cells = [v.cell for v in self.session.void.cells] if with_void else []
        return cells, void_cells

    def _export(self, write, cells: list, void_cells: list, target: str) -> None:
        """Write a model of the cells with ``write(model)``, then renumber."""
        from mcio.model import Model

        try:
            write(Model(cells=[*cells, *void_cells]))
        except Exception as e:  # noqa: BLE001 - shown to the user
            QMessageBox.critical(self, "Export failed", f"{type(e).__name__}: {e}")
            return
        finally:
            self.session.renumber()
            self.csg.results_changed()
        self._log(
            f"wrote {len(cells)} cells"
            + (f" and {len(void_cells)} void cells" if void_cells else " (no void)")
            + f" to {target}"
        )
        if not void_cells:
            self._log(
                "the model has no graveyard or void - generate the void first for "
                "a model which can be run"
            )

    def export_mcnp(self) -> None:
        exported = self._export_cells()
        if exported is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export CSG to MCNP",
            "decomposed_cells.i",
            "MCNP input (*.i *.inp *.txt);;All files (*)",
        )
        if path:
            self._export(lambda m: m.write_mcnp(path), *exported, path)

    def export_openmc(self) -> None:
        import importlib.util

        if importlib.util.find_spec("openmc") is None:
            QMessageBox.information(
                self, "OpenMC not installed", "Install openmc to export OpenMC models."
            )
            return
        exported = self._export_cells()
        if exported is None:
            return
        start = self.settings.value("openmc_dir", str(self.session.cache_dir.parent))
        folder = QFileDialog.getExistingDirectory(
            self, "Export CSG to OpenMC: folder for the xml files", start
        )
        if folder:
            self.settings.setValue("openmc_dir", folder)
            self._export(lambda m: m.write_openmc(folder), *exported, folder)

    # ------------------------------------------------------------------ jobs

    def _open_progress(self, heading: str) -> None:
        """Show a progress window for the jobs that follow, until
        ``_complete_progress``."""
        if self.job_dialog is not None:
            self.job_dialog.close()
            self.job_dialog.deleteLater()
        self._progress_lines = []
        self.job_dialog = ProgressDialog(heading, self)
        self.job_dialog.setWindowIcon(self.windowIcon())
        self.job_dialog.stop_requested.connect(self.stop_job)
        self.job_dialog.show()

    def _complete_progress(self, ok: bool) -> None:
        """Show the time taken in the progress window, if there is one."""
        dialog = self.job_dialog
        if dialog is None or dialog.finished:
            return
        dialog.complete(ok, self._progress_lines)
        if ok:
            self._log(f"finished in {format_seconds(time.time() - dialog.started)}")

    def _run_job(
        self, args: list[str], cwd: os.PathLike, title: str, on_success
    ) -> None:
        job = WorkerJob(args, cwd, self)
        self.job = job
        job.log.connect(self._log)
        job.stage.connect(lambda s: self.status_text.setText(f"{title}: {s}"))
        job.progress.connect(self._job_progress)
        dialog = self.job_dialog
        if dialog is not None and not dialog.finished:
            dialog.start_phase(title)
            job.stage.connect(dialog.set_stage)
            job.progress.connect(dialog.set_progress)
        job.finished.connect(
            lambda ok, value: self._job_finished(ok, value, title, on_success)
        )
        self.progress.setRange(0, 0)
        self.progress.show()
        self.stop_button.setEnabled(True)
        self._job_title = title
        self._job_started = time.time()
        self._elapsed.start()
        self.bottom.setCurrentWidget(self.log)
        job.start()

    def _job_progress(self, done: int, total: int) -> None:
        self.progress.setRange(0, max(total, 1))
        self.progress.setValue(done)
        self.progress.setFormat(f"{done} / {total}")

    def _tick(self) -> None:
        elapsed = time.time() - self._job_started
        self.progress.setToolTip(f"{self._job_title} - {elapsed:.0f} s")
        if self.progress.maximum() == 0:
            self.status_text.setText(f"{self._job_title}… {elapsed:.0f} s")

    def _job_finished(self, ok: bool, value: str, title: str, on_success) -> None:
        self._elapsed.stop()
        self.progress.hide()
        self.stop_button.setEnabled(False)
        elapsed = time.time() - self._job_started
        dialog = self.job_dialog
        if dialog is not None and not dialog.finished:
            dialog.end_phase()
        if ok:
            self.status_text.setText(f"{title} finished in {elapsed:.0f} s")
            try:
                on_success(value)
            except Exception as e:  # noqa: BLE001 - shown to the user
                self._progress_lines.append(f"{title} failed: {e}")
                self._complete_progress(False)
                QMessageBox.critical(
                    self, f"{title} failed", f"{type(e).__name__}: {e}"
                )
        else:
            self.status_text.setText(f"{title} failed: {value}")
            self._progress_lines.append(
                f"{title} stopped" if value == "stopped" else f"{title} failed"
            )
            self._complete_progress(False)
            if value != "stopped":
                QMessageBox.warning(
                    self, f"{title} failed", f"{value}\n\nSee the log for details."
                )

    # ----------------------------------------------------------------- other

    def _update_summary(self) -> None:
        if self.session is None:
            return
        summary = self.session.summary()
        text = "  ".join(f"{s}: {n}" for s, n in summary.items() if n)
        self.summary_text.setText(text)
        self.analysis_label.setText("\n".join(f"{s}: {n}" for s, n in summary.items()))

    def _log(self, text: str) -> None:
        self.log.appendPlainText(text)

    def closeEvent(self, event) -> None:
        if self.job is not None and self.job.is_running():
            answer = QMessageBox.question(
                self, "Job running", "Stop the running job and quit?"
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.job.stop()
        self.cad.close()
        super().closeEvent(event)


def main(
    step_paths: list[str] | None = None,
    materials_path: str | None = None,
    tallies_path: str | None = None,
    results_path: str | None = None,
) -> int:
    """Start the GUI, opening the STEP files given as one model.

    Parameters
    ----------
    step_paths : list[str] | None, optional
        STEP files to open, by default the command line arguments
        (``python -m mcio.gui model.stp -m materials.json -t tallies.json``).
    materials_path : str | None, optional
        Materials json to assign to the solids once the model is open, by
        default none.
    tallies_path : str | None, optional
        Tally json (as ``mcio decompose -t``) to show over the model, by default
        none.
    results_path : str | None, optional
        MCNP meshtal file or OpenMC statepoint of mesh results to draw under the
        2D slices, by default none.

    Returns
    -------
    int
        Exit code of the Qt application.
    """
    if step_paths is None:
        parser = argparse.ArgumentParser(prog="python -m mcio.gui")
        parser.add_argument("step_files", nargs="*", help="STEP files, one model")
        parser.add_argument("--materials", "-m", default=None, help="materials json")
        parser.add_argument("--tallies", "-t", default=None, help="tally json")
        parser.add_argument(
            "--results",
            "-r",
            default=None,
            help="mesh results: an MCNP meshtal file or an OpenMC statepoint (.h5)",
        )
        args = parser.parse_args()
        step_paths = args.step_files
        materials_path = materials_path or args.materials
        tallies_path = tallies_path or args.tallies
        results_path = results_path or args.results
    app = QApplication.instance() or QApplication(sys.argv[:1])
    if sys.platform == "win32":
        # its own taskbar entry and icon, rather than Python's
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("mcio.gui")
    app.setStyle("Fusion")
    app.setWindowIcon(QIcon(str(ICON_PATH)))
    app.setStyleSheet(STYLE_SHEET)
    window = MainWindow()
    window.show()
    if materials_path:
        window.pending_materials = str(Path(materials_path).absolute())
    if tallies_path:
        window.load_tallies(str(Path(tallies_path).absolute()))
    if results_path:
        window.load_mesh_results(str(Path(results_path).absolute()))
    if step_paths:
        QTimer.singleShot(200, lambda: window.open_step(list(step_paths)))
    return app.exec()
