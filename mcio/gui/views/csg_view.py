"""2D view of the CSG on a slice plane, with overlaps in red, leaks in magenta,
the CAD outline and optional cell and surface numbers. Only decomposed solids
have CSG, so only they are drawn. The void cells MCIO generates can be shown too,
and then any point in no cell at all (where particles would be lost) is a gap.

The slice is rasterised in a background thread whenever the plane, the view or
the options change; a newer request makes an older render stop early.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import (
    QObject,
    QRectF,
    QRunnable,
    Qt,
    QThreadPool,
    QTimer,
    Signal,
)
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ..csgeval import CSGEvaluator, UnsupportedSurfaceError
from ..labels import Label, cell_labels, surface_labels
from ..outline import mesh_outline
from .tally_slice import TallySliceLines
from ..session import VOID_GRAVEYARD, Session
from ..slice import (
    AXIS_NAMES,
    SliceResult,
    SliceWindow,
    cell_boundaries,
    rasterise,
)
from ..style import (
    GAP_RGBA,
    GRAVEYARD_RGBA,
    HIGHLIGHT_RGB,
    LEAK_RGBA,
    OVERLAP_RGBA,
    SELF_OVERLAP_RGBA,
    VOID_RGBA,
)
from .select_box import SelectViewBox, pixel_box

pg.setConfigOptions(
    imageAxisOrder="row-major", antialias=True, background="w", foreground="#374151"
)


@dataclass
class SliceOptions:
    """What to draw on the slice."""

    show_overlaps: bool = True
    leak_check: bool = False
    # lines drawn over the slice: "csg" (the cell boundaries of the CSG),
    # "cad" (the CAD outline), "both" or "none"
    lines: str = "csg"
    cell_numbers: bool = False
    surface_numbers: bool = False
    show_void: bool = False
    quality: float = 1.0  # pixels of slice per screen pixel
    max_pixels: int = 1600


@dataclass
class RenderOutput:
    generation: int
    result: SliceResult | None
    outline: tuple[np.ndarray, np.ndarray] | None
    csg_lines: tuple[np.ndarray, np.ndarray] | None = None
    void_lines: tuple[np.ndarray, np.ndarray] | None = None
    cell_labels: list[Label] = field(default_factory=list)
    surface_labels: list[Label] = field(default_factory=list)
    gap: np.ndarray | None = None
    seconds: float = 0.0
    cancelled: bool = False
    error: str | None = None


class _RenderSignals(QObject):
    done = Signal(object)


class _RenderJob(QRunnable):
    def __init__(self, view: CsgView, generation: int, window: SliceWindow) -> None:
        super().__init__()
        self.view = view
        self.generation = generation
        self.window = window
        self.signals = _RenderSignals()
        self.session = view.session
        self.options = SliceOptions(**view.options.__dict__)
        self.visible = None if view.visible is None else view.visible.copy()
        self.evaluator = view.evaluator

    def cancelled(self) -> bool:
        return self.view.generation != self.generation

    def run(self) -> None:
        t0 = time.time()
        out = RenderOutput(self.generation, None, None)
        try:
            entries = self.session.entries()
            if self.visible is not None:
                entries = [e for e in entries if self.visible[e.solid_index]]
            void = self.options.show_void and self.session.void is not None
            if void:
                entries = entries + self.session.void_entries()
            out.result = rasterise(
                entries,
                self.window,
                leak_check=self.options.leak_check,
                evaluator=self.evaluator,
                cancelled=self.cancelled,
            )
            if self.cancelled():
                out.cancelled = True
            else:
                # with every solid and the void drawn, a point in no cell is a gap
                if void and self.visible is None:
                    out.gap = out.result.count == 0
                if self.options.lines in ("csg", "both"):
                    out.csg_lines = cell_boundaries(
                        out.result.owner, self.window, self.session.n_solids
                    )
                    # the void cells' own boundaries, drawn lighter
                    if void:
                        out.void_lines = cell_boundaries(
                            out.result.owner,
                            self.window,
                            self.session.n_solids,
                            void_only=True,
                        )
                if self.options.lines in ("cad", "both"):
                    # only solids which have been through the decomposer
                    outlined = self.session.decomposed_mask()
                    if self.visible is not None:
                        outlined &= self.visible
                    mesh = self.session.mesh
                    out.outline = mesh_outline(
                        mesh.vertices, mesh.solid_ids, self.window, outlined
                    )
                if self.options.cell_numbers:
                    out.cell_labels = cell_labels(out.result, self.session.numbers)
                if self.options.surface_numbers:
                    out.surface_labels = surface_labels(
                        out.result, self.session.cell_volume, self.evaluator
                    )
        except Exception as e:  # noqa: BLE001 - shown in the status line
            out.error = f"{type(e).__name__}: {e}"
        out.seconds = time.time() - t0
        self.signals.done.emit(out)


class CsgView(QWidget):
    """The 2D CSG slice view.

    Signals
    -------
    solid_clicked(int, object)
        Solid index of the cell clicked (-1 for none), and a dict describing
        the point: ``{"point": (x, y, z), "solids": [indices of every cell
        containing it]}``.
    status(str)
        A one line summary of the last render.
    selection_requested(list, str)
        Solids to select: Ctrl + click toggles one ("toggle"), Shift + drag
        selects those in a box ("replace", or "add" with Ctrl too).
    context_requested(int, QPoint)
        Right click: the solid clicked (-1 for none) and the screen position.
    """

    solid_clicked = Signal(int, object)
    selection_requested = Signal(list, str)
    context_requested = Signal(int, object)
    status = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        self.title = QLabel("CSG")
        self.title.setObjectName("panelTitle")
        layout.addWidget(self.title)

        self.plot = pg.PlotWidget(viewBox=SelectViewBox())
        self.plot.getViewBox().box_selected.connect(self._on_box)
        self.plot.setAspectLocked(True)
        self.plot.showGrid(x=True, y=True, alpha=0.15)
        self.plot.setMenuEnabled(False)
        layout.addWidget(self.plot, 1)

        self.hover = QLabel(" ")
        self.hover.setStyleSheet("color: #6b7280; background: transparent;")
        layout.addWidget(self.hover)

        self.image = pg.ImageItem()
        self.image.setZValue(0)
        self.plot.addItem(self.image)
        self.outline_item = pg.PlotDataItem(
            connect="pairs", pen=pg.mkPen("#111827", width=1)
        )
        self.outline_item.setZValue(5)
        self.plot.addItem(self.outline_item)
        self.csg_line_item = pg.PlotDataItem(
            connect="pairs", pen=pg.mkPen("#111827", width=1)
        )
        self.csg_line_item.setZValue(6)
        self.plot.addItem(self.csg_line_item)
        self.void_line_item = pg.PlotDataItem(
            connect="pairs", pen=pg.mkPen("#64748b", width=1)
        )
        self.void_line_item.setZValue(5.5)
        self.plot.addItem(self.void_line_item)
        self._label_items: list[pg.TextItem] = []
        # mesh tallies cut by the slice plane
        self.tally_lines = TallySliceLines(self.plot)

        self.session: Session | None = None
        self.options = SliceOptions()
        self.visible: np.ndarray | None = None
        self.highlight: np.ndarray | None = None
        self.axis = 2
        self.offset = 0.0
        self.generation = 0
        self.evaluator = CSGEvaluator()
        self.last: RenderOutput | None = None
        self._colours: np.ndarray | None = None
        self._pool = QThreadPool.globalInstance()
        self._jobs: list[_RenderJob] = []
        self._overlap_targets: list[tuple[float, float]] = []
        self._overlap_next = 0

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._start_render)
        self.plot.getViewBox().sigRangeChanged.connect(lambda *_: self.request_render())
        self.plot.scene().sigMouseClicked.connect(self._on_click)
        self.plot.scene().sigMouseMoved.connect(self._on_move)

    # -------------------------------------------------------------- configuring

    def set_session(self, session: Session, colours: np.ndarray) -> None:
        self.session = session
        self._colours = colours
        self.visible = None
        self.highlight = None
        self.evaluator = CSGEvaluator()
        bbox = session.bbox
        self.offset = (bbox[2 * self.axis] + bbox[2 * self.axis + 1]) / 2
        self.fit()

    def set_colours(self, colours: np.ndarray) -> None:
        self._colours = colours
        self._redraw_image()

    def results_changed(self) -> None:
        """The decomposition results changed (new cells or numbers)."""
        self.evaluator = CSGEvaluator()
        self.request_render(now=True)

    def set_plane(self, axis: int, offset: float) -> None:
        changed_axis = axis != self.axis
        self.axis, self.offset = axis, offset
        if changed_axis:
            self.fit()
        else:
            self.request_render(now=True)

    def set_options(self, **kwargs) -> None:
        for k, v in kwargs.items():
            setattr(self.options, k, v)
        self.request_render(now=True)

    def set_visible(self, indices: list[int] | None) -> None:
        if self.session is None:
            return
        if indices is None:
            self.visible = None
        else:
            self.visible = np.zeros(self.session.n_solids, dtype=bool)
            self.visible[np.asarray(indices, dtype=int)] = True
        self.request_render(now=True)

    def set_highlight(self, indices: list[int]) -> None:
        if self.session is None:
            return
        if not indices:
            self.highlight = None
        else:
            self.highlight = np.zeros(self.session.n_solids, dtype=bool)
            self.highlight[np.asarray(indices, dtype=int)] = True
        self._redraw_image()

    def fit(self, indices: list[int] | None = None) -> None:
        """Fit the view to the model (or to some solids) on the current plane."""
        if self.session is None:
            return
        if indices:
            boxes = np.array([self.session.solids[i].bbox for i in indices])
            bbox = np.array(
                [
                    boxes[:, 0].min(),
                    boxes[:, 1].max(),
                    boxes[:, 2].min(),
                    boxes[:, 3].max(),
                    boxes[:, 4].min(),
                    boxes[:, 5].max(),
                ]
            )
        else:
            bbox = self.session.bbox
        a_u, a_v = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[self.axis]
        u0, u1 = bbox[2 * a_u], bbox[2 * a_u + 1]
        v0, v1 = bbox[2 * a_v], bbox[2 * a_v + 1]
        mu, mv = 0.05 * (u1 - u0) + 1e-6, 0.05 * (v1 - v0) + 1e-6
        names = {0: ("y", "z"), 1: ("x", "z"), 2: ("x", "y")}[self.axis]
        self.plot.setLabel("bottom", names[0])
        self.plot.setLabel("left", names[1])
        self.plot.setRange(
            xRange=(u0 - mu, u1 + mu), yRange=(v0 - mv, v1 + mv), padding=0
        )
        self.request_render(now=True)

    def centre_on(self, u: float, v: float) -> None:
        (x0, x1), (y0, y1) = self.plot.getViewBox().viewRange()
        w, h = (x1 - x0) / 2, (y1 - y0) / 2
        self.plot.setRange(xRange=(u - w, u + w), yRange=(v - h, v + h), padding=0)

    def next_overlap(self) -> bool:
        """Centre the view on the next overlap (or leak) of the last render."""
        if not self._overlap_targets:
            return False
        u, v = self._overlap_targets[self._overlap_next % len(self._overlap_targets)]
        self._overlap_next += 1
        self.centre_on(u, v)
        return True

    # ---------------------------------------------------------------- rendering

    def request_render(self, now: bool = False) -> None:
        if self.session is None:
            return
        self.generation += 1
        if now:
            self._timer.start(10)
        else:
            self._timer.start()

    def _window(self) -> SliceWindow:
        (x0, x1), (y0, y1) = self.plot.getViewBox().viewRange()
        width = max(self.plot.width(), 100)
        height = max(self.plot.height(), 100)
        scale = self.options.quality
        nu = int(min(width * scale, self.options.max_pixels))
        nv = int(min(height * scale, self.options.max_pixels))
        # keep the pixels square
        du = (x1 - x0) / nu
        dv = (y1 - y0) / nv
        d = max(du, dv)
        nu = max(int((x1 - x0) / d), 1)
        nv = max(int((y1 - y0) / d), 1)
        return SliceWindow(
            self.axis, self.offset, x0, x0 + nu * d, y0, y0 + nv * d, nu, nv
        )

    def _start_render(self) -> None:
        if self.session is None:
            return
        self.generation += 1
        window = self._window()
        job = _RenderJob(self, self.generation, window)
        job.signals.done.connect(self._on_done)
        self._jobs.append(job)
        self.title.setText(
            f"CSG  ·  {AXIS_NAMES[self.axis]} = {self.offset:.4g}  ·  rendering…"
        )
        self._pool.start(job)

    def _on_done(self, out: RenderOutput) -> None:
        self._jobs = [j for j in self._jobs if j.generation != out.generation]
        if out.generation != self.generation or out.cancelled:
            return
        self.last = out
        self.title.setText(f"CSG  ·  {AXIS_NAMES[self.axis]} = {self.offset:.4g}")
        if out.error:
            self.status.emit(f"CSG render failed - {out.error}")
            return
        self._redraw_image()
        self._draw_outline()
        self._draw_labels()
        r = out.result
        n_overlap = int(r.overlap.sum())
        n_leak = int(r.leak.sum())
        n_gap = int(out.gap.sum()) if out.gap is not None else 0
        n_cells = len(np.unique(r.owner[r.owner >= 0]))
        self._find_overlap_targets()
        msg = (
            f"slice {r.window.nu}x{r.window.nv} px, {n_cells} cells, "
            f"{r.n_entries} split solids evaluated in {out.seconds:.2f} s"
        )
        if n_overlap:
            msg += f" - {n_overlap} OVERLAP px"
        if n_leak:
            msg += f" - {n_leak} LEAK px"
        if n_gap:
            msg += f" - {n_gap} GAP px (in no cell)"
        if self.options.show_void and self.session.void is None:
            msg += " - no void generated yet"
        elif self.options.show_void and not self.session.void_is_current():
            msg += " - the void is out of date, generate it again"
        if r.unsupported:
            msg += f" - {len(r.unsupported)} cells could not be evaluated"
        self.status.emit(msg)

    def _redraw_image(self) -> None:
        if self.last is None or self.last.result is None or self._colours is None:
            return
        r = self.last.result
        owner = r.owner
        rgba = np.zeros(owner.shape + (4,), dtype=np.uint8)
        n = self.session.n_solids
        inside = (owner >= 0) & (owner < n)
        rgba[inside, :3] = self._colours[owner[inside]]
        rgba[inside, 3] = 190
        if self.session.void is not None:
            void = owner >= n
            rgba[void] = VOID_RGBA
            is_graveyard = np.array(
                [c.kind == VOID_GRAVEYARD for c in self.session.void.cells]
            )
            graveyard = void.copy()
            graveyard[void] = is_graveyard[owner[void] - n]
            rgba[graveyard] = GRAVEYARD_RGBA
        if self.highlight is not None:
            hl = inside & self.highlight[np.where(inside, owner, 0)]
            rgba[hl, :3] = (
                0.45 * rgba[hl, :3] + 0.55 * np.array(HIGHLIGHT_RGB)
            ).astype(np.uint8)
            rgba[hl, 3] = 235
        if self.options.show_overlaps:
            rgba[r.self_overlap] = SELF_OVERLAP_RGBA
            rgba[r.leak] = LEAK_RGBA
            rgba[r.overlap] = OVERLAP_RGBA
            if self.last.gap is not None:
                rgba[self.last.gap] = GAP_RGBA
        w = r.window
        self.image.setImage(rgba, autoLevels=False)
        self.image.setRect(
            QRectF(w.u_min, w.v_min, w.u_max - w.u_min, w.v_max - w.v_min)
        )

    def _draw_outline(self) -> None:
        out = self.last
        lines = self.options.lines
        if out.csg_lines is None or lines not in ("csg", "both"):
            self.csg_line_item.setData([], [])
        else:
            self.csg_line_item.setData(*out.csg_lines)
        if out.void_lines is None or lines not in ("csg", "both"):
            self.void_line_item.setData([], [])
        else:
            self.void_line_item.setData(*out.void_lines)
        if out.outline is None or lines not in ("cad", "both"):
            self.outline_item.setData([], [])
        else:
            # with both shown, the CAD outline is amber so the two can be told apart
            colour = "#f59e0b" if lines == "both" else "#111827"
            self.outline_item.setPen(
                pg.mkPen(colour, width=1.5 if lines == "both" else 1)
            )
            self.outline_item.setData(*out.outline)

    def _draw_labels(self) -> None:
        for item in self._label_items:
            self.plot.removeItem(item)
        self._label_items = []
        out = self.last
        for label in out.cell_labels:
            item = pg.TextItem(
                label.text,
                color="#111827",
                anchor=(0.5, 0.5),
                fill=pg.mkBrush(255, 255, 255, 200),
                border=pg.mkPen("#9ca3af"),
            )
            item.setPos(label.u, label.v)
            item.setZValue(10)
            self.plot.addItem(item)
            self._label_items.append(item)
        for label in out.surface_labels:
            item = pg.TextItem(label.text, color="#1d4ed8", anchor=(0.5, 0.5))
            item.setPos(label.u, label.v)
            item.setZValue(11)
            self.plot.addItem(item)
            self._label_items.append(item)

    def _find_overlap_targets(self) -> None:
        self._overlap_targets = []
        self._overlap_next = 0
        r = self.last.result
        errors = r.overlap | r.leak
        if self.last.gap is not None:
            errors = errors | self.last.gap
        if not errors.any():
            return
        from scipy import ndimage

        labelled, n = ndimage.label(errors)
        centres = ndimage.center_of_mass(errors, labelled, range(1, min(n, 500) + 1))
        w = r.window
        self._overlap_targets = [
            (w.u_min + (c + 0.5) * w.du, w.v_min + (row + 0.5) * w.dv)
            for row, c in centres
        ]

    # ------------------------------------------------------------------- mouse

    def _pixel_at(self, scene_pos):
        if self.last is None or self.last.result is None:
            return None
        vb = self.plot.getViewBox()
        if not vb.sceneBoundingRect().contains(scene_pos):
            return None
        p = vb.mapSceneToView(scene_pos)
        w = self.last.result.window
        i = int((p.x() - w.u_min) / w.du)
        j = int((p.y() - w.v_min) / w.dv)
        return p.x(), p.y(), i, j

    def _on_move(self, scene_pos) -> None:
        hit = self._pixel_at(scene_pos)
        if hit is None:
            return
        u, v, i, j = hit
        w = self.last.result.window
        names = {0: ("y", "z"), 1: ("x", "z"), 2: ("x", "y")}[self.axis]
        text = f"{names[0]} = {u:.4g}, {names[1]} = {v:.4g}"
        if 0 <= i < w.nu and 0 <= j < w.nv:
            owner = int(self.last.result.owner[j, i])
            if owner >= 0:
                number = self.session.numbers.get(owner)
                text += f"  ·  cell {number}  ·  {self.session.cell_name(owner)}"
                count = int(self.last.result.count[j, i])
                if count > 1:
                    text += f"  ·  OVERLAP of {count} cells"
            if self.last.result.leak[j, i]:
                text += "  ·  LEAK (CSG outside the CAD bounding box)"
            if self.last.gap is not None and self.last.gap[j, i]:
                text += "  ·  GAP (in no cell, particles would be lost)"
        self.hover.setText(text)

    def _solid_at_pixel(self, i: int, j: int) -> int:
        """Solid drawn at a pixel, -1 for none (or a void cell)."""
        w = self.last.result.window
        if not (0 <= i < w.nu and 0 <= j < w.nv):
            return -1
        owner = int(self.last.result.owner[j, i])
        return owner if 0 <= owner < self.session.n_solids else -1

    def _on_click(self, event) -> None:
        if event.double() or event.button() not in (Qt.LeftButton, Qt.RightButton):
            return
        hit = self._pixel_at(event.scenePos())
        if event.button() == Qt.RightButton:
            index = -1 if hit is None else self._solid_at_pixel(hit[2], hit[3])
            self.context_requested.emit(index, event.screenPos().toPoint())
            return
        if hit is None:
            return
        u, v, i, j = hit
        w = self.last.result.window
        if not (0 <= i < w.nu and 0 <= j < w.nv):
            return
        if event.modifiers() & Qt.ControlModifier:
            index = self._solid_at_pixel(i, j)
            if index >= 0:
                self.selection_requested.emit([index], "toggle")
            return
        point = w.point(u, v)
        solids = self.solids_at(point)
        owner = int(self.last.result.owner[j, i])
        if owner < 0 and solids:
            owner = solids[0]
        self.solid_clicked.emit(owner, {"point": point, "solids": solids})

    def _on_box(self, rect: QRectF, add: bool) -> None:
        if self.last is None or self.last.result is None:
            return
        i0, i1, j0, j1 = pixel_box(rect, self.last.result.window)
        if i0 >= i1 or j0 >= j1:
            return
        owners = np.unique(self.last.result.owner[j0:j1, i0:i1])
        n = self.session.n_solids
        indices = [int(o) for o in owners if 0 <= o < n]
        self.selection_requested.emit(indices, "add" if add else "replace")

    def solids_at(self, point: tuple[float, float, float]) -> list[int]:
        """Every cell whose CSG contains a point (checks all visible split solids
        in leak check mode, otherwise only those whose bounding box holds it)."""
        if self.session is None:
            return []
        x, y, z = (np.array([c]) for c in point)
        out: list[int] = []
        tol = 1e-6
        entries = self.session.entries()
        if self.options.show_void and self.session.void is not None:
            entries = entries + self.session.void_entries()
        for e in entries:
            if (
                self.visible is not None
                and e.solid_index < self.session.n_solids
                and not self.visible[e.solid_index]
            ):
                continue
            if e.solid_index in out:
                continue
            b = e.bbox
            if not (self.options.leak_check and e.check_leak) and not (
                b[0] - tol <= point[0] <= b[1] + tol
                and b[2] - tol <= point[1] <= b[3] + tol
                and b[4] - tol <= point[2] <= b[5] + tol
            ):
                continue
            try:
                if self.evaluator.inside(e.volume, x, y, z)[0]:
                    out.append(e.solid_index)
            except UnsupportedSurfaceError:
                continue
        return out
