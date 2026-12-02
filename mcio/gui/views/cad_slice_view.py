"""2D view of the CAD on the slice plane: each solid's section filled in its
colour, from the mesh, in the same style as the CSG slice. Where solids overlap
in the CAD itself the pixels are red.

The slice is filled in a background thread whenever the plane, the view or the
options change; a newer request makes an older one stop early.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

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

from ..cadslice import CadSliceResult, rasterise_mesh
from ..session import Session
from ..slice import SliceWindow
from ..style import HIGHLIGHT_RGB, OVERLAP_RGBA
from .select_box import SelectViewBox, pixel_box
from .tally_slice import TallySliceLines


@dataclass
class _Output:
    generation: int
    result: CadSliceResult | None
    seconds: float = 0.0
    error: str | None = None


class _Signals(QObject):
    done = Signal(object)


class _Job(QRunnable):
    def __init__(self, view: CadSliceView, generation: int, window: SliceWindow):
        super().__init__()
        self.view = view
        self.generation = generation
        self.window = window
        self.signals = _Signals()
        self.session = view.session
        self.visible = None if view.visible is None else view.visible.copy()

    def cancelled(self) -> bool:
        return self.view.generation != self.generation

    def run(self) -> None:
        t0 = time.time()
        out = _Output(self.generation, None)
        try:
            mesh = self.session.mesh
            out.result = rasterise_mesh(
                mesh.vertices,
                mesh.solid_ids,
                self.window,
                self.visible,
                solid_bboxes=self.view.solid_bboxes,
                cancelled=self.cancelled,
            )
        except Exception as e:  # noqa: BLE001 - shown in the status line
            out.error = f"{type(e).__name__}: {e}"
        out.seconds = time.time() - t0
        self.signals.done.emit(out)


class CadSliceView(QWidget):
    """The 2D CAD slice view.

    Signals
    -------
    solid_picked(int)
        Solid index of a solid clicked in the view.
    status(str)
        A one line summary of the last render.
    selection_requested(list, str)
        Solids to select: Ctrl + click toggles one ("toggle"), Shift + drag
        selects those in a box ("replace", or "add" with Ctrl too).
    context_requested(int, QPoint)
        Right click: the solid clicked (-1 for none) and the screen position.
    """

    solid_picked = Signal(int)
    selection_requested = Signal(list, str)
    context_requested = Signal(int, object)
    status = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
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
        self.plot.addItem(self.image)
        # mesh tallies cut by the slice plane
        self.tally_lines = TallySliceLines(self.plot)

        self.session: Session | None = None
        self.solid_bboxes: np.ndarray | None = None
        self.visible: np.ndarray | None = None
        self.highlight: np.ndarray | None = None
        self.show_overlaps = True
        self.quality = 1.0
        self.axis = 2
        self.offset = 0.0
        self.generation = 0
        self.last: _Output | None = None
        self._colours: np.ndarray | None = None
        self._pool = QThreadPool.globalInstance()
        self._jobs: list[_Job] = []

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._start_render)
        self.plot.getViewBox().sigRangeChanged.connect(lambda *_: self.request_render())
        self.plot.scene().sigMouseClicked.connect(self._on_click)
        self.plot.scene().sigMouseMoved.connect(self._on_move)

    # -------------------------------------------------------------- configuring

    def set_session(self, session: Session, colours: np.ndarray) -> None:
        self.session = session
        self.solid_bboxes = np.array([s.bbox for s in session.solids], dtype=float)
        self._colours = colours
        self.visible = None
        self.highlight = None
        self.last = None
        self.image.clear()

    def set_colours(self, colours: np.ndarray) -> None:
        self._colours = colours
        self._redraw_image()

    def set_plane(self, axis: int, offset: float) -> None:
        self.axis, self.offset = axis, offset
        names = {0: ("y", "z"), 1: ("x", "z"), 2: ("x", "y")}[axis]
        self.plot.setLabel("bottom", names[0])
        self.plot.setLabel("left", names[1])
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

    def set_options(self, show_overlaps: bool, quality: float) -> None:
        self.show_overlaps = show_overlaps
        self.quality = quality
        self.request_render(now=True)

    # ---------------------------------------------------------------- rendering

    def request_render(self, now: bool = False) -> None:
        if self.session is None or not self.isVisible():
            return
        self.generation += 1
        self._timer.start(10 if now else 150)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.request_render(now=True)

    def _window(self) -> SliceWindow:
        (x0, x1), (y0, y1) = self.plot.getViewBox().viewRange()
        width = max(self.plot.width(), 100)
        height = max(self.plot.height(), 100)
        nu = int(min(width * self.quality, 1600))
        nv = int(min(height * self.quality, 1600))
        d = max((x1 - x0) / nu, (y1 - y0) / nv)
        nu = max(int((x1 - x0) / d), 1)
        nv = max(int((y1 - y0) / d), 1)
        return SliceWindow(
            self.axis, self.offset, x0, x0 + nu * d, y0, y0 + nv * d, nu, nv
        )

    def _start_render(self) -> None:
        if self.session is None:
            return
        self.generation += 1
        job = _Job(self, self.generation, self._window())
        job.signals.done.connect(self._on_done)
        self._jobs.append(job)
        self._pool.start(job)

    def _on_done(self, out: _Output) -> None:
        self._jobs = [j for j in self._jobs if j.generation != out.generation]
        if out.generation != self.generation:
            return
        if out.error:
            self.status.emit(f"CAD slice failed - {out.error}")
            return
        self.last = out
        self._redraw_image()
        r = out.result
        n_solids = len(np.unique(r.owner[r.owner >= 0]))
        msg = f"CAD slice: {n_solids} solids in {out.seconds:.2f} s"
        n_overlap = int(r.overlap.sum())
        if n_overlap:
            msg += f" - {n_overlap} px where the CAD solids overlap"
        self.status.emit(msg)

    def _redraw_image(self) -> None:
        if self.last is None or self.last.result is None or self._colours is None:
            return
        r = self.last.result
        owner = r.owner
        rgba = np.zeros(owner.shape + (4,), dtype=np.uint8)
        inside = owner >= 0
        rgba[inside, :3] = self._colours[owner[inside]]
        rgba[inside, 3] = 210
        if self.highlight is not None:
            hl = inside & self.highlight[np.where(inside, owner, 0)]
            rgba[hl, :3] = (
                0.45 * rgba[hl, :3] + 0.55 * np.array(HIGHLIGHT_RGB)
            ).astype(np.uint8)
            rgba[hl, 3] = 240
        overlap = r.overlap
        if self.show_overlaps:
            rgba[overlap] = OVERLAP_RGBA
        else:
            rgba[overlap] = (120, 120, 120, 210)
        w = r.window
        self.image.setImage(rgba, autoLevels=False)
        self.image.setRect(
            QRectF(w.u_min, w.v_min, w.u_max - w.u_min, w.v_max - w.v_min)
        )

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
        if not (0 <= i < w.nu and 0 <= j < w.nv):
            return None
        return p.x(), p.y(), i, j

    def _solids_at(self, i: int, j: int) -> list[int]:
        r = self.last.result
        owner = int(r.owner[j, i])
        if owner >= 0:
            return [owner]
        if owner == -2:
            return r.solids_at(i, j)
        return []

    def _on_move(self, scene_pos) -> None:
        hit = self._pixel_at(scene_pos)
        if hit is None:
            return
        u, v, i, j = hit
        names = {0: ("y", "z"), 1: ("x", "z"), 2: ("x", "y")}[self.axis]
        text = f"{names[0]} = {u:.4g}, {names[1]} = {v:.4g}"
        solids = self._solids_at(i, j)
        if len(solids) == 1:
            text += f"  ·  {self.session.solids[solids[0]].name}"
        elif solids:
            text += "  ·  CAD OVERLAP of " + ", ".join(
                self.session.solids[s].name for s in solids[:4]
            )
        self.hover.setText(text)

    def _on_click(self, event) -> None:
        if event.double() or event.button() not in (Qt.LeftButton, Qt.RightButton):
            return
        hit = self._pixel_at(event.scenePos())
        solids = [] if hit is None else self._solids_at(hit[2], hit[3])
        if event.button() == Qt.RightButton:
            index = solids[0] if solids else -1
            self.context_requested.emit(index, event.screenPos().toPoint())
            return
        if not solids:
            return
        if event.modifiers() & Qt.ControlModifier:
            self.selection_requested.emit(solids[:1], "toggle")
        else:
            self.solid_picked.emit(solids[0])

    def _on_box(self, rect: QRectF, add: bool) -> None:
        if self.last is None or self.last.result is None:
            return
        r = self.last.result
        i0, i1, j0, j1 = pixel_box(rect, r.window)
        if i0 >= i1 or j0 >= j1 or not r.spans:
            return
        rows, c0, c1, sid = r.spans
        inside = (rows >= j0) & (rows < j1) & (c0 < i1) & (c1 > i0)
        indices = sorted({int(s) for s in sid[inside]})
        self.selection_requested.emit(indices, "add" if add else "replace")
