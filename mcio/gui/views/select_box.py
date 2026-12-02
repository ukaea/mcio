"""A pyqtgraph view box which selects with Shift + drag, keeping the normal pan
(drag) and zoom (wheel, right drag) of the 2D views."""

from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtCore import QRectF, Qt, Signal


class SelectViewBox(pg.ViewBox):
    """View box with box selection.

    Signals
    -------
    box_selected(QRectF, bool)
        The box dragged (in view coordinates) and whether Ctrl was held, which
        adds to the selection rather than replacing it.
    """

    box_selected = Signal(object, bool)

    def mouseDragEvent(self, ev, axis=None) -> None:
        if ev.button() == Qt.LeftButton and ev.modifiers() & Qt.ShiftModifier:
            ev.accept()
            start, end = ev.buttonDownPos(), ev.pos()
            if ev.isFinish():
                self.rbScaleBox.hide()
                rect = QRectF(self.mapToView(start), self.mapToView(end)).normalized()
                add = bool(ev.modifiers() & Qt.ControlModifier)
                self.box_selected.emit(rect, add)
            else:
                self.updateScaleBox(start, end)
            return
        super().mouseDragEvent(ev, axis)


def pixel_box(rect: QRectF, window) -> tuple[int, int, int, int]:
    """Pixel index range (i0, i1, j0, j1) of a slice window inside a rectangle."""
    i0 = int(max((rect.left() - window.u_min) / window.du, 0))
    i1 = int(min((rect.right() - window.u_min) / window.du + 1, window.nu))
    j0 = int(max((rect.top() - window.v_min) / window.dv, 0))
    j1 = int(min((rect.bottom() - window.v_min) / window.dv + 1, window.nv))
    return i0, i1, j0, j1
