"""The middle panel: the CAD in 3D, or as a 2D slice on the same plane as the CSG
slice, switched with the buttons in its header."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..slice import AXIS_NAMES
from .cad_slice_view import CadSliceView
from .cad_view import CadView

MODE_3D = "3d"
MODE_2D = "2d"


class CadPanel(QWidget):
    """The CAD panel, holding the 3D view and the 2D slice view.

    Signals
    -------
    mode_changed(str)
        ``MODE_3D`` or ``MODE_2D``.
    """

    mode_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel("CAD")
        self.title.setObjectName("panelTitle")
        header.addWidget(self.title)
        header.addStretch(1)
        self._buttons = QButtonGroup(self)
        self._buttons.setExclusive(True)
        self.button_3d = self._mode_button("3D", "The CAD in 3D")
        self.button_2d = self._mode_button(
            "2D slice", "The CAD on the slice plane, next to the CSG slice"
        )
        header.addWidget(self.button_3d)
        header.addWidget(self.button_2d)
        layout.addLayout(header)

        self.view_3d = CadView()
        self.view_2d = CadSliceView()
        self.stack = QStackedWidget()
        self.stack.addWidget(self.view_3d)
        self.stack.addWidget(self.view_2d)
        layout.addWidget(self.stack, 1)

        self.button_3d.setChecked(True)
        self.button_3d.clicked.connect(lambda: self.set_mode(MODE_3D))
        self.button_2d.clicked.connect(lambda: self.set_mode(MODE_2D))
        self.mode = MODE_3D

    def _mode_button(self, text: str, tooltip: str) -> QToolButton:
        button = QToolButton()
        button.setText(text)
        button.setToolTip(tooltip)
        button.setCheckable(True)
        button.setObjectName("modeButton")
        self._buttons.addButton(button)
        return button

    def set_mode(self, mode: str) -> None:
        """Show the 3D view (``MODE_3D``) or the 2D slice (``MODE_2D``)."""
        self.mode = mode
        is_2d = mode == MODE_2D
        self.button_2d.setChecked(is_2d)
        self.button_3d.setChecked(not is_2d)
        self.stack.setCurrentWidget(self.view_2d if is_2d else self.view_3d)
        self.update_title()
        self.mode_changed.emit(mode)

    def update_title(self) -> None:
        if self.mode == MODE_2D:
            v = self.view_2d
            self.title.setText(f"CAD  ·  {AXIS_NAMES[v.axis]} = {v.offset:.4g}")
        else:
            self.title.setText("CAD")
