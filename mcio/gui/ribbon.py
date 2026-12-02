"""A ribbon tool bar: tabs of titled groups of large buttons and small controls."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class RibbonGroup(QFrame):
    """A titled group of controls on a ribbon page.

    Large buttons are laid out left to right; small widgets are stacked in
    columns of up to three rows.
    """

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ribbonGroup")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 4, 6, 2)
        outer.setSpacing(2)
        self._row = QHBoxLayout()
        self._row.setSpacing(2)
        outer.addLayout(self._row, 1)
        label = QLabel(title)
        label.setObjectName("ribbonGroupTitle")
        label.setAlignment(Qt.AlignCenter)
        outer.addWidget(label)
        self._grid: QGridLayout | None = None
        self._grid_items = 0

    def add_button(
        self,
        text: str,
        icon: QIcon | None = None,
        callback: Callable[[], None] | None = None,
        tooltip: str = "",
        checkable: bool = False,
        checked: bool = False,
    ) -> QToolButton:
        """Add a large button with its text under the icon."""
        button = QToolButton()
        button.setText(text)
        if icon is not None:
            button.setIcon(icon)
        button.setIconSize(QSize(28, 28))
        button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        button.setMinimumWidth(58)
        button.setMinimumHeight(74)
        button.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        button.setToolTip(tooltip or text)
        button.setCheckable(checkable)
        if checkable:
            button.setChecked(checked)
        if callback is not None:
            if checkable:
                button.toggled.connect(lambda _=False: callback())
            else:
                button.clicked.connect(lambda _=False: callback())
        self._grid = None
        self._row.addWidget(button)
        return button

    def add_small(self, widget: QWidget, label: str | None = None) -> QWidget:
        """Add a small widget (with an optional label) in a column of rows."""
        if self._grid is None or self._grid_items >= 3:
            container = QWidget()
            self._grid = QGridLayout(container)
            self._grid.setContentsMargins(2, 0, 2, 0)
            self._grid.setVerticalSpacing(2)
            self._grid.setHorizontalSpacing(4)
            self._grid_items = 0
            self._row.addWidget(container)
        if label:
            text = QLabel(label)
            text.setStyleSheet("background: transparent;")
            self._grid.addWidget(text, self._grid_items, 0)
            self._grid.addWidget(widget, self._grid_items, 1)
        else:
            self._grid.addWidget(widget, self._grid_items, 0, 1, 2)
        self._grid_items += 1
        return widget


class RibbonPage(QWidget):
    """One tab of the ribbon."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ribbonPage")
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(4, 2, 4, 2)
        self._layout.setSpacing(0)
        self._layout.addStretch(1)

    def add_group(self, title: str) -> RibbonGroup:
        group = RibbonGroup(title)
        self._layout.insertWidget(self._layout.count() - 1, group)
        return group


class Ribbon(QTabWidget):
    """The ribbon: a tab widget of pages."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ribbon")
        self.setDocumentMode(True)
        self.setFixedHeight(138)

    def add_page(self, title: str) -> RibbonPage:
        page = RibbonPage()
        self.addTab(page, title)
        return page
