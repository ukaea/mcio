"""Look of the GUI: colours, the Qt style sheet and the ribbon icons."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap

RESOURCES = (Path(__file__).resolve().parent / "resources").as_posix()

ACCENT = "#2563eb"
ACCENT_DARK = "#1d4ed8"
SURFACE = "#ffffff"
BACKGROUND = "#f3f5f8"
BORDER = "#d9dee7"
TEXT = "#1f2937"
TEXT_MUTED = "#6b7280"

# colours of the decomposition status of a solid
STATUS_COLOURS: dict[str, tuple[int, int, int]] = {
    "pending": (176, 182, 191),
    "ok": (34, 160, 90),
    "retried": (234, 179, 8),
    "volume mismatch": (249, 115, 22),
    "failed": (220, 38, 38),
}

# colours of the errors on the CSG slice (r, g, b, a)
OVERLAP_RGBA = (230, 0, 0, 255)
LEAK_RGBA = (220, 0, 220, 255)
SELF_OVERLAP_RGBA = (255, 140, 0, 230)
HIGHLIGHT_RGB = (255, 212, 0)
# void cells, the graveyard, and points in no cell (lost particles) on the slice
VOID_RGBA = (148, 163, 184, 70)
GRAVEYARD_RGBA = (71, 85, 105, 110)
GAP_RGBA = (0, 190, 230, 255)

STYLE_SHEET = f"""
QToolButton#modeButton {{
    padding: 3px 10px;
    border: 1px solid {BORDER};
    border-radius: 4px;
    background: {SURFACE};
}}
QToolButton#modeButton:checked {{
    background: {ACCENT};
    color: white;
    border-color: {ACCENT};
}}
QMainWindow, QWidget {{
    background: {BACKGROUND};
    color: {TEXT};
    font-family: "Segoe UI", "Inter", "Helvetica Neue", Arial, sans-serif;
    font-size: 9pt;
}}
QTabWidget#ribbon::pane {{
    background: {SURFACE};
    border: none;
    border-bottom: 1px solid {BORDER};
}}
QTabWidget#ribbon > QTabBar::tab {{
    background: transparent;
    color: {TEXT_MUTED};
    padding: 6px 16px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 600;
}}
QTabWidget#ribbon > QTabBar::tab:selected {{
    color: {ACCENT};
    border-bottom: 2px solid {ACCENT};
}}
QTabWidget#ribbon > QTabBar::tab:hover {{
    color: {TEXT};
}}
QWidget#ribbonPage, QFrame#ribbonGroup {{
    background: {SURFACE};
}}
QFrame#ribbonGroup {{
    border-right: 1px solid {BORDER};
}}
QLabel#ribbonGroupTitle {{
    color: {TEXT_MUTED};
    font-size: 8pt;
    background: transparent;
}}
QToolButton {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 3px 6px;
}}
QToolButton:hover {{
    background: #eef3fd;
    border: 1px solid #c7d6f8;
}}
QToolButton:checked {{
    background: #dbe7fd;
    border: 1px solid {ACCENT};
}}
QToolButton:disabled {{
    color: #a0a7b4;
}}
QFrame#panel {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 8px;
}}
QLabel#panelTitle {{
    font-weight: 600;
    color: {TEXT};
    background: transparent;
    padding: 2px 4px;
}}
QTreeView, QPlainTextEdit, QTextBrowser, QTableWidget {{
    background: {SURFACE};
    border: none;
    selection-background-color: #dbe7fd;
    selection-color: {TEXT};
}}
QTreeView::item {{
    padding: 1px 0px;
}}
QTreeView::indicator {{
    width: 12px;
    height: 12px;
    border: 1px solid #94a3b8;
    border-radius: 3px;
    background: {SURFACE};
}}
QTreeView::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
    image: url({RESOURCES}/check.svg);
}}
QTreeView::indicator:indeterminate {{
    background: #93b4f5;
    border-color: {ACCENT};
    image: url({RESOURCES}/partial.svg);
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 5px;
    padding: 2px 6px;
    min-height: 20px;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1px solid {ACCENT};
}}
QSplitter::handle {{
    background: {BACKGROUND};
}}
QStatusBar {{
    background: {SURFACE};
    border-top: 1px solid {BORDER};
}}
QProgressBar {{
    border: 1px solid {BORDER};
    border-radius: 5px;
    background: {SURFACE};
    text-align: center;
    max-height: 14px;
}}
QProgressBar::chunk {{
    background: {ACCENT};
    border-radius: 4px;
}}
QTabWidget#bottomTabs::pane {{
    border: 1px solid {BORDER};
    border-radius: 6px;
    background: {SURFACE};
}}
QPushButton {{
    background: {ACCENT};
    color: white;
    border: none;
    border-radius: 5px;
    padding: 5px 14px;
}}
QPushButton:hover {{
    background: {ACCENT_DARK};
}}
QPushButton#secondary {{
    background: {SURFACE};
    color: {TEXT};
    border: 1px solid {BORDER};
}}
QHeaderView::section {{
    background: {BACKGROUND};
    border: none;
    border-bottom: 1px solid {BORDER};
    padding: 4px;
}}
"""


def glyph_icon(glyph: str, colour: str = ACCENT, size: int = 64) -> QIcon:
    """A rounded square icon with a white glyph."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(colour))
    margin = size * 0.06
    painter.drawRoundedRect(
        QRectF(margin, margin, size - 2 * margin, size - 2 * margin),
        size * 0.22,
        size * 0.22,
    )
    font = QFont("Segoe UI Symbol")
    font.setPixelSize(int(size * (0.5 if len(glyph) == 1 else 0.34)))
    font.setBold(True)
    painter.setFont(font)
    painter.setPen(QColor("white"))
    painter.drawText(QRectF(0, 0, size, size), Qt.AlignCenter, glyph)
    painter.end()
    return QIcon(pixmap)


def dot_icon(rgb: tuple[int, int, int], size: int = 12) -> QIcon:
    """A small filled circle, for the status of a solid in the tree."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(*rgb))
    painter.drawEllipse(QRectF(1.5, 1.5, size - 3, size - 3))
    painter.end()
    return QIcon(pixmap)
