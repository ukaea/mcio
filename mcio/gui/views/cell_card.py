"""The MCNP cell card of the selected solids (or of a void cell), shown under the
structure tree, with their surface cards if wanted."""

from __future__ import annotations

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..csgeval import unique_surfaces
from ..session import Session

MAX_CELLS = 50
MAX_SURFACES = 500


def _card(item) -> str:
    """MCNP card text of a cell or surface, or the error making it."""
    try:
        return item.mcnp_card.as_string.rstrip()
    except Exception as e:  # noqa: BLE001 - shown in place of the card
        return f"c could not write the card: {type(e).__name__}: {e}"


class CellCardView(QWidget):
    """Read only text box with the MCNP cards of the selection."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 6)
        layout.setSpacing(4)

        header = QHBoxLayout()
        title = QLabel("MCNP cell")
        title.setObjectName("panelTitle")
        header.addWidget(title)
        header.addStretch(1)
        self.with_surfaces = QCheckBox("Surfaces")
        self.with_surfaces.setToolTip("Also show the surface cards of the cells")
        self.with_surfaces.toggled.connect(lambda _: self._refresh())
        header.addWidget(self.with_surfaces)
        self.with_materials = QCheckBox("Materials")
        self.with_materials.setToolTip("Also show the material cards of the cells")
        self.with_materials.toggled.connect(lambda _: self._refresh())
        header.addWidget(self.with_materials)
        layout.addLayout(header)

        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.text.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.text.setPlaceholderText(
            "Select a decomposed solid to see its MCNP cell card"
        )
        layout.addWidget(self.text, 1)

        self._session: Session | None = None
        self._indices: list[int] = []

    def show_cells(self, session: Session | None, indices: list[int]) -> None:
        """Show the cards of some cells (solid indices, or void cell indices)."""
        self._session = session
        self._indices = list(indices)
        self._refresh()

    def _refresh(self) -> None:
        session = self._session
        if session is None or not self._indices:
            self.text.clear()
            return
        cells = []
        lines = []
        pending = 0
        for index in self._indices:
            if session.is_void(index):
                cells.append(session.void_cell(index).cell)
                continue
            result = session.results.get(index)
            if result is None or result.cell is None:
                pending += 1
                continue
            cells.append(result.cell)
        if not cells:
            what = "is" if len(self._indices) == 1 else "are"
            state = "not decomposed" if pending else "without a cell"
            self.text.setPlainText(f"c the selection {what} {state} yet")
            return
        for cell in cells[:MAX_CELLS]:
            lines.append(_card(cell))
        if len(cells) > MAX_CELLS:
            lines.append(f"c ... and {len(cells) - MAX_CELLS} more cells")
        if pending:
            lines.append(f"c {pending} selected solids are not decomposed")
        if self.with_surfaces.isChecked():
            surfaces = {}
            for cell in cells[:MAX_CELLS]:
                for s in unique_surfaces(cell.volume):
                    surfaces[id(s)] = s
            ordered = sorted(surfaces.values(), key=lambda s: s.number or 0)
            lines.append("")
            lines.extend(_card(s) for s in ordered[:MAX_SURFACES])
            if len(ordered) > MAX_SURFACES:
                lines.append(f"c ... and {len(ordered) - MAX_SURFACES} more surfaces")
        if self.with_materials.isChecked():
            materials = {}
            for cell in cells[:MAX_CELLS]:
                if cell.material is not None:
                    materials[id(cell.material)] = cell.material
            lines.append("")
            if not materials:
                lines.append("c the cells are void")
            for material in sorted(materials.values(), key=lambda m: m.number or 0):
                lines.append(_card(material))
        self.text.setPlainText("\n".join(lines))
