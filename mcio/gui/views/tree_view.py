"""The structure tree of the CAD model, with search, decomposition status and a
check box per solid and assembly to show or hide it.

The dot of a solid shows its status. The text of a solid or assembly is red when
any solid at or below it failed, otherwise black while any has not been run yet,
and green once all of them have converted.
"""

from __future__ import annotations

from PySide6.QtCore import (
    QItemSelection,
    QItemSelectionModel,
    QSortFilterProxyModel,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QStandardItem,
    QStandardItemModel,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QTreeView,
    QVBoxLayout,
    QWidget,
)

from ..session import STATUS_FAILED, STATUS_PENDING, Session
from ..style import STATUS_COLOURS, dot_icon
from ..tree import TreeNode

SOLID_ROLE = Qt.UserRole + 1
NODE_ROLE = Qt.UserRole + 2

TEXT_CONVERTED = QColor("#15803d")
TEXT_FAILED = QColor("#b91c1c")


class StructureTree(QWidget):
    """Tree of the assembly nodes and solids.

    Signals
    -------
    selection_changed(list)
        Solid indices of the selected items (an assembly node selects all the
        solids below it).
    visibility_changed(object)
        Solid indices ticked to show, None when all of them are, after the user
        ticks or unticks a check box.
    """

    selection_changed = Signal(list)
    visibility_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)

        title = QLabel("Structure")
        title.setObjectName("panelTitle")
        layout.addWidget(title)

        self.search = QLineEdit()
        self.search.setPlaceholderText("Search solids and assemblies…")
        self.search.setClearButtonEnabled(True)
        layout.addWidget(self.search)

        self.model = QStandardItemModel(self)
        self.proxy = QSortFilterProxyModel(self)
        self.proxy.setSourceModel(self.model)
        self.proxy.setFilterCaseSensitivity(Qt.CaseInsensitive)
        self.proxy.setRecursiveFilteringEnabled(True)
        self.proxy.setAutoAcceptChildRows(True)

        self.view = QTreeView()
        self.view.setModel(self.proxy)
        self.view.setHeaderHidden(True)
        self.view.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.view.setUniformRowHeights(True)
        # scroll sideways rather than cut long names short
        self.view.header().setStretchLastSection(False)
        self.view.header().setSectionResizeMode(0, QHeaderView.Interactive)
        self.view.setTextElideMode(Qt.ElideNone)
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.view.expanded.connect(lambda _: self._fit_column())
        self.view.collapsed.connect(lambda _: self._fit_column())
        self.view.setContextMenuPolicy(Qt.CustomContextMenu)
        self.view.customContextMenuRequested.connect(self._context_menu)
        layout.addWidget(self.view, 1)

        self.footer = QLabel("")
        self.footer.setStyleSheet("color: #6b7280; background: transparent;")
        layout.addWidget(self.footer)

        self.search.textChanged.connect(self._filter)
        self.model.itemChanged.connect(self._on_item_changed)
        self._updating_checks = False
        self.view.selectionModel().selectionChanged.connect(self._on_selection)

        self._items: dict[int, QStandardItem] = {}
        self._icons = {status: dot_icon(rgb) for status, rgb in STATUS_COLOURS.items()}
        self._menu_actions: list[QAction | None] = []
        self._session: Session | None = None
        self._blocked = False

    # ----------------------------------------------------------------- building

    def set_session(self, session: Session) -> None:
        """Show the tree of a session."""
        self._session = session
        self.model.clear()
        self._items.clear()
        root_item = self.model.invisibleRootItem()
        self._add_node(root_item, session.tree, top=True)
        self.view.expandToDepth(1)
        self.footer.setText(f"{session.n_solids} solids")
        self.update_status()
        self._fit_column()

    def _fit_column(self) -> None:
        """Make the column as wide as the longest shown name (at least the panel)."""
        self.view.resizeColumnToContents(0)
        width = max(self.view.columnWidth(0), self.view.viewport().width())
        self.view.setColumnWidth(0, width)

    def _add_node(
        self, parent_item: QStandardItem, node: TreeNode, top: bool = False
    ) -> None:
        if top:
            item = QStandardItem(f"{node.name}  ({node.count()})")
            item.setData(-1, SOLID_ROLE)
            item.setData(node, NODE_ROLE)
            item.setEditable(False)
            item.setCheckable(True)
            item.setCheckState(Qt.Checked)
            parent_item.appendRow(item)
            parent_item = item
            nodes = node.children
        else:
            nodes = node.children
        # build the rows of each level iteratively, which is much quicker than
        # appending one row at a time to a large model
        stack = [(parent_item, nodes)]
        while stack:
            parent, children = stack.pop()
            rows = []
            for child in children:
                if child.is_solid:
                    item = QStandardItem(child.name)
                    item.setData(child.solid_index, SOLID_ROLE)
                    self._items[child.solid_index] = item
                else:
                    item = QStandardItem(f"{child.name}  ({child.count()})")
                    item.setData(-1, SOLID_ROLE)
                    item.setData(child, NODE_ROLE)
                    stack.append((item, child.children))
                item.setEditable(False)
                item.setCheckable(True)
                item.setCheckState(Qt.Checked)
                rows.append(item)
            if rows:
                parent.appendRows(rows)

    def update_status(self, indices: list[int] | None = None) -> None:
        """Update the status icons of some (or all) solids, and the text colours
        of the tree."""
        if self._session is None:
            return
        self._updating_checks = True
        try:
            self._update_status_items(indices)
            self._refresh_nodes()
        finally:
            self._updating_checks = False

    def _update_status_items(self, indices) -> None:
        indices = self._items.keys() if indices is None else indices
        for i in indices:
            item = self._items.get(i)
            if item is not None:
                status = self._session.status(i)
                item.setIcon(self._icons[status])
                result = self._session.results.get(i)
                number = self._session.numbers.get(i)
                tip = f"{self._session.solids[i].name}\nstatus: {status}"
                materials = getattr(self._session, "materials", None)
                if materials is not None and materials.assigned:
                    tip += f"\nmaterial: {materials.label_of(i)}"
                if number is not None:
                    tip += f"\ncell {number}"
                if result is not None and result.error:
                    tip += f"\n{result.error.splitlines()[0][:200]}"
                item.setToolTip(tip)

    # ------------------------------------------------------- visibility, colours

    def _top_items(self) -> list[QStandardItem]:
        root = self.model.invisibleRootItem()
        return [root.child(r) for r in range(root.rowCount())]

    def _refresh_nodes(self) -> None:
        """Set the check state of each assembly from its solids, and the text
        colour of every item from the status of its solids."""
        session = self._session
        converted_states = {STATUS_PENDING, STATUS_FAILED}

        def visit(item: QStandardItem) -> tuple[int, int, int, int]:
            solid = item.data(SOLID_ROLE)
            if solid is not None and solid >= 0:
                status = session.status(int(solid))
                total = 1
                converted = int(status not in converted_states)
                failed = int(status == STATUS_FAILED)
                checked = int(item.checkState() == Qt.Checked)
            else:
                total = converted = failed = checked = 0
                for r in range(item.rowCount()):
                    t, c, f, k = visit(item.child(r))
                    total, converted, failed = total + t, converted + c, failed + f
                    checked += k
                if checked == total:
                    state = Qt.Checked
                elif checked == 0:
                    state = Qt.Unchecked
                else:
                    state = Qt.PartiallyChecked
                if item.checkState() != state:
                    item.setCheckState(state)
            # a failure anywhere below shows first, then anything not yet run
            if failed:
                colour = TEXT_FAILED
            elif total and converted == total:
                colour = TEXT_CONVERTED
            else:
                colour = None
            current = item.data(Qt.ForegroundRole)
            if colour is None:
                if current is not None:
                    item.setData(None, Qt.ForegroundRole)
            elif current is None or QBrush(current).color() != colour:
                item.setForeground(QBrush(colour))
            return total, converted, failed, checked

        for item in self._top_items():
            visit(item)

    def _on_item_changed(self, item: QStandardItem) -> None:
        """The user ticked or unticked an item: apply it to every solid below."""
        if self._updating_checks or self._session is None:
            return
        state = item.checkState()
        if state == Qt.PartiallyChecked:
            return
        self._updating_checks = True
        try:
            stack = [item]
            while stack:
                node = stack.pop()
                if node.checkState() != state:
                    node.setCheckState(state)
                stack.extend(node.child(r) for r in range(node.rowCount()))
            self._refresh_nodes()
        finally:
            self._updating_checks = False
        self.visibility_changed.emit(self.visible_indices())

    def visible_indices(self) -> list[int] | None:
        """Solids ticked to show, None when all of them are."""
        shown = [
            i for i, item in self._items.items() if item.checkState() == Qt.Checked
        ]
        return None if len(shown) == len(self._items) else sorted(shown)

    def set_visible(self, indices: list[int] | None) -> None:
        """Tick the solids shown (None ticks all), without emitting
        ``visibility_changed``."""
        shown = None if indices is None else set(indices)
        self._updating_checks = True
        try:
            for i, item in self._items.items():
                state = Qt.Checked if shown is None or i in shown else Qt.Unchecked
                if item.checkState() != state:
                    item.setCheckState(state)
            self._refresh_nodes()
        finally:
            self._updating_checks = False

    # ---------------------------------------------------------------- selection

    def set_context_actions(self, actions: list[QAction | None]) -> None:
        """Actions of the right click menu (None adds a separator)."""
        self._menu_actions = actions

    def _context_menu(self, pos) -> None:
        if not self._menu_actions:
            return
        menu = QMenu(self)
        for action in self._menu_actions:
            if action is None:
                menu.addSeparator()
            elif isinstance(action, QAction):
                menu.addAction(action)
            else:
                menu.addMenu(action)
        menu.exec(self.view.viewport().mapToGlobal(pos))

    def _filter(self, text: str) -> None:
        # hiding rows deselects them in the view, which is not a new selection
        self._blocked = True
        try:
            self.proxy.setFilterFixedString(text)
        finally:
            self._blocked = False
        if text:
            self.view.expandAll()
        self._fit_column()

    def selected_indices(self) -> list[int]:
        """Solid indices of the current selection."""
        out: set[int] = set()
        for proxy_index in self.view.selectionModel().selectedIndexes():
            index = self.proxy.mapToSource(proxy_index)
            item = self.model.itemFromIndex(index)
            if item is None:
                continue
            solid = item.data(SOLID_ROLE)
            if solid is not None and solid >= 0:
                out.add(int(solid))
            else:
                node = item.data(NODE_ROLE)
                if node is not None:
                    out.update(node.solid_indices())
        return sorted(out)

    def selected_labels(self) -> list[str]:
        """Names of the selected solids and assemblies, as the tally json labels
        them (each once, in tree order)."""
        labels: list[str] = []
        for proxy_index in self.view.selectionModel().selectedRows(0):
            item = self.model.itemFromIndex(self.proxy.mapToSource(proxy_index))
            if item is None:
                continue
            node = item.data(NODE_ROLE)
            name = node.name if node is not None else item.text()
            if name and name not in labels:
                labels.append(name)
        return labels

    def _on_selection(self, *_) -> None:
        if not self._blocked:
            self.selection_changed.emit(self.selected_indices())

    def reveal(self, indices: list[int]) -> None:
        """Show solids in the tree: clear a search hiding them, open the
        assemblies above them and scroll to the first."""
        items = [self._items[i] for i in indices if i in self._items]
        if not items:
            return
        if any(not self.proxy.mapFromSource(item.index()).isValid() for item in items):
            self.search.clear()
        for item in items:
            parent = self.proxy.mapFromSource(item.index()).parent()
            while parent.isValid():
                self.view.expand(parent)
                parent = parent.parent()
        first = self.proxy.mapFromSource(items[0].index())
        self.view.scrollTo(first, QAbstractItemView.PositionAtCenter)
        self.view.setFocus()
        self._fit_column()

    def select_solids(self, indices: list[int], emit: bool = True) -> None:
        """Select solids in the tree and scroll to the first."""
        selection = QItemSelection()
        first = None
        for i in indices:
            item = self._items.get(i)
            if item is None:
                continue
            proxy_index = self.proxy.mapFromSource(item.index())
            if not proxy_index.isValid():
                continue
            selection.select(proxy_index, proxy_index)
            if first is None:
                first = proxy_index
        self._blocked = not emit
        try:
            self.view.selectionModel().select(
                selection, QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows
            )
        finally:
            self._blocked = False
        if first is not None:
            self.view.scrollTo(first)
        if emit:
            self.selection_changed.emit(sorted(set(indices)))
