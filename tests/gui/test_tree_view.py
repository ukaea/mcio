"""unittest: the structure tree's check boxes (show and hide) and its text colours
from the conversion status, with a made-up session."""

import unittest

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from mcio.gui.session import STATUS_FAILED, STATUS_OK, STATUS_PENDING, SolidInfo
from mcio.gui.tree import build_tree
from mcio.gui.views.tree_view import (
    TEXT_CONVERTED,
    TEXT_FAILED,
    StructureTree,
)


class FakeSession:
    """The parts of a Session the tree uses."""

    def __init__(self, structures):
        self.solids = [
            SolidInfo(i, s[-1], s, None, None) for i, s in enumerate(structures)
        ]
        self.tree = build_tree(structures, "model")
        self.n_solids = len(structures)
        self.statuses = {}
        self.results = {}
        self.numbers = {}

    def status(self, index):
        return self.statuses.get(index, STATUS_PENDING)


def app():
    return QApplication.instance() or QApplication([])


class MCIOUnitTestTreeView(unittest.TestCase):
    def setUp(self):
        app()
        # model / a / (s0, s1) and model / b / (s2, s3)
        self.session = FakeSession([["a", "s0"], ["a", "s1"], ["b", "s2"], ["b", "s3"]])
        self.tree = StructureTree()
        self.tree.set_session(self.session)
        self.emitted = []
        self.tree.visibility_changed.connect(self.emitted.append)
        root = self.tree.model.invisibleRootItem().child(0)
        self.root = root
        self.a, self.b = root.child(0), root.child(1)

    def colour(self, item):
        brush = item.data(Qt.ForegroundRole)
        return None if brush is None else brush.color()

    def test_everything_starts_ticked(self):
        self.assertIsNone(self.tree.visible_indices())
        self.assertEqual(self.root.checkState(), Qt.Checked)

    def test_unticking_an_assembly_hides_its_solids(self):
        self.a.setCheckState(Qt.Unchecked)
        self.assertEqual(self.emitted[-1], [2, 3])
        self.assertEqual(self.a.child(0).checkState(), Qt.Unchecked)
        self.assertEqual(self.root.checkState(), Qt.PartiallyChecked)
        self.a.setCheckState(Qt.Checked)
        self.assertIsNone(self.emitted[-1])
        self.assertEqual(self.root.checkState(), Qt.Checked)

    def test_unticking_a_solid_makes_its_assembly_partial(self):
        self.b.child(1).setCheckState(Qt.Unchecked)
        self.assertEqual(self.emitted[-1], [0, 1, 2])
        self.assertEqual(self.b.checkState(), Qt.PartiallyChecked)

    def test_set_visible_ticks_quietly(self):
        self.tree.set_visible([1])
        self.assertEqual(self.emitted, [])
        self.assertEqual(self.tree.visible_indices(), [1])
        self.assertEqual(self.a.checkState(), Qt.PartiallyChecked)
        self.assertEqual(self.b.checkState(), Qt.Unchecked)

    def test_text_colour_follows_the_conversion(self):
        # nothing run: black
        self.assertIsNone(self.colour(self.a))
        # a: one converted, one not run - black until both are converted
        self.session.statuses = {0: STATUS_OK}
        self.tree.update_status()
        self.assertIsNone(self.colour(self.a))
        self.assertEqual(self.colour(self.a.child(0)), TEXT_CONVERTED)
        self.session.statuses[1] = STATUS_OK
        self.tree.update_status()
        self.assertEqual(self.colour(self.a), TEXT_CONVERTED)
        self.assertIsNone(self.colour(self.root))
        # b: one failed, one not run - red, and so is everything above it
        self.session.statuses[2] = STATUS_FAILED
        self.tree.update_status()
        self.assertEqual(self.colour(self.b), TEXT_FAILED)
        self.assertEqual(self.colour(self.root), TEXT_FAILED)
        self.assertEqual(self.colour(self.a), TEXT_CONVERTED)
        # the failed solid converted on a retry, the rest converted: all green
        self.session.statuses.update({2: STATUS_OK, 3: STATUS_OK})
        self.tree.update_status()
        self.assertEqual(self.colour(self.root), TEXT_CONVERTED)


if __name__ == "__main__":
    unittest.main()
