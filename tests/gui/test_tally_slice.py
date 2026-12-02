"""unittest: mesh tallies cut by the slice plane of the 2D views (made-up mesh)."""

import unittest

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QApplication

from mcio.gui.views.tally_slice import TallySliceLines

BOX = (np.array([0.0, 0.0, 0.0]), np.array([10.0, 20.0, 30.0]), np.array([5, 4, 3]))


class MCIOUnitTestTallySlice(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.plot = pg.PlotWidget()
        self.lines = TallySliceLines(self.plot)
        self.overlay = {"name": "m", "rgb": (0, 130, 202), "box": BOX, "solids": None}

    def test_plane_through_the_mesh_draws_it(self):
        self.lines.set([self.overlay], 2, 15.0)
        # voxel lines, outline and label
        self.assertEqual(len(self.lines._items), 3)
        outline = self.lines._items[1]
        x, y = outline.getData()
        # a z plane shows x and y
        self.assertEqual((min(x), max(x), min(y), max(y)), (0, 10, 0, 20))
        grid = self.lines._items[0]
        gx, gy = grid.getData()
        # 4 interior lines across x and 3 across y, two points each
        self.assertEqual(len(gx), 2 * (4 + 3))

    def test_other_axes_show_the_other_sides(self):
        self.lines.set([self.overlay], 0, 5.0)
        x, y = self.lines._items[1].getData()
        self.assertEqual((min(x), max(x), min(y), max(y)), (0, 20, 0, 30))

    def test_plane_outside_the_mesh_draws_nothing(self):
        self.lines.set([self.overlay], 2, 31.0)
        self.assertEqual(self.lines._items, [])

    def test_cell_tallies_are_not_drawn_here(self):
        self.lines.set([{"name": "c", "rgb": (1, 2, 3), "box": None, "solids": [0]}], 2, 5.0)
        self.assertEqual(self.lines._items, [])

    def test_clear_removes_the_items(self):
        self.lines.set([self.overlay], 2, 5.0)
        self.lines.clear()
        self.assertEqual(self.lines._items, [])

    def test_a_view_range_is_not_changed(self):
        self.plot.setRange(xRange=(100, 200), yRange=(100, 200), padding=0)
        self.lines.set([self.overlay], 2, 5.0)
        (x0, x1), _ = self.plot.getViewBox().viewRange()
        self.assertEqual((x0, x1), (100, 200))


if __name__ == "__main__":
    unittest.main()
