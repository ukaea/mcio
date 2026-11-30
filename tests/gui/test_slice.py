"""unittest: rasterising CSG slices, finding overlaps and leaks, placing labels and
outlining meshes, with made-up boxes and tori only."""

import unittest

import numpy as np

from mcio import surface as s
from mcio.gui.labels import cell_labels, surface_labels
from mcio.gui.outline import mesh_outline
from mcio.gui.slice import CSGEntry, SliceWindow, rasterise
from mcio.gui.tree import build_tree
from mcio.model import Model


def box(x0, x1, y0, y1, z0, z1):
    return (
        +s.XPlane(x0=x0)
        & -s.XPlane(x0=x1)
        & +s.YPlane(y0=y0)
        & -s.YPlane(y0=y1)
        & +s.ZPlane(z0=z0)
        & -s.ZPlane(z0=z1)
    )


def entry(solid, split, bounds):
    return CSGEntry(solid, split, box(*bounds), np.array(bounds, dtype=float))


WINDOW = SliceWindow(
    axis=2, offset=0.5, u_min=0, u_max=4, v_min=0, v_max=2, nu=40, nv=20
)


class MCIOUnitTestRasterise(unittest.TestCase):
    def test_separate_boxes(self):
        entries = [entry(0, 0, (0, 1, 0, 1, 0, 1)), entry(1, 0, (2, 3, 0, 1, 0, 1))]
        r = rasterise(entries, WINDOW)
        self.assertEqual(int((r.owner == 0).sum()), 100)  # 1 x 1 at 0.1 pixels
        self.assertEqual(int((r.owner == 1).sum()), 100)
        self.assertFalse(r.overlap.any())

    def test_overlap_of_two_cells(self):
        entries = [entry(0, 0, (0, 2, 0, 1, 0, 1)), entry(1, 0, (1, 3, 0, 1, 0, 1))]
        r = rasterise(entries, WINDOW)
        self.assertEqual(int(r.overlap.sum()), 100)
        self.assertFalse(r.self_overlap.any())

    def test_split_solids_of_one_cell_are_not_an_overlap(self):
        entries = [entry(0, 0, (0, 2, 0, 1, 0, 1)), entry(0, 1, (1, 3, 0, 1, 0, 1))]
        r = rasterise(entries, WINDOW)
        self.assertFalse(r.overlap.any())
        self.assertEqual(int(r.self_overlap.sum()), 100)

    def test_bounding_box_culling_skips_solids_off_the_plane(self):
        r = rasterise([entry(0, 0, (0, 1, 0, 1, 2, 3))], WINDOW)
        self.assertEqual(r.n_entries, 0)

    def test_leak_of_a_torus_on_the_far_side_of_its_axis(self):
        # a sliver of a torus tube near +y, between a plane parallel to the axis
        # (x > -1) and a plane through the axis (x < -0.2 y): the two planes open
        # up past the axis, so the CSG also covers the tube on the far side
        torus = s.ToriParralleltoZAxis(x0=0, y0=0, z0=0, a=5, b=1, c=1)
        volume = -torus & +s.XPlane(x0=-1) & -s.Plane(a=1, b=0.2, c=0, d=0)
        bbox = np.array([-1.25, -0.75, 3.9, 6.1, -1, 1])
        window = SliceWindow(2, 0.0, -7, 7, -7, 7, 140, 140)
        normal = rasterise([CSGEntry(0, 0, volume, bbox)], window)
        self.assertFalse(normal.leak.any())
        checked = rasterise([CSGEntry(0, 0, volume, bbox)], window, leak_check=True)
        self.assertTrue(checked.leak.any())
        v = window.v_min + (np.nonzero(checked.leak)[0] + 0.5) * window.dv
        self.assertTrue((v < 0).all())  # every leak pixel is on the far side

    def test_cancel(self):
        entries = [entry(0, 0, (0, 1, 0, 1, 0, 1))]
        r = rasterise(entries, WINDOW, cancelled=lambda: True)
        self.assertEqual(r.n_entries, 0)


class MCIOUnitTestLabels(unittest.TestCase):
    def test_cell_and_surface_labels(self):
        volumes = {0: box(0, 1, 0, 1, 0, 1), 1: box(2, 3, 0, 1, 0, 1)}
        from mcio.cell import Cell

        cells = [Cell(volume=volumes[0]), Cell(volume=volumes[1])]
        Model(cells=cells)
        entries = [CSGEntry(i, 0, volumes[i], None) for i in (0, 1)]
        for e, b in zip(entries, [(0, 1, 0, 1, 0, 1), (2, 3, 0, 1, 0, 1)]):
            e.bbox = np.array(b, dtype=float)
        window = SliceWindow(2, 0.5, -1, 4, -1, 2, 50, 30)
        r = rasterise(entries, window)
        numbers = {0: cells[0].number, 1: cells[1].number}
        labels = cell_labels(r, numbers, min_pixels=10)
        self.assertEqual(
            sorted(label.text for label in labels),
            sorted(str(n) for n in numbers.values()),
        )
        surface_numbers = {
            label.text for label in surface_labels(r, volumes.get, min_pixels=3)
        }
        # x = 0, 1, 2, 3 and y = 0, 1 (each y plane is shared by the two boxes)
        self.assertEqual(len(surface_numbers), 6)


class MCIOUnitTestOutline(unittest.TestCase):
    def test_triangle_crossing_the_plane(self):
        vertices = np.array([[[0, 0, -1], [2, 0, 1], [0, 2, 1]]], dtype=np.float32)
        window = SliceWindow(2, 0.0, -5, 5, -5, 5, 10, 10)
        u, v = mesh_outline(vertices, np.array([0]), window)
        self.assertEqual(u.size, 2)
        self.assertEqual(sorted(zip(u.round(6), v.round(6))), [(0.0, 1.0), (1.0, 0.0)])

    def test_hidden_solids_are_not_outlined(self):
        vertices = np.array([[[0, 0, -1], [2, 0, 1], [0, 2, 1]]], dtype=np.float32)
        window = SliceWindow(2, 0.0, -5, 5, -5, 5, 10, 10)
        u, _ = mesh_outline(vertices, np.array([0]), window, visible=np.array([False]))
        self.assertEqual(u.size, 0)


class MCIOUnitTestTree(unittest.TestCase):
    def test_build_tree(self):
        root = build_tree(
            [["file", "a", "s1"], ["file", "a", "s2"], ["file", "b", "s3"]],
            root_name="file.stp",
        )
        self.assertEqual(root.name, "file")
        self.assertEqual([c.name for c in root.children], ["a", "b"])
        self.assertEqual(root.children[0].solid_indices(), [0, 1])
        self.assertEqual(root.count(), 3)

    def test_solid_without_structure(self):
        root = build_tree([["file", "a", "s1"], None], root_name="file.stp")
        self.assertEqual(root.name, "file.stp")
        self.assertEqual([c.name for c in root.children], ["file", "solid 2"])

    def test_repeated_top_names_are_collapsed(self):
        root = build_tree([["f", "f", "a", "s1"], ["f", "f", "b", "s2"]])
        self.assertEqual(root.name, "f")
        self.assertEqual([c.name for c in root.children], ["a", "b"])


class MCIOUnitTestCellBoundaries(unittest.TestCase):
    def test_lines_follow_the_cell_edges(self):
        from mcio.gui.slice import cell_boundaries

        window = SliceWindow(2, 0.0, 0.0, 4.0, 0.0, 2.0, 4, 2)
        owner = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
        u, v = cell_boundaries(owner, window)
        # one line at x = 2 from y = 0 to 2, joined over both rows
        self.assertEqual(u.tolist(), [2.0, 2.0])
        self.assertEqual(v.tolist(), [0.0, 2.0])

    def test_void_to_void_edges_are_left_out(self):
        from mcio.gui.slice import cell_boundaries

        window = SliceWindow(2, 0.0, 0.0, 3.0, 0.0, 1.0, 3, 1)
        owner = np.array([[0, 5, 6]])
        u, _ = cell_boundaries(owner, window, n_solids=5)
        self.assertEqual(u.tolist(), [1.0, 1.0])
        # and given on their own for drawing in grey
        u, _ = cell_boundaries(owner, window, n_solids=5, void_only=True)
        self.assertEqual(u.tolist(), [2.0, 2.0])


if __name__ == "__main__":
    unittest.main()
