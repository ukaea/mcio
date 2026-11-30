"""unittest: generate MCIO's void around decomposed OCP primitives, as the GUI
worker does, and check the solids and the void fill the slice with no gaps and no
overlaps. Also checks the filled 2D CAD slice."""

import math
import pickle
import unittest

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.TopAbs import TopAbs_SOLID

from mcio.decomposeparams import DecompositionParameters
from mcio.decomposesolid import DecompositionSolid, generate_mcio_void_octree
from mcio.gui.cadslice import rasterise_mesh
from mcio.gui.session import VOID_GRAVEYARD, VOID_OUTER, bbox_to_array
from mcio.gui.slice import CSGEntry, SliceWindow, rasterise
from mcio.gui.tessellate import tessellate_solids
from mcio.gui.worker import void_result
from mcio.ocpfilereadwrite import extract_ocp_shape_type_from_shape
from mcio.surface import _map_of_duplicate_surfaces


def box_with_hole():
    """A 4 x 4 x 2 box with a radius 1 hole along z through its centre."""
    box = BRepPrimAPI_MakeBox(gp_Pnt(-2, -2, 0), 4.0, 4.0, 2.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0, 0, -1), gp_Dir(0, 0, 1)), 1.0, 4.0
    ).Shape()
    cut = BRepAlgoAPI_Cut(box, hole).Shape()
    return extract_ocp_shape_type_from_shape(cut, TopAbs_SOLID)[0]


class MCIOUnitTestVoidSlice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        params = DecompositionParameters(presplit_concentric_off_attempt=False)
        cls.solids = [
            box_with_hole(),
            BRepPrimAPI_MakeBox(gp_Pnt(3, -1, 0), 1.0, 2.0, 2.0).Solid(),
        ]
        cls.decomposed = []
        for k, solid in enumerate(cls.solids):
            ds = DecompositionSolid(solid, params, name=f"solid_{k}")
            ds.run()
            # the worker pickles the decomposed solids between processes
            ds.serialise()
            ds = pickle.loads(pickle.dumps(ds))
            ds.deserialise()
            cls.decomposed.append(ds)
        octree, seconds = generate_mcio_void_octree(
            cls.decomposed, _map_of_duplicate_surfaces(), params, show_progress=False
        )
        cls.void = void_result(octree, [0, 1], seconds)
        cls.void = pickle.loads(pickle.dumps(cls.void))

    def entries(self):
        out = [
            CSGEntry(k, j, ss.volume, bbox_to_array(ss.bounding_box))
            for k, ds in enumerate(self.decomposed)
            for j, ss in enumerate(ds.split_solids)
        ]
        n = len(self.decomposed)
        out += [
            CSGEntry(n + k, 0, v.cell.volume, v.bbox, check_leak=False)
            for k, v in enumerate(self.void.cells)
        ]
        return out

    def test_void_ends_with_the_graveyard_and_outer_void(self):
        kinds = [v.kind for v in self.void.cells[-2:]]
        self.assertEqual(sorted(kinds), sorted([VOID_GRAVEYARD, VOID_OUTER]))
        self.assertGreater(len(self.void.cells), 2)

    def test_solids_and_void_fill_the_slice_once(self):
        # the window is offset so no pixel centre lies exactly on a surface,
        # where neither a cell nor its complement contains the point
        for axis, offset in ((2, 1.0), (0, 0.3), (1, 0.0)):
            window = SliceWindow(axis, offset, -8.013, 7.987, -7.991, 8.009, 300, 300)
            r = rasterise(self.entries(), window)
            self.assertEqual(int((r.count == 0).sum()), 0, f"gap, axis {axis}")
            self.assertFalse(r.overlap.any(), f"overlap, axis {axis}")

    def test_leak_check_skips_the_void(self):
        window = SliceWindow(2, 1.0, -8, 8, -8, 8, 200, 200)
        r = rasterise(self.entries(), window, leak_check=True)
        self.assertFalse(r.leak.any())

    def test_cad_slice_fills_the_sections(self):
        mesh = tessellate_solids(self.solids, 0.002)
        window = SliceWindow(2, 1.0, -2.5, 4.5, -2.5, 2.5, 700, 500)
        r = rasterise_mesh(mesh.vertices, mesh.solid_ids, window)
        pixel = window.du * window.dv
        self.assertAlmostEqual((r.owner == 0).sum() * pixel, 16 - math.pi, delta=0.05)
        self.assertAlmostEqual((r.owner == 1).sum() * pixel, 2.0, delta=0.05)
        self.assertFalse(r.overlap.any())

    def test_cad_slice_finds_overlapping_solids(self):
        a = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 1.0, 1.0, 1.0).Solid()
        b = BRepPrimAPI_MakeBox(gp_Pnt(0.5, 0, 0), 1.0, 1.0, 1.0).Solid()
        mesh = tessellate_solids([a, b], 0.001)
        window = SliceWindow(2, 0.5, -0.5, 2.0, -0.5, 1.5, 500, 400)
        r = rasterise_mesh(mesh.vertices, mesh.solid_ids, window)
        pixel = window.du * window.dv
        self.assertAlmostEqual(r.overlap.sum() * pixel, 0.5, delta=0.01)
        j, i = np.argwhere(r.overlap)[0]
        self.assertEqual(r.solids_at(i, j), [0, 1])
        boxes = np.array([[0, 1, 0, 1, 0, 1], [10, 11, 0, 1, 0, 1]], dtype=float)
        culled = rasterise_mesh(
            mesh.vertices, mesh.solid_ids, window, solid_bboxes=boxes
        )
        self.assertFalse(culled.overlap.any())


if __name__ == "__main__":
    unittest.main()
