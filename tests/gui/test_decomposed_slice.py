"""unittest: decompose OCP primitives with MCIO, and check the CSG slice matches the
CAD, and that the mesh keeps the solid of every triangle."""

import math
import unittest

import numpy as np
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCP.TopAbs import TopAbs_SOLID

from mcio.decomposeparams import DecompositionParameters
from mcio.decomposesolid import DecompositionSolid
from mcio.gui.session import bbox_to_array
from mcio.gui.slice import CSGEntry, SliceWindow, rasterise
from mcio.gui.tessellate import tessellate_solids
from mcio.ocpboundingbox import bounding_box_from_shape
from mcio.ocpfilereadwrite import extract_ocp_shape_type_from_shape


def box_with_hole():
    """A 4 x 4 x 2 box with a radius 1 hole along z through its centre."""
    box = BRepPrimAPI_MakeBox(gp_Pnt(-2, -2, 0), 4.0, 4.0, 2.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(0, 0, -1), gp_Dir(0, 0, 1)), 1.0, 4.0
    ).Shape()
    cut = BRepAlgoAPI_Cut(box, hole).Shape()
    return extract_ocp_shape_type_from_shape(cut, TopAbs_SOLID)[0]


class MCIOUnitTestDecomposedSlice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solid = box_with_hole()
        params = DecompositionParameters(presplit_concentric_off_attempt=False)
        cls.decomposed = DecompositionSolid(cls.solid, params, name="box_with_hole")
        cls.decomposed.run()

    def test_slice_area_matches_the_cad(self):
        entries = [
            CSGEntry(0, k, ss.volume, bbox_to_array(ss.bounding_box))
            for k, ss in enumerate(self.decomposed.split_solids)
        ]
        window = SliceWindow(2, 1.0, -2.5, 2.5, -2.5, 2.5, 400, 400)
        r = rasterise(entries, window)
        area = (r.owner == 0).sum() * window.du * window.dv
        self.assertAlmostEqual(area, 16.0 - math.pi, delta=0.05)
        self.assertFalse(r.overlap.any())
        # leak check: the CSG of every split solid stays in its bounding box
        checked = rasterise(entries, window, leak_check=True)
        self.assertFalse(checked.leak.any())

    def test_mesh_keeps_the_solid_of_each_triangle(self):
        other = BRepPrimAPI_MakeBox(gp_Pnt(10, 0, 0), 1.0, 1.0, 1.0).Solid()
        mesh = tessellate_solids([self.solid, other], 0.01)
        self.assertEqual(set(np.unique(mesh.solid_ids)), {0, 1})
        bb = bounding_box_from_shape(other)
        corners = mesh.vertices[mesh.solid_ids == 1].reshape(-1, 3)
        self.assertAlmostEqual(float(corners[:, 0].min()), bb.x_min, places=4)
        self.assertTrue((mesh.vertices[mesh.solid_ids == 0][..., 0] < 2.01).all())


if __name__ == "__main__":
    unittest.main()
