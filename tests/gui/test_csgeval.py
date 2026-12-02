"""unittest: point evaluation of MCIO surfaces and volumes from their MCNP cards."""

import unittest

import numpy as np

from mcio import surface as s
from mcio.gui.csgeval import (
    CSGEvaluator,
    UnsupportedSurfaceError,
    parse_mcnp_surface_card,
    surface_function_from_card,
    unique_surfaces,
)


def sense(surface, *point):
    """'+' or '-' side of a surface at a point."""
    f = surface_function_from_card(surface.mcnp_card.as_string)
    value = f(*(np.array([c], dtype=float) for c in point))[0]
    return "-" if value < 0 else "+"


class MCIOUnitTestParseCard(unittest.TestCase):
    def test_unnumbered_card(self):
        self.assertEqual(
            parse_mcnp_surface_card("None  PX  1.5\n"), ("PX", [1.5], False)
        )

    def test_continuation_lines(self):
        card = s.ToriParralleltoZAxis(x0=0, y0=0, z0=1, a=5, b=1, c=2)
        card.number = 7
        t, p, tr = parse_mcnp_surface_card(card.mcnp_card.as_string)
        self.assertEqual((t, p, tr), ("TZ", [0, 0, 1, 5, 1, 2], False))

    def test_transform_is_unsupported(self):
        with self.assertRaises(UnsupportedSurfaceError):
            surface_function_from_card("4 2 PX 1.0")

    def test_unknown_type(self):
        with self.assertRaises(UnsupportedSurfaceError):
            surface_function_from_card("4 XYZ 1.0")


class MCIOUnitTestSurfaceSense(unittest.TestCase):
    def test_planes(self):
        self.assertEqual(sense(s.XPlane(x0=1.0), 0, 0, 0), "-")
        self.assertEqual(sense(s.XPlane(x0=1.0), 2, 0, 0), "+")
        plane = s.Plane(a=0, b=1, c=1, d=2)
        self.assertEqual(sense(plane, 0, 0, 0), "-")
        self.assertEqual(sense(plane, 0, 2, 2), "+")

    def test_plane_from_three_points_has_origin_negative(self):
        plane = s.PlaneFromThreePoints(
            x0=1, y0=0, z0=0, x1=0, y1=1, z1=0, x2=0, y2=0, z2=1
        )
        self.assertEqual(sense(plane, 0, 0, 0), "-")
        self.assertEqual(sense(plane, 1, 1, 1), "+")

    def test_spheres(self):
        self.assertEqual(sense(s.SphereAtOrigin(radius=2), 1, 1, 1), "-")
        self.assertEqual(sense(s.Sphere(x0=5, y0=0, z0=0, radius=1), 0, 0, 0), "+")
        self.assertEqual(sense(s.SphereOnXAxis(x0=5, radius=1), 5.5, 0, 0), "-")

    def test_cylinders(self):
        cyl = s.CylinderParallelToZAxis(x0=2, y0=0, radius=1)
        self.assertEqual(sense(cyl, 2, 0.5, 100), "-")
        self.assertEqual(sense(cyl, 0, 0, 0), "+")
        self.assertEqual(sense(s.CylinderOnXAxis(radius=1), 50, 0, 0.5), "-")

    def test_cone_sheets(self):
        both = s.ConeParallelToZAxis(x0=0, y0=0, z0=0, t_sq=1.0, sheet=0)
        upper = s.ConeParallelToZAxis(x0=0, y0=0, z0=0, t_sq=1.0, sheet=1)
        lower = s.ConeParallelToZAxis(x0=0, y0=0, z0=0, t_sq=1.0, sheet=-1)
        self.assertEqual(sense(both, 0, 0, 5), "-")
        self.assertEqual(sense(both, 0, 0, -5), "-")
        self.assertEqual(sense(upper, 0, 0, 5), "-")
        self.assertEqual(sense(upper, 0, 0, -5), "+")  # the other sheet is outside
        self.assertEqual(sense(lower, 0, 0, -5), "-")
        self.assertEqual(sense(lower, 0, 0, 5), "+")
        self.assertEqual(sense(s.ConeOnYAxis(y0=1, t_sq=1, sheet=1), 0, 3, 0.5), "-")

    def test_torus(self):
        torus = s.ToriParralleltoZAxis(x0=0, y0=0, z0=0, a=5, b=1, c=1)
        self.assertEqual(sense(torus, 5, 0, 0), "-")
        self.assertEqual(sense(torus, -5, 0, 0.5), "-")  # far side of the axis
        self.assertEqual(sense(torus, 0, 0, 0), "+")

    def test_quadrics(self):
        # unit sphere as a general quadratic and as an ellipsoid
        gq = s.GeneralQuadratic(a=1, b=1, c=1, d=0, e=0, f=0, g=0, h=0, j=0, k=-1)
        self.assertEqual(sense(gq, 0.5, 0, 0), "-")
        self.assertEqual(sense(gq, 2, 0, 0), "+")
        sq = s.Ellipsoid(a=1, b=1, c=1, d=0, e=0, f=0, g=-1, x0=3, y0=0, z0=0)
        self.assertEqual(sense(sq, 3.5, 0, 0), "-")
        self.assertEqual(sense(sq, 0, 0, 0), "+")


class MCIOUnitTestVolumes(unittest.TestCase):
    def setUp(self):
        self.evaluator = CSGEvaluator()
        self.x = np.array([0.5, 1.5, 0.5, 3.0])
        self.y = np.array([0.5, 0.5, 1.5, 0.5])
        self.z = np.zeros(4)

    def unit_square(self):
        return +s.XPlane(x0=0) & -s.XPlane(x0=1) & +s.YPlane(y0=0) & -s.YPlane(y0=1)

    def test_and(self):
        inside = self.evaluator.inside(self.unit_square(), self.x, self.y, self.z)
        self.assertEqual(inside.tolist(), [True, False, False, False])

    def test_or(self):
        other = +s.XPlane(x0=2.5) & -s.XPlane(x0=3.5)
        inside = self.evaluator.inside(
            self.unit_square() | other, self.x, self.y, self.z
        )
        self.assertEqual(inside.tolist(), [True, False, False, True])

    def test_complement(self):
        inside = self.evaluator.inside(~self.unit_square(), self.x, self.y, self.z)
        self.assertEqual(inside.tolist(), [False, True, True, True])

    def test_unique_surfaces(self):
        x0 = s.XPlane(x0=0)
        volume = +x0 & -s.XPlane(x0=1) & +x0
        self.assertEqual(len(unique_surfaces(volume)), 2)

    def test_distance_estimate(self):
        sphere = s.SphereAtOrigin(radius=2)
        d = self.evaluator.distance_estimate(
            sphere, np.array([3.0]), np.array([0.0]), np.array([0.0]), 1e-3
        )
        self.assertAlmostEqual(d[0], 5.0 / 6.0, places=4)  # |9 - 4| / |2 x|


if __name__ == "__main__":
    unittest.main()
