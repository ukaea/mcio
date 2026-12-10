"""unittest: the mesh geometry of the GUI and the readers of mesh tally results
(made-up meshes and files, no model data)."""

import math
import os
import tempfile
import unittest

import numpy as np

from mcio.gui.meshes import (
    MeshGrid,
    edges_from_intervals,
    sample_plane,
)
from mcio.gui.meshreaders import (
    UNITS_FLUX,
    load_mesh_results,
    read_meshtal,
    read_statepoint,
)

try:
    import h5py
except ImportError:  # pragma: no cover
    h5py = None


class MCIOUnitTestMeshGrid(unittest.TestCase):
    def test_edges_from_intervals(self):
        edges = edges_from_intervals(-10, [0, 10], [2, 4])
        np.testing.assert_allclose(edges, [-10, -5, 0, 2.5, 5, 7.5, 10])

    def test_edges_need_matching_bins_and_increasing_bounds(self):
        with self.assertRaises(ValueError):
            edges_from_intervals(0, [1, 2], [3])
        with self.assertRaises(ValueError):
            edges_from_intervals(0, [2, 1], [1, 1])
        with self.assertRaises(ValueError):
            edges_from_intervals(0, [1], [0])
        with self.assertRaises(ValueError):
            edges_from_intervals(0, [], [])

    def test_rectilinear_cell_indices(self):
        grid = MeshGrid.rectilinear([0, 1, 3], [0, 2], [-1, 0, 1])
        self.assertEqual(grid.shape, (2, 1, 2))
        index, inside = grid.cell_indices([[0.5, 1, -0.5], [2.0, 1, 0.5], [3.5, 1, 0]])
        self.assertEqual(index[0].tolist(), [0, 0, 0])
        self.assertEqual(index[1].tolist(), [1, 0, 1])
        self.assertEqual(inside.tolist(), [True, True, False])

    def test_cylindrical_cell_indices_go_anticlockwise_from_the_vector(self):
        grid = MeshGrid.cylindrical(
            [0, 1, 2], [0, 10], [0, math.pi / 2, math.pi, 2 * math.pi]
        )
        points = [
            [0.5, 0.5, 5],  # first quarter turn, from +x towards +y
            [-0.5, 0.5, 5],  # the second
            [0.5, -0.5, 5],  # the last half turn
            [1.5, 0.0, 5],  # second radial bin
            [2.5, 0.0, 5],  # outside the radius
            [0.5, 0.5, 11],  # outside the height
        ]
        index, inside = grid.cell_indices(points)
        self.assertEqual(inside.tolist(), [True, True, True, True, False, False])
        self.assertEqual(index[0].tolist(), [0, 0, 0])
        self.assertEqual(index[1].tolist(), [0, 0, 1])
        self.assertEqual(index[2].tolist(), [0, 0, 2])
        self.assertEqual(index[3].tolist(), [1, 0, 0])

    def test_cylindrical_axis_origin_and_vector(self):
        # the axis along y, from an origin, with the angle from the z axis
        grid = MeshGrid.cylindrical(
            [0, 2],
            [0, 4],
            [0, math.pi / 2, 2 * math.pi],
            origin=(1, 10, 0),
            axis=(0, 1, 0),
            vector=(0, 0, 1),
        )
        # on the axis x = 1, z = 0, one unit along z from it is angle zero
        index, inside = grid.cell_indices([[1, 12, 1], [1.5, 12, -0.5]])
        self.assertTrue(inside.all())
        self.assertEqual(index[0].tolist(), [0, 0, 0])
        # the angle goes anticlockwise looking down the axis: from z towards
        # axis x vector = (0, 1, 0) x (0, 0, 1) = +x, so this is 135 degrees
        self.assertEqual(index[1].tolist(), [0, 0, 1])
        _, inside = grid.cell_indices([[1, 15, 0]])
        self.assertFalse(inside[0])

    def test_a_partial_turn_leaves_the_rest_outside(self):
        grid = MeshGrid.cylindrical([0, 1], [0, 1], [0, math.pi / 2])
        _, inside = grid.cell_indices([[0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]])
        self.assertEqual(inside.tolist(), [True, False])

    def test_cylinder_bounds(self):
        lower, upper = MeshGrid.cylindrical(
            [0, 2], [1, 5], [0, 2 * math.pi], origin=(1, 2, 3)
        ).bounds()
        np.testing.assert_allclose(lower, [-1, 0, 4])
        np.testing.assert_allclose(upper, [3, 4, 8])
        # an axis along x
        lower, upper = MeshGrid.cylindrical(
            [0, 2], [0, 5], [0, 2 * math.pi], axis=(1, 0, 0), vector=(0, 1, 0)
        ).bounds()
        np.testing.assert_allclose(lower, [0, -2, -2])
        np.testing.assert_allclose(upper, [5, 2, 2])

    def test_bad_cylinder_directions(self):
        with self.assertRaises(ValueError):
            MeshGrid.cylindrical(
                [0, 1], [0, 1], [0, 1], axis=(0, 0, 1), vector=(0, 0, 2)
            )
        with self.assertRaises(ValueError):
            MeshGrid.cylindrical([0, 1], [0, 1], [0, 1], axis=(0, 0, 0))

    def test_corner_points_of_a_cylinder(self):
        grid = MeshGrid.cylindrical([0, 2], [0, 4], [0, math.pi / 2], origin=(1, 1, 1))
        corners = grid.corner_points()
        self.assertEqual(corners.shape, (2, 2, 2, 3))
        np.testing.assert_allclose(corners[1, 1, 0], [3, 1, 5], atol=1e-12)
        np.testing.assert_allclose(corners[1, 0, 1], [1, 3, 1], atol=1e-12)

    def test_sample_plane_of_a_rectilinear_mesh(self):
        grid = MeshGrid.rectilinear([0, 10], [0, 20], [0, 30])
        sample = sample_plane(grid, 2, 15.0, pixels=100)
        self.assertEqual(sample.window, (0, 10, 0, 20))
        self.assertEqual(sample.index.shape[:2], (50, 100))
        self.assertTrue(sample.inside.all())
        self.assertIsNone(sample_plane(grid, 2, 31.0))

    def test_sample_plane_voxel_lines(self):
        grid = MeshGrid.rectilinear([0, 5, 10], [0, 10], [0, 1])
        lines = sample_plane(grid, 2, 0.5, pixels=100).lines()
        # a line down the middle in x, and the edge of the mesh
        self.assertTrue(lines[49:51, 50].any())
        self.assertFalse(lines[25, 50])

    def test_sample_plane_of_a_cylinder_across_its_axis(self):
        grid = MeshGrid.cylindrical([0, 1, 2], [0, 10], [0, 2 * math.pi])
        sample = sample_plane(grid, 2, 5.0, pixels=100)
        # a circle in a square window
        self.assertEqual(sample.window, (-2, 2, -2, 2))
        self.assertTrue(sample.inside[50, 50])
        self.assertFalse(sample.inside[0, 0])
        self.assertEqual(sample.index[..., 0].max(), 1)

    def test_sample_plane_of_a_cylinder_along_its_axis(self):
        grid = MeshGrid.cylindrical([0, 1, 2], [0, 10], [0, 2 * math.pi])
        sample = sample_plane(grid, 0, 0.0, pixels=100)
        # the plane through the axis shows the radius and the height
        self.assertEqual(sample.window, (-2, 2, 0, 10))
        self.assertTrue(sample.inside.all())
        self.assertIsNone(sample_plane(grid, 0, 2.5))


MESHTAL_HEAD = """mcnp   version 6     ld=00/00/00 00:00:00     probid = 01/01/26 00:00:00
 Number of histories used for normalizing tallies =  1.00E+06

 Mesh Tally Number          14
 neutron mesh tally.

 Tally bin boundaries:
     {boundaries}
"""


def meshtal_rows(shape, centres, energies, value):
    """Rows of a column format table for energy bins, then the total."""
    rows = []
    for energy in [*energies, None]:
        for i in range(shape[0]):
            for j in range(shape[1]):
                for k in range(shape[2]):
                    if energy is None:
                        total = sum(value(e, i, j, k) for e in range(len(energies)))
                        res, e_text = total, "Total"
                    else:
                        res, e_text = (
                            value(energies.index(energy), i, j, k),
                            f"{energy:.3E}",
                        )
                    c = [centres[0][i], centres[1][j], centres[2][k]]
                    rows.append(
                        f" {e_text} {c[0]:.3E} {c[1]:.3E} {c[2]:.3E} {res:.5E} 1.0000E-01"
                    )
    return "\n".join(rows)


class MCIOUnitTestMeshtal(unittest.TestCase):
    def write(self, folder, text):
        path = os.path.join(folder, "meshtal")
        with open(path, "w") as handle:
            handle.write(text)
        return path

    def test_rectangular_mesh_with_energy_bins_and_a_total(self):
        def value(e, i, j, k):
            return 1000 * (e + 1) + 100 * i + 10 * j + k

        text = (
            MESHTAL_HEAD.format(
                boundaries=(
                    "X direction:  0.00  1.00  3.00\n"
                    "     Y direction:  0.00  2.00  4.00  6.00\n"
                    "     Z direction:  0.00  5.00\n"
                    "     Energy bin boundaries: 0.00E+00 1.00E+00 2.00E+01"
                )
            )
            + "\n   Energy         X         Y         Z     Result     Rel Error\n"
            + meshtal_rows(
                (2, 3, 1),
                ([0.5, 2.0], [1.0, 3.0, 5.0], [2.5]),
                [1.0, 20.0],
                value,
            )
            + "\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            results, skipped = read_meshtal(self.write(folder, text))
        self.assertEqual(skipped, [])
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertEqual(result.particle, "neutron")
        self.assertEqual(result.grid.shape, (2, 3, 1))
        np.testing.assert_allclose(result.grid.edges[0], [0, 1, 3])
        np.testing.assert_allclose(result.energy_edges, [0, 1, 20])
        self.assertEqual(result.values.shape, (2, 2, 3, 1))
        self.assertEqual(result.values[0, 1, 2, 0], 1000 + 100 + 20)
        self.assertEqual(result.values[1, 0, 1, 0], 2000 + 10)
        self.assertEqual(result.total[1, 2, 0], 3240)
        np.testing.assert_allclose(result.errors, 0.1)
        self.assertEqual(result.energy_labels(), ["Total", "0 to 1 MeV", "1 to 20 MeV"])

    def test_cylindrical_mesh_in_revolutions(self):
        def value(e, i, j, k):
            return 100 * i + 10 * j + k + 1

        text = (
            MESHTAL_HEAD.format(
                boundaries=(
                    "Cylinder origin at   1.00E+00  2.00E+00  3.00E+00, axis in  "
                    "0.00E+00  0.00E+00  1.00E+00 direction, VEC direction  "
                    "1.00E+00  0.00E+00  0.00E+00\n"
                    "     R direction:  0.00  1.00  2.00\n"
                    "     Z direction:  0.00  5.00\n"
                    "     Theta direction (revolutions):  0.00  0.25  0.50  1.00"
                )
            )
            + "\n   Energy      R         Z         Th      Result     Rel Error\n"
            + meshtal_rows(
                (2, 1, 3),
                ([0.5, 1.5], [2.5], [0.125, 0.375, 0.75]),
                [20.0],
                value,
            )
            + "\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            results, _ = read_meshtal(self.write(folder, text))
        grid = results[0].grid
        self.assertTrue(grid.is_cylindrical)
        self.assertEqual(grid.shape, (2, 1, 3))
        np.testing.assert_allclose(grid.origin, [1, 2, 3])
        np.testing.assert_allclose(
            grid.edges[2], [0, math.pi / 2, math.pi, 2 * math.pi]
        )
        # the values are in the order radius, height, angle
        self.assertEqual(results[0].total[1, 0, 2], 100 + 2 + 1)

    def test_a_tally_which_cannot_be_read_is_skipped(self):
        good = (
            MESHTAL_HEAD.format(
                boundaries="X direction:  0.0  1.0\n     Y direction: 0.0 1.0\n"
                "     Z direction: 0.0 1.0"
            )
            + "\n   X         Y         Z     Result     Rel Error\n 0.5 0.5 0.5 2.0 0.1\n"
        )
        bad = (
            "\n Mesh Tally Number          24\n neutron mesh tally.\n\n"
            " Tally bin boundaries:\n     X direction: 0.0 1.0\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            results, skipped = read_meshtal(self.write(folder, good + bad))
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].total[0, 0, 0], 2.0)
        self.assertEqual(results[0].n_energy, 0)
        self.assertEqual(len(skipped), 1)
        self.assertIn("24", skipped[0])

    def test_a_file_without_mesh_tallies_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                load_mesh_results(self.write(folder, "nothing to see here\n"))


def add_group(handle, group_name, **datasets):
    group = handle.create_group(group_name)
    for key, value in datasets.items():
        group.create_dataset(key, data=value)
    return group


@unittest.skipIf(h5py is None, "h5py is not installed")
class MCIOUnitTestStatepoint(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.folder.name, "statepoint.1.h5")

    def tearDown(self):
        self.folder.cleanup()

    def write(self, mesh, filters, tally_filters, values, scores=("flux",)):
        """A statepoint with one tally. ``values`` has one entry for each
        filter bin, the filters changing slowest first."""
        values = np.asarray(values, dtype=float).reshape(-1)
        realizations = 10
        n_scores = len(scores)
        results = np.zeros((len(values), n_scores, 2))
        for i in range(n_scores):
            mean = values * (i + 1)
            results[:, i, 0] = mean * realizations
            # a standard deviation of a tenth of the mean
            results[:, i, 1] = realizations * (
                mean**2 + (realizations - 1) * 0.01 * mean**2
            )
        with h5py.File(self.path, "w") as handle:
            tallies = handle.create_group("tallies")
            mesh_group = tallies.create_group("meshes").create_group("mesh 1")
            for key, value in mesh.items():
                mesh_group.create_dataset(key, data=value)
            for number, (kind, bins) in enumerate(filters, start=1):
                n_bins = 1 if kind == "mesh" else len(bins) - (kind == "energy")
                add_group(
                    tallies.require_group("filters"),
                    f"filter {number}",
                    type=np.bytes_(kind),
                    bins=bins,
                    n_bins=n_bins,
                )
            add_group(
                tallies,
                "tally 1",
                filters=np.array(tally_filters, dtype=np.int32),
                n_realizations=realizations,
                name=np.bytes_("mine"),
                nuclides=np.array([b"total"]),
                score_bins=np.array([s.encode() for s in scores]),
                results=results,
            )

    def test_regular_mesh_with_particle_and_energy_filters(self):
        nx, ny, nz = 2, 3, 4
        # the flat mesh bins have x changing fastest
        flat = np.zeros(nx * ny * nz)
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    flat[i + nx * (j + ny * k)] = 100 * i + 10 * j + k + 1
        particles = 2
        energies = 2
        values = np.zeros((particles, nx * ny * nz, energies))
        for p in range(particles):
            for e in range(energies):
                values[p, :, e] = flat * (p + 1) * (e + 1)
        self.write(
            {
                "type": np.bytes_("regular"),
                "dimension": np.array([nx, ny, nz]),
                "lower_left": np.array([0.0, 0.0, 0.0]),
                "upper_right": np.array([2.0, 3.0, 8.0]),
            },
            [
                ("particle", np.array([b"neutron", b"photon"])),
                ("mesh", np.array([1])),
                ("energy", np.array([0.0, 1.0e6, 2.0e6])),
            ],
            [1, 2, 3],
            values,
        )
        results, skipped = read_statepoint(self.path, per_volume=False)
        self.assertEqual(skipped, [])
        self.assertEqual([r.particle for r in results], ["neutron", "photon"])
        neutron = results[0]
        self.assertEqual(neutron.grid.shape, (nx, ny, nz))
        np.testing.assert_allclose(neutron.energy_edges, [0, 1, 2])
        self.assertEqual(neutron.values.shape, (2, nx, ny, nz))
        # energy bin 1 of the neutron at x = 1, y = 2, z = 3
        self.assertEqual(neutron.values[1, 1, 2, 3], 2 * (100 + 20 + 3 + 1))
        self.assertEqual(results[1].values[0, 1, 2, 3], 2 * (100 + 20 + 3 + 1) // 2 * 2)
        self.assertEqual(neutron.total[1, 2, 3], 3 * (100 + 20 + 3 + 1))
        np.testing.assert_allclose(neutron.errors, 0.1, rtol=1e-6)

    def test_flux_is_divided_by_the_voxel_volume(self):
        self.write(
            {
                "type": np.bytes_("regular"),
                "dimension": np.array([2, 1, 1]),
                "lower_left": np.array([0.0, 0.0, 0.0]),
                "upper_right": np.array([4.0, 2.0, 5.0]),
            },
            [("mesh", np.array([1]))],
            [1],
            [20.0, 40.0],
        )
        (divided,), _ = read_statepoint(self.path)
        (raw,), _ = read_statepoint(self.path, per_volume=False)
        # each voxel is 2 x 2 x 5 = 20 cm3
        np.testing.assert_allclose(divided.total.ravel(), [1.0, 2.0])
        np.testing.assert_allclose(raw.total.ravel(), [20.0, 40.0])
        self.assertEqual(divided.units, UNITS_FLUX)
        self.assertEqual(divided.n_energy, 0)

    def test_other_scores_are_not_divided(self):
        self.write(
            {
                "type": np.bytes_("regular"),
                "dimension": np.array([1, 1, 1]),
                "lower_left": np.array([0.0, 0.0, 0.0]),
                "upper_right": np.array([1.0, 1.0, 2.0]),
            },
            [("mesh", np.array([1]))],
            [1],
            [10.0],
            scores=("heating", "flux"),
        )
        results, _ = read_statepoint(self.path)
        heating, flux = results
        self.assertIn("heating", heating.name)
        self.assertEqual(heating.total.ravel()[0], 10.0)
        # the second score has twice the mean here, and the volume is 2
        self.assertEqual(flux.total.ravel()[0], 10.0)

    def test_rectilinear_mesh(self):
        self.write(
            {
                "type": np.bytes_("rectilinear"),
                "x_grid": np.array([0.0, 1.0, 3.0]),
                "y_grid": np.array([0.0, 1.0]),
                "z_grid": np.array([0.0, 2.0]),
            },
            [("mesh", np.array([1]))],
            [1],
            [2.0, 6.0],
        )
        (result,), _ = read_statepoint(self.path)
        np.testing.assert_allclose(result.grid.edges[0], [0, 1, 3])
        # volumes 2 and 4
        np.testing.assert_allclose(result.total.ravel(), [1.0, 1.5])

    def test_cylindrical_mesh_is_reordered_to_radius_height_angle(self):
        nr, nphi, nz = 2, 3, 2
        flat = np.zeros(nr * nphi * nz)
        for r in range(nr):
            for phi in range(nphi):
                for z in range(nz):
                    # the radius changes fastest
                    flat[r + nr * (phi + nphi * z)] = 100 * r + 10 * phi + z + 1
        self.write(
            {
                "type": np.bytes_("cylindrical"),
                "r_grid": np.array([0.0, 1.0, 2.0]),
                "phi_grid": np.array([0.0, math.pi / 2, math.pi, 2 * math.pi]),
                "z_grid": np.array([0.0, 5.0, 10.0]),
                "origin": np.array([1.0, 2.0, 3.0]),
            },
            [("mesh", np.array([1]))],
            [1],
            flat,
        )
        (result,), _ = read_statepoint(self.path, per_volume=False)
        self.assertTrue(result.grid.is_cylindrical)
        np.testing.assert_allclose(result.grid.origin, [1, 2, 3])
        self.assertEqual(result.grid.shape, (nr, nz, nphi))
        # radius 1, height bin 1, angle bin 2
        self.assertEqual(result.total[1, 1, 2], 100 + 20 + 1 + 1)

    def test_a_tally_without_a_mesh_filter_is_skipped(self):
        self.write(
            {
                "type": np.bytes_("regular"),
                "dimension": np.array([1, 1, 1]),
                "lower_left": np.array([0.0, 0.0, 0.0]),
                "upper_right": np.array([1.0, 1.0, 1.0]),
            },
            [("energy", np.array([0.0, 1.0e6]))],
            [1],
            [1.0],
        )
        with self.assertRaises(ValueError) as caught:
            read_statepoint(self.path)
        self.assertIn("no mesh filter", str(caught.exception))

    def test_load_picks_the_reader_from_the_file(self):
        self.write(
            {
                "type": np.bytes_("regular"),
                "dimension": np.array([1, 1, 1]),
                "lower_left": np.array([0.0, 0.0, 0.0]),
                "upper_right": np.array([1.0, 1.0, 1.0]),
            },
            [("mesh", np.array([1]))],
            [1],
            [3.0],
        )
        results, _ = load_mesh_results(self.path)
        self.assertEqual(results[0].total.ravel()[0], 3.0)


if __name__ == "__main__":
    unittest.main()
