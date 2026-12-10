import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from unitutils import HAS_OPENMC, CustomAssertions, requires_openmc

import mcio

if HAS_OPENMC:
    import openmc


class MCIOUnitTestTally(unittest.TestCase, CustomAssertions):
    def setUp(self):
        self.temp_dir_obj = tempfile.TemporaryDirectory()
        self.temp_dir = Path(self.temp_dir_obj.name)

        surf_sphere = mcio.surface.Sphere(radius=50)
        if HAS_OPENMC:
            surf_sphere.openmc_surface.id = 1
        surf_sphere_g = mcio.surface.Sphere(radius=100)

        vol_sph = -surf_sphere
        vol_v = +surf_sphere & -surf_sphere_g
        vol_g = +surf_sphere_g

        cell_sph = mcio.cell.Cell(volume=vol_sph)
        if HAS_OPENMC:
            cell_sph.openmc_cell.id = 1
        cell_v = mcio.cell.Cell(volume=vol_v)
        if HAS_OPENMC:
            cell_v.openmc_cell.id = 2
        cell_g = mcio.cell.Cell(volume=vol_g, graveyard=True)

        tally_flux = mcio.tally.VolumeFluenceTally(cells=[cell_sph, cell_v])
        tally_surfflux = mcio.tally.SurfaceFluenceTally(surfaces=[surf_sphere])
        tally_current = mcio.tally.SurfaceCurrent(surfaces=[surf_sphere])
        tally_dose = mcio.tally.VolumeFluenceTally(
            cells=[cell_sph, cell_v],
            dose_conversion_factors=[[5, 10, 20], [0.15, 0.30, 0.45]],
            comment="Dose Tally",
            energies=[5.0, 10.0, 20.0],
        )
        tally_mesh = mcio.tally.RectilinearFluenceMesh(
            x_min=-50,
            x_max=50,
            y_min=-40,
            y_max=40,
            z_min=-30,
            z_max=30,
            x_bins=10,
            y_bins=8,
            z_bins=6,
        )

        tally_surfflux.mcnp.tally_divisor = 1
        tally_flux.mcnp.multiplier = 2
        tally_mesh.mcnp.dose_interpolation = "linear-linear"
        tally_mesh.openmc_params.dose_interpolation = "histogram"

        sph_model = mcio.model.Model(
            cells=[cell_sph, cell_v, cell_g],
            tallies=[tally_flux, tally_surfflux, tally_current, tally_dose, tally_mesh],
        )
        sph_model._mcnp.modes = ["neutron"]

        sph_model.write_mcnp(self.temp_dir / "sph_model.mcnp")
        if HAS_OPENMC:
            sph_model.write_openmc(self.temp_dir)

    def tearDown(self):
        # clean up the temporary directory
        self.temp_dir_obj.cleanup()

    def get_section(self, filename, start_marker, end_marker):
        with open(filename) as f:
            lines = f.read().splitlines()

        start = next(i for i, line in enumerate(lines) if start_marker in line)

        end = next(
            i
            for i, line in enumerate(lines[start + 1 :], start + 1)
            if end_marker in line
        )

        return "".join(lines[start:end])

    def test_mcnp_tally(self):
        reference_file = Path(__file__).parent / "sph_model" / "sph_model.mcnp"
        generated_file = self.temp_dir / "sph_model.mcnp"

        generated = self.get_section(
            generated_file, "C ====== TALLIES", "C ====== RUN PARAMETERS"
        )
        reference = self.get_section(
            reference_file, "C ====== TALLIES", "C ====== RUN PARAMETERS"
        )

        self.assertEqual(generated, reference)

    def build_id_map(self, root1, root2, tag_name):
        """Generic builder to map auto-generated IDs between two XML trees for a given tag name."""
        mapping = {}
        items1 = root1.findall(tag_name)
        items2 = root2.findall(tag_name)

        for i1, i2 in zip(items1, items2):
            id1 = i1.attrib.get("id")
            id2 = i2.attrib.get("id")
            if id1 and id2:
                mapping[id1] = id2
        return mapping

    def build_global_id_map(self, root1, root2):
        """Builds maps for all elements containing IDs across the entire tree."""
        mapping = {}
        for elem1, elem2 in zip(root1.iter(), root2.iter()):
            id1 = elem1.attrib.get("id")
            id2 = elem2.attrib.get("id")
            if id1 and id2:
                mapping[id2] = (
                    id1  # Maps generated ID back to reference ID for text matching
                )
        return mapping

    def compare_elements(self, e1, e2, global_map):
        self.assertEqual(e1.tag, e2.tag)

        attrs1 = dict(e1.attrib)
        attrs2 = dict(e2.attrib)

        # Ignore IDs in attributes comparison since they can be auto-incremented differently
        attrs1.pop("id", None)
        attrs2.pop("id", None)

        self.assertEqual(attrs1, attrs2)

        text1 = (e1.text or "").strip()
        text2 = (e2.text or "").strip()

        # If the text consists of space-separated IDs (e.g., cell lists, filter lists, surface lists)
        if text1 and text2:
            parts1 = text1.split()
            parts2 = text2.split()
            if len(parts1) == len(parts2):
                # Try translating text tokens if they match known ID mappings
                translated_parts2 = [global_map.get(p2, p2) for p2 in parts2]
                if parts1 == translated_parts2:
                    text2 = text1

        self.assertEqual(text1, text2)

        children1 = list(e1)
        children2 = list(e2)

        self.assertEqual(len(children1), len(children2))

        for c1, c2 in zip(children1, children2):
            self.compare_elements(c1, c2, global_map)

    def compare_xml(self, file1, file2):
        root1 = ET.parse(file1).getroot()
        root2 = ET.parse(file2).getroot()

        global_map = self.build_global_id_map(root1, root2)
        self.compare_elements(root1, root2, global_map)

    @requires_openmc
    def test_openmc_tally(self):
        reference_file = Path(__file__).parent / "sph_model" / "tallies.xml"
        generated_file = self.temp_dir / "tallies.xml"

        self.compare_xml(reference_file, generated_file)


class MCIOUnitTestMeshTallyMCNP(unittest.TestCase):
    """MCNP cards and constructors of the rectilinear and cylindrical meshes."""

    def card_lines(self, tally):
        """Non-empty lines of the MCNP card of a tally given the number 7."""
        tally.number = 7
        return [line.strip() for line in tally.mcnp_card.as_string.splitlines() if line]

    def test_rectilinear_single_values_become_lists(self):
        mesh = mcio.tally.RectilinearFluenceMesh(
            x_max=5, y_max=6, z_max=7, x_bins=2, y_bins=3, z_bins=4
        )

        self.assertEqual(mesh.x_max, [5])
        self.assertEqual(mesh.y_max, [6])
        self.assertEqual(mesh.z_max, [7])
        self.assertEqual(mesh.x_bins, [2])
        self.assertEqual(mesh.y_bins, [3])
        self.assertEqual(mesh.z_bins, [4])

    def test_rectilinear_card_multiple_coarse_intervals(self):
        mesh = mcio.tally.RectilinearFluenceMesh(
            x_min=-10,
            x_max=[0, 10],
            x_bins=[2, 4],
            y_max=5,
            y_bins=5,
            z_max=1,
            z_bins=1,
            energies=[1.0, 10.0],
            comment="rectilinear mesh",
        )

        self.assertEqual(
            self.card_lines(mesh),
            [
                "FMESH74:N geom = rec",
                "origin = -1.00000000e+01 0.00000000e+00 0.00000000e+00",
                "imesh 0.00000000e+00 1.00000000e+01 iints 2 4",
                "jmesh 5.00000000e+00 jints 5",
                "kmesh 1.00000000e+00 kints 1",
                "emesh",
                "1.000000e+00 1.000000e+01",
                "FC74     rectilinear mesh",
            ],
        )

    def test_rectilinear_from_bounding_box(self):
        bounding_box = mcio.geometric.BoundingBox(
            x_min=-10, x_max=30, y_min=0, y_max=10, z_min=5, z_max=25
        )

        mesh = mcio.tally.RectilinearFluenceMesh.from_bounding_box(
            bounding_box, resolution=5, extension=2, particles=["photon"]
        )

        # the mesh is extended on each side and has bins no wider than the
        # resolution
        self.assertEqual((mesh.x_min, mesh.x_max, mesh.x_bins), (-12, [32], [9]))
        self.assertEqual((mesh.y_min, mesh.y_max, mesh.y_bins), (-2, [12], [3]))
        self.assertEqual((mesh.z_min, mesh.z_max, mesh.z_bins), (3, [27], [5]))
        self.assertEqual(mesh.particles, ["photon"])

    def test_cylindrical_single_values_become_lists(self):
        mesh = mcio.tally.FluenceCylindricalMeshTally(
            theta_max=math.pi,
            theta_bins=2,
            height_max=6,
            height_bins=3,
            radial_max=7,
            radial_bins=4,
        )

        self.assertEqual(mesh.theta_max, [math.pi])
        self.assertEqual(mesh.height_max, [6])
        self.assertEqual(mesh.radial_max, [7])
        self.assertEqual(mesh.theta_bins, [2])
        self.assertEqual(mesh.height_bins, [3])
        self.assertEqual(mesh.radial_bins, [4])

    def test_cylindrical_default_card(self):
        # a full turn in radians is one revolution for MCNP
        self.assertEqual(
            self.card_lines(mcio.tally.FluenceCylindricalMeshTally()),
            [
                "FMESH74:N geom = cyl",
                "origin = 0.00000000e+00 0.00000000e+00 0.00000000e+00",
                "axs = 0.00000000e+00 0.00000000e+00 1.00000000e+00",
                "vec = 1.00000000e+00 0.00000000e+00 0.00000000e+00",
                "imesh 1.00000000e+00 iints 1",
                "jmesh 1.00000000e+00 jints 1",
                "kmesh 1.00000000e+00 kints 1",
            ],
        )

    def test_cylindrical_card_multiple_coarse_intervals(self):
        mesh = mcio.tally.FluenceCylindricalMeshTally(
            x0=1,
            y0=2,
            z0=3,
            theta_max=[math.pi / 2, math.pi],
            theta_bins=[3, 4],
            height_max=[10, 20],
            height_bins=[5, 2],
            radial_max=15,
            radial_bins=6,
            axis=(1, 0, 0),
            vector=(0, 1, 0),
            energies=[1.0, 10.0],
            comment="cylindrical mesh",
        )

        # the angles are written in revolutions (a quarter and a half turn)
        self.assertEqual(
            self.card_lines(mesh),
            [
                "FMESH74:N geom = cyl",
                "origin = 1.00000000e+00 2.00000000e+00 3.00000000e+00",
                "axs = 1.00000000e+00 0.00000000e+00 0.00000000e+00",
                "vec = 0.00000000e+00 1.00000000e+00 0.00000000e+00",
                "imesh 1.50000000e+01 iints 6",
                "jmesh 1.00000000e+01 2.00000000e+01 jints 5 2",
                "kmesh 2.50000000e-01 5.00000000e-01 kints 3 4",
                "emesh",
                "1.000000e+00 1.000000e+01",
                "FC74     cylindrical mesh",
            ],
        )

    def test_cylindrical_from_bounding_box(self):
        bounding_box = mcio.geometric.BoundingBox(
            x_min=-10, x_max=30, y_min=0, y_max=10, z_min=5, z_max=25
        )

        mesh = mcio.tally.FluenceCylindricalMeshTally.from_bounding_box(
            bounding_box,
            resolution_theta=math.pi / 2,
            resolution_height=5,
            resolution_radial=5,
            extension=2,
        )

        # the axis is through the centre of the box, the base is below the box,
        # a full turn is covered and the radius reaches the larger half width
        self.assertEqual((mesh.x0, mesh.y0, mesh.z0), (10, 5, 3))
        self.assertEqual(mesh.theta_max, [math.tau])
        self.assertEqual(mesh.theta_bins, [4])
        self.assertEqual(mesh.radial_max, [22])
        self.assertEqual(mesh.radial_bins, [5])

    def test_from_dict(self):
        for label, expected in (
            ("rectilinearfluencemesh", mcio.tally.RectilinearFluenceMesh),
            ("fluencemeshtally", mcio.tally.RectilinearFluenceMesh),
            ("fluencecylindricalmeshtally", mcio.tally.FluenceCylindricalMeshTally),
        ):
            tally = mcio.tally.Tally.from_dict(label, {"particles": ["photon"]})
            self.assertIsInstance(tally, expected)
            self.assertEqual(tally.particles, ["photon"])


@requires_openmc
class MCIOUnitTestMeshTallyOpenMC(unittest.TestCase):
    """OpenMC meshes of the rectilinear and cylindrical mesh tallies."""

    def mesh_of(self, tally):
        mesh_filters = [
            f for f in tally.openmc_tally.filters if isinstance(f, openmc.MeshFilter)
        ]
        self.assertEqual(len(mesh_filters), 1)
        return mesh_filters[0].mesh

    def test_rectilinear_single_interval_is_a_regular_mesh(self):
        mesh = self.mesh_of(
            mcio.tally.RectilinearFluenceMesh(
                x_min=-50,
                x_max=50,
                y_min=-40,
                y_max=40,
                z_min=-30,
                z_max=30,
                x_bins=10,
                y_bins=8,
                z_bins=6,
            )
        )

        self.assertIsInstance(mesh, openmc.RegularMesh)
        self.assertEqual(list(mesh.dimension), [10, 8, 6])
        self.assertEqual(list(mesh.lower_left), [-50, -40, -30])
        self.assertEqual(list(mesh.upper_right), [50, 40, 30])

    def test_rectilinear_multiple_intervals_is_a_rectilinear_mesh(self):
        mesh = self.mesh_of(
            mcio.tally.RectilinearFluenceMesh(
                x_min=-10, x_max=[0, 10], x_bins=[2, 4], y_max=5, y_bins=5
            )
        )

        self.assertIsInstance(mesh, openmc.RectilinearMesh)
        self.assertEqual(list(mesh.x_grid), [-10, -5, 0, 2.5, 5, 7.5, 10])
        self.assertEqual(list(mesh.y_grid), [0, 1, 2, 3, 4, 5])
        self.assertEqual(list(mesh.z_grid), [0, 1])

    def test_rectilinear_bins_and_intervals_must_match(self):
        mesh = mcio.tally.RectilinearFluenceMesh(x_max=[5, 10], x_bins=[2, 2, 2])

        with self.assertRaises(Exception):
            mesh.openmc_tally

    def test_rectilinear_filters(self):
        tally = mcio.tally.RectilinearFluenceMesh(
            energies=[1.0, 10.0],
            particles=["neutron"],
            comment="mesh",
            dose_conversion_factors=[[5, 10], [0.15, 0.30]],
        ).openmc_tally

        self.assertEqual(tally.name, "mesh")
        self.assertEqual(tally.scores, ["flux"])
        self.assertEqual(
            [type(f) for f in tally.filters],
            [
                openmc.ParticleFilter,
                openmc.MeshFilter,
                openmc.EnergyFilter,
                openmc.EnergyFunctionFilter,
            ],
        )
        # energies are converted from MeV to eV
        self.assertEqual(list(tally.filters[2].values), [1.0e6, 10.0e6])

    def test_cylindrical_mesh(self):
        mesh = self.mesh_of(
            mcio.tally.FluenceCylindricalMeshTally(
                x0=1,
                y0=2,
                z0=3,
                theta_max=[math.pi / 2, math.pi],
                theta_bins=[1, 2],
                height_max=[10, 20],
                height_bins=[2, 1],
                radial_max=15,
                radial_bins=3,
            )
        )

        self.assertIsInstance(mesh, openmc.CylindricalMesh)
        self.assertEqual(list(mesh.r_grid), [0, 5, 10, 15])
        self.assertEqual(list(mesh.z_grid), [0, 5, 10, 20])
        np.testing.assert_allclose(
            mesh.phi_grid, [0, math.pi / 2, 3 * math.pi / 4, math.pi]
        )
        self.assertEqual(list(mesh.origin), [1, 2, 3])

    def test_cylindrical_scaled_axis_and_vector(self):
        # a scaled axis and vector are the same directions
        mesh = self.mesh_of(
            mcio.tally.FluenceCylindricalMeshTally(axis=(0, 0, 5), vector=(2, 0, 0))
        )

        self.assertIsInstance(mesh, openmc.CylindricalMesh)

    def test_cylindrical_unsupported_axis_and_vector(self):
        # openmc cylindrical meshes cannot be rotated
        for axis, vector in (
            ((1, 0, 0), (1, 0, 0)),
            ((0, 0, -1), (1, 0, 0)),
            ((0, 0, 1), (0, 1, 0)),
        ):
            mesh = mcio.tally.FluenceCylindricalMeshTally(axis=axis, vector=vector)
            with self.assertRaises(Exception):
                mesh.openmc_tally

    def test_cylindrical_filters(self):
        tally = mcio.tally.FluenceCylindricalMeshTally(
            energies=[1.0, 10.0], comment="cyl", particles=["photon"]
        ).openmc_tally

        self.assertEqual(tally.name, "cyl")
        self.assertEqual(tally.scores, ["flux"])
        self.assertEqual(
            [type(f) for f in tally.filters],
            [openmc.ParticleFilter, openmc.MeshFilter, openmc.EnergyFilter],
        )
