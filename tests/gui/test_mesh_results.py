"""unittest: the tally dialog for meshes, and the mesh results drawn on a 2D slice
(made-up meshes and values, no model data)."""

import math
import os
import tempfile
import unittest

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from mcio.gui.meshes import MeshGrid, MeshResult, sample_plane
from mcio.gui.tallies import CYLINDRICAL_MESH, MESH, TallySpec
from mcio.gui.views.mesh_result_slice import (
    MeshResultSlice,
    ResultLayer,
    colour_image,
    value_range,
)
from mcio.gui.views.mesh_results_panel import MeshResultsPanel, parse_limit
from mcio.gui.views.tally_dialog import (
    MESH_BOUNDARIES,
    MESH_VOXELS,
    TallyDialog,
    format_numbers,
    parse_numbers,
)

BOUNDS = np.array([0.0, 10.0, 0.0, 20.0, 0.0, 30.0])


def make_result(shape=(4, 3, 2), energies=0):
    grid = MeshGrid.rectilinear(
        np.linspace(0, 4, shape[0] + 1),
        np.linspace(0, 3, shape[1] + 1),
        np.linspace(0, 2, shape[2] + 1),
    )
    n = int(np.prod(shape))
    total = np.arange(1, n + 1, dtype=float).reshape(shape)
    if energies:
        values = np.stack([total * (e + 1) for e in range(energies)])
        edges = np.linspace(0, 10, energies + 1)
    else:
        values = np.zeros((0, *shape))
        edges = np.zeros(0)
    return MeshResult(
        name="result",
        path="made-up",
        grid=grid,
        energy_edges=edges,
        values=values,
        errors=np.full_like(values, 0.1),
        total=total,
        total_errors=np.full(shape, 0.05),
        units="per cm2",
    )


class MCIOUnitTestNumbers(unittest.TestCase):
    def test_numbers_from_text(self):
        self.assertEqual(parse_numbers("1, 2.5  3", "x"), [1.0, 2.5, 3.0])
        self.assertEqual(parse_numbers("2 4,6", "x", integers=True), [2, 4, 6])
        self.assertEqual(format_numbers([1.0, 2.5, 1e-3]), "1, 2.5, 0.001")

    def test_bad_numbers(self):
        with self.assertRaises(ValueError):
            parse_numbers("", "the bins")
        with self.assertRaises(ValueError):
            parse_numbers("1, a", "x")
        with self.assertRaises(ValueError):
            parse_numbers("1.5", "the bins", integers=True)

    def test_limit(self):
        self.assertIsNone(parse_limit("  "))
        self.assertEqual(parse_limit("1e-3"), 1e-3)
        with self.assertRaises(ValueError):
            parse_limit("low")


class MCIOUnitTestTallyDialog(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])

    def dialog(self, spec):
        return TallyDialog(spec, bounds_of=lambda s: BOUNDS)

    def test_rectilinear_voxel_size(self):
        dialog = self.dialog(TallySpec(label="a", tally_type=MESH, resolution=5.0))
        dialog.resolution.setValue(2.0)
        spec = dialog.spec()
        self.assertEqual(spec.resolution, 2.0)
        self.assertEqual(spec.params, {})

    def test_rectilinear_boundaries_start_from_the_solids(self):
        dialog = self.dialog(TallySpec(label="a", tally_type=MESH, resolution=5.0))
        dialog.mesh_mode.setCurrentIndex(dialog.mesh_mode.findData(MESH_BOUNDARIES))
        # the voxels of the solids, as boundaries
        self.assertEqual(dialog.rect_fields["x_max"].text(), "10")
        self.assertEqual(dialog.rect_fields["x_bins"].text(), "2")
        dialog.rect_fields["x_max"].setText("2, 10")
        dialog.rect_fields["x_bins"].setText("1, 4")
        spec = dialog.spec()
        self.assertIsNone(spec.resolution)
        self.assertEqual(spec.params["x_max"], [2.0, 10.0])
        self.assertEqual(spec.params["x_bins"], [1, 4])
        self.assertIsNone(dialog._mesh_error())

    def test_rectilinear_boundaries_must_match_bins(self):
        dialog = self.dialog(TallySpec(label="a", tally_type=MESH, resolution=5.0))
        dialog.mesh_mode.setCurrentIndex(dialog.mesh_mode.findData(MESH_BOUNDARIES))
        dialog.rect_fields["x_max"].setText("2, 10")
        dialog.rect_fields["x_bins"].setText("1")
        self.assertIn("not valid", dialog._mesh_error())
        dialog.rect_fields["x_bins"].setText("1, x")
        self.assertIn("whole numbers", dialog._mesh_error())

    def test_existing_boundaries_are_shown(self):
        spec = TallySpec(
            label="a",
            tally_type=MESH,
            resolution=None,
            params={
                "x_min": -1.0,
                "y_min": 0.0,
                "z_min": 0.0,
                "x_max": [1.0, 5.0],
                "y_max": [2.0],
                "z_max": [3.0],
                "x_bins": [2, 4],
                "y_bins": [1],
                "z_bins": [1],
            },
        )
        dialog = self.dialog(spec)
        self.assertEqual(dialog.mesh_mode.currentData(), MESH_BOUNDARIES)
        self.assertEqual(dialog.rect_fields["x_min"].text(), "-1")
        self.assertEqual(dialog.rect_fields["x_bins"].text(), "2, 4")
        self.assertEqual(dialog.spec().params["x_max"], [1.0, 5.0])

    def test_cylindrical_mesh_in_degrees(self):
        dialog = self.dialog(
            TallySpec(label="a", tally_type=CYLINDRICAL_MESH, resolution=None)
        )
        # started from the solids: centred on x and y, at the bottom in z
        self.assertEqual(dialog.cyl_fields["origin"].text(), "5, 10, 0")
        self.assertEqual(dialog.cyl_fields["height_max"].text(), "30")
        dialog.cyl_fields["radial_max"].setText("5, 12")
        dialog.cyl_fields["radial_bins"].setText("5, 7")
        dialog.cyl_fields["theta_max"].setText("90, 180")
        dialog.cyl_fields["theta_bins"].setText("1, 2")
        dialog.cyl_fields["axis"].setText("0 1 0")
        dialog.cyl_fields["vector"].setText("0 0 1")
        self.assertIsNone(dialog._mesh_error())
        spec = dialog.spec()
        self.assertEqual(spec.tally_type, CYLINDRICAL_MESH)
        self.assertIsNone(spec.resolution)
        self.assertEqual(spec.params["radial_bins"], [5, 7])
        self.assertAlmostEqual(spec.params["theta_max"][1], math.pi)
        self.assertEqual(spec.params["axis"], [0.0, 1.0, 0.0])

    def test_cylindrical_checks(self):
        dialog = self.dialog(
            TallySpec(label="a", tally_type=CYLINDRICAL_MESH, resolution=None)
        )
        dialog.cyl_fields["theta_max"].setText("400")
        self.assertIn("360", dialog._mesh_error())
        dialog.cyl_fields["theta_max"].setText("360")
        dialog.cyl_fields["vector"].setText("0 0 1")
        # parallel to the default axis
        self.assertIn("parallel", dialog._mesh_error())
        dialog.cyl_fields["axis"].setText("0 1")
        self.assertIn("three numbers", dialog._mesh_error())

    def test_the_type_decides_the_fields_shown(self):
        dialog = self.dialog(TallySpec(label="a", tally_type=MESH, resolution=5.0))
        dialog.show()
        self.assertTrue(dialog.resolution.isVisible())
        self.assertFalse(dialog.cyl_widget.isVisible())
        dialog.type.setCurrentIndex(dialog.type.findData(CYLINDRICAL_MESH))
        self.assertFalse(dialog.resolution.isVisible())
        self.assertFalse(dialog.mesh_mode.isVisible())
        self.assertTrue(dialog.cyl_widget.isVisible())
        dialog.type.setCurrentIndex(dialog.type.findData(MESH))
        dialog.mesh_mode.setCurrentIndex(dialog.mesh_mode.findData(MESH_BOUNDARIES))
        self.assertTrue(dialog.rect_widget.isVisible())
        self.assertFalse(dialog.resolution.isVisible())
        dialog.mesh_mode.setCurrentIndex(dialog.mesh_mode.findData(MESH_VOXELS))
        self.assertTrue(dialog.resolution.isVisible())
        dialog.close()

    def test_the_type_can_change_to_a_cylinder(self):
        dialog = self.dialog(TallySpec(label="a", tally_type=MESH, resolution=5.0))
        dialog.type.setCurrentIndex(dialog.type.findData(CYLINDRICAL_MESH))
        spec = dialog.spec()
        self.assertEqual(spec.tally_type, CYLINDRICAL_MESH)
        self.assertEqual(spec.params["radial_bins"], [10])
        self.assertIsNone(spec.resolution)


class MCIOUnitTestResultColours(unittest.TestCase):
    def test_range_of_a_log_scale_ignores_zeros_and_is_limited(self):
        data = np.array([0.0, 1e-30, 1.0, 100.0, np.nan])
        low, high = value_range(data, log=True)
        self.assertEqual(high, 100.0)
        self.assertAlmostEqual(low, 100.0 * 1e-8)
        self.assertEqual(value_range(data, log=False), (0.0, 100.0))
        self.assertEqual(value_range(np.zeros(3), log=True), (0.0, 1.0))

    def test_colours_and_transparency(self):
        data = np.array([[np.nan, 0.0, 1.0, 10.0]])
        image = colour_image(data, "viridis", True, 1.0, 10.0, 0.5)
        self.assertEqual(image.shape, (1, 4, 4))
        alpha = image[0, :, 3]
        # not a number and zero on a log scale are not drawn
        self.assertEqual(list(alpha), [0, 0, 128, 128])
        self.assertFalse(np.array_equal(image[0, 2, :3], image[0, 3, :3]))
        linear = colour_image(data, "viridis", False, 0.0, 10.0, 1.0)
        self.assertEqual(list(linear[0, :, 3]), [0, 255, 255, 255])


class MCIOUnitTestResultSlice(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.plot = pg.PlotWidget()
        self.slice = MeshResultSlice(self.plot)

    def test_a_plane_through_the_mesh_draws_a_picture(self):
        layer = ResultLayer(make_result())
        self.slice.set([layer], 2, 1.0)
        self.assertEqual(len(self.slice._items), 1)
        picture = self.slice._items[0]
        rect = picture.mapRectToParent(picture.boundingRect())
        # a z plane shows x and y
        self.assertEqual((rect.width(), rect.height()), (4.0, 3.0))
        # the bin of the picture's lower left corner is the first bin, and of the
        # upper right the last bin in x and y (of the plane z = 1, the second)
        alpha = picture.image[..., 3]
        self.assertTrue((alpha > 0).all())
        self.assertFalse(
            np.array_equal(picture.image[0, 0, :3], picture.image[-1, -1, :3])
        )

    def test_the_picture_has_x_across_and_y_up(self):
        # the values rise with x and with y, which viridis shows as a rising green
        layer = ResultLayer(make_result(), log=False)
        self.slice.set([layer], 2, 0.5)
        image = self.slice._items[0].image
        green = image[..., 1].astype(int)
        self.assertGreater(green[-1, 0], green[0, 0])
        self.assertGreater(green[0, -1], green[0, 0])

    def test_hidden_and_missed_results_are_not_drawn(self):
        layer = ResultLayer(make_result(), visible=False)
        self.slice.set([layer], 2, 1.0)
        self.assertEqual(self.slice._items, [])
        layer.visible = True
        self.slice.set([layer], 2, 5.0)
        self.assertEqual(self.slice._items, [])

    def test_energy_bins_and_errors_are_selected(self):
        result = make_result(energies=2)
        layer = ResultLayer(result, energy=1, log=False)
        data = result.plane_image(
            sample_plane(result.grid, 2, 0.5), layer.energy, layer.quantity
        )
        # the last bin in x and y of the first plane in z, and twice its value
        self.assertEqual(np.nanmax(data), 2 * 23.0)
        layer.quantity = "error"
        self.assertEqual(layer.limits(), (0.1, 0.1 + 1.0))
        self.assertEqual(result.energy_labels(), ["Total", "0 to 5 MeV", "5 to 10 MeV"])

    def test_limits_given_override_the_range(self):
        layer = ResultLayer(make_result(), vmin=2.0)
        low, high = layer.limits()
        self.assertEqual(low, 2.0)
        self.assertEqual(high, 24.0)

    def test_a_cylindrical_result(self):
        grid = MeshGrid.cylindrical([0, 1, 2], [0, 4], [0, math.pi, 2 * math.pi])
        shape = grid.shape
        total = np.arange(1, np.prod(shape) + 1, dtype=float).reshape(shape)
        result = MeshResult(
            name="c", path="p", grid=grid, total=total, total_errors=0 * total
        )
        self.slice.set([ResultLayer(result)], 2, 2.0)
        picture = self.slice._items[0]
        alpha = picture.image[..., 3]
        # a disc in a square: the corners are outside the mesh
        self.assertEqual(alpha[0, 0], 0)
        self.assertGreater(alpha[alpha.shape[0] // 2, alpha.shape[1] // 2], 0)

    def test_the_view_range_is_not_changed(self):
        self.plot.setRange(xRange=(100, 200), yRange=(100, 200), padding=0)
        self.slice.set([ResultLayer(make_result())], 2, 1.0)
        (x0, x1), _ = self.plot.getViewBox().viewRange()
        self.assertEqual((x0, x1), (100, 200))

    def test_clear(self):
        self.slice.set([ResultLayer(make_result())], 2, 1.0)
        self.slice.clear()
        self.assertEqual(self.slice._items, [])


class MCIOUnitTestResultsPanel(unittest.TestCase):
    def setUp(self):
        self.app = QApplication.instance() or QApplication([])
        self.panel = MeshResultsPanel()
        self.changes = 0
        self.panel.changed.connect(self._count)

    def _count(self):
        self.changes += 1

    def add(self, **kwargs):
        self.panel.layers.append(ResultLayer(make_result(**kwargs)))
        self.panel._rebuild(select=len(self.panel.layers) - 1)

    def test_empty_panel_explains_itself(self):
        self.assertIn("Load", self.panel.details.text())
        self.assertFalse(self.panel.energy.isEnabled())
        self.assertFalse(self.panel.btn_remove.isEnabled())

    def test_controls_follow_the_selected_result(self):
        self.add(energies=3)
        self.assertTrue(self.panel.energy.isEnabled())
        self.assertEqual(self.panel.energy.count(), 4)
        self.assertEqual(self.panel.energy.itemText(0), "Total")
        self.panel.energy.setCurrentIndex(2)
        self.assertEqual(self.panel.layers[0].energy, 1)
        self.panel.energy.setCurrentIndex(0)
        self.assertIsNone(self.panel.layers[0].energy)
        self.assertGreater(self.changes, 0)

    def test_changing_to_the_error_uses_a_linear_scale(self):
        self.add()
        self.assertTrue(self.panel.layers[0].log)
        self.panel.vmax.setText("5")
        self.panel.vmax.editingFinished.emit()
        self.assertEqual(self.panel.layers[0].vmax, 5.0)
        self.panel.quantity.setCurrentIndex(self.panel.quantity.findData("error"))
        layer = self.panel.layers[0]
        self.assertEqual(layer.quantity, "error")
        self.assertFalse(layer.log)
        self.assertIsNone(layer.vmax)
        self.assertEqual(self.panel.vmax.text(), "")

    def test_colours_limits_and_opacity(self):
        self.add()
        self.panel.colormap.setCurrentIndex(self.panel.colormap.findText("magma"))
        self.panel.vmin.setText("1e-3")
        self.panel.vmin.editingFinished.emit()
        self.panel.opacity.setValue(40)
        layer = self.panel.layers[0]
        self.assertEqual(layer.colormap, "magma")
        self.assertEqual(layer.vmin, 1e-3)
        self.assertAlmostEqual(layer.opacity, 0.4)
        self.assertIn("log", self.panel.range_text.text())

    def test_visibility_and_remove(self):
        self.add()
        self.add()
        self.panel.list.topLevelItem(0).setCheckState(0, Qt.Unchecked)
        self.assertFalse(self.panel.layers[0].visible)
        self.panel.set_all_visible(True)
        self.assertTrue(all(layer.visible for layer in self.panel.layers))
        self.panel.list.clearSelection()
        self.panel.list.topLevelItem(0).setSelected(True)
        self.panel.remove_selected()
        self.assertEqual(len(self.panel.layers), 1)

    def test_load_a_meshtal_file(self):
        text = (
            "mcnp   version 6\n Number of histories used for normalizing tallies =  1.00E+06\n\n"
            " Mesh Tally Number          14\n neutron mesh tally.\n\n Tally bin boundaries:\n"
            "     X direction:  0.0  1.0  2.0\n     Y direction:  0.0  1.0\n"
            "     Z direction:  0.0  1.0\n\n"
            "   X         Y         Z     Result     Rel Error\n"
            " 0.5 0.5 0.5 3.0 0.1\n 1.5 0.5 0.5 4.0 0.2\n"
        )
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "meshtal")
            with open(path, "w") as handle:
                handle.write(text)
            self.assertTrue(self.panel.load(path))
        self.assertEqual(len(self.panel.layers), 1)
        self.assertEqual(self.panel.layers[0].result.grid.shape, (2, 1, 1))
        self.assertEqual(self.panel.list.topLevelItemCount(), 1)
        self.assertGreater(self.changes, 0)


if __name__ == "__main__":
    unittest.main()
