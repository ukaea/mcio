"""unittest: making a new material or a copy in the material dialog, and the
clipping plane of the 3D CAD view (made-up data)."""

import os
import unittest
from unittest import mock
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from mcio.decomposeparams import DecompositionParameters
from mcio.gui.materials import MaterialAssignments
from mcio.gui.session import SolidInfo
from mcio.gui.views.material_dialog import MaterialDialog

MATERIALS_JSON = (
    Path(__file__).resolve().parents[2] / "models" / "referencebunkermats.json"
)

APP = QApplication.instance() or QApplication([])


class MCIOUnitTestMaterialDialog(unittest.TestCase):
    def setUp(self):
        key = next(iter(__import__("json").loads(MATERIALS_JSON.read_text())))
        rgb = tuple(int(c) for c in key.split("_"))
        solids = [SolidInfo(0, "s0", ["s0"], rgb, np.zeros(6))]
        self.assignments = MaterialAssignments()
        self.assignments.load_json(MATERIALS_JSON, solids, DecompositionParameters())
        self.key = self.assignments.key_of(0)
        self.n_before = len(self.assignments.materials)

    def test_copy_without_changes_makes_a_new_material(self):
        dialog = MaterialDialog(self.assignments, self.key, 1, start="copy")
        self.assertTrue(dialog.name.text().endswith(" copy"))
        dialog._accept()
        self.assertNotEqual(dialog.key, self.key)
        self.assertEqual(len(self.assignments.materials), self.n_before + 1)
        new, old = self.assignments.materials[dialog.key], self.assignments.materials[self.key]
        self.assertNotEqual(new.number, old.number)
        self.assertEqual(new.composition, old.composition)
        self.assertTrue(new.name.endswith(" copy"))

    def test_plain_choice_makes_nothing(self):
        dialog = MaterialDialog(self.assignments, self.key, 1)
        dialog._accept()
        self.assertEqual(dialog.key, self.key)
        self.assertEqual(len(self.assignments.materials), self.n_before)

    def test_new_material_from_nothing(self):
        dialog = MaterialDialog(self.assignments, self.key, 1, start="new")
        dialog.name.setText("water")
        dialog.density.setValue(1.0)
        dialog.table.item(0, 0).setText("H1")
        dialog.table.item(0, 1).setText("2")
        dialog._add_row("O16", 1.0)
        dialog._accept()
        material = self.assignments.materials[dialog.key]
        self.assertEqual(material.name, "water")
        self.assertEqual(material.composition, {"H1": 2.0, "O16": 1.0})
        self.assertEqual(len(self.assignments.materials), self.n_before + 1)

    def test_new_material_with_no_composition_is_refused(self):
        dialog = MaterialDialog(self.assignments, None, 0, start="new")
        with mock.patch(
            "mcio.gui.views.material_dialog.QMessageBox.warning"
        ) as warning:
            dialog._accept()
        warning.assert_called_once()
        self.assertEqual(len(self.assignments.materials), self.n_before)


class MCIOUnitTestClip(unittest.TestCase):
    def test_clip_cuts_the_model_and_is_removed(self):
        from mcio.gui.tessellate import Mesh
        from mcio.gui.views.cad_view import CadView

        # one solid: a triangle strip spanning z from 0 to 10
        vertices = np.array(
            [[[0, 0, 0], [1, 0, 0], [1, 0, 10]], [[0, 0, 0], [1, 0, 10], [0, 0, 10]]],
            dtype=float,
        )
        mesh = Mesh(vertices=vertices, solid_ids=np.zeros(2, dtype=int))
        view = CadView()
        try:
            view.set_mesh(mesh, np.array([[200, 100, 50]], dtype=np.uint8))
            self.assertEqual(view.bounds()[4:], (0.0, 10.0))
            actor = view.plotter.renderer.actors["cad"]
            view.set_clip(2, 5.0)
            self.assertEqual(actor.GetMapper().GetNumberOfClippingPlanes(), 1)
            plane = actor.GetMapper().GetClippingPlanes().GetItemAsObject(0)
            self.assertEqual(plane.GetNormal(), (0.0, 0.0, 1.0))
            self.assertEqual(plane.GetOrigin()[2], 5.0)
            view.set_clip(2, 5.0, flip=True)
            plane = actor.GetMapper().GetClippingPlanes().GetItemAsObject(0)
            self.assertEqual(plane.GetNormal(), (0.0, 0.0, -1.0))
            # a redraw keeps the clip
            view.set_opacity(0.5)
            actor = view.plotter.renderer.actors["cad"]
            self.assertEqual(actor.GetMapper().GetNumberOfClippingPlanes(), 1)
            view.set_clip(None)
            self.assertEqual(actor.GetMapper().GetNumberOfClippingPlanes(), 0)
        finally:
            view.close()


if __name__ == "__main__":
    unittest.main()
