"""unittest: assigning materials from a json, swapping them, copying them with a
new density or composition, keeping them, and putting them on cells. Uses the
materials json of the reference bunker model in the repository."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mcio import surface as s
from mcio.cell import Cell
from mcio.decomposeparams import DecompositionParameters
from mcio.gui.materials import MaterialAssignments
from mcio.gui.session import SolidInfo, SolidResult
from mcio.model import Model

MATERIALS_JSON = (
    Path(__file__).resolve().parents[2] / "models" / "referencebunkermats.json"
)


def solid(index, rgb, structure=None):
    return SolidInfo(index, f"s{index}", structure or [f"s{index}"], rgb, np.zeros(6))


class MCIOUnitTestMaterials(unittest.TestCase):
    def setUp(self):
        self.json = json.loads(MATERIALS_JSON.read_text())
        self.rgb_keys = list(self.json)
        rgb = [tuple(int(c) for c in k.split("_")) for k in self.rgb_keys[:2]]
        self.solids = [
            solid(0, rgb[0]),
            solid(1, rgb[1]),
            solid(2, (1, 2, 3)),  # not in the json
            solid(3, rgb[0], ["assembly_void_", "s3"]),  # void by its label
        ]
        self.assignments = MaterialAssignments()
        self.counts = self.assignments.load_json(
            MATERIALS_JSON, self.solids, DecompositionParameters()
        )

    def test_json_is_assigned_by_colour(self):
        self.assertEqual(self.assignments.method, "rgb")
        self.assertEqual(self.counts, {"assigned": 2, "void": 1, "not found": 1})
        self.assertEqual(self.assignments.key_of(0), self.rgb_keys[0])
        self.assertIsNone(self.assignments.material_of(2))
        self.assertIsNone(self.assignments.material_of(3))

    def test_copy_with_a_new_density_leaves_the_original(self):
        base = self.assignments.material_of(0)
        density = base.density
        key = self.assignments.add_copy(
            self.rgb_keys[0],
            "lighter",
            density / 2,
            base.density_unit,
            dict(base.composition),
            base.fraction_type,
        )
        self.assignments.assign([0], key)
        copy = self.assignments.material_of(0)
        self.assertIsNot(copy, base)
        self.assertEqual(base.density, density)
        self.assertAlmostEqual(copy.density, density / 2)
        self.assertEqual(copy.composition, base.composition)
        numbers = [m.number for m in self.assignments.materials.values()]
        self.assertEqual(len(numbers), len(set(numbers)))
        # the other settings of the original are kept
        self.assertEqual(copy.mcnp.to_dict(), base.mcnp.to_dict())

    def test_assignments_are_kept(self):
        key = self.assignments.add_copy(None, "steel", 7.9, "g/cm3", {"Fe": 1.0}, "wo")
        self.assignments.assign([1], key)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "materials.json"
            self.assignments.save(path)
            loaded = MaterialAssignments.load(path)
        self.assertEqual(loaded.assigned, self.assignments.assigned)
        self.assertEqual(loaded.material_of(1).composition, {"Fe": 1.0})
        self.assertEqual(loaded.material_of(1).fraction_type, "wo")

    def test_bad_composition_is_refused(self):
        with self.assertRaises(KeyError):
            self.assignments.add_copy(None, "x", 1.0, "g/cm3", {"Xx99": 1.0}, "ao")

    def test_materials_go_on_the_cells(self):
        cells = {i: Cell(volume=-s.Sphere(radius=i + 1.0)) for i in range(4)}
        results = {i: SolidResult(i, "ok", cell=c) for i, c in cells.items()}
        self.assignments.apply(results)
        Model(cells=list(cells.values()))
        self.assertIs(cells[0].material, self.assignments.material_of(0))
        self.assertIsNone(cells[2].material)
        self.assertIn(f"{cells[0].material.number}", cells[0].mcnp_card.as_string)


if __name__ == "__main__":
    unittest.main()
