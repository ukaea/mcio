"""unittest: the tally json of the GUI (made-up labels and boxes, no model data):
reading and writing the json, matching labels to solids, the mesh and the
tallies panel."""

import json
import os
import pathlib
import tempfile
import unittest

import numpy as np

from mcio.gui import tallies
from mcio.gui.tallies import (
    MESH,
    VOLUME_FLUENCE,
    TallySpec,
    load_tallies,
    mesh_geometry,
    resolve,
    save_tallies,
)

STRUCTURES = [
    ["model", "Magnet", "coil_1"],
    ["model", "Magnet", "coil_2"],
    ["model", "Shield", "plate"],
]
JOINED = ["".join(s) for s in STRUCTURES]
BOXES = np.array(
    [
        [0.0, 10.0, 0.0, 10.0, 0.0, 10.0],
        [10.0, 20.0, 0.0, 10.0, 0.0, 10.0],
        [0.0, 30.0, 0.0, 5.0, 0.0, 5.0],
    ]
)


def write_json(path, data):
    with open(path, "w") as handle:
        json.dump(data, handle)


class MCIOUnitTestTallies(unittest.TestCase):
    def test_group_structure_energies_are_in_mev(self):
        groups = tallies.group_structures()
        self.assertIn(175, groups)
        self.assertEqual(len(groups[175]), 176)
        self.assertEqual(tallies.matching_group_structure(groups[175]), 175)
        self.assertIsNone(tallies.matching_group_structure([0.0, 1.0, 2.0]))

    def test_match_is_a_substring_of_the_joined_structure(self):
        self.assertEqual(tallies.match_solids("Magnet", JOINED), [0, 1])
        self.assertEqual(tallies.match_solids("coil_2", JOINED), [1])
        self.assertEqual(tallies.match_solids("nothing", JOINED), [])
        self.assertEqual(tallies.match_solids("", JOINED), [])

    def test_mesh_from_the_bounding_box_of_the_matches(self):
        spec = TallySpec(label="Magnet", tally_type=MESH, resolution=5.0)
        resolved = resolve(spec, JOINED, BOXES)
        lower, upper, dims = resolved.mesh
        self.assertEqual(list(lower), [0, 0, 0])
        self.assertEqual(list(upper), [20, 10, 10])
        # ceil(length / resolution), as the API does
        self.assertEqual(list(dims), [4, 2, 2])
        self.assertEqual(resolved.n_voxels, 16)

    def test_extension_grows_the_mesh(self):
        spec = TallySpec(label="Shield", resolution=10.0, extension=5.0)
        lower, upper, dims = resolve(spec, JOINED, BOXES).mesh
        self.assertEqual(list(lower), [-5, -5, -5])
        self.assertEqual(list(upper), [35, 10, 10])
        self.assertEqual(list(dims), [4, 2, 2])

    def test_no_match_gives_no_mesh(self):
        resolved = resolve(TallySpec(label="nope", resolution=5.0), JOINED, BOXES)
        self.assertIsNone(resolved.mesh)
        self.assertEqual(resolved.solids, [])
        self.assertIn("no solid", resolved.describe())

    def test_round_trip_with_a_group_structure(self):
        groups = tallies.group_structures()
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "t.json")
            write_json(
                path,
                {
                    "Magnet": {
                        "tally_type": "FluenceMeshTally",
                        "resolution": 5.0,
                        "energies": groups[175],
                        "particles": ["neutron", "photon"],
                    },
                    "Shield": {"tally_type": "volumefluencetally", "multiplier": 2.0},
                },
            )
            specs = load_tallies(path)
            self.assertEqual([s.tally_type for s in specs], [MESH, VOLUME_FLUENCE])
            self.assertEqual(specs[0].group_structure, 175)
            self.assertEqual(specs[0].n_groups, 175)
            self.assertEqual(specs[0].particles, ["neutron", "photon"])
            self.assertEqual(specs[1].extra, {"multiplier": 2.0})

            out = os.path.join(folder, "out.json")
            self.assertEqual(save_tallies(out, specs), [])
            with open(out) as handle:
                data = json.load(handle)
            self.assertEqual(data["Magnet"]["resolution"], 5.0)
            self.assertEqual(data["Magnet"]["tally_type"], MESH)
            self.assertEqual(len(data["Magnet"]["energies"]), 176)
            self.assertEqual(data["Shield"]["multiplier"], 2.0)
            self.assertNotIn("particles", data["Shield"])

    def test_explicit_mesh_bounds_are_kept(self):
        spec = TallySpec.from_json_data(
            "Anything",
            {
                "tally_type": "fluencemeshtally",
                "x_min": -1,
                "x_max": 1,
                "x_ints": 4,
                "y_min": 0,
                "y_max": 2,
                "y_ints": [2],
                "z_min": 0,
                "z_max": 4,
                "z_ints": 8,
            },
        )
        self.assertIsNone(spec.resolution)
        lower, upper, dims = mesh_geometry(spec, None)
        self.assertEqual(list(lower), [-1, 0, 0])
        self.assertEqual(list(upper), [1, 2, 4])
        self.assertEqual(list(dims), [4, 2, 8])
        self.assertEqual(spec.to_json_data()["x_ints"], 4)

    def test_extension_is_written_as_explicit_bounds(self):
        spec = TallySpec(label="Shield", resolution=10.0, extension=5.0)
        data = spec.to_json_data(tallies.union_bbox(BOXES, [2]))
        self.assertNotIn("resolution", data)
        self.assertEqual(data["x_min"], -5.0)
        self.assertEqual(data["x_ints"], 4)

    def test_duplicate_labels_are_left_out_of_the_json(self):
        specs = [TallySpec(label="a"), TallySpec(label="a"), TallySpec(label="b")]
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "t.json")
            self.assertEqual(save_tallies(path, specs), ["a"])
            with open(path) as handle:
                self.assertEqual(sorted(json.load(handle)), ["a", "b"])

    def test_bad_json_is_refused(self):
        with self.assertRaises(ValueError):
            TallySpec.from_json_data("a", {"tally_type": "nonsense"})
        with self.assertRaises(ValueError):
            TallySpec.from_json_data("a", {"resolution": 1})


class MCIOUnitTestTallyPanel(unittest.TestCase):
    def setUp(self):
        from PySide6.QtWidgets import QApplication

        from mcio.gui.session import SolidInfo
        from mcio.gui.views.tally_panel import TallyPanel

        self.app = QApplication.instance() or QApplication([])

        class FakeSession:
            def __init__(self):
                self.solids = [
                    SolidInfo(i, s[-1], s, None, BOXES[i])
                    for i, s in enumerate(STRUCTURES)
                ]
                self.cache_dir = pathlib.Path(".") / "cache"

        self.panel = TallyPanel()
        self.panel.set_session(FakeSession())

    def test_overlays_follow_visibility(self):
        self.panel.add(
            [
                TallySpec(label="Magnet", resolution=5.0),
                TallySpec(label="Shield", tally_type=VOLUME_FLUENCE, resolution=None),
                TallySpec(label="nothing", resolution=5.0),
            ]
        )
        overlays = self.panel.overlays()
        # the unmatched tally has nothing to draw
        self.assertEqual(len(overlays), 2)
        self.assertIsNotNone(overlays[0]["box"])
        self.assertEqual(overlays[1]["solids"], [2])
        self.panel.set_all_visible(False)
        self.assertEqual(self.panel.overlays(), [])
        self.panel.set_all_visible(True)
        self.assertEqual(len(self.panel.overlays()), 2)

    def test_remove(self):
        self.panel.add([TallySpec(label="Magnet"), TallySpec(label="Shield")])
        self.panel.list.clearSelection()
        self.panel.list.topLevelItem(0).setSelected(True)
        self.panel.remove_selected()
        self.assertEqual([s.label for s in self.panel.specs], ["Shield"])

    def test_changed_is_emitted_when_ticking(self):
        from PySide6.QtCore import Qt

        self.panel.add([TallySpec(label="Magnet")])
        count = []
        self.panel.changed.connect(lambda: count.append(1))
        self.panel.list.topLevelItem(0).setCheckState(0, Qt.Unchecked)
        self.assertEqual(count, [1])
        self.assertFalse(self.panel.specs[0].visible)


if __name__ == "__main__":
    unittest.main()
