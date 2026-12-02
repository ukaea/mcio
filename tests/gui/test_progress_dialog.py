"""Tests of the decomposition progress window."""

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from mcio.gui.views.progress_dialog import ProgressDialog, format_seconds

APP = QApplication.instance() or QApplication([])


class TestFormatSeconds(unittest.TestCase):
    def test_durations(self):
        self.assertEqual(format_seconds(8.24), "8.2 s")
        self.assertEqual(format_seconds(185), "3 min 05 s")
        self.assertEqual(format_seconds(3720), "1 h 02 min")


class TestProgressDialog(unittest.TestCase):
    def test_phases_then_complete(self):
        dialog = ProgressDialog("Decomposing 3 solids on 2 cores")
        self.assertFalse(dialog.close_button.isVisibleTo(dialog))
        dialog.start_phase("Decomposing")
        dialog.set_progress(2, 3)
        self.assertEqual(dialog.bar.value(), 2)
        dialog.end_phase()
        dialog.start_phase("Generating void")
        dialog.end_phase()
        dialog.complete(True, ["3 solids decomposed: 3 ok"])
        self.assertTrue(dialog.finished)
        self.assertEqual(
            [t for t, _ in dialog.phase_times], ["Decomposing", "Generating void"]
        )
        self.assertTrue(dialog.stage.text().startswith("Finished in"))
        self.assertTrue(dialog.close_button.isVisibleTo(dialog))
        self.assertFalse(dialog.stop_button.isVisibleTo(dialog))

    def test_stop_signal(self):
        dialog = ProgressDialog("Decomposing 1 solid on 1 cores")
        calls = []
        dialog.stop_requested.connect(lambda: calls.append(1))
        dialog.stop_button.click()
        self.assertEqual(calls, [1])
        dialog.complete(False, ["Decomposing stopped"])
        self.assertEqual(dialog.stage.text(), "Did not finish")


if __name__ == "__main__":
    unittest.main()
