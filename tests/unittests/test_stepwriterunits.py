"""unittest: STEP files are written in the document unit (cm by default), not the
STEP writer default of mm.
"""

import os
import re
import tempfile
import unittest

from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

from mcio.decomposeparams import DecompositionParameters
from mcio.ocpfilereadwrite import STEPFileReader, STEPFileWriter, _step_unit_name
from mcio.ocpproperties import _volume_of_ocp_solids


def _write_box(folder: str, params: DecompositionParameters | None = None) -> str:
    writer = STEPFileWriter(params) if params else STEPFileWriter()
    writer.add_solid(BRepPrimAPI_MakeBox(1.0, 2.0, 3.0).Solid(), "box")
    return writer.write(os.path.join(folder, "box.stp"))


def _max_coordinate(text: str) -> float:
    values = []
    for line in text.splitlines():
        if "CARTESIAN_POINT" in line:
            numbers = line.split("(")[-1].split(")")[0]
            values.extend(float(x) for x in numbers.split(","))
    return max(values)


class MCIOUnitTestStepWriterUnits(unittest.TestCase):
    def test_unit_names(self):
        self.assertEqual(_step_unit_name(0.01), "CM")
        self.assertEqual(_step_unit_name(0.001), "MM")
        self.assertEqual(_step_unit_name(1.0), "M")
        self.assertEqual(_step_unit_name(0.0254), "INCH")

    def test_unknown_unit_writes_mm_with_a_warning(self):
        with self.assertLogs("mcio", "WARNING"):
            self.assertEqual(_step_unit_name(0.5), "MM")

    def test_written_in_cm_by_default(self):
        with tempfile.TemporaryDirectory() as folder:
            path = _write_box(folder)
            with open(path) as f:
                text = f.read()
            volume = _volume_of_ocp_solids([s.solid for s in STEPFileReader(path).solids])
        self.assertRegex(text, re.compile(r"SI_UNIT\(\.CENTI\.,\.METRE\.\)"))
        self.assertNotIn(".MILLI.", text)
        self.assertAlmostEqual(_max_coordinate(text), 3.0)
        self.assertAlmostEqual(volume, 6.0, places=6)

    def test_written_in_the_document_unit(self):
        params = DecompositionParameters(doc_unit_in_metres=0.001)
        with tempfile.TemporaryDirectory() as folder:
            path = _write_box(folder, params)
            with open(path) as f:
                text = f.read()
        self.assertIn("SI_UNIT(.MILLI.,.METRE.)", text)
        self.assertAlmostEqual(_max_coordinate(text), 3.0)


if __name__ == "__main__":
    unittest.main()
