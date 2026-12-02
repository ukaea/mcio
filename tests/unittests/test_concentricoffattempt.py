"""unittest: the extra decomposition attempt with the concentric pre-split turned off,
made after the attempts with the boolean values have failed
(presplit_concentric_off_attempt).
"""

import unittest
from unittest import mock

from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

from mcio.decomposeparams import DecompositionParameters
from mcio.decomposesolid import DecompositionSolid


class MCIOUnitTestConcentricOffParameters(unittest.TestCase):
    def test_defaults(self):
        params = DecompositionParameters()
        self.assertTrue(params.presplit_concentric_off_attempt)
        self.assertEqual(params.n_value_attempts, 3)
        self.assertEqual(params.n_concentric_off_attempts, 1)
        self.assertEqual(params.n_attempts, 4)

    def test_concentric_off_attempt_follows_the_value_attempts(self):
        params = DecompositionParameters()
        self.assertEqual(
            [params.for_attempt(i).presplit_concentril_2nd_order for i in range(4)],
            [True, True, True, False],
        )
        off = params.for_attempt(3)
        self.assertEqual(off.attempt, 3)
        self.assertEqual(off.bool_common_fuzzy_value, 1e-6)
        self.assertEqual(off.bool_degenerate_min_ab_vol, 1e-10)
        self.assertEqual(off.attempt_values()["presplit_concentril_2nd_order"], 0)
        self.assertTrue(params.presplit_concentril_2nd_order)  # original unchanged

    def test_no_concentric_off_attempt_when_not_needed(self):
        for kwargs in (
            {"presplit_concentric_off_attempt": False},
            {"presplit_concentril_2nd_order": False},
        ):
            params = DecompositionParameters(**kwargs)
            self.assertEqual(params.n_concentric_off_attempts, 0, msg=str(kwargs))
            self.assertEqual(params.n_attempts, 3, msg=str(kwargs))
            self.assertEqual(
                params.for_attempt(3).bool_common_fuzzy_value, 1e-4, msg=str(kwargs)
            )


class MCIOUnitTestConcentricOffAttempt(unittest.TestCase):
    def test_retry_reaches_the_concentric_off_attempt(self):
        solid = DecompositionSolid(
            BRepPrimAPI_MakeBox(1.0, 2.0, 3.0).Solid(),
            DecompositionParameters(),
            name="box",
        )
        seen = []

        def fake_decompose(self):
            concentric = self.decom_params.presplit_concentril_2nd_order
            seen.append((self.decom_params.bool_common_fuzzy_value, concentric))
            if concentric:
                raise ValueError("failed with the concentric pre-split")
            self._split_solids = ["decomposed"]
            self._volume_original_solid = 1.0
            self._volume_decomposed_solids = 1.0
            return self

        with mock.patch.object(DecompositionSolid, "_decompose", fake_decompose):
            with self.assertLogs("mcio", "WARNING") as logs:
                solid.run()
        self.assertEqual(
            seen, [(1e-6, True), (1e-5, True), (1e-4, True), (1e-6, False)]
        )
        self.assertEqual(solid.attempts_used, 4)
        self.assertEqual(
            solid.attempts[-1]["values"]["presplit_concentril_2nd_order"], 0
        )
        self.assertTrue(solid.decom_params.presplit_concentril_2nd_order)
        self.assertTrue(any("decomposed on attempt 4 of 4" in m for m in logs.output))


if __name__ == "__main__":
    unittest.main()
