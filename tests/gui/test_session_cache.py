"""unittest: the cache folder and its check, for one STEP file and several opened
together, with small made-up files."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from mcio.gui.session import (
    CACHE_VERSION,
    as_path_list,
    cache_dir_for,
    cache_is_valid,
    step_file_signature,
)


class MCIOUnitTestSessionCache(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        root = Path(self.folder.name)
        self.a = root / "a.stp"
        self.b = root / "b.stp"
        self.a.write_text("a")
        self.b.write_text("bb")

    def tearDown(self):
        self.folder.cleanup()

    def _write_cache(self, paths):
        cache = cache_dir_for(paths)
        cache.mkdir()
        for name in ("solids.pkl", "mesh.npz", "decomposer.pkl"):
            (cache / name).write_text("")
        info = {
            "version": CACHE_VERSION,
            "step": [step_file_signature(p) for p in as_path_list(paths)],
        }
        (cache / "info.json").write_text(json.dumps(info))

    def test_one_file_has_its_cache_next_to_it(self):
        self.assertEqual(cache_dir_for(self.a), self.a.with_name("a.stp.mcio_gui"))
        self.assertEqual(cache_dir_for([self.a]), cache_dir_for(self.a))

    def test_each_combination_of_files_has_its_own_cache(self):
        both = cache_dir_for([self.a, self.b])
        self.assertEqual(both.parent, self.a.parent)
        self.assertTrue(both.name.startswith("a.stp+1_"))
        self.assertNotEqual(both, cache_dir_for(self.a))
        self.assertNotEqual(both, cache_dir_for([self.b, self.a]))

    def test_cache_is_out_of_date_when_any_file_changes(self):
        self.assertFalse(cache_is_valid([self.a, self.b]))
        self._write_cache([self.a, self.b])
        self.assertTrue(cache_is_valid([self.a, self.b]))
        self.assertFalse(cache_is_valid(self.a))
        self.b.write_text("changed")
        os.utime(self.b, (0, 0))
        self.assertFalse(cache_is_valid([self.a, self.b]))


if __name__ == "__main__":
    unittest.main()
