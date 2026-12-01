"""The package installs no warning filter, and its pipeline raises no splitter warning.

`process_sanskrit/__init__.py` used to call `warnings.filterwarnings('ignore')`,
which silenced every warning in the caller's whole process, the Heritage
tables warning among them.  It was there for the splitter's "No splits found"
warning, which the pipeline set off on every piece the splitter could not cut.
The pipeline now calls `Parser._split_or_none`; `Parser.split` keeps the
warning for a direct user of the facade (also pinned in
tests/test_splitter_backends.py).

See documentation/warnings.md.
"""

import os
import subprocess
import sys
import unittest
import warnings

from process_sanskrit.splitter import Parser
from process_sanskrit.utils.resourcePaths import get_database_path

NO_SPLIT = "xyz"


class ImportTests(unittest.TestCase):
    def test_importing_the_package_leaves_warnings_visible(self):
        """A fresh interpreter, so that no other test's import or filter interferes."""
        env = {key: value for key, value in os.environ.items() if key != "PYTHONWARNINGS"}
        completed = subprocess.run(
            [sys.executable, "-W", "default", "-c",
             "import process_sanskrit, warnings; warnings.warn('probe', RuntimeWarning)"],
            capture_output=True, text=True, env=env, timeout=120,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("RuntimeWarning: probe", completed.stderr)


class FacadeTests(unittest.TestCase):
    def setUp(self):
        self.parser = Parser(output_encoding="iast")

    def test_the_quiet_call_returns_none_without_a_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertIsNone(self.parser._split_or_none(NO_SPLIT))
        self.assertEqual(caught, [])

    def test_the_public_call_still_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertIsNone(self.parser.split(NO_SPLIT))
        self.assertEqual([str(item.message) for item in caught], [Parser.NO_SPLIT_WARNING])

    def test_both_calls_return_the_same_splits(self):
        quiet = self.parser._split_or_none("yogaścittavṛttinirodhaḥ", limit=3)
        public = self.parser.split("yogaścittavṛttinirodhaḥ", limit=3)
        self.assertEqual([str(split) for split in quiet], [str(split) for split in public])


@unittest.skipUnless(get_database_path().exists(), "lexicon database is not installed")
class PipelineTests(unittest.TestCase):
    def test_an_unsplittable_piece_raises_no_warning(self):
        from process_sanskrit.functions.sandhiSplitter import analyze_sandhi

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertEqual(analyze_sandhi(NO_SPLIT).split, [NO_SPLIT])
        self.assertEqual([str(item.message) for item in caught], [])


if __name__ == "__main__":
    unittest.main()
