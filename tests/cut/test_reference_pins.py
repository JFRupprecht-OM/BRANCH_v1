"""The delivered cut code on disk is the one the port was written from.

``branch.cut.io.LEGACY_SOURCES`` records the SHA-256 of the three delivered
files, and every run manifest carries them. If a file changes, the port, the
runner's line numbers and the equivalence tests all describe another code, and
this test says so first. Skips when the delivery folder is absent.
"""

import unittest

from branch.cut.io import LEGACY_SOURCES, LEGACY_VERSION
from branch.shared.tiff import sha256_file
from tests.cut import _legacy_runner
from tests.cut.fixtures import DELIVERED_FILES, DELIVERY, legacy_available


class ReferencePinTests(unittest.TestCase):
    def setUp(self) -> None:
        if not legacy_available():
            self.skipTest(f"the delivered cut code is not at {DELIVERY}")

    def test_the_pinned_files_are_the_three_production_files(self) -> None:
        self.assertEqual(sorted(LEGACY_SOURCES), sorted(DELIVERED_FILES))
        self.assertEqual(LEGACY_VERSION, "2025-06-04")

    def test_delivered_files_match_their_pins(self) -> None:
        for name, expected in LEGACY_SOURCES.items():
            with self.subTest(file=name):
                self.assertEqual(sha256_file(DELIVERY / name), expected)

    def test_the_runner_pins_the_same_run_script(self) -> None:
        self.assertEqual(_legacy_runner.RUN_SCRIPT_SHA256,
                         LEGACY_SOURCES[_legacy_runner.RUN_SCRIPT])

    def test_the_runner_executes_the_expected_lines(self) -> None:
        """Lines 50-159: from the empty skeleton list to the uint8 conversion."""
        lines = (DELIVERY / _legacy_runner.RUN_SCRIPT).read_text(encoding="utf-8").splitlines()
        first = lines[_legacy_runner.BODY_FIRST_LINE - 1].strip()
        last = lines[_legacy_runner.BODY_LAST_LINE - 1].strip()
        self.assertEqual(first, "skeleton = []")
        self.assertEqual(last, "contact_skeleton = np.array(contact_skeleton).astype(np.uint8)")
        # The stability rule the port reproduces is inside that body.
        body = "\n".join(lines[_legacy_runner.BODY_FIRST_LINE - 1:_legacy_runner.BODY_LAST_LINE])
        self.assertIn("stability = np.minimum(forward_stability,backward_stability)", body)

    def test_no_bytecode_of_this_interpreter_was_written_into_the_delivery(self) -> None:
        """The delivered code is run with ``python -B``; the folder stays as delivered."""
        import sys

        tag = sys.implementation.cache_tag
        written = sorted(str(path.relative_to(DELIVERY))
                         for path in DELIVERY.rglob(f"*.{tag}.pyc"))
        self.assertEqual(written, [])


if __name__ == "__main__":
    unittest.main()
