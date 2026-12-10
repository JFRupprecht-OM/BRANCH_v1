import os
import tempfile
import unittest
from pathlib import Path

from branch.shared.paths import DataPathError, repository_root, resolve_output, safe_child


class SharedPathTests(unittest.TestCase):
    def test_repository_root_does_not_depend_on_cwd(self):
        expected = Path(__file__).resolve().parents[2]
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as temporary:
            try:
                os.chdir(temporary)
                self.assertEqual(repository_root(), expected)
            finally:
                os.chdir(str(previous))

    def test_output_override_and_safe_child(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = resolve_output('seg', 'fixture', 'metrics/result.json', temporary)
            self.assertEqual(output, Path(temporary).resolve() / 'seg' / 'fixture' / 'metrics' / 'result.json')
            with self.assertRaises(DataPathError):
                safe_child(output.parent, '../escape.json')


if __name__ == '__main__':
    unittest.main()
