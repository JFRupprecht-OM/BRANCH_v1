import ast
import os
import subprocess
import sys
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
AGE_ROOT = REPOSITORY_ROOT / "src" / "branch" / "age"


class ImportBoundaryTests(unittest.TestCase):
    def test_age_does_not_import_other_scientific_modules_or_reference(self):
        forbidden = ("branch.seg", "branch.bud", "branch.track", "reference", "napari")
        offenders = []
        for path in AGE_ROOT.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for name in names:
                    if any(name == item or name.startswith(item + ".") for item in forbidden):
                        offenders.append(f"{path.name}: {name}")
        self.assertEqual(offenders, [])

    def test_public_package_import_is_lazy(self):
        environment = dict(os.environ)
        source = str(REPOSITORY_ROOT / "src")
        environment["PYTHONPATH"] = source + os.pathsep + environment.get("PYTHONPATH", "")
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import branch.age; "
                "assert 'torch' not in sys.modules; "
                "assert 'branch.age.inference' not in sys.modules",
            ],
            cwd=str(REPOSITORY_ROOT),
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_root_package_advertises_age_without_eager_import(self):
        environment = dict(os.environ)
        source = str(REPOSITORY_ROOT / "src")
        environment["PYTHONPATH"] = source + os.pathsep + environment.get("PYTHONPATH", "")
        completed = subprocess.run(
            [
                sys.executable,
                "-c",
                "import branch; assert 'age' in branch.__all__; "
                "assert 'age' not in branch.__dict__",
            ],
            cwd=str(REPOSITORY_ROOT),
            env=environment,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()
