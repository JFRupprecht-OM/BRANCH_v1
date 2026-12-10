import ast
import unittest
from pathlib import Path


class ImportBoundaryTests(unittest.TestCase):
    def test_bud_does_not_import_other_branch_science_modules_or_reference(self):
        root = Path(__file__).resolve().parents[2] / "src" / "branch" / "bud"
        forbidden = ("branch.seg", "branch.track", "branch.age", "branch.cut", "branch.gan", "reference")
        violations = []
        for path in sorted(root.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    if any(name == item or name.startswith(item + ".") for item in forbidden):
                        violations.append(f"{path.name}:{name}")
        self.assertEqual(violations, [])


if __name__ == "__main__":
    unittest.main()
