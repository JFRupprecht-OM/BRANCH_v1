from __future__ import annotations

import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
PORTABLE_FILES = tuple((ROOT / "src" / "branch" / "models").glob("*.py")) + (
    ROOT / "src" / "branch" / "seg" / "portable.py",
    ROOT / "src" / "branch" / "bud" / "historical.py",
    ROOT / "src" / "branch" / "age" / "portable.py",
)


class PortableBoundaryTests(unittest.TestCase):
    def test_portable_paths_do_not_load_pickle_or_import_conversion_tools(self) -> None:
        for path in PORTABLE_FILES:
            with self.subTest(path=path.relative_to(ROOT)):
                text = path.read_text(encoding="utf-8")
                tree = ast.parse(text)
                self.assertNotIn("weights_only=False", text)
                self.assertNotIn("torch.load", text)
                self.assertNotIn("pickle.load", text)
                self.assertNotIn("tools.legacy_model_conversion", text)
                imports = {
                    alias.name
                    for node in ast.walk(tree)
                    if isinstance(node, (ast.Import, ast.ImportFrom))
                    for alias in node.names
                }
                self.assertFalse(any(name.startswith(("napari", "qtpy", "PyQt5")) for name in imports))

    def test_common_models_package_does_not_construct_science_models(self) -> None:
        for path in (ROOT / "src" / "branch" / "models").glob("*.py"):
            text = path.read_text(encoding="utf-8")
            tree = ast.parse(text)
            imported_modules = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported_modules.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_modules.append(node.module)
            with self.subTest(path=path.name):
                self.assertFalse(
                    any(
                        module.startswith(("branch.seg", "branch.bud", "branch.age"))
                        for module in imported_modules
                    )
                )

    def test_no_canonical_source_imports_conversion_tooling(self) -> None:
        for path in (ROOT / "src" / "branch").rglob("*.py"):
            with self.subTest(path=path.relative_to(ROOT)):
                self.assertNotIn(
                    "tools.legacy_model_conversion",
                    path.read_text(encoding="utf-8"),
                )


if __name__ == "__main__":
    unittest.main()
