"""Branch.Cut must stay independently importable.

Two properties, checked two ways: an AST scan for what the source *says* it
imports, and a live import in a clean subprocess for what actually lands in
``sys.modules``. A lazy ``__getattr__`` can satisfy the first and violate the
second.

Figure 2 draws SEG and AGE upstream of CUT. The boundary with both is an
array, not an import: Branch.Cut reads a skeleton label stack and two age
maps, whoever produced them.
"""

import ast
import subprocess
import sys
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE = REPOSITORY_ROOT / "src" / "branch"
PACKAGE = SOURCE / "cut"

#: Other science modules, the plugin, and the reference tree.
FORBIDDEN_MODULES = ("branch.seg", "branch.bud", "branch.track", "branch.age",
                     "branch.gan", "branch.models", "branch.presentation",
                     "branch_napari", "reference")

#: Heavy or optional stacks. torch because Branch.Cut has no model; napari and
#: Qt because the plugin is a separate top-level package; matplotlib because
#: plotting does not belong in the algorithm; pdb because the delivered code's
#: debugger stops are replaced by errors.
FORBIDDEN_RUNTIME = ("torch", "napari", "magicgui", "qtpy", "PyQt5", "matplotlib", "pdb")

#: Modules that must import without the graph stack, so the schema and the
#: configuration can be read anywhere.
GRAPH_FREE_MODULES = ("contracts.py", "config.py", "stability.py", "evaluation.py")

#: Packages that must never import Branch.Cut: it is downstream of them.
UPSTREAM_PACKAGES = ("seg", "bud", "track", "age")

EXPECTED_PUBLIC_API = [
    "CutConfig",
    "CutConfigError",
    "CutError",
    "CutFrameResult",
    "CutIOError",
    "CutMetricError",
    "CutMovieResult",
    "CutPoint",
    "CutSearch",
    "LegacyStability",
    "WmaeOptions",
    "compare_structures",
    "cut_frame",
    "cut_movie",
    "evaluate_open_cycles",
    "get_cut_points",
    "legacy_stability",
    "make_graph",
    "prepare_frame",
    "tip2tip_score",
    "to_graph",
    "write_cut_result",
]

MODULES = tuple(
    "branch.cut" if name == "__init__" else f"branch.cut.{name}"
    for name in ("__init__", "cli", "config", "contracts", "cycles", "evaluation",
                 "graph", "io", "metrics", "pipeline", "stability")
)


def _imported_names(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:  # relative import, inside the package
                continue
            yield node.module or ""


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=str(REPOSITORY_ROOT), check=False)


class ImportBoundaryTests(unittest.TestCase):
    def test_cut_does_not_import_other_science_modules_or_reference(self) -> None:
        violations = []
        for path in sorted(PACKAGE.rglob("*.py")):
            for name in _imported_names(path):
                for forbidden in FORBIDDEN_MODULES:
                    if name == forbidden or name.startswith(forbidden + "."):
                        violations.append(f"{path.relative_to(PACKAGE)}: {name}")
        self.assertEqual(violations, [])

    def test_cut_does_not_import_torch_qt_plotting_or_the_debugger(self) -> None:
        violations = []
        for path in sorted(PACKAGE.rglob("*.py")):
            for name in _imported_names(path):
                if name.split(".")[0] in FORBIDDEN_RUNTIME:
                    violations.append(f"{path.relative_to(PACKAGE)}: {name}")
        self.assertEqual(violations, [])

    def test_the_only_branch_import_is_shared(self) -> None:
        violations = []
        for path in sorted(PACKAGE.rglob("*.py")):
            for name in _imported_names(path):
                if name == "branch" or name.startswith("branch."):
                    if not (name == "branch.shared" or name.startswith("branch.shared.")
                            or name == "branch.cut" or name.startswith("branch.cut.")):
                        violations.append(f"{path.relative_to(PACKAGE)}: {name}")
        self.assertEqual(violations, [])

    def test_schema_modules_do_not_import_the_graph_stack(self) -> None:
        violations = []
        for name in GRAPH_FREE_MODULES:
            for imported in _imported_names(PACKAGE / name):
                if imported.split(".")[0] in ("networkx", "skan"):
                    violations.append(f"{name}: {imported}")
        self.assertEqual(violations, [])

    def test_upstream_packages_do_not_import_cut(self) -> None:
        violations = []
        for package in UPSTREAM_PACKAGES:
            for path in sorted((SOURCE / package).rglob("*.py")):
                for name in _imported_names(path):
                    if name == "branch.cut" or name.startswith("branch.cut."):
                        violations.append(f"{package}/{path.name}: {name}")
        self.assertEqual(violations, [])

    def test_every_module_imports_in_a_clean_subprocess(self) -> None:
        completed = _run(
            "from importlib import import_module; "
            f"[import_module(module) for module in {MODULES!r}]")
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_importing_branch_cut_pulls_in_no_heavy_dependency(self) -> None:
        """The lazy export map must not be defeated at import time.

        Run in a subprocess: the parent test process has already imported
        networkx and torch through other suites.
        """
        completed = _run(
            "import sys; import branch.cut; "
            f"bad = sorted(m for m in {FORBIDDEN_RUNTIME + ('networkx', 'skan')!r} "
            "if m in sys.modules); print(','.join(bad))")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "",
                         "import branch.cut pulled in a dependency it should not")

    def test_a_full_run_imports_no_forbidden_module(self) -> None:
        """Even with every module loaded, nothing forbidden is in the process."""
        completed = _run(
            "import sys; from importlib import import_module; "
            f"[import_module(module) for module in {MODULES!r}]; "
            f"bad = sorted(m for m in {FORBIDDEN_RUNTIME[:-1]!r} if m in sys.modules); "
            "bad += sorted(m for m in sys.modules if m.startswith(("
            "'branch.seg', 'branch.bud', 'branch.track', 'branch.age', 'branch_napari'))); "
            "print(','.join(bad))")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "")

    def test_root_package_advertises_cut_without_eager_import(self) -> None:
        completed = _run(
            "import branch; assert 'cut' in branch.__all__; "
            "assert 'cut' not in branch.__dict__")
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_every_public_export_resolves(self) -> None:
        import branch.cut as cut

        self.assertEqual(cut.__all__, EXPECTED_PUBLIC_API)
        for name in cut.__all__:
            with self.subTest(export=name):
                self.assertIsNotNone(getattr(cut, name))

    def test_unknown_attribute_raises_attribute_error(self) -> None:
        import branch.cut as cut

        with self.assertRaises(AttributeError):
            cut.no_such_export

    def test_setuptools_discovers_the_package(self) -> None:
        from setuptools import find_packages

        self.assertIn("branch.cut", find_packages(where=str(REPOSITORY_ROOT / "src")))


if __name__ == "__main__":
    unittest.main()
