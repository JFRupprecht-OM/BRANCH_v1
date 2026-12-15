"""Distribution and boundary contracts for the plugin.

No current test elsewhere loads the manifest or checks that the science packages
stay free of GUI imports, so both are asserted here and both are mandatory: an
editable install hides a missing wheel resource, and local success would not
prove a distributed plugin works.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPOSITORY_ROOT / "src" / "branch_napari" / "napari.yaml"

WIDGET_TITLES = (
    "BRANCH.SEG + TRACK — Inference",
    "BRANCH.BUD — Inference",
    "BRANCH.AGE — Inference",
    "BRANCH.TOT — Overall dynamics",
)


def _parse_manifest() -> dict:
    """Parse the manifest without requiring PyYAML.

    The repository has no YAML dependency, and adding one for a nine-line file
    would be its own liability. Only the shape this manifest actually uses is
    supported.
    """
    payload: dict = {}
    contributions: dict = {}
    current_list = None
    current_item = None
    for raw in MANIFEST.read_text(encoding="utf-8").splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip())
        line = raw.strip()
        if indent == 0 and line.endswith(":"):
            key = line[:-1]
            if key == "contributions":
                payload[key] = contributions
                current_list = None
            continue
        if indent == 0 and ": " in line:
            key, value = line.split(": ", 1)
            payload[key] = value.strip()
            continue
        if indent == 2 and line.endswith(":"):
            current_list = contributions.setdefault(line[:-1], [])
            continue
        if line.startswith("- ") and current_list is not None:
            current_item = {}
            current_list.append(current_item)
            line = line[2:]
        if current_item is not None and ": " in line:
            key, value = line.split(": ", 1)
            current_item[key] = value.strip()
    return payload


class ManifestTests(unittest.TestCase):
    def test_manifest_exists_and_names_the_distribution(self) -> None:
        self.assertTrue(MANIFEST.is_file(), "npe2 requires the manifest inside the distribution")
        payload = _parse_manifest()
        self.assertEqual(payload["name"], "branch-method",
                         "npe2 requires the manifest name to match the distribution name")

    def test_four_widgets_are_contributed_with_backing_commands(self) -> None:
        contributions = _parse_manifest()["contributions"]
        commands = contributions["commands"]
        widgets = contributions["widgets"]
        self.assertEqual(len(commands), len(WIDGET_TITLES))
        self.assertEqual(len(widgets), len(WIDGET_TITLES))
        command_ids = {command["id"] for command in commands}
        self.assertEqual({widget["command"] for widget in widgets}, command_ids,
                         "every widget contribution needs a matching command record")
        self.assertEqual({widget["display_name"] for widget in widgets}, set(WIDGET_TITLES))

    def test_command_targets_are_widget_classes_with_viewer_injection(self) -> None:
        for command in _parse_manifest()["contributions"]["commands"]:
            module_name, _, attribute = command["python_name"].partition(":")
            self.assertTrue(module_name.startswith("branch_napari."))
            source = REPOSITORY_ROOT / "src" / Path(*module_name.split("."))
            source = source.with_suffix(".py")
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
            classes = {
                node.name: node for node in tree.body if isinstance(node, ast.ClassDef)
            }
            self.assertIn(attribute, classes, f"missing widget class {command['python_name']}")
            constructors = [
                node for node in classes[attribute].body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == "__init__"
            ]
            self.assertEqual(len(constructors), 1)
            parameters = [argument.arg for argument in constructors[0].args.args]
            self.assertIn(
                "napari_viewer",
                parameters,
                "Napari 0.6 inspects the contributed class constructor before injecting its viewer",
            )

    def test_packaging_declares_the_entry_point_and_package_data(self) -> None:
        text = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('[project.entry-points."napari.manifest"]', text,
                      "without the entry point the plugin is undiscoverable")
        self.assertIn('branch-method = "branch_napari:napari.yaml"', text)
        self.assertIn("[tool.setuptools.package-data]", text,
                      "without package data the wheel ships no manifest")
        self.assertIn('branch_napari = ["napari.yaml"]', text)

    def test_setup_shim_matches_pyproject(self) -> None:
        """A stale shim can produce different metadata under older pip."""
        text = (REPOSITORY_ROOT / "setup.py").read_text(encoding="utf-8")
        for fragment in ("napari.manifest", "branch_napari", "napari.yaml", ">=3.10"):
            self.assertIn(fragment, text)

    def test_requires_python_matches_the_pinned_environment(self) -> None:
        text = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('requires-python = ">=3.10,<3.11"', text)


class ImportBoundaryTests(unittest.TestCase):
    def test_science_packages_do_not_import_gui_modules(self) -> None:
        """The inverse of the existing BUD boundary scan.

        ``docs/BRANCH_BUD_IMPLEMENTATION_PLAN.md:69``: do not make Napari a
        runtime dependency.
        """
        root = REPOSITORY_ROOT / "src" / "branch"
        forbidden = ("napari", "magicgui", "qtpy", "PyQt5", "PySide2", "PySide6", "branch_napari")
        violations = []
        for path in sorted(root.rglob("*.py")):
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
                        violations.append(f"{path.relative_to(root)}:{name}")
        self.assertEqual(violations, [])

    def test_pure_plugin_modules_do_not_import_qt(self) -> None:
        """Shared plugin helpers must stay testable without a Qt binding."""
        root = REPOSITORY_ROOT / "src" / "branch_napari"
        forbidden = ("napari", "magicgui", "qtpy", "PyQt5", "PySide2", "PySide6")
        violations = []
        for name in ("_core.py", "_examples.py", "_movie.py"):
            path = root / name
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for item in names:
                    if any(item == bad or item.startswith(bad + ".") for bad in forbidden):
                        violations.append(f"{name}:{item}")
        self.assertEqual(violations, [])

    def test_package_import_costs_no_qt_import(self) -> None:
        import subprocess
        import sys

        script = (
            "import sys, branch_napari;"
            "bad=[m for m in sys.modules if m.split('.')[0] in "
            "{'qtpy','PyQt5','PySide2','PySide6','napari','magicgui'}];"
            "print(','.join(sorted(bad)))"
        )
        completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                                   cwd=str(REPOSITORY_ROOT))
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "",
                         "importing branch_napari must not pull in Qt or napari")


if __name__ == "__main__":
    unittest.main()
