"""Where BRANCH finds its runtime resources and keeps its data, in a checkout and installed.

The installed situation is simulated here by making ``checkout_root`` answer
``None``; ``tests/distribution/test_distribution.py`` exercises a real built wheel.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from branch import locations
from branch.locations import (
    RUNTIME_RESOURCES,
    USER_FOLDER_NAME,
    checkout_root,
    default_data_root,
    resource_path,
    resource_root,
)
from branch.shared import paths
from branch.shared.paths import DataPathError, require_checkout, resolve_output

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CONFIG = REPOSITORY_ROOT / "config"
DATA_VARIABLES = ("VALIDATION_DATA_ROOT", "VALIDATION_MODEL_ROOT", "VALIDATION_OUTPUT_ROOT")


def _without_data_variables():
    cleaned = {name: value for name, value in os.environ.items() if name not in DATA_VARIABLES}
    return mock.patch.dict(os.environ, cleaned, clear=True)


class CheckoutTests(unittest.TestCase):
    def test_the_checkout_is_recognised_and_keeps_its_folders(self) -> None:
        self.assertEqual(checkout_root(), REPOSITORY_ROOT)
        self.assertEqual(resource_root(), CONFIG)
        self.assertEqual(default_data_root(), REPOSITORY_ROOT / "data")
        self.assertEqual(require_checkout("this test"), REPOSITORY_ROOT)

    def test_every_runtime_resource_exists_in_config(self) -> None:
        for name in RUNTIME_RESOURCES:
            with self.subTest(resource=name):
                self.assertTrue(resource_path(name).is_file(), name)

    def test_resource_names_cannot_leave_the_folder(self) -> None:
        for name in ("", "..", "../pyproject.toml", "model_releases/../../setup.py"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    resource_path(name)


class ResourceListTests(unittest.TestCase):
    """One list, written in three places that cannot import one another."""

    def test_setup_py_copies_the_same_list(self) -> None:
        tree = ast.parse((REPOSITORY_ROOT / "setup.py").read_text(encoding="utf-8"))
        found = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "RUNTIME_RESOURCES" for target in node.targets
            ):
                found = tuple(ast.literal_eval(node.value))
        self.assertEqual(found, RUNTIME_RESOURCES)
        self.assertIn("cmdclass={'build_py': build_py}", (REPOSITORY_ROOT / "setup.py").read_text(encoding="utf-8"))

    def test_manifest_puts_them_in_the_source_archive(self) -> None:
        lines = [line.strip() for line in (REPOSITORY_ROOT / "MANIFEST.in").read_text(encoding="utf-8").splitlines()]
        self.assertIn("include LICENSE", lines)
        for name in RUNTIME_RESOURCES:
            with self.subTest(resource=name):
                if name.startswith("model_releases/"):
                    self.assertIn("recursive-include config/model_releases *.json", lines)
                else:
                    self.assertIn(f"include config/{name}", lines)

    def test_every_release_record_is_listed_and_nothing_else(self) -> None:
        on_disk = {f"model_releases/{path.name}" for path in (CONFIG / "model_releases").glob("*.json")}
        listed = {name for name in RUNTIME_RESOURCES if name.startswith("model_releases/")}
        self.assertEqual(listed, on_disk)

    def test_registry_records_are_listed_and_keep_their_pinned_bytes(self) -> None:
        registry = json.loads((CONFIG / "model_registry.json").read_text(encoding="utf-8"))
        checked = 0
        for entry in registry["artifacts"]:
            record = entry["release_record"]
            if record is None:
                continue
            with self.subTest(artifact=entry["artifact_id"]):
                self.assertIn(record, RUNTIME_RESOURCES)
                digest = hashlib.sha256((CONFIG / record).read_bytes()).hexdigest()
                self.assertEqual(digest, entry["release_record_sha256"])
                checked += 1
        self.assertGreaterEqual(checked, 4)


class PackageIndexPageTests(unittest.TestCase):
    """The page shown by the package index (``packaging/pypi/README.md``) must stay true to the code."""

    PAGE = REPOSITORY_ROOT / "packaging" / "pypi" / "README.md"
    REPOSITORY_URL = "https://github.com/JFRupprecht-OM/BRANCH_v1"

    def setUp(self) -> None:
        self.text = self.PAGE.read_text(encoding="utf-8")

    def test_it_is_the_long_description_of_both_packaging_files(self) -> None:
        pyproject = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('readme = {file = "packaging/pypi/README.md", content-type = "text/markdown"}', pyproject)
        setup = (REPOSITORY_ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn("os.path.join(HERE, 'packaging', 'pypi', 'README.md')", setup)
        self.assertIn("long_description_content_type='text/markdown'", setup)
        self.assertIn("include packaging/pypi/README.md", (REPOSITORY_ROOT / "MANIFEST.in").read_text(encoding="utf-8"))

    def test_every_link_is_absolute_and_those_into_the_repository_exist(self) -> None:
        import re

        targets = re.findall(r"\]\(([^)]+)\)", self.text) + re.findall(r"<(https?://[^>]+)>", self.text)
        self.assertGreater(len(targets), 8)
        readme = (REPOSITORY_ROOT / "README.md").read_text(encoding="utf-8")
        for target in targets:
            with self.subTest(target=target):
                self.assertTrue(target.startswith("https://"), "an index page has no neighbouring files")
                if target.startswith(self.REPOSITORY_URL + "/blob/main/"):
                    path = target.split("/blob/main/", 1)[1].split("#", 1)[0]
                    self.assertTrue((REPOSITORY_ROOT / path).is_file(), path)
                elif target.startswith(self.REPOSITORY_URL + "#"):
                    heading = target.split("#", 1)[1]
                    self.assertRegex(readme, rf"(?im)^##+ {heading}\s*$")

    def test_it_names_the_docks_and_buttons_as_the_plugin_does(self) -> None:
        import re

        from branch_napari._worker import GET_MODELS_BUTTON_TEXT

        manifest = (REPOSITORY_ROOT / "src" / "branch_napari" / "napari.yaml").read_text(encoding="utf-8")
        names = re.findall(r"(?m)^\s+display_name: (.+)$", manifest)
        self.assertEqual(len(names), 4)
        for name in names:
            self.assertIn(f"**{name.strip()}**", self.text)
        for label in (GET_MODELS_BUTTON_TEXT, "Open results folder", "Advanced configuration"):
            self.assertIn(f"**{label}**", self.text)

    def test_its_install_lines_ask_for_versions_the_package_accepts_and_that_were_measured(self) -> None:
        import re

        from branch_napari._device import CARD_INSTALL_LINE, CARD_REPAIR_LINE, MEASURED_BUILDS

        # The line for a computer without a card, and the one for a card: the same on Windows and Linux.
        self.assertIn('python -m pip install "branch-method[napari]"\n', self.text)
        (line,) = [line for line in self.text.splitlines() if "--extra-index-url" in line]
        self.assertEqual(line, CARD_INSTALL_LINE, "the page and the dock give one and the same line")
        index = re.search(r"/whl/(cu\d+)$", line).group(1)
        # That line names no PyTorch version: the package's own bounds select it. torchvision stops at
        # 0.29.1 and, on Python 3.10, torch at 2.14.1 (2.15 requires Python 3.11); of the two builds of
        # that version, pip prefers the one of PyTorch's site, whose version carries the +cu130 label.
        pyproject = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('"torchvision>=0.20.1,<=0.29.1"', pyproject)
        self.assertIn('"torch>=2.5.1,<2.15"', pyproject)
        self.assertIn(f"2.14.1+{index}", {build.torch for build in MEASURED_BUILDS},
                      "the docks take the card by themselves only for a measured build")
        self.assertIn(f'"torch==2.14.1+{index}"', CARD_REPAIR_LINE)
        self.assertIn(f'"torchvision==0.29.1+{index}"', CARD_REPAIR_LINE)

    def test_it_states_the_python_version_and_the_licences(self) -> None:
        self.assertIn("Python 3.10", self.text)
        self.assertIn("MIT License", self.text)
        self.assertIn("CC BY-NC 4.0", self.text)
        self.assertIn("10.5281/zenodo.23762033", self.text)
        self.assertIn("10.64898/2026.12.11.773244", self.text)


class CondaRecipeTests(unittest.TestCase):
    """The local Conda recipe repeats the requirements of ``pyproject.toml``; they must agree."""

    RECIPE = REPOSITORY_ROOT / "packaging" / "conda" / "recipe" / "meta.yaml"
    CONDA_NAMES = {"torch": "pytorch"}

    @staticmethod
    def _normalized(requirement: str) -> tuple:
        for index, character in enumerate(requirement):
            if character in "<>=!~":
                name, clauses = requirement[:index], requirement[index:]
                return name.strip(), frozenset(clause.strip() for clause in clauses.split(","))
        return requirement.strip(), frozenset()

    def _project_requirements(self) -> dict:
        import re

        text = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        block = text.split("dependencies = [", 1)[1].split("\n]", 1)[0]
        found = dict(self._normalized(item) for item in re.findall(r'(?m)^\s*"([^"]+)",\s*$', block))
        return {self.CONDA_NAMES.get(name, name): clauses for name, clauses in found.items()}

    SYSTEMS = {"__win": "win", "__linux": "linux", "__osx": "osx"}

    def _recipe_lines(self, output: str) -> list:
        """The run requirements of one output as ``(name, clauses, selector)``; the selector may be empty."""
        text = self.RECIPE.read_text(encoding="utf-8")
        section = text.split(f"- name: {output}\n", 1)[1].split("\n  - name: ", 1)[0]
        run = section.split("      run:\n", 1)[1].split("    test:", 1)[0]
        lines = []
        for line in run.splitlines():
            line = line.strip()
            if not line.startswith("- ") or "{{" in line:
                continue
            requirement, _, selector = line[2:].partition("#")
            name, _, clauses = requirement.strip().partition(" ")
            lines.append((name, clauses.strip(), selector.strip()))
        return lines

    def _recipe_requirements(self, output: str) -> dict:
        """The requirements that hold on every system: no selector, and not a system's own marker."""
        return {
            name: frozenset(clause.strip() for clause in clauses.split(",") if clause.strip())
            for name, clauses, selector in self._recipe_lines(output)
            if not selector and name not in self.SYSTEMS
        }

    def test_the_code_output_requires_what_the_project_requires(self) -> None:
        recipe = self._recipe_requirements("branch-method")
        python = recipe.pop("python")
        self.assertEqual(python, {">=3.10", "<3.11"})
        self.assertIn('requires-python = ">=3.10,<3.11"', (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        project = self._project_requirements()
        # PyTorch: the wheel carries the range of versions BRANCH was run with; the
        # Conda recipe names one exact version inside it, because a Conda solver
        # given the range picked a version that was never run (2.10.0).
        # PyTorch is named once per group of systems (below); torchvision once for all.
        # Both outputs name it: a solver chooses the CUDA build reliably only for a
        # direct requirement of the package that was asked for.
        for output in ("branch-method", "branch-method-napari"):
            per_system = [line for line in self._recipe_lines(output) if line[0] == "pytorch"]
            self.assertEqual(
                per_system,
                [("pytorch", "2.13.0 *mkl*", "[win or linux64]"), ("pytorch", "2.13.0.*", "[not (win or linux64)]")],
                f"{output}: the measured mkl variant where it exists, the only variant elsewhere",
            )
        self.assertEqual(recipe.pop("torchvision"), {"0.28.0.*"})
        for name, version in (("pytorch", "2.13.0"), ("torchvision", "0.28.0")):
            with self.subTest(package=name):
                bounds = {clause[:2].rstrip("0123456789."): clause.lstrip("<>=") for clause in project.pop(name)}
                as_tuple = lambda text: tuple(int(part) for part in text.split("."))
                self.assertGreaterEqual(as_tuple(version), as_tuple(bounds[">="]))
                if "<=" in bounds:  # torchvision stops at the newest version that was run
                    self.assertLessEqual(as_tuple(version), as_tuple(bounds["<="]))
                else:
                    self.assertLess(as_tuple(version), as_tuple(bounds["<"]))
        self.assertEqual(recipe, project)

    def test_each_output_is_built_once_per_system(self) -> None:
        """A requirement that differs by system needs one build per system, each marked with its system."""
        text = self.RECIPE.read_text(encoding="utf-8")
        for output in ("branch-method", "branch-method-napari"):
            with self.subTest(output=output):
                markers = [(name, selector) for name, _, selector in self._recipe_lines(output) if name in self.SYSTEMS]
                self.assertEqual(markers, [(name, f"[{system}]") for name, system in self.SYSTEMS.items()])
                section = text.split(f"- name: {output}\n", 1)[1].split("    requirements:", 1)[0]
                for system in self.SYSTEMS.values():
                    self.assertRegex(section, rf"(?m)^      string: {system}_.*# \[{system}\]$")

    def test_the_gui_output_pins_the_tested_profile_and_the_same_code(self) -> None:
        text = self.RECIPE.read_text(encoding="utf-8")
        recipe = self._recipe_requirements("branch-method-napari")
        self.assertEqual(recipe["napari"], {"==0.6.6"})
        self.assertIn("pyqt", recipe)
        self.assertIn('{{ pin_subpackage("branch-method", exact=True) }}', text)
        self.assertIn('{% set version = "1.0.0" %}', text)
        self.assertIn('version = "1.0.0"', (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


class InstalledPackageTests(unittest.TestCase):
    """What the resolvers answer when there is no checkout."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.home = Path(self._temporary.name).resolve() / "home"
        self.home.mkdir()
        patches = (
            mock.patch.object(locations, "checkout_root", return_value=None),
            mock.patch.object(paths, "checkout_root", return_value=None),
            mock.patch("pathlib.Path.home", return_value=self.home),
            _without_data_variables(),
        )
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self._temporary.cleanup)

    def test_resources_come_from_inside_the_package(self) -> None:
        root = resource_root()
        self.assertEqual(root.name, "_resources")
        self.assertEqual(root.parent.name, "branch")

    def test_data_live_under_the_user_folder(self) -> None:
        from branch.models.cache import model_root

        self.assertEqual(default_data_root(), self.home / USER_FOLDER_NAME)
        self.assertEqual(model_root(), (self.home / USER_FOLDER_NAME / "models").resolve())
        self.assertFalse((self.home / USER_FOLDER_NAME).exists(), "asking for a location must create nothing")

    def test_results_go_to_the_user_folder(self) -> None:
        output = resolve_output("seg", "movie")
        self.assertEqual(output, (self.home / USER_FOLDER_NAME / "outputs" / "seg" / "movie").resolve())
        self.assertTrue(output.is_dir())

    def test_environment_variables_and_flags_still_win(self) -> None:
        from branch.models.cache import model_root

        elsewhere = Path(self._temporary.name).resolve() / "elsewhere"
        with mock.patch.dict(os.environ, {"VALIDATION_DATA_ROOT": str(elsewhere)}):
            self.assertEqual(model_root(), elsewhere / "models")
            with mock.patch.dict(os.environ, {"VALIDATION_MODEL_ROOT": str(elsewhere / "m")}):
                self.assertEqual(model_root(), elsewhere / "m")
                self.assertEqual(model_root(elsewhere / "explicit"), elsewhere / "explicit")
        with mock.patch.dict(os.environ, {"VALIDATION_OUTPUT_ROOT": str(elsewhere / "out")}):
            self.assertEqual(resolve_output("seg", "movie"), elsewhere / "out" / "seg" / "movie")
        self.assertFalse((self.home / USER_FOLDER_NAME).exists())

    def test_commands_that_need_the_source_tree_say_so(self) -> None:
        with self.assertRaises(DataPathError) as raised:
            require_checkout("AGE training")
        self.assertIn("AGE training needs a BRANCH source checkout", str(raised.exception))

    def test_the_plugin_trusts_the_same_model_folder(self) -> None:
        from branch_napari._core import configured_model_roots

        self.assertEqual(configured_model_roots(), ((self.home / USER_FOLDER_NAME / "models").resolve(),))


class ImportOrderTests(unittest.TestCase):
    """``branch.models`` imports PyTorch; it must not pull the TIFF stack in after it."""

    @staticmethod
    def _modules(path: Path) -> set:
        found = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                found.add(node.module)
        return found

    def test_locations_imports_the_standard_library_only(self) -> None:
        modules = self._modules(REPOSITORY_ROOT / "src" / "branch" / "locations.py")
        self.assertEqual(modules, {"__future__", "dataclasses", "importlib.resources", "pathlib", "typing"})

    def test_models_do_not_import_the_shared_package(self) -> None:
        for path in sorted((REPOSITORY_ROOT / "src" / "branch" / "models").glob("*.py")):
            with self.subTest(module=path.name):
                self.assertFalse(any(name.startswith("branch.shared") for name in self._modules(path)))


if __name__ == "__main__":
    unittest.main()
