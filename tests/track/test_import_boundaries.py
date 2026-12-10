"""Branch.Track must stay independently importable and graph-stack free.

Two separate properties, checked two ways: an AST scan for what the source
*says* it imports, and a live import for what actually lands in ``sys.modules``.
A lazy ``__getattr__`` can satisfy the first and violate the second.
"""

import ast
import subprocess
import sys
import unittest
from importlib.util import resolve_name
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PACKAGE = REPOSITORY_ROOT / "src" / "branch" / "track"

#: Other science modules, and the reference tree. Branch.Track consumes skeleton
#: label stacks, so it must not reach into branch.seg even though Figure 2 draws
#: SEG upstream of it -- the boundary is an array, not an import.
FORBIDDEN_MODULES = ("branch.seg", "branch.bud", "branch.age", "branch.cut",
                     "branch.gan", "reference")

#: Heavy or optional stacks. torch because Branch.Track is algorithmic and has
#: no model; napari/Qt because the plugin is a separate top-level package;
#: matplotlib because plotting belongs in notebooks; rustworkx because the
#: reference imports it only for a converter this package does not port.
FORBIDDEN_RUNTIME = ("torch", "napari", "qtpy", "PyQt5", "matplotlib", "rustworkx")

#: Modules that must import without the graph stack, so the schema tests run
#: anywhere. networkx and skan may be imported by graph/matching later.
GRAPH_FREE_MODULES = (
    Path("contracts.py"),
    Path("config.py"),
    Path("labels.py"),
    Path("artifacts") / "serialization.py",
)

NEW_SUBPACKAGES = (
    "branch.track.graph",
    "branch.track.matching",
    "branch.track.analysis",
    "branch.track.artifacts",
    "branch.track.reporting",
)

NEW_MODULES = (
    "branch.track.graph",
    "branch.track.graph.construction",
    "branch.track.graph.paths",
    "branch.track.graph.detection",
    "branch.track.matching",
    "branch.track.matching.assignment",
    "branch.track.matching.costs",
    "branch.track.matching.linking",
    "branch.track.analysis",
    "branch.track.analysis.trajectories",
    "branch.track.analysis.branches",
    "branch.track.analysis.dynamics",
    "branch.track.artifacts",
    "branch.track.artifacts.serialization",
    "branch.track.artifacts.export",
    "branch.track.reporting",
    "branch.track.reporting.evaluation",
    "branch.track.reporting.visualization",
)

EXPECTED_PUBLIC_API = [
    "BRANCH_SORT_KINDS",
    "BranchError",
    "Detection",
    "EvaluationError",
    "ExportError",
    "GRAPH_BUILDERS",
    "LabelError",
    "LabelProfile",
    "Link",
    "Observation",
    "PROVENANCE_UNKNOWN",
    "SequenceMetadata",
    "TrackConfig",
    "TrackCancelled",
    "TrackConfigError",
    "TrackIOError",
    "TrackOutputs",
    "TrackResult",
    "TrackedBranch",
    "Trajectory",
    "adapt_frame",
    "aggregate_track_metrics",
    "branch_length_series",
    "build_graph",
    "build_graphs",
    "complete_track_score",
    "draw_roots",
    "draw_tracks",
    "evaluate_tracks",
    "extract_detections",
    "flow_match",
    "generate_ground_truth_tracks",
    "link_score",
    "track_fraction_score",
    "track_id_mask",
    "link_bases",
    "link_tips",
    "render_artifacts",
    "track_movie",
    "read_track_result",
    "read_track_table",
    "reconstruct_branches",
    "select_branches",
    "semantic_skeleton",
    "sparse_age_from_branches",
    "sparse_age_stack",
    "track_graphs",
    "track_sequence",
    "validate_labels",
    "write_track_result",
    "write_track_table",
]

LAYER_PREFIXES = (
    ("branch.track.contracts", 0),
    ("branch.track.config", 1),
    ("branch.track.labels", 1),
    ("branch.track.graph", 2),
    ("branch.track.matching", 3),
    ("branch.track.analysis", 4),
    ("branch.track.artifacts", 5),
    ("branch.track.reporting", 5),
    ("branch.track.pipeline", 6),
    ("branch.track.cli", 7),
    ("branch.track.__main__", 7),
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


def _module_name(path: Path) -> str:
    parts = path.relative_to(PACKAGE).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(("branch", "track", *parts))


def _internal_imports(path: Path):
    module_name = _module_name(path)
    package = module_name if path.name == "__init__.py" else module_name.rpartition(".")[0]
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "branch.track" or alias.name.startswith("branch.track."):
                    yield alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                target = resolve_name("." * node.level + (node.module or ""), package)
            else:
                target = node.module or ""
            if target == "branch.track" or target.startswith("branch.track."):
                yield target


def _layer(module_name: str):
    for prefix, layer in LAYER_PREFIXES:
        if module_name == prefix or module_name.startswith(prefix + "."):
            return layer
    return None


class ImportBoundaryTests(unittest.TestCase):
    def test_track_does_not_import_other_science_modules_or_reference(self) -> None:
        violations = []
        for path in sorted(PACKAGE.rglob("*.py")):
            for name in _imported_names(path):
                for forbidden in FORBIDDEN_MODULES:
                    if name == forbidden or name.startswith(forbidden + "."):
                        violations.append(f"{path.relative_to(PACKAGE)}: {name}")
        self.assertEqual(violations, [])

    def test_track_does_not_import_torch_qt_or_plotting(self) -> None:
        violations = []
        for path in sorted(PACKAGE.rglob("*.py")):
            for name in _imported_names(path):
                root = name.split(".")[0]
                if root in FORBIDDEN_RUNTIME:
                    violations.append(f"{path.relative_to(PACKAGE)}: {name}")
        self.assertEqual(violations, [])

    def test_contract_layer_does_not_import_the_graph_stack(self) -> None:
        """Foundation schemas and serialization stay graph-stack free."""
        violations = []
        for relative_path in GRAPH_FREE_MODULES:
            path = PACKAGE / relative_path
            for imported in _imported_names(path):
                if imported.split(".")[0] in ("networkx", "skan"):
                    violations.append(f"{relative_path}: {imported}")
            for imported in _internal_imports(path):
                if imported.startswith(("branch.track.graph",
                                        "branch.track.matching",
                                        "branch.track.analysis")):
                    violations.append(f"{relative_path}: {imported}")
        self.assertEqual(violations, [])

    def test_internal_imports_follow_the_layer_direction(self) -> None:
        violations = []
        for path in sorted(PACKAGE.rglob("*.py")):
            source = _module_name(path)
            source_layer = _layer(source)
            if source_layer is None:
                continue
            for target in _internal_imports(path):
                if target == "branch.track":
                    violations.append(f"{source} imports the public facade")
                    continue
                target_layer = _layer(target)
                if target_layer is not None and target_layer > source_layer:
                    violations.append(
                        f"{source} (layer {source_layer}) imports "
                        f"{target} (layer {target_layer})"
                    )
        self.assertEqual(violations, [])

    def test_every_new_module_imports_in_a_clean_subprocess(self) -> None:
        code = (
            "from importlib import import_module; "
            f"modules = {NEW_MODULES!r}; "
            "[import_module(module) for module in modules]"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, cwd=str(REPOSITORY_ROOT),
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_setuptools_discovers_every_new_subpackage(self) -> None:
        from setuptools import find_packages

        discovered = set(find_packages(where=str(REPOSITORY_ROOT / "src")))
        self.assertEqual(set(NEW_SUBPACKAGES) - discovered, set())

    def test_importing_branch_track_pulls_in_no_heavy_dependency(self) -> None:
        """The lazy export map must not be defeated at import time.

        Run in a subprocess: the parent test process has already imported torch
        and networkx via other suites, so checking this process proves nothing.
        """
        code = (
            "import sys; import branch.track; "
            "bad = sorted(m for m in "
            f"{FORBIDDEN_RUNTIME + ('networkx', 'skan')!r}"
            " if m in sys.modules); print(','.join(bad))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, cwd=str(REPOSITORY_ROOT),
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.strip(), "",
                         "import branch.track pulled in a dependency it should not")

    def test_every_public_export_resolves(self) -> None:
        import branch.track as track

        self.assertEqual(track.__all__, EXPECTED_PUBLIC_API)
        for name in track.__all__:
            with self.subTest(export=name):
                self.assertIsNotNone(getattr(track, name))

    def test_unknown_attribute_raises_attribute_error(self) -> None:
        import branch.track as track

        with self.assertRaises(AttributeError):
            track.no_such_export


if __name__ == "__main__":
    unittest.main()
