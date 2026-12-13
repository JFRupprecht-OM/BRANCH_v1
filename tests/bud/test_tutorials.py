"""Structural contracts for the Branch.Bud tutorials without Jupyter dependencies."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATHS = {
    "minimal": REPOSITORY_ROOT / "notebooks" / "01_bud_minimal_workflows.ipynb",
    "architecture": REPOSITORY_ROOT / "notebooks" / "02_bud_code_architecture.ipynb",
}
ALLOWED_TAGS = {
    "display-only",
    "lightweight",
    "requires-bud-checkpoint",
    "requires-legacy-validation",
    "requires-local-data",
    "requires-promoted-model",
    "writes-tutorial-output",
}


def cell_source(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


class BudTutorialStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.notebooks = {}
        for name, path in NOTEBOOK_PATHS.items():
            with path.open("r", encoding="utf-8") as stream:
                cls.notebooks[name] = json.load(stream)

    def test_notebooks_are_v4_output_free_and_use_bud_kernel(self) -> None:
        self.assertEqual(set(self.notebooks), set(NOTEBOOK_PATHS))
        for name, notebook in self.notebooks.items():
            with self.subTest(notebook=name):
                self.assertEqual(notebook.get("nbformat"), 4)
                self.assertEqual(
                    notebook.get("metadata", {}).get("kernelspec", {}).get("name"),
                    "branch",
                )
                for index, cell in enumerate(notebook.get("cells", [])):
                    if cell.get("cell_type") != "code":
                        continue
                    self.assertIsNone(cell.get("execution_count"), (name, index))
                    self.assertEqual(cell.get("outputs"), [], (name, index))
                    compile(cell_source(cell), f"{name} cell {index}", "exec")

    def test_install_guidance_and_required_sections_remain_present(self) -> None:
        required_headings = {
            "minimal": (
                "# BUD: minimal working workflows",
                "## 0. Resource preview",
                "## 1. Environment and output safety",
                "## 3. Inspect one real consecutive pair and its annotation",
                "## 4. Load an existing Bud checkpoint",
                "## 5. Produce one real prediction",
                "## 7. Evaluate with the repository metrics",
                "## 8. One-epoch real-data training smoke test",
                "## 9. Full training and safe resume commands (display only)",
                "## 10. Output and immutability audit",
            ),
            "architecture": (
                "# BUD: code architecture and safe extension",
                "## 1. Public and command-line entry points",
                "## 3. Configuration and path resolution",
                "## 5. Temporal sample construction and tensor contracts",
                "## 7. Model construction and forward pass",
                "## 8. Target representation and loss functions",
                "## 9. Real probability to discrete Bud events",
                "## 11. Event matching and evaluation metrics",
                "## 12. Training and validation loops",
                "## 13. Checkpoint creation and restoration",
                "## 15. Safe extension points",
            ),
        }
        for name, notebook in self.notebooks.items():
            text = "\n".join(cell_source(cell) for cell in notebook["cells"])
            with self.subTest(notebook=name):
                for heading in required_headings[name]:
                    self.assertIn(heading, text)

        minimal_text = "\n".join(
            cell_source(cell) for cell in self.notebooks["minimal"]["cells"]
        )
        create_command = "conda env create --file environment.yml"
        activate_command = "conda activate branch"
        update_command = (
            "conda env update --name branch --file environment.yml --prune"
        )
        self.assertIn(create_command, minimal_text)
        self.assertIn(activate_command, minimal_text)
        self.assertIn(update_command, minimal_text)
        self.assertIn("python -m pip --version", minimal_text)
        self.assertIn("Anaconda PowerShell Prompt", minimal_text)
        self.assertIn("not `base`", minimal_text)
        self.assertIn("conda deactivate", minimal_text)
        self.assertLess(
            minimal_text.index(create_command),
            minimal_text.index(activate_command),
        )
        self.assertIn(
            "python -m ipykernel install --user --name branch",
            minimal_text,
        )


    def test_every_code_cell_has_only_supported_tags(self) -> None:
        for name, notebook in self.notebooks.items():
            for index, cell in enumerate(notebook["cells"]):
                if cell.get("cell_type") != "code":
                    continue
                tags = set(cell.get("metadata", {}).get("tags", []))
                with self.subTest(notebook=name, cell=index):
                    self.assertTrue(tags)
                    self.assertFalse(tags - ALLOWED_TAGS)

    def test_resource_discovery_is_independent_of_kernel_cwd(self) -> None:
        for name, notebook in self.notebooks.items():
            text = "\n".join(cell_source(cell) for cell in notebook["cells"])
            with self.subTest(notebook=name):
                self.assertIn("repository_root()", text)
                self.assertIn("LAUNCH_CWD = Path.cwd().resolve()", text)
                self.assertNotIn("ROOT = Path.cwd()", text)
                self.assertNotIn("Start Jupyter from the repository root", text)

        for cell in self.notebooks["minimal"]["cells"]:
            source = cell_source(cell)
            if "subprocess.run" in source:
                self.assertIn("cwd=ROOT", source)
                self.assertIn("check=True", source)

    def test_minimal_notebook_uses_real_bud_workflows_and_isolated_outputs(self) -> None:
        notebook = self.notebooks["minimal"]
        text = "\n".join(cell_source(cell) for cell in notebook["cells"])
        for required in (
            "legacy_training_records",
            "load_bud_checkpoint",
            "detect_buds",
            "write_result",
            "extract_events",
            "evaluate_events",
            "match_events",
            '"branch.bud"',
            '"train"',
            '"evaluate"',
            '"preflight"',
            "--resume",
            "--allow-provisional-data",
        ):
            self.assertIn(required, text)
        self.assertIn(
            'resolve_output(\n    "bud",\n    "tutorials",',
            text,
        )
        self.assertIn("01_bud_minimal_workflows/{RUN_ID}", text)
        self.assertIn("historical-fallback", text)
        self.assertIn("legacy_2025", text)

        display_cells = [
            cell
            for cell in notebook["cells"]
            if "FULL_TRAINING_COMMAND" in cell_source(cell)
        ]
        self.assertEqual(len(display_cells), 1)
        self.assertIn("display-only", display_cells[0]["metadata"]["tags"])
        self.assertNotIn("subprocess.run", cell_source(display_cells[0]))

    def test_notebooks_do_not_cross_science_module_boundaries(self) -> None:
        forbidden_imports = (
            r"(?:from|import)\s+branch\.seg",
            r"(?:from|import)\s+branch\.track",
            r"(?:from|import)\s+branch\.age",
            r"(?:from|import)\s+branch\.cut",
            r"(?:from|import)\s+branch\.gan",
            r"(?:from|import)\s+reference(?:\.|\s|$)",
        )
        for name, notebook in self.notebooks.items():
            for index, cell in enumerate(notebook["cells"]):
                if cell.get("cell_type") != "code":
                    continue
                source = cell_source(cell).lower()
                with self.subTest(notebook=name, cell=index):
                    for pattern in forbidden_imports:
                        self.assertIsNone(re.search(pattern, source))

    def test_protected_roots_and_expensive_commands_cannot_be_overwritten(self) -> None:
        write_pattern = re.compile(
            r"(?:\.mkdir\s*\(|\.write_text\s*\(|\.open\s*\([^\n]*['\"]w|"
            r"write_result\s*\(|write_evaluation\s*\(|save_config\s*\(|"
            r"write_manifest\s*\()"
        )
        for name, notebook in self.notebooks.items():
            for index, cell in enumerate(notebook["cells"]):
                if cell.get("cell_type") != "code":
                    continue
                source = cell_source(cell)
                tags = cell.get("metadata", {}).get("tags", [])
                with self.subTest(notebook=name, cell=index):
                    self.assertNotIn("--overwrite", source)
                    self.assertNotIn("--in-place", source)
                    if write_pattern.search(source):
                        self.assertIn("writes-tutorial-output", tags)

        architecture_text = "\n".join(
            cell_source(cell)
            for cell in self.notebooks["architecture"]["cells"]
            if cell.get("cell_type") == "code"
        )
        self.assertIsNone(write_pattern.search(architecture_text))

    def test_visualizations_cover_real_probability_events_and_matching(self) -> None:
        minimal_text = "\n".join(
            cell_source(cell) for cell in self.notebooks["minimal"]["cells"]
        )
        architecture_text = "\n".join(
            cell_source(cell) for cell in self.notebooks["architecture"]["cells"]
        )
        self.assertGreaterEqual(minimal_text.count("plt.subplots"), 4)
        self.assertGreaterEqual(architecture_text.count("plt.subplots"), 5)
        for text in (minimal_text, architecture_text):
            for required in (
                "supplied probability",
                "event labels",
                "TP event",
                "FP event",
                "FN event",
            ):
                self.assertIn(required, text)
            # The matching figures draw event extents only. A legend entry for a
            # pixel-level true-negative class described nothing that was drawn.
            self.assertNotIn("pixel TN", text)

    def test_architecture_notebook_retains_implemented_symbols(self) -> None:
        text = "\n".join(
            cell_source(cell) for cell in self.notebooks["architecture"]["cells"]
        )
        required = (
            "BudDataset",
            "preprocess_sequence",
            "augment_crop",
            "build_model",
            "model_signature",
            "bud_loss",
            "extract_events",
            "PostprocessingConfig",
            "match_events",
            "pixel_metrics",
            "validate_model",
            "save_bud_checkpoint",
            "read_bud_checkpoint",
            "predict_logits_tiled",
            "detect_buds",
            "create_overlay",
            "AuxiliaryMasks",
        )
        for name in required:
            self.assertIn(name, text)

    def test_optional_dependencies_and_readme_navigation_are_documented(self) -> None:
        pyproject = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertRegex(pyproject, r"(?s)tutorials\s*=\s*\[.*?\]")
        for dependency in (
            "ipykernel",
            "jupyterlab",
            "matplotlib",
            "nbclient",
            "nbformat",
        ):
            self.assertIn(f'"{dependency}"', pyproject)

        readme = (
            REPOSITORY_ROOT / "src" / "branch" / "bud" / "README.md"
        ).read_text(encoding="utf-8")
        for path in NOTEBOOK_PATHS.values():
            self.assertIn(path.name, readme)
        self.assertIn("conda env create --file environment.yml", readme)
        self.assertIn("conda activate branch", readme)
        self.assertIn("--name branch", readme)
        self.assertIn("Python 3 (BRANCH)", readme)


if __name__ == "__main__":
    unittest.main()
