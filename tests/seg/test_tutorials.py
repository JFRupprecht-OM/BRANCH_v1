"""Structural contracts for the SEG tutorials without Jupyter dependencies."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATHS = {
    "minimal": REPOSITORY_ROOT / "notebooks" / "01_segmentation_minimal_workflows.ipynb",
    "architecture": REPOSITORY_ROOT / "notebooks" / "02_segmentation_code_architecture.ipynb",
}
ALLOWED_TAGS = {
    "display-only",
    "lightweight",
    "requires-local-data",
    "requires-promoted-model",
    "writes-tutorial-output",
}


def cell_source(cell: dict) -> str:
    """Return a cell's source regardless of the valid JSON representation."""
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


class TutorialStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.notebooks = {}
        for name, path in NOTEBOOK_PATHS.items():
            with path.open("r", encoding="utf-8") as stream:
                cls.notebooks[name] = json.load(stream)

    def test_notebooks_are_v4_empty_and_use_registered_kernel(self) -> None:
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
                "# SEG: minimal working workflows",
                "## 0. Resource preview",
                "## 1. Environment and output safety",
                "## 2. Verify the local datasets and the model",
                "## 4. Run one real inference with the promoted model",
                "## 5. Evaluate the result",
                "## 6. One-step training smoke test",
                "## 8. Resume the smoke run",
            ),
            "architecture": (
                "# SEG: code architecture and safe extension",
                "## 1. Entry points and package surface",
                "## 3. Configuration and path resolution",
                "## 4. Data flow and tensor contracts",
                "## 5. Model construction",
                "## 6. Losses and metrics",
                "## 7. Training and validation architecture",
                "## 8. Checkpoints and resume",
                "## 9. Inference and evaluation architecture",
                "## 10. Safe extension points",
            ),
        }
        for name, notebook in self.notebooks.items():
            text = "\n".join(cell_source(cell) for cell in notebook["cells"])
            with self.subTest(notebook=name):
                self.assertIn("conda env create --file environment.yml", text)
                self.assertIn("conda activate branch", text)
                self.assertIn("python -m ipykernel install --user --name branch", text)
                for heading in required_headings[name]:
                    self.assertIn(heading, text)

    def test_every_code_cell_has_only_supported_execution_tags(self) -> None:
        for name, notebook in self.notebooks.items():
            for index, cell in enumerate(notebook["cells"]):
                if cell.get("cell_type") != "code":
                    continue
                tags = set(cell.get("metadata", {}).get("tags", []))
                with self.subTest(notebook=name, cell=index):
                    self.assertTrue(tags)
                    self.assertFalse(tags - ALLOWED_TAGS)

    def test_kernel_working_directory_is_not_required_to_be_repository_root(self) -> None:
        for name, notebook in self.notebooks.items():
            text = "\n".join(cell_source(cell) for cell in notebook["cells"])
            with self.subTest(notebook=name):
                self.assertIn("repository_root", text)
                self.assertIn("LAUNCH_CWD = Path.cwd().resolve()", text)
                self.assertNotIn("Path.cwd().resolve() != ROOT", text)
                self.assertNotIn("Start Jupyter from the repository root", text)

        minimal = self.notebooks["minimal"]
        minimal_text = "\n".join(cell_source(cell) for cell in minimal["cells"])
        self.assertIn("PREVIEW_ROOT = preview_repository_root()", minimal_text)
        self.assertNotIn("PREVIEW_ROOT = PreviewPath.cwd().resolve()", minimal_text)
        for cell in minimal["cells"]:
            source = cell_source(cell)
            if "subprocess.run" in source:
                self.assertIn("cwd=ROOT", source)

    def test_display_panels_reject_empty_or_invisible_results(self) -> None:
        cells = [
            cell_source(cell)
            for cell in self.notebooks["minimal"]["cells"]
            if "DISPLAY_SAMPLER" in cell_source(cell)
        ]
        self.assertEqual(len(cells), 1)
        source = cells[0]
        for required in (
            "ReferenceBatchSampler",
            "DISPLAY_MAX_ATTEMPTS = 512",
            "DISPLAY_DYNAMIC_RANGE",
            "DISPLAY_MIN_DYNAMIC_RANGE",
            "DISPLAY_FOREGROUND_PIXELS > 0",
            "No representative crop found",
            "contrast-scaled for display",
        ):
            self.assertIn(required, source)
        self.assertNotIn("CROP_IMAGE, CROP_MASK = SAMPLE_DATASET[0]", source)
        self.assertNotIn(
            'imshow(CROP_IMAGE[0], cmap="gray", vmin=0, vmax=1)', source
        )

        inference_cells = [
            cell_source(cell)
            for cell in self.notebooks["minimal"]["cells"]
            if "DISPLAY_PANELS" in cell_source(cell)
        ]
        self.assertEqual(len(inference_cells), 1)
        inference_source = inference_cells[0]
        for required in (
            "np.isfinite(panel).all()",
            "has no visible variation",
            'for panel_name in ("binary", "skeleton")',
            "foreground_pixels == 0",
            "visually degenerate",
        ):
            self.assertIn(required, inference_source)

    def test_minimal_workflow_uses_production_interfaces_and_safe_outputs(self) -> None:
        notebook = self.notebooks["minimal"]
        text = "\n".join(cell_source(cell) for cell in notebook["cells"])
        for command in ("infer", "evaluate", "train", "benchmark"):
            command_cells = [
                cell_source(cell)
                for cell in notebook["cells"]
                if cell.get("cell_type") == "code"
                and '"branch.seg"' in cell_source(cell)
                and f'"{command}"' in cell_source(cell)
            ]
            self.assertTrue(command_cells, command)
        self.assertIn('resolve_output(\n    "seg", "tutorials"', text)
        self.assertIn('strftime("%Y%m%dT%H%M%S%fZ")', text)
        self.assertIn("PRODUCTION_CHECKPOINT", text)

        for marker in ("BENCHMARK_COMMAND", "RUN_MANIFEST"):
            cells = [cell for cell in notebook["cells"] if marker in cell_source(cell)]
            self.assertEqual(len(cells), 1, marker)
            self.assertIn("display-only", cells[0]["metadata"]["tags"])
            self.assertNotIn("subprocess.run", cell_source(cells[0]))

        for index, cell in enumerate(notebook["cells"]):
            source = cell_source(cell)
            if "subprocess.run" in source or "resolve_output(" in source:
                self.assertIn(
                    "writes-tutorial-output",
                    cell.get("metadata", {}).get("tags", []),
                    index,
                )

    def test_notebooks_cannot_promote_or_write_to_protected_roots(self) -> None:
        write_pattern = re.compile(
            r"(?:\.mkdir\s*\(|\.write(?:_text|_bytes)?\s*\(|"
            r"(?:tifffile\.)?imwrite\s*\(|\.open\s*\([^\n]*['\"]w)"
        )
        for name, notebook in self.notebooks.items():
            for index, cell in enumerate(notebook["cells"]):
                if cell.get("cell_type") != "code":
                    continue
                source = cell_source(cell)
                with self.subTest(notebook=name, cell=index):
                    self.assertNotIn("--promote", source)
                    self.assertNotIn("--in-place", source)
                    if "data/models/" in source or "resolve_dataset(" in source:
                        self.assertIsNone(write_pattern.search(source))

    def test_architecture_tutorial_retains_real_modules_and_functions(self) -> None:
        text = "\n".join(
            cell_source(cell) for cell in self.notebooks["architecture"]["cells"]
        )
        required_names = (
            "branch.seg.cli",
            "PairedSegmentationDataset",
            "ReferenceBatchSampler",
            "UNetWithResnet50Encoder",
            "create_model",
            "dice_loss",
            "segmentation_metrics",
            "topology_metrics",
            "train_one_step",
            "save_checkpoint",
            "load_checkpoint",
            "predict_tiled",
            "postprocess_probability",
            "evaluate_supplied_predictions",
            "benchmark_checkpoint",
        )
        for name in required_names:
            self.assertIn(name, text)

    def test_optional_extra_and_readme_navigation_are_documented(self) -> None:
        pyproject = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("[project.optional-dependencies]", pyproject)
        self.assertRegex(pyproject, r"(?s)tutorials\s*=\s*\[.*?\]")
        for dependency in ("ipykernel", "jupyterlab", "matplotlib", "nbclient", "nbformat"):
            self.assertIn(f'"{dependency}"', pyproject)

        readme = (REPOSITORY_ROOT / "src" / "branch" / "seg" / "README.md").read_text(
            encoding="utf-8"
        )
        for path in NOTEBOOK_PATHS.values():
            self.assertIn(path.name, readme)
        self.assertIn("conda env create --file environment.yml", readme)
        self.assertIn("conda activate branch", readme)
        self.assertIn("--name branch", readme)
        self.assertIn("Python 3 (BRANCH)", readme)


if __name__ == "__main__":
    unittest.main()
