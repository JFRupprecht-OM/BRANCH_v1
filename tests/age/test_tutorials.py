"""Structural contracts for the independent Branch.Age tutorials."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = {
    "minimal": REPOSITORY_ROOT / "notebooks" / "01_age_minimal_workflows.ipynb",
    "architecture": REPOSITORY_ROOT / "notebooks" / "02_age_code_architecture.ipynb",
}
ALLOWED_TAGS = {
    "display-only",
    "lightweight",
    "requires-local-data",
    "requires-promoted-model",
    "writes-tutorial-output",
}


def cell_source(cell):
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


class AgeTutorialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebooks = {
            name: json.loads(path.read_text(encoding="utf-8"))
            for name, path in NOTEBOOKS.items()
        }

    def test_notebooks_are_v4_output_free_compilable_and_use_branch_kernel(self):
        for name, notebook in self.notebooks.items():
            with self.subTest(notebook=name):
                self.assertEqual(notebook["nbformat"], 4)
                self.assertEqual(notebook["metadata"]["kernelspec"]["name"], "branch")
                self.assertEqual(
                    notebook["metadata"]["kernelspec"]["display_name"],
                    "Python 3 (BRANCH)",
                )
                for index, cell in enumerate(notebook["cells"]):
                    if cell["cell_type"] != "code":
                        continue
                    self.assertIsNone(cell["execution_count"])
                    self.assertEqual(cell["outputs"], [])
                    compile(cell_source(cell), f"{name} cell {index}", "exec")
                    tags = set(cell.get("metadata", {}).get("tags", []))
                    self.assertTrue(tags)
                    self.assertFalse(tags - ALLOWED_TAGS)

    def test_required_workflows_and_architecture_symbols_are_present(self):
        minimal = "\n".join(cell_source(cell) for cell in self.notebooks["minimal"]["cells"])
        architecture = "\n".join(
            cell_source(cell) for cell in self.notebooks["architecture"]["cells"]
        )
        for heading in (
            "# AGE: minimal working workflows",
            "## 2. Preflight the current artificial AGE pairs",
            "## 4. Movie inference on an excerpt, and atomic output",
            "## 5. Checkpoint-free packaged prediction evaluation",
            "## 7. Provisional training and seven-hour campaign commands (display only)",
        ):
            self.assertIn(heading, minimal)
        for symbol in (
            "preflight_age_dataset",
            "load_age_checkpoint",
            "estimate_age_movie",
            "write_age_result",
            "evaluate_packaged_legacy_predictions",
            "fixed_pixel_propagation",
            '"branch.age", "campaign"',
            "--yes-seven-hours",
        ):
            self.assertIn(symbol, minimal)
        for symbol in (
            "AgeField",
            "AgeResult",
            "AgeCropDataset",
            "ambiguity_ring_r2",
            "build_model",
            "support_aware_age_loss",
            "train_age_model",
            "AgeInferenceCancelled",
            "probabilistic_age_metrics",
            "run_seven_hour_campaign",
        ):
            self.assertIn(symbol, architecture)

    def test_paths_are_cwd_independent_and_writes_are_isolated(self):
        for name, notebook in self.notebooks.items():
            text = "\n".join(cell_source(cell) for cell in notebook["cells"])
            self.assertIn("repository_root", text)
            self.assertIn("LAUNCH_CWD = Path.cwd().resolve()", text)
            self.assertNotIn("ROOT = Path.cwd()", text)
            self.assertNotIn("data/models/", text)
            self.assertNotIn("--overwrite", text)
        minimal = "\n".join(cell_source(cell) for cell in self.notebooks["minimal"]["cells"])
        self.assertIn('"age", "tutorials", f"01_age_minimal_workflows/{RUN_ID}"', minimal)
        for cell in self.notebooks["minimal"]["cells"]:
            source = cell_source(cell)
            if "resolve_output(" in source or "write_age_result(" in source or "write_evaluation(" in source:
                self.assertIn("writes-tutorial-output", cell["metadata"]["tags"])

    def test_no_cross_science_module_imports(self):
        forbidden = re.compile(
            r"(?:from|import)\s+(?:branch\.(?:seg|bud|track|cut|gan)|reference)(?:\.|\s|$)"
        )
        for name, notebook in self.notebooks.items():
            for index, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == "code":
                    self.assertIsNone(
                        forbidden.search(cell_source(cell)), (name, index)
                    )

    def test_setup_readme_and_common_environment_guidance(self):
        minimal = "\n".join(cell_source(cell) for cell in self.notebooks["minimal"]["cells"])
        for text in (
            "conda env create --file environment.yml",
            "conda activate branch",
            "conda env update --name branch --file environment.yml --prune",
            "python -m ipykernel install --user --name branch",
            "not `base`",
        ):
            self.assertIn(text, minimal)
        readme = (REPOSITORY_ROOT / "src" / "branch" / "age" / "README.md").read_text(
            encoding="utf-8"
        )
        for path in NOTEBOOKS.values():
            self.assertIn(path.name, readme)
        self.assertIn("conda activate branch", readme)
        self.assertIn("--name branch", readme)


if __name__ == "__main__":
    unittest.main()
