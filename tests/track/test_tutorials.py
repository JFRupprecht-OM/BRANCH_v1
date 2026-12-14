"""Structural contracts for the Branch.Track tutorial without Jupyter dependencies."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPOSITORY_ROOT / "notebooks" / "01_track_minimal_workflows.ipynb"
ALLOWED_TAGS = {
    "display-only",
    "lightweight",
    "requires-local-data",
    "requires-promoted-model",
    "requires-track-benchmark",
    "writes-tutorial-output",
}
# The files under docs/ that the public repository holds. A tutorial is published
# there, so it may cite no other.
PUBLIC_DOCS = {
    "docs/BRANCH_ENVIRONMENT.md",
    "docs/BRANCH_MODEL_REGISTRY.md",
    "docs/BRANCH_NAPARI_EXAMPLE_DATA.md",
    "docs/BRANCH_REFERENCE.md",
    "docs/BRANCH_SEG_RETRAINING_PLAN.md",
}


def cell_source(cell: dict) -> str:
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else source


class TrackTutorialStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        with NOTEBOOK_PATH.open("r", encoding="utf-8") as stream:
            cls.notebook = json.load(stream)
        cls.cells = cls.notebook["cells"]
        cls.code_cells = [
            (index, cell) for index, cell in enumerate(cls.cells)
            if cell.get("cell_type") == "code"
        ]
        cls.text = "\n".join(cell_source(cell) for cell in cls.cells)
        cls.code = "\n".join(cell_source(cell) for _, cell in cls.code_cells)
        cls.markdown = "\n".join(
            cell_source(cell) for cell in cls.cells if cell.get("cell_type") == "markdown"
        )

    def test_notebook_is_v4_output_free_and_uses_the_branch_kernel(self) -> None:
        self.assertEqual(self.notebook.get("nbformat"), 4)
        self.assertEqual(
            self.notebook.get("metadata", {}).get("kernelspec", {}).get("name"),
            "branch",
        )
        self.assertTrue(self.code_cells)
        for index, cell in self.code_cells:
            self.assertIsNone(cell.get("execution_count"), index)
            self.assertEqual(cell.get("outputs"), [], index)
            compile(cell_source(cell), f"cell {index}", "exec")

    def test_install_guidance_and_required_sections_remain_present(self) -> None:
        for heading in (
            "# TRACK: minimal working workflows",
            "## 0. Resource preview",
            "## 1. Environment and output safety",
            "## 2. What TRACK reads: a labelled skeleton",
            "## 3. From skeleton to graph: tips and branch bases",
            "## 4. TRACK 1: linking branch bases",
            "## 5. TRACK 2: linking tips through the skeleton",
            "## 6. The whole run in one command",
            "## 7. The two cases of Fig. 2(b), on the recording",
            "## 8. Fig. 2(c): the benchmark on ten simulated sequences",
            "## 9. What the figure shows, and what it does not",
            "## 10. Output and immutability audit",
        ):
            self.assertIn(heading, self.text)

        create_command = "conda env create --file environment.yml"
        activate_command = "conda activate branch"
        self.assertIn(create_command, self.text)
        self.assertIn(activate_command, self.text)
        self.assertIn(
            "conda env update --name branch --file environment.yml --prune", self.text
        )
        self.assertIn("python -m pip --version", self.text)
        self.assertIn("Anaconda PowerShell Prompt", self.text)
        self.assertIn("not `base`", self.text)
        self.assertIn("conda deactivate", self.text)
        self.assertLess(self.text.index(create_command), self.text.index(activate_command))
        self.assertIn("python -m ipykernel install --user --name branch", self.text)

    def test_every_code_cell_has_only_supported_tags(self) -> None:
        for index, cell in self.code_cells:
            tags = set(cell.get("metadata", {}).get("tags", []))
            with self.subTest(cell=index):
                self.assertTrue(tags)
                self.assertFalse(tags - ALLOWED_TAGS)

    def test_resource_discovery_is_independent_of_kernel_cwd(self) -> None:
        self.assertIn("repository_root()", self.code)
        self.assertIn("LAUNCH_CWD = Path.cwd().resolve()", self.code)
        self.assertNotIn("ROOT = Path.cwd()", self.code)
        self.assertNotIn("Start Jupyter from the repository root", self.text)
        self.assertNotIn("os.chdir", self.code)
        for index, cell in self.code_cells:
            source = cell_source(cell)
            if "subprocess.run" in source:
                with self.subTest(cell=index):
                    self.assertIn("cwd=ROOT", source)
                    self.assertIn("check=True", source)

    def test_array_libraries_are_imported_before_pytorch(self) -> None:
        # branch.models loads PyTorch. On the supported Windows stack the image
        # and array libraries must be loaded first.
        first = self.code.index("from branch.models import")
        for line in ("import matplotlib.pyplot as plt", "import numpy as np", "import tifffile"):
            self.assertLess(self.code.index(line), first, line)

    def test_notebook_uses_the_real_track_workflows_and_isolated_outputs(self) -> None:
        for required in (
            "prepare_sequence",
            "extract_detections",
            "link_bases",
            "link_tips",
            "basis_mapping",
            "chain_matchings",
            "track_sequence",
            "track_id_mask",
            "semantic_skeleton",
            "generate_ground_truth_tracks",
            "evaluate_tracks",
            "aggregate_track_metrics",
            "read_track_table",
            "read_track_result",
            '"branch.track"',
            '"preflight"',
            '"track"',
        ):
            self.assertIn(required, self.code)
        self.assertIn('resolve_output(\n    "track",\n    "tutorials",', self.code)
        self.assertIn("01_track_minimal_workflows/{RUN_ID}", self.code)
        self.assertGreaterEqual(self.code.count("plt.subplots"), 7)

    def test_notebook_respects_the_module_boundaries(self) -> None:
        forbidden_everywhere = (
            r"(?:from|import)\s+branch\.bud",
            r"(?:from|import)\s+branch\.age",
            r"(?:from|import)\s+branch\.cut",
            r"(?:from|import)\s+branch\.gan",
            r"(?:from|import)\s+branch_napari",
            r"(?:from|import)\s+reference(?:\.|\s|$)",
        )
        seg_import = re.compile(r"(?:from|import)\s+branch\.seg")
        seg_cells = []
        for index, cell in self.code_cells:
            source = cell_source(cell)
            tags = cell.get("metadata", {}).get("tags", [])
            with self.subTest(cell=index):
                for pattern in forbidden_everywhere:
                    self.assertIsNone(re.search(pattern, source))
                if seg_import.search(source):
                    seg_cells.append(index)
                    self.assertIn("requires-promoted-model", tags)
        # Frames go through SEG before TRACK only where a movie is segmented:
        # one cell, and no other touches SEG.
        self.assertEqual(len(seg_cells), 1)

    def test_writes_are_tagged_and_nothing_is_overwritten(self) -> None:
        write_pattern = re.compile(
            r"(?:resolve_output\s*\(|\"--output-dir\"|\"--output\"|\.mkdir\s*\(|"
            r"\.write_text\s*\(|\.write_bytes\s*\(|write_track_result\s*\(|"
            r"write_track_table\s*\(|imwrite\s*\(|np\.savez?)"
        )
        for index, cell in self.code_cells:
            source = cell_source(cell)
            tags = cell.get("metadata", {}).get("tags", [])
            with self.subTest(cell=index):
                self.assertNotIn("--overwrite", source)
                self.assertNotIn("--in-place", source)
                if "display-only" in tags:
                    self.assertNotIn("subprocess.run", source)
                    self.assertNotIn("run_track_cli(", source)
                elif write_pattern.search(source):
                    self.assertIn("writes-tutorial-output", tags)

    def test_packaged_counts_are_asserted(self) -> None:
        self.assertGreaterEqual(self.code.count("assert "), 12)
        for pinned in (
            # the example skeleton and the run of the TRACK guide
            "[11, 919, 433]",
            '{"0": 4284997, "1": 26247, "2": 65953, "3": 0}',
            "(11, 158, 297, 51)",
            # benchmark t1-20250921, counts pooled over the ten sequences
            '"TP": 88533, "FP": 4413, "FN": 30019, "Trc": 18056, "Tgt": 27828, "Tpred": 48209',
            '"TP": 72012, "FP": 35887, "FN": 46540, "Trc": 2874, "Tgt": 27828, "Tpred": 23057',
            "SINGLE_POINT_REFERENCE_TRACKS = 12758",
            # the run behind Fig. 2(b)
            '"tip detections": 7998, "tip tracks": 3447, "base detections": 34916',
        ):
            self.assertIn(pinned, self.code)

    def test_heavy_parts_are_off_by_default(self) -> None:
        self.assertIn("RUN_ALL_TEN = False", self.code)
        self.assertIn("RUN_SECTION_7_ON_CPU = False", self.code)

    def test_the_comparator_is_named_and_utrack_is_not_run(self) -> None:
        self.assertIn("def link_bases_by_displacement", self.code)
        self.assertIn("def link_tips_by_displacement", self.code)
        self.assertNotRegex(self.code, r"(?i)matlab")
        self.assertIn("That comparator is not u-track", self.markdown)

    def test_no_local_path_and_ascii_only(self) -> None:
        self.text.encode("ascii")
        drive = re.compile(r"[A-Za-z]:\\(?!path\\to\\)")
        for index, cell in enumerate(self.cells):
            source = cell_source(cell)
            with self.subTest(cell=index):
                self.assertIsNone(drive.search(source))
                self.assertNotRegex(source, r"(?i)\\users\\|/home/|/users/")

    def test_cited_repository_files_exist_and_are_public(self) -> None:
        cited = set(re.findall(r"`((?:docs|src|notebooks|config)/[^`\s]+)`", self.markdown))
        self.assertIn("src/branch/track/README.md", cited)
        for relative in sorted(cited):
            with self.subTest(path=relative):
                self.assertTrue((REPOSITORY_ROOT / relative).is_file(), relative)
                if relative.startswith("docs/"):
                    self.assertIn(relative, PUBLIC_DOCS)


if __name__ == "__main__":
    unittest.main()
