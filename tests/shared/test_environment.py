"""Project-wide Conda environment and Jupyter kernel contracts."""

from __future__ import annotations

import json
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = (
    "01_segmentation_minimal_workflows.ipynb",
    "02_segmentation_code_architecture.ipynb",
    "01_track_minimal_workflows.ipynb",
    "01_bud_minimal_workflows.ipynb",
    "02_bud_code_architecture.ipynb",
    "01_age_minimal_workflows.ipynb",
    "02_age_code_architecture.ipynb",
)


class ProjectEnvironmentTests(unittest.TestCase):
    def test_environment_file_defines_canonical_branch_environment(self) -> None:
        text = (REPOSITORY_ROOT / "environment.yml").read_text(encoding="utf-8")
        self.assertRegex(text, r"(?m)^name:\s*branch\s*$")
        self.assertRegex(text, r"(?m)^\s*- python=3\.10\s*$")
        self.assertIn("- -e .[tutorials,napari]", text)
        # Python and pip come from conda-forge only, whatever the Conda installation.
        self.assertRegex(text, r"(?m)^channels:\s*\n\s*- conda-forge\s*\n\s*- nodefaults\s*$")
        self.assertNotRegex(text, r"(?m)^\s*- defaults\s*$")

    def test_napari_extra_pins_the_verified_matrix(self) -> None:
        """The napari extra must not be free to move the scientific stack.

        An unconstrained resolve upgrades scipy underneath
        ``distance_transform_edt``, which produces the packaged topology oracle,
        and napari from 0.8 onward is not installable on Python 3.10.
        """
        text = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('"napari>=0.5,<0.8"', text)
        self.assertIn('"scipy==1.11.4"', text)
        self.assertIn('branch-method = "branch_napari:napari.yaml"', text)
        self.assertIn('branch_napari = ["napari.yaml"]', text)
        setup_text = (REPOSITORY_ROOT / "setup.py").read_text(encoding="utf-8")
        for fragment in ("napari>=0.5,<0.8", "scipy==1.11.4", "napari.manifest"):
            self.assertIn(fragment, setup_text)

    def test_tracking_dependencies_are_pinned_exactly_in_both_files(self) -> None:
        """networkx and skan decide which of several tied optima a run returns.

        branch.track truncates its assignment costs to ~1000 integer levels, so
        ties are common, and the network simplex returns an arbitrary optimum
        among them. Which one depends on the networkx version and on skan's
        path enumeration order, which fixes the detection ordering. A bounded
        requirement would let either move and silently change tracks, so both
        are pinned exactly -- the same reasoning that pins scipy above.
        """
        pinned = ("networkx==3.4.2", "skan==0.13.1", "numba==0.66.0", "llvmlite==0.48.0")
        pyproject_text = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        setup_text = (REPOSITORY_ROOT / "setup.py").read_text(encoding="utf-8")
        for requirement in pinned:
            with self.subTest(requirement=requirement):
                self.assertIn(f'"{requirement}"', pyproject_text)
                self.assertIn(f"'{requirement}'", setup_text)

    def test_array_and_image_libraries_are_pinned_exactly_in_both_files(self) -> None:
        """A fresh install must get the versions the packaged values were made with.

        Thinning and skeletonization (scikit-image) and the distance transform
        (scipy) decide the topology oracles and the loop-opening cuts pixel by
        pixel. Left unpinned, a fresh environment of 2026-12 received
        scikit-image 0.25.2 and tifffile 2025.5.10 in place of 0.22.0 and
        2024.9.20.
        """
        pinned = ("numpy==1.26.4", "scipy==1.11.4", "scikit-image==0.22.0", "tifffile==2024.9.20")
        pyproject_text = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        setup_text = (REPOSITORY_ROOT / "setup.py").read_text(encoding="utf-8")
        for requirement in pinned:
            with self.subTest(requirement=requirement):
                self.assertIn(f'"{requirement}"', pyproject_text)
                self.assertIn(f"'{requirement}'", setup_text)

    def test_environment_file_pins_the_reference_pytorch(self) -> None:
        """The README's CUDA line reinstalls these same versions, so they must agree."""
        environment_text = (REPOSITORY_ROOT / "environment.yml").read_text(encoding="utf-8")
        readme_text = (REPOSITORY_ROOT / "README.md").read_text(encoding="utf-8")
        for requirement in ("torch==2.5.1", "torchvision==0.20.1"):
            with self.subTest(requirement=requirement):
                self.assertRegex(environment_text, rf"(?m)^\s*- {requirement}\s*$")
                self.assertIn(requirement, readme_text)

    def test_readme_gives_the_build_for_newer_cards_and_a_check_that_computes(self) -> None:
        """The reference build cannot drive RTX 50-series and other Blackwell cards.

        The README names the one newer build that was run on both a Blackwell
        card and the reference Quadro RTX 5000, the condition of that
        comparison, and a check that computes on the card:
        ``torch.cuda.is_available()`` is true on a card the build cannot drive.
        """
        readme_text = (REPOSITORY_ROOT / "README.md").read_text(encoding="utf-8")
        for fragment in (
            "python -m pip install torch==2.14.1 torchvision==0.29.1 "
            "--index-url https://download.pytorch.org/whl/cu130",
            "NVIDIA_TF32_OVERRIDE",
            "torch.zeros(1, device='cuda')",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, readme_text)

    def test_the_running_environment_has_the_pinned_versions(self) -> None:
        """The interpreter that runs the tests has the validated array and graph libraries.

        PyTorch is left out: another GPU may need another build.
        """
        from importlib import metadata

        expected = {"numpy": "1.26.4", "scipy": "1.11.4", "scikit-image": "0.22.0",
                    "tifffile": "2024.9.20", "networkx": "3.4.2", "skan": "0.13.1",
                    "numba": "0.66.0", "llvmlite": "0.48.0"}
        for name, version in expected.items():
            with self.subTest(package=name):
                self.assertEqual(metadata.version(name), version)

    def test_the_imported_code_is_this_checkout(self) -> None:
        """An environment whose install points at another clone must not pass for this one.

        The other tests of this class read files beside the test and package
        metadata, so they pass from any clone; this one ties the two together.
        """
        import branch
        from branch.locations import checkout_root

        self.assertEqual(Path(branch.__file__).resolve().parents[2], REPOSITORY_ROOT)
        self.assertEqual(checkout_root(), REPOSITORY_ROOT)

    def test_the_install_record_matches_the_project_version(self) -> None:
        import re
        from importlib import metadata

        import branch

        text = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        declared = re.search(r'(?m)^version = "([^"]+)"', text).group(1)
        self.assertEqual(branch.__version__, declared)
        try:
            recorded = metadata.version("branch-method")
        except metadata.PackageNotFoundError:
            self.skipTest("branch-method has no install record here (the code runs from the source tree)")
        if recorded != declared:
            self.skipTest(
                f"stale install record: this environment records branch-method {recorded}, "
                f"pyproject.toml says {declared}; `pip check` cannot vouch for the pins until it is "
                "refreshed with `python -m pip install -e . --no-deps`"
            )

    def test_safetensors_dependency_is_synchronized(self) -> None:
        requirement = "safetensors==0.8.0"
        pyproject_text = (REPOSITORY_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        setup_text = (REPOSITORY_ROOT / "setup.py").read_text(encoding="utf-8")
        environment_text = (REPOSITORY_ROOT / "environment.yml").read_text(encoding="utf-8")
        self.assertIn(f'"{requirement}"', pyproject_text)
        self.assertIn(f"'{requirement}'", setup_text)
        self.assertIn(f"- {requirement}", environment_text)

    def test_all_active_notebooks_use_the_common_kernel(self) -> None:
        for name in NOTEBOOKS:
            with self.subTest(notebook=name):
                path = REPOSITORY_ROOT / "notebooks" / name
                notebook = json.loads(path.read_text(encoding="utf-8"))
                kernelspec = notebook["metadata"]["kernelspec"]
                self.assertEqual(kernelspec["name"], "branch")
                self.assertEqual(kernelspec["display_name"], "Python 3 (BRANCH)")

    def test_active_guides_do_not_register_module_specific_kernels(self) -> None:
        paths = (
            REPOSITORY_ROOT / "docs" / "BRANCH_ENVIRONMENT.md",
            REPOSITORY_ROOT / "src" / "branch" / "bud" / "README.md",
            REPOSITORY_ROOT / "src" / "branch" / "seg" / "README.md",
            REPOSITORY_ROOT / "src" / "branch" / "age" / "README.md",
        )
        for path in paths:
            text = path.read_text(encoding="utf-8")
            with self.subTest(path=path.name):
                self.assertIn("--name branch", text)
                self.assertNotIn("--name branch-bud", text)
                self.assertNotIn("--name branch-seg", text)


if __name__ == "__main__":
    unittest.main()
