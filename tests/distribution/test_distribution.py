"""Build the source archive and the wheel, and use the wheel with no checkout.

Opt-in, because it builds: set ``BRANCH_RUN_DISTRIBUTION_TESTS=1``. The build
runs on a copy of the needed files in a temporary folder, so the checkout gets
no ``build/`` folder and no changed metadata. No network is used: the wheel is
built with the environment's own setuptools.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from branch.locations import RUNTIME_RESOURCES

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
RUN = os.environ.get("BRANCH_RUN_DISTRIBUTION_TESTS") == "1"

INSIDE_THE_WHEEL = r"""
import hashlib, json, os, sys
from pathlib import Path
site, home = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
import branch
from branch.locations import checkout_root, default_data_root, resource_root
from branch.shared.paths import load_catalog, repository_root
from branch.models.cache import model_root
from branch.models.registry import load_registry
report = {"branch_file": branch.__file__, "checkout_root": checkout_root(),
          "resource_root": str(resource_root()), "data_root": str(default_data_root()),
          "model_root": str(model_root())}
assert Path(branch.__file__).resolve().is_relative_to(site), branch.__file__
assert checkout_root() is None
assert resource_root() == site / "branch" / "_resources", resource_root()
assert default_data_root() == home / "BRANCH", default_data_root()
assert model_root() == (home / "BRANCH" / "models").resolve(), model_root()
catalog = load_catalog()
report["datasets"] = len(catalog["datasets"])
registry = load_registry()
aliases = []
for entry in registry.entries:
    if entry.release_record is None:
        continue
    record = registry.path.parent / entry.release_record
    assert record.is_file(), record
    assert hashlib.sha256(record.read_bytes()).hexdigest() == entry.release_record_sha256, record
    aliases.append(entry.production_alias)
report["aliases"] = sorted(alias for alias in aliases if alias)
assert not (home / "BRANCH").exists(), "reading resources must create nothing in the user's folder"
print(json.dumps(report, default=str))
"""


def _copy_build_inputs(destination: Path) -> None:
    for name in ("pyproject.toml", "setup.py", "MANIFEST.in", "README.md", "LICENSE", "packaging/pypi/README.md"):
        (destination / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPOSITORY_ROOT / name, destination / name)
    shutil.copytree(
        REPOSITORY_ROOT / "src",
        destination / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "*.pyc"),
    )
    for name in RUNTIME_RESOURCES:
        target = destination / "config" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(REPOSITORY_ROOT / "config" / name, target)


@unittest.skipUnless(RUN, "set BRANCH_RUN_DISTRIBUTION_TESTS=1 to build and check the distributions")
class DistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._temporary = tempfile.TemporaryDirectory()
        cls.work = Path(cls._temporary.name).resolve()
        source = cls.work / "source with spaces é"
        source.mkdir()
        _copy_build_inputs(source)
        environment = {name: value for name, value in os.environ.items() if not name.startswith("VALIDATION_")}

        def run(arguments, cwd):
            return subprocess.run(arguments, cwd=str(cwd), env=environment, capture_output=True, text=True)

        archive_folder = cls.work / "archive"
        done = run([sys.executable, "setup.py", "-q", "sdist", "--dist-dir", str(archive_folder)], source)
        assert done.returncode == 0, done.stderr[-2000:]
        (cls.archive,) = archive_folder.glob("*.tar.gz")
        wheel_folder = cls.work / "wheels"
        done = run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
                    "--wheel-dir", str(wheel_folder), str(cls.archive)], cls.work)
        assert done.returncode == 0, done.stderr[-2000:]
        (cls.wheel,) = wheel_folder.glob("*.whl")
        cls.site = cls.work / "site packages é"
        with zipfile.ZipFile(cls.wheel) as archive:
            archive.extractall(cls.site)
        cls.home = cls.work / "home"
        cls.home.mkdir()
        cls.empty = cls.work / "empty"
        cls.empty.mkdir()
        cls.environment = dict(environment, PYTHONPATH=str(cls.site), HOME=str(cls.home),
                               USERPROFILE=str(cls.home), PYTHONDONTWRITEBYTECODE="1")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._temporary.cleanup()

    def _python(self, *arguments: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, *arguments], cwd=str(self.empty), env=self.environment,
                              capture_output=True, text=True)

    def test_the_source_archive_carries_the_runtime_resources_and_the_licence(self) -> None:
        with tarfile.open(self.archive) as archive:
            names = {name.split("/", 1)[1] for name in archive.getnames() if "/" in name}
        for name in RUNTIME_RESOURCES:
            self.assertIn(f"config/{name}", names)
        for name in ("LICENSE", "README.md", "MANIFEST.in", "pyproject.toml", "setup.py",
                     "src/branch_napari/napari.yaml"):
            self.assertIn(name, names)

    def test_both_distributions_carry_the_page_of_the_package_index(self) -> None:
        page = (REPOSITORY_ROOT / "packaging" / "pypi" / "README.md").read_text(encoding="utf-8")
        opening = page.splitlines()[2]
        with tarfile.open(self.archive) as archive:
            (name,) = [name for name in archive.getnames() if name.endswith("/PKG-INFO") and name.count("/") == 1]
            archive_metadata = archive.extractfile(name).read().decode("utf-8")
            self.assertTrue(any(name.endswith("/packaging/pypi/README.md") for name in archive.getnames()))
        with zipfile.ZipFile(self.wheel) as wheel:
            (name,) = [name for name in wheel.namelist() if name.endswith(".dist-info/METADATA")]
            wheel_metadata = wheel.read(name).decode("utf-8")
        for metadata in (archive_metadata, wheel_metadata):
            self.assertIn("Description-Content-Type: text/markdown", metadata)
            self.assertIn(opening, metadata)
            self.assertIn("Project-URL: Repository, https://github.com/JFRupprecht-OM/BRANCH_v1", metadata)
            # Owner decisions of 2026-12-15: MIT, and an author line without a person or an address.
            self.assertIn("License-Expression: MIT", metadata)
            self.assertIn("License-File: LICENSE", metadata)
            self.assertIn("Author: The BRANCH authors", metadata)
            self.assertNotIn("Author-email", metadata)
            self.assertNotIn("Maintainer", metadata)
            self.assertNotIn("Framework :: napari", metadata, "no listing in the napari catalogue without a decision")

    def test_the_wheel_from_the_archive_holds_the_resources_byte_for_byte(self) -> None:
        with zipfile.ZipFile(self.wheel) as archive:
            names = set(archive.namelist())
            for name in RUNTIME_RESOURCES:
                with self.subTest(resource=name):
                    packaged = archive.read(f"branch/_resources/{name}")
                    self.assertEqual(hashlib.sha256(packaged).hexdigest(),
                                     hashlib.sha256((REPOSITORY_ROOT / "config" / name).read_bytes()).hexdigest())
            packaged_resources = {name for name in names if name.startswith("branch/_resources/")}
            self.assertEqual(packaged_resources, {f"branch/_resources/{name}" for name in RUNTIME_RESOURCES})
            self.assertIn("branch_napari/napari.yaml", names)
            self.assertIn("branch/locations.py", names)
            metadata = archive.read(next(name for name in names if name.endswith(".dist-info/METADATA"))).decode()
            entry_points = archive.read(next(name for name in names if name.endswith("entry_points.txt"))).decode()
        fields = [line.strip() for line in metadata.splitlines()]

        def specifiers(prefix: str) -> set:
            # The order of the clauses depends on the setuptools version.
            (line,) = [line for line in fields if line.startswith(prefix) and line[len(prefix):][:1] in "<>=!~"]
            return set(line[len(prefix):].split(","))

        self.assertEqual(specifiers("Requires-Python: "), {">=3.10", "<3.11"})
        self.assertEqual(specifiers("Requires-Dist: torch"), {">=2.5.1", "<2.15"})
        self.assertEqual(specifiers("Requires-Dist: torchvision"), {">=0.20.1", "<=0.29.1"})
        self.assertIn("Requires-Dist: numpy==1.26.4", fields)
        self.assertIn("branch-method = branch_napari:napari.yaml", entry_points)

    def test_the_installed_package_finds_its_resources_and_its_user_folder(self) -> None:
        before = sorted(path.relative_to(self.site).as_posix() for path in self.site.rglob("*"))
        done = self._python("-c", INSIDE_THE_WHEEL, str(self.site), str(self.home))
        self.assertEqual(done.returncode, 0, done.stderr[-3000:])
        report = json.loads(done.stdout.strip().splitlines()[-1])
        self.assertEqual(report["aliases"], ["age-default", "bud-default", "seg-default", "seg-soma-default"])
        self.assertGreater(report["datasets"], 0)
        after = sorted(path.relative_to(self.site).as_posix() for path in self.site.rglob("*"))
        self.assertEqual(before, after, "nothing may be written inside the installed package")

    def test_command_lines_work_without_a_checkout_and_without_git(self) -> None:
        for package in ("seg", "bud", "age", "track", "cut", "models"):
            with self.subTest(package=package):
                done = self._python("-m", f"branch.{package}", "--help")
                self.assertEqual(done.returncode, 0, done.stderr[-1500:])
        listing = self._python("-m", "branch.models", "list")
        self.assertEqual(listing.returncode, 0, listing.stderr[-1500:])
        self.assertEqual(len(json.loads(listing.stdout)), 4)
        missing = self._python("-m", "branch.models", "where", "seg-default")
        self.assertNotEqual(missing.returncode, 0)
        self.assertIn(str((self.home / "BRANCH" / "models").resolve()), missing.stderr)

    def test_training_asks_for_a_checkout_instead_of_reading_the_install_folder(self) -> None:
        done = self._python("-c", "from branch.age.training import implementation_fingerprint; implementation_fingerprint()")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("AGE training needs a BRANCH source checkout", done.stderr)


if __name__ == "__main__":
    unittest.main()
