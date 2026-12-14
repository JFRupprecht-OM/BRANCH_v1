from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import tifffile

from tools.zenodo_data import inventory as inventory_module
from tools.zenodo_data.build import CHECKSUM_FILE, DataBundleError, build_bundle
from tools.zenodo_data.inventory import InventoryError, inventory_bundle
from tools.zenodo_data.spec import BUNDLES, SOURCES, Source

SYNTHETIC = (
    Source("bud", "pairs", None, "delivery/pairs", ("image/*.tif", "mask/*.tif"), 4, "synthetic pairs"),
    Source("bud", "notes", None, "outputs/run", ("notes.json",), 1, "synthetic provenance", kind="provenance"),
)


class SpecTests(unittest.TestCase):
    def test_every_source_is_well_formed(self) -> None:
        names = [source.name for source in SOURCES]
        self.assertEqual(len(names), len(set(names)))
        for source in SOURCES:
            with self.subTest(source=source.name):
                self.assertIn(source.bundle, BUNDLES)
                self.assertEqual((source.catalog_key is None), (source.path is not None))
                self.assertIn(source.kind, ("data", "provenance"))
                self.assertGreater(source.expected_files, 0)


class DataBundleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        base = Path(self.temporary.name)
        self.data = base / "data"
        self.output = base / "out"
        pairs = self.data / "delivery" / "pairs"
        for index in range(2):
            for kind in ("image", "mask"):
                path = pairs / kind / f"case_{index}.tif"
                path.parent.mkdir(parents=True, exist_ok=True)
                tifffile.imwrite(str(path), np.full((3, 4), index, dtype=np.uint8))
        notes = self.data / "outputs" / "run" / "notes.json"
        notes.parent.mkdir(parents=True)
        notes.write_text('{"ok": true}\n', encoding="utf-8")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _inventory(self) -> Path:
        with patch.object(inventory_module, "sources_for", lambda bundle: SYNTHETIC):
            inventory = inventory_bundle("bud", self.data)
        inventory["cross_checks"] = {}
        path = Path(self.temporary.name) / "inventory_bud.json"
        path.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def test_inventory_records_hashes_shapes_and_archive_paths(self) -> None:
        inventory = json.loads(self._inventory().read_text(encoding="utf-8"))
        rows = {row["archive_path"]: row for row in inventory["files"]}
        image = rows["data/delivery/pairs/image/case_1.tif"]
        source = self.data / "delivery" / "pairs" / "image" / "case_1.tif"
        self.assertEqual(image["sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
        self.assertEqual((image["shape"], image["dtype"]), ([3, 4], "uint8"))
        self.assertIn("provenance/notes/notes.json", rows)
        self.assertEqual(inventory["file_count"], 5)

    def test_inventory_refuses_an_unexpected_file_count(self) -> None:
        (self.data / "delivery" / "pairs" / "image" / "extra.tif").write_bytes(b"x")
        with patch.object(inventory_module, "sources_for", lambda bundle: SYNTHETIC):
            with self.assertRaisesRegex(InventoryError, "expected 4 files, found 5"):
                inventory_bundle("bud", self.data)

    def test_build_is_deterministic_and_checksummed(self) -> None:
        inventory = self._inventory()
        first = build_bundle(inventory, self.data, self.output / "a", release_date="20261029", minimum_free_bytes=0)
        second = build_bundle(inventory, self.data, self.output / "b", release_date="20261029", minimum_free_bytes=0)
        self.assertEqual(first["sha256"], second["sha256"])
        with zipfile.ZipFile(first["zip_path"]) as archive:
            top = "zenodo_branch_data_bud_20261029/"
            names = archive.namelist()
            self.assertTrue(all(name.startswith(top) for name in names))
            sums = archive.read(top + CHECKSUM_FILE).decode("utf-8").splitlines()
            listed = dict(reversed(line.split("  ", 1)) for line in sums)
            self.assertEqual(set(listed), {name[len(top):] for name in names} - {CHECKSUM_FILE})
            for name, digest in listed.items():
                self.assertEqual(hashlib.sha256(archive.read(top + name)).hexdigest(), digest)
            self.assertIn(b"CC BY-NC 4.0", archive.read(top + "LICENSE"))

    def test_build_refuses_a_file_changed_after_the_inventory(self) -> None:
        inventory = self._inventory()
        tifffile.imwrite(str(self.data / "delivery" / "pairs" / "mask" / "case_0.tif"), np.ones((3, 4), np.uint8))
        with self.assertRaisesRegex(DataBundleError, "changed after the inventory"):
            build_bundle(inventory, self.data, self.output, release_date="20261029", minimum_free_bytes=0)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_build_refuses_when_free_space_would_drop_below_the_limit(self) -> None:
        with self.assertRaisesRegex(DataBundleError, "must stay free"):
            build_bundle(self._inventory(), self.data, self.output, release_date="20261029", minimum_free_bytes=10**18)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_build_refuses_output_inside_the_data_root(self) -> None:
        with self.assertRaisesRegex(DataBundleError, "outside the data root"):
            build_bundle(self._inventory(), self.data, self.data / "out", release_date="20261029", minimum_free_bytes=0)


TRACK_RUN = "outputs/vr/track_run"
UTRACK_RUN = "outputs/vr/utrack_run"
TRACK_SYNTHETIC = (
    Source("track", "gt", None, f"{TRACK_RUN}/working_copies/vt", ("[0-9]/0/tip_id.tif",), 2, "movies",
           archive_prefix="data/vt"),
    Source("track", "results", None, f"{TRACK_RUN}/results", ("track/s[0-9]/tips.npz",), 2, "tracks",
           archive_prefix="benchmark/branch_track"),
    Source("track", "code", None, f"{UTRACK_RUN}/tools/utrack", ("**/*",), 2, "u-track",
           archive_prefix="code/utrack"),
    Source("track", "records", None, TRACK_RUN, ("checksums.sha256", "working_copies.jsonl"), 2, "records",
           archive_prefix="provenance/track_run"),
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TrackBundleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        base = Path(self.temporary.name)
        self.data = base / "data"
        self.output = base / "out"
        track = self.data / TRACK_RUN
        utrack = self.data / UTRACK_RUN
        records = []
        sealed = []
        for k in range(2):
            stack = np.zeros((4, 64, 64), dtype=np.uint16)
            stack[:, k, k] = k + 1
            movie = track / "working_copies" / "vt" / str(k) / "0" / "tip_id.tif"
            movie.parent.mkdir(parents=True)
            tifffile.imwrite(str(movie), stack)
            records.append({"action": "copied_verified", "copy": f"vt\\{k}\\0\\tip_id.tif", "sha256": _sha(movie)})
            tips = track / "results" / "track" / f"s{k}" / "tips.npz"
            tips.parent.mkdir(parents=True)
            np.savez(str(tips), track=np.arange(4 * (k + 1)).reshape(-1, 4))
            sealed.append(f"{_sha(tips)}  results/track/s{k}/tips.npz")
        jsonl = track / "working_copies.jsonl"
        jsonl.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        sealed.append(f"{_sha(jsonl)}  working_copies.jsonl")
        (track / "checksums.sha256").write_text("\n".join(sealed) + "\n", encoding="utf-8")
        code = utrack / "tools" / "utrack"
        (code / "u-track-master").mkdir(parents=True)
        (code / "u-track-master" / "LICENSE").write_text("GPL v3\n", encoding="utf-8")
        manifest = f"{_sha(code / 'u-track-master' / 'LICENSE')}  reference/call_utrack/u-track-master/LICENSE\n"
        (code / "MANIFEST.sha256").write_text(manifest, encoding="utf-8")
        (utrack / "checksums.sha256").write_text(
            f"{_sha(code / 'u-track-master' / 'LICENSE')}  tools/utrack/u-track-master/LICENSE\n"
            f"{_sha(code / 'MANIFEST.sha256')}  tools/utrack/MANIFEST.sha256\n",
            encoding="utf-8",
        )
        ratios = {"precision": 0.9, "recall": 0.8, "f1": 0.85, "CT": 0.5, "TF": 0.9, "CT_min20": None, "TF_min20": 0.4}
        benchmark = utrack / "results" / "benchmark_t1-20250921-utrack-vendored_v1.json"
        benchmark.parent.mkdir(parents=True)
        benchmark.write_text(
            json.dumps({"corpus_aggregate": {"M4_M5_ratios": {"branch_track": ratios, "utrack_vendored": ratios}}}),
            encoding="utf-8",
        )
        self.patches = [
            patch.object(inventory_module, "sources_for", lambda bundle: TRACK_SYNTHETIC),
            patch("tools.zenodo_data.spec.TRACK_RUNS", (TRACK_RUN, UTRACK_RUN)),
            patch("tools.zenodo_data.spec.UTRACK_RUN", UTRACK_RUN),
        ]
        for item in self.patches:
            item.start()

    def tearDown(self) -> None:
        for item in reversed(self.patches):
            item.stop()
        self.temporary.cleanup()

    def _inventory(self) -> Path:
        inventory = inventory_module.inventory_bundle("track", self.data)
        inventory["cross_checks"] = inventory_module.cross_check(inventory, self.data)
        path = Path(self.temporary.name) / "inventory_track.json"
        path.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def test_cross_checks_accept_files_matching_the_sealed_records(self) -> None:
        inventory = json.loads(self._inventory().read_text(encoding="utf-8"))
        self.assertTrue(all(check["ok"] for check in inventory["cross_checks"].values()), inventory["cross_checks"])
        paths = {row["archive_path"] for row in inventory["files"]}
        self.assertIn("data/vt/1/0/tip_id.tif", paths)
        self.assertIn("benchmark/branch_track/track/s0/tips.npz", paths)
        self.assertIn("code/utrack/u-track-master/LICENSE", paths)

    def test_cross_checks_flag_a_file_that_differs_from_the_sealed_record(self) -> None:
        np.savez(str(self.data / TRACK_RUN / "results/track/s1/tips.npz"), track=np.zeros((1, 4)))
        path = self._inventory()
        check = json.loads(path.read_text(encoding="utf-8"))["cross_checks"]["sealed_track_run"]
        self.assertFalse(check["ok"])
        self.assertEqual(check["differ"], ["results/track/s1/tips.npz"])
        with self.assertRaisesRegex(DataBundleError, "cross-checks failed"):
            build_bundle(path, self.data, self.output, release_date="20261029", minimum_free_bytes=0)

    def test_track_bundle_is_deflated_deterministic_and_split_licensed(self) -> None:
        inventory = self._inventory()
        first = build_bundle(inventory, self.data, self.output / "a", release_date="20261029", minimum_free_bytes=0)
        second = build_bundle(inventory, self.data, self.output / "b", release_date="20261029", minimum_free_bytes=0)
        self.assertEqual(first["sha256"], second["sha256"])
        self.assertEqual(first["compression"], "deflate")
        top = "zenodo_branch_data_track_20261029/"
        with zipfile.ZipFile(first["zip_path"]) as archive:
            info = archive.getinfo(top + "data/vt/0/0/tip_id.tif")
            self.assertEqual(info.compress_type, zipfile.ZIP_DEFLATED)
            self.assertLess(info.compress_size, info.file_size)
            source = self.data / TRACK_RUN / "working_copies/vt/0/0/tip_id.tif"
            self.assertEqual(archive.read(info), source.read_bytes())
            self.assertIn(b"GNU General Public License v3", archive.read(top + "LICENSE"))
            readme_text = archive.read(top + "README.md").decode("utf-8")
            self.assertIn("This is the data set behind the TRACK table of the article", readme_text)
            self.assertIn("| BRANCH tracking | 0.900 | 0.800 | 0.850 | 0.500 | 0.900 | - | 0.400 |", readme_text)


class AgeRealBundleTests(unittest.TestCase):
    def test_cross_check_uses_the_d_discovery_record_of_identical_local_copies(self) -> None:
        from tools.zenodo_data.spec import DISCOVERY_HASHES

        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary) / "data"
            movie = data / "real" / "class_I" / "m1" / "movie_dt60s_ij_sift.tif"
            movie.parent.mkdir(parents=True)
            tifffile.imwrite(str(movie), np.ones((2, 8, 8), np.uint16))
            record = data / DISCOVERY_HASHES
            record.parent.mkdir(parents=True)

            def write_record(digest: str) -> None:
                rows = [
                    {"rel": "x/movie.tif", "sha256": digest, "class": "identical_local",
                     "matches": ["data/real/class_I/m1/movie_dt60s_ij_sift.tif"]},
                    {"rel": "y/other.tif", "sha256": "0" * 64, "class": "d_only", "matches": []},
                ]
                record.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

            sources = (Source("age_real", "real", None, "real", ("class_*/*/movie_dt60s_ij_sift.tif",), 1, "movies"),)
            with patch.object(inventory_module, "sources_for", lambda bundle: sources):
                inventory = inventory_module.inventory_bundle("age_real", data)
            write_record(_sha(movie))
            self.assertTrue(inventory_module.cross_check(inventory, data)["d_originals_identical"]["ok"])
            write_record("f" * 64)
            check = inventory_module.cross_check(inventory, data)["d_originals_identical"]
            self.assertEqual(check["differ"], ["real/class_I/m1/movie_dt60s_ij_sift.tif"])


class CutBundleTests(unittest.TestCase):
    """The loop-opening benchmark: same frames everywhere, the run's checksums, the published error."""

    FRAMES = ("movie-a-12.tif", "movie-b-7.tif")

    def setUp(self) -> None:
        from dataclasses import replace

        from tools.zenodo_data import spec

        self.spec = spec
        self.temporary = tempfile.TemporaryDirectory()
        base = Path(self.temporary.name)
        self.data = base / "data"
        self.output = base / "out"
        self.dataset = self.data / spec.SKELETON_LOOP
        self.run = self.data / spec.CUT_AGE_DEFAULT_RUN
        for value, folder in enumerate(("mask", "neuron_structure_age", "trees"), start=1):
            for index, name in enumerate(self.FRAMES):
                self._write(self.dataset / folder / name, value + index)
        self._write(self.dataset / "trees" / "movie-c-3.tif", 9)          # a TREES frame without a reference
        metrics = self.dataset / "topology_metrics_open_cycles"
        metrics.mkdir(parents=True)
        (metrics / "metrics.json").write_text("{}\n", encoding="utf-8")
        (metrics / "probe_points.json").write_text("{}\n", encoding="utf-8")
        for index, name in enumerate(self.FRAMES):
            self._write(self.run / "structure_age_default" / name, 20 + index)
        (self.run / "scripts").mkdir(parents=True)
        (self.run / "scripts" / "age_default_19frames.py").write_text("# the run script\n", encoding="utf-8")
        (self.run / "age_default_19frames.json").write_text('{"artifact": "age-default"}\n', encoding="utf-8")
        self._write_run_checksums()
        counts = {"skeleton_loop_cut_benchmark": 9, "cut_age_default_structures": 2, "cut_age_default_run": 2}
        self.sources = tuple(replace(source, expected_files=counts[source.name]) for source in spec.CUT_SOURCES)
        self.measured = {
            label: {"wmae": value, "scored_pairs": 1000 + index, "rejected_probes": index}
            for index, (label, value) in enumerate(spec.CUT_WMAE_EXPECTED.items())
        }

    def tearDown(self) -> None:
        self.temporary.cleanup()

    @staticmethod
    def _write(path: Path, value: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(str(path), np.full((16, 16), value, dtype=np.uint8))

    def _write_run_checksums(self) -> None:
        lines = [
            f"{_sha(self.run / 'structure_age_default' / name)} *./structure_age_default/{name}"
            for name in self.FRAMES
        ]
        lines.append(f"{'0' * 64} *./planes_age_default/ignored.npz")
        (self.run / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _inventory(self) -> Path:
        with patch.object(inventory_module, "sources_for", lambda bundle: self.sources), \
                patch.object(inventory_module, "_cut_wmae", lambda folders: self.measured):
            inventory = inventory_module.inventory_bundle("cut", self.data)
            inventory["cross_checks"] = inventory_module.cross_check(inventory, self.data)
        path = Path(self.temporary.name) / "inventory_cut.json"
        path.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def test_cross_checks_accept_a_complete_benchmark(self) -> None:
        inventory = json.loads(self._inventory().read_text(encoding="utf-8"))
        checks = inventory["cross_checks"]
        self.assertEqual(
            sorted(checks),
            ["one_file_per_reference_frame", "structures_match_the_run_checksums",
             "structures_sit_in_the_dataset_folder", "wmae"],
        )
        self.assertTrue(all(check["ok"] for check in checks.values()), checks)
        self.assertEqual(checks["one_file_per_reference_frame"]["frames"], 2)
        paths = {row["archive_path"] for row in inventory["files"]}
        prefix = f"data/{self.spec.SKELETON_LOOP}"
        self.assertIn(f"{prefix}/mask/movie-a-12.tif", paths)
        self.assertIn(f"{prefix}/neuron_structure_age_default/movie-a-12.tif", paths)
        self.assertIn("provenance/cut_age_default_run/scripts/age_default_19frames.py", paths)

    def test_a_structure_that_differs_from_the_run_record_is_flagged(self) -> None:
        self._write(self.run / "structure_age_default" / self.FRAMES[0], 99)
        path = self._inventory()
        check = json.loads(path.read_text(encoding="utf-8"))["cross_checks"]["structures_match_the_run_checksums"]
        self.assertFalse(check["ok"])
        self.assertEqual(check["differ"], [self.FRAMES[0]])
        with self.assertRaisesRegex(DataBundleError, "cross-checks failed"):
            build_bundle(path, self.data, self.output, release_date="20261211", minimum_free_bytes=0)

    def test_a_method_without_a_reference_frame_is_flagged(self) -> None:
        from dataclasses import replace

        (self.dataset / "neuron_structure_age" / self.FRAMES[1]).unlink()
        self.sources = tuple(
            replace(source, expected_files=8) if source.name == "skeleton_loop_cut_benchmark" else source
            for source in self.sources
        )
        check = json.loads(self._inventory().read_text(encoding="utf-8"))["cross_checks"]["one_file_per_reference_frame"]
        self.assertFalse(check["ok"])
        self.assertEqual(check["missing"]["neuron_structure_age"], [self.FRAMES[1]])

    def test_an_error_that_differs_from_the_published_one_stops_the_build(self) -> None:
        self.measured["age_default"]["wmae"] += 0.01
        path = self._inventory()
        check = json.loads(path.read_text(encoding="utf-8"))["cross_checks"]["wmae"]
        self.assertFalse(check["ok"])
        self.assertEqual(check["differ"], ["age_default"])
        with self.assertRaisesRegex(DataBundleError, "cross-checks failed"):
            build_bundle(path, self.data, self.output, release_date="20261211", minimum_free_bytes=0)

    def test_cut_bundle_is_deflated_and_its_readme_gives_the_command_and_the_errors(self) -> None:
        inventory = self._inventory()
        first = build_bundle(inventory, self.data, self.output / "a", release_date="20261211", minimum_free_bytes=0)
        second = build_bundle(inventory, self.data, self.output / "b", release_date="20261211", minimum_free_bytes=0)
        self.assertEqual(first["sha256"], second["sha256"])
        self.assertEqual(first["compression"], "deflate")
        top = "zenodo_branch_data_cut_20261211/"
        prefix = f"{top}data/{self.spec.SKELETON_LOOP}/"
        with zipfile.ZipFile(first["zip_path"]) as archive:
            structure = archive.getinfo(prefix + "neuron_structure_age_default/movie-b-7.tif")
            self.assertEqual(structure.compress_type, zipfile.ZIP_DEFLATED)
            self.assertEqual(
                archive.read(structure), (self.run / "structure_age_default" / "movie-b-7.tif").read_bytes()
            )
            readme_text = archive.read(top + "README.md").decode("utf-8")
        for fragment in (
            "python -m branch.cut evaluate --data-root '<dest>\\zenodo_branch_data_cut_20261211\\data' "
            "--dataset skeleton_loop `",
            "--structure age_default=neuron_structure_age_default `",
            "--structure maps_2024=neuron_structure_age `",
            "| BRANCH.Cut with the released AGE model | `neuron_structure_age_default/` | 4.62 | 1000 |",
            "| BRANCH.Cut, 2024 structures | `neuron_structure_age/` | 3.98 | 1001 |",
            "| TREES | `trees/` | 11.44 | 1002 |",
            "| `trees/` | TREES | 3 |",
            "the cuts can be scored from it, not computed again",
        ):
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, readme_text)
        # The README describes content only: no status of the record, no local path.
        self.assertNotIn("## Status", readme_text)
        # The command names the data root itself: an environment variable would also move the model cache.
        self.assertNotIn("VALIDATION_DATA_ROOT", readme_text)
        self.assertNotIn(str(self.data), readme_text)


class MovieBundleTests(unittest.TestCase):
    MOVIES = ("S1_ClassI_dynamics_v1.tif", "S10_ClassIV_overall_dynamics_v1.tif")

    def setUp(self) -> None:
        from tools.zenodo_data.spec import MOVIE_PUBLICATION_RENAMES, MOVIE_VERIFY

        self.temporary = tempfile.TemporaryDirectory()
        repository = Path(self.temporary.name) / "repo"
        self.data = repository / "data"
        self.data.mkdir(parents=True)
        self.movie_dir = repository / "output" / "movie"
        self.movie_dir.mkdir(parents=True)
        digests = {}
        for index, name in enumerate(self.MOVIES):
            tifffile.imwrite(str(self.movie_dir / name), np.full((3, 4, 5), index, np.uint8))
            digests[name] = _sha(self.movie_dir / name)
        columns = ["movie_id", "version", "proposed_output_filename", "output_sha256", "output_axes",
                   "output_frame_count", "output_height", "output_width", "recommended_playback_fps"]
        rows = [["S1", "v1", self.MOVIES[0], digests[self.MOVIES[0]], "TYX", "3", "4", "5", "8"],
                ["S10", "v1", self.MOVIES[1], digests[self.MOVIES[1]], "TYXS", "3", "4", "5", "8"],
                ["S10", "v3", "S10_ClassIV_overall_dynamics_v3.tif", "", "", "", "", "", "8"]]
        self.manifest = self.movie_dir / "movie_manifest.tsv"
        self.manifest.write_text("\n".join("\t".join(r) for r in [columns] + rows) + "\n", encoding="utf-8")
        (self.movie_dir / "movie_sources.tsv").write_text(
            "movie_id\tversion\tsource_id\tacquisition_id\nS1\tv1\tCI25\tclass-i-a\nS10\tv1\tCIV02\tclass-iv-b\n",
            encoding="utf-8",
        )
        records = {name: _sha(self.movie_dir / name) for name in ("movie_manifest.tsv", "movie_sources.tsv")}
        (self.movie_dir / "checksums.sha256").write_text(
            "".join(f"{digest}  {name}\n" for name, digest in sorted({**digests, **records}.items())),
            encoding="utf-8",
        )
        verify = self.data / MOVIE_VERIFY
        verify.parent.mkdir(parents=True)
        outputs = [{"filename": name, "sha256": digest} for name, digest in digests.items()]
        verify.write_text(json.dumps({"exit_code": 0, "stdout": json.dumps({"outputs": outputs})}), encoding="utf-8")
        sources = (
            Source("movies", "supplementary_movies", None, "output/movie", ("S*_v[0-9].tif",), 2, "movies",
                   archive_prefix="movies", base="repository", renames=MOVIE_PUBLICATION_RENAMES),
            Source("movies", "records", None, "output/movie",
                   ("checksums.sha256", "movie_manifest.tsv", "movie_sources.tsv"), 3, "records",
                   archive_prefix="provenance", base="repository"),
        )
        self.patch = patch.object(inventory_module, "sources_for", lambda bundle: sources)
        self.patch.start()

    def tearDown(self) -> None:
        self.patch.stop()
        self.temporary.cleanup()

    def _inventory(self) -> Path:
        inventory = inventory_module.inventory_bundle("movies", self.data)
        inventory["cross_checks"] = inventory_module.cross_check(inventory, self.data)
        path = Path(self.temporary.name) / "inventory_movies.json"
        path.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path

    def test_published_numbering_is_applied_only_inside_the_archive(self) -> None:
        path = self._inventory()
        inventory = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(all(check["ok"] for check in inventory["cross_checks"].values()), inventory["cross_checks"])
        rows = {row["archive_path"]: row for row in inventory["files"]}
        self.assertEqual(rows["movies/S9_ClassIV_overall_dynamics_v1.tif"]["source_file"],
                         "../output/movie/S10_ClassIV_overall_dynamics_v1.tif")
        result = build_bundle(path, self.data, Path(self.temporary.name) / "out", release_date="20261029",
                              minimum_free_bytes=0)
        top = "zenodo_branch_supplementary_movies_20261029/"
        with zipfile.ZipFile(result["zip_path"]) as archive:
            self.assertEqual(archive.getinfo(top + "movies/S1_ClassI_dynamics_v1.tif").compress_type, zipfile.ZIP_STORED)
            self.assertEqual(archive.read(top + "movies/S9_ClassIV_overall_dynamics_v1.tif"),
                             (self.movie_dir / "S10_ClassIV_overall_dynamics_v1.tif").read_bytes())
            self.assertEqual(archive.read(top + "provenance/movie_manifest.tsv"), self.manifest.read_bytes())
            numbering = archive.read(top + "publication_numbering.tsv").decode("utf-8").splitlines()
            self.assertEqual(numbering[2].split("\t")[:4],
                             ["S9_ClassIV_overall_dynamics_v1.tif", "S9", "S10_ClassIV_overall_dynamics_v1.tif", "S10"])
            readme_text = archive.read(top + "README.md").decode("utf-8")
            self.assertIn("| `S9_ClassIV_overall_dynamics_v1.tif` | IV | CIV02 (`class-iv-b`) | "
                          "SEG/soma, Track, Bud, Age | 3 x 4 x 5 | RGB | 8 |", readme_text)
            self.assertNotIn("S10_", readme_text)

    def test_a_movie_that_differs_from_its_manifest_row_is_flagged(self) -> None:
        text = self.manifest.read_text(encoding="utf-8").replace(_sha(self.movie_dir / self.MOVIES[0]), "0" * 64)
        self.manifest.write_text(text, encoding="utf-8")
        inventory = json.loads(self._inventory().read_text(encoding="utf-8"))
        self.assertEqual(inventory["cross_checks"]["movie_manifest"]["differ"], [self.MOVIES[0]])
        # The changed manifest no longer matches the folder's checksums either.
        self.assertEqual(inventory["cross_checks"]["movie_checksums"]["differ"], ["movie_manifest.tsv"])


if __name__ == "__main__":
    unittest.main()
