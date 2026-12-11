"""Raw scalar maps: the two files Branch.Cut reads, written from a movie.

CPU unit tests on stub networks, without data or model. ``_ConvBN`` is a small
random network whose raw output is negative everywhere, which is exactly the
case that separates a raw map from an age field: the field is all zeros, the
map keeps the values.
"""

import contextlib
import gc
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from branch.age import write_raw_scalar_maps
from branch.age.cli import main
from branch.age.config import HISTORICAL_RUNTIME_PROFILE, SAFE_EVAL_RUNTIME_PROFILE
from branch.age.inference import estimate_age_movie
from branch.age.portable import predict_historical_age_scalar
from branch.age.raw_maps import (
    BACKWARD_NAME,
    FORWARD_NAME,
    MANIFEST_NAME,
    RAW_MAPS_SCHEMA,
)
from tests.age.test_historical_runtime import (
    _ConvBN,
    _FirstChannel,
    _historical_predictor,
    _metadata,
    _uint32,
)


def _movie(seed: int = 21, frames: int = 66) -> np.ndarray:
    return np.random.RandomState(seed).randint(0, 256, size=(frames, 20, 24)).astype(np.uint8)


class RawScalarMapTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.predictor = _historical_predictor(_ConvBN())
        self.frames = _movie()

    def tearDown(self) -> None:
        gc.collect()          # release any mapped movie before Windows deletes the folder
        self.temporary.cleanup()

    def write(self, name: str = "maps", **options):
        options.setdefault("predictor", self.predictor)
        options.setdefault("runtime", HISTORICAL_RUNTIME_PROFILE)
        frames = options.pop("frames", self.frames)
        return write_raw_scalar_maps(frames, self.root / name, **options)

    def read(self, name: str, file_name: str) -> np.ndarray:
        return tifffile.imread(str(self.root / name / file_name))

    def test_layout(self) -> None:
        """A 66-frame movie gives 3 planes per map: 63 fewer than the movie."""
        self.write()
        for file_name in (FORWARD_NAME, BACKWARD_NAME):
            with self.subTest(file=file_name):
                array = self.read("maps", file_name)
                self.assertEqual(array.shape, (3, 20, 24))
                self.assertEqual(array.dtype, np.float32)
        self.assertEqual((FORWARD_NAME, BACKWARD_NAME), ("age_64_forward.tif", "age_64_backward.tif"))
        self.assertEqual(sorted(path.name for path in (self.root / "maps").iterdir()),
                         sorted([FORWARD_NAME, BACKWARD_NAME, MANIFEST_NAME]))

    def test_forward_plane_is_the_raw_scalar_of_its_window(self) -> None:
        self.write()
        forward = self.read("maps", FORWARD_NAME)
        for index in range(3):
            expected = predict_historical_age_scalar(
                self.frames[index:index + 64], predictor=self.predictor, runtime=HISTORICAL_RUNTIME_PROFILE)
            self.assertTrue(np.array_equal(_uint32(forward[index]), _uint32(expected)))

    def test_backward_plane_is_the_same_window_in_reverse_time_order(self) -> None:
        self.write()
        backward = self.read("maps", BACKWARD_NAME)
        for index in range(3):
            expected = predict_historical_age_scalar(
                np.ascontiguousarray(self.frames[index:index + 64][::-1]), predictor=self.predictor,
                runtime=HISTORICAL_RUNTIME_PROFILE)
            self.assertTrue(np.array_equal(_uint32(backward[index]), _uint32(expected)))

    def test_backward_is_the_forward_map_of_the_reversed_movie_flipped_back(self) -> None:
        self.write()
        self.write("reversed", frames=np.ascontiguousarray(self.frames[::-1]), include_backward=False)
        backward = self.read("maps", BACKWARD_NAME)
        forward_of_reversed = self.read("reversed", FORWARD_NAME)
        self.assertTrue(np.array_equal(_uint32(backward), _uint32(forward_of_reversed[::-1])))
        self.assertFalse(np.array_equal(backward, self.read("maps", FORWARD_NAME)))

    def test_values_are_neither_clipped_nor_masked(self) -> None:
        """Where the raw scalar is not positive, the age field is 0 and invalid; the map keeps the value."""
        self.write()
        forward = self.read("maps", FORWARD_NAME)
        not_positive = forward <= 0
        self.assertGreater(float(not_positive.mean()), 0.9)       # most of this stub's output
        self.assertGreater(len(np.unique(forward[not_positive])), 100)
        self.assertLess(float(forward.min()), -0.1)
        field = estimate_age_movie(self.frames, predictor=self.predictor, metadata=_metadata(66),
                                   runtime=HISTORICAL_RUNTIME_PROFILE).forward
        self.assertEqual(float(np.abs(field.values[not_positive]).max()), 0.0)
        self.assertFalse(field.validity_mask[not_positive].any())
        self.assertTrue(field.validity_mask[~not_positive].all())

    def test_positive_values_agree_with_the_age_field(self) -> None:
        """Where the raw scalar is positive, the field is clip(64 x raw - 1, 0, 63)."""
        predictor = _historical_predictor(_FirstChannel())
        frames = np.random.RandomState(22).randint(1, 256, size=(65, 20, 24)).astype(np.uint8)
        self.write("positive", frames=frames, predictor=predictor)
        raw = self.read("positive", FORWARD_NAME)
        field = estimate_age_movie(frames, predictor=predictor, metadata=_metadata(65),
                                   runtime=HISTORICAL_RUNTIME_PROFILE).forward
        self.assertGreater(float(raw.min()), 0.0)
        expected = np.clip(np.clip(raw * 64.0, 0.0, 64.0) - 1.0, 0.0, 63.0).astype(np.float32)
        self.assertTrue(np.array_equal(_uint32(field.values), _uint32(expected)))

    def test_manifest(self) -> None:
        manifest = self.write(source_uri="movie.tif", input_sha256="ab" * 32)
        on_disk = json.loads((self.root / "maps" / MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertEqual(manifest, on_disk)
        self.assertEqual(manifest["schema_version"], RAW_MAPS_SCHEMA)
        self.assertEqual((manifest["window"], manifest["frame_count"], manifest["plane_count"]), (64, 66, 3))
        self.assertEqual(manifest["frame_shape"], [20, 24])
        self.assertEqual(manifest["alignment"][FORWARD_NAME], "plane i belongs to frame i + 63")
        self.assertIn("plane i belongs to frame i", manifest["alignment"][BACKWARD_NAME])
        self.assertIn("not clipped", manifest["quantity"])
        self.assertEqual(manifest["runtime_profile"], HISTORICAL_RUNTIME_PROFILE)
        self.assertEqual(manifest["input"], {"source_uri": "movie.tif", "sha256": "ab" * 32, "dtype": "uint8"})
        self.assertEqual(sorted(manifest["outputs"]), sorted([FORWARD_NAME, BACKWARD_NAME]))
        for name, entry in manifest["outputs"].items():
            self.assertEqual(entry["shape"], [3, 20, 24])
            self.assertEqual(len(entry["sha256"]), 64)
        self.assertEqual(manifest["warnings"], ["historical_runtime_batch_composition_dependent",
                                                "historical_runtime_reverse_not_covered_by_validation"])

    def test_forward_only(self) -> None:
        manifest = self.write(include_backward=False)
        self.assertEqual(sorted(manifest["outputs"]), [FORWARD_NAME])
        self.assertFalse((self.root / "maps" / BACKWARD_NAME).exists())
        self.assertEqual(manifest["warnings"], ["historical_runtime_batch_composition_dependent"])

    def test_the_safe_runtime_can_be_selected(self) -> None:
        manifest = self.write(runtime=SAFE_EVAL_RUNTIME_PROFILE)
        self.assertEqual(manifest["runtime_profile"], SAFE_EVAL_RUNTIME_PROFILE)
        self.assertEqual(manifest["warnings"], [])
        expected = predict_historical_age_scalar(self.frames[:64], predictor=self.predictor,
                                                 runtime=SAFE_EVAL_RUNTIME_PROFILE)
        self.assertTrue(np.array_equal(_uint32(self.read("maps", FORWARD_NAME)[0]), _uint32(expected)))

    def test_existing_maps_are_not_replaced(self) -> None:
        self.write()
        before = (self.root / "maps" / FORWARD_NAME).read_bytes()
        with self.assertRaisesRegex(ValueError, "will not be overwritten"):
            self.write()
        self.assertEqual((self.root / "maps" / FORWARD_NAME).read_bytes(), before)
        self.write(overwrite=True)
        self.assertEqual((self.root / "maps" / FORWARD_NAME).read_bytes(), before)

    def test_progress_and_cancel(self) -> None:
        seen = []
        self.write(progress=lambda done, total: seen.append((done, total)))
        self.assertEqual(seen, [(1, 3), (2, 3), (3, 3)])
        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            self.write("cancelled", should_cancel=lambda: True)
        self.assertFalse((self.root / "cancelled" / FORWARD_NAME).exists())
        self.assertFalse((self.root / "cancelled" / MANIFEST_NAME).exists())

    def test_input_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least 64 frames"):
            self.write("short", frames=self.frames[:63])
        with self.assertRaisesRegex(ValueError, r"\[T,Y,X\]"):
            self.write("flat", frames=self.frames[0])
        with self.assertRaises(ValueError):
            self.write("unknown", runtime="unknown_profile")

    def test_command_line(self) -> None:
        movie = self.root / "movie.tif"
        tifffile.imwrite(str(movie), self.frames[:65], metadata={"axes": "QYX"})
        stdout = io.StringIO()
        with patch("branch.age.cli.load_age_artifact", return_value=self.predictor):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                code = main(["raw-maps", str(movie), "--artifact", "age-default", "--axes", "TYX",
                             "--runtime", HISTORICAL_RUNTIME_PROFILE, "--output", str(self.root / "cli")])
        self.assertEqual(code, 0)
        response = json.loads(stdout.getvalue())
        self.assertEqual(response["files"], sorted([BACKWARD_NAME, FORWARD_NAME]))
        self.assertEqual((response["planes"], response["frame_count"]), (2, 65))
        self.assertEqual(response["runtime_profile"], HISTORICAL_RUNTIME_PROFILE)
        manifest = json.loads((self.root / "cli" / MANIFEST_NAME).read_text(encoding="utf-8"))
        self.assertEqual(manifest["input"]["source_uri"], str(movie.resolve()))
        self.assertEqual(len(manifest["input"]["sha256"]), 64)
        self.assertEqual(self.read("cli", FORWARD_NAME).shape, (2, 20, 24))
        # A second run on the same directory is refused with exit status 2.
        with patch("branch.age.cli.load_age_artifact", return_value=self.predictor):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    main(["raw-maps", str(movie), "--artifact", "age-default", "--axes", "TYX",
                          "--runtime", HISTORICAL_RUNTIME_PROFILE, "--output", str(self.root / "cli")])
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
