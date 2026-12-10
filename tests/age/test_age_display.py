"""The shared AGE-on-membrane composite of branch.age.visualization (owner decisions D60-D67).

Hand-computed values (float32 arithmetic, grey 100, contrast (0, 255), opacity 0.32) pin the
viridis lookup and the blend; the table itself is checked against matplotlib's and vispy's
``_viridis_data``, read as source text (never imported).
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from branch.age.visualization import (
    AGE_COLORMAP_ID,
    AGE_COMPOSITE_MAX_ALPHA,
    AGE_MEMBRANE_COMPOSITE_PROFILE,
    MEMBRANE_CONTRAST_PERCENTILES,
    VIRIDIS_RGB_U8,
    VIRIDIS_RGB_U8_SHA256,
    compose_age_membrane_planes,
    compose_age_membrane_rgb,
    membrane_contrast_limits,
    membrane_grey_u8,
    viridis_age_rgb,
)
from branch.shared.paths import repository_root

VIRIDIS_SHA256 = "18545f7c72a02f02a54f2e3f6ff9dcf357e0190ab9117a1f8fae44c6eaf179e0"


def _source_viridis(package: str, relative: str):
    """``_viridis_data`` parsed from a package's source file, located without importing it."""
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        return None
    path = Path(list(spec.submodule_search_locations)[0]) / relative
    if not path.is_file():
        return None
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_viridis_data" for target in node.targets
        ):
            return np.asarray(ast.literal_eval(node.value), dtype=np.float64)
    return None


def _frame(value=100, shape=(2, 4)):
    return np.full(shape, value, dtype=np.uint8)


def _compose_one(age, *, valid=True, mask=True, confidence=1.0, value=100):
    shape = (2, 4)
    ages = np.full(shape, age, dtype=np.float32)
    validity = np.full(shape, valid, dtype=bool)
    weights = np.full(shape, confidence, dtype=np.float32)
    membrane = np.full(shape, mask, dtype=bool)
    rgb = compose_age_membrane_rgb(_frame(value, shape), (0.0, 255.0), ages, validity, weights, membrane, max_alpha=0.32)
    return tuple(int(channel) for channel in rgb[0, 0])


class ViridisTableTests(unittest.TestCase):
    def test_the_table_is_uint8_read_only_and_pinned(self) -> None:
        self.assertEqual(VIRIDIS_RGB_U8.shape, (256, 3))
        self.assertEqual(VIRIDIS_RGB_U8.dtype, np.uint8)
        self.assertFalse(VIRIDIS_RGB_U8.flags.writeable)
        self.assertEqual(hashlib.sha256(VIRIDIS_RGB_U8.tobytes()).hexdigest(), VIRIDIS_SHA256)
        self.assertEqual(VIRIDIS_RGB_U8_SHA256, VIRIDIS_SHA256)
        for index, colour in ((0, (68, 1, 84)), (64, (59, 82, 139)), (128, (33, 145, 140)), (255, (253, 231, 37))):
            self.assertEqual(tuple(int(v) for v in VIRIDIS_RGB_U8[index]), colour)

    def test_the_table_is_rint_255_of_matplotlib_and_vispy_viridis(self) -> None:
        for package, relative in (("matplotlib", "_cm_listed.py"), ("vispy", "color/colormap.py")):
            with self.subTest(package=package):
                data = _source_viridis(package, relative)
                if data is None:
                    self.skipTest(f"{package} is not installed; its _viridis_data cannot be read")
                self.assertEqual(data.shape, (256, 3))
                np.testing.assert_array_equal(np.rint(255.0 * data).astype(np.uint8), VIRIDIS_RGB_U8)

    def test_ages_map_to_the_nearest_entry(self) -> None:
        def entry(age):
            rgb = viridis_age_rgb(np.asarray([age], dtype=np.float32))
            self.assertEqual(rgb.dtype, np.float32)
            return tuple(int(v) for v in rgb[0])

        self.assertEqual(entry(0.0), tuple(int(v) for v in VIRIDIS_RGB_U8[0]))
        self.assertEqual(entry(63.0), tuple(int(v) for v in VIRIDIS_RGB_U8[255]))
        self.assertEqual(entry(31.5), tuple(int(v) for v in VIRIDIS_RGB_U8[128]))
        self.assertEqual(entry(0.123), tuple(int(v) for v in VIRIDIS_RGB_U8[0]))
        self.assertEqual(entry(-5.0), tuple(int(v) for v in VIRIDIS_RGB_U8[0]))
        self.assertEqual(entry(70.0), tuple(int(v) for v in VIRIDIS_RGB_U8[255]))
        with self.assertRaises(ValueError):
            viridis_age_rgb(np.asarray([np.nan], dtype=np.float32))


class CompositeTests(unittest.TestCase):
    def test_hand_computed_composite_values(self) -> None:
        self.assertEqual(_compose_one(0.0), (90, 68, 95))
        self.assertEqual(_compose_one(63.0), (149, 142, 80))
        self.assertEqual(_compose_one(31.5), (79, 114, 113))
        self.assertEqual(_compose_one(np.nan), (100, 100, 100))
        self.assertEqual(_compose_one(0.0, valid=False), (100, 100, 100))
        self.assertEqual(_compose_one(0.0, mask=False), (100, 100, 100))
        self.assertEqual(_compose_one(0.0, confidence=0.0), (100, 100, 100))
        self.assertEqual(_compose_one(20.0, confidence=0.5), (92, 100, 107))
        self.assertEqual(_compose_one(0.0, confidence=2.0), (90, 68, 95))

    def test_grey_membrane_and_contrast_limits(self) -> None:
        grey = membrane_grey_u8(np.asarray([[0, 50, 200, 255]], dtype=np.uint8), (10.0, 210.0))
        self.assertEqual(grey.dtype, np.uint8)
        self.assertEqual(grey.tolist(), [[0, 51, 242, 255]])
        self.assertEqual(membrane_contrast_limits(np.arange(24).reshape(2, 3, 4), (0.0, 100.0)), (0.0, 23.0))
        self.assertEqual(membrane_contrast_limits(np.full((2, 3, 4), 9, dtype=np.uint8)), (9.0, 10.0))

    def test_misaligned_or_invalid_inputs_are_refused(self) -> None:
        frame = _frame()
        good = np.zeros((2, 4), dtype=np.float32)
        valid = np.ones((2, 4), dtype=bool)
        with self.assertRaises(ValueError):
            compose_age_membrane_rgb(frame, (0.0, 255.0), np.zeros((2, 3)), valid, good, valid)
        with self.assertRaises(ValueError):
            compose_age_membrane_rgb(frame, (0.0, 255.0), good, valid, good, valid[:, :3])
        for alpha in (0.0, 1.5):
            with self.assertRaises(ValueError):
                compose_age_membrane_rgb(frame, (0.0, 255.0), good, valid, good + 1, valid, max_alpha=alpha)
        nan_confidence = np.ones((2, 4), dtype=np.float32)
        nan_confidence[0, 0] = np.nan
        with self.assertRaises(ValueError):
            compose_age_membrane_rgb(frame, (0.0, 255.0), good, valid, nan_confidence, valid)
        with self.assertRaises(ValueError):
            compose_age_membrane_rgb(frame, (10.0, 10.0), good, valid, good, valid)
        with self.assertRaises(ValueError):
            membrane_grey_u8(frame, (5.0, 1.0))

    def test_planes_equal_the_per_plane_composite(self) -> None:
        rng = np.random.default_rng(7)
        frames = rng.integers(0, 256, size=(3, 5, 6), dtype=np.uint8)
        ages = rng.uniform(0.0, 63.0, size=(3, 5, 6)).astype(np.float32)
        valid = rng.random((3, 5, 6)) < 0.6
        confidence = valid.astype(np.float32)
        masks = rng.random((3, 5, 6)) < 0.5
        limits = membrane_contrast_limits(frames)
        planes = compose_age_membrane_planes(frames, limits, ages, valid, confidence, masks)
        self.assertEqual(planes.shape, (3, 5, 6, 3))
        self.assertEqual(planes.dtype, np.uint8)
        for index in range(3):
            np.testing.assert_array_equal(
                planes[index],
                compose_age_membrane_rgb(frames[index], limits, ages[index], valid[index], confidence[index], masks[index]),
            )
        with self.assertRaises(ValueError):
            compose_age_membrane_planes(frames[:2], limits, ages, valid, confidence, masks)

    def test_constants_equal_the_supplementary_movie_display_values(self) -> None:
        catalog = json.loads((repository_root() / "config" / "supplementary_movies.json").read_text(encoding="utf-8"))
        self.assertEqual(AGE_COMPOSITE_MAX_ALPHA, catalog["display"]["age_overlay_max_alpha"])
        self.assertEqual(list(MEMBRANE_CONTRAST_PERCENTILES), catalog["display"]["contrast_percentiles"])
        self.assertEqual(AGE_COLORMAP_ID, "viridis_256_rint_u8_nearest_v1")
        self.assertEqual(AGE_MEMBRANE_COMPOSITE_PROFILE, "branch.age.membrane-composite/v1")


class ImportTests(unittest.TestCase):
    def test_import_loads_no_torch_and_no_seg(self) -> None:
        script = (
            "import json, sys; import branch.age.visualization; "
            "print(json.dumps({'torch': 'torch' in sys.modules, "
            "'seg': any(m == 'branch.seg' or m.startswith('branch.seg.') for m in sys.modules), "
            "'inference': 'branch.age.inference' in sys.modules}))"
        )
        completed = subprocess.run([sys.executable, "-I", "-B", "-c", script], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout.strip().splitlines()[-1]),
                         {"torch": False, "seg": False, "inference": False})


if __name__ == "__main__":
    unittest.main()
