"""The overall-dynamics compositor of supplementary Movie S9 (repository id S10).

``render_s10_frames`` moved verbatim from the movie tool (owner decision,
2026-10-30); ``render_overall_dynamics_frames`` draws the same picture for any
subset of TRACK, BUD and AGE and must equal ``render_s10_frames`` with all four.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from branch.age.visualization import (
    compose_age_membrane_rgb,
    membrane_contrast_limits,
    membrane_grey_u8,
)
from branch.presentation.overall_dynamics import (
    BASE_COLOR,
    BUD_COLOR,
    BUD_DISPLAY_SCHEDULE,
    OVERALL_DYNAMICS_PROFILE,
    ContrastTransform,
    RenderingError,
    _diamond_ring_mask,
    _digit_mask,
    contrast_transform,
    overall_dynamics_positions,
    overall_dynamics_render_record,
    render_overall_dynamics_frames,
    render_s10_frames,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PRESENTATION_ROOT = REPOSITORY_ROOT / "src" / "branch" / "presentation"

#: The processed range starts at source frame 5, so local and absolute frames differ.
OFFSET = 5
FRAMES = 72  # 72 frames give 9 AGE planes, source frames 68..76
SHAPE = (40, 48)


class _Tracks:
    """A TRACK result stub: ``[track_id, frame (local), row, column]`` tables."""

    def __init__(self, tip=(), basis=()):
        self._tables = {
            "tip": np.asarray(tip, dtype=np.float64).reshape(-1, 4),
            "basis": np.asarray(basis, dtype=np.float64).reshape(-1, 4),
        }

    def track_table(self, kind):
        return self._tables[kind]


def _indices(count=FRAMES, offset=OFFSET):
    return np.arange(offset, offset + count, dtype=np.int64)


def _age(count=FRAMES, offset=OFFSET, value=20.0):
    planes = count - 63
    indices = _indices(count, offset)
    values = np.full((planes,) + SHAPE, value, dtype=np.float32)
    return SimpleNamespace(
        age_frames=values,
        validity_mask=np.ones(values.shape, dtype=bool),
        confidence_map=np.ones(values.shape, dtype=np.float32),
        source_frame_indices=indices[63:],
        metadata=SimpleNamespace(frame_count=count, frame_indices=indices),
    )


def _bud(onset_frame, labels_planes=FRAMES - 1):
    labels = np.zeros((labels_planes,) + SHAPE, dtype=np.uint32)
    labels[0, 4:8, 34:38] = 1
    event = SimpleNamespace(
        event_id="event-1", onset_frame=int(onset_frame), previous_frame=int(onset_frame) - 1,
        extent_plane=0, extent_label=1,
    )
    return SimpleNamespace(events=[event], event_labels=labels)


def _movie():
    rng = np.random.default_rng(20261030)
    return rng.integers(20, 200, size=(FRAMES,) + SHAPE, dtype=np.uint8)


def _mask():
    mask = np.zeros((FRAMES,) + SHAPE, dtype=bool)
    mask[:, 10:30, 5:25] = True
    return mask


class BoundaryTests(unittest.TestCase):
    def test_presentation_imports_no_model_gui_or_other_module(self):
        forbidden = (
            "torch", "napari", "magicgui", "qtpy", "PyQt5", "PyQt6", "PySide2", "PySide6",
            "branch.seg", "branch.bud", "branch.track", "branch_napari", "tools", "reference",
        )
        offenders = []
        for path in PRESENTATION_ROOT.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                names = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                for name in names:
                    if any(name == item or name.startswith(item + ".") for item in forbidden):
                        offenders.append(f"{path.name}: {name}")
        self.assertEqual(offenders, [])

    def test_importing_the_compositor_loads_no_torch(self):
        environment = dict(os.environ)
        environment["PYTHONPATH"] = (
            str(REPOSITORY_ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", "")
        )
        completed = subprocess.run(
            [
                sys.executable, "-c",
                "import sys; import branch.presentation.overall_dynamics; "
                "assert 'torch' not in sys.modules; "
                "assert 'branch.seg' not in sys.modules; "
                "assert 'branch.bud' not in sys.modules; "
                "assert 'branch.track' not in sys.modules",
            ],
            cwd=str(REPOSITORY_ROOT), env=environment, text=True, capture_output=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)


class OverallDynamicsTests(unittest.TestCase):
    def setUp(self):
        self.movie = _movie()
        self.mask = _mask()
        self.transform = contrast_transform(self.movie)
        # A tip at local frame 66 (AGE plane 3) and a base at local frame 63 (plane 0).
        self.tracks = _Tracks(tip=[(7, 66, 25, 12)], basis=[(2, 63, 18, 36)])
        # A BUD event whose onset is absolute frame OFFSET + 66 (AGE plane 3).
        self.bud = _bud(onset_frame=OFFSET + 66)
        self.age = _age()

    def _render(self, **kwargs):
        return list(render_overall_dynamics_frames(
            self.movie, _indices(), self.transform, **kwargs
        ))

    def test_with_every_stage_it_equals_the_s10_renderer(self):
        expected = list(render_s10_frames(
            self.movie, self.mask, self.tracks, self.bud, self.age, self.transform,
            age_max_alpha=0.32, bud_schedule=BUD_DISPLAY_SCHEDULE,
        ))
        actual = self._render(
            membrane_mask=self.mask, track_result=self.tracks, bud_result=self.bud,
            age_result=self.age,
        )
        self.assertEqual(len(actual), len(expected))
        self.assertEqual(len(actual), FRAMES - 63)
        for index, (left, right) in enumerate(zip(actual, expected)):
            with self.subTest(plane=index):
                np.testing.assert_array_equal(left, right)

    def test_the_age_planes_start_at_frame_63_of_the_range(self):
        positions = overall_dynamics_positions(_indices(), self.age)
        self.assertEqual(positions[0], (0, 63))
        self.assertEqual(positions[-1], (FRAMES - 64, FRAMES - 1))
        planes = self._render(membrane_mask=self.mask, age_result=self.age)
        for index, plane in enumerate(planes):
            expected = compose_age_membrane_rgb(
                self.movie[63 + index], (self.transform.low, self.transform.high),
                self.age.age_frames[index], self.age.validity_mask[index],
                self.age.confidence_map[index], self.mask[63 + index],
            )
            np.testing.assert_array_equal(plane, expected)

    def test_without_age_every_frame_is_a_grey_plane(self):
        planes = self._render()
        self.assertEqual(len(planes), FRAMES)
        limits = (self.transform.low, self.transform.high)
        for index in (0, 40, FRAMES - 1):
            grey = membrane_grey_u8(self.movie[index], limits)
            np.testing.assert_array_equal(planes[index], np.repeat(grey[..., None], 3, axis=-1))
        self.assertEqual(overall_dynamics_positions(_indices())[0], (None, 0))

    def test_tip_ids_are_drawn_on_their_local_frame_only(self):
        planes = self._render(membrane_mask=self.mask, track_result=self.tracks, age_result=self.age)
        glyph = _digit_mask("7")
        row0, column0 = 25 - 12, 12 + 5
        window = (slice(row0, row0 + glyph.shape[0]), slice(column0, column0 + glyph.shape[1]))
        for index, plane in enumerate(planes):
            white = np.all(plane[window] == 255, axis=-1)
            with self.subTest(plane=index):
                if index == 3:
                    np.testing.assert_array_equal(white, glyph)
                else:
                    self.assertFalse(np.array_equal(white, glyph))
        # No tip marker: the tip itself keeps the AGE-on-membrane colour.
        reference = self._render(membrane_mask=self.mask, age_result=self.age)
        np.testing.assert_array_equal(planes[3][25, 12], reference[3][25, 12])

    def test_bases_are_orange_diamonds_on_their_local_frame(self):
        planes = self._render(track_result=self.tracks, membrane_mask=self.mask, age_result=self.age)
        ring = _diamond_ring_mask(SHAPE, (18, 36), radius=3)
        self.assertTrue(np.all(planes[0][ring] == BASE_COLOR.astype(np.uint8)))
        self.assertFalse(np.all(planes[1][ring] == BASE_COLOR.astype(np.uint8)))

    def test_bud_outlines_follow_the_absolute_onset_three_opaque_two_fading(self):
        planes = self._render(bud_result=self.bud, membrane_mask=self.mask, age_result=self.age)
        reference = self._render(membrane_mask=self.mask, age_result=self.age)
        ring_pixel = (4, 33)  # just outside the component, inside its 2-pixel ring
        changed = [
            not np.array_equal(planes[index][ring_pixel], reference[index][ring_pixel])
            for index in range(len(planes))
        ]
        # Onset at plane 3; held on planes 3..7 (offsets 0..4), absent before and after.
        self.assertEqual(changed, [False, False, False, True, True, True, True, True, False])
        np.testing.assert_array_equal(planes[3][ring_pixel], BUD_COLOR.astype(np.uint8))
        # Offset 3 is drawn at 0.67, in the float32 arithmetic of the blend.
        grey = reference[6][ring_pixel].astype(np.float32)[None, :]
        opacity = np.full((1, 1), 0.67, dtype=np.float32)
        expected_fade = np.round(grey * (1.0 - opacity) + BUD_COLOR * opacity).astype(np.uint8)[0]
        np.testing.assert_array_equal(planes[6][ring_pixel], expected_fade)

    def test_age_needs_the_membrane_mask_and_aligned_indices(self):
        with self.assertRaises(RenderingError):
            self._render(age_result=self.age)
        with self.assertRaises(RenderingError):
            list(render_overall_dynamics_frames(
                self.movie, _indices(FRAMES - 1), self.transform
            ))
        shifted = _age(offset=OFFSET + 1)
        with self.assertRaises(RenderingError):
            self._render(membrane_mask=self.mask, age_result=shifted)

    def test_the_contrast_is_the_shared_whole_movie_rule(self):
        rng = np.random.default_rng(7)
        for movie in (
            rng.integers(0, 256, size=(4, 9, 7), dtype=np.uint8),
            rng.integers(0, 4096, size=(4, 9, 7), dtype=np.uint16),
        ):
            with self.subTest(dtype=str(movie.dtype)):
                transform = contrast_transform(movie)
                self.assertEqual(membrane_contrast_limits(movie), (transform.low, transform.high))

    def test_the_render_record_names_only_the_layers_drawn(self):
        transform = ContrastTransform(1.0, 200.0)
        full = overall_dynamics_render_record(
            transform, with_track=True, with_bud=True, with_age=True, contrast_frame_count=360
        )
        self.assertEqual(full["profile"], OVERALL_DYNAMICS_PROFILE)
        self.assertTrue(full["equals_render_s10_frames"])
        self.assertEqual(full["contrast"]["frame_count"], 360)
        self.assertEqual(full["bud_outline"]["alpha_by_display_offset"], list(BUD_DISPLAY_SCHEDULE))
        self.assertEqual(full["base_marker"]["rgb"], [230, 159, 0])
        self.assertEqual(full["age"]["max_alpha"], 0.32)
        self.assertEqual(len(full["layer_order"]), 5)
        grey = overall_dynamics_render_record(
            transform, with_track=False, with_bud=False, with_age=False, contrast_frame_count=10
        )
        self.assertFalse(grey["equals_render_s10_frames"])
        self.assertEqual(grey["layer_order"], ["grey membrane"])
        for key in ("age", "base_marker", "tip_label", "bud_outline"):
            self.assertNotIn(key, grey)


if __name__ == "__main__":
    unittest.main()
