import unittest
from types import SimpleNamespace

import numpy as np

from branch.age.visualization import (
    compose_age_membrane_rgb,
    membrane_contrast_limits,
    membrane_grey_u8,
    viridis_age_rgb,
)
from tools.supplementary_movies.render import (
    BRANCH_ALPHA,
    BUD_COLOR,
    branch_track_colour,
    turbo_rgb,
    BASE_COLOR,
    TIP_COLOR,
    render_track_branch_frames,
    _age_color,
    _blend,
    _blend_track_marker,
    _diamond_ring_mask,
    _disk_mask,
    _square_mask,
    render_track_frames,
    ContrastTransform,
    RenderingError,
    ScientificProvenanceError,
    blend_age,
    bud_display_alpha,
    contrast_transform,
    display_membrane,
    membrane_rgb,
    parent_age_records,
    render_age_frames,
    render_s10_frames,
    require_s9_cohort_curve,
)


class _EmptyTracks:
    @staticmethod
    def track_table(kind):
        return np.zeros((0, 4), dtype=np.float64)


class _CountingTracks:
    def __init__(self):
        self.calls = {"basis": 0, "tip": 0}
        self.tables = {
            "basis": np.array(((1, 0, 1, 1), (1, 1, 2, 2)), dtype=np.float64),
            "tip": np.array(((2, 0, 4, 5), (2, 2, 5, 6)), dtype=np.float64),
        }

    def track_table(self, kind):
        self.calls[kind] += 1
        return self.tables[kind]


def _age_result(source_indices, values, valid=None, confidence=None, frame_count=None):
    values = np.asarray(values, dtype=np.float32)
    if valid is None:
        valid = np.ones_like(values, dtype=bool)
    if confidence is None:
        confidence = np.ones_like(values, dtype=np.float32)
    if frame_count is None:
        frame_count = int(max(source_indices)) + 1
    return SimpleNamespace(
        age_frames=values,
        validity_mask=np.asarray(valid, dtype=bool),
        confidence_map=np.asarray(confidence, dtype=np.float32),
        source_frame_indices=np.asarray(source_indices, dtype=np.int64),
        metadata=SimpleNamespace(
            frame_count=frame_count,
            frame_indices=np.arange(frame_count, dtype=np.int64),
        ),
    )


def _bud_event(
    event_id="event-1",
    previous_frame=0,
    onset_frame=1,
    parent=None,
):
    return SimpleNamespace(
        event_id=event_id,
        onset_frame=onset_frame,
        previous_frame=previous_frame,
        extent_plane=0,
        extent_label=1,
        centroid_rc=(4.0, 4.0),
        parent=parent,
    )


class SupplementaryMovieRenderTests(unittest.TestCase):
    def test_local_track_markers_match_full_frame_reference(self):
        rgb = np.arange(7 * 9 * 3, dtype=np.uint8).reshape(7, 9, 3)
        for kind, color, marker in (
            ("basis", BASE_COLOR, _square_mask),
            ("tip", TIP_COLOR, _disk_mask),
        ):
            for center in ((0, 0), (3, 4), (6, 8)):
                expected = rgb.copy()
                _blend(expected, marker(rgb.shape[:2], center, 2), color, 0.61)
                actual = rgb.copy()
                _blend_track_marker(actual, kind, center, color, 0.61)
                np.testing.assert_array_equal(actual, expected)

    def test_track_tables_are_grouped_once_per_rendered_stack(self):
        tracks = _CountingTracks()
        frames = np.zeros((3, 7, 9), dtype=np.uint8)
        semantic = np.zeros_like(frames)
        rendered = list(render_track_frames(
            frames,
            semantic,
            tracks,
            ContrastTransform(0.0, 255.0),
        ))
        self.assertEqual(len(rendered), 3)
        self.assertEqual(tracks.calls, {"basis": 1, "tip": 1})

    def test_contrast_is_fixed_once_for_the_movie(self):
        movie = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
        transform = contrast_transform(movie, (0.0, 100.0))
        self.assertEqual(transform, ContrastTransform(0.0, 23.0, 0.0, 100.0))
        first = display_membrane(movie[0], transform)
        second = display_membrane(movie[1], transform)
        self.assertLess(int(first.max()), int(second.max()))

    def test_age_overlay_is_transparent_and_respects_validity(self):
        membrane = np.full((3, 4, 3), 100, dtype=np.uint8)
        age = np.zeros((3, 4), dtype=np.float32)
        valid = np.zeros((3, 4), dtype=bool)
        valid[1, 2] = True
        confidence = np.ones((3, 4), dtype=np.float32)
        overlay = blend_age(
            membrane, age, valid, confidence, max_alpha=0.32
        )
        np.testing.assert_array_equal(overlay[0, 0], (100, 100, 100))
        self.assertEqual(int(overlay[1, 2, 0]), 68)
        self.assertEqual(int(overlay[1, 2, 2]), 150)

    def test_age_overlay_is_restricted_to_seg_membrane_mask(self):
        membrane = np.full((3, 3, 3), 100, dtype=np.uint8)
        seg = np.zeros((3, 3), dtype=bool)
        seg[1, 1] = True
        overlay = blend_age(
            membrane, np.zeros((3, 3)), np.ones((3, 3), dtype=bool),
            np.ones((3, 3)), display_mask=seg,
        )
        np.testing.assert_array_equal(overlay[0, 0], membrane[0, 0])
        self.assertFalse(np.array_equal(overlay[1, 1], membrane[1, 1]))

    def test_bud_highlight_has_three_full_frames_then_two_step_fade(self):
        schedule = (1.0, 1.0, 1.0, 0.67, 0.33)
        self.assertEqual(
            [bud_display_alpha(index, schedule) for index in range(7)],
            [1.0, 1.0, 1.0, 0.67, 0.33, 0.0, 0.0],
        )
        self.assertEqual(bud_display_alpha(-1, schedule), 0.0)

    def test_s10_renders_bases_and_tip_ids_without_tip_markers(self):
        tracks = _CountingTracks()
        frames = np.full((3, 9, 9), 80, dtype=np.uint8)
        seg = np.zeros_like(frames, dtype=bool)
        age = _age_result([0], np.zeros((1, 9, 9)), frame_count=3)
        bud = SimpleNamespace(events=[], event_labels=np.zeros((1, 9, 9)))
        rendered = next(render_s10_frames(
            frames, seg, tracks, bud, age, ContrastTransform(0.0, 255.0)
        ))
        ring = _diamond_ring_mask((9, 9), (1, 1))
        self.assertTrue(np.any(np.all(rendered[ring] == BASE_COLOR, axis=1)))
        self.assertFalse(np.any(np.all(rendered == TIP_COLOR, axis=2)))
        self.assertTrue(np.any(np.all(rendered == 255, axis=2)))
        np.testing.assert_array_equal(rendered[1, 1], (80, 80, 80))
        self.assertEqual(tracks.calls, {"basis": 1, "tip": 1})

    def test_s10_z_order_leaves_bud_detection_on_top(self):
        frames = np.full((1, 9, 9), 80, dtype=np.uint8)
        semantic = np.zeros_like(frames, dtype=np.uint8)
        age = _age_result(
            [0],
            np.full((1, 9, 9), 20, dtype=np.float32),
            frame_count=1,
        )
        labels = np.zeros((1, 9, 9), dtype=np.uint32)
        labels[0, 4, 4] = 1
        bud = SimpleNamespace(
            events=[_bud_event(previous_frame=-1, onset_frame=0)],
            event_labels=labels,
        )
        rendered = next(render_s10_frames(
            frames,
            semantic,
            _EmptyTracks(),
            bud,
            age,
            ContrastTransform(0.0, 255.0),
        ))
        np.testing.assert_array_equal(rendered[4, 4], BUD_COLOR.astype(np.uint8))
        self.assertTrue(np.any(rendered != frames[0, ..., None]))

    def test_parent_age_uses_recorded_prior_frame_attachment(self):
        age_values = np.zeros((2, 5, 5), dtype=np.float32)
        age_values[0, 2, 3] = 7.0
        valid = np.ones_like(age_values, dtype=bool)
        age = _age_result([63, 64], age_values, valid=valid, frame_count=65)
        available = _bud_event(
            previous_frame=63,
            onset_frame=64,
            parent={"attachment_rc": [2, 3], "parent_label": 11},
        )
        unavailable = _bud_event(
            event_id="event-2",
            previous_frame=62,
            onset_frame=63,
            parent={"attachment_rc": [2, 3], "parent_label": 12},
        )
        records = parent_age_records(
            SimpleNamespace(events=[available, unavailable]), age
        )
        self.assertEqual(records[0]["parent_status"], "available")
        self.assertEqual(records[0]["parent_label"], 11)
        self.assertEqual(records[0]["attachment_rc"], [2, 3])
        self.assertEqual(records[0]["parent_age_score"], 7.0)
        self.assertEqual(records[1]["parent_status"], "unavailable")
        self.assertIsNone(records[1]["parent_age_score"])

    def test_s9_requires_a_provenance_complete_cohort_record(self):
        with self.assertRaisesRegex(
            ScientificProvenanceError, "validated manuscript cohort curve"
        ):
            require_s9_cohort_curve(None)
        curve = {
            "schema_version": "branch.supplementary-movies.s9-cohort/v1",
            "age_bin_edges": [0, 8, 16],
            "class_i_rate": [0.4, 0.1],
            "class_iv_rate": [0.2, 0.2],
            "provenance": {"artifact": "validated-test-fixture"},
        }
        self.assertIs(require_s9_cohort_curve(curve), curve)


class SharedAgeCompositeRenderTests(unittest.TestCase):
    """S7, S8 and S10 draw AGE through branch.age.visualization (owner decisions D63 and D67)."""

    def test_membrane_contrast_and_grey_equal_the_movie_tool_rule(self):
        rng = np.random.default_rng(20261029)
        movies = {
            "uint8": rng.integers(0, 256, size=(4, 9, 7), dtype=np.uint8),
            "uint16": rng.integers(0, 4096, size=(4, 9, 7), dtype=np.uint16),
            "float32": rng.normal(100.0, 30.0, size=(4, 9, 7)).astype(np.float32),
            "constant": np.full((3, 5, 5), 17, dtype=np.uint8),
        }
        for name, movie in movies.items():
            with self.subTest(movie=name):
                transform = contrast_transform(movie, (1.0, 99.8))
                limits = membrane_contrast_limits(movie, (1.0, 99.8))
                self.assertEqual(limits, (transform.low, transform.high))
                for frame in movie:
                    grey = membrane_grey_u8(frame, limits)
                    reference = display_membrane(frame, transform)
                    self.assertEqual(grey.dtype, reference.dtype)
                    np.testing.assert_array_equal(grey, reference)

    def test_compose_with_the_former_ramp_equals_blend_age_with_the_s10_mask(self):
        rng = np.random.default_rng(63)
        for case in range(50):
            with self.subTest(case=case):
                shape = (int(rng.integers(3, 12)), int(rng.integers(3, 12)))
                frame = rng.integers(0, 256, size=shape, dtype=np.uint8)
                low = float(rng.integers(0, 60))
                high = low + float(rng.integers(1, 200))
                transform = ContrastTransform(low, high)
                age = rng.uniform(-5.0, 70.0, size=shape).astype(np.float32)
                age[rng.random(shape) < 0.1] = np.nan
                valid = rng.random(shape) < 0.7
                confidence = rng.random(shape).astype(np.float32)
                mask = rng.random(shape) < 0.5
                expected = blend_age(
                    membrane_rgb(frame, transform), age, valid, confidence,
                    max_alpha=0.32, display_mask=mask,
                )
                actual = compose_age_membrane_rgb(
                    frame, (low, high), age, valid, confidence, mask,
                    max_alpha=0.32, age_rgb=_age_color,
                )
                self.assertEqual(actual.dtype, expected.dtype)
                np.testing.assert_array_equal(actual, expected)

    def test_render_age_frames_draws_viridis_only_on_the_valid_membrane(self):
        frames = np.full((65, 4, 4), 100, dtype=np.uint8)
        age = _age_result([63, 64], np.full((2, 4, 4), 63.0, dtype=np.float32), frame_count=65)
        masks = np.zeros((2, 4, 4), dtype=bool)
        masks[:, 1, 1] = True
        rendered = list(render_age_frames(frames, age, ContrastTransform(0.0, 255.0), masks))
        self.assertEqual(len(rendered), 2)
        np.testing.assert_array_equal(rendered[0][0, 0], (100, 100, 100))
        np.testing.assert_array_equal(rendered[0][1, 1], (149, 142, 80))
        with self.assertRaises(RenderingError):
            list(render_age_frames(frames, age, ContrastTransform(0.0, 255.0), masks[:1]))

    def test_s10_age_layer_is_the_shared_viridis_composite(self):
        frames = np.full((65, 5, 5), 100, dtype=np.uint8)
        values = np.zeros((2, 5, 5), dtype=np.float32)
        age = _age_result([63, 64], values, frame_count=65)
        seg = np.zeros(frames.shape, dtype=bool)
        seg[:, 2, 2] = True
        bud = SimpleNamespace(events=[], event_labels=np.zeros((1, 5, 5), dtype=np.uint32))
        rendered = list(render_s10_frames(
            frames, seg, _EmptyTracks(), bud, age, ContrastTransform(0.0, 255.0)
        ))
        self.assertEqual(len(rendered), 2)
        for index, frame in enumerate(rendered):
            expected = compose_age_membrane_rgb(
                frames[63 + index], (0.0, 255.0), values[index], age.validity_mask[index],
                age.confidence_map[index], seg[63 + index],
            )
            np.testing.assert_array_equal(frame, expected)
        np.testing.assert_array_equal(rendered[0][2, 2], (90, 68, 95))
        np.testing.assert_array_equal(rendered[0][0, 0], (100, 100, 100))


class MembraneOpacityAndBranchColourTests(unittest.TestCase):
    """Owner decisions of 2026-10-31: membrane at 50 % in the movies, S3 in branch colours."""

    def test_default_membrane_opacity_is_the_unchanged_composite(self):
        rng = np.random.default_rng(31)
        frame = rng.integers(0, 256, size=(6, 7), dtype=np.uint8)
        age = rng.uniform(0.0, 63.0, size=(6, 7)).astype(np.float32)
        valid = rng.random((6, 7)) < 0.7
        confidence = rng.random((6, 7)).astype(np.float32)
        mask = rng.random((6, 7)) < 0.5
        args = (frame, (0.0, 255.0), age, valid, confidence, mask)
        np.testing.assert_array_equal(
            compose_age_membrane_rgb(*args), compose_age_membrane_rgb(*args, membrane_opacity=1.0)
        )

    def test_half_membrane_opacity_halves_the_grey_under_the_age_colour(self):
        frame = np.full((3, 3), 200, dtype=np.uint8)
        age = np.zeros((3, 3), dtype=np.float32)
        valid = np.ones((3, 3), dtype=bool)
        confidence = np.ones((3, 3), dtype=np.float32)
        mask = np.zeros((3, 3), dtype=bool)
        mask[1, 1] = True
        full = compose_age_membrane_rgb(frame, (0.0, 255.0), age, valid, confidence, mask)
        half = compose_age_membrane_rgb(
            frame, (0.0, 255.0), age, valid, confidence, mask, membrane_opacity=0.5
        )
        np.testing.assert_array_equal(half[0, 0], (100, 100, 100))
        np.testing.assert_array_equal(full[0, 0], (200, 200, 200))
        colour = np.asarray(viridis_age_rgb(np.zeros(1, dtype=np.float32)), dtype=np.float32)[0]
        expected = np.round(100.0 * (1 - 0.32) + colour * 0.32).astype(np.uint8)
        np.testing.assert_array_equal(half[1, 1], expected)
        with self.assertRaises(ValueError):
            compose_age_membrane_rgb(frame, (0.0, 255.0), age, valid, confidence, mask,
                                     membrane_opacity=0.0)

    def test_s10_and_s7_s8_pass_the_membrane_opacity_through(self):
        frames = np.full((65, 5, 5), 100, dtype=np.uint8)
        age = _age_result([63, 64], np.zeros((2, 5, 5), dtype=np.float32), frame_count=65)
        seg = np.zeros(frames.shape, dtype=bool)
        bud = SimpleNamespace(events=[], event_labels=np.zeros((1, 5, 5), dtype=np.uint32))
        s10 = next(render_s10_frames(
            frames, seg, _EmptyTracks(), bud, age, ContrastTransform(0.0, 255.0),
            membrane_opacity=0.5,
        ))
        np.testing.assert_array_equal(s10[0, 0], (50, 50, 50))
        s7 = next(render_age_frames(
            frames, age, ContrastTransform(0.0, 255.0), np.zeros((2, 5, 5), dtype=bool),
            membrane_opacity=0.5,
        ))
        np.testing.assert_array_equal(s7[0, 0], (50, 50, 50))

    def test_s3_branch_colours_bases_and_tip_ids(self):
        frames = np.full((2, 30, 30), 120, dtype=np.uint8)
        labels = np.zeros(frames.shape, dtype=np.uint16)
        labels[:, 20, 5:15] = 1          # branch_index 0, tip track 7
        labels[:, 25, 5:15] = 2          # branch_index 1, tip track 8
        tracks = SimpleNamespace(
            branches=[
                SimpleNamespace(branch_index=0, tip_track_id=7, frames=[0, 1]),
                SimpleNamespace(branch_index=1, tip_track_id=8, frames=[0, 1]),
            ],
            # Tip 9 has no tracked branch: its number must not be written.
            track_table=lambda kind: {
                "basis": np.array(((1, 0, 20, 5),), dtype=np.float64),
                "tip": np.array(((7, 0, 20, 14), (9, 1, 5, 5)), dtype=np.float64),
            }[kind],
        )
        rendered = list(render_track_branch_frames(
            frames, labels, tracks, ContrastTransform(0.0, 255.0), membrane_opacity=0.5
        ))
        self.assertEqual(len(rendered), 2)
        first = rendered[0]
        np.testing.assert_array_equal(first[2, 2], (60, 60, 60))
        for row, track in ((25, 8), (26, 8), (20, 7)):
            colour = branch_track_colour(track)
            expected = np.round(60.0 * (1 - BRANCH_ALPHA) + colour * BRANCH_ALPHA).astype(np.uint8)
            np.testing.assert_array_equal(first[row, 10], expected)
        # Neighbouring ids land far apart on the colormap.
        self.assertGreater(np.abs(branch_track_colour(7) - branch_track_colour(8)).max(), 60)
        ring = _diamond_ring_mask((30, 30), (20, 5))
        self.assertTrue(np.all(np.all(first[ring] == BASE_COLOR, axis=1)))
        self.assertTrue(np.any(np.all(first == 255, axis=2)))       # tip id glyph
        self.assertFalse(np.any(np.all(rendered[1] == 255, axis=2)))  # no tip in frame 1
        self.assertFalse(np.any(np.all(first == TIP_COLOR, axis=2)))
        with self.assertRaises(RenderingError):
            next(render_track_branch_frames(frames, labels[:1], tracks, ContrastTransform(0.0, 255.0)))

    def test_branch_colours_use_the_napari_turbo_colormap(self):
        position = np.linspace(0.0, 1.0, 37)
        ours = turbo_rgb(position)
        try:
            from napari.utils.colormaps.colormap_utils import AVAILABLE_COLORMAPS
        except ImportError:
            self.skipTest("napari is not installed")
        theirs = np.round(AVAILABLE_COLORMAPS["turbo"].map(position)[:, :3] * 255.0)
        np.testing.assert_array_equal(ours, theirs.astype(np.float32))


class MovedRendererIdentityTests(unittest.TestCase):
    """The S10 compositor lives in branch.presentation since 2026-10-30.

    The movie tool re-exports the very same objects, so every S10 render and the
    napari BRANCH.TOT dock run one code path; the tests above therefore keep
    pinning the moved code.
    """

    def test_every_moved_name_is_the_same_object(self):
        import branch.presentation.overall_dynamics as moved
        import tools.supplementary_movies.render as tool

        for name in (
            "BASE_COLOR", "BUD_COLOR", "ContrastTransform", "RenderingError", "_DIGITS",
            "_blend", "_clip_point", "_component_ring", "_diamond_ring_mask", "_digit_mask",
            "_draw_number", "_trajectory_rows", "blend_bud_events", "bud_display_alpha",
            "contrast_transform", "render_s10_frames",
        ):
            with self.subTest(name=name):
                self.assertIs(getattr(tool, name), getattr(moved, name))

    def test_the_tool_keeps_its_own_helpers_on_the_moved_base_classes(self):
        self.assertTrue(issubclass(ScientificProvenanceError, RenderingError))
        import tools.supplementary_movies.workflow as workflow

        self.assertIs(workflow.render_s10_frames, render_s10_frames)
        self.assertIs(workflow.contrast_transform, contrast_transform)


if __name__ == "__main__":
    unittest.main()
