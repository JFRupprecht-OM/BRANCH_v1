"""Label validation, profile adaptation, and the SEG boundary adapter."""

import unittest

import numpy as np

from branch.track.contracts import LabelProfile
from branch.track.labels import (
    BACKGROUND,
    CONTACT,
    LabelError,
    ROOT,
    SKELETON,
    adapt_frame,
    describe,
    semantic_skeleton,
    validate_labels,
)

from tests.track.fixtures import build


class ValidateLabelsTests(unittest.TestCase):
    def test_a_valid_stack_passes_through(self) -> None:
        stack = build("soma_marked_y")
        self.assertIs(validate_labels(stack), stack)

    def test_a_two_dimensional_stack_is_rejected_by_default(self) -> None:
        with self.assertRaisesRegex(LabelError, "3-D"):
            validate_labels(np.zeros((8, 8), dtype=np.uint8))

    def test_a_float_stack_is_rejected_and_the_message_says_why(self) -> None:
        """A probability map is a common wrong input; say so rather than casting."""
        with self.assertRaisesRegex(LabelError, "probability map"):
            validate_labels(np.zeros((2, 4, 4), dtype=np.float32))

    def test_labels_outside_the_alphabet_are_named(self) -> None:
        stack = np.zeros((2, 4, 4), dtype=np.uint8)
        stack[0, 0, 0] = 7
        with self.assertRaisesRegex(LabelError, r"\[7\]"):
            validate_labels(stack)


class AdaptFrameTests(unittest.TestCase):
    def test_soma_profile_promotes_the_rim_and_erases_the_soma(self) -> None:
        """Reproduces script_tracking.py:146-151, the packaged-artifact path."""
        frame = build("soma_marked_y")[0]
        self.assertIn(CONTACT, np.unique(frame))
        adapted = adapt_frame(frame, LabelProfile.SOMA_MARKED)
        self.assertNotIn(CONTACT, np.unique(adapted))
        self.assertIn(ROOT, np.unique(adapted))

    def test_adapting_does_not_mutate_the_caller_array(self) -> None:
        """The legacy to_graph mutates in place; this must not."""
        frame = build("soma_marked_y")[0]
        before = frame.copy()
        adapt_frame(frame, LabelProfile.SOMA_MARKED)
        np.testing.assert_array_equal(frame, before)

    def test_other_profiles_pass_the_frame_through(self) -> None:
        frame = build("contact_closed_loop")[0]
        np.testing.assert_array_equal(adapt_frame(frame, LabelProfile.CONTACT_MARKED), frame)
        np.testing.assert_array_equal(adapt_frame(frame, LabelProfile.BINARY), frame)

    def test_a_soma_profile_without_a_soma_is_a_no_op(self) -> None:
        frame = build("binary_y")[0]
        np.testing.assert_array_equal(adapt_frame(frame, LabelProfile.SOMA_MARKED), frame)

    def test_a_stack_is_rejected_where_a_frame_is_expected(self) -> None:
        with self.assertRaisesRegex(LabelError, "one frame"):
            adapt_frame(build("binary_y"), LabelProfile.BINARY)


class SemanticSkeletonTests(unittest.TestCase):
    """The SEG boundary: binary skeleton plus masks -> DendroTreeLabelArray."""

    def setUp(self) -> None:
        self.skeleton = np.zeros((2, 12, 12), dtype=bool)
        self.skeleton[:, 6, 2:10] = True

    def test_a_bare_binary_skeleton_becomes_all_ones(self) -> None:
        labels = semantic_skeleton(self.skeleton)
        self.assertEqual(set(np.unique(labels)), {BACKGROUND, SKELETON})

    def test_a_float_soma_without_a_threshold_is_refused(self) -> None:
        """skeleton/soma.tif in the packaged corpus is float32 probability.

        Guessing a cutoff would silently change the graph, so refuse instead.
        """
        soma = np.zeros((2, 12, 12), dtype=np.float32)
        soma[:, 6, 2:4] = 0.9
        with self.assertRaisesRegex(LabelError, "soma_threshold"):
            semantic_skeleton(self.skeleton, soma=soma)

    def test_a_float_soma_with_a_threshold_is_accepted(self) -> None:
        soma = np.zeros((2, 12, 12), dtype=np.float32)
        soma[:, 6, 2:4] = 0.9
        labels = semantic_skeleton(self.skeleton, soma=soma, soma_threshold=0.5)
        self.assertEqual(labels[0, 6, 2], CONTACT)
        self.assertEqual(labels[0, 6, 5], SKELETON)

    def test_a_threshold_without_a_float_mask_is_refused(self) -> None:
        soma = np.zeros((2, 12, 12), dtype=bool)
        with self.assertRaisesRegex(LabelError, "not floating point"):
            semantic_skeleton(self.skeleton, soma=soma, soma_threshold=0.5)

    def test_root_takes_precedence_over_contact_where_they_overlap(self) -> None:
        """BRANCH_REFACTOR_PLAN.md:120."""
        overlap = np.zeros((2, 12, 12), dtype=bool)
        overlap[:, 6, 2:4] = True
        labels = semantic_skeleton(self.skeleton, contact=overlap, root=overlap)
        self.assertEqual(labels[0, 6, 2], ROOT)

    def test_a_single_frame_mask_broadcasts_over_time(self) -> None:
        soma = np.zeros((12, 12), dtype=bool)
        soma[6, 2:4] = True
        labels = semantic_skeleton(self.skeleton, soma=soma)
        self.assertEqual(labels[0, 6, 2], CONTACT)
        self.assertEqual(labels[1, 6, 2], CONTACT)

    def test_a_mismatched_mask_shape_is_named(self) -> None:
        with self.assertRaisesRegex(LabelError, "does not match"):
            semantic_skeleton(self.skeleton, soma=np.zeros((3, 5), dtype=bool))

    def test_masks_never_paint_over_background(self) -> None:
        """A soma pixel off the skeleton must not create a floating label."""
        soma = np.ones((2, 12, 12), dtype=bool)
        labels = semantic_skeleton(self.skeleton, soma=soma)
        self.assertEqual(labels[0, 0, 0], BACKGROUND)

    def test_the_output_validates_as_a_label_array(self) -> None:
        soma = np.zeros((12, 12), dtype=bool)
        soma[6, 2:4] = True
        validate_labels(semantic_skeleton(self.skeleton, soma=soma))


class DescribeTests(unittest.TestCase):
    def test_describe_reports_the_builder_flags_and_semantics(self) -> None:
        report = describe(build("soma_marked_y"), LabelProfile.SOMA_MARKED)
        self.assertEqual(report["has_contact"], False)
        self.assertEqual(report["has_root"], True)
        self.assertEqual(report["contact_semantics"], "soma")
        self.assertGreater(report["label_counts"]["2"], 0)

    def test_binary_profile_reports_no_contact_semantics(self) -> None:
        report = describe(build("binary_y"), LabelProfile.BINARY)
        self.assertEqual(report["contact_semantics"], "none")
        self.assertEqual((report["has_contact"], report["has_root"]), (False, False))


if __name__ == "__main__":
    unittest.main()
