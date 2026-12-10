import unittest

import numpy as np

from branch.age.contracts import AgeField, AgeResult, AgeSequenceMetadata


class ContractTests(unittest.TestCase):
    def _field(self, indices, kind="forward_age"):
        shape = (len(indices), 2, 3)
        return AgeField(
            np.zeros(shape, np.float32),
            np.ones(shape, bool),
            np.ones(shape, np.float32),
            np.zeros(shape, bool),
            indices,
            kind,
            np.zeros(shape, np.float32) if kind == "forward_age" else None,
        )

    def test_forward_reverse_stability_domains(self):
        metadata = AgeSequenceMetadata("x", range(127), registration_state="registered")
        forward = self._field(range(63, 127))
        reverse = self._field(range(64), "reverse_survival")
        stability = self._field([63], "stability")
        result = AgeResult(forward, metadata, reverse, stability)
        self.assertEqual(result.age_frames.shape[0], 64)
        self.assertEqual(result.stability.source_frame_indices.tolist(), [63])

    def test_invalid_values_must_be_zero(self):
        with self.assertRaisesRegex(ValueError, "outside validity"):
            AgeField(
                np.ones((1, 2, 2), np.float32),
                np.zeros((1, 2, 2), bool),
                np.zeros((1, 2, 2), np.float32),
                np.zeros((1, 2, 2), bool),
                [63],
            )

    def test_metadata_rejects_missing_frames(self):
        with self.assertRaisesRegex(ValueError, "contiguous"):
            AgeSequenceMetadata("x", list(range(63)) + [65])


if __name__ == "__main__":
    unittest.main()
