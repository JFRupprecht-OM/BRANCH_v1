import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import tifffile

from branch.bud.legacy import evaluate_legacy_dataset, legacy_component_metrics
from branch.shared.paths import DataPathError, resolve_dataset


class LegacyProfileTests(unittest.TestCase):
    def test_strict_minimum_area_and_greedy_overlap_match_reference(self):
        ground = np.zeros((8, 20), dtype=bool)
        ground[2:4, 2:4] = True
        prediction = np.zeros_like(ground, dtype=np.float32)
        prediction[1:5, 1:5] = 0.9
        prediction[7, 10:20] = 0.9
        result = legacy_component_metrics(ground, prediction, threshold=0.5, min_size=11)
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fp"], 0)
        self.assertEqual(result["fn"], 0)

    def test_legacy_evaluation_reads_predictions_only_from_external_output_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            dataset = base / "read-only-validation"
            movie = dataset / "movie-a"
            external = base / "outputs" / "movie-a"
            movie.mkdir(parents=True)
            external.mkdir(parents=True)
            ground = np.zeros((20, 20), dtype=np.uint8)
            ground[4:8, 4:8] = 1
            probability = np.zeros((6, 20, 20), dtype=np.float32)
            probability[5, 4:8, 4:8] = 0.9
            tifffile.imwrite(str(movie / "mask_middle_frame.tif"), ground)
            tifffile.imwrite(str(external / "probability.tif"), probability)
            before = sorted(path.relative_to(dataset).as_posix() for path in dataset.rglob("*"))
            result = evaluate_legacy_dataset(
                dataset,
                prediction_relative_path="probability.tif",
                skeleton_relative_path=None,
                prediction_root=base / "outputs",
                threshold=0.5,
                min_size=0,
            )
            after = sorted(path.relative_to(dataset).as_posix() for path in dataset.rglob("*"))
            self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 0, 0))
            self.assertEqual(before, after)
            self.assertTrue(result["per_movie"][0]["prediction"].startswith(str(base / "outputs")))
            with self.assertRaises(ValueError):
                evaluate_legacy_dataset(dataset, prediction_root=dataset)

    @unittest.skipUnless(os.environ.get("BRANCH_BUD_RUN_LEGACY_INTEGRATION") == "1", "set BRANCH_BUD_RUN_LEGACY_INTEGRATION=1 for the 7 GB oracle")
    def test_packaged_historical_oracle(self):
        try:
            root = resolve_dataset("new_branch_validation")
        except DataPathError as exc:
            self.skipTest(str(exc))
        result = evaluate_legacy_dataset(root)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (242, 51, 64))
        self.assertAlmostEqual(result["f1"], 0.8080133556, places=8)


if __name__ == "__main__":
    unittest.main()
