import json
import unittest

import numpy as np
from skimage import morphology

from branch.seg.metrics import probability_dice, topology_metrics
from branch.seg.retraining import discover_benchmark_cases
from branch.shared.paths import DataPathError, resolve_dataset
from branch.shared.tiff import read_tiff


class MetricTests(unittest.TestCase):
    def test_probability_dice_hand_computed(self):
        prediction = np.array([[1, 1], [0, 0]], dtype=float)
        target = np.array([[1, 0], [1, 0]], dtype=float)
        self.assertAlmostEqual(probability_dice(prediction, target), 0.5)

    def test_topology_metrics_hand_computed_rejection_and_disconnection(self):
        ground = np.zeros((5, 7), dtype=bool)
        ground[2, 1:6] = True
        prediction = np.zeros_like(ground)
        prediction[2, 1] = prediction[2, 5] = True
        probes = [[2, 1], [2, 3], [2, 5]]
        result = topology_metrics({'case': ground}, {'case': prediction}, {'case': probes}, rejection_distance=0)
        self.assertEqual(result.rejected_count, 1)
        self.assertEqual(result.disconnected_count, 1)
        self.assertEqual(result.disconnected_total_count, 3)
        self.assertAlmostEqual(result.p_r, 1 / 3)
        self.assertAlmostEqual(result.prop_disconnected, 1 / 2)
        self.assertAlmostEqual(result.p_ad, 1.0)

    def test_packaged_seg_topology_metrics_exactly_match_artifact(self):
        try:
            root = resolve_dataset('skeleton_loop')
        except DataPathError as exc:
            self.skipTest(str(exc))
        with (root / 'topology_metrics' / 'probe_points.json').open('r', encoding='utf-8') as stream:
            probes = json.load(stream)
        with (root / 'topology_metrics' / 'metrics.json').open('r', encoding='utf-8') as stream:
            expected = json.load(stream)['unet_prediction']
        ground = {name: read_tiff(root / 'mask' / name) > 0 for name in probes}
        predictions = {
            name: morphology.skeletonize(read_tiff(root / 'unet_prediction' / name) > 0.3)
            for name in probes
        }
        result = topology_metrics(ground, predictions, probes)
        self.assertEqual(result.probe_count, 19000)
        self.assertEqual(result.rejected_count, 65)
        self.assertEqual(result.disconnected_count, 694551)
        self.assertEqual(result.disconnected_total_count, 752852)
        self.assertAlmostEqual(result.prop_rejected, expected['prop_rejected'], places=15)
        self.assertAlmostEqual(result.prop_disconnected, expected['prop_disconnected'], places=15)
        self.assertAlmostEqual(result.prop_disconnected_total, expected['prop_disconnected_total'], places=15)

    def test_checkpoint_benchmark_discovers_only_fixed_cases_and_reports_unmatched_image(self):
        try:
            root = resolve_dataset('skeleton_loop')
        except DataPathError as exc:
            self.skipTest(str(exc))
        discovery = discover_benchmark_cases(root)
        self.assertEqual(len(discovery['case_names']), 19)
        self.assertEqual(
            discovery['unmatched_images'],
            ['MAX_24-03-06--ppkIII_ddaC_e1_A4_1m_10h_t1-146.tif'],
        )


if __name__ == '__main__':
    unittest.main()
