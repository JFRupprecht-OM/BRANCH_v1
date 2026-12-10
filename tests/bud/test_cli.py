import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from branch.bud.annotations import annotation_set_from_binary_mask, write_annotations
from branch.bud.checkpoints import save_bud_checkpoint
from branch.bud.cli import main
from branch.bud.models import build_model
from bud.fixtures import metadata, synthetic_frames, tiny_config


class CliTests(unittest.TestCase):
    def test_help_exits_successfully(self):
        with self.assertRaises(SystemExit) as caught:
            main(["--help"])
        self.assertEqual(caught.exception.code, 0)

    def test_infer_writes_all_contract_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_path = root / "movie.tif"
            tifffile.imwrite(str(input_path), synthetic_frames(), metadata={"axes": "TYX"})
            config = tiny_config()
            checkpoint = save_bud_checkpoint(build_model(config.model), root / "model.pth", config)
            output = root / "output"
            code = main([
                "infer", str(input_path), "--axes", "TYX", "--sequence-id", "cli-sequence",
                "--checkpoint", str(checkpoint), "--output-dir", str(output),
            ])
            self.assertEqual(code, 0)
            for name in ("probability.tif", "event_labels.tif", "events.json", "run_manifest.json"):
                self.assertTrue((output / name).is_file())

    def test_evaluate_supplied_probability_without_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            mask = synthetic_frames()[1] > 0
            annotation_root = write_annotations(root / "annotations", annotation_set_from_binary_mask(mask, metadata()))
            probability_path = root / "probability.tif"
            tifffile.imwrite(str(probability_path), mask[None].astype(np.float32), metadata={"axes": "TYX"})
            output = root / "metrics.json"
            code = main([
                "evaluate", "--annotations", str(annotation_root),
                "--probability", str(probability_path), "--axes", "TYX",
                "--threshold", "0.5", "--output", str(output),
            ])
            self.assertEqual(code, 0)
            metrics = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(metrics["metrics"]["event"]["f1"], 1.0)

    def test_missing_checkpoint_is_actionable_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "movie.tif"
            tifffile.imwrite(str(path), synthetic_frames(), metadata={"axes": "TYX"})
            with self.assertRaises(SystemExit) as caught:
                main(["infer", str(path), "--axes", "TYX", "--checkpoint", str(Path(temporary) / "missing.pth")])
            self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
