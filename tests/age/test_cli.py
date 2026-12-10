import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from branch.age.cli import build_parser, main
from branch.age.io import load_age_result
from tests.age.fixtures import write_checkpoint, write_tiny_dataset


class CLITests(unittest.TestCase):
    def test_parser_exposes_independent_workflows(self):
        help_text = build_parser().format_help()
        for command in ("preflight", "infer", "evaluate", "baseline", "train", "campaign"):
            self.assertIn(command, help_text)

    def test_explicit_preflight_path_is_not_rebased_to_catalog(self):
        with tempfile.TemporaryDirectory() as directory:
            root = write_tiny_dataset(Path(directory) / "dataset")
            output = Path(directory) / "manifest.json"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main(["preflight", str(root), "--output", str(output)])
            self.assertEqual(code, 0)
            self.assertTrue(output.is_file())
            payload = json.loads(stdout.getvalue())
            self.assertEqual(Path(payload["manifest"]), output.resolve())

    def test_generated_checkpoint_one_window_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie = root / "movie.tif"
            checkpoint = write_checkpoint(root / "model.pth")
            output = root / "result"
            tifffile.imwrite(
                str(movie), np.zeros((64, 8, 8), dtype=np.uint8), metadata={"axes": "QYX"}
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main(
                    [
                        "infer",
                        str(movie),
                        "--checkpoint",
                        str(checkpoint),
                        "--allow-provisional",
                        "--axes",
                        "TYX",
                        "--output",
                        str(output),
                    ]
                )
            self.assertEqual(code, 0)
            payload = json.loads(stdout.getvalue())
            self.assertTrue(payload["provisional"])
            self.assertFalse(payload["promoted"])
            self.assertEqual(payload["result_array_storage"], "disk_memmap")
            self.assertGreater(payload["allocated_working_disk_bytes"], 0)
            result = load_age_result(output)
            self.assertEqual(result.age_frames.shape, (1, 8, 8))
            self.assertEqual(
                result.run_manifest["runtime"]["result_array_storage"],
                "disk_memmap",
            )
            self.assertEqual(list(root.glob(".*.age-arrays-*")), [])

    def test_default_inference_output_is_not_precreated(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie = root / "movie.tif"
            checkpoint = write_checkpoint(root / "model.pth")
            output_root = root / "outputs"
            tifffile.imwrite(
                str(movie),
                np.zeros((64, 8, 8), dtype=np.uint8),
                metadata={"axes": "QYX"},
                photometric="minisblack",
            )
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(
                    main(
                        [
                            "infer",
                            str(movie),
                            "--checkpoint",
                            str(checkpoint),
                            "--allow-provisional",
                            "--axes",
                            "TYX",
                            "--output-root",
                            str(output_root),
                        ]
                    ),
                    0,
                )
            output = Path(json.loads(stdout.getvalue())["output"])
            self.assertTrue((output / "run_manifest.json").is_file())
            self.assertEqual(output.parent.name, "inference")

    def test_qyx_inference_without_axis_assertion_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            movie = root / "movie.tif"
            checkpoint = write_checkpoint(root / "model.pth")
            tifffile.imwrite(
                str(movie), np.zeros((64, 8, 8), dtype=np.uint8), metadata={"axes": "QYX"}
            )
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(SystemExit, "2"):
                    main(
                        [
                            "infer",
                            str(movie),
                            "--checkpoint",
                            str(checkpoint),
                            "--allow-provisional",
                            "--output",
                            str(root / "result"),
                        ]
                    )

    def test_baseline_cli_exports_left_censoring(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            masks = np.ones((3, 2, 2), dtype=np.uint8)
            source = root / "masks.tif"
            output = root / "baseline"
            tifffile.imwrite(
                str(source), masks, metadata={"axes": "TYX"}, photometric="minisblack"
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["baseline", str(source), str(output)]), 0)
            left = tifffile.imread(str(output / "left_censored_mask.tif"))
            self.assertTrue(np.asarray(left, dtype=bool).all())
            self.assertTrue((output / "run_manifest.json").is_file())

    def test_campaign_requires_explicit_seven_hour_consent(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(SystemExit, "2"):
                main(["campaign", "missing"])


if __name__ == "__main__":
    unittest.main()
