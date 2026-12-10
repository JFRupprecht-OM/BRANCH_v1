from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from branch.model_release import _module_gate, run_release_validation
from branch.models.errors import ReleaseValidationError
from branch.models.release import (
    compare_float32,
    create_release_run,
    load_conversion_run,
    load_fixture_set,
    load_release_authorization,
    resolve_fixture_cases,
    sha256_file,
    validate_conversion_authorization_for_release,
)
from models.release_fixtures import (
    AUTHORIZATION_ID,
    SEG_ID,
    write_conversion_authorization,
    write_conversion_run,
    write_fixture_set,
    write_json,
    write_release_authorization,
)


ROOT = Path(__file__).resolve().parents[2]
TEMP_ROOT = ROOT / "data" / "tmp"


class ReleaseRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        TEMP_ROOT.mkdir(parents=True, exist_ok=True)

    def test_completed_conversion_fixture_rights_and_hashes_are_reverified(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as directory:
            base = Path(directory)
            conversion = write_conversion_run(base / "conversion")
            fixture_path, dataset, reference, fixture_value = write_fixture_set(base, conversion)
            fixtures = load_fixture_set(fixture_path, conversion)
            release_path = write_release_authorization(base, conversion, fixture_value)
            release = load_release_authorization(release_path, conversion, fixtures)
            conversion_auth = write_conversion_authorization(base)
            verified_auth = validate_conversion_authorization_for_release(
                conversion_auth,
                conversion,
            )
            cases = resolve_fixture_cases(
                fixtures,
                dataset_root=dataset,
                reference_root=reference,
            )
            self.assertEqual(len(cases), 34)
            self.assertEqual(release.record["authorization_id"], fixtures.release_authorization_id)
            self.assertEqual(verified_auth["authorization_id"], AUTHORIZATION_ID)
            cases[0].files["input"].write_bytes(b"tampered")
            with self.assertRaisesRegex(ReleaseValidationError, "size mismatch|SHA-256 mismatch"):
                resolve_fixture_cases(
                    fixtures,
                    dataset_root=dataset,
                    reference_root=reference,
                )

    def test_conversion_rejects_wrong_fixed_load_policy(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as directory:
            root = Path(directory) / "conversion"
            write_conversion_run(root)
            worker_path = root / "worker" / "worker_completed.json"
            worker = json.loads(worker_path.read_text(encoding="utf-8"))
            worker["trusted_checkpoint_load_policy"] = "weights_only_state_dict_bundle_cpu"
            write_json(worker_path, worker)
            completed_path = root / "completed.json"
            completed = json.loads(completed_path.read_text(encoding="utf-8"))
            completed["worker_completion_sha256"] = sha256_file(worker_path)
            write_json(completed_path, completed)
            with self.assertRaisesRegex(ReleaseValidationError, "load policy"):
                load_conversion_run(root, artifact_id=SEG_ID)

    def test_fixture_tolerance_is_closed(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as directory:
            base = Path(directory)
            conversion = write_conversion_run(base / "conversion")
            _, _, _, value = write_fixture_set(base, conversion)
            value["tolerance"]["rtol"] = 1.1e-5
            path = write_json(base / "wrong_tolerance.json", value)
            with self.assertRaisesRegex(ReleaseValidationError, "rtol must be exactly"):
                load_fixture_set(path, conversion)

    def test_float32_comparison_and_no_resume_output(self) -> None:
        actual = np.array([[1.0, 2.0]], dtype=np.float32)
        reference = actual.copy()
        result = compare_float32(actual, reference, rtol=1e-5, atol=1e-6, label="test")
        self.assertTrue(result["passed"])
        with self.assertRaisesRegex(ReleaseValidationError, "requires float32"):
            compare_float32(
                actual.astype(np.float64),
                reference,
                rtol=1e-5,
                atol=1e-6,
                label="test",
            )
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as directory:
            base = Path(directory)
            dataset = base / "dataset"
            reference_root = base / "reference"
            dataset.mkdir()
            reference_root.mkdir()
            output = base / "output"
            create_release_run(
                output,
                "release-run-v1",
                dataset_root=dataset,
                reference_root=reference_root,
            )
            with self.assertRaisesRegex(ReleaseValidationError, "never resumed"):
                create_release_run(
                    output,
                    "release-run-v1",
                    dataset_root=dataset,
                    reference_root=reference_root,
                )

    def test_soma_uses_the_dedicated_promotion_record_not_the_generic_gate(self) -> None:
        with self.assertRaisesRegex(ReleaseValidationError, "dedicated hash-pinned"):
            _module_gate(
                "mep_20260727_seg_soma_2025_resnet50_v1",
                conversion=None,
                fixtures=None,
                cases=(),
                dataset_root=Path("unused"),
                predictions=Path("unused"),
                device="cpu",
                allow_provisional=False,
            )

    def test_release_transaction_completes_last_and_retains_failure(self) -> None:
        with tempfile.TemporaryDirectory(dir=TEMP_ROOT) as directory:
            base = Path(directory)
            conversion_root = base / "conversion"
            conversion = write_conversion_run(conversion_root)
            fixture_path, dataset, reference, fixture_value = write_fixture_set(base, conversion)
            release_path = write_release_authorization(base, conversion, fixture_value)
            conversion_auth = write_conversion_authorization(base)
            output = base / "release-runs"
            module_report = {"profile": "synthetic", "case_count": 34, "skipped": 0}
            with patch("branch.model_release._module_gate", return_value=module_report):
                result = run_release_validation(
                    artifact_id=SEG_ID,
                    conversion_run=conversion_root,
                    fixture_manifest=fixture_path,
                    release_authorization=release_path,
                    conversion_authorization=conversion_auth,
                    dataset_root=dataset,
                    reference_root=reference,
                    output_root=output,
                    run_id="release-success-v1",
                )
            success = output / "release-success-v1"
            self.assertEqual(result["state"], "release_validated")
            self.assertTrue((success / "started.json").is_file())
            self.assertTrue((success / "release_report.json").is_file())
            self.assertTrue((success / "completed.json").is_file())
            self.assertFalse(result["registered"])
            with patch(
                "branch.model_release._module_gate",
                side_effect=ReleaseValidationError("synthetic owning gate failed"),
            ):
                with self.assertRaisesRegex(ReleaseValidationError, "synthetic owning gate failed"):
                    run_release_validation(
                        artifact_id=SEG_ID,
                        conversion_run=conversion_root,
                        fixture_manifest=fixture_path,
                        release_authorization=release_path,
                        conversion_authorization=conversion_auth,
                        dataset_root=dataset,
                        reference_root=reference,
                        output_root=output,
                        run_id="release-failure-v1",
                    )
            failed = output / "release-failure-v1"
            self.assertTrue((failed / "started.json").is_file())
            self.assertTrue((failed / "failed.json").is_file())
            self.assertFalse((failed / "completed.json").exists())


if __name__ == "__main__":
    unittest.main()
