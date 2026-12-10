from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from branch.models.cache import cached_artifact_path
from branch.models.cli import build_parser, main
from branch.models.registry import load_registry
from models.fixtures import (
    expectation,
    registry_payload,
    synthetic_manifest,
    write_artifact,
    write_registry,
)


class ModelsCliTests(unittest.TestCase):
    def test_all_operator_commands_are_exposed(self) -> None:
        help_text = build_parser().format_help()
        for command in ("list", "fetch", "verify", "where", "inspect", "validate", "import-snapshot"):
            self.assertIn(command, help_text)

    def test_list_verify_where_and_inspect_use_exact_cached_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tensors = {"weight": torch.ones((1, 1), dtype=torch.float32)}
            manifest = synthetic_manifest(tensors)
            source = write_artifact(root / "source.safetensors", manifest, tensors)
            expected = expectation(source, manifest)
            registry_path = write_registry(root / "registry.json", registry_payload(expected))
            entry = load_registry(registry_path).get(expected.artifact_id)
            destination = cached_artifact_path(entry, root / "cache")
            destination.parent.mkdir(parents=True)
            destination.write_bytes(source.read_bytes())
            common = ["--registry", str(registry_path), "--model-root", str(root / "cache")]
            for command in ("list", "verify", "where", "inspect"):
                with self.subTest(command=command), contextlib.redirect_stdout(io.StringIO()):
                    arguments = common + [command]
                    if command != "list":
                        arguments.append(expected.artifact_id)
                    self.assertEqual(main(arguments), 0)

    def test_validate_never_turns_missing_release_gate_into_success(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tensors = {"weight": torch.ones((1, 1), dtype=torch.float32)}
            manifest = synthetic_manifest(tensors)
            source = write_artifact(root / "source.safetensors", manifest, tensors)
            expected = expectation(source, manifest)
            registry_path = write_registry(root / "registry.json", registry_payload(expected))
            entry = load_registry(registry_path).get(expected.artifact_id)
            destination = cached_artifact_path(entry, root / "cache")
            destination.parent.mkdir(parents=True)
            destination.write_bytes(source.read_bytes())
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(SystemExit, "2"):
                    main(
                        [
                            "--registry",
                            str(registry_path),
                            "--model-root",
                            str(root / "cache"),
                            "validate",
                            expected.artifact_id,
                        ]
                    )

    def test_validate_dispatches_every_explicit_release_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry_path = write_registry(
                root / "registry.json",
                {"schema_version": "branch.model-registry/v1", "artifacts": []},
            )
            completed = {
                "schema_version": "branch.model-release-run-completed/v1",
                "state": "release_validated",
                "registered": False,
            }
            arguments = [
                "--registry",
                str(registry_path),
                "validate",
                "mep_20260727_seg_skeleton_resnet50_v1",
                "--conversion-run",
                str(root / "conversion"),
                "--fixture-manifest",
                str(root / "fixtures.json"),
                "--release-authorization",
                str(root / "release-auth.json"),
                "--conversion-authorization",
                str(root / "conversion-auth.json"),
                "--data-root",
                str(root / "dataset"),
                "--reference-root",
                str(root / "reference"),
                "--output-root",
                str(root / "outputs"),
                "--run-id",
                "release-run-v1",
                "--device",
                "cpu",
            ]
            with patch(
                "branch.model_release.run_release_validation",
                return_value=completed,
            ) as validator, contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(arguments), 0)
            call = validator.call_args.kwargs
            self.assertEqual(call["run_id"], "release-run-v1")
            self.assertEqual(call["device"], "cpu")
            self.assertFalse(call["allow_provisional"])
            self.assertEqual(call["reference_root"], str(root / "reference"))


if __name__ == "__main__":
    unittest.main()
