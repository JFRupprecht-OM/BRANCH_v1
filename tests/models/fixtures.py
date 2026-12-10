"""Small synthetic safetensors fixtures with complete provenance."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Mapping

import torch
from safetensors.torch import save_file

from branch.models.artifact import ArtifactExpectation, sha256_file
from branch.models.manifest import canonical_manifest_json, manifest_sha256


def synthetic_manifest(
    tensors: Mapping[str, torch.Tensor],
    *,
    artifact_id: str = "synthetic_portable_v1",
) -> dict:
    zero = "0" * 64
    return {
        "schema_version": "branch.inference-artifact/v1",
        "artifact_id": artifact_id,
        "artifact_version": "1.0.0",
        "module": "branch.seg",
        "role": "synthetic_test",
        "architecture_profile": "synthetic_test_v1",
        "tensor_keyspace": "branch.models.synthetic/v1",
        "state_entry_count": len(tensors),
        "model_contract": {
            "input_channels": 1,
            "output_channels": 1,
            "output_activation_location": "linear_output",
            "output_structure": "single_tensor",
            "float_dtype": "float32",
            "spatial_divisibility": 1,
            "temporal_history": None,
        },
        "inference_contract": {
            "preprocessing_profile": "legacy_sample_max_v1",
            "tiling_profile": "legacy_sigmoid_stitch_v1",
            "alignment_profile": "same_size_zero_pad_v1",
            "postprocessing_profile": "probability_output_v1",
            "metric_profile": "synthetic_parity_only_v1",
        },
        "source": {
            "delivery_id": "synthetic_delivery",
            "path": "tests/synthetic/model.pth",
            "sha256": zero,
            "byte_size": 1,
            "serialization_kind": "synthetic_test",
            "cuda_storage_tag": False,
            "duplicates": [],
            "retained_archive_object_id": "local-test-archive",
            "source_snapshots": [
                {
                    "path": "tests/models/fixtures.py",
                    "sha256": zero,
                    "import_spelling": None,
                }
            ],
            "configs": [],
        },
        "conversion": {
            "converter_commit": "0" * 40,
            "converter_clean": True,
            "converter_sha256": zero,
            "recipe_sha256": zero,
            "schema_sha256": zero,
            "command": "synthetic-test-only",
            "run_id": "synthetic-run-1",
            "timestamp_utc": "2026-07-29T00:00:00Z",
            "operating_system": "synthetic",
            "versions": {
                "python": "3.10",
                "pytorch": "test",
                "torchvision": "test",
                "numpy": "test",
                "safetensors": "0.8.0",
            },
            "dependency_lock_sha256": zero,
            "isolation_image_digest": "sha256:" + zero,
            "assertions": {
                "source_signature_verified": True,
                "mapping_name_position_agree": True,
                "strict_load": True,
                "tensor_readback_equal": True,
                "legacy_output_equal": True,
                "portable_output_equal": True,
                "input_seed": 0,
                "input_sha256": zero,
                "validation_log_sha256": zero,
            },
        },
        "scientific_contract": {
            "fixture_kind": {
                "value": "synthetic",
                "classification": "verified",
                "evidence": "constructed by tests/models/fixtures.py",
            }
        },
        "allowed_use": "synthetic unit testing only",
        "provisional": True,
        "selection_scope": "synthetic_test_only",
        "known_blockers": [],
    }


def write_artifact(path: Path, manifest: Mapping, tensors: Mapping[str, torch.Tensor]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    canonical = canonical_manifest_json(manifest)
    metadata = {
        "branch.manifest": canonical,
        "branch.manifest_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }
    save_file({key: value.detach().cpu().contiguous() for key, value in tensors.items()}, str(target), metadata=metadata)
    return target


def expectation(path: Path, manifest: Mapping) -> ArtifactExpectation:
    return ArtifactExpectation(
        artifact_id=manifest["artifact_id"],
        artifact_version=manifest["artifact_version"],
        module=manifest["module"],
        role=manifest["role"],
        architecture_profile=manifest["architecture_profile"],
        byte_size=Path(path).stat().st_size,
        sha256=sha256_file(path),
        manifest_sha256=manifest_sha256(manifest),
    )


def registry_payload(expectation_value: ArtifactExpectation, *, registered: bool = True) -> dict:
    return {
        "schema_version": "branch.model-registry/v1",
        "artifacts": [
            {
                "artifact_id": expectation_value.artifact_id,
                "artifact_version": expectation_value.artifact_version,
                "module": expectation_value.module,
                "role": expectation_value.role,
                "architecture_profile": expectation_value.architecture_profile,
                "allowed_use": "synthetic unit testing only",
                "lifecycle": {
                    "converted": True,
                    "conversion_validated": True,
                    "registered": registered,
                    "disabled": False,
                    "scientifically_promoted": False,
                },
                "production_alias": None,
                "release_record": None,
                "release_record_sha256": None,
                "url": "https://models.example.test/model.safetensors" if registered else None,
                "allowed_redirect_hosts": ["models.example.test"] if registered else [],
                "byte_size": expectation_value.byte_size,
                "sha256": expectation_value.sha256,
                "manifest_sha256": expectation_value.manifest_sha256,
                "release_authorization_id": "test-release-authorization" if registered else None,
                "retained_source_archive_id": "test-retained-source",
                "validation_run_manifest_id": "test-validation-run" if registered else None,
            }
        ],
    }


def write_registry(path: Path, payload: Mapping) -> Path:
    target = Path(path)
    target.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return target
