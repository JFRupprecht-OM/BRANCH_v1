"""Operator CLI for explicit private artifact management."""

from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
from typing import Optional, Sequence

from .cache import cached_artifact_path, model_root, resolve_cached_artifact
from .errors import ModelArtifactError
from .fetch import fetch_artifact
from .importing import import_snapshot, imported_payload
from .registry import load_registry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m branch.models",
        description="Verify and explicitly manage private BRANCH safetensors artifacts",
    )
    parser.add_argument("--registry", help="explicit strict model_registry.json path")
    parser.add_argument("--model-root", help="override the content-addressed model cache root")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list", help="list registry rows and lifecycle policy")
    for command, help_text in (
        ("fetch", "explicitly download and atomically cache a registered artifact"),
        ("verify", "rehash and safely decode every tensor in a cached artifact"),
        ("where", "print the exact verified content-addressed artifact path"),
        ("inspect", "print the verified embedded canonical manifest"),
        ("validate", "verify conversion status before an asset-backed release gate"),
    ):
        command_parser = subparsers.add_parser(command, help=help_text)
        command_parser.add_argument("artifact_id")
        if command == "validate":
            command_parser.add_argument(
                "--conversion-run",
                required=True,
                help="clean completed conversion run directory or completed.json",
            )
            command_parser.add_argument(
                "--fixture-manifest",
                required=True,
                help="artifact-pinned external release fixture-set JSON",
            )
            command_parser.add_argument(
                "--release-authorization",
                required=True,
                help="artifact-specific release and fixture-rights authorization JSON",
            )
            command_parser.add_argument(
                "--conversion-authorization",
                help="conversion authorization JSON; defaults to config/model_conversion_authorization.json",
            )
            command_parser.add_argument("--data-root", required=True, help="exact read-only module release dataset root")
            command_parser.add_argument("--reference-root", help="exact read-only cross-version prediction root")
            command_parser.add_argument("--output-root", required=True, help="new release-run parent directory")
            command_parser.add_argument("--run-id", required=True, help="new lowercase no-resume release run ID")
            command_parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
            command_parser.add_argument(
                "--allow-provisional",
                action="store_true",
                help="required for the provisional weighted AGE artifact",
            )
    snapshot_parser = subparsers.add_parser(
        "import-snapshot",
        help="verify a Zenodo model snapshot (ZIP or folder) and install its registered artifacts",
    )
    snapshot_parser.add_argument("snapshot", help="zenodo_branch_models_<date> ZIP or extracted folder")
    snapshot_parser.add_argument(
        "--alias",
        action="append",
        help="install only this production alias; repeat for several (default: every model)",
    )
    return parser


def _entry_payload(entry) -> dict:
    return {
        "artifact_id": entry.artifact_id,
        "artifact_version": entry.artifact_version,
        "module": entry.module,
        "role": entry.role,
        "architecture_profile": entry.architecture_profile,
        "allowed_use": entry.allowed_use,
        "converted": entry.converted,
        "conversion_validated": entry.conversion_validated,
        "registered": entry.registered,
        "disabled": entry.disabled,
        "scientifically_promoted": entry.scientifically_promoted,
        "production_alias": entry.production_alias,
        "remote_fetch_available": entry.url is not None,
    }


def _run(args: argparse.Namespace) -> int:
    registry = load_registry(args.registry)
    if args.command == "list":
        print(json.dumps([_entry_payload(entry) for entry in registry.entries], indent=2))
        return 0
    if args.command == "fetch":
        path = fetch_artifact(
            args.artifact_id,
            registry_path=args.registry,
            root=args.model_root,
        )
        print(str(path))
        return 0
    if args.command == "import-snapshot":
        results = import_snapshot(
            args.snapshot,
            registry_path=args.registry,
            root=args.model_root,
            aliases=args.alias,
        )
        print(json.dumps(imported_payload(results), sort_keys=True, indent=2))
        return 0
    if args.command == "where":
        resolved, _ = resolve_cached_artifact(
            args.artifact_id,
            registry_path=args.registry,
            root=args.model_root,
            load_tensors=False,
        )
        print(str(resolved.path))
        return 0
    if args.command == "validate":
        default_authorization = (
            Path(__file__).resolve().parents[3]
            / "config"
            / "model_conversion_authorization.json"
        )
        release = import_module("branch.model_release")
        payload = release.run_release_validation(
            artifact_id=args.artifact_id,
            conversion_run=args.conversion_run,
            fixture_manifest=args.fixture_manifest,
            release_authorization=args.release_authorization,
            conversion_authorization=args.conversion_authorization or default_authorization,
            dataset_root=args.data_root,
            reference_root=args.reference_root,
            output_root=args.output_root,
            run_id=args.run_id,
            device=args.device,
            allow_provisional=args.allow_provisional,
        )
        print(json.dumps(payload, sort_keys=True, indent=2))
        return 0
    if args.command in ("verify", "inspect"):
        resolved, verified = resolve_cached_artifact(
            args.artifact_id,
            registry_path=args.registry,
            root=args.model_root,
            load_tensors=args.command == "verify",
        )
        if args.command == "inspect":
            print(json.dumps(verified.manifest, sort_keys=True, indent=2))
            return 0
        payload = {
            "artifact_id": resolved.entry.artifact_id,
            "path": str(resolved.path),
            "byte_size": verified.byte_size,
            "sha256": verified.sha256,
            "manifest_sha256": verified.manifest_sha256,
            "tensor_count": len(verified.tensor_headers),
            "integrity_verified": True,
        }
        print(json.dumps(payload, sort_keys=True, indent=2))
        return 0
    raise ModelArtifactError(f"Unknown branch.models command {args.command!r}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (ModelArtifactError, OSError) as exc:
        parser.error(str(exc))
    return 2
