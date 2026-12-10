"""Command-line interface for building the Zenodo model snapshot."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys

from branch.models.errors import ModelArtifactError

from .build import PROMOTED_ALIASES, SnapshotBuildError, build_snapshot


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.zenodo_models",
        description="Build the D46 Zenodo folder of the promoted BRANCH models as one reproducible ZIP.",
    )
    parser.add_argument("--registry", help="explicit model_registry.json (default: this checkout's)")
    parser.add_argument("--model-root", help="model cache root holding the registered artifacts")
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build", help="write zenodo_branch_models_<date>_<sha8>.zip and its sidecar")
    build.add_argument("--output-dir", required=True, help="directory for the ZIP; never inside the model cache")
    build.add_argument(
        "--date",
        default=datetime.now(timezone.utc).strftime("%Y%m%d"),
        help="release date YYYYMMDD used in the folder name and ZIP timestamps (default: today, UTC)",
    )
    build.add_argument(
        "--alias",
        action="append",
        choices=PROMOTED_ALIASES,
        help="include only this alias; repeat for several (default: all four)",
    )
    return parser


def main(argv=None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        payload = build_snapshot(
            args.output_dir,
            release_date=args.date,
            registry_path=args.registry,
            model_root=args.model_root,
            aliases=tuple(args.alias) if args.alias else PROMOTED_ALIASES,
        )
    except (SnapshotBuildError, ModelArtifactError, OSError, ValueError) as exc:
        parser.error(str(exc))
    summary = {key: payload[key] for key in ("zip_path", "sidecar_path", "bytes", "sha256", "md5", "aliases")}
    json.dump(summary, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
