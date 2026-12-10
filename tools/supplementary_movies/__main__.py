"""Command-line interface for the audited supplementary-movie workflow."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .catalog import CatalogError, audit_catalog, candidate_gate, load_catalog, select_candidate
from .io import atomic_json
from .provenance import prepare_provenance_bundle
from .workflow import generate_candidate, generate_ready_candidates


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit and generate BRANCH supplementary movies without bypassing "
            "source/model training-exclusion gates."
        )
    )
    parser.add_argument("--catalog", help="defaults to config/supplementary_movies.json")
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="verify sources, model registry, and all 30 gates")
    audit.add_argument("--no-hash", action="store_true", help="inspect headers without recomputing source SHA-256")
    audit.add_argument("--output", help="optional non-overwriting JSON report path")

    gate = subparsers.add_parser("gate", help="report one candidate's training-exclusion gate")
    gate.add_argument("movie", choices=tuple(f"S{index}" for index in range(1, 11)))
    gate.add_argument("version", choices=("v1", "v2", "v3"))

    provenance = subparsers.add_parser("prepare-provenance", help="create provenance files but no TIFF")
    provenance.add_argument("--refresh", action="store_true", help="refresh only before any TIFF exists")

    generate = subparsers.add_parser("generate", help="generate one fully eligible candidate")
    generate.add_argument("movie", choices=tuple(f"S{index}" for index in range(1, 11)))
    generate.add_argument("version", choices=("v1", "v2", "v3"))
    generate.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    generate.add_argument("--s9-cohort", help="validated branch.supplementary-movies.s9-cohort/v1 JSON")

    ready = subparsers.add_parser("generate-ready", help="generate every currently eligible candidate")
    ready.add_argument("--movie", action="append", choices=tuple(f"S{index}" for index in range(1, 11)))
    ready.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ready.add_argument("--s9-cohort", help="validated branch.supplementary-movies.s9-cohort/v1 JSON")
    return parser


def _write_json(path: str, payload) -> None:
    if path:
        atomic_json(Path(path).expanduser().resolve(), payload, overwrite=False)
    else:
        print(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False))


def _cohort(path: str):
    if not path:
        return None
    target = Path(path).expanduser().resolve()
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CatalogError(f"S9 cohort record was not found: {target}") from exc
    except json.JSONDecodeError as exc:
        raise CatalogError(f"S9 cohort record is invalid JSON: {exc}") from exc


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        catalog = load_catalog(args.catalog)
        if args.command == "audit":
            report = audit_catalog(catalog, verify_hashes=not args.no_hash)
            _write_json(args.output, report)
            source_ok = report["summary"]["valid_source_count"] == report["summary"]["source_count"]
            model_ok = report["summary"]["valid_model_count"] == report["summary"]["model_count"]
            return 0 if source_ok and model_ok else 1
        if args.command == "gate":
            candidate = select_candidate(catalog, args.movie, args.version)
            _write_json(None, {**candidate, **candidate_gate(catalog, candidate)})
            return 0
        if args.command == "prepare-provenance":
            report = audit_catalog(catalog, verify_hashes=True)
            directory = prepare_provenance_bundle(catalog, report, refresh=args.refresh)
            print(directory)
            return 0
        command = "python -m tools.supplementary_movies " + " ".join(sys.argv[1:])
        if args.command == "generate":
            result = generate_candidate(
                catalog,
                args.movie,
                args.version,
                command=command,
                device=args.device,
                s9_cohort=_cohort(args.s9_cohort),
            )
            _write_json(None, result)
            return 0
        if args.command == "generate-ready":
            results = generate_ready_candidates(
                catalog,
                movies=args.movie,
                command=command,
                device=args.device,
                s9_cohort=_cohort(args.s9_cohort),
            )
            _write_json(None, results)
            return 0
        raise AssertionError(f"Unhandled command {args.command}")
    except (CatalogError, FileExistsError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
