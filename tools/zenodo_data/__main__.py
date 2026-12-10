"""Command-line interface for the retraining-data bundles."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import sys

from .build import DataBundleError, build_bundle
from .inventory import InventoryError, write_inventory
from .spec import BUNDLES


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tools.zenodo_data",
        description="Inventory and build the minimal retraining-data bundles of the promoted BRANCH models.",
    )
    parser.add_argument("--data-root", required=True, help="BRANCH data root holding the source data (read only)")
    subparsers = parser.add_subparsers(dest="command", required=True)
    inventory = subparsers.add_parser("inventory", help="hash every selected file into inventory_<bundle>.json")
    inventory.add_argument("bundle", choices=BUNDLES)
    inventory.add_argument("--output-dir", required=True, help="folder for the inventory; outside the data root")
    build = subparsers.add_parser("build", help="write zenodo_branch_data_<bundle>_<date>_<sha8>.zip and its sidecar")
    build.add_argument("inventory", help="inventory_<bundle>.json written by the inventory command")
    build.add_argument("--output-dir", required=True, help="folder for the ZIP; outside the data root")
    build.add_argument("--date", default=datetime.now(timezone.utc).strftime("%Y%m%d"), help="YYYYMMDD (default: today, UTC)")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "inventory":
            print(write_inventory(args.bundle, args.data_root, args.output_dir))
        else:
            result = build_bundle(args.inventory, args.data_root, args.output_dir, release_date=args.date)
            print(json.dumps({key: result[key] for key in ("zip_path", "bytes", "sha256", "md5", "file_count")}, indent=2))
    except (DataBundleError, InventoryError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
