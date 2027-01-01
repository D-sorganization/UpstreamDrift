"""Thin CLI client of the report-library core (#18326, #18328).

Every subcommand builds the shared request envelope and calls
:func:`dispatch`; no feature logic lives here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .core import dispatch

CLI_COMMANDS = (
    "list-features",
    "validate-options",
    "build",
    "verify",
    "status",
    "read-ledger",
)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser (one subcommand per core operation)."""
    parser = argparse.ArgumentParser(prog="report-library")
    parser.add_argument("--base-dir", type=Path, default=Path("."))
    sub = parser.add_subparsers(dest="command", required=True)
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--base-dir", type=Path, default=argparse.SUPPRESS)
    sub.add_parser("list-features", parents=[parent])
    validate = sub.add_parser("validate-options", parents=[parent])
    validate.add_argument("--feature-id", required=True)
    validate.add_argument("--options", default="{}")
    build = sub.add_parser("build", parents=[parent])
    build.add_argument("--request", type=Path, required=True)
    for name in ("verify", "status"):
        cmd = sub.add_parser(name, parents=[parent])
        cmd.add_argument("--package-dir", required=True)
        cmd.add_argument("--ledger-path", required=(name == "verify"))
    ledger = sub.add_parser("read-ledger", parents=[parent])
    ledger.add_argument("--ledger-path", required=True)
    return parser


def _request_for(args: argparse.Namespace) -> dict[str, Any]:
    base: dict[str, Any] = {"schema_version": "1.0.0"}
    if args.command == "list-features":
        return {**base, "operation": "list_features"}
    if args.command == "validate-options":
        return {
            **base,
            "operation": "validate_options",
            "feature_id": args.feature_id,
            "options": json.loads(args.options),
        }
    if args.command == "build":
        return json.loads(args.request.read_text(encoding="utf-8"))
    if args.command == "verify":
        return {
            **base,
            "operation": "verify",
            "package_dir": args.package_dir,
            "ledger_path": args.ledger_path,
        }
    if args.command == "status":
        out = {**base, "operation": "status", "package_dir": args.package_dir}
        if args.ledger_path:
            out["ledger_path"] = args.ledger_path
        return out
    return {**base, "operation": "read_ledger", "ledger_path": args.ledger_path}


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: dispatch one request and print the JSON result."""
    args = build_parser().parse_args(argv)
    try:
        result = dispatch(_request_for(args), base_dir=args.base_dir)
    # ReportLibraryError/ConsentRequiredError are ValueErrors; UnknownFeatureError
    # is a LookupError; bad --options/request JSON is a ValueError too.
    except (LookupError, ValueError, OSError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")
    if result["operation"] == "verify" and not result["result"]["valid"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
