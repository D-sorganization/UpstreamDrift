#!/usr/bin/env python3
"""Scoped mypy error-count ratchet (#16613).

Preconditions:
    ``mypy`` must be installed in the active Python environment. The config
    file is JSON with ``schema_version`` and ``targets`` keys, where each
    target is ``{"path": <prefix>, "max_errors": <int>}``.
Postconditions:
    Returns 0 only when the mypy error count under every configured path
    prefix is at or below its budget. Any over-budget prefix, malformed
    config, or mypy/usage failure returns 1. ``--update`` rewrites the
    budgets to the current counts for deliberate, reviewed ratchet steps.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.ci.run_mypy import _sanitized_mypy_env  # noqa: E402

DEFAULT_CONFIG = Path("scripts/config/mypy_error_count_ratchet.json")
DEFAULT_MYPY_CONFIG = "pyproject.toml"
SCHEMA_VERSION = 1

_ERROR_LINE = re.compile(r"^(?P<path>.+?):\d+(?::\d+)?: error: ")


def normalize_path(path: str) -> str:
    """Normalize a diagnostic path for cross-platform prefix matching."""
    return path.strip().replace("\\", "/")


def count_errors_by_prefix(output: str, prefixes: Sequence[str]) -> dict[str, int]:
    """Count mypy ``error:`` diagnostics per normalized path prefix.

    A diagnostic counts toward a prefix only when its path equals the
    prefix or starts with ``prefix + "/"`` (so ``src/apiary`` never counts
    toward ``src/api``). A diagnostic under nested prefixes counts toward
    every covering prefix budget. Notes and summary lines are ignored.
    """
    normalized = [normalize_path(prefix).rstrip("/") for prefix in prefixes]
    counts = dict.fromkeys(normalized, 0)
    for line in output.splitlines():
        match = _ERROR_LINE.match(line.strip())
        if match is None:
            continue
        path = normalize_path(match.group("path"))
        for prefix in normalized:
            if path == prefix or path.startswith(f"{prefix}/"):
                counts[prefix] += 1
    return counts


def find_violations(counts: Mapping[str, int], budgets: Mapping[str, int]) -> list[str]:
    """Return human-readable messages for prefixes over their budget."""
    violations: list[str] = []
    for prefix in sorted(budgets):
        actual = counts.get(prefix, 0)
        budget = budgets[prefix]
        if actual > budget:
            violations.append(
                f"{prefix}: {actual} mypy errors exceeds ratchet budget {budget}"
            )
    return violations


def load_ratchet_config(path: Path) -> dict[str, int]:
    """Load and validate the prefix -> max-errors ratchet config."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("ratchet config must be a JSON object")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"ratchet config schema_version must be {SCHEMA_VERSION}")
    raw_targets = data.get("targets")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError("ratchet config targets must be a non-empty list")
    budgets: dict[str, int] = {}
    for raw_target in raw_targets:
        if not isinstance(raw_target, dict):
            raise ValueError("each ratchet target must be an object")
        prefix = raw_target.get("path")
        max_errors = raw_target.get("max_errors")
        if not isinstance(prefix, str) or not normalize_path(prefix).strip("/"):
            raise ValueError("ratchet target path must be a non-empty string")
        normalized = normalize_path(prefix).rstrip("/")
        if normalized in budgets:
            raise ValueError(f"duplicate ratchet target path: {normalized}")
        if (
            not isinstance(max_errors, int)
            or isinstance(max_errors, bool)
            or max_errors < 0
        ):
            raise ValueError(
                f"ratchet target {normalized} max_errors must be a non-negative int"
            )
        budgets[normalized] = max_errors
    return budgets


def write_ratchet_config(path: Path, budgets: Mapping[str, int]) -> None:
    """Write budgets in stable path order for deliberate review."""
    data = {
        "schema_version": SCHEMA_VERSION,
        "targets": [
            {"path": prefix, "max_errors": budgets[prefix]}
            for prefix in sorted(budgets)
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def run_mypy(paths: Sequence[str], config_file: str) -> tuple[int, str]:
    """Run mypy over all ratchet paths and return exit code plus output."""
    command = [
        sys.executable,
        "-m",
        "mypy",
        *paths,
        "--config-file",
        config_file,
        "--no-error-summary",
    ]
    result = subprocess.run(
        command,
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=_sanitized_mypy_env(),
    )
    return result.returncode, result.stdout


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--mypy-config", default=DEFAULT_MYPY_CONFIG)
    parser.add_argument(
        "--update",
        action="store_true",
        help="Rewrite config budgets to the current mypy error counts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run mypy and enforce the per-prefix error-count budgets."""
    args = _parse_args(argv)
    config_path = Path(args.config)
    try:
        budgets = load_ratchet_config(config_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"mypy error-count ratchet failed: {exc}\n")
        return 1

    return_code, output = run_mypy(sorted(budgets), args.mypy_config)
    counts = count_errors_by_prefix(output, sorted(budgets))

    if return_code not in (0, 1):
        sys.stderr.write("mypy error-count ratchet failed: mypy did not run cleanly\n")
        sys.stderr.write(output[-2000:] + "\n")
        return 1

    if args.update:
        write_ratchet_config(config_path, counts)
        print(f"wrote mypy error-count ratchet budgets to {config_path}: {counts}")
        return 0

    violations = find_violations(counts, budgets)
    if violations:
        sys.stderr.write("mypy error-count ratchet failed:\n")
        for violation in violations:
            sys.stderr.write(f"  {violation}\n")
        return 1

    print(f"mypy error-count ratchet passed: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
