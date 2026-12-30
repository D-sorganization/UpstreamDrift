"""``ud-swing`` command line interface (UpstreamDrift#16462).

Subcommands:

* ``inspect`` -- validate a canonical trajectory JSON document, derive
  findings, and write the static HTML inspector.
* ``cohort`` -- screen pro trials and persist ranked IDs and gate counts.

Exit codes: 0 success, 1 input or schema error, 2 usage error, 3 policy
failure (``--fail-on``). The CLI never opens a browser or a GUI.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.shared.python.motion_datasets.canonical import (
    CanonicalSwingError,
    CanonicalSwingTrajectory,
)
from src.shared.python.motion_datasets.inspect_html import (
    InspectFindingV1,
    inspect_trajectory,
    render_inspect_html,
    write_inspect_html,
)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_POLICY = 3

_SEVERITY_RANK = {"info": 0, "warning": 1, "error": 2}
_FAIL_ON_RANK = {"warning": 1, "error": 2}


class CliError(Exception):
    """A user-facing CLI input error."""


def _add_inspect_command(subparsers: Any) -> None:
    parser = subparsers.add_parser(
        "inspect",
        help="Validate a canonical swing trajectory and render the HTML inspector",
    )
    parser.add_argument(
        "trajectory",
        help="Canonical trajectory JSON path, or '-' to read stdin",
    )
    parser.add_argument(
        "--out",
        default=None,
        help=(
            "HTML output path ('-' for stdout). Default: <stem>.inspect.html "
            "next to the input"
        ),
    )
    parser.add_argument("--title", default=None, help="Override the report title")
    parser.add_argument(
        "--json",
        action="store_true",
        dest="json_summary",
        help="Print a machine-readable summary to stdout",
    )
    parser.add_argument(
        "--fail-on",
        choices=("warning", "error"),
        default=None,
        help="Exit 3 when a finding reaches this severity",
    )
    parser.set_defaults(handler=_run_inspect, command="inspect")


def _run_cohort(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from src.shared.python.motion_datasets.pro_cohort import persist_cohort

    try:
        if args.source.resolve() == args.destination.resolve():
            raise ValueError("receipt must differ from input")
        rows = json.loads(args.source.read_text(encoding="utf-8"))
        persist_cohort(rows, args.destination, args.max_gap_s, args.max_wrist_rate)
    except (ValueError, OSError, OverflowError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return EXIT_ERROR
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    """Build the ``ud-swing`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="ud-swing",
        description="Golf swing motion dataset inspection CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_inspect_command(subparsers)
    cohort = subparsers.add_parser("cohort", help="Select representative pro trials")
    cohort.add_argument("source", type=Path)
    cohort.add_argument("destination", type=Path)
    cohort.add_argument("--max-gap-s", type=float, required=True)
    cohort.add_argument("--max-wrist-rate", type=float, required=True, help="rad/s")
    cohort.set_defaults(handler=_run_cohort)
    return parser


def _load_trajectory(path: str) -> CanonicalSwingTrajectory:
    if path == "-":
        text = sys.stdin.read()
    else:
        source = Path(path)
        if not source.is_file():
            raise CliError(f"trajectory file not found: {source}")
        text = source.read_text(encoding="utf-8")
    try:
        payload: Any = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CliError(f"invalid JSON in {path!r}: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise CliError("trajectory JSON must be an object")
    return CanonicalSwingTrajectory.from_dict(payload)


def _summary_payload(
    trajectory: CanonicalSwingTrajectory,
    findings: Sequence[InspectFindingV1],
    html_path: Path | None,
) -> dict[str, Any]:
    force_plate_names = (
        [] if trajectory.force_plates is None else list(trajectory.force_plates.names)
    )
    keypoint_times = trajectory.keypoints.time_s
    return {
        "schema_version": trajectory.schema_version,
        "dataset_id": trajectory.provenance.dataset_id,
        "frame_id": trajectory.frame_id,
        "sha256": trajectory.canonical_sha256(),
        "keypoint_frames": int(keypoint_times.size),
        "keypoint_count": len(trajectory.keypoints.names),
        "keypoint_rate_hz": round(trajectory.keypoint_rate_hz, 6),
        "duration_s": trajectory.duration_s,
        "force_plate_names": force_plate_names,
        "findings": [
            {
                "code": finding.code,
                "severity": finding.severity,
                "message": finding.message,
            }
            for finding in findings
        ],
        "html_path": None if html_path is None else str(html_path),
    }


def _hits_fail_on(findings: Sequence[InspectFindingV1], fail_on: str) -> bool:
    threshold = _FAIL_ON_RANK[fail_on]
    return any(_SEVERITY_RANK[finding.severity] >= threshold for finding in findings)


def _run_inspect(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    if args.json_summary and args.out == "-":
        parser.error("--json cannot be combined with --out -")
    try:
        trajectory = _load_trajectory(args.trajectory)
    except (CanonicalSwingError, CliError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return EXIT_ERROR
    findings = inspect_trajectory(trajectory)
    out = args.out
    if out is None:
        out = (
            "-"
            if args.trajectory == "-"
            else str(Path(args.trajectory).with_suffix(".inspect.html"))
        )
    html_path: Path | None = None
    if out == "-":
        sys.stdout.write(
            render_inspect_html(trajectory, findings=findings, title=args.title)
        )
    else:
        try:
            html_path = write_inspect_html(
                trajectory, Path(out), findings=findings, title=args.title
            )
        except OSError as exc:
            sys.stderr.write(f"error: cannot write {out!r}: {exc}\n")
            return EXIT_ERROR
    if args.json_summary:
        sys.stdout.write(
            json.dumps(
                _summary_payload(trajectory, findings, html_path), sort_keys=True
            )
            + "\n"
        )
    if args.fail_on is not None and _hits_fail_on(findings, args.fail_on):
        return EXIT_POLICY
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``ud-swing`` CLI and return its exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args, parser))


if __name__ == "__main__":  # pragma: no cover - module entry point
    raise SystemExit(main())
