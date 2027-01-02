#!/usr/bin/env python3
"""Quick visual preview of one match result (#18582). Troubleshooting only.

Usage (candidate package or replay record, about a minute):
    python3 scripts/preview_match.py RESULTS.npz --out DIR [--clip mp4]
        [--receipt receipt.json] [--top N] [--impact N] [--left-handed]

Writes stills at address, top, impact and finish (face-on, down the line),
``sheet.png``, ``summary.json`` and optionally a clip, all stamped as preview.
Keep real outputs outside the repository.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("MPLBACKEND", "Agg")

from src.shared.python.motion_matching.quick_preview import (  # noqa: E402
    EVENTS,
    render_preview,
)


def main(argv: list[str] | None = None) -> int:
    """Parse ``argv``, render the preview and list what was written."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("results", type=Path, help="candidate or replay NPZ")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    parser.add_argument(
        "--receipt",
        type=Path,
        help="receipt JSON for failed checks (default: beside RESULTS)",
    )
    parser.add_argument("--clip", choices=("mp4", "gif"), help="also write a clip")
    parser.add_argument(
        "--left-handed", action="store_true", default=None, help="left-handed golfer"
    )
    for name in EVENTS:
        parser.add_argument(f"--{name}", type=int, help=f"frame index of {name}")
    args = parser.parse_args(argv)
    events = {n: getattr(args, n) for n in EVENTS if getattr(args, n) is not None}
    try:
        files, summary = render_preview(
            args.results,
            args.out,
            receipt=args.receipt,
            events=events,
            left_handed=args.left_handed,
            clip=args.clip,
        )
    except (OSError, ValueError) as exc:
        print(f"preview failed: {exc}", file=sys.stderr)
        return 1
    failed = summary["failed_checks"]
    print(summary["stamp"])
    print(f"swing marker RMS: {summary['overall_rms_mm']:.1f} mm")
    checks = "not run (no receipt)" if failed is None else f"{len(failed)} open"
    print("\n".join([f"checks: {checks}", *(f"  {line}" for line in failed or ())]))
    for path in files:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
