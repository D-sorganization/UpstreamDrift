"""Command line of the kinetics showcase (#18177).

python3 -m scripts.kinetics_showcase --list
python3 -m scripts.kinetics_showcase --input dynamics.npz --out videos --only ztcf-zvcf

Exit codes: 0 done, 1 a closure check failed, 2 bad arguments or input.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

from scripts.kinetics_showcase.inputs import load_arrays
from scripts.kinetics_showcase.render import render
from scripts.kinetics_showcase.videos import VIDEOS


def _generate(slug: str, source: Path, out: Path, slowdown: float) -> bool:
    """Check, then render one video; False when a check holds it back."""
    video, path = VIDEOS[slug], out / f"{slug}.mp4"
    if path.exists():
        raise ValueError(f"output already exists: {path}")
    data = load_arrays(source, video.fields)
    checks = video.checks(data)
    for check in checks:
        print(f"{slug}: {check.describe()}", file=sys.stderr)
    if not all(check.passes for check in checks):
        return False
    count = render(video.title, data["t"], video.panels(data), path, slowdown)
    print(f"{slug}: wrote {path} ({count} frames)")
    return True


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected videos; see the module docstring for exit codes."""
    parser = argparse.ArgumentParser(prog="kinetics_showcase", description=__doc__)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument("--list", action="store_true", help="list videos and arrays")
    parser.add_argument("--input", type=Path, help=".npz of SI arrays (see inputs.py)")
    parser.add_argument("--out", type=Path, help="folder for the videos")
    parser.add_argument("--only", action="append", choices=VIDEOS, help="repeatable")
    parser.add_argument("--slowdown", type=float, default=8.0, help="times slower")
    args = parser.parse_args(argv)
    if args.list:
        for slug, video in VIDEOS.items():
            print(f"{slug}: {video.title}\n    needs {', '.join(video.fields)}")
        return 0
    if args.input is None or args.out is None or not args.slowdown > 0.0:
        parser.error("--input, --out and a positive --slowdown are required")
    try:
        slugs = args.only or VIDEOS
        passed = [_generate(s, args.input, args.out, args.slowdown) for s in slugs]
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0 if all(passed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
