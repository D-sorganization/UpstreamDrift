"""Command line of the kinetics showcase (#18177).

python3 -m scripts.kinetics_showcase --list
python3 -m scripts.kinetics_showcase --input dynamics.npz --out videos --only ztcf-zvcf

Every selected video is checked before the first is drawn, so bad input or a failed
check writes no video. Exit codes: 0 done, 1 a closure check failed, 2 bad arguments
or input.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from scripts.kinetics_showcase.inputs import Arrays
    from scripts.kinetics_showcase.videos import Panel
from scripts.kinetics_showcase.videos import VIDEOS


def render(
    title: str, t: np.ndarray, panels: Sequence[Panel], path: Path, slowdown: float
) -> int:
    """Load the encoder only after validation succeeds."""
    from scripts.kinetics_showcase.render import render as encode

    return encode(title, t, panels, path, slowdown)


def _prepare(slug: str, source: Path, path: Path) -> tuple[Arrays, bool]:
    """Load and check one video without drawing; the flag is False when held back."""
    from scripts.kinetics_showcase.inputs import load_arrays

    if path.exists():
        raise ValueError(f"output already exists: {path}")
    data = load_arrays(source, VIDEOS[slug].fields)
    checks = VIDEOS[slug].checks(data)
    for check in checks:
        print(f"{slug}: {check.describe()}", file=sys.stderr)
    return data, all(check.passes for check in checks)


def _generate(slugs: Sequence[str], source: Path, out: Path, slowdown: float) -> bool:
    """Render all of ``slugs``, or none and return False when a check fails."""
    paths = {slug: out / f"{slug}.mp4" for slug in slugs}  # a repeat counts once
    ready = {slug: _prepare(slug, source, path) for slug, path in paths.items()}
    if not all(passes for _, passes in ready.values()):
        return False
    for slug, (data, _) in ready.items():
        video, path = VIDEOS[slug], paths[slug]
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
    if not args.input.is_file():
        print(f"error: input file not found: {args.input}", file=sys.stderr)
        return 2
    try:
        slugs = args.only or list(VIDEOS)
        passed = _generate(slugs, args.input, args.out, args.slowdown)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
