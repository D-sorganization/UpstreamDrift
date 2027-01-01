"""List the golfer videos, or render one or all of them (#18279).

python3 -m scripts.showcase_videos --list
python3 -m scripts.showcase_videos --work DIR --key NAME --out DIR [--only VIDEO]

Runs from pushed code only. Exit codes: 0 success, 1 writing failed, 2 refused or
bad input.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import subprocess
import sys

from scripts.showcase_frames.job import MODES
from scripts.showcase_render.runner import RefusedError, pushed_commit
from scripts.showcase_videos.build import build
from scripts.showcase_videos.videos import VIDEOS


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; see the module docstring for exit codes."""
    parser = argparse.ArgumentParser(prog="showcase_videos", description=__doc__)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument("--list", action="store_true", help="list the videos")
    parser.add_argument("--work", type=Path, help="timeline and rendered frames")
    parser.add_argument("--key", help="swing name used in file names")
    parser.add_argument("--out", type=Path, help="outside the repo and --work")
    parser.add_argument("--only", action="append", help="video name; repeatable")
    parser.add_argument("--mode", choices=tuple(MODES), default="full")
    args = parser.parse_args(argv)
    if args.list:
        for name, video in VIDEOS.items():
            print(f"{name}: {video.title}")
        return 0
    if not (args.work and args.key and args.out):
        parser.error("--work, --key and --out are required")
    repo = Path(__file__).resolve().parents[2]
    try:
        if args.out.resolve().is_relative_to(repo):
            raise RefusedError("the out folder must be outside the repo")
        path = build(
            args.work,
            args.out,
            args.key,
            commit=pushed_commit(repo),
            names=args.only,
            mode=args.mode,
        )
    except (RefusedError, ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"manifest: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
