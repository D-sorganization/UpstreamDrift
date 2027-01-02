"""Render the golfer frames with Blender (#18279).

python3 -m scripts.showcase_frames --scene scene.py --work DIR --key NAME --mode keys

Blender is taken from ``--blender``, then ``$BLENDER``, then ``PATH``. Exit codes:
0 every frame present, 1 the render failed, 2 bad arguments or missing input.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
from pathlib import Path
import shutil
import sys

from scripts.showcase_frames.job import MODES, RenderJob, render


def main(argv: Sequence[str] | None = None) -> int:
    """Run one render job; see the module docstring for exit codes."""
    parser = argparse.ArgumentParser(prog="showcase_frames", description=__doc__)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    parser.add_argument("--blender", type=Path, help="Blender executable")
    parser.add_argument(
        "--scene",
        type=Path,
        default=Path(__file__).with_name("scene.py"),
        help="scene script (default: tracked baked-scene consumer with strand hair)",
    )
    parser.add_argument("--work", type=Path, required=True, help="inputs and frames")
    parser.add_argument("--key", required=True, help="swing name used in file names")
    parser.add_argument("--mode", choices=MODES, default="keys")
    parser.add_argument("--samples", type=int, default=36, help="Cycles samples")
    args = parser.parse_args(argv)
    found = args.blender or os.environ.get("BLENDER") or shutil.which("blender")
    if not found:
        print("error: Blender not found; pass --blender", file=sys.stderr)
        return 2
    try:
        job = RenderJob(
            Path(found), args.scene, args.work, args.key, args.mode, args.samples
        )
        count = render(job)
    except (ValueError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(f"{count} frames in {job.frame_folder}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
