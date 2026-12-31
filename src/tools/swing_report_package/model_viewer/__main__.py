"""``python3 -m src.tools.swing_report_package.model_viewer SCENE.npz OUT.html``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

from .build import write_viewer
from .scene import load_scene


def main(argv: Sequence[str] | None = None) -> int:
    """Write the viewer page of one scene file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="scene .npz (see scene.py)")
    parser.add_argument("out", type=Path, help="HTML file to write")
    args = parser.parse_args(argv)
    try:
        size = write_viewer(load_scene(args.scene), args.out)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    sys.stdout.write(f"{args.out} ({size / 1e6:.1f} MB)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
