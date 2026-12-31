"""Write an offline swing report. README.md in this folder has the details."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys
import time

from ..model_viewer.build import render_viewer
from ..model_viewer.scene import load_scene
from ..model_viewer.synthetic import synthetic_scene
from .build import PROFILES, write_report
from .report_data_source import document_from_report_data
from .synthetic import synthetic_document


def main(argv: Sequence[str] | None = None) -> int:
    """Write one report; exit status 2 on bad input."""
    parser = argparse.ArgumentParser(
        prog="python3 -m src.tools.swing_report_package.html_report",
        description=__doc__,
    )
    parser.add_argument(
        "document",
        type=Path,
        nargs="?",
        help="report document (JSON), or a report data folder",
    )
    parser.add_argument("--videos", type=Path, help="folder of <item>.mp4 files")
    parser.add_argument("--demo", action="store_true", help="use an invented swing")
    parser.add_argument("--scene", type=Path, help="3D viewer scene (.npz)")
    parser.add_argument("--out", type=Path, required=True, help="folder, or HTML file")
    parser.add_argument("--profile", choices=PROFILES, default="full")
    parser.add_argument(
        "--single-file", action="store_true", help="put the videos inside the page"
    )
    args = parser.parse_args(argv)
    if args.demo == (args.document is not None):
        parser.error("give a document or --demo")
    started = time.perf_counter()
    try:
        if args.demo:
            document, source = synthetic_document(), Path()
        elif args.document.is_dir():
            source = args.videos or args.document
            document = document_from_report_data(args.document, videos=args.videos)
        else:
            document = json.loads(args.document.read_text("utf-8"))
            source = args.document.parent
        scene = synthetic_scene() if args.demo else None
        if args.scene:
            scene = load_scene(args.scene)
        page = write_report(
            document,
            source,
            args.out,
            profile=args.profile,
            single_file=args.single_file,
            viewer_html=render_viewer(scene) if scene else None,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    size, taken = page.stat().st_size / 1e6, time.perf_counter() - started
    sys.stdout.write(f"{page} ({size:.1f} MB, {taken:.1f} s)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
