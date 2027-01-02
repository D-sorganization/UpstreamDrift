"""Render every comparison view at swing events, plus a contact sheet.

    python -m src.shared.python.momentum.compare_views.capture --out DIR
        [--comparison JSON --subject-pose NPZ --reference-pose NPZ]

Without inputs an analytic pair is drawn and marked "Synthetic data".
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from ..core.compare import compare, synthetic_pair, to_wire
from ..render.golfer import Golfer
from ..render.layout import contact_sheet
from ..render.pose import load_pose, synthetic_pose
from .data import Pair
from .scenes import SCENES
from .views import LAYOUTS, render

logger = logging.getLogger(__name__)
STILLS = ("top", "delivery", "impact")


def capture(
    pair: Pair,
    out: Path,
    views: Sequence[str] | None = None,
    layouts: Sequence[str] = LAYOUTS,
    *,
    events: Sequence[str] = STILLS,
    scale: float = 1.0,
) -> list[Path]:
    """Write stills and ``contact_sheet.png``; ``scale`` shrinks the saved PNGs.

    The sheet holds every comparison still in ``out``, so runs on different
    payloads into one folder give one sheet.
    """
    names = list(views or SCENES)
    if unknown := [n for n in names if n not in SCENES]:
        raise ValueError(f"unknown view(s): {unknown}")
    if not 0.0 < scale <= 1.0:
        raise ValueError("scale must be in (0, 1]")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name in names:
        for layout in layouts:
            for event in events:
                image = render(pair, name, layout, pair.event_sample(event))
                if scale < 1.0:
                    image = image.resize((round(1920 * scale), round(1080 * scale)))
                path = out / f"{name}_{layout}_{event}.png"
                image.save(path)
                written.append(path)
                logger.info("wrote %s", path.name)
    sheet = contact_sheet(stills(out), columns=len(events))
    sheet.save(out / "contact_sheet.png")
    return written


def stills(out: Path) -> list[Path]:
    """Comparison stills in ``out``, ordered by view, layout and event."""
    order = ("address", "top", "transition", "delivery", "impact", "finish")
    paths = (
        out / f"{name}_{layout}_{event}.png"
        for name in SCENES
        for layout in LAYOUTS
        for event in order
    )
    return [path for path in paths if path.exists()]


def clip(pair: Pair, path: Path, name: str, layout: str = "side") -> Path:
    """Write an MP4 of one view over every phase sample (30 fps)."""
    with imageio.get_writer(path, fps=30, quality=8, macro_block_size=8) as writer:
        for sample in range(len(pair.phase)):
            frame = render(pair, name, layout, sample)
            writer.append_data(np.asarray(frame))  # type: ignore[attr-defined]
    return path


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, help="local comparison (.json)")
    parser.add_argument("--subject-pose", type=Path)
    parser.add_argument("--reference-pose", type=Path)
    for side in ("subject", "reference"):
        parser.add_argument(
            f"--{side}-mesh",
            type=Path,
            nargs=2,
            metavar=("NPZ", "JSON"),
            help="posed skinned golfer",
        )
    parser.add_argument("--caveat", help="one short line replacing the limits")
    parser.add_argument("--views", nargs="+", choices=sorted(SCENES))
    parser.add_argument("--layouts", nargs="+", choices=LAYOUTS, default=list(LAYOUTS))
    parser.add_argument("--events", nargs="+", default=list(STILLS))
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--clips", nargs="+", choices=sorted(SCENES), default=[])
    args = parser.parse_args(argv)
    inputs = (args.comparison, args.subject_pose, args.reference_pose)
    if any(inputs) and not all(inputs):
        parser.error("give --comparison, --subject-pose and --reference-pose together")
    meshes = (args.subject_mesh, args.reference_mesh)
    if any(meshes) and not all(meshes):
        parser.error("give --subject-mesh and --reference-mesh together")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.comparison:
        wire = json.loads(args.comparison.read_text(encoding="utf-8"))
        subject, reference = map(load_pose, inputs[1:])
    else:
        comparison = compare(*synthetic_pair())
        wire = to_wire(comparison)
        subject = reference = synthetic_pose(len(comparison.subject.frames))
    golfers = None
    if all(meshes):
        golfers = (Golfer.load(*meshes[0]), Golfer.load(*meshes[1]))
    pair = Pair.build(wire, subject, reference, golfers=golfers, caveat=args.caveat)
    capture(
        pair, args.out, args.views, args.layouts, events=args.events, scale=args.scale
    )
    for name in args.clips:
        for layout in args.layouts:
            clip(pair, args.out / f"{name}_{layout}.mp4", name, layout)


if __name__ == "__main__":
    main()
