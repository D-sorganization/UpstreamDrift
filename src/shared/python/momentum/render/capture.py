"""One command renders every momentum view plus a contact sheet.

    python -m src.shared.python.momentum.render.capture --out DIR
        [--pose NPZ --payload JSON] [--split-payload JSON] [--clip]

Without ``--pose`` the analytic stick golfer and fixture payload are used and
every frame is marked "Synthetic data". ``--split-payload`` adds the
below/above-middle-torso preset.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from .context import Context
from .layout import contact_sheet
from .payload import load_payload
from .pose import EVENTS, load_pose, synthetic_pose
from .views import VIEWS

logger = logging.getLogger(__name__)

SPLIT_VIEWS = ("torus", "tornado", "gears", "linear")


def capture(
    context: Context,
    out: Path,
    views: Sequence[str] | None = None,
    *,
    suffix: str = "",
) -> list[Path]:
    """Render ``views`` at top, delivery and impact; return the PNG paths."""
    names = list(views or VIEWS)
    unknown = [name for name in names if name not in VIEWS]
    if unknown:
        raise ValueError(f"unknown view(s): {unknown}")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name in names:
        for event in EVENTS:
            path = out / f"{name}{suffix}_{event}.png"
            VIEWS[name](context, context.pose.events[event]).save(path)
            written.append(path)
            logger.info("wrote %s", path.name)
    return written


def clip(
    context: Context, path: Path, view: str = "torus", *, frames: int = 150
) -> Path:
    """Write an MP4 of ``view`` sampled evenly across the swing (30 fps)."""
    if view not in VIEWS:
        raise ValueError(f"unknown view: {view!r}")
    steady = replace(context, event_framing=False)  # no zoom jumps mid-clip
    rows = np.linspace(0, len(context.pose.time_s) - 1, frames).round().astype(int)
    with imageio.get_writer(path, fps=30, quality=8, macro_block_size=8) as writer:
        for row in rows:
            writer.append_data(  # type: ignore[attr-defined]
                np.asarray(VIEWS[view](steady, int(row)))
            )
    return path


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pose", type=Path, help="local dynamics archive (.npz)")
    parser.add_argument("--payload", type=Path, help="local momentum payload (.json)")
    parser.add_argument("--split-payload", type=Path, help="below/above preset")
    parser.add_argument("--views", nargs="+", choices=sorted(VIEWS))
    parser.add_argument("--clip", action="store_true", help="also write torus.mp4")
    parser.add_argument("--tilt", action="store_true", help="two-view tilt set")
    args = parser.parse_args(argv)
    if bool(args.pose) != bool(args.payload):
        parser.error("--pose and --payload must be given together")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pose = load_pose(args.pose) if args.pose else synthetic_pose()
    payload = load_payload(args.payload) if args.payload else None
    context = Context.build(pose, payload)
    written = capture(context, args.out, args.views)
    if args.split_payload:
        split = Context.build(pose, load_payload(args.split_payload))
        written += capture(split, args.out, SPLIT_VIEWS, suffix="_split")
    contact_sheet(written, columns=3).save(args.out / "contact_sheet.png")
    if args.clip:
        clip(context, args.out / "torus.mp4")
    if args.tilt:
        from .tilt_capture import capture as capture_tilt

        capture_tilt(context, args.out / "tilt", frames=150 if args.clip else 0)


if __name__ == "__main__":
    main()
