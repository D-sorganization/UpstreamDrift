"""Face-on and down-the-line stills, tilt plot and synced clip (#18517).

    python -m src.shared.python.momentum.render.tilt_capture --out DIR
        [--pose NPZ --payload JSON] [--split-payload JSON] [--frames N]

Without inputs an analytic golfer is drawn and marked "Synthetic data".
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from . import tilt
from .context import Context, hex_colour
from .layout import BACKGROUND, FOREGROUND, VIEW_SIZE, _font, contact_sheet
from .payload import load_payload
from .pose import EVENTS, load_pose, synthetic_pose
from .stage import Stage, render_stage
from .views import MAIN_WIDTH, VIEWS, _tori

logger = logging.getLogger(__name__)

TILT_VIEWS = ("torus", "tornado", "gears")
CLIP_PANE = (960, 660)
CLIP_PLOT_PX = VIEW_SIZE[1] - CLIP_PANE[1]


def _events(context: Context) -> dict[str, float]:
    return {n: float(context.pose.time_s[context.pose.events[n]]) for n in EVENTS}


def _window(context: Context) -> tuple[float, float]:
    events = _events(context)
    return events["top"], events["impact"] + tilt.FOLLOW_THROUGH_S


def pane(context: Context, row: int, label: str) -> Image.Image:
    """The torus golfer alone, captioned, for a two-view frame."""
    stage = Stage(
        context.limbs(row, opacity=0.55), tuple(_tori(context, row, "group_com"))
    )
    camera = context.camera_for(row, CLIP_PANE)
    image = render_stage(stage, camera=camera, size=CLIP_PANE)
    draw = ImageDraw.Draw(image)
    draw.text((24, 18), label, font=_font(32), fill=FOREGROUND)
    angles = tilt.ring_angles(context, row, "group_com")
    for number, (name, angle) in enumerate(angles.items()):
        draw.text(
            (24, 70 + 34 * number),
            f"{name.title()}: {angle}",
            font=_font(26),
            fill=hex_colour(name),
        )
    return image


def two_view_frame(
    context: Context, views: dict[str, Context], row: int
) -> Image.Image:
    """Face-on and down the line side by side over the torus tilt traces."""
    frame = Image.new("RGB", VIEW_SIZE, BACKGROUND)
    for column, view in enumerate(views.values()):
        frame.paste(pane(view, row, view.view_label), (column * CLIP_PANE[0], 0))
    plot = tilt.tilt_plot(
        [context.pose.time_s],
        [context],
        events=_events(context),
        window=_window(context),
        cursor=float(context.pose.time_s[row]),
        across=True,
        size=(VIEW_SIZE[0], CLIP_PLOT_PX),
    )
    frame.paste(plot, (0, CLIP_PANE[1]))
    return frame


def capture(
    context: Context,
    out: Path,
    views: Sequence[str] = TILT_VIEWS,
    *,
    suffix: str = "",
    frames: int = 150,
    sheet: bool = True,
) -> list[Path]:
    """Write the tilt plot, the stills of both views, then the synced clip.

    ``frames`` of 0 skips the clip. The plot is written first and the contact
    sheet is refreshed after each representation, so partial output is usable.
    """
    if unknown := [v for v in views if v not in TILT_VIEWS]:
        raise ValueError(f"unknown view(s): {unknown}")
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for mode, stem in (("group_com", "tilt_plot"), ("system_com", "tilt_plot_stacks")):
        path = out / f"{stem}{suffix}.png"
        tilt.tilt_plot(
            [context.pose.time_s],
            [context],
            events=_events(context),
            window=_window(context),
            mode=mode,
        ).save(path)
        written.append(path)
    cameras = tilt.two_views([context], (MAIN_WIDTH, VIEW_SIZE[1]), still=True)[0]
    for name in views:
        for view, seen in cameras.items():
            for event in EVENTS:
                path = out / f"{name}{suffix}_{view}_{event}.png"
                VIEWS[name](seen, context.pose.events[event]).save(path)
                written.append(path)
                logger.info("wrote %s", path.name)
        if sheet:
            contact_sheet(written, columns=3).save(out / "contact_sheet.png")
    if frames:
        panes = tilt.two_views([context], CLIP_PANE)[0]
        rows = np.linspace(0, len(context.pose.time_s) - 1, frames).round()
        path = out / f"two_view{suffix}.mp4"
        with imageio.get_writer(path, fps=30, quality=8, macro_block_size=8) as video:
            for row in rows.astype(int):
                image = two_view_frame(context, panes, int(row))
                video.append_data(np.asarray(image))  # type: ignore[attr-defined]
    return written


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pose", type=Path, help="local dynamics archive (.npz)")
    parser.add_argument("--payload", type=Path, help="local momentum payload (.json)")
    parser.add_argument("--split-payload", type=Path, help="below/above preset")
    parser.add_argument("--frames", type=int, default=150, help="0 skips the clip")
    args = parser.parse_args(argv)
    if bool(args.pose) != bool(args.payload):
        parser.error("--pose and --payload must be given together")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pose = load_pose(args.pose) if args.pose else synthetic_pose()
    payload = load_payload(args.payload) if args.payload else None
    written = capture(Context.build(pose, payload), args.out, frames=args.frames)
    if args.split_payload:
        split = Context.build(pose, load_payload(args.split_payload))
        written += capture(
            split, args.out, suffix="_split", frames=args.frames, sheet=False
        )
    contact_sheet(written, columns=3).save(args.out / "contact_sheet.png")


if __name__ == "__main__":
    main()
