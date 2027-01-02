"""Both swings face-on and down the line at one scale, with tilt traces (#18517).

python -m src.shared.python.momentum.compare_views.tilt --out DIR
    [--comparison JSON --subject-pose NPZ --reference-pose NPZ]
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from ..core.compare import compare, synthetic_pair, to_wire
from ..geometry import glyphs, style
from ..render import tilt
from ..render.context import Context, hex_colour
from ..render.layout import BACKGROUND, FOREGROUND, VIEW_SIZE, _font, contact_sheet
from ..render.pose import EVENTS, load_pose, synthetic_pose
from ..render.stage import Stage, render_stage
from ..render.tilt_capture import CLIP_PANE, TILT_VIEWS
from ..render.views import _meshes, body_rings
from .data import Pair

logger = logging.getLogger(__name__)

_HALF = VIEW_SIZE[0] // 2
_STILL_PANE = (_HALF, VIEW_SIZE[1] - 80)
# Extra room so the side stack stands clear of the golfer, and its offset.
_ZOOM_OUT = 1.2
_STACK_OFFSET_M = 1.3


def _stage(pair: Pair, context: Context, row: int, kind: str, sample: int) -> Stage:
    """Golfer with torus rings, or small body rings beside a tornado/gear stack."""
    frame = context.payload.frames[row]
    phase = 2.0 * np.pi * float(pair.phase[sample])
    if kind == "torus":
        items = []
        for name, group in frame.groups.items():
            items += glyphs.torus_glyph(
                group.angular["group_com"],
                pair.ring_ref("group_com"),
                group.com,
                name,
                phase,
                estimated=group.estimated,
                min_radius=style.MIN_VISIBLE_RADIUS_M,
            )
        return Stage(context.limbs(row, opacity=0.5), tuple(_meshes(items)))
    mode = "system_com"
    x, y, _ = context.camera.focus
    right = tilt.screen_right(context.camera.direction)
    base = np.array([x, y, 0.25]) + _STACK_OFFSET_M * right
    items = glyphs.stack_glyphs(
        frame,
        pair.ring_ref(mode),
        base,
        kind=kind,
        mode=mode,
        order=context.groups,
        spacing=min(0.7, 1.8 / len(frame.groups)),
        phase=phase,
        min_radius=style.MIN_VISIBLE_RADIUS_M,
        whole_h_ref=pair.whole_ref(mode),
    )
    items += body_rings(frame.groups, pair.ring_ref(mode), mode, phase)
    return Stage(context.limbs(row, opacity=0.4), tuple(_meshes(items)))


def _both(
    pair: Pair,
    seen: Sequence[dict[str, Context]],
    kind: str,
    view: str,
    sample: int,
    size: tuple[int, int],
) -> Image.Image:
    """Subject left, reference right, same camera direction and scale."""
    image = Image.new("RGB", (2 * size[0], size[1]), BACKGROUND)
    originals = (pair.subject, pair.reference)
    for column, (label, original) in enumerate(
        zip(("Subject", "Reference"), originals, strict=True)
    ):
        context = seen[column][view]
        # Pair.row picks the row list by identity, so use the original swing.
        row = pair.row(original, sample)
        stage = _stage(pair, context, row, kind, sample)
        camera = context.camera_for(row, size)
        wider = camera.half_height_m * _ZOOM_OUT
        camera = type(camera)(camera.focus, camera.direction, wider)
        if kind != "torus":  # centre between the golfer and the side stack
            x, y, z = camera.focus
            shift = 0.5 * _STACK_OFFSET_M * tilt.screen_right(camera.direction)
            focus = (x + float(shift[0]), y + float(shift[1]), z)
            camera = type(camera)(focus, camera.direction, camera.half_height_m)
        pane = render_stage(stage, camera=camera, size=size)
        ImageDraw.Draw(pane).text(
            (24, 18),
            f"{label}, {context.view_label}",
            font=_font(32),
            fill=FOREGROUND,
        )
        image.paste(pane, (column * size[0], 0))
    draw = ImageDraw.Draw(image)
    for number, name in enumerate(pair.groups):
        draw.text(
            (24, 70 + 34 * number), name.title(), font=_font(24), fill=hex_colour(name)
        )
    return image


def _still(
    pair: Pair,
    seen: Sequence[dict[str, Context]],
    kind: str,
    view: str,
    sample: int,
) -> Image.Image:
    frame = Image.new("RGB", VIEW_SIZE, BACKGROUND)
    frame.paste(_both(pair, seen, kind, view, sample, _STILL_PANE), (0, 0))
    mode = "group_com" if kind == "torus" else "system_com"
    draw = ImageDraw.Draw(frame)
    draw.text(
        (24, VIEW_SIZE[1] - 72),
        f"Same camera and ring scale: 0.50 m = {pair.ring_ref(mode):.1f} N·m·s. "
        "Model-derived, estimated.",
        font=_font(24),
        fill="#ffd166",
    )
    draw.text(
        (24, VIEW_SIZE[1] - 38),
        "  ".join(pair.limits)[:150],
        font=_font(20),
        fill="#ffd166",
    )
    return frame


def _plot(pair: Pair, sample: int | None, **options: object) -> Image.Image:
    contexts = (pair.subject, pair.reference)
    rows = (pair.subject_rows, pair.reference_rows)
    # Put both swings on the shared phase axis.
    aligned = [
        _resampled(context, list(picked))
        for context, picked in zip(contexts, rows, strict=True)
    ]
    return tilt.tilt_plot(
        [pair.phase, pair.phase],
        aligned,
        events={name: float(pair.events.index(name)) for name in EVENTS},
        cursor=None if sample is None else float(pair.phase[sample]),
        xlabel="Swing Phase",
        **options,  # type: ignore[arg-type]
    )


def _resampled(context: Context, rows: list[int]) -> Context:
    """``context`` with its payload frames taken at ``rows``."""
    frames = tuple(context.payload.frames[r] for r in rows)
    return replace(context, payload=replace(context.payload, frames=frames))


def capture(
    pair: Pair,
    out: Path,
    views: Sequence[str] = TILT_VIEWS,
    *,
    suffix: str = "",
    frames: int = 150,
) -> list[Path]:
    """Write the tilt plot, both-swing stills per view and the synced clip."""
    if unknown := [v for v in views if v not in TILT_VIEWS]:
        raise ValueError(f"unknown view(s): {unknown}")
    out.mkdir(parents=True, exist_ok=True)
    plot = out / f"tilt_plot{suffix}.png"
    _plot(pair, None).save(plot)
    written = [plot]
    seen = tilt.two_views([pair.reference, pair.subject], _STILL_PANE)[::-1]
    for kind in views:
        for view in tilt.VIEW_TITLES:
            for event in EVENTS:
                path = out / f"{kind}{suffix}_{view}_{event}.png"
                sample = pair.event_sample(event)
                _still(pair, seen, kind, view, sample).save(path)
                written.append(path)
                logger.info("wrote %s", path.name)
        contact_sheet(written, columns=3).save(out / "contact_sheet.png")
    if frames:
        _clip(pair, out / f"two_view{suffix}.mp4", frames)
    return written


def _clip(pair: Pair, path: Path, frames: int) -> None:
    """Both swings, both views (2x2 golfers) over the torus tilt traces."""
    size = (_HALF // 2, 360)
    seen = tilt.two_views([pair.reference, pair.subject], size)[::-1]
    samples = np.linspace(0, len(pair.phase) - 1, frames).round().astype(int)
    with imageio.get_writer(path, fps=30, quality=8, macro_block_size=8) as video:
        for sample in samples:
            image = Image.new("RGB", VIEW_SIZE, BACKGROUND)
            for column, view in enumerate(tilt.VIEW_TITLES):
                pane = _both(pair, seen, "torus", view, int(sample), size)
                image.paste(pane, (column * _HALF, 0))
            plot = _plot(
                pair,
                int(sample),
                modes=("group_com",),
                size=(VIEW_SIZE[0], CLIP_PANE[1]),
            )
            image.paste(plot, (0, size[1]))
            video.append_data(np.asarray(image))  # type: ignore[attr-defined]


def main(argv: Sequence[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, help="local comparison (.json)")
    parser.add_argument("--subject-pose", type=Path)
    parser.add_argument("--reference-pose", type=Path)
    parser.add_argument("--frames", type=int, default=150, help="0 skips the clip")
    args = parser.parse_args(argv)
    inputs = (args.comparison, args.subject_pose, args.reference_pose)
    if any(inputs) and not all(inputs):
        parser.error("give --comparison, --subject-pose and --reference-pose together")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.comparison:
        wire = json.loads(args.comparison.read_text(encoding="utf-8"))
        subject, reference = map(load_pose, inputs[1:])
    else:
        comparison = compare(*synthetic_pair())
        wire = to_wire(comparison)
        subject = reference = synthetic_pose(len(comparison.subject.frames))
    capture(Pair.build(wire, subject, reference), args.out, frames=args.frames)


if __name__ == "__main__":
    main()
