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
from numpy.typing import NDArray
from PIL import Image, ImageDraw

from ..core.compare import compare, synthetic_pair, to_wire
from ..geometry import glyphs, style
from ..render import tilt
from ..render.context import Context, hex_colour
from ..render.layout import BACKGROUND, FOREGROUND, VIEW_SIZE, _font, contact_sheet
from ..render.pose import EVENTS, load_pose, synthetic_pose
from ..render.stage import Camera, Stage, fit_camera, render_stage, stage_points
from ..render.tilt_capture import TILT_VIEWS
from ..render.views import _meshes, body_rings
from .data import Pair

logger = logging.getLogger(__name__)

_HALF = VIEW_SIZE[0] // 2
_STILL_PANE = (_HALF, VIEW_SIZE[1] - 80)
# Gap from the golfer's far side to the centre of the side stack.
_STACK_GAP_M = 0.08
_CLIP_PANE = (VIEW_SIZE[0] // 4, 640)
_LINE_PX = 30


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
    limbs = context.limbs(row, opacity=0.4)
    ends = np.array([p for limb in limbs for p in (limb.start, limb.end)])
    reach = float(((ends - (x, y, 0.0)) @ right).max())
    base = np.array([x, y, 0.25])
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
    # Slide the stack until its nearest point just clears the golfer.
    near = min(float(((i.vertices - base) @ right).min()) for i in items)
    shift = (reach - near + _STACK_GAP_M) * right
    items = [replace(i, vertices=i.vertices + shift) for i in items]
    items += body_rings(frame.groups, pair.ring_ref(mode), mode, phase)
    return Stage(limbs, tuple(_meshes(items)))


def _swings(
    pair: Pair,
    seen: Sequence[dict[str, Context]],
    kind: str,
    view: str,
    sample: int,
) -> list[tuple[str, Context, int, Stage]]:
    """Label, view context, row and stage of the subject and the reference."""
    result = []
    originals = (pair.subject, pair.reference)
    for column, (label, original) in enumerate(
        zip(("Subject", "Reference"), originals, strict=True)
    ):
        context = seen[column][view]
        # Pair.row picks the row list by identity, so use the original swing.
        row = pair.row(original, sample)
        result.append((label, context, row, _stage(pair, context, row, kind, sample)))
    return result


def _fits(
    pair: Pair,
    seen: Sequence[dict[str, Context]],
    kind: str,
    view: str,
    size: tuple[int, int],
) -> list[list[Camera]]:
    """Per event and swing: a tight camera, both swings at one scale per event."""
    cameras = [
        [
            fit_camera(
                stage_points(stage),
                context.camera.direction,
                size,
                fill=tilt.STILL_FILL,
            )
            for _, context, _, stage in _swings(
                pair, seen, kind, view, pair.event_sample(event)
            )
        ]
        for event in EVENTS
    ]
    return [
        [replace(c, half_height_m=max(p.half_height_m for p in pairs)) for c in pairs]
        for pairs in cameras
    ]


def _header(mode_groups: int, columns: int) -> int:
    return 92 + _LINE_PX * -(-mode_groups // columns)


def _both(
    pair: Pair,
    seen: Sequence[dict[str, Context]],
    kind: str,
    view: str,
    sample: int,
    size: tuple[int, int],
    cameras: Sequence[Camera] | None = None,
) -> Image.Image:
    """Subject left, reference right, same camera direction and scale.

    Each pane is headed by its ring angles. Without ``cameras`` every swing
    keeps its fixed clip framing.
    """
    image = Image.new("RGB", (2 * size[0], size[1]), BACKGROUND)
    columns = 2 if size[0] >= _HALF else 1
    top = _header(len(pair.groups), columns)
    body = (size[0], size[1] - top)
    mode = "group_com" if kind == "torus" else "system_com"
    swings = _swings(pair, seen, kind, view, sample)
    for column, (label, context, row, stage) in enumerate(swings):
        camera = cameras[column] if cameras else context.camera_for(row, body)
        pane = Image.new("RGB", size, BACKGROUND)
        pane.paste(render_stage(stage, camera=camera, size=body), (0, top))
        draw = ImageDraw.Draw(pane)
        title = f"{label}, {context.view_label}"
        draw.text((24, 44), title, font=_font(32), fill=FOREGROUND)
        angles = tilt.ring_angles(context, row, mode)
        for number, (name, angle) in enumerate(angles.items()):
            line, across = divmod(number, columns)
            draw.text(
                (24 + across * round(size[0] * 0.58), 88 + _LINE_PX * line),
                f"{name.title()}: {angle.replace(' (points down)', ' ↓')}",
                font=_font(24),
                fill=hex_colour(name),
            )
        image.paste(pane, (column * size[0], 0))
    return image


def _still(
    pair: Pair,
    seen: Sequence[dict[str, Context]],
    kind: str,
    view: str,
    sample: int,
    cameras: Sequence[Camera],
) -> Image.Image:
    frame = Image.new("RGB", VIEW_SIZE, BACKGROUND)
    frame.paste(_both(pair, seen, kind, view, sample, _STILL_PANE, cameras), (0, 0))
    mode = "group_com" if kind == "torus" else "system_com"
    draw = ImageDraw.Draw(frame)
    draw.text(
        (24, VIEW_SIZE[1] - 72),
        f"Same camera for both, ring scale: 0.50 m = {pair.ring_ref(mode):.1f} N·m·s. "
        "Angles: ring axis from vertical (↓ points down). Model-derived, estimated.",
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
    # Put both swings on the shared phase axis, every row once (no steps).
    times = [
        _phase_of_rows(pair.phase, picked, len(context.payload.frames))
        for context, picked in zip(contexts, rows, strict=True)
    ]
    window = (
        float(pair.events.index("top")),
        pair.events.index("impact") + 0.5,
    )
    return tilt.tilt_plot(
        times,
        contexts,
        events={name: float(pair.events.index(name)) for name in EVENTS},
        window=window,
        cursor=None if sample is None else float(pair.phase[sample]),
        xlabel="Swing Phase",
        **options,  # type: ignore[arg-type]
    )


def _phase_of_rows(
    phase: NDArray[np.float64], rows: Sequence[int], count: int
) -> NDArray[np.float64]:
    """Swing phase of each of ``count`` rows; ``nan`` outside the aligned span."""
    used, first = np.unique(np.asarray(rows), return_index=True)
    return np.interp(np.arange(count), used, phase[first], left=np.nan, right=np.nan)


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
    written = []
    for mode, stem in (("group_com", "tilt_plot"), ("system_com", "tilt_plot_stacks")):
        path = out / f"{stem}{suffix}.png"
        _plot(pair, None, mode=mode).save(path)
        written.append(path)
    seen = tilt.two_views([pair.reference, pair.subject], _STILL_PANE)[::-1]
    body = (_STILL_PANE[0], _STILL_PANE[1] - _header(len(pair.groups), 2))
    for kind in views:
        for view in tilt.VIEW_TITLES:
            cameras = _fits(pair, seen, kind, view, body)
            for event, fitted in zip(EVENTS, cameras, strict=True):
                path = out / f"{kind}{suffix}_{view}_{event}.png"
                sample = pair.event_sample(event)
                _still(pair, seen, kind, view, sample, fitted).save(path)
                written.append(path)
                logger.info("wrote %s", path.name)
        contact_sheet(written, columns=3).save(out / "contact_sheet.png")
    if frames:
        _clip(pair, out / f"two_view{suffix}.mp4", frames)
    return written


def _clip(pair: Pair, path: Path, frames: int) -> None:
    """Both swings, both views (four golfers) over the torus tilt traces."""
    width, height = _CLIP_PANE
    body = (width, height - _header(len(pair.groups), 1))
    seen = tilt.two_views([pair.reference, pair.subject], body)[::-1]
    samples = np.linspace(0, len(pair.phase) - 1, frames).round().astype(int)
    with imageio.get_writer(path, fps=30, quality=8, macro_block_size=8) as video:
        for sample in samples:
            image = Image.new("RGB", VIEW_SIZE, BACKGROUND)
            for column, view in enumerate(tilt.VIEW_TITLES):
                pane = _both(pair, seen, "torus", view, int(sample), _CLIP_PANE)
                image.paste(pane, (column * _HALF, 0))
            plot = _plot(
                pair,
                int(sample),
                across=True,
                size=(VIEW_SIZE[0], VIEW_SIZE[1] - height),
            )
            image.paste(plot, (0, height))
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
