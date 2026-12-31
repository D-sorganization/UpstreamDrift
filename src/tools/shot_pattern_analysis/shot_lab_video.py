"""Silent Shot Lab feature clips from the actual paired preview (#18170).

Every frame keeps the full-run statistics and assumptions. The landing plot
reveals attempts in order, then holds. The apex chart always shows the full
sorted distributions. Neither chart extrapolates between simulated flights.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib import get_data_path
from matplotlib.ticker import MaxNLocator
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont

from .shot_lab_preview import LabGroup, LabPreview

FPS = 24
FRAME_COUNT = FPS * 8
_SIZE = (1920, 1080)
_INK = "#f1f6fa"
_MUTED = "#afc4d0"
_GRID = "#254357"
_NEUTRAL = "#9db6ff"
_SHAPE = "#4ce4bb"
_GOLD = "#ffce78"
_Draw = ImageDraw.ImageDraw
_Point = tuple[int, int]


@lru_cache(maxsize=32)
def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts" / "ttf" / name), size)


def _text(
    draw: _Draw,
    x: int,
    y: int,
    text: str,
    size: int = 26,
    color: str = _INK,
    *,
    bold: bool = False,
    anchor: str = "lm",
    width: int = 1900,
) -> None:
    font = _font(size, bold)
    while font.getlength(text) > width and size > 18:
        size -= 1
        font = _font(size, bold)
    if font.getlength(text) > width:
        raise ValueError("Shot Lab label exceeds available space")
    draw.text((x, y), text, fill=color, font=font, anchor=anchor)


def _captions(draw: _Draw, result: LabPreview) -> None:
    request = result.request
    s = request.scenario()
    sd = request.spreads
    title = result.groups[-1].label
    heading = "UPSTREAM DRIFT    /    SHOT LAB"
    if request.preset not in ("custom", "neutral"):
        heading += "    /    ILLUSTRATIVE"
    _text(draw, 64, 45, heading, 23, _SHAPE, bold=True, width=735)
    _text(draw, 60, 108, title, 62, bold=True, width=685)
    _text(
        draw,
        1854,
        51,
        "Simulated   ·   Golfer does not adapt   ·   distance unvalidated (#15443)",
        28,
        _GOLD,
        anchor="rm",
    )
    _text(
        draw,
        1854,
        110,
        f"{'Left' if s.left else 'Right'}-handed    /    Seed {request.seed}    /    "
        f"{request.count} attempts per group",
        29,
        anchor="rm",
    )
    draw.line((64, 163, 1856, 163), fill=_GRID, width=2)
    draw.rectangle((0, 846, 1920, 1080), fill="#102b3a")
    for x, title, line1, line2 in (
        (
            65,
            "Assumed variability",
            "Transfer fraction (assumed)",
            f"Alignment {s.alignment_gain:g}   ·   Grip {s.grip_gain:g}",
        ),
        (
            650,
            f"Setup SD ({'on' if request.setup else 'off'})",
            f"Aim {sd.aim_deg:g}°   ·   Alignment {sd.open_deg:g}°",
            f"Grip {sd.strong_deg:g}°   ·   Ball {sd.ball_mm:g} mm",
        ),
        (
            1250,
            f"Residual SD ({'on' if request.residual else 'off'})",
            f"Face {sd.residual_face_deg:g}°   ·   Path {sd.residual_path_deg:g}°",
            f"Toe {sd.strike_toe_mm:g} mm   ·   Height {sd.strike_high_mm:g} mm",
        ),
    ):
        _text(draw, x, 905, title, 29, _SHAPE, bold=True)
        _text(draw, x, 963, line1, 27, width=554)
        _text(draw, x, 1012, line2, 27, width=554)


@dataclass(frozen=True)
class _Axis:
    low: float
    high: float
    start: int
    end: int

    def at(self, value: float) -> int:
        fraction = (value - self.low) / (self.high - self.low)
        return round(self.start + fraction * (self.end - self.start))

    def ticks(self, count: int) -> Iterator[tuple[int, str]]:
        for tick in MaxNLocator(nbins=count).tick_values(self.low, self.high):
            if self.low <= tick <= self.high:
                yield self.at(tick), f"{tick:g}"


def _axis(values: list[float], start: int, end: int) -> _Axis:
    low, high = min(values), max(values)
    margin = max(0.5, (high - low) * 0.09)
    return _Axis(low - margin, high + margin, start, end)


def _color(group: LabGroup, result: LabPreview) -> str:
    return _SHAPE if group is result.groups[-1] else _NEUTRAL


def _profiles(draw: _Draw, result: LabPreview, heights: list[float]) -> None:
    """Show full-run statistics and independently ranked valid apex heights."""
    axis = _axis(heights, 749, 562)
    for y, label in axis.ticks(4):
        draw.line((1295, y, 1850, y), _GRID, 2)
        _text(draw, 1278, y, label, 22, _MUTED, anchor="rm")
    _text(draw, 1210, 518, "Apex by Rank (m)", 30, bold=True)
    _text(draw, 1295, 790, "Lowest", 23, _MUTED)
    _text(draw, 1850, 790, "Highest", 23, _MUTED, anchor="rm")
    for index, group in enumerate(result.groups):
        color = _color(group, result)
        top = 211 + index * 144
        _text(draw, 1210, top, group.label, 32, color, bold=True)
        summary, _, retention = group.summary.partition(" · Retention ")
        if retention:
            _text(draw, 1850, top, "Retention " + retention, 24, color, anchor="rm")
        _text(draw, 1210, top + 44, summary, 24, width=640)
        nominal = group.nominal
        details = (
            f"Start {nominal.start_deg:+.1f}°   ·   Launch {nominal.launch_deg:.1f}°"
            f"   ·   Spin {nominal.spin_rpm:.0f} rpm"
            if nominal
            else f"Nominal contact · {group.delivery.status}"
        )
        _text(draw, 1210, top + 83, details, 23, _MUTED)
        ranked = sorted(f.apex_m for f in group.flights if f is not None)
        if len(ranked) == 1:
            draw.circle((1572, axis.at(ranked[0])), 6, color)
        elif ranked:
            points = [
                (1295 + round(i * 555 / (len(ranked) - 1)), axis.at(h))
                for i, h in enumerate(ranked)
            ]
            draw.line(points, color, 5)


def _background(result: LabPreview) -> tuple[Image.Image, _Axis, _Axis]:
    image = Image.new("RGB", _SIZE, "#081924")
    draw = ImageDraw.Draw(image)
    _captions(draw, result)
    flights = [f for g in result.groups for f in g.flights if f is not None]
    x = _axis([0.0, *(f.right_m for f in flights)], 161, 1120)
    y = _axis([f.forward_m for f in flights], 727, 267)
    _text(draw, 64, 212, "Landing Distribution", 32, bold=True)
    _text(draw, 490, 212, "Forward (m)", 24, _MUTED)
    draw.rounded_rectangle((136, 246, 1144, 747), radius=12, fill="#0e2733")
    for px, label in x.ticks(8):
        draw.line((px, 247, px, 746), _GRID if label != "0" else "#648696", 2)
        _text(draw, px, 772, label, 23, _MUTED, anchor="mm")
    for py, label in y.ticks(6):
        draw.line((137, py, 1143, py), _GRID, 2)
        _text(draw, 120, py, label, 23, _MUTED, anchor="rm")
    _text(draw, 640, 814, "Right of Target (m)", 24, _MUTED, anchor="mm")
    _profiles(draw, result, [f.apex_m for f in flights])
    return image, x, y


def frames(result: LabPreview) -> Iterator[NDArray[np.uint8]]:
    """Stream 1080p RGB frames in paired attempt order, preserving non-contacts."""
    if not result.groups or not any(result.groups[-1].flights):
        raise ValueError("the selected group needs at least one valid flight")
    count = result.request.count
    if any(len(g.flights) != count for g in result.groups):
        raise ValueError("every group must match the displayed attempt count")
    base, x, y = _background(result)
    points = ImageDraw.Draw(base, "RGBA")
    shown = 0
    for frame in range(FRAME_COUNT):
        progress = min(1.0, (frame + 1) / (FPS * 6))
        target = max(1, round(count * progress))
        active: list[tuple[_Point, str]] = []
        for i in range(shown, target):
            for group in result.groups:
                f = group.flights[i]
                if f is not None:
                    center = (x.at(f.right_m), y.at(f.forward_m))
                    color = _color(group, result)
                    points.circle(center, 7, color + "c0")
                    active.append((center, color))
        shown = target
        image = base.copy()
        draw = ImageDraw.Draw(image)
        for center, color in active:
            draw.circle(center, 13, outline=color, width=3)
        _text(draw, 1140, 212, f"Attempt {shown} / {count}", 25, _SHAPE, anchor="rm")
        draw.line((0, 846, round(1919 * progress), 846), _SHAPE, 4)
        yield np.asarray(image)


def encode(result: LabPreview) -> bytes:
    """Return a complete silent H.264 MP4, or fail before exposing partial output."""
    import imageio_ffmpeg
    from src.tools.native_viewer_export.core import imageio_writer

    with TemporaryDirectory(prefix="shot-lab-") as directory:
        path = Path(directory) / "preview.mp4"
        images = frames(result)
        first = next(images)
        writer = imageio_writer(path, FPS)
        try:
            writer.append_data(first)
            for image in images:
                writer.append_data(image)
        finally:
            writer.close()
        if (
            not path.is_file()
            or imageio_ffmpeg.count_frames_and_secs(str(path))[0] != FRAME_COUNT
        ):
            raise OSError("Incomplete Shot Lab video. Check the H.264 encoder.")
        return path.read_bytes()
