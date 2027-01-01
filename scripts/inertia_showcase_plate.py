"""Composition and labels for the paired, verified synthetic iron replay."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from matplotlib import get_data_path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scripts.inertia_showcase_render import Camera, ledger, SEGMENTS, SIZE
from src.shared.python.body_part_viz.inertia_export import InertiaView
from src.shared.python.motion_matching.trunk_motion import TRUNK_MOTION_NOTICE

# Plain MuJoCo output is stamped on every frame (docs/rendering/README.md).
PREVIEW_LABEL = "LIGHTWEIGHT PREVIEW"
INK = "#edf4ff"
MUTED = "#a3b6c9"
MINT = "#65e3c3"
GOLD = "#ffd387"
BASE = "#0b1522"
PANEL = "#101f31"
WIDTH, HEIGHT = 1600, 912


@lru_cache(maxsize=16)
def _font(size: int, bold: bool) -> ImageFont.FreeTypeFont:
    face = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(get_data_path()) / "fonts/ttf" / face), size)


def _marker(draw: ImageDraw.ImageDraw, x: float, y: float, system: bool) -> None:
    if system:
        draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=BASE, outline=GOLD, width=3)
        draw.line((x - 5, y, x + 5, y), fill=GOLD, width=2)
        draw.line((x, y - 5, x, y + 5), fill=GOLD, width=2)
    else:
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=INK, outline=BASE, width=2)


def plate(
    skin: np.ndarray,
    solids: np.ndarray,
    camera: Camera,
    view: InertiaView,
    i: int,
    fps: float,
) -> np.ndarray:
    """Draw matching system COMs, per-solid COMs, scale and source information."""
    doc = view.document
    board = Image.new("RGB", (WIDTH, HEIGHT), BASE)
    draw = ImageDraw.Draw(board)

    def text(
        x: float,
        y: float,
        message: str,
        size: int = 18,
        color: str = INK,
        bold: bool = False,
        anchor: str = "lm",
    ) -> None:
        draw.text((x, y), message, fill=color, font=_font(size, bold), anchor=anchor)

    text(30, 36, "Iron 7   /   Inertia and Appearance", 30, INK, True)
    text(650, 36, "Synthetic Replay", 20, MUTED)
    text(950, 36, "Inertia parity   PASS", 20, MINT, True)
    text(1298, 36, "estimated, unvalidated", 20, GOLD, True)
    draw.line((28, 73, 1572, 73), fill="#304359")
    top = 129
    for offset, pixels, title, subtitle in (
        (0, skin, "01   Skin", "Deprecated Loft Stand-In Mesh"),
        (SIZE, solids, "02   Inertia", "Equivalent Ellipsoids"),
    ):
        text(offset + 30, 103, title, 22, INK, True)
        text(offset + SIZE - 24, 103, subtitle, 17, MUTED, anchor="rm")
        rgb = pixels.copy()
        rgb[~rgb.any(axis=2)] = [16, 31, 49]
        board.paste(Image.fromarray(rgb), (offset, top))
        if offset:
            for x, y in camera.project(view.positions_m[i]):
                _marker(draw, x + offset, y + top, False)
        x, y = camera.project(view.whole_body_com_m[i])
        _marker(draw, x + offset, y + top, True)
        bar = SIZE * 0.25 / camera.span
        draw.line(
            (offset + 32, top + SIZE - 28, offset + 32 + bar, top + SIZE - 28),
            width=3,
            fill=INK,
        )
        text(offset + 32, top + SIZE - 50, "25 cm", 15, MUTED)
    draw.line((SIZE, top, SIZE, top + SIZE), fill="#304359")
    text(1304, 103, "Mass", 22, INK, True)
    text(1570, 103, "kg", 18, MUTED, anchor="rm")
    for j, ((label, mass), (_, color)) in enumerate(
        zip(ledger(view), SEGMENTS.values(), strict=True)
    ):
        y = top + 28 + j * 35
        draw.rounded_rectangle((1305, y - 6, 1317, y + 6), radius=3, fill=color)
        text(1333, y, label, 18)
        text(1570, y, f"{mass:.3f}", 18, INK, anchor="rm")
    draw.line((1304, top + 476, 1570, top + 476), fill="#304359")
    text(1304, top + 508, "System", 20, INK, True)
    text(1570, top + 508, f"{doc['total_mass_kg']:.3f}", 20, MINT, True, "rm")
    text(1304, top + 553, "Centres of Mass", 17, MUTED, True)
    _marker(draw, 1315, top + 586, True)
    text(1338, top + 586, "Body and Club", 17)
    _marker(draw, 1315, top + 618, False)
    text(1338, top + 618, "Individual Solid", 17)
    text(
        30,
        801,
        f"{i / fps:04.2f} s    /    {i + 1:02d} of {len(view.sample_ids)}",
        20,
        MINT,
        True,
    )
    text(320, 801, "Size Shows Inertia per Unit Mass", 19, INK, True)
    text(780, 801, TRUNK_MOTION_NOTICE, 19, GOLD)
    text(1570, 801, PREVIEW_LABEL, 20, GOLD, True, "rm")
    draw.line((30, 834, 1570, 834), fill="#304359", width=3)
    draw.line(
        (30, 834, 30 + 1540 * (i + 1) / len(view.sample_ids), 834), fill=MINT, width=3
    )
    text(30, 872, "Spec SHA-256   " + doc["spec_sha256"], 17, MUTED)
    text(
        1570,
        872,
        f"MuJoCo {doc['engine_version']}   /   {int(fps)} fps",
        17,
        MUTED,
        anchor="rm",
    )
    return np.asarray(board)
