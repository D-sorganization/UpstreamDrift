"""Shared overlay and layout helpers on RGB ``uint8`` images (#18279)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from scripts.showcase_videos.camera import Camera

BACKGROUND = (15, 18, 22)
INK = (242, 244, 247)


def polyline(
    image: np.ndarray,
    view: Camera,
    points: Any,
    colour: tuple[int, int, int],
    thickness: int = 2,
) -> np.ndarray:
    """A copy of ``image`` with the world path drawn through ``view``.

    Segments with an end behind the camera are left out.
    """
    drawn = image.copy()
    pixels, _ = view.project(points)
    for start, end in zip(pixels[:-1], pixels[1:], strict=True):
        if np.isfinite([start, end]).all():
            a, b = (tuple(int(round(v)) for v in p) for p in (start, end))
            cv2.line(drawn, a, b, colour, thickness, cv2.LINE_AA)
    return drawn


def label(image: np.ndarray, text: str, origin: tuple[int, int]) -> np.ndarray:
    """A copy of ``image`` with ``text`` on a dark box at ``origin``."""
    drawn = image.copy()
    scale = max(0.35, image.shape[0] / 1400)
    (width, height), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = origin
    cv2.rectangle(drawn, (x, y), (x + width + 8, y + height + base + 8), BACKGROUND, -1)
    at, font = (x + 4, y + height + 4), cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(drawn, text, at, font, scale, INK, 1, cv2.LINE_AA)
    return drawn


def side_by_side(panes: list[np.ndarray], gap: int = 8) -> np.ndarray:
    """Panes left to right on the background, with an even-sized canvas for H.264."""
    if not panes:
        raise ValueError("at least one pane is required")
    height = max(p.shape[0] for p in panes)
    width = sum(p.shape[1] for p in panes) + gap * (len(panes) - 1)
    canvas = np.full(
        (height + height % 2, width + width % 2, 3), BACKGROUND, dtype=np.uint8
    )
    left = 0
    for pane in panes:
        canvas[: pane.shape[0], left : left + pane.shape[1]] = pane
        left += pane.shape[1] + gap
    return canvas
