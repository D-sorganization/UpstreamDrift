"""Registry of per-feature golfer videos (#18279).

A new video is one function of a sample plus one ``Video`` entry.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from scripts.showcase_videos import draw
from scripts.showcase_videos.camera import Camera

TITLES = {"fo": "Face-on", "dtl": "Down the Line"}
BALL_COLOUR = (255, 206, 46)


@dataclass(frozen=True)
class Sample:
    """One output sample: pane images and cameras, and the ball path so far."""

    panes: dict[str, np.ndarray]
    cameras: dict[str, Camera]
    ball_path: list[Any]


@dataclass(frozen=True)
class Video:
    """A named feature video."""

    title: str
    compose: Callable[[Sample], np.ndarray]


def _views(sample: Sample) -> np.ndarray:
    panes = [draw.label(sample.panes[n], TITLES[n], (6, 6)) for n in sample.panes]
    return draw.side_by_side(panes)


def _ball_path(sample: Sample) -> np.ndarray:
    panes = []
    for name, image in sample.panes.items():
        traced = draw.polyline(
            image, sample.cameras[name], sample.ball_path, BALL_COLOUR
        )
        panes.append(draw.label(traced, f"{TITLES[name]}: Ball Path (Assumed)", (6, 6)))
    return draw.side_by_side(panes)


VIDEOS = {
    "views": Video("Golfer From Both Views", _views),
    "ball-path": Video("Ball Path Projected on Both Views", _ball_path),
}
