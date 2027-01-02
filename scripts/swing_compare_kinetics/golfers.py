"""Skinned golfer pictures for the comparison videos: one camera for both swings."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pyvista as pv
from PIL import ImageColor

from src.shared.python.momentum.render.golfer import Golfer
from src.shared.python.momentum.render.layout import BACKGROUND
from src.shared.python.momentum.render.stage import (
    Camera,
    Mesh,
    Stage,
    fit_camera,
    render_stage,
    stage_points,
)

PANEL = (440, 426)  # pixels, width by height
# title, view direction (face-on from the ball side, down the line from behind)
VIEWS = (("Face-on", (-1.0, 0.0, 0.08)), ("Down-the-line", (0.0, 1.0, 0.08)))


def _body(golfer: Golfer, frame: float) -> tuple[Mesh, ...]:
    return tuple(Mesh(s.data, s.colour) for s in golfer.surfaces(frame))


def _arrow(tail: np.ndarray, tip: np.ndarray, colour: str) -> tuple[Mesh, ...]:
    length = float(np.linalg.norm(tip - tail))
    if length < 0.02:
        return ()
    axis = (tip - tail) / length
    head = min(0.12, 0.6 * length)
    neck = tip - head * axis
    shaft = pv.Line(tail, neck).tube(radius=0.018)
    cone = pv.Cone(
        center=neck + 0.5 * head * axis,
        direction=axis,
        height=head,
        radius=0.045,
        resolution=24,
    )
    return (Mesh(shaft, colour), Mesh(cone, colour))


class GolferPanels:
    """Pictures of both swings at aligned samples, from shared cameras."""

    def __init__(self, golfers: Sequence[Golfer], frames: Sequence[np.ndarray]) -> None:
        if len(golfers) != 2 or len(frames) != 2:
            raise ValueError("need one golfer and one frame list per swing")
        if len(frames[0]) != len(frames[1]) or not len(frames[0]):
            raise ValueError("frame lists must be non-empty and aligned")
        self.golfers, self.frames = tuple(golfers), tuple(frames)
        self._cameras = tuple(self._fit(direction) for _, direction in VIEWS)
        self._plain: dict[tuple[int, int, int], np.ndarray] = {}

    def _fit(self, direction: tuple[float, float, float]) -> Camera:
        """Frame both golfers over the whole swing: one scale and one centre."""
        samples = np.linspace(0, len(self.frames[0]) - 1, 12).astype(int)
        stages = [
            Stage(meshes=_body(golfer, frames[k]))
            for golfer, frames in zip(self.golfers, self.frames, strict=True)
            for k in samples
        ]
        return fit_camera(stage_points(*stages), direction, PANEL, fill=0.98)

    def image(
        self,
        swing: int,
        view: int,
        sample: int,
        arrow: tuple[np.ndarray, np.ndarray, str] | None = None,
    ) -> np.ndarray:
        """RGB pixels of one swing from one view, with an optional force arrow."""
        key = (swing, view, sample)
        camera = self._cameras[view]
        if key not in self._plain:
            body = _body(self.golfers[swing], self.frames[swing][sample])
            stage = Stage(meshes=body)
            self._plain[key] = np.asarray(
                render_stage(stage, camera=camera, size=PANEL)
            )
        picture = self._plain[key]
        meshes = () if arrow is None else _arrow(*arrow)
        if not meshes:
            return picture
        # Drawn over the golfer: a force at an internal joint stays readable.
        layer = np.asarray(
            render_stage(Stage(meshes=meshes, floor=False), camera=camera, size=PANEL)
        )
        background = np.array(ImageColor.getrgb(BACKGROUND))
        drawn = np.abs(layer.astype(int) - background).max(axis=2) > 6
        return np.where(drawn[..., None], layer, picture)


__all__ = ["PANEL", "VIEWS", "GolferPanels"]
