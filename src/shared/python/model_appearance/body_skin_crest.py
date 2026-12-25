"""Chest crest of the skinned golfer's polo: a shield and its mark (#17211).

The repository has the UpstreamDrift logo only as a raster image
(``assets/branding/logo.png``: a robot golfer on a shield), so the crest is a
drawing after it. ``_SHIELD`` is the logo's shield outline read off that image at
ten heights and made symmetric; its top point is behind the golfer's cap and is
extended from the edges beside it. ``_MARK`` is a plain golf flag for the logo's
small one; the golfer is left out, too fine for a crest of this size.

Both pieces are thin solids on the golfer's left chest that follow the shirt's
surface, with its skin weights. The fitted rest space has x forward, y to the
subject's left and z up. Values are in ``attire_settings.json``. Appearance
only; headless.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import Delaunay, cKDTree

from src.shared.python.model_appearance.body_skin_dress import Layer
from src.shared.python.model_appearance.body_skin_mesh import Faces, vertex_normals
from src.shared.python.model_appearance.body_skin_placket import (
    bound_to_shirt,
    closed_slab,
    shirt_front,
)
from src.shared.python.model_appearance.body_skin_trim import (
    Array,
    Trim,
    check_sizes,
    shirt_openings,
)

CREST = ("crest", "crest_mark")
# Outlines in shield widths: across to the golfer's left (the viewer's right) and
# down from the shield's top point, in order round the edge.
_HALF = [(0.36, 0.14), (0.5, 0.23), (0.487, 0.61), (0.47, 0.76), (0.44, 0.91)]
_HALF += [(0.38, 1.06), (0.31, 1.21), (0.19, 1.36)]
_SHIELD = [(0.0, 0.0), *_HALF, (0.0, 1.52), *((-u, v) for u, v in _HALF[::-1])]
_MARK = [(-0.18, 0.3), (0.27, 0.48), (-0.09, 0.66), (-0.09, 1.12), (-0.18, 1.12)]
_MIDDLE = 0.76  # down the shield, in widths: the point placed on the chest
_CELL = 0.00125  # metres between the points of a piece


@dataclass(frozen=True)
class CrestSettings:
    """Crest: sizes and place on the chest in metres, and a colour per piece."""

    shield_rgba: tuple[float, ...]
    mark_rgba: tuple[float, ...]
    width_m: float
    left_m: float
    drop_m: float
    gap_m: float
    thickness_m: float
    mark_gap_m: float

    def __post_init__(self) -> None:
        """Raises ``ValueError`` for a size that is not positive or cannot fit."""
        if self.shield_rgba is None or self.mark_rgba is None:
            raise ValueError("the crest and its mark need a colour each")
        check_sizes(self, "crest")
        if self.thickness_m >= 2.0 * min(self.gap_m, self.mark_gap_m):
            raise ValueError("crest needs thickness_m < 2 gap_m and 2 mark_gap_m")
        if self.inner_edge_m <= 0.0:
            raise ValueError("crest left_m must keep it on the golfer's left chest")

    @property
    def inner_edge_m(self) -> float:
        """Distance of the shield's nearer side from the shirt's midline."""
        return self.left_m - 0.5 * self.width_m

    def rgba(self, name: str) -> tuple[float, ...]:
        """Colour of piece ``name``; raises ``ValueError`` for an unknown one."""
        if name not in CREST:
            raise ValueError(f"unknown crest piece {name!r}; known: {CREST}")
        return self.shield_rgba if name == "crest" else self.mark_rgba


def _inside(points: Array, outline: Array) -> NDArray[np.bool_]:
    """Whether each 2-D point is inside the closed ``outline`` (even-odd rule)."""
    (x, y), (ax, ay) = points.T[:, :, None], outline.T
    bx, by = np.roll(outline, -1, axis=0).T
    rise = np.where(by == ay, 1.0, by - ay)  # a level edge is never crossed
    crossed = ((ay > y) != (by > y)) & (x < ax + (y - ay) * (bx - ax) / rise)
    return np.asarray(crossed.sum(axis=1) % 2 == 1)


def _patch(outline: Array) -> tuple[Array, Faces]:
    """Flat triangle mesh of the area in ``outline``, points about ``_CELL`` apart."""
    rim = []
    for a, b in zip(outline, np.roll(outline, -1, axis=0), strict=True):
        steps = int(np.ceil(np.linalg.norm(b - a) / _CELL))
        rim.append(a + np.arange(steps)[:, None] / steps * (b - a))
    edge = np.vstack(rim)
    spans = [np.arange(low, high, _CELL) for low, high in zip(*_box(edge), strict=True)]
    grid = np.stack(np.meshgrid(*spans), axis=-1).reshape(-1, 2)
    clear = cKDTree(edge).query(grid)[0] > 0.6 * _CELL
    points = np.vstack([edge, grid[clear & _inside(grid, outline)]])
    faces = Delaunay(points).simplices.astype(np.int64)
    corners = points[faces]  # those along a straight side may have no area
    area = 0.5 * np.linalg.det(corners[:, 1:] - corners[:, :1])
    kept = _inside(corners.mean(axis=1), outline) & (area > 1e-3 * _CELL**2)
    return points, faces[kept]


def _box(points: Array) -> tuple[Array, Array]:
    """Least and greatest corner of ``points``."""
    return points.min(axis=0), points.max(axis=0)


def shirt_crest(shirt: Layer, settings: CrestSettings) -> dict[str, Trim]:
    """The ``CREST`` pieces worn on ``shirt``, by name.

    The layer is in the fitted rest pose. The shield's middle is ``left_m`` to
    the golfer's left and ``drop_m`` below the front of the neck edge, and its
    outline is laid out in the shirt's tangent plane there. Postconditions: each
    piece is one closed solid with outward faces, the mark in front of the
    shield; a vertex's weights are the shirt surface's under it. Raises
    ``ValueError`` for a mesh without a shirt's openings or a crest off its front.
    """
    neck = shirt.vertices[shirt_openings(shirt.vertices, shirt.faces)["neck"]]
    height = neck[neck[:, 0].argmax(), 2] - settings.drop_m
    seat = np.array([settings.left_m, height])
    ring = seat + 0.25 * settings.width_m * np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])
    depth = shirt_front(shirt, ring, "crest")
    across, up = (
        np.array([depth[i + 1] - depth[i], *(ring[i + 1] - ring[i])]) for i in (0, 2)
    )
    facing = np.cross(across, up)
    facing = facing / np.linalg.norm(facing)
    side = np.cross([0.0, 0.0, 1.0], facing)
    side = side / np.linalg.norm(side)
    plane = np.stack([side, np.cross(facing, side)])[:, 1:]

    on_top = settings.gap_m + 0.5 * settings.thickness_m + settings.mark_gap_m
    made = {}
    for name, outline, lift in zip(
        CREST, (_SHIELD, _MARK), (settings.gap_m, on_top), strict=True
    ):
        placed = np.array([[u, _MIDDLE - v] for u, v in outline]) * settings.width_m
        flat, faces = _patch(placed)
        at = seat + flat @ plane
        foot = np.column_stack([shirt_front(shirt, at, "crest"), at])
        normal = vertex_normals(foot, faces)
        slab = closed_slab(foot + lift * normal, faces, normal, settings.thickness_m)
        layer, source = bound_to_shirt(shirt, slab, np.vstack([foot, foot]))
        made[name] = Trim(layer, source)
    return made
