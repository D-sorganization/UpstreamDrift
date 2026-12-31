"""Place the Video 09 recoil inset clear of the clubhead and flex curves.

All coordinates are pixels in the 3D pane, origin top-left, boxes as
``(x0, y0, x1, y1)``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Box = tuple[float, float, float, float]
Polyline = Sequence[Sequence[float]] | np.ndarray

_EDGE = 18
_GAP = 12


def inset_alpha(ms: float, tb: float) -> float:
    """Return inset opacity at ``ms`` from impact and ball time ``tb`` (s).

    Postcondition: the result is 0 (not drawn) or lies in (0.02, 1].
    """
    if ms < -110.0 or tb > 0.20:
        return 0.0
    fade_in = min(1.0, (ms + 110.0) / 35.0)
    fade_out = 1.0 if tb <= 0.06 else max(0.0, 1.0 - (tb - 0.06) / 0.14)
    alpha = fade_in * fade_out
    return alpha if alpha > 0.02 else 0.0


def _segment_hits(a: np.ndarray, b: np.ndarray, box: Box) -> bool:
    """Liang-Barsky test of segment ``a``-``b`` against a closed box."""
    enter, leave = 0.0, 1.0
    for axis in (0, 1):
        step = b[axis] - a[axis]
        low, high = box[axis] - a[axis], box[axis + 2] - a[axis]
        if step == 0:
            if low > 0 or high < 0:
                return False
            continue
        near, far = sorted((low / step, high / step))
        enter, leave = max(enter, near), min(leave, far)
    return bool(enter <= leave)


def overlaps(
    rect: Box,
    *,
    boxes: Sequence[Box],
    polylines: Sequence[Polyline],
    margin: float = 0.0,
) -> bool:
    """Return whether ``rect``, grown by ``margin``, touches any obstacle.

    Raises ``ValueError`` on non-finite coordinates, which would otherwise
    silently count as clear.
    """
    x0, y0, x1, y1 = rect
    grown = (x0 - margin, y0 - margin, x1 + margin, y1 + margin)
    lines = [np.asarray(line, dtype=float) for line in polylines]
    solid = np.asarray(boxes, dtype=float)
    if not all(np.isfinite(a).all() for a in (*lines, solid, np.asarray(grown))):
        raise ValueError("obstacle coordinates must be finite")
    for bx0, by0, bx1, by1 in solid.reshape(-1, 4):
        if bx0 <= grown[2] and bx1 >= grown[0] and by0 <= grown[3] and by1 >= grown[1]:
            return True
    return any(
        _segment_hits(a, b, grown)
        for line in lines
        for a, b in zip(line[:-1], line[1:], strict=True)
    )


def place_inset(
    pane: tuple[int, int],
    size: tuple[int, int],
    *,
    boxes: Sequence[Box],
    polylines: Sequence[Polyline],
    reserved: Sequence[Box],
    margin: float = 8.0,
) -> tuple[int, int, int, int]:
    """Choose one inset rectangle that is clear for the whole sequence.

    Pass the obstacles of *every* frame that draws the inset, so the inset
    never jumps. ``reserved`` holds the legend and badge. Corners are tried
    in order: bottom-left, bottom-right, top-right, top-left; the top corners
    sit below the reserved strip.

    Postcondition: the rectangle lies inside the pane and touches no obstacle.
    Raises ``ValueError`` if no corner qualifies; the inset is never dropped.
    """
    (pane_w, pane_h), (width, height) = pane, size
    top = int(max((box[3] for box in reserved), default=_EDGE - _GAP)) + _GAP
    right, bottom = pane_w - _EDGE - width, pane_h - _EDGE - height
    if width <= 0 or height <= 0 or right < 0 or bottom < 0 or top > pane_h - height:
        raise ValueError("inset size does not fit inside the pane")
    for x, y in ((_EDGE, bottom), (right, bottom), (right, top), (_EDGE, top)):
        rect = (x, y, x + width, y + height)
        if not overlaps(
            rect, boxes=boxes, polylines=polylines, margin=margin
        ) and not overlaps(rect, boxes=reserved, polylines=[]):
            return rect
    raise ValueError("no clear inset position")
