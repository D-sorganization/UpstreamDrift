"""One fixed stance frame for every view that places points around the golfer.

X runs from the left foot to the right foot in the horizontal plane, Y points
to the toes and Z is up. The axes are right-handed. The origin is midway
between the feet, and lengths are in metres.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

MIN_WIDTH_M = 0.05
MAX_WIDTH_M = 2.0


@dataclass(frozen=True)
class StanceFrame:
    """Axes fixed at one observed sample. Columns of ``axes`` are X, Y and Z."""

    origin: NDArray[np.float64]
    axes: NDArray[np.float64]
    width_m: float

    def project(self, points: ArrayLike) -> NDArray[np.float64]:
        """Express world points of shape ``(..., 3)`` in this frame. NaN stays NaN."""
        world = np.asarray(points, dtype=float)
        if world.ndim < 1 or world.shape[-1] != 3:
            raise ValueError("Expected XYZ points in metres")
        return np.asarray((world - self.origin) @ self.axes, dtype=float)


def _observed(value: ArrayLike, name: str) -> NDArray[np.float64]:
    """Return one finite XYZ position, or say which one is missing."""
    point = np.asarray(value, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError(f"The stance needs a finite {name} position")
    return point


def stance_frame(
    left_foot: ArrayLike,
    right_foot: ArrayLike,
    *,
    up: ArrayLike = (0.0, 0.0, 1.0),
    toes: tuple[ArrayLike, ArrayLike] | None = None,
    head: ArrayLike | None = None,
) -> StanceFrame:
    """Fix the axes from the feet, and refuse a stance that would mirror a view.

    Swapped feet turn the golfer around and a wrong up axis tips the golfer
    over. Neither shows in the stance width, so pass every reference that the
    recording has. ``None`` means that it has none, and skips that check.

    Args:
        left_foot: Left foot or ankle in world metres.
        right_foot: Right foot or ankle in world metres.
        up: World up direction. Any nonzero length.
        toes: Left and right toe. Each must lie forward of its own foot.
        head: Head position. It must stand over the feet.

    Raises:
        ValueError: If a supplied position is missing, the width is not
            plausible in metres, or a toe or the head is on the wrong side.
    """
    left = _observed(left_foot, "left foot")
    right = _observed(right_foot, "right foot")
    vertical = _observed(up, "up")
    length = float(np.linalg.norm(vertical))
    if length == 0:
        raise ValueError("The up axis needs a direction")
    vertical = vertical / length
    baseline = right - left
    across = baseline - vertical * np.dot(baseline, vertical)
    width = float(np.linalg.norm(across))
    if not MIN_WIDTH_M <= width <= MAX_WIDTH_M:
        raise ValueError("Check stance width, marker units and up axis")
    across = across / width
    forward = np.cross(vertical, across)
    if toes is not None:
        for name, toe, foot in zip(("left", "right"), toes, (left, right), strict=True):
            if np.dot(_observed(toe, f"{name} toe") - foot, forward) <= 0:
                raise ValueError("Check up axis and left/right foot labels")
    origin = (left + right) / 2
    if head is not None:
        _check_head(_observed(head, "head"), (left, right), origin, vertical)
    return StanceFrame(origin, np.column_stack((across, forward, vertical)), width)


def _check_head(
    head: NDArray[np.float64],
    feet: tuple[NDArray[np.float64], NDArray[np.float64]],
    origin: NDArray[np.float64],
    up: NDArray[np.float64],
) -> None:
    """Require the head above both feet, and more above them than beside them."""
    offset = head - origin
    rise = float(np.dot(offset, up))
    aside = float(np.linalg.norm(offset - rise * up))
    above_feet = all(np.dot(head - foot, up) > 0 for foot in feet)
    if not above_feet or rise <= aside:
        raise ValueError("Check the up axis: the head must stand above the feet")
