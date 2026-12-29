"""Validate JSON detector values while their original types are still available."""

from __future__ import annotations

import math

from ..contracts import Keypoint


def _number(raw: object, field: str) -> float:
    """Accept only JSON numbers that are finite as pipeline floats."""
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"Detector {field} must be a number")
    try:
        value = float(raw)
    except OverflowError as exc:
        raise ValueError(f"Detector {field} is too large") from exc
    if not math.isfinite(value):
        raise ValueError(f"Detector {field} must be finite")
    return value


def detector_keypoint(
    x: object,
    y: object,
    confidence: object = 1.0,
    *,
    z: object = None,
    name: str | None = None,
) -> Keypoint:
    """Check raw coordinates and let Keypoint enforce the unit confidence interval."""
    return Keypoint(
        x=_number(x, "x coordinate"),
        y=_number(y, "y coordinate"),
        z=None if z is None else _number(z, "z coordinate"),
        confidence=_number(confidence, "confidence"),
        name=name,
    )


def flat_keypoints(values: list[object]) -> list[Keypoint]:
    """Read complete x, y, score triples in order, ignoring an incomplete tail."""
    return [
        detector_keypoint(values[i], values[i + 1], values[i + 2])
        for i in range(0, len(values) - 2, 3)
    ]
