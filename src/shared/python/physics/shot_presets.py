"""Illustrative fixed-club delivery presets and descriptive retention."""

from collections.abc import Sequence
from math import radians, tan

from .shot_lab import Flight, Scenario


def preset(name: str, *, left: bool = False) -> Scenario:
    """Change dynamic loft, never club mass or speed. All gains are assumed."""
    if name in ("fade", "draw"):
        sign = 1 if name == "fade" else -1
        return Scenario(
            left=left,
            open_deg=sign * 8,
            strong_deg=-sign * 6,
            alignment_gain=0.5,
            grip_gain=0.5,
        )
    lofts = {"low": 9, "neutral": 12, "high": 15}
    if name not in lofts:
        raise ValueError("unknown Shot Lab preset")
    return Scenario(left=left, loft_deg=lofts[name])


def retention(
    name: str,
    shots: Sequence[Flight | None],
    *,
    neutral: Flight | None = None,
    left: bool = False,
) -> float:
    """Fraction retaining direction or apex ordering, including misses in N."""
    if not shots:
        raise ValueError("retention requires shots")
    valid = [shot for shot in shots if shot is not None]
    if name in ("fade", "draw"):
        side = preset(name, left=left).side * (1 if name == "fade" else -1)
        count = sum(
            1
            for f in valid
            if side * f.start_deg < 0
            and side * (f.right_m - f.forward_m * tan(radians(f.start_deg))) > 0
        )
    elif name in ("low", "high") and neutral is not None:
        direction = 1 if name == "high" else -1
        count = sum(1 for f in valid if direction * (f.apex_m - neutral.apex_m) > 0)
    else:
        raise ValueError("expected shape preset and neutral reference for height")
    return count / len(shots)
