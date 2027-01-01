"""Scale-relative URDF/MJCF extent parity (issue #16971).

Half-extent parity passes iff
``abs(a - b) <= EXTENT_PARITY_ATOL_M + EXTENT_PARITY_RTOL * max(a, b)``.
The absolute term is only a floor for near-zero extents; the relative
term keeps float64 roundoff (``eps * extent``) admissible at large
magnitudes, where a bare ``1e-12`` m bound false-rejects parity.
"""

from __future__ import annotations

import math

EXTENT_PARITY_ATOL_M = 1e-12
EXTENT_PARITY_RTOL = 1e-9


class ExtentParityError(ValueError):
    """Extent parity failed, or an extent violated its precondition."""


def _require_extent(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ExtentParityError(
            f"{name} extent must be a real number, got {type(value).__name__}"
        )
    try:
        extent = float(value)
    except (OverflowError, ValueError) as exc:
        raise ExtentParityError(f"{name} extent is not finite: {value!r}") from exc
    if not math.isfinite(extent):
        raise ExtentParityError(f"{name} extent is not finite: {value!r}")
    if extent < 0.0:
        raise ExtentParityError(f"{name} extent must be non-negative: {value!r}")
    return extent


def extents_match(a: float, b: float) -> bool:
    """Return True iff extents ``a`` and ``b`` agree within tolerance.

    Raises:
        ExtentParityError: If either extent is a bool, a wrong type,
            non-finite, or negative, or if the extents disagree by
            more than ``atol + rtol * max(a, b)``.
    """
    left = _require_extent(a, "left")
    right = _require_extent(b, "right")
    tolerance = EXTENT_PARITY_ATOL_M + EXTENT_PARITY_RTOL * max(left, right)
    if abs(left - right) > tolerance:
        raise ExtentParityError(
            f"extent parity mismatch: {left!r} vs {right!r} "
            f"(delta {abs(left - right)!r} > tolerance {tolerance!r})"
        )
    return True
