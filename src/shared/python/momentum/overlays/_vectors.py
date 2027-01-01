"""Small validated vector helpers shared by the overlay modules (SI, world z up)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

UP: FloatArray = np.array([0.0, 0.0, 1.0])
_EPS = 1e-9


def point(value: ArrayLike, name: str) -> FloatArray:
    """Return ``value`` as a finite 3-vector or raise ``ValueError``."""
    array = np.asarray(value, dtype=float)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite 3-vector")
    return array


def unit(value: ArrayLike, name: str) -> FloatArray:
    """Return the unit vector along ``value``; zero length is rejected."""
    array = point(value, name)
    length = float(np.linalg.norm(array))
    if length < _EPS:
        raise ValueError(f"{name} is degenerate (zero length)")
    return array / length


def reject(value: FloatArray, axis: FloatArray, name: str) -> FloatArray:
    """Unit component of ``value`` orthogonal to the unit ``axis``."""
    return unit(value - np.dot(value, axis) * axis, name)


def ring(
    center: ArrayLike, first: ArrayLike, second: ArrayLike, angles: ArrayLike
) -> FloatArray:
    """Points ``center + cos(a) first + sin(a) second`` for each angle."""
    swept = np.asarray(angles, dtype=np.float64)
    points = np.outer(np.cos(swept), np.asarray(first, dtype=np.float64))
    points += np.outer(np.sin(swept), np.asarray(second, dtype=np.float64))
    return np.asarray(np.asarray(center) + points, dtype=np.float64)
