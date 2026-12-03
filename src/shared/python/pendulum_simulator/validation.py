"""Explicit validation helpers for pendulum simulator public contracts."""

from __future__ import annotations

from typing import Any

import numpy as np


def require(condition: bool, message: str) -> None:
    """Raise ``ValueError`` when a public contract condition is false."""
    if not condition:
        raise ValueError(message)


def require_shape(name: str, value: Any, expected: tuple[int, ...]) -> None:
    """Validate an array-like object's exact shape."""
    actual = getattr(value, "shape", None)
    require(actual == expected, f"{name} shape must be {expected}, got {actual}")


def require_finite_array(name: str, value: np.ndarray) -> None:
    """Validate that an array has only finite values."""
    require(bool(np.all(np.isfinite(value))), f"{name} must be finite")


def require_finite_scalar(name: str, value: float) -> None:
    """Validate that a scalar is finite: NaN, ``+inf`` and ``-inf`` fail (#16143)."""
    require(bool(np.isfinite(value)), f"{name} must be finite, got {value}")


def require_positive(name: str, value: float) -> None:
    """Validate that a scalar is finite and strictly positive."""
    require_finite_scalar(name, value)
    require(value > 0, f"{name} must be positive, got {value}")


def require_non_negative(name: str, value: float) -> None:
    """Validate that a scalar is finite and non-negative."""
    require_finite_scalar(name, value)
    require(value >= 0, f"{name} must be non-negative, got {value}")


def require_saturation_limit(name: str, value: float) -> None:
    """Validate a torque saturation magnitude: positive, or ``+inf`` for unclamped.

    ``+inf`` is the documented "no clamp" sentinel; NaN fails (#16143).
    """
    require(not np.isnan(value), f"{name} must not be NaN")
    require(value > 0, f"{name} must be positive or +inf, got {value}")


def require_dt(dt: float, t_end: float) -> None:
    """Validate a finite output time step against a finite integration horizon."""
    require_finite_scalar("dt", dt)
    require_finite_scalar("t_end", t_end)
    require(0 < dt < t_end, f"dt must be in (0, t_end), got {dt}")
