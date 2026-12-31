"""Opt-in engineering wrist limits (#17982). No changes to model or solver state.

See docs/motion_pipeline/rw3_wrist.md for the frame convention and equations.
"""

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.conventions import real_array

Array = NDArray[np.float64]
# Columns are flexion, radial deviation and pronation. Rows are lower and upper.
_HARD = np.deg2rad([[-70, -35, -85], [80, 20, 80]])
_FREE = np.deg2rad([[-55, -28, -70], [65, 15, 65]])


def hard_limits_rad() -> Array:
    """Copy of the (2,3) hard limits: lower, upper by flexion, deviation, pro."""
    return np.array(_HARD)


@dataclass(frozen=True, slots=True)
class WristRom:
    """Per-frame dimensionless objective, envelope, and independent axis errors."""

    penalty: Array
    q: Array
    axis_excess_deg: Array

    @property
    def violated(self) -> NDArray[np.bool_]:
        """True for hard axis or coupled violations, even inside the box."""
        return (self.q > 1) | (self.axis_excess_deg > 0).any(axis=1)


@dataclass(frozen=True, slots=True)
class WristAudit:
    """Maxima over both hands and every sample. Clubhead errors are diagnostic."""

    frames: int
    max_axis_excess_deg: float
    max_q: float
    max_bushing_m: float
    max_bushing_rad: float
    max_clubhead_mm: float
    max_clubhead_deg: float

    @property
    def max_bushing_mm(self) -> float:
        """Peak bushing translation in millimetres."""
        return 1000 * self.max_bushing_m

    @property
    def max_bushing_deg(self) -> float:
        """Peak bushing rotation in degrees."""
        return float(np.rad2deg(self.max_bushing_rad))

    @property
    def within_limits(self) -> bool:
        """Require zero ROM violations and both bushing bounds."""
        return (
            self.max_axis_excess_deg == 0
            and self.max_q <= 1
            and self.max_bushing_m <= 0.003
            and self.max_bushing_rad <= math.radians(3)
        )


def wrist_array(value: object, name: str) -> Array:
    """Reject missing wrist and trajectory readings before converting to float."""
    if np.ma.is_masked(value):
        raise ValueError(f"Unexpected masked sample in {name}")
    # Validate numeric shape before object conversion can expand cyclic lists.
    numeric = real_array(value, name)
    if not isinstance(value, np.ndarray) and any(
        isinstance(v, (bool, np.bool_)) for v in np.asarray(value, dtype=object).flat
    ):
        raise ValueError(f"Boolean in {name}")
    a = np.asarray(numeric, dtype=float)
    if not a.size or not np.isfinite(a).all():
        raise ValueError(f"Expected finite nonempty {name}")
    return a


def _samples(
    value: Array, name: str, tail: tuple[int, ...], frames: int | None = None
) -> Array:
    """Require nonempty, aligned, finite real arrays with explicit trailing axes."""
    data = wrist_array(value, name)
    if data.ndim != 1 + len(tail) or data.shape[1:] != tail:
        raise ValueError(f"Invalid {name} sample shape")
    if frames is not None and len(data) != frames:
        raise ValueError(f"Unaligned {name} trajectory")
    return data


def evaluate_rom(angles_rad: Array) -> WristRom:
    """Score (N,3) anatomical flexion, radial deviation and pro_sup in radians.

    Positive-part cubes are C2 at each activation threshold. Each axis
    contributes one at its hard bound. Q contributes one at the ellipse.
    """
    a = _samples(angles_rad, "wrist", (3,))
    if np.any(np.abs(a) > np.pi):
        raise ValueError("Expected principal wrist angles in radians")
    hi = a >= 0
    hard = np.where(hi, _HARD[1], -_HARD[0])
    free = np.where(hi, _FREE[1], -_FREE[0])
    # Switching denominators abruptly at zero kinks the cross term when
    # the other angle is near its bound. Blend over ±1° with a C2 quintic.
    planar = a[:, :2]
    t = np.clip(0.5 + planar / np.deg2rad(2), 0, 1)
    w = t**3 * (10 - 15 * t + 6 * t**2)
    scale = (1 - w) * -_HARD[0, :2] + w * _HARD[1, :2]
    f, d = (planar / scale).T
    q = f * f + d * d + 0.6 * f * d
    axis = np.maximum(0, np.abs(a) - free) / (hard - free)
    penalty = (axis**3).sum(axis=1) + (np.maximum(0, q - 0.8) / 0.2) ** 3
    return WristRom(penalty, q, np.rad2deg(np.maximum(0, np.abs(a) - hard)))


def _peak_m(displacement: Array) -> float:
    peak = float(np.max(np.hypot.reduce(displacement, axis=-1)))
    if not np.isfinite(peak * 1000):
        raise ValueError("Displacement exceeds the reporting range")
    return peak


def _peak_rad(rotation: Array) -> float:
    peak = float(np.max(np.abs(rotation)))
    if peak > np.pi:
        raise ValueError("Expected principal rotation errors in radians")
    return peak


def audit_trajectory(
    *,
    left_rad: Array,
    right_rad: Array,
    bushing_m: Array,
    bushing_rad: Array,
    clubhead_error_m: Array,
    clubhead_error_rad: Array,
) -> WristAudit:
    """Audit time-aligned samples without smoothing, clipping or interpolation.

    Each wrist uses evaluate_rom order. Bushing inputs have shape (N,2,3)
    and (N,2), left then right. Clubhead residuals are (N,3) and (N,).
    Translations are Cartesian vectors and rotations are signed angle errors.
    """
    left, right = evaluate_rom(left_rad), evaluate_rom(right_rad)
    n = len(left.q)
    if len(right.q) != n:
        raise ValueError("Unaligned wrist trajectories")
    return WristAudit(
        frames=n,
        max_axis_excess_deg=max(
            float(np.max(r.axis_excess_deg)) for r in (left, right)
        ),
        max_q=max(float(np.max(r.q)) for r in (left, right)),
        max_bushing_m=_peak_m(_samples(bushing_m, "bushing translation", (2, 3), n)),
        max_bushing_rad=_peak_rad(_samples(bushing_rad, "bushing rotation", (2,), n)),
        max_clubhead_mm=1000
        * _peak_m(_samples(clubhead_error_m, "clubhead translation", (3,), n)),
        max_clubhead_deg=float(
            np.rad2deg(
                _peak_rad(_samples(clubhead_error_rad, "clubhead rotation", (), n))
            )
        ),
    )
