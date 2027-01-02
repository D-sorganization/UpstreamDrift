"""Opt-in engineering wrist limits (#17982). No changes to model or solver state.

See docs/motion_pipeline/rw3_wrist.md for the frame convention and equations.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.conventions import real_array

Array = NDArray[np.float64]

#: Provenance of the engineering limits below (panel defaults, not a measured ROM).
LIMIT_SOURCE = (
    "Engineering default: panel th_02079bb7e437, merged in #17982 "
    "(not a measured or literature range)"
)
#: Per axis (low, high) degrees; columns are flexion, radial deviation, pronation.
HARD_LIMITS_DEG = ((-70.0, 80.0), (-35.0, 20.0), (-85.0, 80.0))
FREE_LIMITS_DEG = ((-55.0, 65.0), (-28.0, 15.0), (-70.0, 65.0))
COUPLING_COEFFICIENT = 0.6
COUPLED_ONSET_Q = 0.8
_HARD = np.deg2rad(np.array(HARD_LIMITS_DEG).T)
_FREE = np.deg2rad(np.array(FREE_LIMITS_DEG).T)


def hard_limits_rad() -> Array:
    """Copy of the (2,3) hard limits: lower, upper by flexion, deviation, pro."""
    return np.array(_HARD)


@dataclass(frozen=True, slots=True)
class MatcherBox:
    """Degree bounds of the full-body model's two wrist coordinates, either hand.

    ``deviation`` bounds ``*WInputX`` (radial positive) and
    ``flexion_extension`` bounds ``*WInputY`` (extension positive).
    """

    deviation: tuple[float, float]
    flexion_extension: tuple[float, float]


def matcher_box_deg(
    hard_deg: Sequence[Sequence[float]] = HARD_LIMITS_DEG,
) -> MatcherBox:
    """Box of model wrist coordinates inside the flexion and deviation limits.

    With x = ``*WInputX`` and y = ``*WInputY`` the hand turns Rx(x) Rz(y). The
    ISB wrist sequence reads that as radial deviation asin(sin x cos y) and
    flexion -atan(tan y / cos x), the same on both hands. Deviation bounds
    therefore carry over. A sideways wrist reads more flexion than y, so the y
    bounds are drawn in until the worst corner meets the flexion limit, then
    rounded inward to 0.01 degrees.

    ``hard_deg`` starts with the flexion and radial deviation (low, high)
    pairs; later rows are ignored. Holds only where zero coordinates mean a
    straight anatomical hand (``zero_wrists_on_hand_anatomy``, #18390).
    Raises ``ValueError`` unless -90 < low < 0 < high < 90 for both.
    Postcondition: nothing in the box exceeds either axis limit. The coupled
    ellipse is no box: score every frame with :func:`evaluate_rom` as well.
    """
    limits = np.asarray([tuple(pair) for pair in hard_deg[:2]], dtype=float)
    if limits.shape != (2, 2) or not (
        np.all((limits[:, 0] > -90) & (limits[:, 0] < 0))
        and np.all((limits[:, 1] > 0) & (limits[:, 1] < 90))
    ):
        raise ValueError("Expected flexion and deviation limits across zero")
    (flex_low, flex_high), (ulnar, radial) = limits.tolist()
    shrink = math.cos(math.radians(max(-ulnar, radial)))

    def inward(limit: float) -> float:
        y = math.degrees(math.atan(math.tan(math.radians(limit)) * shrink))
        return math.floor(y * 100) / 100

    return MatcherBox((ulnar, radial), (-inward(flex_high), inward(-flex_low)))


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


def _hard_matrix(hard_deg: Sequence[Sequence[float]]) -> Array:
    """Validate (3, 2) (low, high) degree hard limits as (2, 3) radians."""
    hard = np.asarray(hard_deg, dtype=float)
    if (
        hard.shape != (3, 2)
        or not np.isfinite(hard).all()
        or not (np.all(hard[:, 0] < 0.0) and np.all(hard[:, 1] > 0.0))
    ):
        raise ValueError(
            "Expected finite hard limits with low < 0 < high for three axes"
        )
    return np.deg2rad(hard.T)


def _coupled_terms(
    a: Array,
    *,
    hard: Array | None = None,
    coupling: float = COUPLING_COEFFICIENT,
) -> tuple[Array, Array, Array]:
    """Return q and dq/d(flexion), dq/d(radial deviation) for validated angles.

    ``hard`` is the (2, 3) radian limit matrix from :func:`_hard_matrix`;
    ``None`` uses the #17982 engineering defaults.
    """
    if not (math.isfinite(coupling) and abs(coupling) < 2.0):
        raise ValueError("Coupling must be finite with |coupling| < 2")
    limits = _HARD if hard is None else hard
    planar = a[:, :2]
    # Switching denominators abruptly at zero kinks the cross term when the
    # other angle is near its bound. Blend over ±1° with a C2 quintic.
    t = np.clip(0.5 + planar / np.deg2rad(2), 0, 1)
    w = t**3 * (10 - 15 * t + 6 * t**2)
    scale = (1 - w) * -limits[0, :2] + w * limits[1, :2]
    dscale = (limits[1, :2] + limits[0, :2]) * 30 * t**2 * (1 - t) ** 2 / np.deg2rad(2)
    f = planar / scale
    df = (1 - f * dscale) / scale
    q = f[:, 0] ** 2 + f[:, 1] ** 2 + coupling * f[:, 0] * f[:, 1]
    return (
        q,
        (2 * f[:, 0] + coupling * f[:, 1]) * df[:, 0],
        (2 * f[:, 1] + coupling * f[:, 0]) * df[:, 1],
    )


def coupled_ellipse(
    angles_rad: Array,
    *,
    hard_deg: Sequence[Sequence[float]] = HARD_LIMITS_DEG,
    coupling: float = COUPLING_COEFFICIENT,
) -> tuple[Array, Array]:
    """Return coupled q (N,) and gradient dq/d(angle) per radian (N, 3).

    Uses the same sign-blended hard magnitudes as :func:`evaluate_rom`, with
    optional ``hard_deg`` (three (low, high) pairs, low < 0 < high) and
    ``coupling`` overrides for envelope sweeps; defaults are the #17982
    engineering limits. The pronation gradient is zero. Rejects invalid or
    non-principal angles.
    """
    a = _samples(angles_rad, "wrist", (3,))
    if np.any(np.abs(a) > np.pi):
        raise ValueError("Expected principal wrist angles in radians")
    q, dq_flex, dq_dev = _coupled_terms(
        a, hard=_hard_matrix(hard_deg), coupling=coupling
    )
    return q, np.stack((dq_flex, dq_dev, np.zeros_like(dq_flex)), axis=1)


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
    q, _, _ = _coupled_terms(a)
    axis = np.maximum(0, np.abs(a) - free) / (hard - free)
    penalty = (axis**3).sum(axis=1) + (
        np.maximum(0, q - COUPLED_ONSET_Q) / (1 - COUPLED_ONSET_Q)
    ) ** 3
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
