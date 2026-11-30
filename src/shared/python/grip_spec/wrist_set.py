"""Bounded, roll-independent wrist-set prior (gamma) (#16113, HRG-GB PR-1).

Wrist set tilts the shaft; grip strength turns the shaft. The two must live on
perpendicular axes or one swallows the other, which is exactly what happened in
#13757: :class:`motion_matching.grip_contract.HandAngles` accepts ``gamma_deg``
anywhere in (-180, 180), and :mod:`anatomical_angles.hand_frame` applies it *about
the shaft axis* — the same degree of freedom as shaft roll. A fit short of roll
could therefore always be closed by inflating gamma, and the residual came out
reported as 80-92 deg of "wrist-set drift": roll leaking into the one angle that
must never carry it.

Both halves are fixed independently here. :class:`WristSetPrior` bounds gamma inside
an anatomical band so a roll-sized number is not representable as a wrist set, and
:func:`measure_wrist_set_deg` reads gamma off the *tilt of the shaft*, which no
shaft rotation can produce — so the reading is provably invariant under any roll
applied ahead of the set.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from src.shared.python.contracts import require

#: Address shaft axis: ``+y`` down the shaft toward the clubhead.
SHAFT_AXIS_UNIT: Final[tuple[float, float, float]] = (0.0, 1.0, 0.0)

#: Wrist flexion/extension axis: across the knuckles, transverse to the shaft.
#: A set declared about any other axis is refused.
WRIST_SET_AXIS_UNIT: Final[tuple[float, float, float]] = (1.0, 0.0, 0.0)

#: Kapandji (2006) vol. 1 wrist deviation: roughly 25 deg radial, 40 deg ulnar. A
#: "set" beyond this band is not a wrist posture but a mis-labelled shaft roll.
ANATOMICAL_WRIST_SET_RANGE_DEG: Final[tuple[float, float]] = (-45.0, 45.0)

#: Largest misalignment from perpendicular still accepted as a wrist-set axis.
TRANSVERSAL_TOLERANCE_DEG: Final[float] = 1.0

#: Ceiling on the half-width, so the set channel stays narrower than the roll
#: ladder it must not be able to imitate.
MAX_WRIST_SET_HALF_WIDTH_DEG: Final[float] = 30.0


def _real(value: float, name: str) -> float:
    """DbC: a finite real number, refusing ``bool`` and any non-numeric input."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        msg = f"{name} must be a real number, got {value!r}"
        raise TypeError(msg)
    number = float(value)
    require(math.isfinite(number), f"{name} must be finite, got {number}")
    return number


def _unit(axis: npt.ArrayLike, name: str) -> npt.NDArray[np.float64]:
    """DbC: normalise a 3-vector, refusing a wrong shape or a zero vector."""
    vector = np.asarray(axis, dtype=float)
    require(
        vector.shape == (3,), f"{name} must be a 3-vector, got shape {vector.shape}"
    )
    norm = float(np.linalg.norm(vector))
    require(norm > 1e-12, f"{name} must not be a zero vector")
    return vector / norm


def _require_rotation(rotation: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """DbC: a proper 3x3 rotation matrix."""
    matrix = np.asarray(rotation, dtype=float)
    require(matrix.shape == (3, 3), f"rotation must be 3x3, got shape {matrix.shape}")
    require(
        np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-9),
        "rotation must be orthonormal",
    )
    require(
        math.isclose(float(np.linalg.det(matrix)), 1.0, abs_tol=1e-9),
        "rotation must be proper (det = +1)",
    )
    return matrix


def rotation_about_axis(
    axis: npt.ArrayLike, angle_deg: float
) -> npt.NDArray[np.float64]:
    """Rodrigues rotation of *angle_deg* about *axis* (any length)."""
    unit = _unit(axis, "axis")
    theta = math.radians(_real(angle_deg, "angle_deg"))
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    kx, ky, kz = (float(component) for component in unit)
    outer = np.array(
        [
            [kx * kx, kx * ky, kx * kz],
            [kx * ky, ky * ky, ky * kz],
            [kx * kz, ky * kz, kz * kz],
        ]
    )
    skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]])
    return cos_t * np.eye(3) + (1.0 - cos_t) * outer + sin_t * skew


def require_transverse_wrist_axis(
    *,
    shaft_axis: npt.ArrayLike = SHAFT_AXIS_UNIT,
    wrist_axis: npt.ArrayLike = WRIST_SET_AXIS_UNIT,
) -> None:
    """Refuse a wrist-set axis that is not transverse to the shaft.

    A set applied about the shaft axis is the same degree of freedom as grip
    strength and would absorb any roll residual silently. That is the #13757
    convention, and it is rejected on construction rather than corrected in a fit.
    """
    shaft = _unit(shaft_axis, "shaft_axis")
    wrist = _unit(wrist_axis, "wrist_axis")
    # acos(|dot|) is 0 deg for parallel axes and 90 deg for transverse ones, so
    # transversality is a *lower* bound on that angle.
    transverse = math.degrees(math.acos(min(abs(float(np.dot(shaft, wrist))), 1.0)))
    require(
        transverse >= 90.0 - TRANSVERSAL_TOLERANCE_DEG,
        "wrist-set axis must be transverse to the shaft axis: it is only "
        f"{transverse:.3f} deg from parallel, so it would absorb shaft roll",
        round(transverse, 6),
    )


@dataclass(frozen=True)
class WristSetPrior:
    """Uniform prior bounding the wrist set one hand may carry."""

    mean_deg: float
    half_width_deg: float

    def __post_init__(self) -> None:
        """DbC: finite centre, positive bounded width, anatomically contained band."""
        mean = _real(self.mean_deg, "mean_deg")
        half = _real(self.half_width_deg, "half_width_deg")
        require(half > 0.0, f"half_width_deg must be positive, got {half}")
        require(
            half <= MAX_WRIST_SET_HALF_WIDTH_DEG,
            f"half_width_deg {half} exceeds the independent-set budget "
            f"{MAX_WRIST_SET_HALF_WIDTH_DEG}",
        )
        band_low, band_high = ANATOMICAL_WRIST_SET_RANGE_DEG
        low, high = self.bounds_deg
        require(
            band_low <= low and high <= band_high,
            f"wrist-set band [{low}, {high}] deg leaves the anatomical range "
            f"[{band_low}, {band_high}] deg",
        )
        object.__setattr__(self, "mean_deg", mean)
        object.__setattr__(self, "half_width_deg", half)

    @property
    def bounds_deg(self) -> tuple[float, float]:
        """Inclusive (low, high) limits a resolved set must lie inside."""
        return (
            self.mean_deg - self.half_width_deg,
            self.mean_deg + self.half_width_deg,
        )

    def contains(self, gamma_deg: float) -> bool:
        """Whether one set value is admissible under this prior."""
        low, high = self.bounds_deg
        return low <= _real(gamma_deg, "gamma_deg") <= high


#: Neutral set, bounded well inside the anatomical band so no roll-sized residual
#: can be hidden in gamma.
DEFAULT_WRIST_SET_PRIOR: Final[WristSetPrior] = WristSetPrior(
    mean_deg=0.0, half_width_deg=25.0
)


def resolve_wrist_set_deg(
    requested_deg: float, *, prior: WristSetPrior = DEFAULT_WRIST_SET_PRIOR
) -> float:
    """Clamp a requested wrist set into *prior*, refusing a non-finite request."""
    value = _real(requested_deg, "requested_deg")
    low, high = prior.bounds_deg
    return min(max(value, low), high)


def measure_wrist_set_deg(
    rotation: npt.ArrayLike,
    *,
    shaft_axis: npt.ArrayLike = SHAFT_AXIS_UNIT,
    wrist_axis: npt.ArrayLike = WRIST_SET_AXIS_UNIT,
) -> float:
    """Wrist set implied by *rotation*, in degrees, with shaft roll projected out.

    The set tilts the shaft, so it is read as the angle the rotated shaft makes with
    the un-rotated one, signed about ``wrist_axis``. A shaft rotation leaves that
    angle at zero by construction, which is the sense in which the measurement cannot
    absorb roll: ``measure_wrist_set_deg(roll @ set) == set`` for every roll.
    """
    require_transverse_wrist_axis(shaft_axis=shaft_axis, wrist_axis=wrist_axis)
    matrix = _require_rotation(rotation)
    shaft = _unit(shaft_axis, "shaft_axis")
    sense = _unit(np.cross(shaft, _unit(wrist_axis, "wrist_axis")), "shaft x wrist")
    # Pull the shaft back through the rotation: the roll component annihilates.
    tilted = matrix.T @ shaft
    return math.degrees(
        math.atan2(float(np.dot(tilted, sense)), float(np.dot(tilted, shaft)))
    )
