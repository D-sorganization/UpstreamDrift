"""Fit the constant hand-to-club rotation from a matched swing (MM-2, #10104).

The capture carries no hand markers, so the golfer's hand frame is observed
only through the club. The wrist coordinates of the anthropometric models
(forearm pronation ``Rz`` about the forearm, then wrist cock ``Rx`` and
flexion ``Rz`` about the wrist base) therefore depend on one unobserved
constant: the rotation of the hand relative to the wrist follower frame
(``child_to_follower`` of the wrist joint). If that constant is wrong, the
cock coordinate absorbs motion that belongs to flexion and pronation and the
matched swing leaves the human ranges although the golfer never did.

This module fits that constant. For every frame of an unbounded match the
rotation from the proximal forearm to the hand (or club) body is known;
``wrist_angles`` decomposes it exactly into the three coordinates, and
``fit_grip_rotation`` searches the constant rotation ``E`` that, composed on
the follower side of the wrist joint, minimises the coordinate excursions
beyond the human ranges over the whole swing. The fitted rotation is applied
to the document by the builder (``grip_rotation_deg``), so it never enters the
equations of motion as a constraint: the wrist joints keep their two free
coordinates and only the hand's resting orientation on them changes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching._geodesic import (
    quaternion_geodesic_angles,
    rotmat_to_quaternion,
)

Array: TypeAlias = NDArray[np.float64]

#: Default per-hand neutral extrinsic x-y-z Euler triples (HRG-GR1 / HRG-HX1):
#: left/lead hand is ``(-75.0, 0.0, 0.0)`` (``M_{0,L} = R_x(-50 deg)``);
#: right/trail hand is the mirrored neutral ``(75.0, 0.0, 180.0)``
#: (``M_{0,R} = R_x(-50 deg) R_z(180 deg)``).
_DEFAULT_NEUTRAL_EULER_BY_SIDE_DEG: dict[str, tuple[float, float, float]] = {
    "L": (-75.0, 0.0, 0.0),
    "lead": (-75.0, 0.0, 0.0),
    "R": (75.0, 0.0, 180.0),
    "trail": (75.0, 0.0, 180.0),
}


#: Wrist chain after the pronation joint: ``Rz(pronation) @ base @ Rx(cock) @
#: Rz(flexion)``. With the anthropometric wrist base (``base.T @ z == -y``) the
#: chain is the intrinsic ``Y X Z`` Euler sequence with the first angle negated.
#: On a mirrored arm (``arm_mirror``, #14746) the forearm and wrist joint frames
#: both carry a half turn about x: the forearm turns by ``Rz(-pronation)`` and
#: ``base.T @ z == +y``. The two sign changes cancel in ``base.T @ relative``,
#: so the same sequence holds. ``wrist_base`` must come from a document whose
#: forearm joint is mirrored together with the wrist, as ``arm_mirror`` does.
WRIST_BASE_AXIS = np.array([0.0, -1.0, 0.0])
_EULER: Literal["YXZ"] = "YXZ"
#: Receipt keys of the ``FInput``, ``WInputX``, ``WInputY`` coordinates. They
#: name the axis, not the positive sense: in the current mirrored models the
#: coordinates grow with supination, radial deviation and extension on both
#: sides (``coordinate_sign_map``, #18293).
ANGLE_NAMES = ("pronation", "cock", "flexion")

#: Relative tolerance for the SO(3) membership check on input rotations.
_ROTATION_RTOL = 1e-6
_ROTATION_ATOL = 1e-6


def _numeric_array(value: object, name: str) -> Array:
    """``value`` as a float array, rejecting bool/str/complex/object input.

    ``np.asarray(..., dtype=float)`` silently coerces booleans, numeric
    strings and ``None``-free object arrays, so the dtype kind is checked
    before conversion: only real integer/float data is numeric input here.
    """
    if isinstance(value, (list, tuple)):
        # np.asarray promotes [True, 0.0] to float64, hiding the bool; an
        # object view keeps per-element types so bool/str/None are caught.
        leaves = np.asarray(value, dtype=object).flat
        if any(
            isinstance(leaf, bool)
            or not isinstance(leaf, (int, float, np.integer, np.floating))
            for leaf in leaves
        ):
            raise ValueError(f"{name} must be a numeric array")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if raw.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a numeric array, got dtype {raw.dtype}")
    try:
        return np.asarray(raw, dtype=float)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a numeric array") from exc


def _finite_array(value: object, name: str) -> Array:
    """Numeric array with every entry finite (no NaN/inf)."""
    arr = _numeric_array(value, name)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite (no NaN or inf)")
    return arr


def _require_rotations(m: Array, name: str) -> None:
    """Require each trailing 3x3 matrix to be a proper rotation."""
    gram = m @ np.swapaxes(m, -1, -2)
    if not np.allclose(gram, np.eye(3), rtol=_ROTATION_RTOL, atol=_ROTATION_ATOL):
        raise ValueError(f"{name} must be rotations (orthonormal)")
    if not np.allclose(np.linalg.det(m), 1.0, rtol=_ROTATION_RTOL, atol=_ROTATION_ATOL):
        raise ValueError(f"{name} must be proper rotations (determinant +1)")


def _checked_float(
    value: int | float | np.integer | np.floating, message: str
) -> float:
    """``float(value)`` with overflow mapped to ``ValueError(message)``."""
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc


def _positive_finite_float(value: object, name: str) -> float:
    message = f"{name} must be a finite positive float, got {value!r}"
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(message)
    result = _checked_float(value, message)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(message)
    return result


def _validated_ranges(ranges_deg: object, name: str = "ranges_deg") -> Array:
    """(coordinates, 2) finite range array with low < high per coordinate."""
    r = _finite_array(ranges_deg, name)
    if r.ndim != 2 or r.shape[1] != 2 or r.shape[0] == 0:
        raise ValueError(f"{name} must be (coordinates, 2) with low < high")
    if (r[:, 0] >= r[:, 1]).any():
        raise ValueError(f"{name} must be (coordinates, 2) with low < high")
    return r


def _matrices(relative: Array) -> Array:
    m = _finite_array(relative, "relative rotations")
    if m.ndim != 3 or m.shape[1:] != (3, 3) or m.shape[0] == 0:
        raise ValueError("relative must be a non-empty stack of 3x3 rotations")
    _require_rotations(m, "relative rotations")
    return m


def _base(wrist_base: Array) -> Array:
    b = _finite_array(wrist_base, "wrist_base")
    if b.shape != (3, 3) or not np.allclose(b @ b.T, np.eye(3), atol=1e-9):
        raise ValueError("wrist_base must be a 3x3 rotation")
    if not np.allclose(np.linalg.det(b), 1.0, atol=1e-9):
        raise ValueError("wrist_base must be a proper rotation (determinant +1)")
    axis = b.T @ np.array([0.0, 0.0, 1.0])
    if not any(np.allclose(axis, s * WRIST_BASE_AXIS, atol=1e-9) for s in (1, -1)):
        raise ValueError("wrist_base must carry the forearm axis to -y or +y")
    return b


def grip_rotation(euler_deg: Sequence[float] | Array) -> Array:
    """Constant follower-side rotation from extrinsic x-y-z angles in degrees."""
    e = _finite_array(euler_deg, "euler_deg")
    if e.shape != (3,):
        raise ValueError("euler_deg must be three finite angles")
    return np.asarray(Rotation.from_euler("xyz", e, degrees=True).as_matrix())


def compose_rotation_deg(
    base_deg: Sequence[float] | Array, correction_deg: Sequence[float] | Array
) -> tuple[float, float, float]:
    """Extrinsic x-y-z degrees of ``G(base) @ G(correction)``.

    A fit made on a document that already carries ``base_deg`` yields a
    correction; this is the total to record in the document. Postcondition:
    ``grip_rotation(result)`` equals the matrix product to rounding.
    """
    total = grip_rotation(base_deg) @ grip_rotation(correction_deg)
    x, y, z = Rotation.from_matrix(total).as_euler("xyz", degrees=True)
    return (float(x), float(y), float(z))


def _count(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return int(value)


def weighted_frames(
    stack: Array,
    impact_frame: int | None = None,
    *,
    window_frames: int = 0,
    window_weight: int = 0,
    address_frames: int = 0,
    address_weight: int = 0,
) -> Array:
    """The fit input of one run: the whole stack once, plus the
    ``window_frames`` frames before ``impact_frame`` repeated ``window_weight``
    times, plus the first ``address_frames`` frames repeated
    ``address_weight`` times (concatenated along axis 0).

    Repetition weights the squared excess of those frames in the fit. With
    all weights zero the stack is returned unchanged. Raises ``ValueError``
    for negative or non-integer counts, a missing or out-of-range
    ``impact_frame`` when the window is active, or ``address_frames`` beyond
    the stack.
    """
    m = _finite_array(stack, "stack")
    n_window = _count(window_frames, "window_frames")
    w_window = _count(window_weight, "window_weight")
    n_address = _count(address_frames, "address_frames")
    w_address = _count(address_weight, "address_weight")
    parts = [m]
    if n_window * w_window > 0:
        if (
            impact_frame is None
            or isinstance(impact_frame, bool)
            or not isinstance(impact_frame, (int, np.integer))
            or not n_window <= impact_frame <= len(m)
        ):
            raise ValueError(
                f"impact_frame must satisfy window_frames ({n_window}) <= "
                f"impact_frame <= {len(m)}, got {impact_frame!r}"
            )
        parts += [m[impact_frame - n_window : impact_frame]] * w_window
    if n_address > len(m):
        raise ValueError(
            f"address_frames ({n_address}) exceeds the {len(m)} frames given"
        )
    if n_address * w_address > 0:
        parts += [m[:n_address]] * w_address
    return np.concatenate(parts, axis=0)


def wrist_angles(relative: Array, wrist_base: Array) -> Array:
    """Exact (pronation, cock, flexion) in radians, shape (frames, 3), such
    that ``Rz(p) @ wrist_base @ Rx(c) @ Rz(f)`` equals each relative rotation
    (``Rz(-p)`` on a mirrored arm, see :data:`WRIST_BASE_AXIS`). The cock angle
    is always within +/-90 degrees; the equal rotation ``(p + 180, 180 - c,
    f + 180)`` is never returned.
    """
    m = _matrices(relative)
    b = _base(wrist_base)
    euler = Rotation.from_matrix(b.T @ m).as_euler(_EULER)
    angles = np.asarray(euler, dtype=float)
    angles[:, 0] = -angles[:, 0]
    return angles


def wrist_rotation(angles: Array, wrist_base: Array) -> Array:
    """Inverse of :func:`wrist_angles`: relative rotations from angles (rad)."""
    a = _finite_array(angles, "angles")
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError("angles must be (frames, 3)")
    b = _base(wrist_base)
    euler = a.copy()
    euler[:, 0] = -euler[:, 0]
    return np.asarray(b @ Rotation.from_euler(_EULER, euler).as_matrix())


def excess_deg(
    angles_deg: Array, ranges_deg: Sequence[Sequence[float]] | Array
) -> Array:
    """Degrees beyond each coordinate's (low, high) range, zero inside."""
    a = _finite_array(angles_deg, "angles_deg")
    r = _validated_ranges(ranges_deg)
    if a.ndim != 2 or r.shape != (a.shape[1], 2):
        raise ValueError("ranges must be (coordinates, 2) with low < high")
    return np.maximum(0.0, np.maximum(r[:, 0] - a, a - r[:, 1]))


def _prior_weight(value: float) -> float:
    message = (
        f"neutral_prior_weight_deg2 must be a finite non-negative float, got {value!r}"
    )
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(message)
    w = _checked_float(value, message)
    if not np.isfinite(w) or w < 0.0:
        raise ValueError(message)
    return w


def _resolve_neutral_euler(
    neutral_rotation_deg: Sequence[float] | Array | None, side: str
) -> tuple[float, float, float]:
    if not isinstance(side, str) or side not in _DEFAULT_NEUTRAL_EULER_BY_SIDE_DEG:
        raise ValueError(
            f"side must be one of {sorted(_DEFAULT_NEUTRAL_EULER_BY_SIDE_DEG)}, got {side!r}"
        )
    if neutral_rotation_deg is None:
        return _DEFAULT_NEUTRAL_EULER_BY_SIDE_DEG[side]
    e = _finite_array(neutral_rotation_deg, "neutral_rotation_deg")
    if e.shape != (3,):
        raise ValueError("neutral_rotation_deg must be three finite angles")
    return (float(e[0]), float(e[1]), float(e[2]))


class ExcessObjective:
    """The ROM-excess cost of a stack of relative rotations (shared by the
    legacy search and the HRG-GR3 modes, so the cost is defined once).

    ``cost(rotation)`` is the weighted root-mean-square excess, in degrees,
    of ``relative @ rotation`` beyond ``ranges_deg``, plus an optional
    geodesic neutral prior ``neutral_prior_weight_deg2 * d_SO3(rotation,
    neutral_rotation)^2``; ``angles_deg`` returns the decomposed coordinates.
    ``ValueError`` for bad shapes or weights.
    """

    def __init__(
        self,
        relative: Array,
        wrist_base: Array,
        ranges_deg: Sequence[Sequence[float]],
        weights: Sequence[float] | None = None,
        *,
        neutral_prior_weight_deg2: float = 0.0,
        neutral_rotation_deg: Sequence[float] | Array | None = None,
        side: str = "L",
    ) -> None:
        self.relative = _matrices(relative)
        self.wrist_base = _base(wrist_base)
        self.ranges = _validated_ranges(ranges_deg)
        if self.ranges.shape != (3, 2):
            raise ValueError(
                "ranges_deg must be (3, 2) for the three wrist coordinates"
            )
        self.weights = (
            np.ones(3) if weights is None else _finite_array(weights, "weights")
        )
        if self.weights.shape != (3,) or (self.weights < 0).any():
            raise ValueError("weights must be three non-negative numbers")
        self.neutral_prior_weight_deg2 = _prior_weight(neutral_prior_weight_deg2)
        self.side = side
        self.neutral_rotation_deg = _resolve_neutral_euler(neutral_rotation_deg, side)
        self.neutral_rotation = grip_rotation(self.neutral_rotation_deg)
        self._neutral_q = rotmat_to_quaternion(self.neutral_rotation[np.newaxis, :, :])

    def angles_deg(self, rotation: Array) -> Array:
        """Decomposed (pronation, cock, flexion) in degrees for ``rotation``."""
        turned: Array = np.asarray(self.relative @ rotation)
        return np.degrees(wrist_angles(turned, self.wrist_base))

    def neutral_deviation_deg(self, rotation: Array) -> float:
        """Geodesic SO(3) distance in degrees from ``rotation`` to neutral."""
        r = _finite_array(rotation, "rotation")
        if r.shape != (3, 3):
            raise ValueError("rotation must be a finite 3x3 matrix")
        _require_rotations(r, "rotation")
        q = rotmat_to_quaternion(r[np.newaxis, :, :])
        angle_rad = float(quaternion_geodesic_angles(q, self._neutral_q)[0])
        return float(np.degrees(angle_rad))

    def cost(self, rotation: Array) -> float:
        """RMS range excess plus the optional geodesic neutral prior."""
        ex = excess_deg(self.angles_deg(rotation), self.ranges) * self.weights
        rom_cost = float(np.sqrt(np.mean(ex**2)))
        if self.neutral_prior_weight_deg2 == 0.0:
            return rom_cost
        dev_deg = self.neutral_deviation_deg(rotation)
        return float(rom_cost + self.neutral_prior_weight_deg2 * (dev_deg**2))


@dataclass(frozen=True)
class GripFit:
    """Result of :func:`fit_grip_rotation`."""

    rotation_deg: tuple[float, float, float]
    angles_before_deg: Array
    angles_after_deg: Array
    cost_before: float
    cost_after: float
    max_excess_before_deg: tuple[float, float, float]
    max_excess_after_deg: tuple[float, float, float]
    neutral_deviation_before_deg: float = 0.0
    neutral_deviation_after_deg: float = 0.0
    neutral_prior_weight_deg2: float = 0.0

    def as_document(self) -> dict[str, object]:
        """JSON-ready receipt dict, including prior weight and deviations."""
        return {
            "rotation_deg": [round(v, 3) for v in self.rotation_deg],
            "cost_before_rms_excess_deg": round(self.cost_before, 3),
            "cost_after_rms_excess_deg": round(self.cost_after, 3),
            "max_excess_before_deg": dict(
                zip(
                    ANGLE_NAMES,
                    [round(v, 1) for v in self.max_excess_before_deg],
                    strict=True,
                )
            ),
            "max_excess_after_deg": dict(
                zip(
                    ANGLE_NAMES,
                    [round(v, 1) for v in self.max_excess_after_deg],
                    strict=True,
                )
            ),
            "neutral_prior_weight_deg2": float(self.neutral_prior_weight_deg2),
            "neutral_deviation_before_deg": round(
                float(self.neutral_deviation_before_deg), 3
            ),
            "neutral_deviation_after_deg": round(
                float(self.neutral_deviation_after_deg), 3
            ),
            "angle_range_before_deg": {
                n: [round(float(v), 1) for v in (c.min(), c.max())]
                for n, c in zip(ANGLE_NAMES, self.angles_before_deg.T, strict=True)
            },
            "angle_range_after_deg": {
                n: [round(float(v), 1) for v in (c.min(), c.max())]
                for n, c in zip(ANGLE_NAMES, self.angles_after_deg.T, strict=True)
            },
        }


def _fit_objective(
    relative: Array,
    wrist_base: Array,
    ranges_deg: Sequence[Sequence[float]],
    weights: Sequence[float] | None,
    neutral_prior_weight_deg2: float,
    side: str | Sequence[float] | Array,
) -> ExcessObjective:
    """Objective for a fit/verifier call: ``side`` names a hand ("L"/"R")
    or carries an explicit 3-angle neutral target."""
    side_key = side if isinstance(side, str) else "L"
    neutral_deg = None if isinstance(side, str) else side
    return ExcessObjective(
        relative,
        wrist_base,
        ranges_deg,
        weights,
        neutral_prior_weight_deg2=neutral_prior_weight_deg2,
        neutral_rotation_deg=neutral_deg,
        side=side_key,
    )


def fit_grip_rotation(
    relative: Array,
    wrist_base: Array,
    ranges_deg: Sequence[Sequence[float]],
    *,
    grid_half_deg: float = 90.0,
    grid_step_deg: float = 15.0,
    weights: Sequence[float] | None = None,
    neutral_prior_weight_deg2: float = 0.0,
    side: str | Sequence[float] | Array = "L",
) -> GripFit:
    """Fit the constant follower-side rotation that keeps the wrist
    coordinates inside ``ranges_deg`` over the whole swing.

    ``relative`` holds, per frame, the rotation from the proximal forearm to
    the hand body with the current document; the fitted rotation ``E`` is
    the one under which ``relative @ E`` decomposes into the smallest
    root-mean-square excess beyond the ranges (plus an optional geodesic
    prior ``neutral_prior_weight_deg2 * d_SO3(E, G(neutral_rotation_deg))^2``,
    where ``side`` selects ``"L"``/``"R"`` or an explicit 3-angle target).
    A grid over extrinsic x-y-z angles seeds a Nelder-Mead refinement.
    Postcondition: ``cost_after <= cost_before`` (the identity is in the grid).
    """
    objective = _fit_objective(
        relative, wrist_base, ranges_deg, weights, neutral_prior_weight_deg2, side
    )
    r = objective.ranges
    grid_half = _positive_finite_float(grid_half_deg, "grid_half_deg")
    grid_step = _positive_finite_float(grid_step_deg, "grid_step_deg")

    def angles_for(euler_deg: Array) -> Array:
        return objective.angles_deg(grip_rotation(euler_deg))

    def cost(euler_deg: Array) -> float:
        return objective.cost(grip_rotation(euler_deg))

    ticks = np.arange(-grid_half, grid_half + 1e-9, grid_step)
    ticks = np.union1d(ticks, [0.0])
    best: Array = np.zeros(3, dtype=float)
    best_cost = cost(best)
    candidates: list[tuple[float, float, float]] = list(product(ticks, ticks, ticks))
    if objective.neutral_prior_weight_deg2 > 0.0:
        candidates.append(objective.neutral_rotation_deg)
    for candidate in candidates:
        trial: Array = np.array(candidate, dtype=float)
        c = cost(trial)
        if c < best_cost - 1e-12:
            best, best_cost = trial, c
    refined = minimize(
        cost, best, method="Nelder-Mead", options={"xatol": 0.01, "fatol": 1e-6}
    )
    if refined.fun < best_cost:
        best = np.array(refined.x, dtype=float)
        best_cost = float(refined.fun)
    before = angles_for(np.zeros(3))
    after = angles_for(best)
    return GripFit(
        rotation_deg=(float(best[0]), float(best[1]), float(best[2])),
        angles_before_deg=before,
        angles_after_deg=after,
        cost_before=cost(np.zeros(3)),
        cost_after=best_cost,
        max_excess_before_deg=tuple(excess_deg(before, r).max(axis=0)),
        max_excess_after_deg=tuple(excess_deg(after, r).max(axis=0)),
        neutral_deviation_before_deg=objective.neutral_deviation_deg(
            grip_rotation(np.zeros(3))
        ),
        neutral_deviation_after_deg=objective.neutral_deviation_deg(
            grip_rotation(best)
        ),
        neutral_prior_weight_deg2=objective.neutral_prior_weight_deg2,
    )


#: Keys a grip-fit receipt document must carry (``GripFit.as_document``).
_RECEIPT_KEYS = (
    "rotation_deg",
    "cost_before_rms_excess_deg",
    "cost_after_rms_excess_deg",
    "max_excess_before_deg",
    "max_excess_after_deg",
    "neutral_prior_weight_deg2",
    "neutral_deviation_before_deg",
    "neutral_deviation_after_deg",
    "angle_range_before_deg",
    "angle_range_after_deg",
)

#: Absolute allowance (degrees) for receipt rounding: excess/angle-range
#: fields are rounded to 0.1 deg and the recorded rotation to 0.001 deg,
#: whose propagation through the angle decomposition stays well below this.
_RECEIPT_ATOL_DEG = 0.15


def _receipt_float(document: Mapping[str, object], key: str) -> float:
    value = document[key]
    message = f"receipt[{key!r}] must be a finite number, got {value!r}"
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(message)
    result = _checked_float(value, message)
    if not np.isfinite(result):
        raise ValueError(message)
    return result


def _receipt_per_angle(document: Mapping[str, object], key: str) -> dict[str, float]:
    value = document[key]
    if not isinstance(value, Mapping) or set(value) != set(ANGLE_NAMES):
        raise ValueError(f"receipt[{key!r}] must map each of {ANGLE_NAMES} to a number")
    return {name: _receipt_float(value, name) for name in ANGLE_NAMES}


def _receipt_angle_ranges(
    document: Mapping[str, object], key: str
) -> dict[str, tuple[float, float]]:
    value = document[key]
    if not isinstance(value, Mapping) or set(value) != set(ANGLE_NAMES):
        raise ValueError(
            f"receipt[{key!r}] must map each of {ANGLE_NAMES} to [min, max]"
        )
    ranges: dict[str, tuple[float, float]] = {}
    for name in ANGLE_NAMES:
        bounds = value[name]
        if isinstance(bounds, (bool, str, Mapping)):
            raise ValueError(f"receipt[{key!r}][{name!r}] must be a [min, max] pair")
        lo = _finite_array(bounds, f"receipt[{key!r}][{name!r}]")
        if lo.shape != (2,):
            raise ValueError(f"receipt[{key!r}][{name!r}] must be a [min, max] pair")
        ranges[name] = (float(lo[0]), float(lo[1]))
    return ranges


def _require_close(field: str, recorded: float, recomputed: float, atol: float) -> None:
    if not np.isclose(recorded, recomputed, rtol=1e-6, atol=atol):
        raise ValueError(
            f"receipt[{field!r}]={recorded} does not match recomputed {recomputed}"
        )


def _verify_receipt_angles(
    objective: ExcessObjective,
    document: Mapping[str, object],
    before: Array,
    after: Array,
) -> None:
    """Recompute per-coordinate excess and angle ranges for the receipt."""
    for key, angles in (
        ("max_excess_before_deg", before),
        ("max_excess_after_deg", after),
    ):
        recorded = _receipt_per_angle(document, key)
        recomputed = excess_deg(angles, objective.ranges).max(axis=0)
        for index, name in enumerate(ANGLE_NAMES):
            _require_close(
                f"{key}.{name}",
                recorded[name],
                float(recomputed[index]),
                atol=_RECEIPT_ATOL_DEG,
            )
    for key, angles in (
        ("angle_range_before_deg", before),
        ("angle_range_after_deg", after),
    ):
        recorded_ranges = _receipt_angle_ranges(document, key)
        for index, name in enumerate(ANGLE_NAMES):
            _require_close(
                f"{key}.{name}.min",
                recorded_ranges[name][0],
                float(angles[:, index].min()),
                atol=_RECEIPT_ATOL_DEG,
            )
            _require_close(
                f"{key}.{name}.max",
                recorded_ranges[name][1],
                float(angles[:, index].max()),
                atol=_RECEIPT_ATOL_DEG,
            )


def verify_grip_fit_document(
    document: Mapping[str, object],
    relative: Array,
    wrist_base: Array,
    ranges_deg: Sequence[Sequence[float]],
    *,
    weights: Sequence[float] | None = None,
    neutral_prior_weight_deg2: float = 0.0,
    side: str | Sequence[float] | Array = "L",
) -> None:
    """Recompute every receipt metric from the recorded rotation and compare.

    The recorded ``rotation_deg`` is replayed through an
    :class:`ExcessObjective` built from the raw inputs (with the caller's
    prior weight/side, which must match the weight recorded in the
    document); costs, per-coordinate excess, angle ranges and neutral
    deviations are recomputed independently of the stored numbers.
    ``ValueError`` on a missing/non-numeric field or any mismatch beyond
    receipt rounding (relative tolerance 1e-6, absolute 0.15 deg for
    degree fields), so a forged receipt is rejected rather than trusted.
    Extra document keys (e.g. a per-run report merged alongside) are
    ignored.
    """
    if not isinstance(document, Mapping):
        raise ValueError("document must be a mapping receipt")
    missing = [key for key in _RECEIPT_KEYS if key not in document]
    if missing:
        raise ValueError(f"receipt is missing required keys: {missing}")
    objective = _fit_objective(
        relative, wrist_base, ranges_deg, weights, neutral_prior_weight_deg2, side
    )
    recorded_weight = _receipt_float(document, "neutral_prior_weight_deg2")
    _require_close(
        "neutral_prior_weight_deg2",
        recorded_weight,
        objective.neutral_prior_weight_deg2,
        atol=1e-12,
    )
    rotation_doc = _finite_array(document["rotation_deg"], "receipt['rotation_deg']")
    if rotation_doc.shape != (3,):
        raise ValueError("receipt['rotation_deg'] must be three finite angles")
    rotation = grip_rotation(rotation_doc)
    identity = np.eye(3)
    before = objective.angles_deg(identity)
    after = objective.angles_deg(rotation)
    _require_close(
        "cost_before_rms_excess_deg",
        _receipt_float(document, "cost_before_rms_excess_deg"),
        objective.cost(identity),
        atol=_RECEIPT_ATOL_DEG,
    )
    cost_after = objective.cost(rotation)
    _require_close(
        "cost_after_rms_excess_deg",
        _receipt_float(document, "cost_after_rms_excess_deg"),
        cost_after,
        atol=_RECEIPT_ATOL_DEG,
    )
    if cost_after > objective.cost(identity) + _RECEIPT_ATOL_DEG:
        raise ValueError("recomputed cost_after exceeds cost_before")
    _verify_receipt_angles(objective, document, before, after)
    _require_close(
        "neutral_deviation_before_deg",
        _receipt_float(document, "neutral_deviation_before_deg"),
        objective.neutral_deviation_deg(identity),
        atol=_RECEIPT_ATOL_DEG,
    )
    _require_close(
        "neutral_deviation_after_deg",
        _receipt_float(document, "neutral_deviation_after_deg"),
        objective.neutral_deviation_deg(rotation),
        atol=_RECEIPT_ATOL_DEG,
    )


def _continuous_branch(angles: Array, start: Array) -> Array:
    """Equivalent wrist angles continuous in time, beginning nearest ``start``.

    ``angles`` are principal :func:`wrist_angles` (radians). Each frame takes
    whichever of the two equal rotations, shifted by full turns, lies nearest
    the previous output frame, so a trace crossing 90 degrees of cock does not
    jump by half a turn.
    """
    out = np.empty_like(angles)
    previous = start
    for i, principal in enumerate(angles):
        other = np.pi + principal * np.array([1.0, -1.0, 1.0])
        candidates = np.stack([principal, other])
        candidates += 2 * np.pi * np.rint((previous - candidates) / (2 * np.pi))
        nearest = np.argmin(np.linalg.norm(candidates - previous, axis=1))
        previous = out[i] = candidates[nearest]
    return out


def refit_wrist_zero(
    angles: Array, wrist_base: Array, old_follower: Array, new_follower: Array
) -> Array:
    """Refit a rolled wrist chain after rotating its follower about the hinge.

    Input and output are ordered (FInput, WInputX, WInputY) in radians.
    Both followers map joint axes into the same hand body. Joint centres,
    forearm axis and wrist base must stay fixed. The physical hand rotation
    is preserved at every sample. No motion limits or capture priors apply.
    """
    followers = []
    for name, value in (("old", old_follower), ("new", new_follower)):
        matrix = _finite_array(value, name)
        if matrix.shape != (3, 3):
            raise ValueError("expected a single 3x3 follower rotation")
        _require_rotations(matrix, name)
        followers.append(matrix)
    old, new = followers
    source = _finite_array(angles, "angles")
    if source.ndim != 2 or source.shape[1:] != (3,) or not len(source):
        raise ValueError("expected a nonempty (frames, 3) wrist trajectory")
    physical = wrist_rotation(source, wrist_base) @ old.T
    target = physical @ new
    # Middle angle of intrinsic YXZ. At lock the twist split is unobservable.
    local = _base(wrist_base).T @ target
    if np.any(np.hypot(local[:, 1, 0], local[:, 1, 1]) < 1e-7):
        raise ValueError("singular wrist refit")
    fit = _continuous_branch(wrist_angles(target, wrist_base), source[0])
    if not np.allclose(
        wrist_rotation(fit, wrist_base) @ new.T, physical, rtol=0, atol=1e-8
    ):
        raise ValueError("wrist refit changed the physical hand rotation")
    return fit
