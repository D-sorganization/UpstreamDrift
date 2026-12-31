"""Opt-in full-body v2 acceptance on measured forward-rollout qpos (#17922)."""

from collections.abc import Callable, Sequence
import math

import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.joint_conventions import anatomical_joint_angles
from src.shared.python.estimation.dime_human_priors import CoupledRangeOfMotionPrior
from src.shared.python.motion_matching.arm_mirror import native_limits
from src.shared.python.motion_matching.full_body_migration import RegionalPrior
from src.shared.python.motion_matching.full_body_v2 import v2_trunk_ranges_deg
from src.shared.python.motion_matching.full_body_v2_coupling import (
    trunk_coupling_ratios,
)
from src.shared.python.motion_matching.range_of_motion import HUMAN_RANGES_DEG

Array = NDArray[np.float64]
ShoulderFK = Callable[[str, Sequence[str], Array], Array]

#: Relative ADR-0059 trunk coupling tolerance (scaled by ``max(1, |lumbar|)``).
#: Justified by MuJoCo's soft joint equality (default ``solref=[0.02, 1]``,
#: ``solimp=[0.9, 0.95, 0.001, 0.5, 2]``): coupled rollouts exhibit <= 8.2e-4 rad
#: solver compliance (<= 2.4e-4 rad passive), while uncoupled rollouts drift by
#: 0.34-0.98 rad. Keeps the frozen MJCF parameters unchanged.
TRUNK_COUPLING_REL_TOL: float = 2e-3


def v2_bounds_rad(*, mirrored: bool) -> dict[str, tuple[float, float]]:
    """Scalar model-space ROM, including ISB-to-model trunk sign reversal."""
    if not isinstance(mirrored, bool):
        raise ValueError("specify the model's right-arm convention")
    ranges = {
        name: pair
        for name, pair in HUMAN_RANGES_DEG.items()
        if name.startswith(
            (
                "hip_",
                "LEInput",
                "REInput",
                "LFInput",
                "RFInput",
                "LWInput",
                "RWInput",
                "LScapInput",
                "RScapInput",
            )
        )
    }
    if not mirrored:
        ranges = native_limits(ranges)
    ranges.update(v2_trunk_ranges_deg())
    return {key: (np.deg2rad(lo), np.deg2rad(hi)) for key, (lo, hi) in ranges.items()}


def _reject(name: str, mask: NDArray[np.bool_]) -> None:
    failed = np.flatnonzero(mask)
    if failed.size:
        raise ValueError(f"ROM violation at joint {name}, frame {failed[0]}")


def _validate_shoulder_rotations(
    side: str, rotations: Array, frames: int | None
) -> Array:
    if side not in ("L", "R"):
        raise ValueError("shoulder side must be 'L' or 'R'")
    raw = np.asarray(rotations)
    if raw.dtype.kind not in "iuf":
        raise ValueError("one finite calibrated shoulder rotation per frame required")
    mats = raw.astype(float, copy=False)
    if (
        mats.ndim != 3
        or mats.shape[1:] != (3, 3)
        or (frames is not None and mats.shape[0] != frames)
        or mats.shape[0] == 0
        or not np.isfinite(mats).all()
    ):
        raise ValueError("one finite calibrated shoulder rotation per frame required")
    if not np.allclose(
        mats.transpose(0, 2, 1) @ mats, np.eye(3), atol=1e-9, rtol=0
    ) or np.any(np.linalg.det(mats) <= 0):
        raise ValueError("expected proper shoulder rotations")
    return mats


def _signed_axial_twist(side: str, plane: float, third: float) -> float:
    """Swing-twist humerus internal rotation (rad), neutral at zero in every plane.

    For ISB YXY ``R = Ry(plane) @ Rx(-elev) @ Ry(third)``, pure swing without
    axial twist satisfies ``third == -plane (mod 2*pi)``. Wrapping
    ``plane + third`` into ``[-pi, pi]`` isolates the distal humerus twist about
    its longitudinal Y axis; multiplying by ``+1`` (right) or ``-1`` (left)
    aligns positive values with internal rotation on both sides.
    """
    sign = -1.0 if side == "L" else 1.0
    return sign * math.remainder(plane + third, 2.0 * math.pi)


def shoulder_axial_rotation_rad(side: str, rotations: Array) -> Array:
    """Plane-independent internal rotation (rad) from calibrated ISB rotations."""
    mats = _validate_shoulder_rotations(side, rotations, frames=None)
    angles = anatomical_joint_angles(mats, "isb_thoracohumeral")
    _reject(side + " shoulder", np.asarray(angles.singular, dtype=bool))
    return np.array(
        [
            _signed_axial_twist(side, float(plane), float(third))
            for plane, _, third in angles.values
        ],
        dtype=float,
    )


def _verify_shoulder(side: str, rotations: Array, frames: int) -> None:
    mats = _validate_shoulder_rotations(side, rotations, frames=frames)
    angles = anatomical_joint_angles(mats, "isb_thoracohumeral")
    prior = CoupledRangeOfMotionPrior()
    name = side + " shoulder"
    _reject(name, np.asarray(angles.singular, dtype=bool))
    for frame, (plane, negative, third) in enumerate(angles.values):
        elevation = -float(negative)
        axial = _signed_axial_twist(side, float(plane), float(third))
        result = prior.evaluate_plausibility(
            {
                "shoulder_elevation": elevation,
                "shoulder_internal_rotation": axial,
            }
        )
        if (
            not prior.min_shoulder_elevation_rad
            <= elevation
            <= prior.max_shoulder_elevation_rad
            or result.violation_amount > 0
        ):
            raise ValueError(f"ROM violation at joint {name}, frame {frame}")


def _validate_rtol(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError("trunk_coupling_rtol must be a finite positive float")
    rtol = float(value)
    if not math.isfinite(rtol) or rtol <= 0.0:
        raise ValueError("trunk_coupling_rtol must be a finite positive float")
    return rtol


def verify_measured_rom(
    names: Sequence[str],
    qpos: Array,
    *,
    mirrored: bool,
    shoulder_fk: ShoulderFK,
    trunk_coupling_rtol: float = TRUNK_COUPLING_REL_TOL,
) -> None:
    """Reject any violation. FK maps L/R and measured rows to ISB rotations.

    Rows must be in model order, radians for hinges. Never project, wrap or
    overwrite measured states. A singular shoulder cannot certify axial ROM.
    """
    if not callable(shoulder_fk):
        raise ValueError("expected a callable shoulder FK")
    rtol = _validate_rtol(trunk_coupling_rtol)
    try:
        order = tuple(names)
    except TypeError as exc:
        raise ValueError("expected a sequence of column names") from exc
    if any(not isinstance(name, str) or not name.strip() for name in order):
        raise ValueError("expected nonempty string column names")
    raw_q = np.asarray(qpos)
    if raw_q.dtype.kind not in "iuf":
        raise ValueError("expected nonempty finite qpos with unique column names")
    try:
        q = raw_q.astype(float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "expected nonempty finite qpos with unique column names"
        ) from exc
    if (
        q.ndim != 2
        or not len(q)
        or q.shape[1] != len(order)
        or len(set(order)) != len(order)
        or not np.isfinite(q).all()
    ):
        raise ValueError("expected nonempty finite qpos with unique column names")
    q.setflags(write=False)
    bounds = v2_bounds_rad(mirrored=mirrored)
    required = set(bounds) | {side + "SInput" + axis for side in "LR" for axis in "XYZ"}
    if missing := required.difference(order):
        raise ValueError(f"missing measured coordinates {sorted(missing)}")
    columns = dict(zip(order, q.T, strict=True))
    for name, (lo, hi) in bounds.items():
        _reject(name, (columns[name] < lo) | (columns[name] > hi))
    ratios = trunk_coupling_ratios(RegionalPrior.from_coupling_law())
    for stem, ratio in ratios.items():
        name = "thoracic_" + stem
        lumbar = columns["lumbar_" + stem]
        scale = np.maximum(1.0, np.abs(lumbar))
        _reject(name, np.abs(columns[name] - ratio * lumbar) > rtol * scale)
    for side in "LR":
        _verify_shoulder(side, shoulder_fk(side, order, q), len(q))
