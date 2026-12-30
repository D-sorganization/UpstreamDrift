"""Opt-in full-body v2 acceptance on measured forward-rollout qpos (#17922)."""

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.joint_conventions import anatomical_joint_angles
from src.shared.python.estimation.dime_human_priors import CoupledRangeOfMotionPrior
from src.shared.python.motion_matching.arm_mirror import native_limits
from src.shared.python.motion_matching.full_body_migration import RegionalPrior
from src.shared.python.motion_matching.full_body_v2 import V2_TRUNK
from src.shared.python.motion_matching.full_body_v2_coupling import (
    trunk_coupling_ratios,
)
from src.shared.python.motion_matching.range_of_motion import HUMAN_RANGES_DEG

Array = NDArray[np.float64]
ShoulderFK = Callable[[str, Sequence[str], Array], Array]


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
    for joint in V2_TRUNK.joints:
        if joint.soft_limits_isb_deg is None:
            raise ValueError("missing regional trunk limits")
        for name, sign, (low, high) in zip(
            joint.coordinates, joint.isb_signs, joint.soft_limits_isb_deg, strict=True
        ):
            ranges[name] = (low, high) if sign > 0 else (-high, -low)
    return {key: (np.deg2rad(lo), np.deg2rad(hi)) for key, (lo, hi) in ranges.items()}


def _reject(name: str, mask: NDArray[np.bool_]) -> None:
    failed = np.flatnonzero(mask)
    if failed.size:
        raise ValueError(f"ROM violation at joint {name}, frame {failed[0]}")


def _verify_shoulder(side: str, rotations: Array, frames: int) -> None:
    raw = np.asarray(rotations)
    if raw.dtype == bool or not np.issubdtype(raw.dtype, np.number):
        raise ValueError("one finite calibrated shoulder rotation per frame required")
    rotations = raw.astype(float, copy=False)
    if rotations.shape != (frames, 3, 3) or not np.isfinite(rotations).all():
        raise ValueError("one finite calibrated shoulder rotation per frame required")
    if not np.allclose(
        rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-9, rtol=0
    ) or np.any(np.linalg.det(rotations) <= 0):
        raise ValueError("expected proper shoulder rotations")
    angles = anatomical_joint_angles(rotations, "isb_thoracohumeral")
    prior = CoupledRangeOfMotionPrior()
    name = side + " shoulder"
    _reject(name, np.asarray(angles.singular, dtype=bool))
    for frame, (_, negative, rotation) in enumerate(angles.values):
        elevation = -float(negative)
        result = prior.evaluate_plausibility(
            {
                "shoulder_elevation": elevation,
                "shoulder_internal_rotation": float(rotation),
            }
        )
        if (
            not prior.min_shoulder_elevation_rad
            <= elevation
            <= prior.max_shoulder_elevation_rad
            or result.violation_amount > 0
        ):
            raise ValueError(f"ROM violation at joint {name}, frame {frame}")


def verify_measured_rom(
    names: Sequence[str], qpos: Array, *, mirrored: bool, shoulder_fk: ShoulderFK
) -> None:
    """Reject any violation. FK maps L/R and measured rows to ISB rotations.

    Rows must be in model order, radians for hinges. Never project, wrap or
    overwrite measured states. A singular shoulder cannot certify axial ROM.
    """
    if not callable(shoulder_fk):
        raise ValueError("expected a callable shoulder FK")
    try:
        order = tuple(names)
    except TypeError as exc:
        raise ValueError("expected a sequence of column names") from exc
    if any(not isinstance(name, str) or not name.strip() for name in order):
        raise ValueError("expected nonempty string column names")
    raw_q = np.asarray(qpos)
    if raw_q.dtype == bool or not np.issubdtype(raw_q.dtype, np.number):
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
        _reject(name, np.abs(columns[name] - ratio * lumbar) > 1e-9 * scale)
    for side in "LR":
        _verify_shoulder(side, shoulder_fk(side, order, q), len(q))
