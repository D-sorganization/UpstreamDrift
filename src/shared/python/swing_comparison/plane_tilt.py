"""C2 swing-plane tilt of world-space pose targets (#17881)."""

from __future__ import annotations

from numpy.typing import ArrayLike
import numpy as np
from scipy.spatial.transform import Rotation

from .operator_phase import Array, TARGET_LINE, SwingPhases, finite_array, unit_axis

_ROTATION_ATOL = 1e-10


def pose_targets(
    phases: SwingPhases, positions_m: ArrayLike, orientations: ArrayLike
) -> tuple[Array, Array]:
    """Check world point and rotation targets, including model callback results."""
    n = phases.phase.size
    points = finite_array(positions_m, (n, 3))
    frames = finite_array(orientations, (n, 3, 3))
    if not np.allclose(
        frames.transpose(0, 2, 1) @ frames, np.eye(3), atol=_ROTATION_ATOL, rtol=0
    ) or np.any(np.linalg.det(frames) <= 0):
        raise ValueError("Expected a proper rotation at every sample")
    return points, frames


def apply_plane_tilt(
    phases: SwingPhases,
    positions_m: ArrayLike,
    orientations: ArrayLike,
    *,
    plane_tilt_deg: float,
    target_line: ArrayLike = TARGET_LINE,
) -> tuple[Array, Array]:
    """Rotate a point and its local-to-world frame about the impact target line.

    The point at impact determines the pivot. Positive tilt follows the right
    hand rule. This changes IK targets only, leaving trunk coupling to the model.
    """
    points, frames = pose_targets(phases, positions_m, orientations)
    axis = unit_axis(target_line)
    angle = float(finite_array(plane_tilt_deg, ()))
    p, r = points.copy(), frames.copy()
    if angle:
        active = slice(1, phases.impact)
        pivot = points[phases.impact]
        angles = np.deg2rad(angle) * phases.window()[active]
        rotations = Rotation.from_rotvec(angles[:, None] * axis)
        p[active] = pivot + rotations.apply(points[active] - pivot)
        r[active] = rotations.as_matrix() @ frames[active]
        if not (np.isfinite(p).all() and np.isfinite(r).all()):
            raise ValueError("Tilt produced a non-finite pose")
    return p, r
