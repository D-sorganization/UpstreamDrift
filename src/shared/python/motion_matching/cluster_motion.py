"""Measured clubhead cluster motion relative to a rigid grip extension.

The two marker triangles are fitted separately. No interpolation, inferred
impact, shaft model, face calibration or mechanical load enters this comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._geodesic import quaternion_geodesic_angles, rotmat_to_quaternion
from .cluster_observations import observe_clusters


@dataclass(frozen=True)
class ClusterSample:
    """One SI sample. Each triangle can retain fit evidence independently."""

    time_s: float
    offset_m: float | None
    axial_m: float | None
    transverse_m: float | None
    angle_rad: float | None
    grip_rms_m: float | None
    head_rms_m: float | None


@dataclass(frozen=True)
class ClusterMotion:
    """Ordered native samples, zero-based reference and initial centroid span."""

    reference: int
    span_m: float
    samples: tuple[ClusterSample, ...]


def _optional(value: float) -> float | None:
    """Preserve gaps in JSON and reject numerical overflow."""
    if np.isinf(value):
        raise ValueError("Non-finite comparison")
    return None if np.isnan(value) else float(value)


def compare_clusters(
    time_s: ArrayLike,
    grip_m: ArrayLike,
    head_m: ArrayLike,
    *,
    reference: int | None = None,
) -> ClusterMotion:
    """Compare head and grip triangles of shape (frames, 3, 3) in metres.

    Each sample measures the departure of the head centroid from a rigid
    extension of the grip. Positive axial offset points towards the reference
    head. The transverse component is unsigned. The angle is the shortest
    rotation between the two fitted rotations, in [0, pi]. The first usable
    pair is the default reference. Return one sample per supplied timestamp.
    """
    observations = observe_clusters(time_s, grip_m, head_m, reference=reference)
    index, clock = observations.reference, observations.times
    grip, head = observations.grip, observations.head
    rg, g, grip_error = grip.rotations, grip.centers, grip.rms
    rh, h, head_error = head.rotations, head.centers, head.rms
    initial = h[index] - g[index]
    span = float(np.linalg.norm(initial))
    if not np.isfinite(span) or span < 1e-6:
        raise ValueError("Reference cluster centers must be distinct")
    axis = initial / span
    delta = np.einsum("nji,nj->ni", rg, h - g) - initial
    axial = delta @ axis
    transverse = np.linalg.norm(delta - axial[:, None] * axis, axis=1)
    distance = np.linalg.norm(delta, axis=1)
    paired = np.isfinite(grip_error) & np.isfinite(head_error)
    angles = np.full(len(clock), np.nan)
    angles[paired] = quaternion_geodesic_angles(
        rotmat_to_quaternion(rg[paired]), rotmat_to_quaternion(rh[paired])
    )
    samples = tuple(
        ClusterSample(
            float(time),
            _optional(distance[i]),
            _optional(axial[i]),
            _optional(transverse[i]),
            _optional(angles[i]),
            _optional(grip_error[i]),
            _optional(head_error[i]),
        )
        for i, time in enumerate(clock)
    )
    return ClusterMotion(index, span, samples)
