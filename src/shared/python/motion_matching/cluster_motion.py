"""Measured clubhead cluster motion relative to a rigid grip extension.

The two marker triangles are fitted separately. No interpolation, inferred
impact, shaft model, face calibration or mechanical load enters this comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._geodesic import quaternion_geodesic_angles, rotmat_to_quaternion
from .loaders._marker_clusters import pose_from_cluster

Array = NDArray[np.float64]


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


def _real(data: ArrayLike) -> Array:
    """Reject implicit complex, text and boolean conversions."""
    values = np.asarray(data)
    if values.dtype.kind not in "fiu":
        raise ValueError("Expected real numbers")
    return np.asarray(values, dtype=np.float64)


def _triads(data: ArrayLike, count: int) -> Array:
    """Mask incomplete and nearly collinear triangles without changing inputs."""
    points = _real(data).copy()
    if points.shape != (count, 3, 3) or np.isinf(points).any():
        raise ValueError("Expected three XYZ sites per frame, with NaNs for gaps")
    valid = np.asarray(np.isfinite(points).all(axis=(1, 2)), dtype=bool)
    complete = points[valid]
    centered = complete - complete.mean(axis=1, keepdims=True)
    spread = np.linalg.svd(centered, compute_uv=False)
    # Reject effectively one-dimensional geometry. The floors are numerical
    # safeguards in metres and relative spread, not tracker accuracy claims.
    valid[valid] = spread[:, 1] > np.maximum(1e-6, spread[:, 0] * 1e-4)
    points[~valid] = np.nan
    return points


def _reference(grip: Array, head: Array, requested: int | None) -> int:
    """Select a shared observed reference and reject unavailable explicit pins."""
    valid = np.isfinite(grip[:, 0, 0]) & np.isfinite(head[:, 0, 0])
    if not valid.any():
        raise ValueError("No shared observation of both triangles")
    if requested is None:
        return int(np.argmax(valid))
    if (
        isinstance(requested, bool)
        or not isinstance(requested, int)
        or not 0 <= requested < len(valid)
        or not valid[requested]
    ):
        raise ValueError("Reference must select a complete pair of triangles")
    return requested


def _fit(points: Array, index: int) -> tuple[Array, Array, Array]:
    """Return proper world rotations, cluster centers and per-site fit RMS."""
    ref = points[index]
    rotations, centers = pose_from_cluster(points, ref)
    rotated = (ref - ref.mean(axis=0)) @ rotations.transpose(0, 2, 1)
    errors = points - centers[:, None, :] - rotated
    rms = np.sqrt(np.mean(np.sum(errors**2, axis=2), axis=1))
    return rotations, centers, rms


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
    clock = _real(time_s)
    if (
        clock.ndim != 1
        or not clock.size
        or not np.isfinite(clock).all()
        or np.any(np.diff(clock) <= 0)
        or not np.isfinite(clock[-1] - clock[0])
    ):
        raise ValueError("Expected increasing finite timestamps")
    grip = _triads(grip_m, len(clock))
    head = _triads(head_m, len(clock))
    index = _reference(grip, head, reference)
    rg, g, grip_error = _fit(grip, index)
    rh, h, head_error = _fit(head, index)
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
