"""Shared, gap-preserving registration of measured club marker triangles."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .loaders._marker_clusters import pose_from_cluster

Array = NDArray[np.float64]


@dataclass(frozen=True)
class TriangleFit:
    """World rotations, centroids and RMS site residuals in metres."""

    rotations: Array
    centers: Array
    rms: Array


@dataclass(frozen=True)
class ClusterObservations:
    """Two independent cluster fits on the same observed clock."""

    times: Array
    reference: int
    grip: TriangleFit
    head: TriangleFit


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


def _fit(points: Array, index: int) -> TriangleFit:
    """Return proper world rotations, cluster centers and per-site fit RMS."""
    ref = points[index]
    rotations, centers = pose_from_cluster(points, ref)
    rotated = (ref - ref.mean(axis=0)) @ rotations.transpose(0, 2, 1)
    errors = points - centers[:, None, :] - rotated
    rms = np.sqrt(np.mean(np.sum(errors**2, axis=2), axis=1))
    for data in (rotations, centers, rms):
        data.setflags(write=False)
    return TriangleFit(rotations, centers, rms)


def observe_clusters(
    time_s: ArrayLike,
    grip_m: ArrayLike,
    head_m: ArrayLike,
    *,
    reference: int | None = None,
) -> ClusterObservations:
    """Fit two arrays of shape (frames, three markers, xyz), in metres.

    Require increasing finite times in seconds. Use the first paired sample
    unless the caller specifies another supported zero-based reference. Missing
    markers disable only the affected triangle. No observations are filled.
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
    times = clock.copy()
    times.setflags(write=False)
    return ClusterObservations(times, index, _fit(grip, index), _fit(head, index))
