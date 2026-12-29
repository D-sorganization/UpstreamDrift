"""Optical angular velocity around and across a moving marker-centroid line.

The axis runs from the proximal cluster to the head cluster. Neither the hand
position nor the local shaft axis is inferred. Components describe observed
rotations in world coordinates and cannot establish face closure or torsion.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.shared.python.biomechanics.golf_trajectory import angular_velocity

from .cluster_observations import observe_clusters

Array = NDArray[np.float64]


@dataclass(frozen=True)
class ClubRotation:
    """Native seconds, zero-based fit reference and two read-only rate tables.

    Each table has columns [speed, signed axial rate, transverse magnitude]
    in rad/s. Unsupported rows are all NaN. The step limit is in seconds.
    """

    times: Array
    reference: int
    grip: Array
    head: Array
    step_limit: float


def _components(clock: Array, rotations: Array, axis: Array, limit: float) -> Array:
    """Project the existing SO(3) estimate only at supported interior samples."""
    observed = np.asarray(np.isfinite(rotations).all(axis=(1, 2)), dtype=bool)
    edges = observed[:-1] & observed[1:] & (np.diff(clock) <= limit)
    usable = np.zeros(len(clock), dtype=bool)
    usable[1:-1] = edges[:-1] & edges[1:]
    usable &= np.isfinite(axis).all(axis=1)
    omega = angular_velocity(clock, rotations)
    omega[~usable] = np.nan
    axial = np.einsum("ij,ij->i", omega, axis)
    across = np.linalg.norm(np.cross(axis, omega), axis=1)
    rates = np.column_stack((np.linalg.norm(omega, axis=1), axial, across))
    if np.isinf(rates).any():
        raise ValueError("Rates exceed the numeric range")
    rates.setflags(write=False)
    return rates


def club_rotation(
    time_s: ArrayLike, grip_m: ArrayLike, head_m: ArrayLike
) -> ClubRotation:
    """Decompose both triangles' angular velocities on the same current axis.

    Supply increasing timestamps in seconds and two (frames, 3, 3) arrays in
    metres with fixed site order. The first paired fit defines the reference.
    Sampling must resolve turns below pi radians per step. Disallow estimates
    next to a step longer than 1.5 times the median interval, or without
    valid support on both sides. Require at least one paired result.
    """
    observed = observe_clusters(time_s, grip_m, head_m)
    clock = observed.times
    if len(clock) < 3:
        raise ValueError("Three samples are required for a centered rate")
    limit = 1.5 * float(np.median(np.diff(clock)))
    baseline = observed.head.centers - observed.grip.centers
    span = np.linalg.norm(baseline, axis=1, keepdims=True)
    axis = np.divide(
        baseline, span, out=np.full_like(baseline, np.nan), where=span >= 1e-6
    )
    grip = _components(clock, observed.grip.rotations, axis, limit)
    head = _components(clock, observed.head.rotations, axis, limit)
    if not np.any(np.isfinite(grip[:, 0]) & np.isfinite(head[:, 0])):
        raise ValueError("No paired centered rates on a supported axis")
    return ClubRotation(clock, observed.reference, grip, head, limit)
