"""Least-squares rigid club pose per frame from captured club points (#18192).

A markerless capture can keep its grip-to-heel line rigid and still let the toe
points swing about the heel, which no real club does. A model club is rigid, so
its target is the rigid club closest to *all* captured points: one shape for the
whole capture (generalised Procrustes) and one pose per frame. What remains is
reported, because no club of that shape can come closer with those weights.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.shared.python.body_part_viz.fitters._kabsch import kabsch_rotation

Array = NDArray[np.float64]
_SHAPE_ITERATIONS = 200
_SHAPE_TOLERANCE_M = 1e-9
_MIN_SPREAD_M = 1e-4


@dataclass(frozen=True)
class RigidClub:
    """Rigid club trajectory in the capture's axes, metres."""

    points: Array  # (frames, points, 3)
    residual_m: Array  # (frames, points), captured point to rigid point


def _checked(points: Array, weights: Sequence[float]) -> tuple[Array, Array]:
    points = np.asarray(points, dtype=float)
    share = np.asarray(weights, dtype=float)
    if points.ndim != 3 or points.shape[1] < 3 or points.shape[2] != 3:
        raise ValueError("Need (frames, points, 3) with at least three points")
    if not np.isfinite(points).all():
        raise ValueError("Club points must be finite")
    if share.shape != points.shape[1:2] or not (share > 0).all():
        raise ValueError("Need one positive weight per point")
    first = points[0] - points[0].mean(axis=0)
    if np.linalg.svd(first, compute_uv=False)[1] < _MIN_SPREAD_M:
        raise ValueError("Club points lie on one line; roll is undefined")
    return points, share / share.sum()


def rigid_club_from_points(points: Array, weights: Sequence[float]) -> RigidClub:
    """Closest rigid club to ``points`` ``(frames, points, 3)``.

    Minimises the weighted squared distance over one shape and a proper
    rotation and translation per frame. Weights are relative; the inverse square
    of each point's acceptance limit makes every point count in units of its own
    limit. Postcondition: all returned inter-point distances are constant.
    """
    points, share = _checked(points, weights)
    root = np.sqrt(share)[:, None]
    centre = np.einsum("p,tpi->ti", share, points)
    offset = points - centre[:, None]
    shape = offset[0]
    for _ in range(_SHAPE_ITERATIONS):
        turns = np.stack([kabsch_rotation(shape * root, y * root) for y in offset])
        update = np.einsum("tji,tpj->pi", turns, offset) / len(points)
        moved = float(np.abs(update - shape).max())
        shape = update
        if moved < _SHAPE_TOLERANCE_M:
            break
    rigid = np.einsum("tij,pj->tpi", turns, shape) + centre[:, None]
    return RigidClub(rigid, np.linalg.norm(rigid - points, axis=2))
