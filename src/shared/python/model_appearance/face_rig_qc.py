"""Rigged-deformation QC for a fitted NecroMatcher face identity (#16719).

Phase 1 fits bind-position deltas on the canonical head (:mod:`head_identity`);
the shipped mesh then deforms under the jaw hinge and the neck turn. This gate
probes those two rig motions with injected per-vertex bone weights and fails
closed when the fitted identity would tear or spike under rig load: fully
weighted rows must move rigidly, every mesh edge must stay within a stated
stretch bound (a zero-length canonical edge that separates is an unbounded
tear), sealed (mask-zero) vertices must not move, and the identity delta norm
must be preserved on rigid rows: on a fully weighted row the posed fitted
position minus the posed canonical position has the bind delta's length. The
jaw probe opens the mouth only (``0 <= jaw_angle_deg``); the neck probe turns
either way. No photograph, checkpoint, engine
or GPL/AGPL MakeHuman/MPFB2 code is read; weights and faces are the caller's.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.head_identity import (
    HeadIdentity,
    face_weights,
)

# Phase 1 stated bounds (head-length frame); measurements may tighten them.
DEFAULT_MAX_EDGE_STRETCH = 0.25
DEFAULT_MAX_JAW_ANGLE_DEG = 35.0
DEFAULT_MAX_NECK_ANGLE_DEG = 60.0
# Jaw hinge: axis +y through this canonical point (head lengths).
JAW_PIVOT = np.array([0.18, 0.0, 0.34])
# Neck turn: axis +z through this canonical point (head lengths).
NECK_PIVOT = np.array([-0.05, 0.0, 0.0])
# Rigid rows must hold pairwise distances and delta norms to this (head lengths).
RIGID_TOLERANCE = 1e-9


class RigQcContractError(ValueError):
    """A rig-QC precondition was violated (fail-closed, never a verdict)."""


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RigQcContractError(f"{label} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise RigQcContractError(f"{label} must be a finite number")
    return out


def _numeric_array(name: str, value: object) -> NDArray[np.float64]:
    """``value`` as a float array; bool, object and text input fail closed."""
    try:
        raw = np.asarray(value)
    except (ValueError, TypeError) as exc:
        raise RigQcContractError(f"{name} must be a numeric array") from exc
    if raw.dtype.kind not in "iuf":
        raise RigQcContractError(f"{name} must be a numeric (non-bool) array")
    return raw.astype(np.float64)


def _weights(name: str, value: object, rows: int) -> NDArray[np.float64]:
    out = _numeric_array(name, value)
    if out.shape != (rows,) or not np.isfinite(out).all():
        raise RigQcContractError(f"{name} must be finite with {rows} entries")
    if np.any(out < 0.0) or np.any(out > 1.0):
        raise RigQcContractError(f"{name} must lie in [0, 1]")
    return out


def _rotation(axis: NDArray[np.float64], angle_rad: float) -> NDArray[np.float64]:
    """Rodrigues rotation matrix for a unit ``axis``."""
    x, y, z = axis
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    t = 1.0 - c
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ]
    )


def _blend_rotate(
    points: NDArray[np.float64],
    weights: NDArray[np.float64],
    pivot: NDArray[np.float64],
    matrix: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Linear-blend a hinge rotation by per-vertex weight."""
    rotated = (points - pivot) @ matrix.T + pivot
    w = weights[:, None]
    return (1.0 - w) * points + w * rotated


def _edges(faces: object, rows: int) -> NDArray[np.intp]:
    """Every triangle side as an ``(E, 2)`` integer index array (``E = 3F``)."""
    idx = _numeric_array("faces", faces)
    if idx.ndim != 2 or idx.shape[1] != 3 or not np.isfinite(idx).all():
        raise RigQcContractError("faces must be finite with 3 columns")
    if not np.array_equal(idx, np.floor(idx)):
        raise RigQcContractError("faces must be integer vertex indices")
    out = idx.astype(np.intp)
    if out.size and (out.min() < 0 or out.max() >= rows):
        raise RigQcContractError("faces must be finite indices inside the vertex set")
    if out.shape[0] == 0:
        return np.empty((0, 2), dtype=np.intp)
    pairs = [(0, 1), (1, 2), (2, 0)]
    return np.concatenate([out[:, [a, b]] for a, b in pairs])


def _max_stretch(
    base: NDArray[np.float64], posed: NDArray[np.float64], edges: NDArray[np.intp]
) -> float:
    """Worst relative edge-length change; fails closed on degenerate edges.

    A zero-length canonical edge that stays closed contributes no stretch; one
    that separates is an unbounded tear and returns ``math.inf``.
    """
    if edges.size == 0:
        return 0.0
    before = np.linalg.norm(base[edges[:, 0]] - base[edges[:, 1]], axis=1)
    after = np.linalg.norm(posed[edges[:, 0]] - posed[edges[:, 1]], axis=1)
    degenerate = before == 0.0
    if np.any(after[degenerate] > 0.0):
        return math.inf
    ok = ~degenerate
    if not ok.any():
        return 0.0
    return float(np.max(np.abs(after[ok] - before[ok]) / before[ok]))


def _rigid_distance_error(
    base: NDArray[np.float64],
    posed: NDArray[np.float64],
    rigid: NDArray[np.bool_],
) -> float:
    """Largest pairwise-distance change among fully weighted rows."""
    idx = np.flatnonzero(rigid)
    if idx.size < 2:
        return 0.0
    a, b = np.triu_indices(idx.size, k=1)
    before = base[idx]
    after = posed[idx]
    d0 = np.linalg.norm(before[a] - before[b], axis=1)
    d1 = np.linalg.norm(after[a] - after[b], axis=1)
    return float(np.max(np.abs(d1 - d0))) if d0.size else 0.0


def _delta_norm_error(
    flat_posed: NDArray[np.float64],
    fitted_posed: NDArray[np.float64],
    deltas: NDArray[np.float64],
    rigid: NDArray[np.bool_],
) -> float:
    """Largest change in identity-delta length on fully weighted rows."""
    if not rigid.any():
        return 0.0
    posed = np.linalg.norm(fitted_posed[rigid] - flat_posed[rigid], axis=1)
    bind = np.linalg.norm(deltas[rigid], axis=1)
    return float(np.max(np.abs(posed - bind)))


@dataclass(frozen=True)
class RigQcThresholds:
    """Stated Phase 1 bounds. Preconditions: positive finite values."""

    max_edge_stretch: float = DEFAULT_MAX_EDGE_STRETCH
    max_jaw_angle_deg: float = DEFAULT_MAX_JAW_ANGLE_DEG
    max_neck_angle_deg: float = DEFAULT_MAX_NECK_ANGLE_DEG

    def __post_init__(self) -> None:
        for name in ("max_edge_stretch", "max_jaw_angle_deg", "max_neck_angle_deg"):
            if _number(getattr(self, name), name) <= 0.0:
                raise RigQcContractError(f"{name} must be positive")


@dataclass(frozen=True)
class RigQcReport:
    """Gate outcome; ``passed`` is the conjunction of every stated check.

    Postconditions: ``passed`` is a bool, ``sealed_vertices_moved`` a
    non-negative int, edge stretches non-negative (``math.inf`` marks a
    degenerate-edge tear) and every other measure non-negative and finite.
    """

    passed: bool
    sealed_vertices_moved: int
    jaw_edge_stretch: float
    neck_edge_stretch: float
    jaw_rigid_distance_error: float
    neck_rigid_distance_error: float
    max_delta_norm: float
    jaw_delta_norm_error: float = 0.0
    neck_delta_norm_error: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.passed, bool):
            raise RigQcContractError("rig QC pass flag must be a bool")
        moved = self.sealed_vertices_moved
        if isinstance(moved, bool) or not isinstance(moved, int) or moved < 0:
            raise RigQcContractError("sealed_vertices_moved must be an int >= 0")
        for name in ("jaw_edge_stretch", "neck_edge_stretch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise RigQcContractError(f"{name} must be a number")
            if math.isnan(value) or value < 0.0:
                raise RigQcContractError(f"{name} must be >= 0")
        for name in (
            "jaw_rigid_distance_error",
            "neck_rigid_distance_error",
            "max_delta_norm",
            "jaw_delta_norm_error",
            "neck_delta_norm_error",
        ):
            if _number(getattr(self, name), name) < 0.0:
                raise RigQcContractError(f"{name} must be >= 0")


def evaluate_rig_qc(
    identity: HeadIdentity,
    jaw_weights: object,
    neck_weights: object,
    *,
    jaw_angle_deg: float = 25.0,
    neck_angle_deg: float = 40.0,
    faces: object = None,
    thresholds: RigQcThresholds = RigQcThresholds(),
) -> RigQcReport:
    """Probe ``identity`` under jaw-open and neck-turn rig load.

    Preconditions: ``thresholds`` is a :class:`RigQcThresholds`; weights are
    finite numeric (non-bool) arrays in [0, 1] with one entry per vertex;
    ``0 <= jaw_angle_deg <= max_jaw_angle_deg`` (jaw opens only) and
    ``|neck_angle_deg| <= max_neck_angle_deg``; faces (if given) are a numeric
    ``(F, 3)`` array indexing the vertex set. Postcondition: a report whose
    ``passed`` requires zero sealed motion, finite posed positions, fully
    weighted rows that keep pairwise distances and identity-delta norms
    (within :data:`RIGID_TOLERANCE`) and edge stretch within bound on both
    probes. Contract violations raise :class:`RigQcContractError`.
    """
    if not isinstance(identity, HeadIdentity):
        raise RigQcContractError("identity must be a HeadIdentity")
    if not isinstance(thresholds, RigQcThresholds):
        raise RigQcContractError("thresholds must be a RigQcThresholds")
    bind = np.asarray(identity.bind, dtype=float)
    rows = bind.shape[0]
    jaw_w = _weights("jaw_weights", jaw_weights, rows)
    neck_w = _weights("neck_weights", neck_weights, rows)
    jaw_deg = _number(jaw_angle_deg, "jaw_angle_deg")
    neck_deg = _number(neck_angle_deg, "neck_angle_deg")
    if not 0.0 <= jaw_deg <= thresholds.max_jaw_angle_deg:
        raise RigQcContractError("jaw_angle_deg must lie in [0, the stated bound]")
    if abs(neck_deg) > thresholds.max_neck_angle_deg:
        raise RigQcContractError("neck_angle_deg exceeds the stated bound")
    edges = (
        _edges(faces, rows) if faces is not None else np.empty((0, 2), dtype=np.intp)
    )

    deltas = np.asarray(identity.deltas, dtype=float)
    fitted = bind + deltas
    sealed = face_weights(bind, identity.boundary) == 0.0
    sealed_moved = int(np.count_nonzero(np.any(deltas[sealed] != 0.0, axis=1)))

    jaw_matrix = _rotation(np.array([0.0, 1.0, 0.0]), math.radians(jaw_deg))
    neck_matrix = _rotation(np.array([0.0, 0.0, 1.0]), math.radians(neck_deg))
    jaw_posed = _blend_rotate(fitted, jaw_w, JAW_PIVOT, jaw_matrix)
    neck_posed = _blend_rotate(fitted, neck_w, NECK_PIVOT, neck_matrix)
    jaw_flat = _blend_rotate(bind, jaw_w, JAW_PIVOT, jaw_matrix)
    neck_flat = _blend_rotate(bind, neck_w, NECK_PIVOT, neck_matrix)

    jaw_stretch = _max_stretch(jaw_flat, jaw_posed, edges)
    neck_stretch = _max_stretch(neck_flat, neck_posed, edges)
    jaw_rigid, neck_rigid = jaw_w >= 1.0, neck_w >= 1.0
    jaw_rigid_err = _rigid_distance_error(fitted, jaw_posed, jaw_rigid)
    neck_rigid_err = _rigid_distance_error(fitted, neck_posed, neck_rigid)
    jaw_norm_err = _delta_norm_error(jaw_flat, jaw_posed, deltas, jaw_rigid)
    neck_norm_err = _delta_norm_error(neck_flat, neck_posed, deltas, neck_rigid)
    max_delta = float(np.linalg.norm(deltas, axis=1).max(initial=0.0))
    finite = bool(np.isfinite(jaw_posed).all() and np.isfinite(neck_posed).all())
    passed = bool(
        finite
        and sealed_moved == 0
        and jaw_stretch <= thresholds.max_edge_stretch
        and neck_stretch <= thresholds.max_edge_stretch
        and jaw_rigid_err < RIGID_TOLERANCE
        and neck_rigid_err < RIGID_TOLERANCE
        and jaw_norm_err < RIGID_TOLERANCE
        and neck_norm_err < RIGID_TOLERANCE
    )
    return RigQcReport(
        passed=passed,
        sealed_vertices_moved=sealed_moved,
        jaw_edge_stretch=jaw_stretch,
        neck_edge_stretch=neck_stretch,
        jaw_rigid_distance_error=jaw_rigid_err,
        neck_rigid_distance_error=neck_rigid_err,
        max_delta_norm=max_delta,
        jaw_delta_norm_error=jaw_norm_err,
        neck_delta_norm_error=neck_norm_err,
    )
