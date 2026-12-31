"""A featureless motion-analysis body derived from a skinned body mesh.

The mannequin keeps the source topology and skin weights, so the same skeleton
poses both; only rest positions are smoothed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Mannequin:
    """Rest mesh of the mannequin: smoothed vertices, source faces and weights."""

    vertices: np.ndarray
    faces: np.ndarray
    weights: Any


def _require(
    name: str, value: Any, shape: Sequence[int | None], low=-np.inf, high=np.inf
) -> np.ndarray:
    """``value`` as finite floats in low..high, else ``ValueError`` (None: any size)."""
    raw = np.asarray(value)
    items: Any = () if value is raw else np.asarray(value, dtype=object).flat
    real = raw.dtype.kind in "iuf" and not {bool, np.bool_} & {type(i) for i in items}
    sized = raw.ndim == len(shape) and all(
        want in (None, got) for want, got in zip(shape, raw.shape, strict=True)
    )
    if not (real and sized and np.all(np.isfinite(raw) & (raw >= low) & (raw <= high))):
        raise ValueError(f"{name} must be finite, {low}..{high}, of shape {shape}")
    return raw.astype(float)


def _weights(weights: Any, rows: int | None, columns: int | None) -> np.ndarray:
    """Dense skin weights (vertex by bone) from an array or a sparse matrix."""
    dense = weights.toarray() if hasattr(weights, "toarray") else weights
    return _require("weights", dense, (rows, columns), 0)


def _edges(faces: np.ndarray) -> np.ndarray:
    """Unique undirected edges of triangle or quad faces (-1 pads a triangle)."""
    pairs: list[tuple[int, int]] = []
    for face in faces:
        loop = [int(i) for i in face if i >= 0]
        pairs += zip(loop, loop[1:] + loop[:1], strict=True)
    return np.unique(np.sort(np.array(pairs), axis=1), axis=0)


def smooth(
    vertices: np.ndarray,
    faces: np.ndarray,
    iterations: int = 20,
    strength: np.ndarray | None = None,
) -> np.ndarray:
    """Taubin (volume-preserving) smoothing; ``strength`` in 0..1 per vertex."""
    out = _require("vertices", vertices, (None, 3))
    _require("faces", faces, (None, None), -1, len(out) - 1)
    if np.asarray(faces).dtype.kind not in "iu" or not np.size(faces):
        raise ValueError("faces must be a non-empty integer array")
    if type(iterations) is not int or iterations < 0:
        raise ValueError("iterations must be a non-negative int")
    scale = np.ones(len(out)) if strength is None else strength
    scale = _require("strength", scale, (len(out),), 0, 1)
    edges = _edges(faces)
    a, b = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    degree = np.maximum(np.bincount(a, minlength=len(out)), 1)[:, None]
    for _ in range(iterations):
        for step in (0.55, -0.57):
            total = np.zeros_like(out)
            np.add.at(total, a, out[b])
            delta = total / degree - out
            delta[np.bincount(a, minlength=len(out)) == 0] = 0
            out += step * scale[:, None] * delta
    return out


def build(
    vertices: np.ndarray,
    faces: np.ndarray,
    weights: Any,
    iterations: int = 20,
    strength: np.ndarray | None = None,
) -> Mannequin:
    """Build the mannequin rest mesh. ``weights`` must have one row per vertex."""
    _weights(weights, len(vertices), None)
    rest = smooth(vertices, faces, iterations, strength)
    return Mannequin(rest, np.array(faces), weights)


def _side(bone: str) -> int:
    """+1 for a left bone, -1 for a right bone, 0 on the midline."""
    lowered = bone.lower()
    return lowered.endswith((".l", "_l")) - lowered.endswith((".r", "_r"))


def segment_colours(
    weights: Any,
    bones: Sequence[str],
    grey: float = 0.2,
    side_tint: float = 0.15,
    steps: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Neutral vertex colours: value step per segment, warm left and cool right.

    ``steps`` maps a bone-name prefix to a relative value step (e.g. 0.1).
    """
    dense = _weights(weights, None, len(bones))
    _require("grey and side_tint", [grey, side_tint], (2,), 0, 1)
    value = np.ones(len(bones))
    for prefix, step in (steps or {}).items():
        _require("steps", step, (), -1)
        for i, bone in enumerate(bones):
            if bone.startswith(prefix):
                value[i] = 1 + step
    share = dense / np.maximum(dense.sum(axis=1, keepdims=True), 1e-9)
    level = grey * (share @ value)
    tint = share @ np.array([_side(b) for b in bones], dtype=float) * side_tint / 2
    return level[:, None] * np.stack([1 + tint, np.ones_like(tint), 1 - tint], axis=1)


def ring_mask(
    vertices: np.ndarray,
    joint: Sequence[float],
    axis: Sequence[float],
    half_width: float,
    radius: float,
) -> np.ndarray:
    """Vertices in a thin band around ``joint``, across the limb ``axis``."""
    direction = _require("axis", axis, (3,))
    if not direction.any():
        raise ValueError("axis must not be zero")
    direction /= np.linalg.norm(direction)
    _require("half_width and radius", [half_width, radius], (2,), 0)
    offset = _require("vertices", vertices, (None, 3)) - _require("joint", joint, (3,))
    along = offset @ direction
    across = np.linalg.norm(offset - along[:, None] * direction, axis=1)
    return (np.abs(along) <= half_width) & (across <= radius)


def project(points: np.ndarray, camera: Mapping[str, Any]) -> np.ndarray:
    """Pixels of world ``points`` for a pinhole camera (axes: right, down, forward)."""
    shapes = {"eye": (3,), "axes": (3, 3), "f": (2,), "c": (2,)}
    eye, axes, f, c = (_require(k, camera.get(k), size) for k, size in shapes.items())
    if np.any(f <= 0):
        raise ValueError("focal lengths must be positive")
    local = (_require("points", points, (None, 3)) - eye) @ axes
    if np.any(local[:, 2] <= 0):
        raise ValueError("point behind the camera")
    return local[:, :2] / local[:, 2:] * f + c
