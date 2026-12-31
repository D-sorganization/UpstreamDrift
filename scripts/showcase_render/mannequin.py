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
    out = np.array(vertices, dtype=float)
    edges = _edges(faces)
    a, b = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    degree = np.maximum(np.bincount(a, minlength=len(out)), 1)[:, None]
    scale = np.ones(len(out)) if strength is None else np.clip(strength, 0, 1)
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
    if weights.shape[0] != len(vertices):
        raise ValueError("weights must have one row per vertex of the body")
    return Mannequin(
        smooth(vertices, faces, iterations, strength), np.array(faces), weights
    )


def _side(bone: str) -> int:
    """+1 for a left bone, -1 for a right bone, 0 on the midline."""
    lowered = bone.lower()
    if lowered.endswith((".l", "_l")):
        return 1
    return -1 if lowered.endswith((".r", "_r")) else 0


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
    dense = weights.toarray() if hasattr(weights, "toarray") else np.asarray(weights)
    if dense.shape[1] != len(bones):
        raise ValueError("weights columns must match the bone names")
    value = np.ones(len(bones))
    for i, bone in enumerate(bones):
        for prefix, step in (steps or {}).items():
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
    direction = np.asarray(axis, float) / np.linalg.norm(axis)
    offset = np.asarray(vertices) - np.asarray(joint, float)
    along = offset @ direction
    across = np.linalg.norm(offset - along[:, None] * direction, axis=1)
    return (np.abs(along) <= half_width) & (across <= radius)


def project(points: np.ndarray, camera: Mapping[str, Any]) -> np.ndarray:
    """Pixels of world ``points`` for a pinhole camera (axes: right, down, forward)."""
    local = (np.asarray(points, float) - camera["eye"]) @ np.asarray(camera["axes"])
    if np.any(local[:, 2] <= 0):
        raise ValueError("point behind the camera")
    return local[:, :2] / local[:, 2:] * camera["f"] + camera["c"]
