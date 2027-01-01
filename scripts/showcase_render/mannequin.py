"""A featureless motion-analysis body that the source body's skeleton can pose."""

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


def _check(holds: Any, message: str) -> None:
    """Raise ``ValueError`` with ``message`` unless the contract ``holds``."""
    if not holds:
        raise ValueError(message)


def _require(
    name: str, value: Any, shape: Sequence[int | None], low=-np.inf, high=np.inf
) -> np.ndarray:
    """``value`` as finite floats in low..high, else ``ValueError`` (None: any size)."""
    raw = np.asarray(value)
    items: Any = () if value is raw else np.asarray(value, dtype=object).flat
    real = raw.dtype.kind in "iuf" and not {bool, np.bool_} & {type(i) for i in items}
    fits = [want in (None, got) for want, got in zip(shape, raw.shape, strict=False)]
    sized = raw.ndim == len(shape) and all(fits)
    valid = real and sized and np.all(np.isfinite(raw) & (raw >= low) & (raw <= high))
    _check(valid, f"{name} must be finite, {low}..{high}, of shape {shape}")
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
    _check(np.size(faces) and np.asarray(faces).dtype.kind in "iu", "faces must be int")
    _check(type(iterations) is int and iterations >= 0, "iterations must be int >= 0")
    scale = np.ones(len(out)) if strength is None else strength
    scale = _require("strength", scale, (len(out),), 0, 1)
    edges = _edges(faces)
    a, b = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    degree = np.bincount(a, minlength=len(out))[:, None]
    gain = scale[:, None] * (degree > 0)  # a vertex without edges stays put
    for _ in range(iterations):
        for step in (0.55, -0.57):
            total = np.zeros_like(out)
            np.add.at(total, a, out[b])
            out += step * gain * (total / np.maximum(degree, 1) - out)
    return out


def build(
    vertices: np.ndarray,
    faces: np.ndarray,
    weights: Any,
    iterations: int = 20,
    strength: np.ndarray | None = None,
) -> Mannequin:
    """Build the mannequin rest mesh. ``weights`` must have one row per vertex."""
    rest = smooth(vertices, faces, iterations, strength)
    _weights(weights, len(rest), None)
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
    """Vertex colours, warm left, cool right; ``steps``: bone prefix to value step."""
    steps = {} if steps is None else steps
    listed = isinstance(bones, Sequence) and isinstance(steps, Mapping)
    named = listed and all(isinstance(name, str) for name in [*bones, *steps])
    _check(named and not isinstance(bones, str), "bones and steps need string names")
    dense = _weights(weights, None, len(bones))
    _require("grey and side_tint", [grey, side_tint], (2,), 0, 1)
    value = np.ones(len(bones))
    for prefix, step in steps.items():
        _require("steps", step, (), -1)
        value[[bone.startswith(prefix) for bone in bones]] = 1 + step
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
    _check(direction.any(), "axis must not be zero")
    direction /= np.linalg.norm(direction)
    _require("half_width and radius", [half_width, radius], (2,), 0)
    offset = _require("vertices", vertices, (None, 3)) - _require("joint", joint, (3,))
    along = offset @ direction
    across = np.linalg.norm(offset - along[:, None] * direction, axis=1)
    return (np.abs(along) <= half_width) & (across <= radius)


def project(points: np.ndarray, camera: Mapping[str, Any]) -> np.ndarray:
    """Pixels of world ``points``; ``axes`` has right, down, forward unit columns."""
    _check(isinstance(camera, Mapping), "camera must be a mapping")
    shapes = {"eye": (3,), "axes": (3, 3), "f": (2,), "c": (2,)}
    eye, axes, f, c = (_require(k, camera.get(k), size) for k, size in shapes.items())
    _check(np.all(f > 0), "focal lengths must be positive")
    # Unit vectors, so the tolerance is relative; it admits float32 rotations.
    rotation = np.allclose(axes.T @ axes, np.eye(3), rtol=0, atol=1e-5)
    _check(rotation and np.linalg.det(axes) > 0, "axes must be a proper rotation")
    local = (_require("points", points, (None, 3)) - eye) @ axes
    _check(np.all(local[:, 2] > 0), "point behind the camera")
    return local[:, :2] / local[:, 2:] * f + c
