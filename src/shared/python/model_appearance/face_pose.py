"""Per-photo pose alignment into the canonical head frame (#16719).

NecroMatcher Phase 1 slice 4: :func:`~face_fit.fit_face_identity` takes each
photo's landmarks already in the canonical head-length frame (x forward, y
left, z up, neck plane at z = 0, skin vertex at z = 1). This module is that
pose stage. One photo's 3D landmarks, in whatever frame and units the detector
reports, are mapped onto the canonical head by a weighted similarity transform
(Umeyama 1991: rotation, uniform scale, translation) estimated in closed form.

The transform is solved only on *rigid anchors*: landmark rows that no identity
or expression column of the fit basis can move. Anchoring on movable rows would
let scale and rotation soak up part of the face shape (a wider face reads as a
closer camera), so the default refuses them and a caller who wants eye corners
or the nose bridge must name an explicit reach tolerance. Sealed rows of
:func:`~head_identity.face_weights` (hairline, ears, neck ring) are rigid by
construction, because the basis zeroes them.

Fail-closed contracts: fewer than three visible anchors, or collinear anchors,
raise instead of returning an ill-posed pose; a mirrored photo raises instead of
fitting a reflection (the rotation always has determinant +1); occluded rows
stay non-finite so the fit skips them. Nothing here imports a detector, reads a
photograph or touches GPL/AGPL code: the MediaPipe index map is a later slice.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.face_fit import FaceBasis
from src.shared.python.model_appearance.geometry import Array

# Three non-collinear points fix a proper rotation; fewer leave a free axis.
MIN_ANCHORS = 3
# Second singular value of the centred anchors relative to the first; below
# this the anchors lie on a line within round-off and the roll is unobservable.
DEFAULT_COLLINEAR_TOLERANCE = 1e-6
# A mirror is refused only when the third anchor axis is at least this thick
# relative to the first; thinner, a reflection is within detector noise of a
# rotation, so the proper rotation is kept and the residual reports the rest.
DEFAULT_MIRROR_TOLERANCE = 0.01
# Rigid means unmoved: the default refuses any anchor a basis column can shift.
DEFAULT_MAX_ANCHOR_REACH_HEAD_LENGTHS = 0.0


def _points(name: str, value: object, rows: int | None = None) -> Array:
    """A float (N, 3) array; non-finite rows are allowed and mean occluded."""
    out = np.asarray(value, dtype=float)
    if out.ndim != 2 or out.shape[1] != 3 or (rows is not None and len(out) != rows):
        want = f"({rows}, 3)" if rows is not None else "(N, 3)"
        raise ValueError(f"{name} must have shape {want}, got {out.shape}")
    return out


def _weights(value: object, rows: int) -> Array:
    """Finite non-negative per-row anchor weights (uniform when omitted)."""
    if value is None:
        return np.ones(rows)
    weights = np.asarray(value, dtype=float)
    if weights.shape != (rows,):
        raise ValueError(
            f"anchor weights must have shape ({rows},), got {weights.shape}"
        )
    if not np.isfinite(weights).all() or np.any(weights < 0.0):
        raise ValueError("anchor weights must be finite and non-negative")
    return weights


def _rows(value: object, rows: int) -> NDArray[np.int64]:
    """Unique in-range row indices into a landmark set."""
    index = np.asarray(value)
    if (
        index.ndim != 1
        or (index.size and not np.issubdtype(index.dtype, np.integer))
        or (index.size and (index.min() < 0 or index.max() >= rows))
        or len(np.unique(index)) != len(index)
    ):
        raise ValueError(f"anchor rows must be unique in-range indices, got {index}")
    return index.astype(np.int64)


def basis_reach(basis: FaceBasis) -> Array:
    """Per landmark row, the largest shift any single basis column produces."""
    columns = [basis.identity, basis.expression]
    reach = np.zeros(len(basis.vertex_indices))
    for block in columns:
        if block.shape[2]:
            reach = np.maximum(reach, np.linalg.norm(block, axis=1).max(axis=1))
    return reach


def rigid_anchor_rows(
    basis: FaceBasis, max_reach: float = DEFAULT_MAX_ANCHOR_REACH_HEAD_LENGTHS
) -> NDArray[np.int64]:
    """Landmark rows no identity or expression column moves past ``max_reach``."""
    if not math.isfinite(max_reach) or max_reach < 0.0:
        raise ValueError("max_reach must be finite and non-negative")
    return np.flatnonzero(basis_reach(basis) <= max_reach).astype(np.int64)


@dataclass(frozen=True)
class PoseAlignment:
    """A photo-to-canonical similarity transform, ``x -> scale * R @ x + t``.

    ``anchor_rows`` are the rows actually used (visible, positive weight) and
    ``anchor_rms`` their unweighted residual in canonical head lengths.
    Invariants: ``rotation`` is proper orthonormal; ``scale`` positive finite.
    """

    rotation: Array
    scale: float
    translation: Array
    anchor_rows: NDArray[np.int64]
    anchor_rms: float

    def __post_init__(self) -> None:
        rotation = np.asarray(self.rotation, dtype=float)
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            raise ValueError("rotation must be a finite 3x3 matrix")
        if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-9):
            raise ValueError("rotation must be orthonormal")
        if np.linalg.det(rotation) <= 0.0:
            raise ValueError("rotation must be proper (determinant +1)")
        translation = np.asarray(self.translation, dtype=float)
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError("translation must be a finite 3-vector")
        if not math.isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("scale must be positive and finite")
        if not math.isfinite(self.anchor_rms) or self.anchor_rms < 0.0:
            raise ValueError("anchor_rms must be finite and non-negative")
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)
        object.__setattr__(self, "anchor_rows", np.asarray(self.anchor_rows, np.int64))

    def apply(self, points: object) -> Array:
        """Map (N, 3) photo points into the canonical frame; occluded rows stay NaN."""
        source = _points("points", points)
        out = self.scale * source @ self.rotation.T + self.translation
        out[~np.isfinite(source).all(axis=1)] = np.nan
        return out


def _check_spread(name: str, centred: Array, tolerance: float) -> None:
    """Refuse anchors that lie on a line (or a point) within ``tolerance``."""
    spread = np.linalg.svd(centred, compute_uv=False)
    if spread[0] <= 0.0 or spread[1] <= tolerance * spread[0]:
        raise ValueError(
            f"the {name} anchors are collinear: a pose needs {MIN_ANCHORS} "
            "non-collinear visible anchors"
        )


def _proper_rotation(cross: Array) -> tuple[Array, Array]:
    """Umeyama's rotation and its sign matrix; refuses a clear reflection."""
    left, values, right_t = np.linalg.svd(cross)
    sign = np.ones(3)
    if np.linalg.det(left) * np.linalg.det(right_t) < 0.0:
        if values[2] > DEFAULT_MIRROR_TOLERANCE * values[0]:
            raise ValueError(
                "the photo landmarks are mirrored: the best fit is a reflection, "
                "which a head pose cannot be (un-mirror the image first)"
            )
        sign[2] = -1.0  # near-coplanar anchors: keep the proper rotation
    return left @ np.diag(sign) @ right_t, values * sign


def estimate_pose(
    photo: object,
    reference: object,
    anchor_rows: Sequence[int] | NDArray[np.integer],
    weights: object = None,
    *,
    collinear_tolerance: float = DEFAULT_COLLINEAR_TOLERANCE,
) -> PoseAlignment:
    """Weighted least-squares similarity taking ``photo`` anchors onto ``reference``.

    Preconditions: ``photo`` and finite ``reference`` share shape (L, 3); unique
    in-range ``anchor_rows``; finite non-negative ``weights``; at least
    :data:`MIN_ANCHORS` visible positive-weight anchors, non-collinear on both
    sides; the optimum not a reflection. Postconditions: a proper rotation,
    positive scale, bitwise-repeatable for fixed inputs.
    """
    if not math.isfinite(collinear_tolerance) or not 0.0 < collinear_tolerance < 1.0:
        raise ValueError("collinear_tolerance must lie in (0, 1)")
    target = _points("reference landmarks", reference)
    if not np.isfinite(target).all():
        raise ValueError("reference landmarks must be finite")
    source = _points("photo landmarks", photo, len(target))
    rows = _rows(anchor_rows, len(target))
    every = _weights(weights, len(target))
    used = rows[np.isfinite(source[rows]).all(axis=1) & (every[rows] > 0.0)]
    if len(used) < MIN_ANCHORS:
        raise ValueError(
            f"a pose needs {MIN_ANCHORS} visible positive-weight anchors, "
            f"got {len(used)}"
        )
    w = every[used] / every[used].sum()
    src, dst = source[used], target[used]
    src_mean, dst_mean = w @ src, w @ dst
    src_c, dst_c = src - src_mean, dst - dst_mean
    root = np.sqrt(w)[:, None]
    _check_spread("photo", root * src_c, collinear_tolerance)
    _check_spread("reference", root * dst_c, collinear_tolerance)
    rotation, signed = _proper_rotation((w[:, None] * dst_c).T @ src_c)
    scale = float(signed.sum() / (w @ np.sum(src_c * src_c, axis=1)))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"the anchors give a non-positive scale ({scale})")
    translation = dst_mean - scale * rotation @ src_mean
    residual = scale * src @ rotation.T + translation - dst
    rms = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
    return PoseAlignment(rotation, scale, translation, used, rms)


def align_view(
    basis: FaceBasis,
    photo: object,
    anchor_rows: Sequence[int] | NDArray[np.integer] | None = None,
    weights: object = None,
    *,
    max_anchor_reach: float = DEFAULT_MAX_ANCHOR_REACH_HEAD_LENGTHS,
) -> tuple[Array, PoseAlignment]:
    """One photo's landmarks in the canonical frame, ready for the face fit.

    ``photo`` holds the basis landmark rows in the detector's frame, non-finite
    rows occluded. Anchors default to every rigid row; explicit anchors a basis
    column moves past ``max_anchor_reach`` are refused, so identity cannot leak
    into the pose. Returns the aligned (L, 3) view and its :class:`PoseAlignment`.
    """
    if not math.isfinite(max_anchor_reach) or max_anchor_reach < 0.0:
        raise ValueError("max_anchor_reach must be finite and non-negative")
    reference = basis.bind[basis.vertex_indices]
    reach = basis_reach(basis)
    if anchor_rows is None:
        rows = rigid_anchor_rows(basis, max_anchor_reach)
    else:
        rows = _rows(anchor_rows, len(reference))
        moving = rows[reach[rows] > max_anchor_reach]
        if len(moving):
            raise ValueError(
                f"anchor rows {moving.tolist()} move up to "
                f"{float(reach[moving].max()):.4f} head lengths under the fit "
                f"basis, past max_anchor_reach={max_anchor_reach}"
            )
    pose = estimate_pose(photo, reference, rows, weights)
    return pose.apply(photo), pose
