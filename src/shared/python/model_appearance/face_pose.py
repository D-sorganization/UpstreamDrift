"""Per-photo pose stage: 2D face landmarks onto the canonical head (#16719).

NecroMatcher Phase 1 slice 3: each photograph's MediaPipe Face Landmarker rows
are aligned to the canonical head's landmark rows with a scaled orthographic
camera, so :mod:`face_fit` receives views already expressed in the canonical
head-length frame of :mod:`head` (x forward, y left, z up, neck plane at z = 0).
The pose is the closed-form POS solution (pose from orthography and scale):
weighted centring, one least-squares linear map, then an SVD whose averaged
singular values give the scale and whose orthonormal rows give the rotation,
with the third row their cross product so the frame is always proper (a mirror
image fits badly and reports it; it never returns a reflected frame).

Only the image plane is used. MediaPipe's z is relative and not metric, so an
adapter drops it rather than pretending it is a depth; occluded rows arrive as
NaN and are skipped, exactly as :func:`head_identity.landmark_rms` scores them.
No photograph, checkpoint or GPL/AGPL MakeHuman/MPFB2 code is read here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.geometry import Array

_MIN_POINTS = 3
_ORTHONORMAL_TOL = 1e-6
_DEGENERATE_RATIO = 1e-9


def _points(name: str, value: object, dim: int, finite: bool = True) -> Array:
    """An (L, ``dim``) float array; ``finite`` False admits the NaN occlusion rows."""
    out = np.asarray(value, dtype=float)
    if out.ndim != 2 or out.shape[1] != dim or len(out) == 0:
        raise ValueError(
            f"{name} must be a non-empty (L, {dim}) array, got {out.shape}"
        )
    if finite and not np.isfinite(out).all():
        raise ValueError(f"{name} must be finite")
    return out


def _weights(value: object, count: int) -> Array:
    """One finite non-negative weight per landmark, not all zero."""
    out = np.ones(count) if value is None else np.asarray(value, dtype=float)
    if out.shape != (count,) or not np.isfinite(out).all() or (out < 0.0).any():
        raise ValueError(f"landmark weights must be {count} finite values >= 0")
    if not (out > 0.0).any():
        raise ValueError("landmark weights must not be all zero")
    return out


@dataclass(frozen=True)
class PhotoPose:
    """Scaled orthographic pose of one photo on the canonical landmarks.

    ``image = scale * rotation[:2] @ X + translation`` for a canonical point X,
    in pixels. Preconditions: positive finite scale, a proper orthonormal 3x3
    rotation, a finite 2-vector translation and a finite non-negative residual.
    """

    scale: float
    rotation: Array
    translation: Array
    residual_rms: float

    def __post_init__(self) -> None:
        scale, residual = float(self.scale), float(self.residual_rms)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError("photo pose scale must be positive and finite")
        if not math.isfinite(residual) or residual < 0.0:
            raise ValueError("photo pose residual must be finite and >= 0")
        rotation = np.asarray(self.rotation, dtype=float)
        if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
            raise ValueError("photo pose rotation must be a finite 3x3 matrix")
        if (
            not np.allclose(rotation @ rotation.T, np.eye(3), atol=_ORTHONORMAL_TOL)
            or abs(np.linalg.det(rotation) - 1.0) > _ORTHONORMAL_TOL
        ):
            raise ValueError("photo pose rotation must be proper orthonormal")
        translation = np.asarray(self.translation, dtype=float)
        if translation.shape != (2,) or not np.isfinite(translation).all():
            raise ValueError("photo pose translation must be a finite 2-vector")
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "translation", translation)
        object.__setattr__(self, "residual_rms", residual)

    def project(self, points: object) -> Array:
        """Image-plane (L, 2) positions of canonical (L, 3) points.

        Non-finite rows (occluded landmarks) propagate as non-finite rows.
        """
        canonical = _points("canonical landmarks", points, 3, finite=False)
        return self.scale * canonical @ self.rotation[:2].T + self.translation


def estimate_photo_pose(
    model: object, observed: object, weights: object = None
) -> PhotoPose:
    """Fit a scaled orthographic pose of one photo onto canonical landmarks.

    ``model`` are the canonical (L, 3) landmark rows in head lengths,
    ``observed`` the photo's (L, 2) pixel rows (non-finite rows occluded) and
    ``weights`` optional per-landmark confidence (default: all ones).

    Preconditions: matching row counts; finite model; at least three visible
    rows with positive weight; model rows spanning at least a plane; image
    rows not collapsed to one point or one line.
    Postconditions: a valid :class:`PhotoPose` whose rotation is proper
    orthonormal, bitwise repeatable for fixed inputs; the residual reports a
    mirror image or inconsistent rows instead of being fitted away.
    """
    canonical = _points("canonical landmarks", model, 3)
    image = _points("photo landmarks", observed, 2, finite=False)
    if len(image) != len(canonical):
        raise ValueError(
            f"canonical and photo landmarks disagree in shape: "
            f"{canonical.shape} against {image.shape}"
        )
    weight = _weights(weights, len(canonical))
    visible = np.isfinite(image).all(axis=1) & (weight > 0.0)
    count = int(visible.sum())
    if count < _MIN_POINTS:
        raise ValueError(f"a pose fit needs at least {_MIN_POINTS} visible landmarks")
    points, rows, weight = canonical[visible], image[visible], weight[visible]
    total = weight.sum()
    model_mean = (weight[:, None] * points).sum(axis=0) / total
    image_mean = (weight[:, None] * rows).sum(axis=0) / total
    root = np.sqrt(weight)[:, None]
    centred_model = (points - model_mean) * root
    centred_image = (rows - image_mean) * root
    if np.linalg.matrix_rank(centred_model) < 2:
        raise ValueError("canonical landmarks are collinear or degenerate")
    linear = np.linalg.lstsq(centred_model, centred_image, rcond=None)[0].T
    left, singular, right = np.linalg.svd(linear, full_matrices=False)
    if singular[0] <= 0.0 or singular[1] <= singular[0] * _DEGENERATE_RATIO:
        raise ValueError("photo landmarks are degenerate (one point or one line)")
    scale = float(singular.mean())
    plane = left @ right
    rotation = np.vstack([plane, np.cross(plane[0], plane[1])])
    translation = image_mean - scale * plane @ model_mean
    residual = rows - (scale * points @ plane.T + translation)
    rms = float(np.sqrt(np.mean(np.sum(residual * residual, axis=1))))
    return PhotoPose(scale, rotation, translation, rms)


def canonical_landmarks(pose: PhotoPose, observed: object, model: object) -> Array:
    """Observed landmarks lifted into the canonical head frame at model depth.

    Each visible observed row becomes the point on its camera ray whose depth
    along the view axis equals the model landmark's own depth, so the result
    projects exactly back onto ``observed`` while keeping the canonical
    silhouette's front/back ordering. Occluded rows stay non-finite.

    Preconditions: a :class:`PhotoPose`, finite (L, 3) model rows and matching
    (L, 2) observed rows.
    """
    if not isinstance(pose, PhotoPose):
        raise TypeError(
            "canonical_landmarks needs a PhotoPose from estimate_photo_pose"
        )
    canonical = _points("canonical landmarks", model, 3)
    image = _points("photo landmarks", observed, 2, finite=False)
    if len(image) != len(canonical):
        raise ValueError(
            f"canonical and photo landmarks disagree in shape: "
            f"{canonical.shape} against {image.shape}"
        )
    depth = canonical @ pose.rotation[2]
    camera = np.column_stack([(image - pose.translation) / pose.scale, depth])
    return camera @ pose.rotation
