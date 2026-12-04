"""Aligned broadcast-overlay composition for the Tiger 2000 comparison (#16056).

The #15837 showcase only ever stitched the source frame and the MuJoCo render
into halves of one image, so nothing proved the two views shared a geometry.
This module adds the missing seam: a scale-plus-translation registration fitted
against measured broadcast landmarks, an alpha-over composition that uses it,
and the facing block that goes in the receipt. Rotation is deliberately absent
from the fit -- both views are upright views of the same swing, so a rotation
term would soak up exactly the reversed-facing error :mod:`tiger_facing`
exists to catch.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from . import _validation as _v

RGB8 = NDArray[np.uint8]
#: a posed golfer with no measurable forward lean has no readable facing
_MIN_LEAN_M: Final[float] = 1.0e-6


@dataclass(frozen=True, slots=True)
class SimilarityFit:
    """Uniform-scale plus-translation map from model-render to broadcast pixels."""

    scale: float
    offset_x_px: float
    offset_y_px: float
    residual_px: float
    pair_count: int

    def __post_init__(self) -> None:
        """Require a positive scale and a finite, non-negative residual."""
        _v.check_pos_float(self.scale, "scale")
        _v.check_nonneg_float(self.residual_px, "residual_px")
        _v.check_pos_int(self.pair_count, "pair_count")

    def map(self, xy: tuple[float, float]) -> tuple[float, float]:
        """Broadcast pixel coordinate of model-render pixel ``xy``."""
        return (
            self.scale * float(xy[0]) + self.offset_x_px,
            self.scale * float(xy[1]) + self.offset_y_px,
        )


def fit_similarity(
    model_px: Mapping[str, tuple[float, float]],
    frame_px: Mapping[str, tuple[float, float]],
) -> SimilarityFit:
    """Least-squares scale+translation taking ``model_px`` onto ``frame_px``.

    Postcondition: :attr:`SimilarityFit.residual_px` is the RMS distance
    between the mapped model landmarks and their broadcast counterparts, so a
    small value is measured evidence of alignment, not a claim about the crop.

    Raises:
        ValueError: fewer than two shared landmark names (which cannot pin both
            scale and translation), a non-finite coordinate, or coincident
            model landmarks.
    """
    names = sorted(set(model_px) & set(frame_px))
    if len(names) < 2:
        raise ValueError(
            f"alignment needs at least 2 shared landmarks, got {len(names)}: {names}"
        )
    model = np.array([model_px[n] for n in names], dtype=np.float64)
    frame = np.array([frame_px[n] for n in names], dtype=np.float64)
    if not np.isfinite(model).all() or not np.isfinite(frame).all():
        raise ValueError("landmark pixels must all be finite")
    centred, target = model - model.mean(axis=0), frame - frame.mean(axis=0)
    spread = float((centred * centred).sum())
    if spread <= 1e-12:
        raise ValueError("model landmarks are coincident; scale is unidentifiable")
    scale = float((centred * target).sum()) / spread
    offset = frame.mean(axis=0) - scale * model.mean(axis=0)
    residual = float(
        np.sqrt(np.mean(((scale * model + offset - frame) ** 2).sum(axis=1)))
    )
    return SimilarityFit(
        scale=scale,
        offset_x_px=float(offset[0]),
        offset_y_px=float(offset[1]),
        residual_px=residual,
        pair_count=len(names),
    )


def compose_aligned_overlay(
    frame: RGB8, model: RGB8, fit: SimilarityFit, *, alpha: float = 0.55
) -> RGB8:
    """Alpha-over the scaled RGBA ``model`` layer placed by ``fit`` on ``frame``.

    Postcondition: the result has the shape of ``frame``; pixels the scaled
    layer never reaches are returned unchanged.
    """
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be (H, W, 3) uint8")
    if model.ndim != 3 or model.shape[2] != 4:
        raise ValueError("model layer must be (H, W, 4) uint8 RGBA")
    if not 0.0 <= _v.check_strict_float(alpha, "alpha") <= 1.0:
        raise ValueError("alpha must lie in [0, 1]")
    height, width = frame.shape[:2]
    scale = fit.scale
    rows = (
        (np.arange(max(1, int(round(model.shape[0] * scale)))) / scale)
        .astype(np.int64)
        .clip(0, model.shape[0] - 1)
    )
    cols = (
        (np.arange(max(1, int(round(model.shape[1] * scale)))) / scale)
        .astype(np.int64)
        .clip(0, model.shape[1] - 1)
    )
    placed = model[rows[:, None], cols[None, :]]
    left, top = int(round(fit.offset_x_px)), int(round(fit.offset_y_px))
    dest_rows = slice(max(0, top), min(height, top + placed.shape[0]))
    dest_cols = slice(max(0, left), min(width, left + placed.shape[1]))
    out = frame.astype(np.float32)
    if dest_rows.start >= dest_rows.stop or dest_cols.start >= dest_cols.stop:
        return out.astype(np.uint8)
    cell = placed[
        dest_rows.start - top : dest_rows.stop - top,
        dest_cols.start - left : dest_cols.stop - left,
    ]
    weight = (cell[:, :, 3:4].astype(np.float32) / 255.0) * alpha
    target = out[dest_rows, dest_cols]
    target[:] = target * (1.0 - weight) + cell[:, :, :3].astype(np.float32) * weight
    return out.astype(np.uint8)


def model_facing_xy(model: Any, data: Any) -> tuple[float, float]:
    """Unit horizontal facing axis of a posed golfer: pelvis toward head.

    At address the body bends from the hips toward the ball, so the head's
    offset from the pelvis is the facing direction of the pose actually being
    rendered. Reading it from the posed kinematics rather than from a stored
    camera angle means a torso rotation applied to the pose moves the camera
    requirement with it, which is what the #15837 showcase failed to do.

    Raises:
        ValueError: the model has no pelvis or head body, or the pose is too
            upright for a horizontal facing to be read.
    """
    names = [model.body(i).name or "" for i in range(model.nbody)]

    def position(suffix: str) -> np.ndarray:
        matches = [i for i, name in enumerate(names) if name.endswith(suffix)]
        if not matches:
            raise ValueError(f"model has no body whose name ends in {suffix!r}")
        return np.asarray(data.xpos[matches[0]], dtype=np.float64)

    lean = (position("/Head") - position("LowerTorso"))[:2]
    if float(np.linalg.norm(lean)) < _MIN_LEAN_M:
        raise ValueError(
            "posed golfer has no horizontal forward lean to read facing from"
        )
    return tuple(float(v) for v in lean / np.linalg.norm(lean))  # type: ignore[return-value]
