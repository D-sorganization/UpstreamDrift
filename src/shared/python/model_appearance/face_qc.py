"""Quantitative likeness QC gate for NecroMatcher Phase 1 (#16719).

The gate combines two independent CPU checks on pose-matched held-out photos:
an OpenCV Zoo SFace embedding cosine similarity (the Zoo's own 0.363 match
threshold) and the face-box-normalised visible-landmark RMS already carried by
:func:`head_identity.landmark_rms`. Embeddings and landmarks are injected by the
caller's adapters, so this module needs neither OpenCV nor MediaPipe and never
reads a photograph, a weight file or any GPL/AGPL MakeHuman/MPFB2 code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.head_identity import landmark_rms

# OpenCV Zoo FaceRecognizerSF cosine match threshold (same-identity >= 0.363).
SFACE_COSINE_THRESHOLD = 0.363
# One twentieth of a head length: a permissive Phase 1 bound in the canonical
# head-length frame, tied to no single model checkpoint.
DEFAULT_MAX_LANDMARK_RMS = 0.05


def _number(value: object, label: str) -> float:
    """A finite real number (bools rejected); ``label`` names the contract."""
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _embedding(name: str, value: object) -> NDArray[np.float64]:
    """A non-empty, finite, non-zero 1-D embedding vector."""
    out = np.asarray(value, dtype=float)
    if out.ndim != 1 or out.size == 0 or not np.isfinite(out).all():
        raise ValueError(f"{name} embedding must be a non-empty finite vector")
    if float(np.linalg.norm(out)) == 0.0:
        raise ValueError(f"{name} embedding must be non-zero")
    return out


@dataclass(frozen=True)
class LikenessThresholds:
    """Pass bounds for the SFace and landmark halves of the gate.

    Preconditions: cosine bound finite in [-1, 1], RMS bound positive and finite.
    """

    min_sface_cosine: float = SFACE_COSINE_THRESHOLD
    max_landmark_rms: float = DEFAULT_MAX_LANDMARK_RMS

    def __post_init__(self) -> None:
        cosine = _number(self.min_sface_cosine, "min_sface_cosine threshold")
        if not -1.0 <= cosine <= 1.0:
            raise ValueError("min_sface_cosine threshold must be in [-1, 1]")
        rms = _number(self.max_landmark_rms, "max_landmark_rms threshold")
        if rms <= 0.0:
            raise ValueError("max_landmark_rms threshold must be positive")


@dataclass(frozen=True)
class LikenessScore:
    """Outcome of one gate evaluation; ``passed`` is the combined verdict."""

    sface_cosine: float
    view_landmark_rms: tuple[float, ...]
    passed: bool

    def __post_init__(self) -> None:
        cosine = _number(self.sface_cosine, "likeness sface cosine")
        if not -1.0 <= cosine <= 1.0:
            raise ValueError("likeness sface cosine must be in [-1, 1]")
        if not self.view_landmark_rms:
            raise ValueError("likeness score needs at least one view residual")
        for value in self.view_landmark_rms:
            if _number(value, "likeness view residual") < 0.0:
                raise ValueError("likeness view residual must be >= 0")
        if not isinstance(self.passed, bool):
            raise ValueError("likeness pass flag must be a bool")

    @property
    def worst_landmark_rms(self) -> float:
        """Largest held-out-view RMS; the gate fails if any view fails."""
        return max(self.view_landmark_rms)


def cosine_similarity(left: object, right: object) -> float:
    """Cosine similarity of two equal-length non-zero embeddings, in [-1, 1].

    Preconditions: both are finite non-zero 1-D vectors of the same length.
    Postcondition: a finite float in [-1, 1]; 1.0 for positively scaled copies.
    """
    first, second = _embedding("left", left), _embedding("right", right)
    if first.shape != second.shape:
        raise ValueError(f"embedding shapes disagree: {first.shape} vs {second.shape}")
    scale = float(np.linalg.norm(first) * np.linalg.norm(second))
    return float(np.clip(np.dot(first, second) / scale, -1.0, 1.0))


def score_likeness(
    probe_embedding: object,
    reference_embedding: object,
    predicted_views: Sequence[object],
    observed_views: Sequence[object],
    *,
    face_box_lengths: Sequence[float],
    thresholds: LikenessThresholds = LikenessThresholds(),
) -> LikenessScore:
    """Gate a fitted face on SFace cosine and every held-out view's landmark RMS.

    Preconditions: at least one held-out view; predicted/observed landmark sets
    and face-box lengths align; each face-box length is positive finite. Each
    view's RMS uses :func:`landmark_rms`, so occluded (non-finite) rows are
    skipped. Postcondition: deterministic, finite, non-negative residuals, and
    ``passed`` true exactly when both halves meet ``thresholds``.
    """
    cosine = cosine_similarity(probe_embedding, reference_embedding)
    if len(predicted_views) == 0:
        raise ValueError("likeness needs at least one held-out view")
    if not (len(predicted_views) == len(observed_views) == len(face_box_lengths)):
        raise ValueError("likeness predicted, observed and face box lists must align")
    residuals: list[float] = []
    for predicted, observed, box in zip(
        predicted_views, observed_views, face_box_lengths, strict=True
    ):
        length = _number(box, "each face box length")
        if length <= 0.0:
            raise ValueError("each face box length must be positive")
        residuals.append(landmark_rms(predicted, observed, norm=length))
    views = tuple(residuals)
    passed = (
        cosine >= thresholds.min_sface_cosine
        and max(views) <= thresholds.max_landmark_rms
    )
    return LikenessScore(cosine, views, passed)
