"""Permissive keypoint-to-IK preview seed (#16390 WP-1).

The quick preview is a single-view, browser-side detector pass: fast and
allowed to be incomplete. This adapter maps whatever a detector reported onto
the articulated model's landmarks and hands the result to the image-space IK:

* any registered layout is accepted; a joint the layout does not name, or a
  derived midpoint with an unobserved parent, stays unobserved -- no midpoint
  is invented from one side.
* a tuple source (hands = both wrists) is observed only when every source is.
* low-confidence detections are masked and gaps never interpolated: an
  unobserved landmark is ``NaN`` pixels with weight 0.
* every output carries :data:`PROVENANCE_TAG` (``model_scenario``) and is
  non-authoritative under ADR 0041 -- a preview seed, never a measurement.

Coverage is reported per landmark so a caller can refuse a thin preview
before spending an IK solve on it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from src.shared.python.core.contracts import require

from ...markerless_output_contract import WP1_PREVIEW, ModelScenarioClaim
from ..cameras import PinholeCamera
from ..layouts import DERIVED, resolve_joint
from ..skeleton import JOINT_NAMES
from .fit import FitOptions, ModelFit
from .fit2d import fit_trajectory_2d, frame_index
from .kinematics import ArticulatedModel
from .session import LandmarkMap

Array = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]

PROVENANCE_TAG = "model_scenario"
DEFAULT_MIN_CONFIDENCE = 0.3
DEFAULT_WINDOW_S = 1.75
MIN_WINDOW_S = 1.5
MAX_WINDOW_S = 2.0


@dataclass(frozen=True)
class PreviewSeed:
    """Model-landmark observations for one preview, badged non-authoritative."""

    fps: float
    frames: int
    landmark_names: tuple[str, ...]
    keypoints_px: Array  # (T, L, 2); NaN where unobserved
    confidence: Array  # (T, L); 0 where unobserved
    source_layout: str
    min_confidence: float
    provenance_tag: str = PROVENANCE_TAG
    authoritative: bool = False

    def __post_init__(self) -> None:
        """Enforce the WP-1 authority badge and the seed's array contract."""
        ModelScenarioClaim(
            WP1_PREVIEW, "quick_preview", self.provenance_tag, self.authoritative
        )
        require(
            bool(np.isfinite(self.fps) and self.fps > 0),
            "fps must be positive",
            self.fps,
        )
        require(
            self.keypoints_px.shape == (self.frames, len(self.landmark_names), 2),
            "keypoints_px must be (frames, landmarks, 2)",
            self.keypoints_px.shape,
        )
        require(
            self.confidence.shape == (self.frames, len(self.landmark_names)),
            "confidence must be (frames, landmarks)",
            self.confidence.shape,
        )
        require(
            bool(np.all(np.isfinite(self.confidence))),
            "confidence must be finite",
            self.confidence,
        )
        require(
            bool(np.all((self.confidence >= 0) & (self.confidence <= 1))),
            "confidence must be in [0, 1]",
            self.confidence,
        )

    @property
    def observed(self) -> Mask:
        """``(T, L)`` mask of landmarks the detector actually supports."""
        return self.confidence > 0

    def coverage(self) -> dict[str, float]:
        """Observed fraction of frames per landmark (0 when never seen)."""
        observed = self.observed
        return {
            name: float(observed[:, k].mean())
            for k, name in enumerate(self.landmark_names)
        }

    def fit_inputs(self) -> tuple[Array, Array]:
        """``(T, 1, L, 2)`` pixels and ``(T, 1, L)`` confidence for the IK."""
        return self.keypoints_px[:, None], self.confidence[:, None]

    def per_frame_motion(self) -> Array:
        """Summed pixel displacement of landmarks observed in both frames.

        Only a landmark observed in two consecutive frames contributes, so a
        detector dropout never invents motion and a gap is never bridged.
        """
        speed = np.zeros(self.frames)
        if self.frames < 2:
            return speed
        observed = self.observed & np.isfinite(self.keypoints_px).all(axis=2)
        paired = observed[1:] & observed[:-1]
        delta = np.diff(self.keypoints_px, axis=0)
        step = np.linalg.norm(np.where(paired[..., None], delta, 0.0), axis=2)
        speed[1:] = step.sum(axis=1)
        return speed

    def peak_motion_frame(self) -> int:
        """Frame of peak observed motion; ties resolve to the earliest frame."""
        require(bool(self.observed.any()), "need at least one observed landmark")
        return int(np.argmax(self.per_frame_motion()))

    def trim_swing_window(self, window_s: float = DEFAULT_WINDOW_S) -> PreviewSeed:
        """Trim to a 1.5-2.0 s window centred on peak observed motion.

        Precondition: ``window_s`` is in ``[1.5, 2.0]`` seconds and at least
        one landmark is observed. Postcondition: the result is a contiguous
        slice of this seed -- same badge and metadata, NaN gaps preserved,
        nothing interpolated -- or this seed when it is already shorter than
        the window.
        """
        require(
            MIN_WINDOW_S <= window_s <= MAX_WINDOW_S,
            "window_s must be in [1.5, 2.0] s",
            window_s,
        )
        peak = self.peak_motion_frame()
        length = max(1, int(round(window_s * self.fps)))
        if length >= self.frames:
            return self
        start = min(max(peak - (length - 1) // 2, 0), self.frames - length)
        stop = start + length
        return PreviewSeed(
            fps=self.fps,
            frames=length,
            landmark_names=self.landmark_names,
            keypoints_px=self.keypoints_px[start:stop].copy(),
            confidence=self.confidence[start:stop].copy(),
            source_layout=self.source_layout,
            min_confidence=self.min_confidence,
            provenance_tag=self.provenance_tag,
            authoritative=self.authoritative,
        )


@dataclass(frozen=True)
class PreviewFit:
    """An IK result that inherits the seed's preview badge."""

    seed: PreviewSeed
    fit: ModelFit
    provenance_tag: str = PROVENANCE_TAG
    authoritative: bool = False

    def __post_init__(self) -> None:
        """Enforce that an IK result carries the WP-1 preview badge."""
        ModelScenarioClaim(
            WP1_PREVIEW, "quick_preview", self.provenance_tag, self.authoritative
        )


def _frame_joints(
    names: Sequence[str],
    keypoints_px: Array,
    confidence: Array,
    min_confidence: float,
) -> tuple[Array, Array]:
    """One frame on the reconstruct joint set, permissively.

    Postcondition: unobserved joints are NaN pixels with confidence 0.
    """
    index = {name: i for i, name in enumerate(names)}
    out_px = np.full((len(JOINT_NAMES), 2), np.nan)
    out_conf = np.zeros(len(JOINT_NAMES))
    for j, name in enumerate(JOINT_NAMES):
        source = resolve_joint(name, index)
        if source is not None:
            px, conf = keypoints_px[source], float(confidence[source])
        elif name in DERIVED and all(p in index for p in DERIVED[name]):
            a, b = (index[p] for p in DERIVED[name])
            px = 0.5 * (keypoints_px[a] + keypoints_px[b])
            conf = float(min(confidence[a], confidence[b]))
            if not np.isfinite(keypoints_px[[a, b]]).all():
                px, conf = np.full(2, np.nan), 0.0
        else:
            continue
        if conf > 0 and conf >= min_confidence and np.isfinite(px).all():
            out_px[j], out_conf[j] = px, conf
    return out_px, out_conf


def _landmark_row(
    joints_px: Array,
    joints_conf: Array,
    landmark_map: LandmarkMap,
    model: ArticulatedModel,
) -> tuple[Array, Array]:
    """One frame on the model's landmark set; tuple sources need every source."""
    out_px = np.full((len(model.landmark_names), 2), np.nan)
    out_conf = np.zeros(len(model.landmark_names))
    for k, name in enumerate(model.landmark_names):
        source = landmark_map.to_reconstruct.get(name)
        if source is None:
            continue
        sources = (source,) if isinstance(source, str) else tuple(source)
        cols = [JOINT_NAMES.index(s) for s in sources]
        if (joints_conf[cols] <= 0).any() or not np.isfinite(joints_px[cols]).all():
            continue
        out_px[k] = joints_px[cols].mean(axis=0)
        out_conf[k] = float(joints_conf[cols].min())
    return out_px, out_conf


def preview_seed(
    payload: Mapping[str, Any],
    landmark_map: LandmarkMap,
    model: ArticulatedModel,
    *,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> PreviewSeed:
    """Map a permissive ``view-observations`` payload onto model landmarks.

    Preconditions: ``payload`` has a positive fps, a named detector layout and
    at least one frame; every frame's pixels are ``(K, 2)`` and confidence
    ``(K,)`` for the same ``K`` names; ``min_confidence`` is in ``[0, 1]``.
    Postcondition: ``(T, L)`` arrays where unobserved landmarks are ``NaN``
    pixels with confidence 0 -- nothing is interpolated -- and at least one
    landmark is observed.
    """
    require(0 <= min_confidence <= 1, "min_confidence in [0, 1]", min_confidence)
    fps = float(payload.get("fps") or 0.0)
    require(np.isfinite(fps) and fps > 0, "payload must state a positive fps", fps)
    layout = payload.get("detector_layout") or {}
    names = [str(n) for n in layout.get("keypoint_names") or ()]
    require(bool(names), "detector_layout must name its keypoints")
    rows = payload.get("frames") or ()
    require(len(rows) > 0, "payload has no frames")

    frames_seen: list[tuple[int, Array, Array]] = []
    for row in rows:
        require("time_s" in row, "frame must state time_s")
        px = np.asarray(row["keypoints_px"], dtype=float)
        conf = np.asarray(row["confidence"], dtype=float)
        require(px.ndim == 2 and px.shape[1] == 2, "keypoints_px (K, 2)", px.shape)
        require(conf.shape == (px.shape[0],), "confidence (K,)", conf.shape)
        require(px.shape[0] == len(names), "row per layout name", px.shape[0])
        t = frame_index(row, fps)
        require(t >= 0, "frame time must be non-negative", t)
        joints_px, joints_conf = _frame_joints(names, px, conf, min_confidence)
        frames_seen.append(
            (t, *_landmark_row(joints_px, joints_conf, landmark_map, model))
        )

    frames = max(t for t, _, _ in frames_seen) + 1
    keypoints_px = np.full((frames, len(model.landmark_names), 2), np.nan)
    confidence = np.zeros((frames, len(model.landmark_names)))
    for t, landmark_px, landmark_conf in frames_seen:
        keypoints_px[t], confidence[t] = landmark_px, landmark_conf
    require(bool((confidence > 0).any()), "no landmark observed in any frame")
    return PreviewSeed(
        fps=fps,
        frames=frames,
        landmark_names=tuple(model.landmark_names),
        keypoints_px=keypoints_px,
        confidence=confidence,
        source_layout=str(layout.get("name") or ""),
        min_confidence=min_confidence,
    )


def fit_preview_ik(
    seed: PreviewSeed,
    model: ArticulatedModel,
    camera: PinholeCamera,
    *,
    lengths_m: Mapping[str, float] | None = None,
    options: FitOptions | None = None,
) -> PreviewFit:
    """Run the single-view image-space IK on a preview seed.

    Preconditions: at least two frames, the model's first landmark (the root)
    observed somewhere, and a camera with the preview's provisional
    calibration. Postcondition: the fit inherits the seed's badge.
    """
    keypoints_px, confidence = seed.fit_inputs()
    require(seed.frames >= 2, "need at least two frames for an IK preview", seed.frames)
    require(
        bool((seed.confidence[:, 0] > 0).any()),
        "the root landmark must be observed in some frame",
    )
    fit = fit_trajectory_2d(
        model,
        keypoints_px,
        confidence,
        [camera],
        seed.fps,
        lengths_m=lengths_m,
        options=options,
    )
    return PreviewFit(seed=seed, fit=fit)
