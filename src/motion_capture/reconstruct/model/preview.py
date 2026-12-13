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

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from src.shared.python.core.contracts import require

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
MIN_WINDOW_S = 1.5
MAX_WINDOW_S = 2.0

_PERMISSIVE_LICENSES = {
    "apache-2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "mit": "MIT",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
}
# Epic #16390 rejected alternatives and non-commercial training corpora.
_REJECTED_NAME_MARKERS = ("smpl", "gvhmr", "wham", "h36m", "amass")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class WeightProvenance:
    """Audited provenance record for one detector weight artifact (#16631)."""

    name: str
    license_id: str
    sha256: str
    source_url: str
    commercial_use: bool = True


def audit_weight_provenance(
    name: str,
    license_id: str,
    sha256: str,
    source_url: str,
    *,
    commercial_use: bool = True,
) -> WeightProvenance:
    """Fail-closed provenance gate for detector weights (WP-1/WP-2).

    Preconditions enforced: the artifact name carries no rejected-stack
    marker (SMPL/GVHMR/WHAM/H36M/AMASS), the license is permissive
    (Apache-2.0/MIT/BSD), the SHA-256 is 64 lowercase hex chars, the source
    is HTTPS, and commercial use is allowed. Postcondition: a normalized
    record with the canonical license spelling.
    """
    lowered = name.lower()
    require(
        not any(marker in lowered for marker in _REJECTED_NAME_MARKERS),
        "rejected non-permissive model stack (SMPL/GVHMR/WHAM/H36M/AMASS)",
        name,
    )
    normalized = _PERMISSIVE_LICENSES.get(license_id.strip().lower())
    require(
        normalized is not None,
        "license is not permissive (Apache-2.0/MIT/BSD)",
        license_id,
    )
    require(
        _SHA256_RE.match(sha256) is not None,
        "sha256 must be 64 lowercase hex chars",
        sha256,
    )
    require(source_url.startswith("https://"), "source_url must be HTTPS", source_url)
    require(commercial_use is True, "commercial use must be allowed")
    assert normalized is not None  # require above guarantees a permissive license
    return WeightProvenance(name, normalized, sha256, source_url, commercial_use)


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
    window_start_frame: int = 0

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


@dataclass(frozen=True)
class PreviewFit:
    """An IK result that inherits the seed's preview badge."""

    seed: PreviewSeed
    fit: ModelFit
    provenance_tag: str = PROVENANCE_TAG
    authoritative: bool = False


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


def _peak_motion_frame(seed: PreviewSeed) -> int:
    """Frame index ending the largest mean observed step (NaN pairs skipped)."""
    if seed.frames < 2:
        return 0
    step = seed.keypoints_px[1:] - seed.keypoints_px[:-1]
    both = seed.observed[1:] & seed.observed[:-1]
    dist = np.hypot(step[..., 0], step[..., 1])
    dist = np.where(both & np.isfinite(dist), dist, 0.0)
    counts = both.sum(axis=1)
    mean_step = np.divide(
        dist.sum(axis=1), counts, out=np.zeros(seed.frames - 1), where=counts > 0
    )
    return int(np.argmax(mean_step)) + 1


def trim_swing_window(
    seed: PreviewSeed,
    *,
    min_window_s: float = MIN_WINDOW_S,
    max_window_s: float = MAX_WINDOW_S,
) -> PreviewSeed:
    """Crop a preview seed to the trimmed swing window (#16390 WP-1/WP-2).

    Preconditions: ``0 < min_window_s <= max_window_s`` and the seed spans
    at least ``min_window_s``. Postcondition: a seed of at most
    ``max_window_s`` centred on the peak observed-motion frame (clamped to
    the seed bounds), with ``window_start_frame`` set, the
    ``model_scenario`` badge preserved, and gaps still NaN -- cropping
    never interpolates. A seed already inside the window passes through.
    """
    require(
        0 < min_window_s <= max_window_s,
        "window bounds must satisfy 0 < min_window_s <= max_window_s",
        (min_window_s, max_window_s),
    )
    duration_s = seed.frames / seed.fps if seed.fps > 0 else 0.0
    require(
        duration_s >= min_window_s,
        "seed is shorter than min_window_s; extend the capture or lower the floor",
        duration_s,
    )
    width = int(round(max_window_s * seed.fps))
    if seed.frames <= width:
        return seed
    peak = _peak_motion_frame(seed)
    start = min(max(peak - width // 2, 0), seed.frames - width)
    return PreviewSeed(
        fps=seed.fps,
        frames=width,
        landmark_names=seed.landmark_names,
        keypoints_px=seed.keypoints_px[start : start + width].copy(),
        confidence=seed.confidence[start : start + width].copy(),
        source_layout=seed.source_layout,
        min_confidence=seed.min_confidence,
        provenance_tag=seed.provenance_tag,
        authoritative=seed.authoritative,
        window_start_frame=int(start),
    )
