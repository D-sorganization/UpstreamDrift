"""Club-shaft track from dedicated grip/head keypoints (#16390).

The club is not part of the body skeleton: a dedicated detector reports the
grip (hands) and the club head, and this module turns those two 2-D points
into the shaft geometry an IK seed or a coach can use -- projected shaft
length, angle, angular velocity and head speed.

Everything here is image-space geometry in pixels, so the track is a
``model_scenario`` (ADR 0041): useful for a quick preview, tempo and
within-golfer trends, never an authoritative measurement. Frames the
detector is not confident about, or whose stroke is implausible for a rigid
shaft, are masked (NaN), never interpolated -- a bridged gap would invent
club motion. Unwrapping assumes less than half a turn between consecutive
observed frames, which any plausible frame rate satisfies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.shared.python.core.contracts import require

Array = npt.NDArray[np.float64]
PROVENANCE_TAG = "model_scenario"
UNITS = "pixels (image plane), not metres"
DEFAULT_MIN_CONFIDENCE = 0.3
DEFAULT_LENGTH_BAND = (0.5, 1.5)


@dataclass(frozen=True)
class ClubShaftTrack:
    """Per-frame shaft geometry and its summary; NaN marks masked frames."""

    fps: float
    frames: int
    frames_observed: int
    shaft_length_px: float
    angle_deg: Array
    angular_velocity_deg_s: Array
    head_speed_px_s: Array
    peak_head_speed_px_s: float
    peak_frame: int
    provenance_tag: str = PROVENANCE_TAG
    authoritative: bool = False
    units: str = UNITS


def _runs(mask: npt.NDArray[np.bool_]) -> list[slice]:
    """Contiguous True runs of ``mask`` as slices."""
    edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    return [slice(int(a), int(b)) for a, b in zip(starts, stops, strict=True)]


def _unwrap_runs(angle_deg: Array, mask: npt.NDArray[np.bool_]) -> Array:
    """Unwrap each observed run independently; masked frames stay NaN."""
    out = np.full(angle_deg.shape, np.nan)
    for run in _runs(mask):
        out[run] = np.rad2deg(np.unwrap(np.deg2rad(angle_deg[run])))
    return out


def _gradient_runs(values: Array, mask: npt.NDArray[np.bool_], fps: float) -> Array:
    """Time derivative inside each observed run; never across a gap."""
    out = np.full(values.shape, np.nan)
    for run in _runs(mask):
        if run.stop - run.start >= 2:
            out[run] = np.gradient(values[run], 1.0 / fps, axis=0)
    return out


def track_club_shaft(
    grip_px: npt.ArrayLike,
    head_px: npt.ArrayLike,
    confidence: npt.ArrayLike,
    fps: float,
    *,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    length_band: tuple[float, float] = DEFAULT_LENGTH_BAND,
) -> ClubShaftTrack:
    """Track the shaft from per-frame grip and club-head pixels.

    A frame is observed when both points are finite, the detector confidence
    reaches ``min_confidence``, and the stroke length is inside
    ``length_band`` times the median observed length (perspective changes the
    projected shaft length but not without bound). Preconditions: ``(T, 2)``
    points, ``(T,)`` confidence, ``T >= 3``, positive finite ``fps``, at least
    three observed frames including two consecutive ones.
    """
    grip = np.asarray(grip_px, dtype=float)
    head = np.asarray(head_px, dtype=float)
    conf = np.asarray(confidence, dtype=float)
    require(grip.ndim == 2 and grip.shape[1] == 2, "grip must be (T, 2)", grip.shape)
    require(
        head.shape == grip.shape,
        "grip and head must have the same shape (T, 2)",
        head.shape,
    )
    require(conf.shape == (grip.shape[0],), "confidence must be (T,)", conf.shape)
    require(grip.shape[0] >= 3, "need at least 3 frames", grip.shape[0])
    require(
        isinstance(fps, (int, float, np.number)) and fps > 0 and np.isfinite(fps),
        "fps must be positive and finite",
        fps,
    )
    require(0.0 <= min_confidence <= 1.0, "min_confidence must be in [0, 1]")
    low, high = length_band
    require(0.0 < low < high, "length_band must be 0 < low < high", length_band)

    finite = np.isfinite(grip).all(axis=1) & np.isfinite(head).all(axis=1)
    confident = finite & (conf >= min_confidence)
    require(
        int(confident.sum()) >= 3,
        "need at least 3 observed frames",
        int(confident.sum()),
    )

    stroke = head - grip
    lengths = np.hypot(stroke[:, 0], stroke[:, 1])
    median = float(np.median(lengths[confident]))
    require(median > 0, "observed shaft length must be positive", median)

    plausible = confident & (lengths >= low * median) & (lengths <= high * median)
    require(
        int(plausible.sum()) >= 3,
        "need at least 3 observed frames",
        int(plausible.sum()),
    )
    require(
        any(run.stop - run.start >= 2 for run in _runs(plausible)),
        "need two consecutive observed frames",
    )

    raw_angle = np.rad2deg(np.arctan2(stroke[:, 1], stroke[:, 0]))
    angle = _unwrap_runs(raw_angle, plausible)
    angular = _gradient_runs(angle, plausible, float(fps))
    velocity = _gradient_runs(head, plausible, float(fps))
    speed = np.hypot(velocity[:, 0], velocity[:, 1])
    peak_frame = int(np.nanargmax(speed))

    return ClubShaftTrack(
        fps=float(fps),
        frames=int(grip.shape[0]),
        frames_observed=int(plausible.sum()),
        shaft_length_px=median,
        angle_deg=angle,
        angular_velocity_deg_s=angular,
        head_speed_px_s=speed,
        peak_head_speed_px_s=float(speed[peak_frame]),
        peak_frame=peak_frame,
    )
