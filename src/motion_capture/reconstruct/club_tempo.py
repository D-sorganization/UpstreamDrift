"""Swing tempo from the 2-D club-shaft track (#16390 WP-1/WP-2).

Tempo is the coach-facing backswing:downswing time ratio. Everything here is
derived from image-plane shaft angular velocity, so the result is a
``model_scenario`` (ADR 0041): a quick-preview and within-golfer trend
quantity, never an authoritative timing measurement.

The phase model is deliberately strict (Design by Contract). Impact is the
track's peak-head-speed frame; the downswing is the observed moving run
(shaft speed above ``quiet_fraction`` of its peak) that contains impact; the
transition is the last quiet frame before that run -- the end of the
top-of-backswing pause; and the backswing starts at the first frame of the
moving run before that pause. Tracker-masked (NaN) frames are never bridged
and a swing without an observed pause-backed backswing fails the precondition
rather than inventing a tempo: a bridged gap or a threshold-clipped phase
would silently fabricate club timing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from src.shared.python.core.contracts import require

from .club_track import ClubShaftTrack

Array = npt.NDArray[np.float64]
PROVENANCE_TAG = "model_scenario"
UNITS = "seconds and ratio from image-plane shaft motion"
DEFAULT_QUIET_FRACTION = 0.2


@dataclass(frozen=True)
class ShaftTempo:
    """Phase boundary frames, phase durations and the tempo ratio."""

    fps: float
    start_frame: int
    transition_frame: int
    impact_frame: int
    backswing_s: float
    downswing_s: float
    tempo_ratio: float
    total_s: float
    provenance_tag: str = PROVENANCE_TAG
    authoritative: bool = False
    units: str = UNITS


def _run_start(moving: npt.NDArray[np.bool_], frame: int) -> int:
    """Left edge of the contiguous moving run containing ``frame``."""
    lo = frame
    while lo > 0 and bool(moving[lo - 1]):
        lo -= 1
    return lo


def estimate_swing_tempo(
    track: ClubShaftTrack,
    *,
    quiet_fraction: float = DEFAULT_QUIET_FRACTION,
) -> ShaftTempo:
    """Derive backswing/transition/impact phases from a shaft track.

    Preconditions: ``track`` comes from :func:`track_club_shaft` (so its
    angular velocity is NaN exactly where unobserved), and
    ``0 < quiet_fraction < 1``. The impact, transition and backswing phases
    must all be observed and separated by real quiet frames; masked gaps
    inside the pause raise instead of being bridged. Postcondition:
    ``start_frame < transition_frame < impact_frame`` with strictly positive
    phase durations, and the result is badged ``model_scenario``.
    """
    require(
        0.0 < quiet_fraction < 1.0,
        "quiet_fraction must be in (0, 1)",
        quiet_fraction,
    )
    speed = np.abs(np.asarray(track.angular_velocity_deg_s, dtype=float))
    require(speed.ndim == 1, "shaft angular velocity must be 1-D", speed.shape)
    require(
        speed.size == track.frames,
        "shaft angular velocity must cover every frame",
        (speed.size, track.frames),
    )
    require(track.fps > 0, "track fps must be positive", track.fps)

    observed = np.isfinite(speed)
    peak = float(np.nanmax(speed))
    require(peak > 0.0, "shaft track has no observed motion", peak)
    impact = int(track.peak_frame)
    require(
        0 <= impact < speed.size and bool(observed[impact]),
        "impact frame must be observed",
        impact,
    )

    gate = quiet_fraction * peak
    moving = observed & (speed > gate)
    require(bool(moving[impact]), "impact frame must be a moving frame", impact)

    lo = _run_start(moving, impact)
    require(lo > 0, "no quiet pause before the downswing", lo)
    require(
        bool(observed[lo - 1]),
        "transition pause must be observed, not a masked gap",
        lo - 1,
    )
    transition = lo - 1
    # Walk left across the whole quiet top-of-backswing region, then require
    # the backswing's moving run to abut it: a masked frame or a silent run-up
    # to capture start means the backswing was not observed.
    top = transition
    while top > 0 and bool(observed[top - 1]) and not bool(moving[top - 1]):
        top -= 1
    require(
        top > 0,
        "backswing pause reaches capture start, no observed backswing",
        top,
    )
    require(
        bool(moving[top - 1]),
        "no observed backswing motion before the top pause",
        top - 1,
    )
    start = _run_start(moving, top - 1)

    backswing_s = (transition - start) / track.fps
    downswing_s = (impact - transition) / track.fps
    require(
        backswing_s > 0 and downswing_s > 0,
        "both phases need positive duration",
        (backswing_s, downswing_s),
    )
    return ShaftTempo(
        fps=float(track.fps),
        start_frame=int(start),
        transition_frame=int(transition),
        impact_frame=int(impact),
        backswing_s=backswing_s,
        downswing_s=downswing_s,
        tempo_ratio=backswing_s / downswing_s,
        total_s=backswing_s + downswing_s,
    )
