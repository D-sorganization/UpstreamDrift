"""Markerless swing ingest contracts for slow-motion historical footage.

Pillar 1 of #15837: phase windowing, timebase provenance and club-track
cleaning. Synthetic fixtures qualify software only, never a physical claim.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import pairwise
import math
from typing import Any, Final, Sequence

import numpy as np

from .ingestion import AffineTimingMapping

RECEIPT_SCHEMA_VERSION: Final[str] = "historical-capture/1.0.0"
SWING_PHASE_ANCHORS: Final[tuple[str, ...]] = ("address", "top", "impact", "finish")


def _require_frame_index(value: object, name: str) -> int:
    """Reject booleans, non-integers and negative frame indices."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class SlowMotionTimebase:
    """Container clock plus a declared slow-motion speed.

    Preconditions: ``container_fps`` > 0 and ``playback_speed`` in (0, 1].
    Postconditions: physical time is exposed only after an external
    declaration verified the slowdown, never from container timestamps alone.
    """

    container_fps: Fraction
    playback_speed: Fraction
    declared_by: str | None = None
    physical_time_verified: bool = False

    def __post_init__(self) -> None:
        for name in ("container_fps", "playback_speed"):
            value = getattr(self, name)
            if not isinstance(value, Fraction):
                raise TypeError(
                    f"{name} must be a Fraction, got {type(value).__name__}"
                )
        if self.container_fps <= 0:
            raise ValueError("container_fps must be positive")
        if not 0 < self.playback_speed <= 1:
            raise ValueError("playback_speed must be in (0, 1]")
        if self.physical_time_verified and not (self.declared_by or "").strip():
            raise ValueError("verified physical time requires a declaration source")

    def presentation_time_s(self, frame_index: int) -> Fraction:
        """Exact container presentation time of ``frame_index``."""
        _require_frame_index(frame_index, "frame_index")
        return Fraction(frame_index) / self.container_fps

    def physical_time_s(self, frame_index: int) -> float | None:
        """Physical swing time, or None until the slowdown is verified."""
        presentation = self.presentation_time_s(frame_index)
        if not self.physical_time_verified:
            return None
        return AffineTimingMapping(scale=self.playback_speed).to_physical_time(
            presentation
        )

    def note(self) -> dict[str, Any]:
        """Provenance note that never upgrades an unverified scale."""
        fps, speed = self.container_fps, self.playback_speed
        verified = self.physical_time_verified
        reason = None if verified else "Playback speed undeclared or unverified"
        return {
            "container_fps": f"{fps.numerator}/{fps.denominator}",
            "playback_speed": f"{speed.numerator}/{speed.denominator}",
            "declared_by": self.declared_by,
            "physical_time_verified": verified,
            "physical_time_s": (
                "presentation_time_s * playback_speed" if verified else None
            ),
            "physical_time_reason": reason,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class SwingPhaseWindow:
    """Reviewed anchors for address -> top -> impact -> finish.

    The window is half-open ``[address, finish)``. Preconditions: anchors are
    non-negative and strictly increasing and ``reviewed_by`` is non-empty.
    Postconditions: every frame inside maps to one phase; outside is rejected.
    """

    address: int
    top: int
    impact: int
    finish: int
    reviewed_by: str

    def __post_init__(self) -> None:
        if not isinstance(self.reviewed_by, str) or not self.reviewed_by.strip():
            raise ValueError("reviewed_by must be a non-empty reviewer identity")
        anchors = (self.address, self.top, self.impact, self.finish)
        for name, value in zip(SWING_PHASE_ANCHORS, anchors, strict=True):
            _require_frame_index(value, name)
        if any(left >= right for left, right in pairwise(anchors)):
            raise ValueError("phase anchors must be strictly increasing")

    def phase_at(self, frame_index: int) -> str:
        """Phase containing ``frame_index`` inside the reviewed window."""
        _require_frame_index(frame_index, "frame_index")
        if not self.address <= frame_index < self.finish:
            raise ValueError(f"frame {frame_index} is outside the reviewed window")
        if frame_index < self.top:
            return "backswing"
        if frame_index < self.impact:
            return "downswing"
        return "follow-through"


@dataclass(frozen=True, slots=True, kw_only=True)
class ClubSample:
    """One image-plane shaft-base and clubhead observation (y down).

    These are not world-space measurements and carry no physical-time claim.
    """

    frame_index: int
    shaft_base_xy: tuple[float, float]
    clubhead_xy: tuple[float, float]
    visibility: float = 1.0

    def __post_init__(self) -> None:
        _require_frame_index(self.frame_index, "frame_index")
        for point in (self.shaft_base_xy, self.clubhead_xy):
            if len(point) != 2 or not all(math.isfinite(float(v)) for v in point):
                raise ValueError("club points must hold two finite coordinates")
        if not math.isfinite(self.visibility) or not 0 <= self.visibility <= 1:
            raise ValueError("visibility must be finite and in [0, 1]")


@dataclass(frozen=True, slots=True)
class ClubTrack:
    """Cleaned club track plus the frames it rejected or interpolated."""

    samples: tuple[ClubSample, ...]
    rejected_frame_indices: tuple[int, ...] = ()
    interpolated_frame_indices: tuple[int, ...] = ()


def clean_club_track(
    samples: Sequence[ClubSample],
    *,
    min_visibility: float = 0.3,
    max_residual_px: float = 20.0,
    max_gap_frames: int = 2,
    smoothing_window: int = 5,
) -> ClubTrack:
    """Reject outliers, fill short gaps and smooth a 2-D club track.

    Preconditions: ``samples`` are ordered by strictly increasing frame index;
    thresholds are finite and positive; ``smoothing_window`` is odd.
    Postconditions: output frame indices strictly increase; every dropped or
    filled frame is reported; gaps longer than ``max_gap_frames`` stay missing
    instead of being invented; smoothing never changes frame indices.
    """
    if not samples or not 0 <= min_visibility <= 1:
        raise ValueError("samples must be non-empty; min_visibility in [0, 1]")
    if not math.isfinite(max_residual_px) or max_residual_px <= 0:
        raise ValueError("max_residual_px must be finite and positive")
    if max_gap_frames < 0:
        raise ValueError("max_gap_frames must be non-negative")
    if smoothing_window < 1 or smoothing_window % 2 == 0:
        raise ValueError("smoothing_window must be a positive odd integer")
    indices = [sample.frame_index for sample in samples]
    if any(left >= right for left, right in pairwise(indices)):
        raise ValueError("samples must be ordered by increasing frame index")

    rejected = [s.frame_index for s in samples if s.visibility < min_visibility]
    visible = [s for s in samples if s.visibility >= min_visibility]
    if not visible:
        raise ValueError("no sample passes the visibility floor")
    kept, spikes = _reject_spikes(visible, max_residual_px)
    filled, interpolated = _interpolate_short_gaps(kept, max_gap_frames)
    return ClubTrack(
        samples=_smooth(filled, smoothing_window),
        rejected_frame_indices=tuple(sorted(rejected + spikes)),
        interpolated_frame_indices=interpolated,
    )


def _lerp(
    left: tuple[float, float], right: tuple[float, float], ratio: float
) -> tuple[float, float]:
    return (
        left[0] + (right[0] - left[0]) * ratio,
        left[1] + (right[1] - left[1]) * ratio,
    )


def _reject_spikes(
    samples: Sequence[ClubSample], max_residual_px: float
) -> tuple[list[ClubSample], list[int]]:
    """Drop isolated one-frame spikes whose neighbours agree with each other."""
    if len(samples) < 3:
        return list(samples), []
    points = np.array([[s.shaft_base_xy, s.clubhead_xy] for s in samples])
    residuals = np.linalg.norm(points[1:-1] - (points[:-2] + points[2:]) / 2, axis=2)
    separations = np.linalg.norm(points[2:] - points[:-2], axis=2) / 2
    rejected = [
        sample.frame_index
        for sample, residual, separation in zip(
            samples[1:-1], residuals.max(axis=1), separations.max(axis=1), strict=True
        )
        if residual > max_residual_px and separation <= max_residual_px
    ]
    rejected_set = set(rejected)
    return [s for s in samples if s.frame_index not in rejected_set], rejected


def _interpolate_short_gaps(
    samples: Sequence[ClubSample], max_gap_frames: int
) -> tuple[list[ClubSample], tuple[int, ...]]:
    """Fill only gaps of at most ``max_gap_frames`` missing frames."""
    filled = [samples[0]]
    interpolated: list[int] = []
    for following in samples[1:]:
        previous = filled[-1]
        gap = following.frame_index - previous.frame_index - 1
        if not 0 < gap <= max_gap_frames:
            filled.append(following)
            continue
        for offset in range(1, gap + 1):
            ratio = offset / (gap + 1)
            frame = previous.frame_index + offset
            filled.append(
                replace(
                    previous,
                    frame_index=frame,
                    shaft_base_xy=_lerp(
                        previous.shaft_base_xy, following.shaft_base_xy, ratio
                    ),
                    clubhead_xy=_lerp(
                        previous.clubhead_xy, following.clubhead_xy, ratio
                    ),
                    visibility=min(previous.visibility, following.visibility),
                )
            )
            interpolated.append(frame)
        filled.append(following)
    return filled, tuple(interpolated)


def _contiguous_runs(samples: Sequence[ClubSample]) -> list[list[ClubSample]]:
    """Split at missing frames so smoothing never spans a long gap."""
    runs: list[list[ClubSample]] = [[samples[0]]]
    for sample in samples[1:]:
        if sample.frame_index != runs[-1][-1].frame_index + 1:
            runs.append([])
        runs[-1].append(sample)
    return runs


def _smooth_run(samples: Sequence[ClubSample], window: int) -> list[ClubSample]:
    """Centered moving average over one contiguous run."""
    if len(samples) < 3:
        return list(samples)
    # Force an odd width so every output sample stays centered on its own frame.
    effective = min(window, len(samples) if len(samples) % 2 else len(samples) - 1)
    kernel, pad = np.ones(effective) / effective, effective // 2
    flat = np.array([[*s.shaft_base_xy, *s.clubhead_xy] for s in samples])
    padded = np.pad(flat, ((pad, pad), (0, 0)), mode="edge")
    smooth = np.stack(
        [np.convolve(padded[:, axis], kernel, mode="valid") for axis in range(4)],
        axis=1,
    )
    return [
        replace(
            sample,
            shaft_base_xy=(float(row[0]), float(row[1])),
            clubhead_xy=(float(row[2]), float(row[3])),
        )
        for sample, row in zip(samples, smooth, strict=True)
    ]


def _smooth(samples: Sequence[ClubSample], window: int) -> tuple[ClubSample, ...]:
    """Centered moving average that preserves frame indices and visibility."""
    if window == 1 or len(samples) < 3:
        return tuple(samples)
    return tuple(
        smoothed
        for run in _contiguous_runs(samples)
        for smoothed in _smooth_run(run, window)
    )


def ingest_note(
    *,
    timebase: SlowMotionTimebase,
    window: SwingPhaseWindow,
    source_sha256: str,
    frame_count: int,
) -> dict[str, Any]:
    """Build the provenance note for one reviewed, windowed swing capture.

    Preconditions: ``source_sha256`` is a 64-character lowercase hex digest and
    ``frame_count`` covers the reviewed half-open window.
    Postconditions: the note asserts only what the inputs evidence; physical
    time, biomechanics and publication remain unclaimed unless verified.
    """
    if not isinstance(timebase, SlowMotionTimebase):
        raise TypeError("timebase must be SlowMotionTimebase")
    if not isinstance(window, SwingPhaseWindow):
        raise TypeError("window must be SwingPhaseWindow")
    if len(source_sha256) != 64 or set(source_sha256) - set("0123456789abcdef"):
        raise ValueError("source_sha256 must be a 64-character lowercase hex digest")
    _require_frame_index(frame_count, "frame_count")
    if frame_count < window.finish:
        raise ValueError("frame_count must cover the reviewed window")
    anchors = (window.address, window.top, window.impact, window.finish)
    return {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "source_sha256": source_sha256,
        "frame_count": frame_count,
        "phase_anchors": dict(zip(SWING_PHASE_ANCHORS, anchors, strict=True)),
        "reviewed_by": window.reviewed_by,
        "timebase": timebase.note(),
        "qualification": "software_contract_only",
        "physical_time_verified": timebase.physical_time_verified,
        "publication_permitted": False,
        "biomechanical_claim": False,
    }
