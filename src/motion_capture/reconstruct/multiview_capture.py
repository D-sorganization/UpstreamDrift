"""Multi-view capture readiness contract for the WP-3 path (#16390).

WP-3 is the calibrated multi-view path: 4-8 synchronized global-shutter
cameras at 164-226 fps feed triangulation, MuJoCo/OpenSim IK and inverse
dynamics. This gate refuses a take that cannot be authoritative -- too few or
too many views, a rolling shutter, a rate outside the band, streams that
disagree on rate, or frames not synchronized -- instead of letting a thin rig
produce confident-looking 3-D.

Streams are index-aligned: frame ``k`` of one stream pairs with frame ``k`` of
every other. Arrival-clock offsets are measured in ``rig/sync.py`` and any
whole-frame start offset must be trimmed before a take reaches this gate.

Authority under ADR 0041: stream metadata is measured, so a validated capture
is ``observed``; the 3-D joints and fitted angles derived from it are
``derived`` and are never badged ``observed`` here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from src.shared.python.core.contracts import require

Array: TypeAlias = npt.NDArray[np.float64]
Index: TypeAlias = npt.NDArray[np.intp]

MIN_CAMERAS = 4
MAX_CAMERAS = 8
MIN_FPS = 164.0
MAX_FPS = 226.0
GLOBAL_SHUTTER = "global"
ROLLING_SHUTTER = "rolling"
SHUTTERS = frozenset({GLOBAL_SHUTTER, ROLLING_SHUTTER})
OBSERVED = "observed"
DERIVED = "derived"
AUTHORITIES = frozenset({OBSERVED, DERIVED})
DEFAULT_FPS_TOLERANCE = 0.5
DEFAULT_SYNC_TOLERANCE_FRAMES = 0.5
DEFAULT_RATE_TOLERANCE = 0.05
TINY = 1e-9


@dataclass(frozen=True)
class CameraStream:
    """One camera's declared rate, shutter and frame timestamps.

    Attributes:
        camera_id: Unique name of the view.
        fps: Declared capture rate, checked against the measured period.
        shutter: :data:`GLOBAL_SHUTTER` or :data:`ROLLING_SHUTTER`.
        frame_times_s: Strictly increasing frame timestamps in seconds.
    """

    camera_id: str
    fps: float
    shutter: str
    frame_times_s: Array

    def __post_init__(self) -> None:
        """Validate identity, rate, shutter and a finite increasing series."""
        require(bool(self.camera_id.strip()), "camera_id must be non-empty")
        require(
            bool(np.isfinite(self.fps)) and self.fps > 0,
            "fps must be positive and finite",
            self.fps,
        )
        require(self.shutter in SHUTTERS, "unknown shutter", self.shutter)
        times = np.asarray(self.frame_times_s, dtype=float)
        require(
            times.ndim == 1 and times.size >= 2,
            "frame_times_s must be 1-D with at least two frames",
            times.shape,
        )
        require(bool(np.isfinite(times).all()), "frame_times_s must be finite", times)
        require(
            bool(np.all(np.diff(times) > 0)),
            "frame_times_s must be strictly increasing",
            times,
        )
        object.__setattr__(self, "frame_times_s", times)

    @property
    def frames(self) -> int:
        """Number of frames in the stream."""
        return int(self.frame_times_s.size)

    @property
    def start_s(self) -> float:
        """Timestamp of the first frame."""
        return float(self.frame_times_s[0])

    @property
    def measured_fps(self) -> float:
        """Rate implied by the median inter-frame interval."""
        return 1.0 / float(np.median(np.diff(self.frame_times_s)))


def _nearest_indices(stream: CameraStream, targets: Array) -> Index:
    """Index of each target's nearest frame time, clipped to the stream."""
    times = stream.frame_times_s
    right = np.clip(np.searchsorted(times, targets), 0, stream.frames - 1)
    left = np.clip(right - 1, 0, stream.frames - 1)
    use_left = np.abs(times[left] - targets) <= np.abs(times[right] - targets)
    return np.where(use_left, left, right).astype(np.intp)


@dataclass(frozen=True)
class MultiViewCapture:
    """A rig that passed the WP-3 gate, badged ``observed``.

    Attributes:
        streams: The accepted camera streams, one per view.
        fps: Common nominal rate of the take.
        frames: Number of index-aligned frames shared by every stream.
        max_sync_error_s: Worst timestamp deviation from the common timeline.
        start_s: First common timestamp.
        authority: Always :data:`OBSERVED`; the streams are measurements.
    """

    streams: tuple[CameraStream, ...]
    fps: float
    frames: int
    max_sync_error_s: float
    start_s: float
    authority: str = OBSERVED

    def __post_init__(self) -> None:
        """Enforce the WP-3 rig, synchronization and authority invariants."""
        require(
            MIN_CAMERAS <= len(self.streams) <= MAX_CAMERAS,
            f"need {MIN_CAMERAS}-{MAX_CAMERAS} camera streams",
            len(self.streams),
        )
        ids = [s.camera_id for s in self.streams]
        require(len(set(ids)) == len(ids), "camera ids must be unique", ids)
        require(
            all(s.shutter == GLOBAL_SHUTTER for s in self.streams),
            "every WP-3 stream must be global shutter",
        )
        require(
            bool(np.isfinite(self.fps)) and MIN_FPS <= self.fps <= MAX_FPS,
            f"fps must be in [{MIN_FPS}, {MAX_FPS}]",
            self.fps,
        )
        require(bool(np.isfinite(self.start_s)), "start_s must be finite")
        require(
            len(self.streams) > 0
            and 1 <= self.frames <= min(s.frames for s in self.streams),
            "frames must fit every stream",
            self.frames,
        )
        require(
            bool(np.isfinite(self.max_sync_error_s)) and self.max_sync_error_s >= 0,
            "max_sync_error_s must be finite and non-negative",
        )
        require(
            self.max_sync_error_s <= DEFAULT_SYNC_TOLERANCE_FRAMES / self.fps + TINY,
            "max_sync_error_s must stay within half a frame",
            self.max_sync_error_s,
        )
        require(self.authority in AUTHORITIES, "unknown authority", self.authority)
        require(
            self.authority == OBSERVED,
            "a validated capture is observed, not derived",
            self.authority,
        )

    @property
    def derived_joints_authority(self) -> str:
        """Joints triangulated from this capture are derived, never observed."""
        return DERIVED


def validate_multiview_capture(
    streams: Sequence[CameraStream],
    *,
    fps_tolerance: float = DEFAULT_FPS_TOLERANCE,
    sync_tolerance_frames: float = DEFAULT_SYNC_TOLERANCE_FRAMES,
    rate_tolerance: float = DEFAULT_RATE_TOLERANCE,
) -> MultiViewCapture:
    """Gate a WP-3 take: 4-8 synchronized global-shutter streams at 164-226 fps.

    Preconditions: the tolerances are positive and ``rate_tolerance < 1``.
    Postcondition: the capture is ``observed``, ``frames`` fits every stream
    and ``max_sync_error_s`` is at most ``sync_tolerance_frames`` periods.
    """
    require(fps_tolerance > 0, "fps_tolerance must be positive", fps_tolerance)
    require(
        sync_tolerance_frames > 0,
        "sync_tolerance_frames must be positive",
        sync_tolerance_frames,
    )
    require(0 < rate_tolerance < 1, "rate_tolerance must be in (0, 1)")
    streams = tuple(streams)
    require(
        MIN_CAMERAS <= len(streams) <= MAX_CAMERAS,
        f"need {MIN_CAMERAS}-{MAX_CAMERAS} camera streams",
        len(streams),
    )
    require(
        all(s.shutter == GLOBAL_SHUTTER for s in streams),
        "every WP-3 stream must be global shutter",
    )
    rates = np.array([s.fps for s in streams])
    require(
        bool(np.all((rates >= MIN_FPS) & (rates <= MAX_FPS))),
        f"every stream must run at {MIN_FPS}-{MAX_FPS} fps",
        rates,
    )
    require(
        float(rates.max() - rates.min()) <= fps_tolerance,
        "streams must agree on rate",
        (float(rates.min()), float(rates.max())),
    )
    fps = float(np.median(rates))
    period = 1.0 / fps
    for stream in streams:
        require(
            abs(stream.measured_fps - stream.fps) / stream.fps <= rate_tolerance,
            "declared fps must match the measured frame period",
            (stream.camera_id, stream.fps, stream.measured_fps),
        )
    starts = np.array([s.start_s for s in streams])
    start_spread = float(starts.max() - starts.min())
    require(
        start_spread <= sync_tolerance_frames * period,
        "streams must be synchronized within the frame tolerance",
        start_spread,
    )
    start = float(starts.max())
    end = float(min(s.frame_times_s[-1] for s in streams))
    require(end > start, "streams share no common capture window", (start, end))
    frames = int(np.floor((end - start) * fps + TINY)) + 1
    require(frames >= 1, "no synchronized frame", frames)
    targets = start + np.arange(frames) / fps
    error = max(
        float(np.max(np.abs(s.frame_times_s[_nearest_indices(s, targets)] - targets)))
        for s in streams
    )
    max_error = max(error, start_spread)
    require(
        max_error <= sync_tolerance_frames * period + TINY,
        "frames must be synchronized within the frame tolerance",
        max_error,
    )
    return MultiViewCapture(
        streams=streams,
        fps=fps,
        frames=frames,
        max_sync_error_s=max_error,
        start_s=start,
    )
