"""Live camera health for the capture-rig HUD (#16851, capture_rig P1).

Pure logic, no Qt: lock-free FPS and drop counters, inter-camera timestamp skew,
a throttled HUD repaint cadence and a live verdict. Every threshold is read from
``src/config/camera_health.json``, each with its stated basis. A reading that
cannot be known is ``None`` and displays as ``"Unavailable"``; it is never shown
as zero or as healthy. Guards are explicit raises, so they hold under ``python -O``.

Threading: each :class:`CameraCounters` has one writer (that camera's capture
thread) and any number of readers. Writers only store into a preallocated ring
and bump integers; readers copy the ring, so neither side takes a lock.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType

__all__ = [
    "UNAVAILABLE",
    "CameraCounters",
    "CameraReading",
    "CameraSnapshot",
    "HealthReading",
    "HealthSettings",
    "HudThrottle",
    "Verdict",
    "format_fps",
    "format_percent",
    "format_skew_ms",
    "load_health_settings",
    "read_health",
    "timestamp_skew_ms",
    "verdict_for",
]

SETTINGS_PATH = Path(__file__).resolve().parents[2] / "config" / "camera_health.json"
UNAVAILABLE = "Unavailable"
MS_PER_S = 1000.0
PERCENT = 100.0


class Verdict(Enum):
    """Live capture verdict shown beside the HUD readings."""

    READY = "Ready"
    WARNING = "Warning"
    NOT_READY = "Not ready"
    UNKNOWN = UNAVAILABLE


@dataclass(frozen=True)
class HealthSettings:
    """Validated thresholds from ``camera_health.json``."""

    hud_repaint_hz: float
    hud_min_hz: float
    hud_max_hz: float
    fps_window_s: float
    max_frames_tracked: int
    fps_warn_below: float
    fps_fail_below: float
    drop_warn_fraction: float
    drop_fail_fraction: float
    skew_warn_ms: float
    skew_fail_ms: float

    def __post_init__(self) -> None:
        """Hold every threshold invariant, however the settings were built."""
        for name in (
            "hud_repaint_hz",
            "hud_min_hz",
            "hud_max_hz",
            "fps_window_s",
            "fps_warn_below",
            "fps_fail_below",
            "drop_warn_fraction",
            "drop_fail_fraction",
            "skew_warn_ms",
            "skew_fail_ms",
        ):
            _positive(getattr(self, name), name)
        _capacity(self.max_frames_tracked)
        if not self.hud_min_hz <= self.hud_repaint_hz <= self.hud_max_hz:
            raise ValueError(
                f"hud_repaint_hz {self.hud_repaint_hz} outside "
                f"[{self.hud_min_hz}, {self.hud_max_hz}]"
            )
        for warn, fail, name in (
            (self.fps_fail_below, self.fps_warn_below, "fps"),
            (self.drop_warn_fraction, self.drop_fail_fraction, "drop"),
            (self.skew_warn_ms, self.skew_fail_ms, "skew"),
        ):
            if warn >= fail:
                raise ValueError(
                    f"{name} thresholds must satisfy the warn level before the fail level"
                )


@dataclass(frozen=True)
class CameraSnapshot:
    """One camera's readings; ``None`` means the value cannot be known yet."""

    fps: float | None
    drop_fraction: float | None


def _real(value: object, name: str) -> float:
    """``value`` as a finite float; ``TypeError`` for bool or non-real."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _positive(value: object, name: str) -> float:
    number = _real(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _capacity(value: object) -> int:
    """``value`` as a ring capacity: an ``int`` of at least two, never a bool."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise ValueError(f"max_frames_tracked must be an int >= 2, got {value!r}")
    return value


def _reading(value: float | None, name: str) -> float | None:
    """A camera reading: ``None`` stays unknown; anything else must be real."""
    return None if value is None else _real(value, name)


def _setting(raw: Mapping[str, Mapping[str, object]], key: str) -> object:
    return raw[key]["value"]


def load_health_settings(path: Path | str | None = None) -> HealthSettings:
    """Read and validate the thresholds file (``str`` or ``Path``; default file)."""
    if path is not None and not isinstance(path, str | Path):
        raise TypeError(f"path must be a str or Path, got {path!r}")
    if isinstance(path, str) and not path:
        raise ValueError("path must not be empty")
    raw = json.loads(
        Path(SETTINGS_PATH if path is None else path).read_text(encoding="utf-8")
    )
    hud = raw["hud_repaint_hz"]
    return HealthSettings(
        hud_repaint_hz=_positive(hud["value"], "hud_repaint_hz"),
        hud_min_hz=_positive(hud["min"], "hud min"),
        hud_max_hz=_positive(hud["max"], "hud max"),
        fps_window_s=_positive(_setting(raw, "fps_window_s"), "fps_window_s"),
        max_frames_tracked=_capacity(_setting(raw, "max_frames_tracked")),
        fps_warn_below=_positive(_setting(raw, "fps_warn_below"), "fps_warn_below"),
        fps_fail_below=_positive(_setting(raw, "fps_fail_below"), "fps_fail_below"),
        drop_warn_fraction=_positive(
            _setting(raw, "drop_warn_fraction"), "drop_warn_fraction"
        ),
        drop_fail_fraction=_positive(
            _setting(raw, "drop_fail_fraction"), "drop_fail_fraction"
        ),
        skew_warn_ms=_positive(_setting(raw, "skew_warn_ms"), "skew_warn_ms"),
        skew_fail_ms=_positive(_setting(raw, "skew_fail_ms"), "skew_fail_ms"),
    )


class CameraCounters:
    """Single-writer frame and drop counters with a timestamp ring (lock-free)."""

    def __init__(self, settings: HealthSettings | None = None) -> None:
        capacity = (settings or load_health_settings()).max_frames_tracked
        self._ring: list[float | None] = [None] * capacity
        self._frames = 0
        self._drops = 0
        self._first: float | None = None
        self._last: float | None = None

    def record_frame(self, timestamp_s: float) -> None:
        """Count one delivered frame stamped ``timestamp_s`` (monotonic seconds)."""
        stamp = _real(timestamp_s, "timestamp_s")
        if stamp < 0.0:
            raise ValueError(f"timestamp_s must not be negative, got {timestamp_s!r}")
        if self._last is not None and stamp < self._last:
            raise ValueError(f"timestamp_s went backwards: {stamp} < {self._last}")
        self._ring[self._frames % len(self._ring)] = stamp
        if self._first is None:
            self._first = stamp
        self._last = stamp
        self._frames += 1

    def record_drop(self) -> None:
        """Count one frame the camera or pipeline lost."""
        self._drops += 1

    @property
    def last_timestamp_s(self) -> float | None:
        """Timestamp of the newest frame, or ``None`` before the first."""
        return self._last

    def snapshot(self, now_s: float, settings: HealthSettings) -> CameraSnapshot:
        """Readings at ``now_s``; a stalled camera reads 0.0 fps, not its old rate."""
        now = _real(now_s, "now_s")
        frames, drops, first = self._frames, self._drops, self._first
        stamps = list(self._ring)
        total = frames + drops
        drop_fraction = None if total == 0 else drops / total
        if frames < 2 or first is None:
            return CameraSnapshot(None, drop_fraction)
        span = min(settings.fps_window_s, now - first)
        if span <= 0.0:
            return CameraSnapshot(None, drop_fraction)
        cutoff = now - settings.fps_window_s
        recent = sum(1 for stamp in stamps if stamp is not None and stamp > cutoff)
        return CameraSnapshot(recent / span, drop_fraction)


def timestamp_skew_ms(latest_s: Mapping[str, float | None]) -> float | None:
    """Spread of the newest frame timestamps across cameras, in ms; else ``None``."""
    stamps = [_real(v, f"timestamp[{k}]") for k, v in latest_s.items() if v is not None]
    if len(stamps) < 2:
        return None
    return (max(stamps) - min(stamps)) * MS_PER_S


def format_fps(fps: float | None) -> str:
    """HUD text for a frame rate."""
    return UNAVAILABLE if fps is None else f"{fps:.1f} fps"


def format_percent(fraction: float | None) -> str:
    """HUD text for a fraction shown as a percentage."""
    return UNAVAILABLE if fraction is None else f"{fraction * PERCENT:.1f}%"


def format_skew_ms(skew_ms: float | None) -> str:
    """HUD text for inter-camera skew."""
    return UNAVAILABLE if skew_ms is None else f"{skew_ms:.1f} ms"


def _rate_level(fps: float | None, target_fps: float, s: HealthSettings) -> Verdict:
    """Verdict of a frame rate alone against its target; unknown when ``None``."""
    if fps is None:
        return Verdict.UNKNOWN
    ratio = fps / target_fps
    if ratio < s.fps_fail_below:
        return Verdict.NOT_READY
    return Verdict.WARNING if ratio < s.fps_warn_below else Verdict.READY


def _camera_level(
    snap: CameraSnapshot, requested_fps: float, s: HealthSettings
) -> Verdict:
    """Verdict contributed by one camera's frame rate and drop fraction."""
    fps = _reading(snap.fps, "fps")
    drop = _reading(snap.drop_fraction, "drop_fraction")
    if fps is not None and fps < 0.0:
        raise ValueError(f"fps must not be negative, got {snap.fps!r}")
    if drop is not None and not 0.0 <= drop <= 1.0:
        raise ValueError(
            f"drop_fraction must be within [0, 1], got {snap.drop_fraction!r}"
        )
    level = Verdict.READY
    if fps is None or drop is None:
        level = Verdict.UNKNOWN
    if fps is not None:
        ratio = fps / requested_fps
        if ratio < s.fps_fail_below:
            return Verdict.NOT_READY
        if ratio < s.fps_warn_below:
            level = Verdict.WARNING
    if drop is not None:
        if drop > s.drop_fail_fraction:
            return Verdict.NOT_READY
        if drop > s.drop_warn_fraction:
            level = Verdict.WARNING
    return level


def verdict_for(
    snapshots: Mapping[str, CameraSnapshot],
    skew_ms: float | None,
    requested_fps: float,
    settings: HealthSettings,
) -> Verdict:
    """Live verdict: not ready beats warning beats unknown beats ready."""
    requested = _positive(requested_fps, "requested_fps")
    levels = [_camera_level(snap, requested, settings) for snap in snapshots.values()]
    if skew_ms is None:
        levels.append(Verdict.UNKNOWN)
    else:
        skew = _real(skew_ms, "skew_ms")
        if skew < 0.0:
            raise ValueError(f"skew_ms must not be negative, got {skew_ms!r}")
        levels.append(
            Verdict.NOT_READY
            if skew > settings.skew_fail_ms
            else Verdict.WARNING
            if skew > settings.skew_warn_ms
            else Verdict.READY
        )
    if not snapshots:
        return Verdict.UNKNOWN if Verdict.NOT_READY not in levels else Verdict.NOT_READY
    for level in (Verdict.NOT_READY, Verdict.WARNING, Verdict.UNKNOWN):
        if level in levels:
            return level
    return Verdict.READY


@dataclass(frozen=True)
class CameraReading:
    """What the HUD shows for one camera.

    ``fps`` is ``None`` while it cannot be known; ``target_fps`` is the rate
    the camera's stream said it would deliver, ``None`` before it has opened.
    """

    fps: float | None
    target_fps: float | None
    verdict: Verdict


@dataclass(frozen=True)
class HealthReading:
    """One HUD repaint: every planned camera (read-only) and the live verdict."""

    cameras: Mapping[str, CameraReading]
    verdict: Verdict


def _camera_reading(
    counter: CameraCounters | None,
    target_fps: float | None,
    now_s: float,
    settings: HealthSettings,
) -> CameraReading:
    if counter is None:  # released or never opened: it delivers nothing
        return CameraReading(None, target_fps, Verdict.NOT_READY)
    fps = counter.snapshot(now_s, settings).fps
    if target_fps is None:
        return CameraReading(fps, None, Verdict.UNKNOWN)
    return CameraReading(fps, target_fps, _rate_level(fps, target_fps, settings))


def read_health(
    counters: Mapping[str, CameraCounters | None],
    target_fps: Mapping[str, float | None],
    now_s: float,
    settings: HealthSettings,
) -> HealthReading:
    """Gather one HUD repaint from the cameras' frame counters.

    The reading is frame rate only. Dropped frames and inter-camera skew are
    deliberately absent: no frame source the rig ships can observe a dropped
    frame (each numbers the frames it delivered), and the live view is a
    re-timed low-rate stream whose arrival times say nothing about how well
    the cameras line up at capture rate. Showing either would be a number the
    hardware never measured, so :func:`verdict_for`, which needs both, is not
    what the HUD uses.

    Preconditions: ``target_fps`` names every camera in ``counters``; a rate
    is positive, or ``None`` for a camera that has not opened yet. Counters of
    ``None`` mean the camera was released or failed: it reads Not ready, never
    unknown. Postcondition: the verdict is the worst camera's (not ready beats
    warning beats unknown beats ready) and is unknown with no camera at all.
    """
    cameras: dict[str, CameraReading] = {}
    for view, counter in counters.items():
        if view not in target_fps:
            raise ValueError(f"no target frame rate for camera {view!r}")
        target = target_fps[view]
        if target is not None:
            target = _positive(target, f"target_fps[{view}]")
        cameras[view] = _camera_reading(counter, target, now_s, settings)
    levels = [reading.verdict for reading in cameras.values()]
    verdict = Verdict.UNKNOWN
    for level in (Verdict.NOT_READY, Verdict.WARNING, Verdict.UNKNOWN, Verdict.READY):
        if level in levels:
            verdict = level
            break
    return HealthReading(MappingProxyType(cameras), verdict)


class HudThrottle:
    """Allow a HUD repaint at most ``hud_repaint_hz`` times per second."""

    def __init__(self, settings: HealthSettings) -> None:
        self._interval_s = 1.0 / settings.hud_repaint_hz
        self._next_s: float | None = None

    def should_repaint(self, now_s: float) -> bool:
        """True when a repaint is due at ``now_s``; the caller then repaints."""
        now = _real(now_s, "now_s")
        if self._next_s is not None and now < self._next_s:
            return False
        self._next_s = now + self._interval_s
        return True
