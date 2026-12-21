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
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

__all__ = [
    "UNAVAILABLE",
    "CameraCounters",
    "CameraReading",
    "CameraSnapshot",
    "HealthReading",
    "HealthSettings",
    "HudThrottle",
    "Verdict",
    "camera_verdict",
    "format_fps",
    "format_percent",
    "format_skew_ms",
    "load_health_settings",
    "paired_skew_ms",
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

    def record_drop(self, count: int = 1) -> None:
        """Count ``count`` frames the camera or pipeline lost (at least one)."""
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"count must be an int, got {count!r}")
        if count < 1:
            raise ValueError(f"count must be at least 1, got {count!r}")
        self._drops += count

    def recent_timestamps(self) -> tuple[float, ...]:
        """The tracked frame timestamps, oldest first (a lock-free copy)."""
        return tuple(sorted(stamp for stamp in list(self._ring) if stamp is not None))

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


def _nearest(stamps: Sequence[float], anchor: float) -> float:
    """The entry of ascending ``stamps`` closest to ``anchor``."""
    at = bisect_left(stamps, anchor)
    return min(stamps[max(at - 1, 0) : at + 1], key=lambda stamp: abs(stamp - anchor))


def paired_skew_ms(stamps_s: Mapping[str, Sequence[float]]) -> float | None:
    """Spread of the best-paired frames across cameras, in ms; else ``None``.

    The newest frames of free-running cameras differ by up to a frame period
    depending on the instant they are sampled, so their raw spread flickers.
    Pairing each camera's frame nearest to the oldest "newest frame" gives the
    spread a reconstruction would actually see, which is steady between reads.
    A camera with no frame yet is left out; fewer than two leaves ``None``.
    """
    series = [
        sorted(_real(stamp, f"timestamp[{view}]") for stamp in stamps)
        for view, stamps in stamps_s.items()
        if len(stamps)
    ]
    if len(series) < 2:
        return None
    anchor = min(stamps[-1] for stamps in series)
    paired = [_nearest(stamps, anchor) for stamps in series]
    return (max(paired) - min(paired)) * MS_PER_S


def format_fps(fps: float | None) -> str:
    """HUD text for a frame rate."""
    return UNAVAILABLE if fps is None else f"{fps:.1f} fps"


def format_percent(fraction: float | None) -> str:
    """HUD text for a fraction shown as a percentage."""
    return UNAVAILABLE if fraction is None else f"{fraction * PERCENT:.1f}%"


def format_skew_ms(skew_ms: float | None) -> str:
    """HUD text for inter-camera skew."""
    return UNAVAILABLE if skew_ms is None else f"{skew_ms:.1f} ms"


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


def camera_verdict(
    snapshot: CameraSnapshot, requested_fps: float, settings: HealthSettings
) -> Verdict:
    """Verdict of one camera against the rate it was asked for."""
    return _camera_level(snapshot, _positive(requested_fps, "requested_fps"), settings)


def _skew_level(skew_ms: float | None, settings: HealthSettings) -> Verdict:
    """Verdict contributed by the inter-camera skew; unknown when it is ``None``."""
    if skew_ms is None:
        return Verdict.UNKNOWN
    skew = _real(skew_ms, "skew_ms")
    if skew < 0.0:
        raise ValueError(f"skew_ms must not be negative, got {skew_ms!r}")
    if skew > settings.skew_fail_ms:
        return Verdict.NOT_READY
    return Verdict.WARNING if skew > settings.skew_warn_ms else Verdict.READY


def _worst(levels: Sequence[Verdict]) -> Verdict:
    """Not ready beats warning beats unknown beats ready."""
    for level in (Verdict.NOT_READY, Verdict.WARNING, Verdict.UNKNOWN):
        if level in levels:
            return level
    return Verdict.READY


def verdict_for(
    snapshots: Mapping[str, CameraSnapshot],
    skew_ms: float | None,
    requested_fps: float,
    settings: HealthSettings,
) -> Verdict:
    """Live verdict: not ready beats warning beats unknown beats ready."""
    requested = _positive(requested_fps, "requested_fps")
    levels = [_camera_level(snap, requested, settings) for snap in snapshots.values()]
    levels.append(_skew_level(skew_ms, settings))
    if not snapshots:
        return Verdict.UNKNOWN if Verdict.NOT_READY not in levels else Verdict.NOT_READY
    return _worst(levels)


@dataclass(frozen=True)
class CameraReading:
    """What the HUD shows for one camera; ``None`` readings are unknown."""

    fps: float | None
    drop_fraction: float | None
    requested_fps: float
    verdict: Verdict


@dataclass(frozen=True)
class HealthReading:
    """One HUD repaint: every camera, the paired skew and the live verdict."""

    cameras: Mapping[str, CameraReading]
    skew_ms: float | None
    skew_verdict: Verdict
    verdict: Verdict


def read_health(
    counters: Mapping[str, CameraCounters | None],
    requested_fps: Mapping[str, float],
    now_s: float,
    settings: HealthSettings,
) -> HealthReading:
    """Gather one HUD repaint from the cameras' counters.

    Preconditions: ``requested_fps`` names every camera in ``counters`` with a
    positive rate. A camera whose counters are ``None`` has been released or
    never opened: it delivers nothing, so it reads Not ready, never unknown.
    Postcondition: the verdict is the worst of every camera and the skew, and
    is unknown when there is no camera at all.
    """
    cameras: dict[str, CameraReading] = {}
    stamps: dict[str, Sequence[float]] = {}
    for view, counter in counters.items():
        if view not in requested_fps:
            raise ValueError(f"no requested frame rate for camera {view!r}")
        requested = _positive(requested_fps[view], f"requested_fps[{view}]")
        if counter is None:
            cameras[view] = CameraReading(None, None, requested, Verdict.NOT_READY)
            continue
        snap = counter.snapshot(now_s, settings)
        level = _camera_level(snap, requested, settings)
        cameras[view] = CameraReading(snap.fps, snap.drop_fraction, requested, level)
        stamps[view] = counter.recent_timestamps()
    skew_ms = paired_skew_ms(stamps)
    skew_level = _skew_level(skew_ms, settings)
    if not cameras:
        return HealthReading(cameras, skew_ms, skew_level, Verdict.UNKNOWN)
    levels = [reading.verdict for reading in cameras.values()]
    if len(cameras) > 1:  # one camera has no partner to be out of step with
        levels.append(skew_level)
    return HealthReading(cameras, skew_ms, skew_level, _worst(levels))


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
