"""Blur-streak club-head recovery for the WP-2 club tracker (#16390).

Around impact the club head moves so fast that a keypoint detector loses it:
the head is smeared into a motion-blur streak. A dedicated streak detector
reports the streak's two end points (unordered: the direction of travel is
not visible in a single exposure) and a confidence. The head at the frame
time, which is mid-exposure, is the streak midpoint, independent of the
end-point order.

:func:`recover_head_from_blur_streaks` fills only the frames whose head
keypoint is missing or unconfident, and only with a plausible streak:

* the grip is observed in that frame;
* the streak confidence reaches ``min_streak_confidence``;
* the midpoint lies at ``length_band`` times the reference shaft length from
  the grip (the reference is the median confident keypoint shaft length);
* the streak is no longer than ``max_streak_to_shaft_ratio`` reference
  shaft lengths.

A frame with neither a confident keypoint nor a plausible streak is masked
(NaN), never interpolated: a bridged gap would invent club motion. Each frame
records its source (``keypoint``, ``blur_streak`` or ``masked``). The output
feeds :func:`club_track.track_club_shaft` unchanged. It is image-plane
geometry, so it is a non-authoritative ``model_scenario`` (ADR 0041).

Settings live in ``src/config/club_blur_streak.json``. Every contract check is
an explicit ``raise`` and holds under ``python -O``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]
BLUR_STREAK_SETTINGS_PATH: Path = (
    Path(__file__).resolve().parents[2] / "config" / "club_blur_streak.json"
)
_SCHEMA = "club-blur-streak/1"
PROVENANCE_TAG = "model_scenario"
UNITS = "pixels (image plane), not metres"
SOURCE_KEYPOINT = "keypoint"
SOURCE_BLUR_STREAK = "blur_streak"
SOURCE_MASKED = "masked"
_PAIR = 2


def _real(value: object, name: str) -> float:
    """Return ``value`` as a finite float; reject bool and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return float(value)


def _unit(value: object, name: str) -> float:
    """Return ``value`` as a float in [0, 1]."""
    number = _real(value, name)
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return number


@dataclass(frozen=True)
class BlurStreakSettings:
    """Validated recovery gates (see the module docstring)."""

    min_keypoint_confidence: float
    min_streak_confidence: float
    length_band: tuple[float, float]
    max_streak_to_shaft_ratio: float
    min_reference_frames: int

    def __post_init__(self) -> None:
        """Reject invalid gates at construction, also under ``python -O``."""
        _unit(self.min_keypoint_confidence, "min_keypoint_confidence")
        _unit(self.min_streak_confidence, "min_streak_confidence")
        band = self.length_band
        if not isinstance(band, (tuple, list)) or len(band) != _PAIR:
            raise ValueError(f"length_band must be a (low, high) pair, got {band!r}")
        low = _real(band[0], "length_band")
        high = _real(band[1], "length_band")
        if not 0.0 < low < high:
            raise ValueError(f"length_band must satisfy 0 < low < high, got {band!r}")
        if _real(self.max_streak_to_shaft_ratio, "max_streak_to_shaft_ratio") <= 0:
            raise ValueError(
                "max_streak_to_shaft_ratio must be > 0, got "
                f"{self.max_streak_to_shaft_ratio!r}"
            )
        frames = self.min_reference_frames
        if isinstance(frames, bool) or not isinstance(frames, int):
            raise TypeError(
                f"min_reference_frames must be an int, got {type(frames).__name__}"
            )
        if frames < 1:
            raise ValueError(f"min_reference_frames must be >= 1, got {frames}")


def _setting(raw: object, key: str, where: str) -> Any:
    """Return ``raw[key]``; a missing field names the file and the field."""
    if not isinstance(raw, dict):
        raise TypeError(f"{where} must be a JSON object, got {type(raw).__name__}")
    if key not in raw:
        raise ValueError(f"{where}: missing required field {key!r}")
    return raw[key]


def load_blur_streak_settings(
    path: Path = BLUR_STREAK_SETTINGS_PATH,
) -> BlurStreakSettings:
    """Load and validate the recovery gates from ``path``.

    Raises:
        ValueError / TypeError: naming the file and field on a missing or
            invalid setting.
    """
    where = Path(path).name
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if _setting(raw, "schema_version", where) != _SCHEMA:
        raise ValueError(f"{where}: schema_version must be {_SCHEMA!r}")
    band = _setting(raw, "length_band", where)
    if not isinstance(band, list):
        raise TypeError(f"{where}: length_band must be a list, got {band!r}")
    return BlurStreakSettings(
        min_keypoint_confidence=_setting(raw, "min_keypoint_confidence", where),
        min_streak_confidence=_setting(raw, "min_streak_confidence", where),
        length_band=cast("tuple[float, float]", tuple(band)),
        max_streak_to_shaft_ratio=_setting(raw, "max_streak_to_shaft_ratio", where),
        min_reference_frames=_setting(raw, "min_reference_frames", where),
    )


@dataclass(frozen=True)
class RecoveredHeadTrack:
    """Per-frame club-head pixels with their source; NaN marks masked frames."""

    head_px: Array
    confidence: Array
    source: tuple[str, ...]
    reference_shaft_length_px: float
    frames_recovered: int
    provenance_tag: str = PROVENANCE_TAG
    authoritative: bool = False
    units: str = UNITS


def _points(value: npt.ArrayLike, name: str, frames: int | None) -> Array:
    """Return a ``(T, 2)`` float array (NaN allowed for absent points)."""
    points = np.asarray(value, dtype=float)
    if points.ndim != _PAIR or points.shape[1] != _PAIR:
        raise ValueError(f"{name} must be (T, 2), got shape {points.shape}")
    if frames is not None and points.shape[0] != frames:
        raise ValueError(f"{name} must have {frames} frames, got {points.shape[0]}")
    return points


def _confidences(value: npt.ArrayLike, name: str, frames: int) -> Array:
    """Return a ``(T,)`` array of finite confidences in [0, 1]."""
    conf = np.asarray(value, dtype=float)
    if conf.shape != (frames,):
        raise ValueError(f"{name} must be ({frames},), got shape {conf.shape}")
    if not (np.isfinite(conf).all() and ((conf >= 0.0) & (conf <= 1.0)).all()):
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return conf


def _finite_rows(points: Array) -> npt.NDArray[np.bool_]:
    """Return a ``(T,)`` mask of the rows whose coordinates are all finite."""
    return np.asarray(np.isfinite(points).all(axis=1), dtype=np.bool_)


def recover_head_from_blur_streaks(
    grip_px: npt.ArrayLike,
    head_px: npt.ArrayLike,
    head_confidence: npt.ArrayLike,
    streak_start_px: npt.ArrayLike,
    streak_end_px: npt.ArrayLike,
    streak_confidence: npt.ArrayLike,
    *,
    settings: BlurStreakSettings | None = None,
) -> RecoveredHeadTrack:
    """Fill keypoint-missed club-head frames from plausible blur streaks.

    Preconditions (explicit raises, also under ``python -O``): every point
    array is ``(T, 2)`` with NaN for an absent point, every confidence array is
    ``(T,)`` and finite in [0, 1], and at least ``min_reference_frames``
    frames carry a confident head keypoint and an observed grip.

    Postconditions: keypoint frames are returned unchanged; every other frame
    is either a streak midpoint that passed every gate or masked (NaN head,
    zero confidence); no frame is interpolated.
    """
    cfg = load_blur_streak_settings() if settings is None else settings
    if not isinstance(cfg, BlurStreakSettings):
        raise TypeError(
            f"settings must be BlurStreakSettings, got {type(cfg).__name__}"
        )
    grip = _points(grip_px, "grip_px", None)
    frames = grip.shape[0]
    head = _points(head_px, "head_px", frames)
    start = _points(streak_start_px, "streak_start_px", frames)
    end = _points(streak_end_px, "streak_end_px", frames)
    head_conf = _confidences(head_confidence, "head_confidence", frames)
    streak_conf = _confidences(streak_confidence, "streak_confidence", frames)

    grip_seen = _finite_rows(grip)
    keypoint = (
        grip_seen & _finite_rows(head) & (head_conf >= cfg.min_keypoint_confidence)
    )
    if int(keypoint.sum()) < cfg.min_reference_frames:
        raise ValueError(
            f"need {cfg.min_reference_frames} confident keypoint frames to size the "
            f"reference shaft, got {int(keypoint.sum())}"
        )
    reference = float(
        np.median(np.linalg.norm(head[keypoint] - grip[keypoint], axis=1))
    )
    if reference <= 0.0:
        raise ValueError(f"reference shaft length must be > 0, got {reference}")

    midpoint = 0.5 * (start + end)
    with np.errstate(invalid="ignore"):
        reach = np.linalg.norm(midpoint - grip, axis=1) / reference
        streak_len = np.linalg.norm(end - start, axis=1) / reference
        low, high = cfg.length_band
        streak = (
            ~keypoint
            & grip_seen
            & _finite_rows(start)
            & _finite_rows(end)
            & (streak_conf >= cfg.min_streak_confidence)
            & (reach >= low)
            & (reach <= high)
            & (streak_len <= cfg.max_streak_to_shaft_ratio)
        )

    out_head = np.full((frames, _PAIR), np.nan)
    out_conf = np.zeros(frames)
    out_head[keypoint], out_conf[keypoint] = head[keypoint], head_conf[keypoint]
    out_head[streak], out_conf[streak] = midpoint[streak], streak_conf[streak]
    source = tuple(
        SOURCE_KEYPOINT if k else SOURCE_BLUR_STREAK if s else SOURCE_MASKED
        for k, s in zip(keypoint, streak, strict=True)
    )
    return RecoveredHeadTrack(
        head_px=out_head,
        confidence=out_conf,
        source=source,
        reference_shaft_length_px=reference,
        frames_recovered=int(streak.sum()),
    )
