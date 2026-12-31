"""Screening gates for a model fitted to an estimated-joint-centre capture.

The capture is itself a model estimate, so every number here is *agreement with
the capture*, never accuracy against the golfer. Limits are provisional
screening values frozen before fitting (#18192). Capture and model always pass
through the same filter and the same differentiation, each side of impact
separately, and a speed or path verdict that changes with the filter cutoff is
reported as inconclusive.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, sosfiltfilt

Array = NDArray[np.float64]
_MIN_SIDE_FRAMES = 8


class Verdict(StrEnum):
    """Outcome of one gate or of a whole swing."""

    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class GateLimits:
    """Provisional screening limits; see the module docstring."""

    body_rms_m: float = 0.030
    landmark_rms_m: float = 0.050
    grip_rms_m: float = 0.015
    clubhead_rms_m: float = 0.030
    speed_fraction: float = 0.03
    path_deg: float = 2.0

    def __post_init__(self) -> None:
        if min(vars(self).values()) <= 0:
            raise ValueError("Gate limits must be positive")


@dataclass(frozen=True)
class LandmarkResidual:
    """Distance statistics of one landmark, metres."""

    rms_m: float
    max_m: float
    worst_frame: int
    impact_m: float


@dataclass(frozen=True)
class ImpactDelivery:
    """Clubhead speed (length units per second) and path at impact.

    ``path_deg`` is the horizontal angle of the velocity from the target line,
    positive toward ``left``.
    """

    speed: float
    path_deg: float


@dataclass(frozen=True)
class DeliveryComparison:
    """Model against capture at one filter cutoff."""

    cutoff_hz: float
    capture: ImpactDelivery
    model: ImpactDelivery

    @property
    def speed_error(self) -> float:
        """Signed model speed error as a fraction of the capture speed."""
        return self.model.speed / self.capture.speed - 1.0

    @property
    def path_error_deg(self) -> float:
        """Signed model path error in degrees, wrapped to a half turn."""
        gap = self.model.path_deg - self.capture.path_deg
        return float((gap + 180.0) % 360.0 - 180.0)

    def within(self, limits: GateLimits) -> tuple[bool, bool]:
        """Whether speed and path meet the limits at this cutoff."""
        return (
            abs(self.speed_error) <= limits.speed_fraction,
            abs(self.path_error_deg) <= limits.path_deg,
        )


def _check_impact(frames: int, impact: int) -> None:
    if not _MIN_SIDE_FRAMES <= impact + 1 <= frames:
        raise ValueError("Impact must leave enough frames before it")


def _sides(frames: int, impact: int) -> tuple[slice, slice]:
    _check_impact(frames, impact)
    return slice(0, impact + 1), slice(impact + 1, frames)


def lowpass_split(x: Array, rate_hz: float, cutoff_hz: float, impact: int) -> Array:
    """Zero-lag low-pass applied separately up to and after the impact frame.

    The impact frame belongs to the first side, so no sample after impact can
    influence a value at or before it, and the reverse. A side too short to
    filter is returned unchanged.
    """
    if not 0 < cutoff_hz < rate_hz / 2:
        raise ValueError("Cutoff must lie between zero and half the rate")
    x = np.asarray(x, dtype=float)
    sos = butter(2, cutoff_hz, fs=rate_hz, output="sos")
    out = x.copy()
    for side in _sides(len(x), impact):
        n = len(x[side])
        if n >= _MIN_SIDE_FRAMES:
            pad = min(n - 1, int(np.ceil(3 * rate_hz / cutoff_hz)))
            out[side] = sosfiltfilt(sos, x[side], axis=0, padlen=pad)
    return out


def velocity_split(x: Array, rate_hz: float, impact: int) -> Array:
    """Second-order time derivative that never differences across impact."""
    if rate_hz <= 0:
        raise ValueError("Rate must be positive")
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(x)
    for side in _sides(len(x), impact):
        if len(x[side]) > 2:
            out[side] = np.gradient(x[side], 1 / rate_hz, axis=0, edge_order=2)
    return out


def landmark_residuals(
    model: Array, capture: Array, labels: Sequence[str], window: slice, impact: int
) -> dict[str, LandmarkResidual]:
    """Per-landmark residuals of ``(frames, labels, 3)`` arrays over ``window``."""
    model, capture = np.asarray(model, float), np.asarray(capture, float)
    if model.shape != capture.shape or model.shape[1:] != (len(labels), 3):
        raise ValueError("Model and capture must both be (frames, labels, 3)")
    gap = np.linalg.norm(model - capture, axis=2)
    start = window.indices(len(gap))[0]
    part = gap[window]
    if not len(part):
        raise ValueError("Residual window is empty")
    return {
        label: LandmarkResidual(
            float(np.sqrt((part[:, i] ** 2).mean())),
            float(part[:, i].max()),
            start + int(part[:, i].argmax()),
            float(gap[impact, i]),
        )
        for i, label in enumerate(labels)
    }


def pooled_rms(
    residuals: Mapping[str, LandmarkResidual], labels: Sequence[str]
) -> float:
    """RMS distance over all frames of the named landmarks."""
    if not labels:
        raise ValueError("At least one landmark is required")
    return float(np.sqrt(np.mean([residuals[n].rms_m ** 2 for n in labels])))


def impact_delivery(
    head: Array,
    rate_hz: float,
    cutoff_hz: float,
    impact: int,
    target: Sequence[float],
    left: Sequence[float],
) -> ImpactDelivery:
    """Speed and path of a clubhead trajectory at the last frame up to impact."""
    velocity = velocity_split(
        lowpass_split(head, rate_hz, cutoff_hz, impact), rate_hz, impact
    )[impact]
    path = np.degrees(
        np.arctan2(velocity @ np.asarray(left), velocity @ np.asarray(target))
    )
    return ImpactDelivery(float(np.linalg.norm(velocity)), float(path))


def compare_delivery(
    model_head: Array,
    capture_head: Array,
    rate_hz: float,
    cutoffs_hz: Sequence[float],
    impact: int,
    target: Sequence[float],
    left: Sequence[float],
) -> list[DeliveryComparison]:
    """Compare delivery at each cutoff with identical processing on both sides."""
    if not cutoffs_hz:
        raise ValueError("At least one cutoff is required")
    return [
        DeliveryComparison(
            fc,
            *(
                impact_delivery(h, rate_hz, fc, impact, target, left)
                for h in (capture_head, model_head)
            ),
        )
        for fc in cutoffs_hz
    ]


def _stable(flags: Sequence[bool]) -> Verdict:
    if all(flags):
        return Verdict.PASS
    return Verdict.INCONCLUSIVE if any(flags) else Verdict.FAIL


def delivery_verdicts(
    comparisons: Sequence[DeliveryComparison], limits: GateLimits
) -> dict[str, Verdict]:
    """Speed and path verdicts; inconclusive when the cutoff decides them."""
    if not comparisons:
        raise ValueError("At least one comparison is required")
    speed, path = zip(*(c.within(limits) for c in comparisons), strict=True)
    return {"impact_speed": _stable(speed), "impact_path": _stable(path)}


def position_verdicts(
    residuals: Mapping[str, LandmarkResidual],
    body: Sequence[str],
    grip: Sequence[str],
    clubhead: Sequence[str],
    limits: GateLimits,
) -> dict[str, Verdict]:
    """Body, per-landmark, grip and clubhead position verdicts."""

    def judge(ok: bool) -> Verdict:
        return Verdict.PASS if ok else Verdict.FAIL

    return {
        "body_rms": judge(pooled_rms(residuals, body) <= limits.body_rms_m),
        "each_landmark": judge(
            all(residuals[n].rms_m <= limits.landmark_rms_m for n in body)
        ),
        "grip": judge(pooled_rms(residuals, grip) <= limits.grip_rms_m),
        "clubhead": judge(pooled_rms(residuals, clubhead) <= limits.clubhead_rms_m),
    }


def overall(verdicts: Mapping[str, Verdict]) -> Verdict:
    """Fail if any gate fails, else inconclusive if any is, else pass."""
    if not verdicts:
        raise ValueError("At least one verdict is required")
    values = set(verdicts.values())
    for level in (Verdict.FAIL, Verdict.INCONCLUSIVE):
        if level in values:
            return level
    return Verdict.PASS


def added_slide_m(model: Array, capture: Array, planted: NDArray[np.bool_]) -> float:
    """Largest horizontal drift of a planted foot point beyond the capture's own.

    Estimated captures let planted feet slide. The model is asked to reproduce
    that motion, so only drift *relative to the capture* over a planted spell is
    a fitting artefact. Returns zero when the point is never planted.
    """
    gap = (np.asarray(model, float) - np.asarray(capture, float))[:, :2]
    planted = np.asarray(planted, dtype=bool)
    if len(planted) != len(gap):
        raise ValueError("Planted flags must match the frames")
    edges = np.flatnonzero(np.diff(np.r_[False, planted, False].astype(int)))
    worst = 0.0
    for start, stop in edges.reshape(-1, 2):
        spell = gap[start:stop]
        worst = max(worst, float(np.linalg.norm(spell - spell[0], axis=1).max()))
    return worst
