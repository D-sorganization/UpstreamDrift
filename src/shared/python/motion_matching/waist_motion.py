"""Address-relative paths of observed waist marker pairs in a fixed stance.

Use the native Z-up world for event detection. The ankle line gives the
golfer's left-to-right direction and both toes verify the forward sign.
Neither the target line nor anatomical hip centres are inferred.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from io import StringIO
from numbers import Integral
from typing import TypeAlias

import numpy as np

from src.shared.python.biomechanics.posture_impact_metrics import (
    compute_segment_translations,
)
from src.shared.python.swing_comparison.motion import CAPTURE_A_CLUBHEAD_LABELS

from .tour_capture_contract import TourCapture
from .turn_receipt import CaptureTurnInputs, capture_turn_inputs

Point: TypeAlias = tuple[float, float, float]
PathSamples: TypeAlias = tuple[Point | None, ...]
SIDE = ("WaistLeft", "WaistRight")
REAR = ("WaistLBack", "WaistRBack")


@dataclass(frozen=True)
class WaistMotion:
    """Original zero-based event indices and address-to-impact observations."""

    address: int
    top: int
    impact: int
    width_mm: float
    time_s: tuple[float, ...]
    side_mm: PathSamples
    rear_mm: PathSamples

    def __post_init__(self) -> None:
        """Reject partial or misaligned records before serialization or replay."""
        _validate_indices(self.address, self.top, self.impact)
        count = self.impact - self.address + 1
        if not math.isfinite(self.width_mm) or self.width_mm <= 0:
            raise ValueError("Expected positive finite stance width")
        if len(self.time_s) != count:
            raise ValueError("Expected an inclusive address-to-impact clock")
        _check_time(self.time_s)
        for path in (self.side_mm, self.rear_mm):
            if len(path) != count:
                raise ValueError("Expected one waist observation per timestamp")
            if path[0] is None and any(p is not None for p in path):
                raise ValueError("Cannot measure displacement without an address")
            if path[0] is not None and path[0] != (0.0, 0.0, 0.0):
                raise ValueError("Displacements must start at zero")
            for point in path:
                if point is not None and (
                    len(point) != 3 or not all(map(math.isfinite, point))
                ):
                    raise ValueError("Expected finite XYZ displacements or a gap")
        if self.side_mm[0] is None and self.rear_mm[0] is None:
            raise ValueError("At least one waist pair must be visible at address")


@dataclass(frozen=True)
class _Stance:
    """Fixed axes in metres derived solely from the address markers."""

    right: np.ndarray
    forward: np.ndarray
    width: float


def _validate_indices(start: int, top: int, stop: int) -> None:
    """Only accept distinct ordered integer indices."""
    if any(
        not isinstance(i, Integral) or isinstance(i, bool) for i in (start, top, stop)
    ):
        raise ValueError("Expected integer event samples")
    if not 0 <= start < top < stop:
        raise ValueError("Expected distinct address, top and impact samples")


def _check_time(clock: np.ndarray | tuple[float, ...]) -> np.ndarray:
    """Ensure finite increasing timestamps on input and exported windows."""
    t = np.asarray(clock, dtype=float)
    if t.ndim != 1 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Expected increasing sample times in seconds")
    return t


def _events(source: CaptureTurnInputs) -> tuple[int, int, int]:
    """Validate the event labels on the same clock as the recorded markers."""
    t = _check_time(source.t)
    e = source.events
    indices = (e.address_idx, e.top_idx, e.impact_idx)
    times = (e.address_time, e.top_time, e.impact_time)
    _validate_indices(*indices)
    start, top, stop = map(int, indices)
    if stop >= len(t):
        raise ValueError("Expected distinct address, top and impact samples")
    if not np.allclose(t[[start, top, stop]], times, atol=1e-9, rtol=0):
        raise ValueError("Event times do not match the sample clock")
    return start, top, stop


def _marker(source: CaptureTurnInputs, label: str) -> np.ndarray:
    """Guard against missing labels and accidental array broadcasting."""
    value = source.markers.get(label)
    if value is None or np.shape(value) != (len(source.t), 3):
        raise ValueError(f"Expected one XYZ position per sample for {label}")
    return np.asarray(value, dtype=float)


def _stance(source: CaptureTurnInputs, index: int) -> _Stance:
    """Use a level ankle line, checking axis orientation before projection."""

    def at_address(label: str) -> np.ndarray:
        xyz = _marker(source, label)[index]
        if not np.isfinite(xyz).all():
            raise ValueError(f"Missing {label} at address")
        return xyz

    left, right = at_address("LAnkleOut"), at_address("RAnkleOut")
    axis = right - left
    axis[2] = 0
    width = float(np.linalg.norm(axis))
    if not 0.05 <= width <= 2:
        raise ValueError("Check stance width, marker units and up axis")
    axis /= width
    forward = np.array([-axis[1], axis[0], 0.0])
    for label, ankle in (("LToeIn", left), ("RToeIn", right)):
        if (at_address(label) - ankle) @ forward <= 0:
            raise ValueError("Check up axis and left/right toe labels at address")
    if at_address("HeadTop")[2] <= max(left[2], right[2]):
        raise ValueError("Head marker must lie above the ankles at address")
    return _Stance(axis, forward, width)


def _path(
    source: CaptureTurnInputs, pair: tuple[str, str], window: slice, stance: _Stance
) -> PathSamples:
    """An absent address invalidates this pair alone. Never bridge a dropout."""
    t = source.t[window]
    unavailable: PathSamples = (None,) * len(t)
    if any(label not in source.markers for label in pair):
        return unavailable
    left, right = (_marker(source, label)[window] for label in pair)
    present = np.isfinite(left).all(axis=1) & np.isfinite(right).all(axis=1)
    if not present[0]:
        return unavailable
    midpoint = np.full_like(left, np.nan)
    midpoint[present] = 0.5 * left[present] + 0.5 * right[present]
    # Only take the position projections. The velocity fields assume a uniform
    # clock, whereas this report preserves the actual timestamps for replay.
    projections = compute_segment_translations(
        midpoint,
        0,
        float(np.median(np.diff(t))),
        "+".join(pair),
        stance.right,
        stance.forward,
        lab_frame="X_right_Y_toes_Z_up",
    )
    xyz = zip(projections.sway_m, projections.thrust_m, projections.lift_m, strict=True)
    samples: list[Point | None] = []
    for valid, (x, y, z) in zip(present, xyz, strict=True):
        point = (1000 * x, 1000 * y, 1000 * z)
        if valid and not all(map(math.isfinite, point)):
            raise ValueError("Unrepresentable displacement in millimetres")
        samples.append(point if valid else None)
    return tuple(samples)


def waist_motion(source: CaptureTurnInputs) -> WaistMotion:
    """Resolve both midpoint trajectories from native Z-up metre observations."""
    start, top, stop = _events(source)
    stance = _stance(source, start)
    window = slice(start, stop + 1)
    side = _path(source, SIDE, window, stance)
    rear = _path(source, REAR, window, stance)
    times = tuple(float(t) for t in source.t[window])
    return WaistMotion(start, top, stop, 1000 * stance.width, times, side, rear)


def capture_waist_motion(capture: TourCapture) -> WaistMotion:
    """Use the same event estimates as the turn receipt on a Y-up capture."""
    if not isinstance(capture, TourCapture):
        raise TypeError("Expected a validated TourCapture")
    indices = [
        i
        for i, label in enumerate(capture.labels)
        if label in CAPTURE_A_CLUBHEAD_LABELS
    ]
    valid = np.asarray(capture.valid[:, indices].any(axis=1))
    if np.count_nonzero(valid) < 3:
        raise ValueError("Need clubhead markers to estimate events")
    source = capture_turn_inputs(capture)
    if not all(valid[i] for i in _events(source)):
        raise ValueError("Missing clubhead markers at a swing event")
    return waist_motion(source)


def waist_csv(motion: WaistMotion) -> str:
    """Preserve original frame indices, sample times and both unfilled paths."""
    output = StringIO(newline="")
    writer = csv.writer(output)
    coordinates = [
        f"{pair}_{axis}_mm"
        for pair in ("side", "rear")
        for axis in ("right", "toes", "up")
    ]
    writer.writerow(
        ["frame", "time_s", "impact_ms", "event", "stance_mm", *coordinates]
    )
    events = {
        motion.address: "address",
        motion.top: "top",
        motion.impact: "estimated impact",
    }
    rows = zip(motion.time_s, motion.side_mm, motion.rear_mm, strict=True)
    missing = ("", "", "")
    for index, (t, side, rear) in enumerate(rows, start=motion.address):
        ms = (t - motion.time_s[-1]) * 1000
        writer.writerow(
            [
                index,
                t,
                ms,
                events.get(index, ""),
                motion.width_mm,
                *(side or missing),
                *(rear or missing),
            ]
        )
    return output.getvalue()
