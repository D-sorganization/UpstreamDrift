"""One swing capture, whatever recorded it (#17824).

Adapters turn markers or 3-D video keypoints into a :class:`SwingCapture`:
segment rotations, a clubhead path and declared errors. Everything downstream
reads that record and never the source format. The MuJoCo adapter lives with its
engine, in ``mujoco/python/swing_capture.py``.

Files are opened through ``motion_pipeline``'s source registry, so its rules
apply unchanged. In particular ``.rw3`` stays fail-closed until its schema is
verified (#17412).

Segment axes are X anterior or volar, Y proximal or up, Z toward the subject's
right in the anatomical position. The club has Y from head to grip. The world is
Z-up, in metres and seconds. Landmark names are always declared, never guessed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from numbers import Real
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np

from src.shared.python.biomechanics.golf_trajectory import Array
from src.shared.python.club_fitting.bend_trace import BendTrace
from src.shared.python.core.handedness import validate_handedness
from src.shared.python.motion_pipeline.contracts import (
    Calibration,
    KeypointSequence,
    MarkerTrajectory,
)
from src.shared.python.motion_pipeline.sources.registry import load_any

Provenance = Literal["measured", "fitted"]

SEGMENTS: tuple[str, ...] = (
    "pelvis",
    "thorax",
    "lead_upper_arm",
    "lead_forearm",
    "lead_hand",
    "trail_upper_arm",
    "trail_forearm",
    "trail_hand",
    "club",
)
#: Rows give Z-up world axes in the source world.
_TO_Z_UP: Mapping[str, Array] = MappingProxyType(
    {
        "+Z": np.eye(3),
        "+Y": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
    }
)
_DEGENERATE = 1e-9


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Real, np.floating, np.integer)
    ):
        raise ValueError(f"{name} must be a finite real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite real number")
    return number


def _positive(value: float, name: str) -> None:
    if not _finite_number(value, name) > 0:
        raise ValueError(f"{name} must be finite and positive")


def _strict_kind(value: object, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a real numeric array")
    return array


@dataclass(frozen=True)
class FittedShaft:
    """Flexible-shaft tip deflection at Impact in the club frame, millimetres.

    ``lead_mm`` is positive with the head ahead of the hands, ``droop_mm`` is
    positive toe-down, as in :class:`BendTrace`. ``limit_mm`` bounds the error
    and ``residual_mm`` is the fit residual.
    """

    lead_mm: float
    droop_mm: float
    limit_mm: float
    residual_mm: float

    def __post_init__(self) -> None:
        _positive(self.limit_mm, "limit_mm")
        if _finite_number(self.residual_mm, "residual_mm") < 0:
            raise ValueError("residual_mm must be finite and non-negative")
        _finite_number(self.lead_mm, "lead_mm")
        _finite_number(self.droop_mm, "droop_mm")

    @classmethod
    def from_bend_trace(
        cls, trace: BendTrace, *, limit_mm: float, residual_mm: float
    ) -> FittedShaft:
        """Read a flexible-shaft fit at Impact."""
        lead, droop = trace.at_impact()
        return cls(lead, droop, limit_mm, residual_mm)


@dataclass(frozen=True)
class SwingContext:
    """What the caller must state about a swing. Times are capture seconds.

    ``rotation_limit_rad`` is the largest orientation error of any segment; all
    reported bounds follow from it. ``rotation_residual_rad`` is the fit residual
    and is required for fitted sources.
    """

    handedness: str
    address_s: float
    impact_s: float
    plane_window_s: tuple[float, float]
    rotation_limit_rad: float
    finish_s: float | None = None
    rotation_residual_rad: float | None = None
    shaft: FittedShaft | None = None

    def __post_init__(self) -> None:
        validate_handedness(self.handedness)
        _positive(self.rotation_limit_rad, "rotation_limit_rad")
        residual = self.rotation_residual_rad
        if (
            residual is not None
            and _finite_number(residual, "rotation_residual_rad") < 0
        ):
            raise ValueError("rotation_residual_rad must be finite and non-negative")
        window_start, window_end = self.plane_window_s
        if not _finite_number(window_start, "plane_window_s") < _finite_number(
            window_end, "plane_window_s"
        ):
            raise ValueError("plane_window_s must be an increasing pair")
        address = _finite_number(self.address_s, "address_s")
        impact = _finite_number(self.impact_s, "impact_s")
        if not address < impact:
            raise ValueError("Address must precede Impact")
        if self.finish_s is not None and not impact < _finite_number(
            self.finish_s, "finish_s"
        ):
            raise ValueError("Finish must follow Impact")


@dataclass(frozen=True)
class SwingCapture:
    """Segment rotations (N, 3, 3) and clubhead path (N, 3) on one clock.

    An absent segment is left out; a missing frame is all NaN. Rotations are
    validated where they are used.
    """

    times_s: Array
    rotations: Mapping[str, Array]
    clubhead_m: Array
    provenance: Provenance
    context: SwingContext

    def __post_init__(self) -> None:
        times = np.asarray(_strict_kind(self.times_s, "times_s"), dtype=float)
        if (
            times.ndim != 1
            or len(times) < 3
            or not np.isfinite(times).all()
            or not (np.diff(times) > 0).all()
        ):
            raise ValueError("times_s must be finite, increasing, three or more frames")
        object.__setattr__(self, "times_s", times)
        unknown = set(self.rotations) - set(SEGMENTS)
        if unknown:
            raise ValueError(f"unknown segments: {sorted(unknown)}")
        if "club" not in self.rotations:
            raise ValueError("club rotations are required to locate Top and P6")
        if any(np.shape(r) != (len(times), 3, 3) for r in self.rotations.values()):
            raise ValueError("every rotation series must have shape (N, 3, 3)")
        for series in self.rotations.values():
            _strict_kind(series, "rotation series")
        if np.shape(self.clubhead_m) != (len(times), 3):
            raise ValueError("clubhead_m must have shape (N, 3)")
        _strict_kind(self.clubhead_m, "clubhead_m")
        declared = self.context
        last = declared.impact_s if declared.finish_s is None else declared.finish_s
        start, end = declared.plane_window_s
        if not (
            times[0] <= min(declared.address_s, start)
            and max(last, end) <= times[-1]
            and start < end
        ):
            raise ValueError("events and plane window must lie inside the capture")
        if self.provenance == "fitted" and declared.rotation_residual_rad is None:
            raise ValueError("a fitted source needs rotation_residual_rad")


@dataclass(frozen=True)
class SegmentLandmarks:
    """Two landmark pairs, each ``(from, to)``, that define one segment.

    ``up`` fixes the long axis Y. ``right`` fixes the side of Z, which is made
    perpendicular to Y.
    """

    up: tuple[str, str]
    right: tuple[str, str]


@dataclass(frozen=True)
class LandmarkMap:
    """Declared landmark names. ``up_axis`` overrides the file's calibration."""

    segments: Mapping[str, SegmentLandmarks]
    clubhead: str
    up_axis: str | None = None


def _segment_rotations(
    points: Mapping[str, Array], landmarks: SegmentLandmarks
) -> Array:
    """Build frames from landmarks; missing or collinear frames are NaN."""
    up = points[landmarks.up[1]] - points[landmarks.up[0]]
    right = points[landmarks.right[1]] - points[landmarks.right[0]]
    anterior = np.cross(up, right)
    lengths = [
        np.linalg.norm(vector, axis=1, keepdims=True) for vector in (up, anterior)
    ]
    usable = (lengths[0] > _DEGENERATE) & (lengths[1] > _DEGENERATE)
    y, x = (
        np.divide(vector, length, out=np.full_like(vector, np.nan), where=usable)
        for vector, length in zip((up, anterior), lengths, strict=True)
    )
    return np.stack([x, y, np.cross(x, y)], axis=2)


def _from_points(
    times: Sequence[float],
    points: Mapping[str, Array],
    landmarks: LandmarkMap,
    calibration: Calibration | None,
    provenance: Provenance,
    context: SwingContext,
) -> SwingCapture:
    axis = landmarks.up_axis or (calibration.world_up_axis if calibration else None)
    if axis is None or axis not in _TO_Z_UP:
        raise ValueError(
            f"the world up axis must be declared as +Y or +Z, got {axis!r}"
        )
    if landmarks.clubhead not in points:
        raise ValueError(
            f"clubhead landmark {landmarks.clubhead!r} is not in the capture"
        )
    to_z_up = _TO_Z_UP[axis].T
    world = {name: np.matmul(value, to_z_up) for name, value in points.items()}
    rotations = {}
    for name, pairs in landmarks.segments.items():
        if set(pairs.up + pairs.right) <= world.keys():
            frames = _segment_rotations(world, pairs)
            if np.isfinite(frames).any():
                rotations[name] = frames
    return SwingCapture(
        times_s=np.array(times, dtype=float),
        rotations=rotations,
        clubhead_m=world[landmarks.clubhead],
        provenance=provenance,
        context=context,
    )


def _stack(frames: Sequence[Mapping[str, tuple[float, float, float]]]) -> dict:
    """Collect per-frame points into (N, 3) arrays with NaN for absences."""
    points: dict[str, Array] = {}
    for index, frame in enumerate(frames):
        for name, position in frame.items():
            if name not in points:
                points[name] = np.full((len(frames), 3), np.nan)
            points[name][index] = position
    return points


def capture_from_markers(
    trajectory: MarkerTrajectory, landmarks: LandmarkMap, context: SwingContext
) -> SwingCapture:
    """Adapt measured markers, such as a ``.c3d`` capture."""
    frames = [
        {n: (m.x, m.y, m.z) for n, m in frame.markers.items() if not m.occluded}
        for frame in trajectory.frames
    ]
    return _from_points(
        [frame.timestamp for frame in trajectory.frames],
        _stack(frames),
        landmarks,
        trajectory.calibration,
        "measured",
        context,
    )


def capture_from_keypoints(
    sequence: KeypointSequence, landmarks: LandmarkMap, context: SwingContext
) -> SwingCapture:
    """Adapt 3-D video keypoints in metres; positions are estimates, so fitted.

    Raises:
        ValueError: For 2-D keypoints or coordinates not declared in metres.
    """
    frames = []
    for frame in sequence.frames:
        found = {}
        for point in frame.keypoints:
            if point.z is None:
                raise ValueError("video capture needs 3-D keypoints")
            if point.name is not None:
                found[point.name] = (point.x, point.y, point.z)
        frames.append(found)
    calibration = sequence.calibration
    declared = sequence.metadata.get(
        "unit_system", calibration.unit_system if calibration else None
    )
    if declared != "meters":
        raise ValueError("video keypoints must be declared in metres")
    return _from_points(
        [frame.timestamp for frame in sequence.frames],
        _stack(frames),
        landmarks,
        calibration,
        "fitted",
        context,
    )


def load_capture(
    path: Path,
    landmarks: LandmarkMap,
    context: SwingContext,
    calibration: Calibration | None = None,
) -> SwingCapture:
    """Load a capture file through the source registry and adapt it.

    Raises:
        UnverifiedRW3SchemaError: For ``.rw3`` while its schema is unverified.
        TypeError: For a source that holds neither markers nor keypoints.
    """
    payload = load_any(Path(path), calibration=calibration)
    if isinstance(payload, MarkerTrajectory):
        return capture_from_markers(payload, landmarks, context)
    if isinstance(payload, KeypointSequence):
        return capture_from_keypoints(payload, landmarks, context)
    raise TypeError(f"{type(payload).__name__} holds neither markers nor keypoints")
