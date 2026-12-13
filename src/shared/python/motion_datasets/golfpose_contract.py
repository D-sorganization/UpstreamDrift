"""NYCU GolfPose (17+5) interchange contract ``golfpose_v1`` (#16431).

Part of the Motion Datasets series serving the NYCU GolfPose integration
(#16430). The EULA-protected capture is never committed to this repository:
an external converter emits this document and :mod:`golfpose_adapter`
converts it into the canonical SI Z-up trajectory. Every contract failure
is fail-closed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final

import numpy as np

from src.shared.python.motion_datasets.canonical import (
    LengthUnit,
    NativeFrameId,
    SwingEventsV1,
)

GOLFPOSE_SCHEMA_VERSION: Final = "golfpose_v1"
# COCO-17 body keypoints in the published order.
BODY_KEYPOINTS_17: Final[tuple[str, ...]] = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
# The five golf-channel keypoints: both hands and three points along the club.
CLUB_KEYPOINTS_5: Final[tuple[str, ...]] = (
    "left_hand",
    "right_hand",
    "club_grip",
    "club_shaft",
    "club_head",
)
GOLFPOSE_KEYPOINTS: Final[tuple[str, ...]] = BODY_KEYPOINTS_17 + CLUB_KEYPOINTS_5
N_BODY_KEYPOINTS: Final = len(BODY_KEYPOINTS_17)
N_CLUB_KEYPOINTS: Final = len(CLUB_KEYPOINTS_5)
N_KEYPOINTS: Final = len(GOLFPOSE_KEYPOINTS)

_FRAME_KEYS = frozenset({"frame_index", "time_s", "positions", "confidence"})
_SEQUENCE_KEYS = frozenset(
    {
        "schema_version",
        "subject_id",
        "swing_id",
        "keypoint_names",
        "native_frame",
        "native_length_unit",
        "events",
        "frames",
        "notes",
        "timebase",
    }
)


class GolfPoseContractError(ValueError):
    """Base class for ``golfpose_v1`` contract failures."""


class GolfPoseKeypointError(GolfPoseContractError):
    """The keypoint channel set or ordering violates the 17+5 contract."""


class GolfPoseFrameError(GolfPoseContractError):
    """A frame index, timestamp or sample array violates the contract."""


def _float_array(name: str, values: Any) -> np.ndarray:
    if isinstance(values, (bool, str, bytes)):
        raise GolfPoseFrameError(f"{name}: expected a numeric array, got {values!r}")
    if isinstance(values, (list, tuple)):
        try:
            object_array = np.asarray(values, dtype=object)
        except (TypeError, ValueError) as exc:
            raise GolfPoseFrameError(f"{name}: not a numeric array: {exc}") from exc
        if any(
            isinstance(item, (bool, str, bytes))
            for item in object_array.ravel().tolist()
        ):
            raise GolfPoseFrameError(
                f"{name}: expected a numeric array, got bool/string element"
            )
    try:
        raw = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise GolfPoseFrameError(f"{name}: not a numeric array: {exc}") from exc
    if raw.dtype == bool or raw.dtype.kind in "USO":
        raise GolfPoseFrameError(
            f"{name}: expected a numeric array, got dtype {raw.dtype}"
        )
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise GolfPoseFrameError(f"{name}: not a numeric array: {exc}") from exc
    if not np.all(np.isfinite(array)):
        raise GolfPoseFrameError(f"{name}: contains non-finite values")
    return array


def _finite_float(name: str, value: Any, error: type[GolfPoseContractError]) -> float:
    """Coerce a real (non-bool, non-string) number to a finite float."""
    if isinstance(value, (bool, str, bytes)):
        raise error(f"{name}: expected a number, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise error(f"{name}: expected a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise error(f"{name}: must be finite, got {value!r}")
    return number


def _coerce_enum(name: str, enum_type: Any, value: Any) -> Any:
    try:
        return enum_type(value)
    except ValueError as exc:
        allowed = ", ".join(member.value for member in enum_type)
        raise GolfPoseContractError(
            f"{name}: {value!r} is not one of [{allowed}]"
        ) from exc


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise GolfPoseContractError(f"{name}: expected a mapping")
    return value


def _keypoint_names(value: Any) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (Sequence, np.ndarray)):
        raise GolfPoseKeypointError(
            f"keypoint_names: expected a sequence of names, got {type(value).__name__}"
        )
    names = tuple(value)
    if any(not isinstance(name, str) for name in names):
        raise GolfPoseKeypointError("keypoint_names: every entry must be a string")
    return names


def _string(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise GolfPoseContractError(
            f"{name}: expected a string, got {type(value).__name__}"
        )
    return value


def _require_keys(
    mapping: Mapping[str, Any], name: str, required: Any, optional: Any = ()
) -> None:
    missing = sorted(set(required) - set(mapping))
    extra = sorted(set(mapping) - set(required) - set(optional))
    if missing:
        raise GolfPoseContractError(f"{name}: missing required key(s) {missing}")
    if extra:
        raise GolfPoseContractError(f"{name}: unknown key(s) {extra}")


class TimebaseMode(str, Enum):
    """How a document's frame timestamps were established."""

    VERIFIED_PTS = "verified_pts"
    NOMINAL_FPS = "nominal_fps"
    UNVERIFIED = "unverified"


class GolfPoseTimebaseError(GolfPoseContractError):
    """The declared timebase is incomplete or overstates its authority."""


@dataclass(frozen=True)
class GolfPoseTimebaseV1:
    """Declared timing authority for ``golfpose_v1`` frame timestamps.

    ``unverified`` is the fail-closed default: an absent declaration is never
    promoted to an exact clock. ``verified_pts`` requires evidence;
    ``nominal_fps`` requires a rate and stays explicitly non-authoritative;
    ``unverified`` may not claim a rate at all.
    """

    mode: TimebaseMode = TimebaseMode.UNVERIFIED
    rate_hz: float | None = None
    evidence: str = ""

    def __post_init__(self) -> None:
        mode = _coerce_enum("timebase.mode", TimebaseMode, self.mode)
        if not isinstance(self.evidence, str):
            raise GolfPoseTimebaseError("timebase.evidence must be a string")
        if self.rate_hz is not None:
            rate = _finite_float(
                "timebase.rate_hz", self.rate_hz, GolfPoseTimebaseError
            )
            if rate <= 0.0:
                raise GolfPoseTimebaseError(
                    f"timebase.rate_hz must be positive, got {rate!r}"
                )
            object.__setattr__(self, "rate_hz", rate)
        if mode is TimebaseMode.VERIFIED_PTS and not self.evidence.strip():
            raise GolfPoseTimebaseError(
                "timebase.evidence is required for verified_pts"
            )
        if mode is TimebaseMode.NOMINAL_FPS and self.rate_hz is None:
            raise GolfPoseTimebaseError("timebase.rate_hz is required for nominal_fps")
        if mode is TimebaseMode.UNVERIFIED and self.rate_hz is not None:
            raise GolfPoseTimebaseError(
                "timebase.rate_hz must be absent for an unverified timebase"
            )
        object.__setattr__(self, "mode", mode)

    @property
    def mode_value(self) -> str:
        """Serialized mode name, without reaching through the enum."""
        return self.mode.value

    def to_dict(self) -> dict[str, Any]:
        """Return the plain JSON-serializable timebase declaration."""
        return {
            "mode": self.mode_value,
            "rate_hz": self.rate_hz,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class GolfPoseFrameV1:
    """One GolfPose sample: 22 keypoints in native units on the native frame."""

    frame_index: int
    time_s: float
    positions: np.ndarray
    confidence: np.ndarray | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.frame_index, bool)
            or not isinstance(self.frame_index, int)
            or self.frame_index < 0
        ):
            raise GolfPoseFrameError(
                f"frame_index must be a non-negative int, got {self.frame_index!r}"
            )
        time_s = _finite_float("time_s", self.time_s, GolfPoseFrameError)
        positions = _float_array("positions", self.positions)
        if positions.shape != (N_KEYPOINTS, 3):
            raise GolfPoseFrameError(
                f"positions: shape {positions.shape} != {(N_KEYPOINTS, 3)}"
            )
        object.__setattr__(self, "time_s", time_s)
        object.__setattr__(self, "positions", positions)
        if self.confidence is not None:
            confidence = _float_array("confidence", self.confidence)
            if confidence.shape != (N_KEYPOINTS,):
                raise GolfPoseFrameError(
                    f"confidence: shape {confidence.shape} != {(N_KEYPOINTS,)}"
                )
            if np.any((confidence < 0.0) | (confidence > 1.0)):
                raise GolfPoseFrameError("confidence: values must lie in [0, 1]")
            object.__setattr__(self, "confidence", confidence)


@dataclass(frozen=True)
class GolfPoseSequenceV1:
    """One converted GolfPose swing: frames, events and native conventions."""

    subject_id: str
    swing_id: str
    frames: tuple[GolfPoseFrameV1, ...]
    events: SwingEventsV1
    native_frame: NativeFrameId = NativeFrameId.CAM_OPTICAL_RH
    native_length_unit: LengthUnit = LengthUnit.MILLIMETRE
    keypoint_names: tuple[str, ...] = GOLFPOSE_KEYPOINTS
    notes: str = ""
    timebase: GolfPoseTimebaseV1 = field(default_factory=GolfPoseTimebaseV1)
    schema_version: str = GOLFPOSE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name, value in (
            ("subject_id", self.subject_id),
            ("swing_id", self.swing_id),
        ):
            if not isinstance(value, str) or not value.strip():
                raise GolfPoseContractError(f"{name} must be a non-empty string")
        if self.schema_version != GOLFPOSE_SCHEMA_VERSION:
            raise GolfPoseContractError(
                f"schema_version must be {GOLFPOSE_SCHEMA_VERSION!r}, got "
                f"{self.schema_version!r}"
            )
        keypoint_names = _keypoint_names(self.keypoint_names)
        if keypoint_names != GOLFPOSE_KEYPOINTS:
            raise GolfPoseKeypointError(
                "keypoint_names must be the 17 body keypoints followed by the 5 "
                f"golf keypoints in order; got {keypoint_names}"
            )
        object.__setattr__(self, "keypoint_names", GOLFPOSE_KEYPOINTS)
        object.__setattr__(
            self,
            "native_frame",
            _coerce_enum("native_frame", NativeFrameId, self.native_frame),
        )
        object.__setattr__(
            self,
            "native_length_unit",
            _coerce_enum("native_length_unit", LengthUnit, self.native_length_unit),
        )
        frames = tuple(self.frames)
        if len(frames) < 2:
            raise GolfPoseFrameError(f"frames: expected at least 2, got {len(frames)}")
        if any(not isinstance(frame, GolfPoseFrameV1) for frame in frames):
            raise GolfPoseFrameError("frames: every entry must be a GolfPoseFrameV1")
        indices = [frame.frame_index for frame in frames]
        if indices != list(range(len(frames))):
            raise GolfPoseFrameError(
                f"frames: frame_index must be contiguous from 0, got {indices}"
            )
        time_s = np.array([frame.time_s for frame in frames], dtype=np.float64)
        if np.any(np.diff(time_s) <= 0.0):
            raise GolfPoseFrameError("frames: time_s must be strictly increasing")
        has_confidence = [frame.confidence is not None for frame in frames]
        if any(has_confidence) and not all(has_confidence):
            raise GolfPoseFrameError(
                "frames: confidence must be present on every frame or on none"
            )
        if not isinstance(self.events, SwingEventsV1):
            raise GolfPoseContractError("events must be a SwingEventsV1")
        self.events.require_within(float(time_s[0]), float(time_s[-1]))
        object.__setattr__(self, "frames", frames)
        if not isinstance(self.notes, str):
            raise GolfPoseContractError("notes must be a string")
        if not isinstance(self.timebase, GolfPoseTimebaseV1):
            raise GolfPoseContractError("timebase must be a GolfPoseTimebaseV1")

    @property
    def time_s(self) -> np.ndarray:
        """Frame timestamps in seconds."""
        return np.array([frame.time_s for frame in self.frames], dtype=np.float64)

    @property
    def is_timing_exact(self) -> bool:
        """True only when the timestamps carry verified clock authority."""
        return self.timebase.mode is TimebaseMode.VERIFIED_PTS

    @property
    def positions(self) -> np.ndarray:
        """Stacked ``(frames, 22, 3)`` samples in native length units."""
        return np.stack([frame.positions for frame in self.frames])

    @property
    def confidence(self) -> np.ndarray | None:
        """Stacked ``(frames, 22)`` confidence, or None when no frame carries it.

        ``__post_init__`` guarantees confidence is homogeneous, so a mixed
        sequence can never reach here.
        """
        if all(frame.confidence is None for frame in self.frames):
            return None
        return np.stack([frame.confidence for frame in self.frames])  # type: ignore[misc]

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-serializable copy of the contract payload."""
        return {
            "schema_version": self.schema_version,
            "subject_id": self.subject_id,
            "swing_id": self.swing_id,
            "keypoint_names": list(self.keypoint_names),
            "native_frame": self.native_frame.value,
            "native_length_unit": self.native_length_unit.value,
            "events": {
                "address_s": self.events.address_s,
                "top_s": self.events.top_s,
                "impact_s": self.events.impact_s,
                "finish_s": self.events.finish_s,
            },
            "frames": [
                {
                    "frame_index": frame.frame_index,
                    "time_s": frame.time_s,
                    "positions": frame.positions.tolist(),
                    "confidence": (
                        None if frame.confidence is None else frame.confidence.tolist()
                    ),
                }
                for frame in self.frames
            ],
            "notes": self.notes,
            "timebase": self.timebase.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> GolfPoseSequenceV1:
        """Validate an external mapping into a GolfPose sequence."""
        mapping = _mapping(payload, "payload")
        _require_keys(mapping, "payload", _SEQUENCE_KEYS - {"timebase"}, {"timebase"})
        raw_frames = mapping["frames"]
        if isinstance(raw_frames, (str, bytes)) or not isinstance(raw_frames, Sequence):
            raise GolfPoseFrameError("frames: expected a sequence")
        frames = []
        for index, raw in enumerate(raw_frames):
            frame = _mapping(raw, f"frames[{index}]")
            _require_keys(
                frame, f"frames[{index}]", _FRAME_KEYS - {"confidence"}, {"confidence"}
            )
            frames.append(
                GolfPoseFrameV1(
                    frame_index=frame["frame_index"],
                    time_s=frame["time_s"],
                    positions=frame["positions"],
                    confidence=frame.get("confidence"),
                )
            )
        events = _mapping(mapping["events"], "events")
        _require_keys(events, "events", {"address_s", "top_s", "impact_s", "finish_s"})
        try:
            swing_events = SwingEventsV1(
                address_s=_finite_float(
                    "address_s", events["address_s"], GolfPoseContractError
                ),
                top_s=_finite_float("top_s", events["top_s"], GolfPoseContractError),
                impact_s=_finite_float(
                    "impact_s", events["impact_s"], GolfPoseContractError
                ),
                finish_s=_finite_float(
                    "finish_s", events["finish_s"], GolfPoseContractError
                ),
            )
        except GolfPoseContractError:
            raise
        except ValueError as exc:
            raise GolfPoseContractError(f"events: invalid landmark: {exc}") from exc
        raw_timebase = mapping.get("timebase")
        if raw_timebase is None:
            timebase = GolfPoseTimebaseV1()
        else:
            timebase_map = _mapping(raw_timebase, "timebase")
            _require_keys(timebase_map, "timebase", {"mode"}, {"rate_hz", "evidence"})
            timebase = GolfPoseTimebaseV1(
                mode=timebase_map["mode"],
                rate_hz=timebase_map.get("rate_hz"),
                evidence=timebase_map.get("evidence", ""),
            )
        return cls(
            subject_id=_string(mapping["subject_id"], "subject_id"),
            swing_id=_string(mapping["swing_id"], "swing_id"),
            frames=tuple(frames),
            events=swing_events,
            native_frame=mapping.get("native_frame", "cam_optical_rh"),
            native_length_unit=mapping.get("native_length_unit", "mm"),
            keypoint_names=_keypoint_names(mapping["keypoint_names"]),
            notes=_string(mapping.get("notes", ""), "notes"),
            timebase=timebase,
            schema_version=_string(mapping["schema_version"], "schema_version"),
        )
