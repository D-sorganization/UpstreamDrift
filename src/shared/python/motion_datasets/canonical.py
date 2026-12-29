"""CanonicalSwingTrajectory: SI-unit, Z-up, right-handed swing schema.

Part 2 of the Motion Datasets series (UpstreamDrift#16462, parent epics
#16344 MultiSenseGolf and #16430 NYCU GolfPose). A canonical trajectory is
the single interchange form every motion source converts into before
validation or retargeting: metres, seconds, radians, newtons, kilograms and
a right-handed Z-up world frame. Native frames and units are converted
explicitly at the boundary -- never inferred -- and every contract failure
is fail-closed.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from src.shared.python.core.constants import GRAVITY_M_S2

SCHEMA_VERSION = "canonical_swing_v1"
CANONICAL_FRAME_ID = "z_up_rh"
STANDARD_GRAVITY_M_S2 = GRAVITY_M_S2
_GRAVITY_MAGNITUDE_TOLERANCE = 0.05
_GRAVITY_AXIS_TOLERANCE = 1e-9
_TIME_TOLERANCE_S = 1e-9

_UNIT_CHANNELS = (
    "length",
    "time",
    "angle",
    "force",
    "mass",
    "linear_velocity",
    "angular_velocity",
)
_SI_TOKENS = {
    "length": "m",
    "time": "s",
    "angle": "rad",
    "force": "N",
    "mass": "kg",
    "linear_velocity": "m/s",
    "angular_velocity": "rad/s",
}


class CanonicalSwingError(Exception):
    """Base class for canonical swing schema contract failures."""


class TrajectorySchemaError(CanonicalSwingError):
    """A shape, key or declaration violates the canonical schema."""


class NonSiUnitError(CanonicalSwingError):
    """A declared channel unit is not an SI unit."""

    def __init__(self, channel: str, unit: str, si_unit: str) -> None:
        super().__init__(
            f"non-SI unit {unit!r} for channel {channel!r}; declare SI {si_unit!r}"
        )
        self.channel = channel
        self.unit = unit


class FrameContractError(CanonicalSwingError):
    """A frame id or frame conversion is outside the Z-up contract."""


class NonFiniteSampleError(CanonicalSwingError):
    """A numeric stream contains NaN or infinity."""


class NonMonotonicTimeError(CanonicalSwingError):
    """A time vector is not strictly increasing."""


class EventContractError(CanonicalSwingError):
    """Swing landmarks are unordered or outside the recorded span."""


class GravityContractError(CanonicalSwingError):
    """The gravity vector does not match the Z-up convention."""


class NativeFrameId(str, Enum):
    """Frames a source dataset may natively record in."""

    Z_UP_RH = "z_up_rh"
    Y_UP_RH = "y_up_rh"
    CAM_OPTICAL_RH = "cam_optical_rh"
    PNS_LOCAL_RH = "pns_local_rh"


_FRAME_ROTATIONS: dict[NativeFrameId, np.ndarray] = {
    NativeFrameId.Z_UP_RH: np.eye(3),
    NativeFrameId.Y_UP_RH: np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
    ),
    NativeFrameId.CAM_OPTICAL_RH: np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]
    ),
    NativeFrameId.PNS_LOCAL_RH: np.eye(3),
}


class LengthUnit(str, Enum):
    """Length units accepted at the native boundary."""

    METRE = "m"
    CENTIMETRE = "cm"
    MILLIMETRE = "mm"
    INCH = "in"


class AngleUnit(str, Enum):
    """Angle units accepted at the native boundary."""

    RADIAN = "rad"
    DEGREE = "deg"


class ForceUnit(str, Enum):
    """Force units accepted at the native boundary."""

    NEWTON = "N"
    POUND_FORCE = "lbf"


_LENGTH_TO_M = {
    LengthUnit.METRE: 1.0,
    LengthUnit.CENTIMETRE: 0.01,
    LengthUnit.MILLIMETRE: 0.001,
    LengthUnit.INCH: 0.0254,
}
_ANGLE_TO_RAD = {
    AngleUnit.RADIAN: 1.0,
    AngleUnit.DEGREE: math.pi / 180.0,
}
_FORCE_TO_N = {
    ForceUnit.NEWTON: 1.0,
    ForceUnit.POUND_FORCE: 4.4482216152605,
}


def has_bool_or_string_element(values: Any) -> bool:
    """Return whether array-like ``values`` holds any bool or string element.

    Call this before coercion: ``np.asarray([[True, 0.5]])`` promotes the
    bool to ``1.0``, so the resulting dtype alone cannot reveal it. Ragged
    input that NumPy cannot stack returns ``False``; coercing it then raises.
    """
    if isinstance(values, np.ndarray) and values.dtype != object:
        return values.dtype == bool or values.dtype.kind in "US"
    try:
        elements = np.asarray(values, dtype=object).ravel().tolist()
    except (TypeError, ValueError):
        return False
    return any(isinstance(item, (bool, np.bool_, str, bytes)) for item in elements)


def _as_float_array(name: str, values: Any) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TrajectorySchemaError(f"{name}: not a numeric array: {exc}") from exc
    if not np.all(np.isfinite(array)):
        raise NonFiniteSampleError(f"{name}: contains non-finite values")
    return array


def _require_time(name: str, time_s: Any) -> np.ndarray:
    array = _as_float_array(name, time_s)
    if array.ndim != 1 or array.size < 2:
        raise TrajectorySchemaError(
            f"{name}: expected a 1-D vector with at least 2 samples, got shape "
            f"{array.shape}"
        )
    if np.any(np.diff(array) <= 0.0):
        raise NonMonotonicTimeError(f"{name}: time vector is not strictly increasing")
    return array


def _require_names(name: str, names: Any) -> tuple[str, ...]:
    if isinstance(names, (str, bytes)) or not isinstance(names, Sequence):
        raise TrajectorySchemaError(f"{name}: expected a sequence of names")
    cleaned = tuple(str(entry) for entry in names)
    if not cleaned:
        raise TrajectorySchemaError(f"{name}: at least one name is required")
    if any(not entry.strip() for entry in cleaned):
        raise TrajectorySchemaError(f"{name}: names must be non-empty")
    if len(set(cleaned)) != len(cleaned):
        raise TrajectorySchemaError(f"{name}: names must be unique")
    return cleaned


def _coerce_enum(name: str, enum_type: Any, value: Any) -> Any:
    try:
        return enum_type(value)
    except ValueError as exc:
        allowed = ", ".join(member.value for member in enum_type)
        raise TrajectorySchemaError(
            f"{name}: {value!r} is not one of [{allowed}]"
        ) from exc


def frame_to_z_up_rh(points: Any, native_frame: NativeFrameId | str) -> np.ndarray:
    """Rotate native 3-D points into the right-handed Z-up world frame."""
    try:
        frame = NativeFrameId(native_frame)
    except ValueError as exc:
        allowed = ", ".join(member.value for member in NativeFrameId)
        raise FrameContractError(
            f"unknown native_frame {native_frame!r}; expected one of [{allowed}]"
        ) from exc
    array = _as_float_array("points", points)
    if array.ndim < 1 or array.shape[-1] != 3:
        raise TrajectorySchemaError(
            f"points: last axis must hold (x, y, z), got shape {array.shape}"
        )
    return array @ _FRAME_ROTATIONS[frame].T


def length_to_metres(values: Any, unit: LengthUnit | str) -> np.ndarray:
    """Scale native length samples to metres."""
    scale = _LENGTH_TO_M[_coerce_enum("length unit", LengthUnit, unit)]
    return _as_float_array("length values", values) * scale


def angle_to_radians(values: Any, unit: AngleUnit | str) -> np.ndarray:
    """Scale native angle samples to radians."""
    scale = _ANGLE_TO_RAD[_coerce_enum("angle unit", AngleUnit, unit)]
    return _as_float_array("angle values", values) * scale


def force_to_newtons(values: Any, unit: ForceUnit | str) -> np.ndarray:
    """Scale native force samples to newtons."""
    scale = _FORCE_TO_N[_coerce_enum("force unit", ForceUnit, unit)]
    return _as_float_array("force values", values) * scale


def _validate_unit_mapping(mapping: Mapping[str, Any]) -> None:
    for channel in _UNIT_CHANNELS:
        value = mapping.get(channel)
        if not isinstance(value, str):
            raise TrajectorySchemaError(
                f"unit channel {channel!r} must be a string, got {type(value).__name__}"
            )
        if value != _SI_TOKENS[channel]:
            raise NonSiUnitError(channel, value, _SI_TOKENS[channel])


@dataclass(frozen=True)
class UnitDeclarationV1:
    """The only units a canonical trajectory may declare: SI."""

    length: str = "m"
    time: str = "s"
    angle: str = "rad"
    force: str = "N"
    mass: str = "kg"
    linear_velocity: str = "m/s"
    angular_velocity: str = "rad/s"

    def __post_init__(self) -> None:
        _validate_unit_mapping(self.as_mapping())

    def as_mapping(self) -> dict[str, str]:
        """Return the channel -> SI token declaration."""
        return {channel: getattr(self, channel) for channel in _UNIT_CHANNELS}

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> UnitDeclarationV1:
        """Validate an external declaration, defaulting unset channels to SI."""
        if not isinstance(mapping, Mapping):
            raise TrajectorySchemaError("units: expected a mapping")
        unknown = sorted(set(mapping) - set(_UNIT_CHANNELS))
        if unknown:
            raise TrajectorySchemaError(
                f"units: unknown channel(s) {unknown}; expected a subset of "
                f"{list(_UNIT_CHANNELS)}"
            )
        merged: dict[str, Any] = {
            channel: _SI_TOKENS[channel] for channel in _UNIT_CHANNELS
        }
        merged.update(dict(mapping))
        _validate_unit_mapping(merged)
        return cls(**merged)


@dataclass(frozen=True)
class SwingEventV1:
    """One named swing landmark in seconds."""

    name: str
    time_s: float


@dataclass(frozen=True)
class SwingEventsV1:
    """Ordered swing landmarks recorded inside the keypoint span."""

    address_s: float
    top_s: float
    impact_s: float
    finish_s: float

    def __post_init__(self) -> None:
        landmarks = (self.address_s, self.top_s, self.impact_s, self.finish_s)
        if not all(math.isfinite(value) for value in landmarks):
            raise EventContractError(f"swing events must be finite: {landmarks}")
        if any(
            first >= second
            for first, second in zip(landmarks, landmarks[1:], strict=False)
        ):
            raise EventContractError(f"swing events are out of order: {landmarks}")

    def ordered(self) -> tuple[SwingEventV1, ...]:
        """Return the four landmarks in swing order."""
        return (
            SwingEventV1("address", self.address_s),
            SwingEventV1("top", self.top_s),
            SwingEventV1("impact", self.impact_s),
            SwingEventV1("finish", self.finish_s),
        )

    def require_within(self, start_s: float, end_s: float) -> None:
        """Require every landmark inside the recorded keypoint span."""
        if (
            self.address_s < start_s - _TIME_TOLERANCE_S
            or self.finish_s > end_s + _TIME_TOLERANCE_S
        ):
            raise EventContractError(
                f"swing events span [{self.address_s}, {self.finish_s}] s outside "
                f"the keypoint span [{start_s}, {end_s}] s"
            )


@dataclass(frozen=True)
class KeypointStreamV1:
    """Tracked 3-D keypoints in metres on a strictly increasing time base."""

    names: tuple[str, ...]
    time_s: np.ndarray
    positions_m: np.ndarray
    confidence: np.ndarray | None = None

    def __post_init__(self) -> None:
        names = _require_names("keypoints.names", self.names)
        time_s = _require_time("keypoints.time_s", self.time_s)
        positions = _as_float_array("keypoints.positions_m", self.positions_m)
        expected = (time_s.size, len(names), 3)
        if positions.shape != expected:
            raise TrajectorySchemaError(
                f"keypoints.positions_m: shape {positions.shape} != {expected}"
            )
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "time_s", time_s)
        object.__setattr__(self, "positions_m", positions)
        if self.confidence is not None:
            confidence = _as_float_array("keypoints.confidence", self.confidence)
            if confidence.shape != (time_s.size, len(names)):
                raise TrajectorySchemaError(
                    f"keypoints.confidence: shape {confidence.shape} != "
                    f"{(time_s.size, len(names))}"
                )
            if np.any(confidence < 0.0) or np.any(confidence > 1.0):
                raise TrajectorySchemaError(
                    "keypoints.confidence: values must lie in [0, 1]"
                )
            object.__setattr__(self, "confidence", confidence)

    @property
    def sample_rate_hz(self) -> float:
        """Mean keypoint sample rate in hertz."""
        return float(1.0 / np.mean(np.diff(self.time_s)))


@dataclass(frozen=True)
class ForcePlateStreamV1:
    """Ground reaction forces in newtons and centres of pressure in metres."""

    names: tuple[str, ...]
    time_s: np.ndarray
    force_n: np.ndarray
    cop_m: np.ndarray
    moment_nm: np.ndarray | None = None

    def __post_init__(self) -> None:
        names = _require_names("force_plates.names", self.names)
        time_s = _require_time("force_plates.time_s", self.time_s)
        expected = (time_s.size, len(names), 3)
        force = _as_float_array("force_plates.force_n", self.force_n)
        cop = _as_float_array("force_plates.cop_m", self.cop_m)
        for name, array in (("force_n", force), ("cop_m", cop)):
            if array.shape != expected:
                raise TrajectorySchemaError(
                    f"force_plates.{name}: shape {array.shape} != {expected}"
                )
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "time_s", time_s)
        object.__setattr__(self, "force_n", force)
        object.__setattr__(self, "cop_m", cop)
        if self.moment_nm is not None:
            moment = _as_float_array("force_plates.moment_nm", self.moment_nm)
            if moment.shape != expected:
                raise TrajectorySchemaError(
                    f"force_plates.moment_nm: shape {moment.shape} != {expected}"
                )
            object.__setattr__(self, "moment_nm", moment)


@dataclass(frozen=True)
class SourceProvenanceV1:
    """Where a canonical trajectory came from and in which native units."""

    dataset_id: str
    native_frame: NativeFrameId = NativeFrameId.Z_UP_RH
    native_length_unit: LengthUnit = LengthUnit.METRE
    native_angle_unit: AngleUnit = AngleUnit.RADIAN
    native_force_unit: ForceUnit = ForceUnit.NEWTON
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_id, str) or not self.dataset_id.strip():
            raise TrajectorySchemaError("provenance.dataset_id must be non-empty")
        for name, enum_type, value in (
            ("native_frame", NativeFrameId, self.native_frame),
            ("native_length_unit", LengthUnit, self.native_length_unit),
            ("native_angle_unit", AngleUnit, self.native_angle_unit),
            ("native_force_unit", ForceUnit, self.native_force_unit),
        ):
            object.__setattr__(self, name, _coerce_enum(name, enum_type, value))
        if not isinstance(self.notes, str):
            raise TrajectorySchemaError("provenance.notes must be a string")


_TRAJECTORY_KEYS = frozenset(
    {
        "schema_version",
        "frame_id",
        "units",
        "gravity_m_s2",
        "events",
        "keypoints",
        "force_plates",
        "provenance",
    }
)


def _require_only(mapping: Mapping[str, Any], name: str, allowed: Any) -> None:
    extra = sorted(set(mapping) - set(allowed))
    if extra:
        raise TrajectorySchemaError(f"{name}: unknown key(s) {extra}")


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TrajectorySchemaError(f"{name}: expected a mapping")
    return value


@dataclass(frozen=True)
class CanonicalSwingTrajectory:
    """The SI, Z-up, right-handed interchange form of one golf swing."""

    events: SwingEventsV1
    keypoints: KeypointStreamV1
    provenance: SourceProvenanceV1
    force_plates: ForcePlateStreamV1 | None = None
    units: UnitDeclarationV1 = field(default_factory=UnitDeclarationV1)
    frame_id: str = CANONICAL_FRAME_ID
    schema_version: str = SCHEMA_VERSION
    gravity_m_s2: tuple[float, float, float] = (
        0.0,
        0.0,
        -GRAVITY_M_S2,
    )
    club_tracking_mode: str = "absent"
    has_calibrated_grf: bool = False

    @property
    def positions_m(self) -> np.ndarray:
        """Tracked keypoint positions in metres (alias for keypoints.positions_m)."""
        return self.keypoints.positions_m

    def __post_init__(self) -> None:
        if not isinstance(self.events, SwingEventsV1):
            raise TrajectorySchemaError("events must be a SwingEventsV1")
        if not isinstance(self.keypoints, KeypointStreamV1):
            raise TrajectorySchemaError("keypoints must be a KeypointStreamV1")
        if not isinstance(self.provenance, SourceProvenanceV1):
            raise TrajectorySchemaError("provenance must be a SourceProvenanceV1")
        if self.force_plates is not None and not isinstance(
            self.force_plates, ForcePlateStreamV1
        ):
            raise TrajectorySchemaError(
                "force_plates must be a ForcePlateStreamV1 or None"
            )
        if self.schema_version != SCHEMA_VERSION:
            raise TrajectorySchemaError(
                f"schema_version must be {SCHEMA_VERSION!r}, got "
                f"{self.schema_version!r}"
            )
        if self.frame_id != CANONICAL_FRAME_ID:
            raise FrameContractError(
                f"frame_id must be {CANONICAL_FRAME_ID!r} (SI Z-up right-handed), "
                f"got {self.frame_id!r}"
            )
        if not isinstance(self.units, UnitDeclarationV1):
            raise TrajectorySchemaError("units must be a UnitDeclarationV1")
        if not isinstance(self.club_tracking_mode, str) or not self.club_tracking_mode:
            raise TrajectorySchemaError("club_tracking_mode must be a non-empty string")
        if not isinstance(self.has_calibrated_grf, bool):
            raise TrajectorySchemaError("has_calibrated_grf must be a bool")
        if self.has_calibrated_grf and self.force_plates is None:
            raise TrajectorySchemaError(
                "has_calibrated_grf requires a calibrated force_plates stream"
            )
        self.events.require_within(
            float(self.keypoints.time_s[0]), float(self.keypoints.time_s[-1])
        )
        gravity = _as_float_array("gravity_m_s2", self.gravity_m_s2)
        if gravity.shape != (3,):
            raise GravityContractError(
                f"gravity_m_s2 must be a 3-vector, got shape {gravity.shape}"
            )
        if (
            abs(gravity[0]) > _GRAVITY_AXIS_TOLERANCE
            or abs(gravity[1]) > _GRAVITY_AXIS_TOLERANCE
            or gravity[2] >= 0.0
        ):
            raise GravityContractError(
                "gravity must point along -Z in the Z-up right-handed frame, got "
                f"{gravity.tolist()}"
            )
        magnitude = float(np.linalg.norm(gravity))
        if abs(magnitude - GRAVITY_M_S2) > _GRAVITY_MAGNITUDE_TOLERANCE:
            raise GravityContractError(
                f"gravity magnitude {magnitude:.6f} m/s^2 is not "
                f"{GRAVITY_M_S2} +/- {_GRAVITY_MAGNITUDE_TOLERANCE}"
            )
        object.__setattr__(
            self, "gravity_m_s2", tuple(float(value) for value in gravity)
        )

    @property
    def duration_s(self) -> float:
        """Recorded keypoint duration in seconds."""
        return float(self.keypoints.time_s[-1] - self.keypoints.time_s[0])

    @property
    def keypoint_rate_hz(self) -> float:
        """Mean keypoint sample rate in hertz."""
        return self.keypoints.sample_rate_hz

    def canonical_payload(self) -> dict[str, Any]:
        """Return the JSON-ready payload the fingerprint is computed over."""
        keypoints: dict[str, Any] = {
            "names": list(self.keypoints.names),
            "time_s": self.keypoints.time_s,
            "positions_m": self.keypoints.positions_m,
        }
        if self.keypoints.confidence is not None:
            keypoints["confidence"] = self.keypoints.confidence
        force_plates: dict[str, Any] | None = None
        if self.force_plates is not None:
            force_plates = {
                "names": list(self.force_plates.names),
                "time_s": self.force_plates.time_s,
                "force_n": self.force_plates.force_n,
                "cop_m": self.force_plates.cop_m,
            }
            if self.force_plates.moment_nm is not None:
                force_plates["moment_nm"] = self.force_plates.moment_nm
        provenance = self.provenance
        native_frame = provenance.native_frame
        native_length_unit = provenance.native_length_unit
        native_angle_unit = provenance.native_angle_unit
        native_force_unit = provenance.native_force_unit
        return {
            "schema_version": self.schema_version,
            "frame_id": self.frame_id,
            "units": self.units.as_mapping(),
            "gravity_m_s2": list(self.gravity_m_s2),
            "events": {
                "address_s": self.events.address_s,
                "top_s": self.events.top_s,
                "impact_s": self.events.impact_s,
                "finish_s": self.events.finish_s,
            },
            "keypoints": keypoints,
            "force_plates": force_plates,
            "provenance": {
                "dataset_id": provenance.dataset_id,
                "native_frame": native_frame.value,
                "native_length_unit": native_length_unit.value,
                "native_angle_unit": native_angle_unit.value,
                "native_force_unit": native_force_unit.value,
                "notes": provenance.notes,
            },
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a plain JSON-serializable copy of the canonical payload."""
        return _normalize(self.canonical_payload())

    def canonical_json(self) -> str:
        """Serialize the payload as sorted-key compact JSON (stable digest)."""
        return json.dumps(
            _normalize(self.canonical_payload()),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )

    def canonical_sha256(self) -> str:
        """Return the SHA-256 of the canonical JSON payload."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CanonicalSwingTrajectory:
        """Validate an external mapping into a canonical trajectory."""
        mapping = _mapping(payload, "payload")
        missing = sorted(_TRAJECTORY_KEYS - set(mapping))
        if missing:
            raise TrajectorySchemaError(f"payload: missing required key(s) {missing}")
        _require_only(mapping, "payload", _TRAJECTORY_KEYS)
        events_payload = _mapping(mapping["events"], "events")
        _require_only(
            events_payload, "events", {"address_s", "top_s", "impact_s", "finish_s"}
        )
        keypoints_payload = _mapping(mapping["keypoints"], "keypoints")
        _require_only(
            keypoints_payload,
            "keypoints",
            {"names", "time_s", "positions_m", "confidence"},
        )
        provenance_payload = _mapping(mapping["provenance"], "provenance")
        _require_only(
            provenance_payload,
            "provenance",
            {
                "dataset_id",
                "native_frame",
                "native_length_unit",
                "native_angle_unit",
                "native_force_unit",
                "notes",
            },
        )
        force_payload = mapping["force_plates"]
        force_plates: ForcePlateStreamV1 | None = None
        if force_payload is not None:
            force_mapping = _mapping(force_payload, "force_plates")
            _require_only(
                force_mapping,
                "force_plates",
                {"names", "time_s", "force_n", "cop_m", "moment_nm"},
            )
            force_plates = ForcePlateStreamV1(
                names=tuple(force_mapping["names"]),
                time_s=force_mapping["time_s"],
                force_n=force_mapping["force_n"],
                cop_m=force_mapping["cop_m"],
                moment_nm=force_mapping.get("moment_nm"),
            )
        gravity = mapping["gravity_m_s2"]
        if isinstance(gravity, (str, bytes)) or not isinstance(gravity, Sequence):
            raise GravityContractError("gravity_m_s2: expected a 3-element sequence")
        if len(gravity) != 3:
            raise GravityContractError(
                f"gravity_m_s2: expected 3 elements, got {len(gravity)}"
            )
        return cls(
            events=cls._events_from_mapping(events_payload),
            keypoints=KeypointStreamV1(
                names=tuple(keypoints_payload["names"]),
                time_s=keypoints_payload["time_s"],
                positions_m=keypoints_payload["positions_m"],
                confidence=keypoints_payload.get("confidence"),
            ),
            provenance=SourceProvenanceV1(
                dataset_id=provenance_payload["dataset_id"],
                native_frame=provenance_payload.get("native_frame", "z_up_rh"),
                native_length_unit=provenance_payload.get("native_length_unit", "m"),
                native_angle_unit=provenance_payload.get("native_angle_unit", "rad"),
                native_force_unit=provenance_payload.get("native_force_unit", "N"),
                notes=provenance_payload.get("notes", ""),
            ),
            force_plates=force_plates,
            units=UnitDeclarationV1.from_mapping(_mapping(mapping["units"], "units")),
            frame_id=str(mapping["frame_id"]),
            schema_version=str(mapping["schema_version"]),
            gravity_m_s2=(
                float(gravity[0]),
                float(gravity[1]),
                float(gravity[2]),
            ),
        )

    @staticmethod
    def _events_from_mapping(mapping: Mapping[str, Any]) -> SwingEventsV1:
        try:
            return SwingEventsV1(
                address_s=float(mapping["address_s"]),
                top_s=float(mapping["top_s"]),
                impact_s=float(mapping["impact_s"]),
                finish_s=float(mapping["finish_s"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise TrajectorySchemaError(f"events: invalid landmark: {exc}") from exc


def _normalize(value: Any) -> Any:
    """Convert numpy values to JSON types and fold -0.0 into 0.0."""
    if isinstance(value, np.ndarray):
        return [_normalize(entry) for entry in value.tolist()]
    if isinstance(value, np.generic):
        return _normalize(value.item())
    if isinstance(value, float):
        return 0.0 if value == 0.0 else value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): _normalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(entry) for entry in value]
    return value
