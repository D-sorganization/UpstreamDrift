"""Estimated-joint-centre C3D captures as an immutable, unit-explicit record.

Markerless systems export *estimated joint centres*, not skin markers, together
with their own cameras, swing events and derived channels. This module reads
such a file into :class:`JointCenterCapture` without guessing: points come out
in metres, events in seconds on the point clock, and the statements the file
makes about its own provenance (how the rate, scale and forces were obtained)
are kept verbatim so a consumer can refuse to report an absolute speed when the
time base is unknown (#18192).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.data_io.native_dll_guard import import_ezc3d

Array = NDArray[np.float64]

UNKNOWN = "unknown"
_LENGTH_TO_M = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}
_ORTHONORMAL_TOLERANCE = 1e-3
#: Groups with a set meaning; statements about the source live in any other group.
_FORMAT_GROUPS = frozenset(
    {"POINT", "ANALOG", "EVENT", "FORCE_PLATFORM", "CAMERAS", "PROCESSING", "TRIAL"}
)


def _frozen(values: Any, name: str) -> Array:
    """Finite copy of ``values`` over immutable bytes, so it stays read-only."""
    data = np.asarray(values, dtype=float)
    if not np.isfinite(data).all():
        raise ValueError(f"{name} must be finite")
    return np.frombuffer(data.tobytes(), dtype=float).reshape(data.shape)


def _require_positive(value: float, name: str) -> None:
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _require_unique(labels: Sequence[str], kind: str) -> None:
    if len(set(labels)) != len(labels):
        raise ValueError(f"{kind} labels must be unique")


@dataclass(frozen=True)
class PinholeCamera:
    """Calibrated camera with ``pixel ~ K R^T (X - C)``, ``R`` camera-to-world.

    Columns of ``axes`` are the camera's image-right, image-down and viewing
    directions in capture axes.
    """

    label: str
    position_m: Array
    axes: Array
    intrinsic: Array
    image_size_px: tuple[int, int]

    def __post_init__(self) -> None:
        if np.shape(self.position_m) != (3,):
            raise ValueError("Camera position must be a 3-vector")
        if np.shape(self.axes) != (3, 3) or np.shape(self.intrinsic) != (3, 3):
            raise ValueError("Camera axes and intrinsic must be 3x3 matrices")
        for name in ("position_m", "axes", "intrinsic"):
            frozen = _frozen(getattr(self, name), f"Camera {name}")
            object.__setattr__(self, name, frozen)
        gram = self.axes.T @ self.axes
        if np.abs(gram - np.eye(3)).max() > _ORTHONORMAL_TOLERANCE:
            raise ValueError("Camera axes must be orthonormal")
        if min(self.image_size_px) <= 0:
            raise ValueError("Camera image size must be positive")

    def project(self, points_m: Array) -> tuple[Array, Array]:
        """Pixels ``(..., 2)`` and depths ``(...)`` of world points in metres.

        Points at or behind the camera plane come back as ``nan`` pixels.
        """
        local = (np.asarray(points_m, dtype=float) - self.position_m) @ self.axes
        depth = local[..., 2]
        image = local @ np.asarray(self.intrinsic).T
        safe = np.where(depth > 0, image[..., 2], np.nan)
        return image[..., :2] / safe[..., None], depth


@dataclass(frozen=True)
class JointCenterCapture:
    """One swing of estimated joint centres. Lengths in metres, times in seconds."""

    rate_hz: float
    labels: tuple[str, ...]
    points_m: Array  # (frames, labels, 3)
    events_s: Mapping[str, float]
    cameras: Mapping[str, PinholeCamera] = field(default_factory=dict)
    channels: Mapping[str, Array] = field(default_factory=dict)
    channel_units: Mapping[str, str] = field(default_factory=dict)
    channel_rate_hz: float | None = None
    body_mass_kg: float | None = None
    height_m: float | None = None
    provenance: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate, then detach from the caller as read-only copies."""
        _require_positive(self.rate_hz, "Point rate")
        for name in ("channel_rate_hz", "body_mass_kg", "height_m"):
            if (value := getattr(self, name)) is not None:
                _require_positive(value, name)
        if np.ndim(self.points_m) != 3 or np.shape(self.points_m)[1:] != (
            len(self.labels),
            3,
        ):
            raise ValueError("points_m must be (frames, labels, 3)")
        if not len(self.points_m):
            raise ValueError("Capture needs at least one frame")
        _require_unique(self.labels, "Point")
        channels = {
            name: _frozen(samples, f"Channel {name}")
            for name, samples in self.channels.items()
        }
        object.__setattr__(self, "labels", tuple(self.labels))
        object.__setattr__(self, "points_m", _frozen(self.points_m, "points_m"))
        object.__setattr__(self, "channels", MappingProxyType(channels))
        for name in ("events_s", "cameras", "channel_units", "provenance"):
            proxy = MappingProxyType(dict(getattr(self, name)))
            object.__setattr__(self, name, proxy)
        last = (len(self.points_m) - 0.5) / self.rate_hz
        for name, time_s in self.events_s.items():
            if not 0 <= time_s <= last:
                raise ValueError(f"Event {name} lies outside the capture")

    @property
    def frames(self) -> int:
        """Number of point frames."""
        return len(self.points_m)

    @property
    def has_known_time_base(self) -> bool:
        """False when the file says its rate is unknown: report no absolute speed."""
        source = self.provenance.get("RATE_SOURCE", "").strip().lower()
        return source not in ("", UNKNOWN)

    def point(self, label: str) -> Array:
        """Trajectory ``(frames, 3)`` of one labelled point."""
        if label not in self.labels:
            raise ValueError(f"Unknown point {label}")
        return np.asarray(self.points_m[:, self.labels.index(label)])

    def event_frame(self, name: str) -> int:
        """Nearest point frame of a named event."""
        if name not in self.events_s:
            raise ValueError(f"Unknown event {name}")
        frame = round(self.events_s[name] * self.rate_hz)
        return min(int(frame), self.frames - 1)

    def rigid_length_m(self, a: str, b: str) -> tuple[float, float]:
        """Mean and standard deviation of the distance between two points."""
        gap = np.linalg.norm(self.point(a) - self.point(b), axis=1)
        return float(gap.mean()), float(gap.std())


def _value(parameters: Mapping[str, Any], group: str, name: str) -> Any:
    return parameters.get(group, {}).get(name, {}).get("value")


def _first(parameters: Mapping[str, Any], group: str, name: str) -> float | None:
    value = _value(parameters, group, name)
    return None if value is None or not len(value) else float(value[0])


def _events(parameters: Mapping[str, Any]) -> dict[str, float]:
    labels = _value(parameters, "EVENT", "LABELS") or []
    if not labels:
        return {}
    _require_unique([str(name) for name in labels], "Event")
    minutes, seconds = np.asarray(_value(parameters, "EVENT", "TIMES"), dtype=float)
    return {
        str(name): float(60 * m + s)
        for name, m, s in zip(labels, minutes, seconds, strict=True)
    }


def _cameras(parameters: Mapping[str, Any], to_m: float) -> dict[str, PinholeCamera]:
    labels = _value(parameters, "CAMERAS", "LABELS") or []
    if not labels:
        return {}
    _require_unique([str(name) for name in labels], "Camera")
    position, axes, intrinsic, size = (
        np.asarray(_value(parameters, "CAMERAS", name), dtype=float)
        for name in ("POSITION", "AXES", "INTRINSIC", "IMAGE_SIZE")
    )
    return {
        str(name): PinholeCamera(
            str(name),
            position[:, i] * to_m,
            axes[:, :, i],
            intrinsic[:, :, i],
            (int(size[0, i]), int(size[1, i])),
        )
        for i, name in enumerate(labels)
    }


def _provenance(parameters: Mapping[str, Any]) -> dict[str, str]:
    """First text of every parameter in the groups the C3D format does not define."""
    out: dict[str, str] = {}
    for group in sorted(parameters.keys() - _FORMAT_GROUPS):
        for name, entry in parameters.get(group, {}).items():
            value = entry.get("value") if isinstance(entry, Mapping) else None
            if value and isinstance(value[0], str):
                out[name] = value[0]
    return out


def _channels(
    parameters: Mapping[str, Any], analogs: Array
) -> tuple[dict[str, Array], dict[str, str]]:
    """Samples and units by analog label; labels must match the sample block."""
    names = [str(x) for x in _value(parameters, "ANALOG", "LABELS") or []]
    units = [str(x) for x in _value(parameters, "ANALOG", "UNITS") or []]
    samples = np.asarray(analogs, dtype=float)
    if samples.ndim != 3 or samples.shape[:2] != (1, len(names)):
        raise ValueError(
            f"Analog samples {samples.shape} do not match {len(names)} labels"
        )
    _require_unique(names, "Analog")
    if units and len(units) != len(names):
        raise ValueError(f"Analog unit count {len(units)} differs from labels")
    return (
        dict(zip(names, samples[0], strict=True)),
        dict(zip(names, units, strict=True)) if units else {},
    )


def capture_from_c3d_fields(
    parameters: Mapping[str, Any],
    points: Array,
    analogs: Array,
) -> JointCenterCapture:
    """Build a capture from decoded C3D parameters, points and analog samples.

    ``points`` is ``(3 or 4, labels, frames)`` in the file's POINT:UNITS and
    ``analogs`` is ``(1, channels, samples)``. Raises ``ValueError`` for an
    undeclared length unit or for a missing coordinate, rather than assuming.
    """
    units = (_value(parameters, "POINT", "UNITS") or [""])[0].strip().lower()
    if units not in _LENGTH_TO_M:
        raise ValueError(f"Unsupported or missing point unit {units!r}")
    to_m = _LENGTH_TO_M[units]
    xyz = np.moveaxis(np.asarray(points, dtype=float)[:3], 0, -1).swapaxes(0, 1)
    if not np.isfinite(xyz).all():
        raise ValueError("Capture has missing joint centres")
    rate = _first(parameters, "POINT", "RATE")
    if rate is None:
        raise ValueError("Capture declares no point rate")
    labels = _value(parameters, "POINT", "LABELS")
    if not labels:
        raise ValueError("Capture declares no point labels")
    channels, channel_units = _channels(parameters, analogs)
    height = _first(parameters, "PROCESSING", "HEIGHT")
    return JointCenterCapture(
        rate_hz=rate,
        labels=tuple(str(x) for x in labels),
        points_m=xyz * to_m,
        events_s=_events(parameters),
        cameras=_cameras(parameters, to_m),
        channels=channels,
        channel_units=channel_units,
        channel_rate_hz=_first(parameters, "ANALOG", "RATE") if channels else None,
        body_mass_kg=_first(parameters, "PROCESSING", "BODYMASS"),
        height_m=None if height is None else height * to_m,
        provenance=_provenance(parameters),
    )


def load_joint_center_c3d(path: str | Path) -> JointCenterCapture:
    """Read an estimated-joint-centre C3D file with ``ezc3d``."""
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"No capture file at {source}")
    document = import_ezc3d().c3d(str(source))
    data = document["data"]
    return capture_from_c3d_fields(
        document["parameters"], data["points"], data["analogs"]
    )
