"""Versioned ``isp_scene.v1`` schema and strict JSON serializer."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.shared.python.data_io.io_utils import ensure_directory

SCHEMA_VERSION = "isp_scene.v1"
COORDINATE_FRAME = "world_z_up"
_BASIS_TOL = 1e-4
_DEFAULT_UNITS = {
    "length": "m",
    "time": "s",
    "force": "N",
    "angle": "deg",
    "angular_velocity": "rad/s",
}
_FORCE_KEYS = ("f_shaft_n", "f_tangent_n", "f_normal_n", "elevation_deg")
_FRAME_VEC3_KEYS = ("hub_m", "head_m", "shaft_s", "tangent_t", "normal_n")
_FSP_VEC3_KEYS = ("origin_m", "normal_n", "in_plane_x", "in_plane_y")

Vec3 = tuple[float, float, float]


def _plain_json(value: Any) -> Any:
    """Recursively convert tuples inside dataclasses/dicts into JSON-native lists."""
    if isinstance(value, tuple | list):
        return [_plain_json(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain_json(v) for k, v in value.items()}
    return value


def _as_float(value: Any, name: str, require_finite: bool = True) -> float:
    """Validate and convert a scalar numeric value to float."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a numeric value")
    num = float(value)
    if require_finite and not math.isfinite(num):
        raise ValueError(f"{name} must be finite")
    return num


def _as_vec3(values: Any, name: str, require_finite: bool = True) -> Vec3:
    """Validate and convert a 3-element sequence into a float 3-tuple."""
    bad_seq = isinstance(values, str | bytes) or not isinstance(values, Sequence)
    if bad_seq or len(values) != 3:
        raise ValueError(f"{name} must be a length-3 sequence")
    x, y, z = (_as_float(v, name, require_finite) for v in values)
    return (x, y, z)


def _dot3(a: Vec3, b: Vec3) -> float:
    """Return the Euclidean dot product of two 3-vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _validate_basis(vecs: tuple[Vec3, Vec3, Vec3], names: tuple[str, str, str]) -> None:
    """Validate that three 3-vectors form a unit-length orthogonal basis."""
    for name, vec in zip(names, vecs, strict=True):
        norm = math.sqrt(_dot3(vec, vec))
        if not math.isfinite(norm) or abs(norm - 1.0) > _BASIS_TOL:
            raise ValueError(f"{name} must be unit length (norm={norm})")
    for i, j in ((0, 1), (0, 2), (1, 2)):
        dot = _dot3(vecs[i], vecs[j])
        if not math.isfinite(dot) or abs(dot) > _BASIS_TOL:
            raise ValueError(
                f"{names[i]} and {names[j]} must be orthogonal (dot={dot})"
            )


@dataclass(frozen=True)
class MacKenzieForceV1:
    """MacKenzie shaft-plane force decomposition at one frame."""

    f_shaft_n: float
    f_tangent_n: float
    f_normal_n: float
    elevation_deg: float

    def __post_init__(self) -> None:
        """Validate all MacKenzie force components are finite numbers."""
        for key in _FORCE_KEYS:
            _as_float(getattr(self, key), key)

    def to_dict(self) -> dict[str, float]:
        """Serialize force decomposition to a JSON-compatible dictionary."""
        return {key: float(getattr(self, key)) for key in _FORCE_KEYS}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MacKenzieForceV1:
        """Construct a validated MacKenzieForceV1 from a mapping."""
        return cls(**{key: _as_float(data[key], key) for key in _FORCE_KEYS})


@dataclass(frozen=True)
class IspSceneFrameV1:
    """Single instantaneous swing plane sample in world_z_up coordinates."""

    t_s: float
    hub_m: Vec3
    head_m: Vec3
    shaft_s: Vec3
    tangent_t: Vec3
    normal_n: Vec3
    valid: bool
    degeneracy_flags: tuple[str, ...] = ()
    mackenzie_force: MacKenzieForceV1 | None = None
    omega_plane_rad_s: Vec3 | None = None
    inclination_rate_deg_s: float | None = None

    def __post_init__(self) -> None:
        """Validate frame geometry, finiteness, and basis orthonormality."""
        if not isinstance(self.valid, bool):
            raise ValueError("valid must be a boolean")
        _as_float(self.t_s, "t_s")
        for key in _FRAME_VEC3_KEYS:
            _as_vec3(getattr(self, key), key, require_finite=self.valid)
        if self.omega_plane_rad_s is not None:
            _as_vec3(self.omega_plane_rad_s, "omega_plane_rad_s", self.valid)
        if self.inclination_rate_deg_s is not None:
            _as_float(self.inclination_rate_deg_s, "inclination_rate_deg_s", self.valid)
        if self.valid:
            basis = (self.shaft_s, self.tangent_t, self.normal_n)
            _validate_basis(basis, ("shaft_s", "tangent_t", "normal_n"))

    def to_dict(self) -> dict[str, Any]:
        """Serialize frame to a JSON-compatible dictionary."""
        return dict(_plain_json(asdict(self)))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IspSceneFrameV1:
        """Construct a validated IspSceneFrameV1 from a mapping."""
        valid = data["valid"]
        if not isinstance(valid, bool):
            raise ValueError("valid must be a boolean")
        rf, ro, ri = (
            data.get("mackenzie_force"),
            data.get("omega_plane_rad_s"),
            data.get("inclination_rate_deg_s"),
        )
        vecs = {k: _as_vec3(data[k], k, valid) for k in _FRAME_VEC3_KEYS}
        flags = tuple(str(f) for f in data.get("degeneracy_flags", ()))
        return cls(
            t_s=_as_float(data["t_s"], "t_s"),
            valid=valid,
            degeneracy_flags=flags,
            mackenzie_force=MacKenzieForceV1.from_dict(rf) if rf is not None else None,
            omega_plane_rad_s=_as_vec3(ro, "omega", valid) if ro is not None else None,
            inclination_rate_deg_s=(
                _as_float(ri, "inc", valid) if ri is not None else None
            ),
            **vecs,
        )


@dataclass(frozen=True)
class FspOverlayV1:
    """Functional Swing Plane overlay summary for an ISP scene."""

    origin_m: Vec3
    normal_n: Vec3
    in_plane_x: Vec3
    in_plane_y: Vec3
    rmse_m: float

    def __post_init__(self) -> None:
        """Validate FSP vectors, orthonormal basis, and non-negative RMSE."""
        for key in _FSP_VEC3_KEYS:
            _as_vec3(getattr(self, key), key)
        if _as_float(self.rmse_m, "rmse_m") < 0.0:
            raise ValueError("rmse_m must be non-negative")
        _validate_basis(
            (self.in_plane_x, self.in_plane_y, self.normal_n),
            ("in_plane_x", "in_plane_y", "normal_n"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize FSP overlay to a JSON-compatible dictionary."""
        return dict(_plain_json(asdict(self)))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FspOverlayV1:
        """Construct a validated FspOverlayV1 from a mapping."""
        vecs = {key: _as_vec3(data[key], key) for key in _FSP_VEC3_KEYS}
        return cls(rmse_m=_as_float(data["rmse_m"], "rmse_m"), **vecs)


@dataclass(frozen=True)
class IspSceneV1:
    """Versioned ``isp_scene.v1`` container with strict validation."""

    schema_version: str = SCHEMA_VERSION
    coordinate_frame: str = COORDINATE_FRAME
    units: dict[str, str] = field(default_factory=lambda: dict(_DEFAULT_UNITS))
    frames: tuple[IspSceneFrameV1, ...] = ()
    fsp: FspOverlayV1 | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate schema version, coordinate frame, and monotonic timestamps."""
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version: {self.schema_version!r}")
        if self.coordinate_frame != COORDINATE_FRAME:
            raise ValueError(f"Unsupported coordinate_frame: {self.coordinate_frame!r}")
        for idx in range(1, len(self.frames)):
            if self.frames[idx].t_s <= self.frames[idx - 1].t_s:
                raise ValueError(
                    f"Frame timestamps t_s must be strictly monotonic (idx={idx})"
                )

    def to_dict(self) -> dict[str, Any]:
        """Serialize scene to a JSON-compatible dictionary."""
        return dict(_plain_json(asdict(self)))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IspSceneV1:
        """Construct and validate an IspSceneV1 from a mapping."""
        raw_fsp = data.get("fsp")
        raw_units = data.get("units", _DEFAULT_UNITS)
        return cls(
            schema_version=str(data.get("schema_version", "")),
            coordinate_frame=str(data.get("coordinate_frame", "")),
            units={str(k): str(v) for k, v in raw_units.items()},
            frames=tuple(
                IspSceneFrameV1.from_dict(item) for item in data.get("frames", ())
            ),
            fsp=FspOverlayV1.from_dict(raw_fsp) if raw_fsp is not None else None,
            metadata=dict(data.get("metadata", {})),
        )

    def to_json(self, indent: int | None = None) -> str:
        """Serialize scene to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    def write_json(self, path: Path | str, indent: int | None = 2) -> Path:
        """Write scene JSON to disk, creating parent directories if needed."""
        output_path = Path(path)
        ensure_directory(output_path.parent)
        output_path.write_text(self.to_json(indent=indent), encoding="utf-8")
        return output_path
