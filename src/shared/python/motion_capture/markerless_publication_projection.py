"""Sanitized WP-3 markerless mocap publication projection contract (Refs #16390).

Builds and validates immutable ``markerless_mocap_publication_projection_v1``
payloads for AffineDrift under ADR-0001 and ADR-0041. All contract checks run
unconditionally so ``python -O`` preserves fail-closed parity with standard
execution (``src.shared.python.contracts.require`` defaults to OFF when
``__debug__`` is False).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Final, Literal, cast

import numpy as np

from src.shared.python.contracts import ContractViolationError

SCHEMA_ID: Final[str] = "markerless_mocap_publication_projection_v1"
CANONICAL_FRAME_ID: Final[str] = "z_up_rh"
CANONICAL_UNITS: Final[str] = "SI"
WP3_TIER_ID: Final[str] = "wp3_multiview_calibrated"
MIN_CAMERA_COUNT: Final[int] = 4
MAX_CAMERA_COUNT: Final[int] = 8
MIN_WP3_FPS_HZ: Final[float] = 164.0
EMPTY_SHA256: Final[str] = (
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)
ALLOWED_BADGES: Final[frozenset[str]] = frozenset({"observed", "derived"})
BANNED_PROVENANCE_TOKENS: Final[tuple[str, ...]] = (
    "smpl",
    "smplx",
    "smplh",
    "amass",
    "h36m",
    "human3.6m",
    "gvhmr",
    "wham",
)
FORBIDDEN_KEYS: Final[frozenset[str]] = frozenset(
    {
        "video_frames",
        "raw_video",
        "image_path",
        "px",
        "uv",
        "subject_name",
        "email",
        "dob",
        "ip_address",
        "gps",
        "api_key",
        "token",
        "secret",
        "password",
        "epoch_s",
        "iso8601",
    }
)
FORBIDDEN_PATH_SUBSTRINGS: Final[tuple[str, ...]] = (
    "/users/",
    "/home/",
    "c:\\",
    "file://",
)

_ANON_ID_RE: Final[re.Pattern[str]] = re.compile(r"^anon_[0-9a-f]{64}$")
_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")

BadgeLiteral = Literal["observed", "derived"]


class PublicationContractError(ContractViolationError, ValueError):
    """Base exception for publication projection contract violations."""

    def __init__(
        self,
        message: str,
        value: object = None,
        *,
        condition_type: str = "publication-contract",
    ) -> None:
        super().__init__(condition_type, message, value)


class PublicationTierGateError(PublicationContractError):
    """Raised when WP-3 tier, calibration, camera, FPS, or badge gates fail."""


class PublicationProvenanceError(PublicationContractError):
    """Raised when banned non-commercial mesh or dataset tokens appear."""


class PublicationSanitizationError(PublicationContractError):
    """Raised when PII, raw media, local paths, or credentials appear."""


class PublicationTrajectoryError(PublicationContractError):
    """Raised when frame, units, timebase, or trajectory shape invariants fail."""


@dataclass(frozen=True, slots=True)
class ProjectionChannelV1:
    """Immutable sanitized trajectory channel for publication."""

    name: str
    provenance_badge: BadgeLiteral
    unit: str
    values: tuple[tuple[float, ...], ...]


@dataclass(frozen=True, slots=True)
class MarkerlessPublicationProjectionV1:
    """Immutable, digest-sealed WP-3 publication projection payload."""

    schema_id: str
    tier: str
    canonical_frame_id: str
    units: str
    subject_anon_id: str
    camera_count: int
    fps_hz: float
    source_model_id: str
    backend_id: str
    timestamps_s: tuple[float, ...]
    channels: tuple[ProjectionChannelV1, ...]
    projection_sha256: str

    def to_canonical_json(self) -> str:
        """Serialize the full sealed projection to deterministic RFC-8259 JSON."""
        payload = _payload_without_digest(self)
        payload["projection_sha256"] = self.projection_sha256
        return _encode_canonical_json(payload)


@dataclass(frozen=True, slots=True)
class PublicationProjectionRequest:
    """Input bundle for building a sanitized WP-3 publication projection."""

    tier: str
    calibration_verified: bool
    camera_count: int
    fps_hz: float
    subject_raw_id: str
    salt: str
    source_model_id: str
    backend_id: str
    timestamps_s: Sequence[float] | np.ndarray
    channels: Sequence[Mapping[str, object]]
    canonical_frame_id: str = CANONICAL_FRAME_ID
    units: str = CANONICAL_UNITS
    metadata: Mapping[str, object] | None = None


def _require_always(
    condition: bool,
    message: str,
    exc_type: type[PublicationContractError],
    value: object = None,
) -> None:
    if not condition:
        raise exc_type(message, value=value, condition_type="pre-condition")


def _ensure_always(
    condition: bool,
    message: str,
    exc_type: type[PublicationContractError],
    value: object = None,
) -> None:
    if not condition:
        raise exc_type(message, value=value, condition_type="post-condition")


def _normalize_float(val: float) -> float:
    return 0.0 if val == 0.0 else float(val)


def _is_negative_zero(val: float) -> bool:
    return val == 0.0 and math.copysign(1.0, val) < 0.0


def _strict_sealed_float(value: object, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{label} must be a non-boolean real number")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite")
    if _is_negative_zero(out):
        raise ValueError(f"{label} must not contain -0.0")
    return out


def _require_not_bool(
    value: object,
    label: str,
    exc_type: type[PublicationContractError],
) -> None:
    _require_always(
        not isinstance(value, (bool, np.bool_)),
        f"{label} must not be boolean",
        exc_type,
        value,
    )


def _validate_strict_int(
    value: object,
    label: str,
    exc_type: type[PublicationContractError],
) -> int:
    _require_not_bool(value, label, exc_type)
    _require_always(
        isinstance(value, (int, np.integer)),
        f"{label} must be an integer",
        exc_type,
        value,
    )
    return int(cast(int | np.integer, value))


def _validate_scalar_real(
    value: object,
    label: str,
    exc_type: type[PublicationContractError],
) -> float:
    _require_not_bool(value, label, exc_type)
    _require_always(
        isinstance(value, (int, float, np.integer, np.floating)),
        f"{label} must be a real number",
        exc_type,
        value,
    )
    try:
        out = float(cast(int | float | np.integer | np.floating, value))
    except OverflowError as exc:
        raise exc_type(
            f"{label} overflows float64",
            value=value,
            condition_type="pre-condition",
        ) from exc
    _require_always(math.isfinite(out), f"{label} must be finite", exc_type, value)
    return _normalize_float(out)


def _validate_nonempty_str(
    value: object,
    label: str,
    exc_type: type[PublicationContractError],
) -> str:
    _require_always(
        isinstance(value, str) and value.strip() != "",
        f"{label} must be a non-empty string",
        exc_type,
        value,
    )
    return cast(str, value)


def _scan_forbidden_paths(text: str, label: str) -> None:
    lowered = text.lower()
    for substr in FORBIDDEN_PATH_SUBSTRINGS:
        _require_always(
            substr not in lowered,
            f"{label} contains forbidden local path/URI substring '{substr}'",
            PublicationSanitizationError,
            text,
        )


def _scan_banned_tokens(text: str, label: str) -> None:
    lowered = text.lower()
    for token in BANNED_PROVENANCE_TOKENS:
        _require_always(
            token not in lowered,
            f"{label} contains banned provenance token '{token}'",
            PublicationProvenanceError,
            text,
        )


def _scan_value_recursive(value: object, path: str) -> None:
    if isinstance(value, Mapping):
        for raw_key, item in value.items():
            key_str = str(raw_key)
            _require_always(
                key_str.lower() not in FORBIDDEN_KEYS,
                f"forbidden key '{key_str}' at {path}",
                PublicationSanitizationError,
                key_str,
            )
            _scan_forbidden_paths(key_str, f"{path}.{key_str}")
            _scan_banned_tokens(key_str, f"{path}.{key_str}")
            _scan_value_recursive(item, f"{path}.{key_str}")
        return
    if isinstance(value, str):
        _scan_forbidden_paths(value, path)
        _scan_banned_tokens(value, path)
        return
    if isinstance(value, (bytes, bytearray, memoryview)):
        raise PublicationSanitizationError(
            f"raw byte payload forbidden at {path}",
            condition_type="pre-condition",
        )
    if isinstance(value, np.ndarray):
        for idx, item in enumerate(value.flat):
            _scan_value_recursive(item, f"{path}[{idx}]")
        return
    if isinstance(value, (Sequence, AbstractSet)):
        for idx, item in enumerate(value):
            _scan_value_recursive(item, f"{path}[{idx}]")


def _contains_bool_element(obj: object) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            return True
        if obj.dtype == np.object_:
            return any(_contains_bool_element(x) for x in obj.flat)
        return False
    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        return any(_contains_bool_element(x) for x in obj)
    return False


def _coerce_real_array(
    raw: object,
    label: str,
    exc_type: type[PublicationContractError],
) -> np.ndarray:
    _require_always(
        not isinstance(raw, (str, bytes, bytearray)),
        f"{label} must be a numeric sequence or ndarray",
        exc_type,
        type(raw).__name__,
    )
    _require_always(
        not _contains_bool_element(raw),
        f"{label} must not contain boolean values",
        exc_type,
    )
    try:
        arr = np.asarray(raw)
    except (TypeError, ValueError) as exc:
        raise exc_type(
            f"{label} must be a rectangular numeric array: {exc}",
            condition_type="pre-condition",
        ) from exc
    _require_always(
        arr.dtype != np.object_
        and np.issubdtype(arr.dtype, np.number)
        and not np.issubdtype(arr.dtype, np.complexfloating),
        f"{label} must have a real numeric dtype",
        exc_type,
        str(arr.dtype),
    )
    try:
        out = np.array(arr, dtype=np.float64, copy=True)
    except (OverflowError, TypeError, ValueError) as exc:
        raise exc_type(
            f"{label} could not be converted to float64: {exc}",
            condition_type="pre-condition",
        ) from exc
    _require_always(
        bool(np.all(np.isfinite(out))),
        f"{label} must contain only finite values",
        exc_type,
    )
    return out


def _validate_timestamps(raw: Sequence[float] | np.ndarray) -> tuple[float, ...]:
    arr = _coerce_real_array(raw, "timestamps_s", PublicationTrajectoryError)
    _require_always(
        arr.ndim == 1 and arr.shape[0] >= 2,
        "timestamps_s must be 1D with length >= 2",
        PublicationTrajectoryError,
        arr.shape,
    )
    _require_always(
        bool(np.all(np.diff(arr) > 0.0)),
        "timestamps_s must be strictly increasing (dt > 0)",
        PublicationTrajectoryError,
    )
    rel = arr - arr[0]
    return tuple(_normalize_float(float(x)) for x in rel)


def _validate_channel(
    raw: Mapping[str, object],
    expected_len: int,
    idx: int,
) -> ProjectionChannelV1:
    _require_always(
        isinstance(raw, Mapping),
        f"channels[{idx}] must be a mapping",
        PublicationTrajectoryError,
    )
    for raw_key, item in raw.items():
        key_str = str(raw_key)
        _require_always(
            key_str.lower() not in FORBIDDEN_KEYS,
            f"forbidden key '{key_str}' in channels[{idx}]",
            PublicationSanitizationError,
            key_str,
        )
        _scan_forbidden_paths(key_str, f"channels[{idx}].{key_str}")
        _scan_banned_tokens(key_str, f"channels[{idx}].{key_str}")
        if key_str not in {"name", "provenance_badge", "unit", "values"}:
            _scan_value_recursive(item, f"channels[{idx}].{key_str}")
    name = _validate_nonempty_str(
        raw.get("name"), f"channels[{idx}].name", PublicationTrajectoryError
    )
    _scan_forbidden_paths(name, f"channels[{idx}].name")
    _scan_banned_tokens(name, f"channels[{idx}].name")

    badge = _validate_nonempty_str(
        raw.get("provenance_badge"),
        f"channels[{idx}].provenance_badge",
        PublicationTierGateError,
    )
    _require_always(
        badge in ALLOWED_BADGES,
        f"channels[{idx}].provenance_badge must be in {sorted(ALLOWED_BADGES)}",
        PublicationTierGateError,
        badge,
    )

    unit = _validate_nonempty_str(
        raw.get("unit"), f"channels[{idx}].unit", PublicationTrajectoryError
    )
    _scan_forbidden_paths(unit, f"channels[{idx}].unit")
    _scan_banned_tokens(unit, f"channels[{idx}].unit")

    arr = _coerce_real_array(
        raw.get("values"),
        f"channels[{idx}].values",
        PublicationTrajectoryError,
    )
    _require_always(
        arr.ndim == 2 and arr.shape[0] == expected_len and arr.shape[1] >= 1,
        f"channels[{idx}].values must be 2D ({expected_len}, D) with D >= 1",
        PublicationTrajectoryError,
        arr.shape,
    )
    rows = tuple(tuple(_normalize_float(float(v)) for v in row) for row in arr)
    return ProjectionChannelV1(
        name=name,
        provenance_badge=cast(BadgeLiteral, badge),
        unit=unit,
        values=rows,
    )


def _pseudonymize_subject(subject_raw_id: str, salt: str) -> str:
    raw = _validate_nonempty_str(
        subject_raw_id, "subject_raw_id", PublicationSanitizationError
    )
    salt_str = _validate_nonempty_str(salt, "salt", PublicationSanitizationError)
    digest = hashlib.sha256(f"{salt_str}:{raw}".encode()).hexdigest()
    return f"anon_{digest}"


def _serialize_sealed_channel(ch: object, idx: int) -> dict[str, object]:
    if not isinstance(ch, ProjectionChannelV1):
        raise TypeError(f"channels[{idx}] must be a ProjectionChannelV1")
    if not isinstance(ch.values, Sequence) or isinstance(
        ch.values, (str, bytes, bytearray)
    ):
        raise TypeError(f"channels[{idx}].values must be a 2D sequence")
    serialized_rows: list[list[float]] = []
    for row_idx, row in enumerate(ch.values):
        if not isinstance(row, Sequence) or isinstance(row, (str, bytes, bytearray)):
            raise TypeError(f"channels[{idx}].values[{row_idx}] must be a sequence")
        serialized_rows.append(
            [_strict_sealed_float(v, f"channels[{idx}].values") for v in row]
        )
    return {
        "name": ch.name,
        "provenance_badge": ch.provenance_badge,
        "unit": ch.unit,
        "values": serialized_rows,
    }


def _payload_without_digest(
    proj: MarkerlessPublicationProjectionV1,
) -> dict[str, object]:
    if isinstance(proj.camera_count, (bool, np.bool_)) or not isinstance(
        proj.camera_count, (int, np.integer)
    ):
        raise TypeError("camera_count must be a non-boolean integer")
    if not isinstance(proj.timestamps_s, Sequence) or isinstance(
        proj.timestamps_s, (str, bytes, bytearray)
    ):
        raise TypeError("timestamps_s must be a sequence")
    if not isinstance(proj.channels, Sequence) or isinstance(
        proj.channels, (str, bytes, bytearray)
    ):
        raise TypeError("channels must be a sequence")
    return {
        "schema_id": proj.schema_id,
        "tier": proj.tier,
        "canonical_frame_id": proj.canonical_frame_id,
        "units": proj.units,
        "subject_anon_id": proj.subject_anon_id,
        "camera_count": int(proj.camera_count),
        "fps_hz": _strict_sealed_float(proj.fps_hz, "fps_hz"),
        "source_model_id": proj.source_model_id,
        "backend_id": proj.backend_id,
        "timestamps_s": [
            _strict_sealed_float(t, "timestamps_s") for t in proj.timestamps_s
        ],
        "channels": [
            _serialize_sealed_channel(ch, idx) for idx, ch in enumerate(proj.channels)
        ],
    }


def _encode_canonical_json(payload: dict[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _compute_digest(payload: dict[str, object]) -> str:
    return hashlib.sha256(_encode_canonical_json(payload).encode("utf-8")).hexdigest()


def verify_publication_projection_digest(
    proj: MarkerlessPublicationProjectionV1,
) -> bool:
    """Verify the projection SHA-256 digest in constant time."""
    if not isinstance(proj, MarkerlessPublicationProjectionV1):
        return False
    if not isinstance(proj.projection_sha256, str):
        return False
    if _HEX64_RE.fullmatch(proj.projection_sha256) is None:
        return False
    if proj.projection_sha256 == EMPTY_SHA256:
        return False
    try:
        expected = _compute_digest(_payload_without_digest(proj))
    except (AttributeError, OverflowError, TypeError, ValueError):
        return False
    return hmac.compare_digest(expected, proj.projection_sha256)


def _validate_tier_gate(
    tier: str,
    calibration_verified: bool | None,
    camera_count: int,
    fps_hz: float,
) -> tuple[int, float]:
    _require_always(
        tier == WP3_TIER_ID,
        f"tier must equal '{WP3_TIER_ID}'",
        PublicationTierGateError,
        tier,
    )
    if calibration_verified is not None:
        _require_always(
            calibration_verified is True,
            "calibration_verified must be True for WP-3 publication",
            PublicationTierGateError,
            calibration_verified,
        )
    cam_count = _validate_strict_int(
        camera_count, "camera_count", PublicationTierGateError
    )
    _require_always(
        MIN_CAMERA_COUNT <= cam_count <= MAX_CAMERA_COUNT,
        f"camera_count must be in [{MIN_CAMERA_COUNT}, {MAX_CAMERA_COUNT}]",
        PublicationTierGateError,
        cam_count,
    )
    fps = _validate_scalar_real(fps_hz, "fps_hz", PublicationTierGateError)
    _require_always(
        fps >= MIN_WP3_FPS_HZ,
        f"fps_hz must be >= {MIN_WP3_FPS_HZ}",
        PublicationTierGateError,
        fps,
    )
    return cam_count, fps


def _validate_provenance_and_metadata(
    source_model_id: object,
    backend_id: object,
    metadata: Mapping[str, object] | None = None,
) -> tuple[str, str]:
    model_id = _validate_nonempty_str(
        source_model_id, "source_model_id", PublicationProvenanceError
    )
    backend = _validate_nonempty_str(
        backend_id, "backend_id", PublicationProvenanceError
    )
    _scan_forbidden_paths(model_id, "source_model_id")
    _scan_banned_tokens(model_id, "source_model_id")
    _scan_forbidden_paths(backend, "backend_id")
    _scan_banned_tokens(backend, "backend_id")
    if metadata is not None:
        _require_always(
            isinstance(metadata, Mapping),
            "metadata must be a mapping",
            PublicationSanitizationError,
        )
        _scan_value_recursive(metadata, "metadata")
    return model_id, backend


def _validate_sealed_timestamps(timestamps_s: object) -> int:
    _require_always(
        isinstance(timestamps_s, Sequence)
        and not isinstance(timestamps_s, (str, bytes, bytearray)),
        "timestamps_s must be a sequence",
        PublicationTrajectoryError,
    )
    arr = _coerce_real_array(timestamps_s, "timestamps_s", PublicationTrajectoryError)
    _require_always(
        arr.ndim == 1 and arr.shape[0] >= 2 and arr[0] == 0.0,
        "timestamps_s must be 1D with length >= 2 and start at 0.0",
        PublicationTrajectoryError,
        arr.shape,
    )
    _require_always(
        not any(_is_negative_zero(float(x)) for x in arr),
        "timestamps_s must not contain -0.0",
        PublicationTrajectoryError,
    )
    _require_always(
        bool(np.all(np.diff(arr) > 0.0)),
        "timestamps_s must be strictly increasing (dt > 0)",
        PublicationTrajectoryError,
    )
    return int(arr.shape[0])


def _validate_sealed_channels(channels: object, expected_len: int) -> None:
    _require_always(
        isinstance(channels, Sequence)
        and not isinstance(channels, (str, bytes, bytearray))
        and len(channels) >= 1,
        "channels must be non-empty",
        PublicationTrajectoryError,
    )
    for idx, ch in enumerate(cast(Sequence[object], channels)):
        _require_always(
            isinstance(ch, ProjectionChannelV1),
            f"channels[{idx}] must be a ProjectionChannelV1 instance",
            PublicationTrajectoryError,
            type(ch).__name__,
        )
        ch_typed = cast(ProjectionChannelV1, ch)
        _require_always(
            ch_typed.provenance_badge in ALLOWED_BADGES,
            f"channels[{idx}].provenance_badge invalid",
            PublicationTierGateError,
            ch_typed.provenance_badge,
        )
        name = _validate_nonempty_str(
            ch_typed.name, f"channels[{idx}].name", PublicationTrajectoryError
        )
        _scan_forbidden_paths(name, f"channels[{idx}].name")
        _scan_banned_tokens(name, f"channels[{idx}].name")
        unit = _validate_nonempty_str(
            ch_typed.unit, f"channels[{idx}].unit", PublicationTrajectoryError
        )
        _scan_forbidden_paths(unit, f"channels[{idx}].unit")
        _scan_banned_tokens(unit, f"channels[{idx}].unit")
        _require_always(
            isinstance(ch_typed.values, Sequence)
            and not isinstance(ch_typed.values, (str, bytes, bytearray)),
            f"channels[{idx}].values must be a 2D sequence",
            PublicationTrajectoryError,
        )
        arr = _coerce_real_array(
            ch_typed.values, f"channels[{idx}].values", PublicationTrajectoryError
        )
        _require_always(
            arr.ndim == 2 and arr.shape[0] == expected_len and arr.shape[1] >= 1,
            f"channels[{idx}].values must be 2D ({expected_len}, D) with D >= 1",
            PublicationTrajectoryError,
            arr.shape,
        )
        _require_always(
            not any(_is_negative_zero(float(v)) for v in arr.flat),
            f"channels[{idx}].values must not contain -0.0",
            PublicationTrajectoryError,
        )


def validate_publication_projection(proj: MarkerlessPublicationProjectionV1) -> None:
    """Validate all WP-3, ADR-0001, ADR-0041, trajectory, and digest invariants."""
    _require_always(
        isinstance(proj, MarkerlessPublicationProjectionV1),
        "projection must be a MarkerlessPublicationProjectionV1 instance",
        PublicationContractError,
        type(proj).__name__,
    )
    _require_always(
        proj.schema_id == SCHEMA_ID,
        f"schema_id must equal '{SCHEMA_ID}'",
        PublicationContractError,
        proj.schema_id,
    )
    _validate_tier_gate(proj.tier, None, proj.camera_count, proj.fps_hz)
    _require_always(
        proj.canonical_frame_id == CANONICAL_FRAME_ID,
        f"canonical_frame_id must equal '{CANONICAL_FRAME_ID}'",
        PublicationTrajectoryError,
        proj.canonical_frame_id,
    )
    _require_always(
        proj.units == CANONICAL_UNITS,
        f"units must equal '{CANONICAL_UNITS}'",
        PublicationTrajectoryError,
        proj.units,
    )
    anon_id = _validate_nonempty_str(
        proj.subject_anon_id, "subject_anon_id", PublicationSanitizationError
    )
    _require_always(
        _ANON_ID_RE.fullmatch(anon_id) is not None,
        "subject_anon_id must match ^anon_[0-9a-f]{64}$",
        PublicationSanitizationError,
        anon_id,
    )
    _validate_provenance_and_metadata(proj.source_model_id, proj.backend_id)
    expected_len = _validate_sealed_timestamps(proj.timestamps_s)
    _validate_sealed_channels(proj.channels, expected_len)
    try:
        canonical_json = proj.to_canonical_json()
    except (AttributeError, OverflowError, TypeError, ValueError) as exc:
        raise PublicationContractError(
            f"projection could not be serialized to canonical JSON: {exc}",
            condition_type="post-condition",
        ) from exc
    _ensure_always(
        "-0.0" not in canonical_json,
        "canonical JSON must not contain '-0.0'",
        PublicationContractError,
    )
    _ensure_always(
        verify_publication_projection_digest(proj),
        "projection_sha256 digest mismatch",
        PublicationContractError,
        proj.projection_sha256,
    )


def _seal_projection(
    draft: MarkerlessPublicationProjectionV1,
) -> MarkerlessPublicationProjectionV1:
    digest = _compute_digest(_payload_without_digest(draft))
    return MarkerlessPublicationProjectionV1(
        schema_id=draft.schema_id,
        tier=draft.tier,
        canonical_frame_id=draft.canonical_frame_id,
        units=draft.units,
        subject_anon_id=draft.subject_anon_id,
        camera_count=draft.camera_count,
        fps_hz=draft.fps_hz,
        source_model_id=draft.source_model_id,
        backend_id=draft.backend_id,
        timestamps_s=draft.timestamps_s,
        channels=draft.channels,
        projection_sha256=digest,
    )


def build_publication_projection(
    request: PublicationProjectionRequest,
) -> MarkerlessPublicationProjectionV1:
    """Build and seal a sanitized WP-3 markerless publication projection."""
    _require_always(
        isinstance(request, PublicationProjectionRequest),
        "request must be a PublicationProjectionRequest instance",
        PublicationContractError,
        type(request).__name__,
    )
    cam_count, fps = _validate_tier_gate(
        request.tier,
        request.calibration_verified,
        request.camera_count,
        request.fps_hz,
    )
    model_id, backend = _validate_provenance_and_metadata(
        request.source_model_id,
        request.backend_id,
        request.metadata,
    )
    _require_always(
        request.canonical_frame_id == CANONICAL_FRAME_ID,
        f"canonical_frame_id must equal '{CANONICAL_FRAME_ID}'",
        PublicationTrajectoryError,
        request.canonical_frame_id,
    )
    _require_always(
        request.units == CANONICAL_UNITS,
        f"units must equal '{CANONICAL_UNITS}'",
        PublicationTrajectoryError,
        request.units,
    )
    norm_ts = _validate_timestamps(request.timestamps_s)
    _require_always(
        isinstance(request.channels, Sequence)
        and not isinstance(request.channels, (str, bytes, bytearray))
        and len(request.channels) >= 1,
        "channels must be a non-empty sequence of mappings",
        PublicationTrajectoryError,
    )
    validated_channels = tuple(
        _validate_channel(ch, len(norm_ts), idx)
        for idx, ch in enumerate(request.channels)
    )
    draft = MarkerlessPublicationProjectionV1(
        schema_id=SCHEMA_ID,
        tier=request.tier,
        canonical_frame_id=request.canonical_frame_id,
        units=request.units,
        subject_anon_id=_pseudonymize_subject(request.subject_raw_id, request.salt),
        camera_count=cam_count,
        fps_hz=fps,
        source_model_id=model_id,
        backend_id=backend,
        timestamps_s=norm_ts,
        channels=validated_channels,
        projection_sha256="",
    )
    sealed = _seal_projection(draft)
    validate_publication_projection(sealed)
    return sealed
