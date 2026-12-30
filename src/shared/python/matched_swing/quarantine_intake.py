"""Quarantined client intake for C3D uploads (WP3 #18023; converter #17893).

Stage 1 validates and atomically stages raw bytes in an isolated quarantine
directory; Stage 2 runs the converter once per content-addressed intake key.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, NoReturn, Protocol

import numpy as np

from src.shared.python.motion_pipeline.coordinate_frame import (
    CANONICAL_ZUP_FRAME,
    CoordinateFrameSpec,
    resolve_coordinate_frame,
    verify_proper_rotation,
)

logger = logging.getLogger(__name__)
MAX_C3D_BYTES: Final = 32 * 1024 * 1024
MAX_DEPTH: Final = 16
CANONICAL_MARKER_HZ: Final = 96.0
INSOLE_NATIVE_HZ: Final = 10.0
_MAX_COORD_M: Final = 1e4
_UNIT_SCALE: Final = {"m": 1.0, "mm": 1e-3}
_DRIVE_RE: Final = re.compile(r"^[A-Za-z]:")


class QuarantineIntakeError(ValueError):
    """Typed fail-closed intake error carrying a stable ``code``."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def _fail(code: str, message: str) -> NoReturn:
    raise QuarantineIntakeError(message, code=code)


def _scalar_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        _fail("TYPE_BOOL", f"{name} must be a number, got bool")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        _fail("NON_FINITE", f"{name} must be real, got {type(value).__name__}")
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        _fail("NON_FINITE", f"{name} not representable as float64")
    if not np.isfinite(out):
        _fail("NON_FINITE", f"{name} must be finite, got {out!r}")
    return out


def _float_array(value: object, name: str) -> np.ndarray:
    if isinstance(value, np.ndarray) and value.dtype.kind == "b":
        _fail("TYPE_BOOL", f"{name} must not be bool dtype")
    if not isinstance(value, np.ndarray):
        _fail("NON_FINITE", f"{name} must be ndim array, got {type(value).__name__}")
    try:
        return np.asarray(value, dtype=np.float64)
    except (OverflowError, TypeError, ValueError):
        _fail("NON_FINITE", f"{name} not representable as float64")


def _finite(arr: np.ndarray, name: str) -> None:
    if not np.all(np.isfinite(arr)):
        _fail("NON_FINITE", f"{name} must contain only finite values")


def _timestamps(value: object, name: str) -> np.ndarray:
    ts = _float_array(value, name)
    _finite(ts, name)
    if ts.ndim != 1 or ts.size < 2 or not np.all(np.diff(ts) > 0.0):
        _fail("NON_MONOTONIC_TIME", f"{name} must be strictly increasing, >=2")
    return ts


def _metadata(value: object) -> None:
    if value is None:
        return
    seen: set[int] = set()
    stack: list[tuple[object, int]] = [(value, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > MAX_DEPTH:
            _fail("DEPTH_OR_CYCLE", f"metadata exceeds MAX_DEPTH={MAX_DEPTH}")
        if isinstance(node, Mapping):
            children = tuple(node.values())
        elif isinstance(node, (list, tuple, set, frozenset)):
            children = tuple(node)
        else:
            continue
        if id(node) in seen:
            _fail("DEPTH_OR_CYCLE", "metadata contains a cycle")
        seen.add(id(node))
        stack.extend((c, depth + 1) for c in children)


def _safe_name(value: object, name: str) -> str:
    bad = (
        not isinstance(value, str)
        or not value.strip()
        or any(ord(c) < 32 or ord(c) == 127 for c in value)
        or "/" in value
        or "\\" in value
        or ".." in value
        or _DRIVE_RE.match(value)
        or Path(value).is_absolute()
    )
    if bad:
        _fail("ZIP_SLIP", f"{name} is not a safe plain filename: {value!r}")
    return value  # type: ignore[return-value]


@dataclass(frozen=True, slots=True)
class IntakeScope:
    tenant_id: str
    quarantine_root: Path
    converter_version: str


@dataclass(frozen=True, slots=True)
class InsoleSidecar:
    timestamps_s: np.ndarray
    cop_norm: np.ndarray
    sample_rate_hz: float = INSOLE_NATIVE_HZ


@dataclass(frozen=True, slots=True)
class RawIntakePayload:
    filename: str
    raw_bytes: bytes
    declared_unit: str
    frame_spec: CoordinateFrameSpec
    marker_hz: float
    marker_timestamps_s: np.ndarray
    markers_xyz: np.ndarray
    channel_names: tuple[str, ...]
    insole: InsoleSidecar | None = None
    metadata: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True)
class QuarantineReceipt:
    intake_key: tuple[str, str, str]
    raw_sha256: str
    quarantined_path: Path
    unit_scale_to_m: float
    canonical_frame: CoordinateFrameSpec
    marker_count: int
    frame_count: int


@dataclass(frozen=True, slots=True)
class CanonicalIntakeRecord:
    intake_key: tuple[str, str, str]
    raw_sha256: str
    canonical_sha256: str
    marker_hz: float
    markers_zup_m: np.ndarray
    marker_timestamps_s: np.ndarray
    insole_hz: float | None
    insole_timestamps_s: np.ndarray | None
    frame_spec: CoordinateFrameSpec


class ConverterProtocol(Protocol):
    """Structural contract for the #17893 C3D converter callback."""

    def convert(
        self, receipt: QuarantineReceipt, payload: RawIntakePayload
    ) -> CanonicalIntakeRecord:
        """Convert a staged payload into a canonical Z-up record in metres."""


def _quarantine_path(scope: IntakeScope, safe_name: str) -> Path:
    tenant = _safe_name(scope.tenant_id, "tenant_id")
    if not isinstance(scope.quarantine_root, Path):
        _fail("ZIP_SLIP", "quarantine_root must be a Path")
    parent = scope.quarantine_root / tenant
    if parent.is_symlink() or (parent / safe_name).is_symlink():
        _fail("ZIP_SLIP", "symlink inside quarantine root is rejected")
    resolved = (parent / safe_name).resolve()
    if not resolved.is_relative_to(scope.quarantine_root.resolve()):
        _fail("ZIP_SLIP", f"resolved path escapes quarantine root: {resolved}")
    return resolved


def _insole(insole: object) -> None:
    if not isinstance(insole, InsoleSidecar):
        _fail("NON_FINITE", "insole must be InsoleSidecar or None")
    if _scalar_float(insole.sample_rate_hz, "insole.sample_rate_hz") <= 0:
        _fail("NON_FINITE", "insole.sample_rate_hz must be > 0")
    ts = _timestamps(insole.timestamps_s, "insole.timestamps_s")
    cop = _float_array(insole.cop_norm, "insole.cop_norm")
    _finite(cop, "insole.cop_norm")
    if cop.ndim != 2 or cop.shape[0] != ts.size or cop.shape[1] < 1:
        _fail("NON_FINITE", "insole.cop_norm must be (len(timestamps), C>=1)")


def validate_in_quarantine(
    payload: RawIntakePayload, scope: IntakeScope
) -> QuarantineReceipt:
    """Stage 1: fail-closed validation plus atomic staging of raw C3D bytes."""
    if not isinstance(payload, RawIntakePayload) or not isinstance(scope, IntakeScope):
        _fail("TYPE_BOOL", "payload/scope must be typed intake dataclasses")
    if not isinstance(payload.raw_bytes, (bytes, bytearray)):
        _fail("BAD_MAGIC", "raw_bytes must be bytes")
    raw = bytes(payload.raw_bytes)
    if not 0 < len(raw) <= MAX_C3D_BYTES:
        _fail("SIZE_LIMIT", f"raw_bytes length {len(raw)} outside (0,{MAX_C3D_BYTES}]")
    if len(raw) < 512 or raw[1] != 0x50:
        _fail("BAD_MAGIC", "C3D header magic failed (byte 1 must be 0x50)")
    path = _quarantine_path(scope, _safe_name(payload.filename, "filename"))
    if (
        not isinstance(payload.declared_unit, str)
        or payload.declared_unit not in _UNIT_SCALE
    ):
        _fail("BAD_UNIT", f"declared_unit must be in {sorted(_UNIT_SCALE)}")
    scale = _UNIT_SCALE[payload.declared_unit]
    if _scalar_float(payload.marker_hz, "marker_hz") <= 0:
        _fail("NON_FINITE", "marker_hz must be > 0")
    if not isinstance(payload.frame_spec, CoordinateFrameSpec):
        _fail("BAD_FRAME", "frame_spec must be a CoordinateFrameSpec")
    try:
        frame = resolve_coordinate_frame(
            user_up_axis=payload.frame_spec.up_axis,
            user_target_axis=payload.frame_spec.target_axis,
            user_confirmed=True,
        )
        verify_proper_rotation(frame.to_canonical_zup_matrix(), atol=1e-9)
    except (TypeError, ValueError) as exc:
        _fail("BAD_FRAME", f"frame_spec not proper right-handed SO(3): {exc}")
    ch = payload.channel_names
    if (
        not isinstance(ch, tuple)
        or not ch
        or any(not isinstance(c, str) or not c.strip() for c in ch)
        or len(set(ch)) != len(ch)
    ):
        _fail("BAD_CHANNELS", "channel_names must be non-empty unique strings")
    markers = _float_array(payload.markers_xyz, "markers_xyz")
    _finite(markers, "markers_xyz")
    if markers.ndim != 3 or markers.shape[2] != 3 or markers.shape[0] < 2:
        _fail("NON_FINITE", f"markers_xyz must be (T>=2,M,3), got {markers.shape}")
    if markers.shape[1] != len(ch):
        _fail("BAD_CHANNELS", "markers_xyz channels must match channel_names")
    if float(np.max(np.abs(markers))) * scale > _MAX_COORD_M:
        _fail("NON_FINITE", f"markers_xyz exceeds {_MAX_COORD_M} m scaled")
    ts = _timestamps(payload.marker_timestamps_s, "marker_timestamps_s")
    if ts.size != markers.shape[0]:
        _fail("NON_MONOTONIC_TIME", "timestamps must match marker frame count")
    if payload.insole is not None:
        _insole(payload.insole)
    _metadata(payload.metadata)
    sha = hashlib.sha256(raw).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.is_symlink():
        _fail("ZIP_SLIP", "symlink inside quarantine root is rejected")
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".intake-")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(raw)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    logger.info("quarantined intake staged: %s", path)
    return QuarantineReceipt(
        (scope.tenant_id, sha, scope.converter_version),
        sha,
        path,
        scale,
        CANONICAL_ZUP_FRAME,
        int(markers.shape[1]),
        int(markers.shape[0]),
    )


def _readonly(arr: np.ndarray) -> np.ndarray:
    out = np.array(arr, dtype=np.float64, copy=True)
    out.flags.writeable = False
    return out


def run_quarantined_intake(
    payload: RawIntakePayload,
    scope: IntakeScope,
    converter: ConverterProtocol,
    store: MutableMapping[tuple[str, str, str], CanonicalIntakeRecord],
) -> CanonicalIntakeRecord:
    """Stage 2: validate first; convert once per content-addressed key."""
    receipt = validate_in_quarantine(payload, scope)
    if receipt.intake_key in store:
        return store[receipt.intake_key]
    record = converter.convert(receipt, payload)
    if not isinstance(record, CanonicalIntakeRecord):
        _fail("BAD_CONVERTER_OUTPUT", "converter must return CanonicalIntakeRecord")
    if (
        record.intake_key != receipt.intake_key
        or record.raw_sha256 != receipt.raw_sha256
    ):
        _fail("BAD_CONVERTER_OUTPUT", "record key/sha256 must match receipt")
    if record.frame_spec != CANONICAL_ZUP_FRAME:
        _fail("BAD_FRAME", "record frame_spec must be CANONICAL_ZUP_FRAME")
    _scalar_float(record.marker_hz, "record.marker_hz")
    markers = _float_array(record.markers_zup_m, "record.markers_zup_m")
    _finite(markers, "record.markers_zup_m")
    ts = _timestamps(record.marker_timestamps_s, "record.marker_timestamps_s")
    if markers.ndim != 3 or markers.shape[0] != ts.size:
        _fail("BAD_CONVERTER_OUTPUT", "record markers/timestamp shapes disagree")
    sealed = replace(
        record,
        markers_zup_m=_readonly(markers),
        marker_timestamps_s=_readonly(ts),
        insole_timestamps_s=(
            _readonly(record.insole_timestamps_s)
            if record.insole_timestamps_s is not None
            else None
        ),
    )
    store[receipt.intake_key] = sealed
    return sealed


def _close(actual: float, expected: float, rel: float) -> bool:
    return abs(actual - expected) <= rel * max(abs(expected), 1e-12)


def verify_roundtrip_invariants(
    record: CanonicalIntakeRecord,
    expected_markers_m: np.ndarray,
    expected_timestamps_s: np.ndarray,
) -> None:
    """Recompute 96 Hz C3D / 10 Hz insole round-trip invariants from record."""
    if not isinstance(record, CanonicalIntakeRecord):
        _fail("ROUNDTRIP_MISMATCH", "record must be CanonicalIntakeRecord")
    if record.frame_spec != CANONICAL_ZUP_FRAME:
        _fail("BAD_FRAME", "record frame_spec must be CANONICAL_ZUP_FRAME")
    if not _close(
        _scalar_float(record.marker_hz, "record.marker_hz"), CANONICAL_MARKER_HZ, 1e-3
    ):
        _fail("ROUNDTRIP_MISMATCH", f"marker_hz must be ~{CANONICAL_MARKER_HZ}")
    markers = _float_array(record.markers_zup_m, "record.markers_zup_m")
    expected = _float_array(expected_markers_m, "expected_markers_m")
    _finite(markers, "record.markers_zup_m")
    _finite(expected, "expected_markers_m")
    if markers.shape != expected.shape:
        _fail(
            "ROUNDTRIP_MISMATCH", f"shape {markers.shape} != expected {expected.shape}"
        )
    err = float(np.max(np.abs(markers - expected))) if markers.size else 0.0
    if err > 1e-6:
        _fail("ROUNDTRIP_MISMATCH", f"round-trip marker error {err:g} m exceeds 1e-6 m")
    ts = _timestamps(record.marker_timestamps_s, "record.marker_timestamps_s")
    exp_ts = _float_array(expected_timestamps_s, "expected_timestamps_s")
    _finite(exp_ts, "expected_timestamps_s")
    if ts.shape != exp_ts.shape or not np.allclose(ts, exp_ts, rtol=1e-9, atol=1e-12):
        _fail("ROUNDTRIP_MISMATCH", "record timestamps != expected timestamps")
    if not _close(float(np.median(np.diff(ts))), 1.0 / CANONICAL_MARKER_HZ, 1e-3):
        _fail("ROUNDTRIP_MISMATCH", "median marker dt not within 1e-3 of 1/96 s")
    if record.insole_timestamps_s is not None:
        if record.insole_hz is None:
            _fail("ROUNDTRIP_MISMATCH", "insole_hz required with insole timestamps")
        ihz = _scalar_float(record.insole_hz, "record.insole_hz")
        if not _close(ihz, INSOLE_NATIVE_HZ, 5e-3):
            _fail("ROUNDTRIP_MISMATCH", f"insole_hz must be ~{INSOLE_NATIVE_HZ}")
        its = _timestamps(record.insole_timestamps_s, "record.insole_timestamps_s")
        if not _close(float(np.median(np.diff(its))), 0.1, 5e-3):
            _fail("ROUNDTRIP_MISMATCH", "median insole dt not within 5e-3 of 0.1 s")
