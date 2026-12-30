"""Quarantined client intake for C3D uploads (WP3 #18023; converter #17893).

Stage 1 validates payload contracts plus real C3D binary contents before
atomically staging content-addressed raw bytes in an isolated quarantine
directory; Stage 2 invokes the converter once per content-addressed intake
key and verifies converter outputs before caching.
"""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import os
import re
import stat
import tempfile
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, replace
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Final, NoReturn, Protocol

import numpy as np

from src.shared.python.motion_pipeline.coordinate_frame import (
    CANONICAL_ZUP_FRAME,
    CoordinateFrameSpec,
    resolve_coordinate_frame,
    verify_proper_rotation,
)
from src.shared.python.motion_pipeline.sources.base import AdapterContractError
from src.shared.python.motion_pipeline.sources.c3d_adapter import C3DAdapter

logger = logging.getLogger(__name__)
MAX_C3D_BYTES: Final = 32 * 1024 * 1024
MAX_DEPTH: Final = 16
CANONICAL_MARKER_HZ: Final = 96.0
INSOLE_NATIVE_HZ: Final = 10.0
_MIN_MARKER_HZ: Final = 1.0
_MAX_MARKER_HZ: Final = 10_000.0
_MIN_INSOLE_HZ: Final = 1.0
_MAX_INSOLE_HZ: Final = 1_000.0
_MARKER_RATE_REL_TOL: Final = 1e-3
_INSOLE_RATE_REL_TOL: Final = 5e-3
_INSOLE_START_ALIGN_S: Final = 0.05
_C3D_COORD_REL_TOL: Final = 1e-4
_ROUNDTRIP_REL_TOL: Final = 1e-6
_MAX_COORD_M: Final = 1e4
_UNIT_SCALE: Final = {"m": 1.0, "mm": 1e-3}
_C3D_PARSE_TIMEOUT_S: Final = 120.0
# Separators, NTFS stream and drive colons, and characters NTFS forbids.
_UNSAFE_CHARS_RE: Final = re.compile(r'[\x00-\x1f\x7f<>:"/\\|?*]')
# Windows opens the device for these names even with an extension or padding.
_WINDOWS_DEVICE_RE: Final = re.compile(
    r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9\u00b9\u00b2\u00b3]) *(?:\..*)?",
    re.IGNORECASE,
)
# A 255-byte file name minus the 64-digit digest and "_" that prefix it on disk.
_MAX_NAME_BYTES: Final = 190
_JUNCTION_TAG: Final = 0xA0000003  # stat.IO_REPARSE_TAG_MOUNT_POINT, Windows only


class QuarantineIntakeError(ValueError):
    """Typed fail-closed intake error carrying a stable ``code``."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def _fail(code: str, message: str) -> NoReturn:
    raise QuarantineIntakeError(message, code=code)


def _norm_float(value: float) -> float:
    return 0.0 if value == 0.0 else float(value)


def _close(actual: float, expected: float, rel: float) -> bool:
    return abs(actual - expected) <= rel * max(abs(expected), 1e-12)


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
    return _norm_float(out)


def _float_array(value: object, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        _fail("NON_FINITE", f"{name} must be ndarray, got {type(value).__name__}")
    if value.dtype.kind == "b":
        _fail("TYPE_BOOL", f"{name} must not be bool dtype")
    if value.dtype == object and any(
        isinstance(elem, (bool, np.bool_)) for elem in value.flat
    ):
        _fail("TYPE_BOOL", f"{name} must not contain bool elements")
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


def _validate_rate_timing(
    rate_hz: float,
    ts: np.ndarray,
    *,
    min_hz: float,
    max_hz: float,
    rel_tol: float,
    name: str,
    code: str = "BAD_TIMING",
) -> None:
    if not min_hz <= rate_hz <= max_hz:
        _fail(code, f"{name} {rate_hz:g} Hz outside [{min_hz:g}, {max_hz:g}]")
    median_dt = float(np.median(np.diff(ts)))
    if not _close(median_dt, 1.0 / rate_hz, rel_tol):
        _fail(
            code,
            f"{name} median dt {median_dt:g} s disagrees with {rate_hz:g} Hz",
        )


def _validate_uniform_frames(
    marker_hz: float, ts: np.ndarray, *, code: str = "BAD_TIMING"
) -> None:
    """C3D frames are uniform, so every interval must match, not only the median."""
    worst = float(np.max(np.abs(np.diff(ts) * marker_hz - 1.0)))
    if worst > _MARKER_RATE_REL_TOL:
        _fail(code, f"marker frame interval deviates {worst:g} from {marker_hz:g} Hz")


def _validate_insole_alignment(
    marker_ts: np.ndarray,
    insole_ts: np.ndarray,
    insole_hz: float,
    *,
    code: str = "BAD_TIMING",
) -> None:
    start_gap = abs(float(insole_ts[0] - marker_ts[0]))
    if start_gap > _INSOLE_START_ALIGN_S:
        _fail(
            code,
            f"insole start offset {start_gap:g} s exceeds {_INSOLE_START_ALIGN_S} s",
        )
    end_limit = max(_INSOLE_START_ALIGN_S, 1.0 / insole_hz)
    end_gap = abs(float(insole_ts[-1] - marker_ts[-1]))
    if end_gap > end_limit:
        _fail(code, f"insole end offset {end_gap:g} s exceeds {end_limit:g} s")


class _MetadataHasher:
    """Order-independent digest of client metadata, bounded in depth and cycles.

    Each container is hashed once and reused where it is shared, so the cost is
    linear in the number of distinct values.
    """

    def __init__(self) -> None:
        self._active: set[int] = set()
        # The node is kept so its id cannot be reused while the memo is alive.
        self._done: dict[int, tuple[object, str, int]] = {}

    def visit(self, node: object, depth: int = 0) -> tuple[str, int]:
        """Return ``(digest, height)`` of ``node`` found at ``depth``."""
        if depth > MAX_DEPTH:
            _fail("DEPTH_OR_CYCLE", f"metadata exceeds MAX_DEPTH={MAX_DEPTH}")
        if not isinstance(node, (Mapping, list, tuple, set, frozenset)):
            return _metadata_leaf_sha256(node), 0
        if id(node) in self._active:
            _fail("DEPTH_OR_CYCLE", "metadata contains a cycle")
        if id(node) in self._done:
            _, digest, height = self._done[id(node)]
            if depth + height > MAX_DEPTH:
                _fail("DEPTH_OR_CYCLE", f"metadata exceeds MAX_DEPTH={MAX_DEPTH}")
            return digest, height
        self._active.add(id(node))
        digest, height = self._container(node, depth)
        self._active.discard(id(node))
        self._done[id(node)] = (node, digest, height)
        return digest, height

    def _container(self, node: Any, depth: int) -> tuple[str, int]:
        keys: list[str] = []
        if isinstance(node, Mapping):
            if not all(isinstance(key, str) for key in node):
                _fail("BAD_METADATA", "metadata keys must be strings")
            keys = sorted(node)
            children = [self.visit(node[key], depth + 1) for key in keys]
            kind = "map"
        else:
            children = [self.visit(child, depth + 1) for child in node]
            kind = "seq"
        digests = [digest for digest, _ in children]
        if isinstance(node, (set, frozenset)):
            digests.sort()
            kind = "set"
        height = 1 + max((child_height for _, child_height in children), default=-1)
        doc = {"kind": kind, "keys": keys, "children": digests}
        return _canonical_json_sha256(doc), height


def _metadata_leaf_sha256(node: object) -> str:
    """Hash a scalar with its type, so ``1``, ``1.0``, ``True`` and "1" differ."""
    if isinstance(node, int):
        text = hex(node)
    elif node is None or isinstance(node, (str, float)):
        text = repr(node)
    else:
        _fail("BAD_METADATA", f"unsupported metadata value {type(node).__name__}")
    return _canonical_json_sha256({"kind": type(node).__name__, "value": text})


def _safe_name(value: object, name: str) -> str:
    """Return ``value`` if it is one plain file name on every platform.

    Windows rules apply everywhere, so a name accepted on Linux cannot alias
    another file, stream, or device when the same data is staged on NTFS.
    """
    bad = (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        # Covers "." and names Windows would alias by dropping trailing dots.
        or value.endswith(".")
        or ".." in value
        or _UNSAFE_CHARS_RE.search(value)
        or _WINDOWS_DEVICE_RE.fullmatch(value)
        or len(value.encode("utf-8", "replace")) > _MAX_NAME_BYTES
    )
    if bad:
        _fail("ZIP_SLIP", f"{name} is not a safe plain filename: {value!r}")
    return value  # type: ignore[return-value]


def _array_sha256(arr: np.ndarray) -> str:
    norm = np.where(arr == 0.0, 0.0, arr.astype(np.float64, copy=False))
    return hashlib.sha256(np.ascontiguousarray(norm, dtype="<f8").tobytes()).hexdigest()


def _canonical_json_sha256(document: Mapping[str, object]) -> str:
    encoded = json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class IntakeScope:
    """Tenant, quarantine root, and converter version binding."""

    tenant_id: str
    quarantine_root: Path
    converter_version: str


@dataclass(frozen=True, slots=True)
class InsoleSidecar:
    """Native-timestamp insole pressure sidecar stream."""

    timestamps_s: np.ndarray
    cop_norm: np.ndarray
    sample_rate_hz: float = INSOLE_NATIVE_HZ


@dataclass(frozen=True, slots=True)
class RawIntakePayload:
    """Client upload payload entering Stage 1 quarantine."""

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
    """Frozen Stage 1 validation and staging receipt."""

    intake_key: tuple[str, str, str]
    raw_sha256: str
    quarantined_path: Path
    unit_scale_to_m: float
    canonical_frame: CoordinateFrameSpec
    marker_count: int
    frame_count: int


@dataclass(frozen=True, slots=True)
class CanonicalIntakeRecord:
    """Frozen Stage 2 canonical Z-up intake record in metres."""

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


def compute_canonical_sha256(
    *,
    intake_key: tuple[str, str, str],
    raw_sha256: str,
    marker_hz: float,
    markers_zup_m: np.ndarray,
    marker_timestamps_s: np.ndarray,
    insole_hz: float | None,
    insole_timestamps_s: np.ndarray | None,
    frame_spec: CoordinateFrameSpec,
) -> str:
    """Compute RFC-8259 sorted-key UTF-8 JSON SHA-256 over a canonical record."""
    doc: dict[str, object] = {
        "frame_spec": frame_spec.to_dict(),
        "insole_hz": None if insole_hz is None else _norm_float(float(insole_hz)),
        "insole_timestamps_sha256": (
            None if insole_timestamps_s is None else _array_sha256(insole_timestamps_s)
        ),
        "insole_timestamps_shape": (
            None if insole_timestamps_s is None else list(insole_timestamps_s.shape)
        ),
        "intake_key": list(intake_key),
        "marker_hz": _norm_float(float(marker_hz)),
        "marker_timestamps_sha256": _array_sha256(marker_timestamps_s),
        "marker_timestamps_shape": list(marker_timestamps_s.shape),
        "markers_zup_m_sha256": _array_sha256(markers_zup_m),
        "markers_zup_m_shape": list(markers_zup_m.shape),
        "raw_sha256": raw_sha256,
    }
    return _canonical_json_sha256(doc)


def record_sha256(record: CanonicalIntakeRecord) -> str:
    """Digest that ``record.canonical_sha256`` must equal."""
    return compute_canonical_sha256(
        intake_key=record.intake_key,
        raw_sha256=record.raw_sha256,
        marker_hz=record.marker_hz,
        markers_zup_m=record.markers_zup_m,
        marker_timestamps_s=record.marker_timestamps_s,
        insole_hz=record.insole_hz,
        insole_timestamps_s=record.insole_timestamps_s,
        frame_spec=record.frame_spec,
    )


def _compute_input_digest(
    *,
    raw_sha256: str,
    payload: RawIntakePayload,
    marker_hz: float,
    markers: np.ndarray,
    marker_ts: np.ndarray,
    insole_parts: tuple[float, np.ndarray, np.ndarray] | None,
    metadata_sha256: str,
) -> str:
    insole_doc: dict[str, object] | None = None
    if insole_parts is not None:
        ihz, its, icop = insole_parts
        insole_doc = {
            "cop_norm_sha256": _array_sha256(icop),
            "cop_norm_shape": list(icop.shape),
            "sample_rate_hz": _norm_float(ihz),
            "timestamps_sha256": _array_sha256(its),
            "timestamps_shape": list(its.shape),
        }
    return _canonical_json_sha256(
        {
            "channel_names": list(payload.channel_names),
            "declared_unit": payload.declared_unit,
            "frame_spec": {
                "handedness": payload.frame_spec.handedness,
                "target_axis": payload.frame_spec.target_axis,
                "up_axis": payload.frame_spec.up_axis,
            },
            "insole": insole_doc,
            "marker_hz": _norm_float(marker_hz),
            "metadata_sha256": metadata_sha256,
            "marker_timestamps_sha256": _array_sha256(marker_ts),
            "marker_timestamps_shape": list(marker_ts.shape),
            "markers_xyz_sha256": _array_sha256(markers),
            "markers_xyz_shape": list(markers.shape),
            "raw_sha256": raw_sha256,
        }
    )


def _is_link(path: Path) -> bool:
    """Whether ``path`` is a symlink or a junction, which ``is_symlink`` misses."""
    try:
        info = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    reparse_tag = getattr(info, "st_reparse_tag", 0)
    return stat.S_ISLNK(info.st_mode) or reparse_tag == _JUNCTION_TAG


def _require_unlinked(resolved: Path) -> None:
    """Reject an already resolved path that now resolves elsewhere.

    Any link, junction, or Windows alias (letter case, 8.3 short name) in the
    path changes its resolution. Compared as text because ``WindowsPath``
    equality ignores case.
    """
    try:
        current = resolved.resolve()
    except (OSError, RuntimeError) as exc:
        _fail("ZIP_SLIP", f"quarantine path cannot be resolved: {exc}")
    if str(current) != str(resolved):
        _fail("ZIP_SLIP", f"quarantine path is redirected: {resolved} -> {current}")


def _quarantine_path(scope: IntakeScope, safe_name: str, raw_sha256: str) -> Path:
    """Return the resolved staging path without creating anything."""
    tenant = _safe_name(scope.tenant_id, "tenant_id")
    if not isinstance(scope.quarantine_root, Path):
        _fail("ZIP_SLIP", "quarantine_root must be a Path")
    if _is_link(scope.quarantine_root):
        _fail("ZIP_SLIP", "quarantine_root must not be a link")
    tenant_dir = scope.quarantine_root.resolve() / tenant
    _require_unlinked(tenant_dir)
    staged = tenant_dir / f"{raw_sha256}_{safe_name}"
    if _is_link(staged):
        _fail("ZIP_SLIP", "staged file must not be a link")
    return staged


def _make_tenant_dir(tenant_dir: Path) -> None:
    """Create the root, then the tenant, never building through a planted link."""
    for directory in (tenant_dir.parent, tenant_dir):
        _require_unlinked(directory)
        directory.mkdir(parents=True, exist_ok=True)
    _require_unlinked(tenant_dir)


def _traj_to_points_m(traj: Any, channel_names: tuple[str, ...]) -> np.ndarray:
    pts = np.empty((traj.num_frames, len(channel_names), 3), dtype=np.float64)
    for fi, frame in enumerate(traj.frames):
        for mi, label in enumerate(channel_names):
            marker = frame.markers.get(label)
            if marker is None:
                _fail("BAD_C3D", f"C3D missing finite sample for {label!r} at {fi}")
            pts[fi, mi] = (marker.x, marker.y, marker.z)
    _finite(pts, "c3d.points")
    return pts


def _c3d_child(c3d_path: Path, sender: Connection) -> None:
    """Child-process entry point: send metadata and points, or an error message."""
    result: tuple[dict[str, Any], np.ndarray] | str
    try:
        traj = C3DAdapter().load(c3d_path)
        labels = tuple(traj.metadata.get("source_labels") or ())
        result = dict(traj.metadata), _traj_to_points_m(traj, labels)
    except (AdapterContractError, RuntimeError, ValueError, OSError) as exc:
        result = str(exc)
    sender.send(result)


def _load_c3d(
    c3d_path: Path, channel_names: tuple[str, ...]
) -> tuple[dict[str, Any], np.ndarray]:
    """Return metadata and ``(T, M, 3)`` metres, parsed in a child process.

    ``ezc3d`` can crash or hang on corrupt files; that ends the child, and the
    caller gets ``BAD_C3D``. This contains crashes and is not a security sandbox.
    """
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    child = context.Process(target=_c3d_child, args=(c3d_path, sender), daemon=True)
    try:
        child.start()
        sender.close()
        if not receiver.poll(_C3D_PARSE_TIMEOUT_S):
            _fail("BAD_C3D", f"C3D parse exceeded {_C3D_PARSE_TIMEOUT_S:g} s")
        result = receiver.recv()
    except (EOFError, OSError):
        _fail("BAD_C3D", "C3D parser process died")
    finally:
        if child.pid is not None:
            child.kill()
            child.join()
        receiver.close()
    if isinstance(result, str):
        _fail("BAD_C3D", f"C3D parse failed: {result}")
    meta, pts_m = result
    c3d_labels = tuple(meta.get("source_labels") or ())
    if c3d_labels != channel_names:
        _fail(
            "BAD_CHANNELS", f"C3D labels {c3d_labels!r} != declared {channel_names!r}"
        )
    return meta, pts_m


def _validate_staged_c3d(
    c3d_path: Path,
    payload: RawIntakePayload,
    markers: np.ndarray,
    scale: float,
    marker_hz: float,
) -> None:
    meta, pts_m = _load_c3d(c3d_path, payload.channel_names)
    c3d_unit = str(meta.get("units", "")).strip().lower()
    if c3d_unit != payload.declared_unit:
        _fail(
            "BAD_UNIT",
            f"C3D units {c3d_unit!r} != declared_unit {payload.declared_unit!r}",
        )
    c3d_fps = _scalar_float(meta.get("fps", 0.0), "c3d.fps")
    if not _close(c3d_fps, marker_hz, _MARKER_RATE_REL_TOL):
        _fail("BAD_TIMING", f"C3D fps {c3d_fps:g} != declared {marker_hz:g}")
    frame_meta = meta.get("coordinate_frame")
    if isinstance(frame_meta, Mapping):
        decl_y = frame_meta.get("declared_y_screen")
        decl_x = frame_meta.get("declared_x_screen")
        if decl_y is not None and decl_y != payload.frame_spec.up_axis:
            _fail(
                "BAD_FRAME",
                f"C3D Y_SCREEN {decl_y!r} != frame_spec.up_axis {payload.frame_spec.up_axis!r}",
            )
        if decl_x is not None and decl_x != payload.frame_spec.target_axis:
            _fail(
                "BAD_FRAME",
                f"C3D X_SCREEN {decl_x!r} != frame_spec.target_axis {payload.frame_spec.target_axis!r}",
            )
    if pts_m.shape[0] != markers.shape[0]:
        _fail(
            "BAD_C3D",
            f"C3D frame count {pts_m.shape[0]} != payload {markers.shape[0]}",
        )
    declared_m = markers * scale
    ref_scale = max(1.0, float(np.max(np.abs(declared_m))))
    max_diff = float(np.max(np.abs(pts_m - declared_m)))
    if max_diff > _C3D_COORD_REL_TOL * ref_scale:
        _fail(
            "BAD_C3D",
            f"C3D coordinates disagree with payload markers by {max_diff:g} m",
        )


def _validate_insole(
    insole: object, marker_ts: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    if not isinstance(insole, InsoleSidecar):
        _fail("NON_FINITE", "insole must be InsoleSidecar or None")
    ihz = _scalar_float(insole.sample_rate_hz, "insole.sample_rate_hz")
    its = _timestamps(insole.timestamps_s, "insole.timestamps_s")
    _validate_rate_timing(
        ihz,
        its,
        min_hz=_MIN_INSOLE_HZ,
        max_hz=_MAX_INSOLE_HZ,
        rel_tol=_INSOLE_RATE_REL_TOL,
        name="insole.sample_rate_hz",
    )
    _validate_insole_alignment(marker_ts, its, ihz)
    cop = _float_array(insole.cop_norm, "insole.cop_norm")
    _finite(cop, "insole.cop_norm")
    if cop.ndim != 2 or cop.shape[0] != its.size or cop.shape[1] < 1:
        _fail("NON_FINITE", "insole.cop_norm must be (len(timestamps), C>=1)")
    return ihz, its, cop


def validate_in_quarantine(
    payload: RawIntakePayload, scope: IntakeScope
) -> QuarantineReceipt:
    """Stage 1: fail-closed validation, C3D cross-check, and atomic staging."""
    if not isinstance(payload, RawIntakePayload) or not isinstance(scope, IntakeScope):
        _fail("TYPE_BOOL", "payload/scope must be typed intake dataclasses")
    if not isinstance(payload.raw_bytes, (bytes, bytearray)):
        _fail("BAD_MAGIC", "raw_bytes must be bytes")
    raw = bytes(payload.raw_bytes)
    if not 0 < len(raw) <= MAX_C3D_BYTES:
        _fail("SIZE_LIMIT", f"raw_bytes length {len(raw)} outside (0,{MAX_C3D_BYTES}]")
    if len(raw) < 512 or raw[1] != 0x50:
        _fail("BAD_MAGIC", "C3D header magic failed (byte 1 must be 0x50)")
    sha = hashlib.sha256(raw).hexdigest()
    path = _quarantine_path(scope, _safe_name(payload.filename, "filename"), sha)
    if (
        not isinstance(payload.declared_unit, str)
        or payload.declared_unit not in _UNIT_SCALE
    ):
        _fail("BAD_UNIT", f"declared_unit must be in {sorted(_UNIT_SCALE)}")
    scale = _UNIT_SCALE[payload.declared_unit]
    marker_hz = _scalar_float(payload.marker_hz, "marker_hz")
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
    _validate_rate_timing(
        marker_hz,
        ts,
        min_hz=_MIN_MARKER_HZ,
        max_hz=_MAX_MARKER_HZ,
        rel_tol=_MARKER_RATE_REL_TOL,
        name="marker_hz",
    )
    _validate_uniform_frames(marker_hz, ts)
    insole_parts = (
        _validate_insole(payload.insole, ts) if payload.insole is not None else None
    )
    metadata_sha256, _ = _MetadataHasher().visit(payload.metadata)

    _make_tenant_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".intake-", suffix=".c3d")
    try:
        # Re-checked before bytes are written and before they are published.
        with os.fdopen(fd, "wb") as fh:
            _require_unlinked(path.parent)
            fh.write(raw)
        _validate_staged_c3d(Path(tmp), payload, markers, scale, marker_hz)
        _require_unlinked(path.parent)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise

    input_digest = _compute_input_digest(
        raw_sha256=sha,
        payload=payload,
        marker_hz=marker_hz,
        markers=markers,
        marker_ts=ts,
        insole_parts=insole_parts,
        metadata_sha256=metadata_sha256,
    )
    logger.info("quarantined intake staged: %s", path)
    return QuarantineReceipt(
        (scope.tenant_id, input_digest, scope.converter_version),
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


class C3DIntakeConverter:
    """#17893 C3D intake converter backed by ``C3DAdapter``."""

    def convert(
        self, receipt: QuarantineReceipt, payload: RawIntakePayload
    ) -> CanonicalIntakeRecord:
        """Read staged C3D bytes, rotate to canonical +Z-up metres, and seal."""
        meta, pts_m = _load_c3d(receipt.quarantined_path, payload.channel_names)
        fps = _scalar_float(meta.get("fps", payload.marker_hz), "c3d.fps")
        markers_zup_m = payload.frame_spec.transform_points(
            pts_m, target=CANONICAL_ZUP_FRAME
        )
        ts = _readonly(payload.marker_timestamps_s)
        insole_hz = (
            _scalar_float(payload.insole.sample_rate_hz, "insole.sample_rate_hz")
            if payload.insole is not None
            else None
        )
        insole_ts = (
            _readonly(payload.insole.timestamps_s)
            if payload.insole is not None
            else None
        )
        unsealed = CanonicalIntakeRecord(
            intake_key=receipt.intake_key,
            raw_sha256=receipt.raw_sha256,
            canonical_sha256="",
            marker_hz=fps,
            markers_zup_m=_readonly(markers_zup_m),
            marker_timestamps_s=ts,
            insole_hz=insole_hz,
            insole_timestamps_s=insole_ts,
            frame_spec=CANONICAL_ZUP_FRAME,
        )
        return replace(unsealed, canonical_sha256=record_sha256(unsealed))


def _validate_converter_record(
    record: object, receipt: QuarantineReceipt, payload: RawIntakePayload
) -> CanonicalIntakeRecord:
    if not isinstance(record, CanonicalIntakeRecord):
        _fail("BAD_CONVERTER_OUTPUT", "converter must return CanonicalIntakeRecord")
    if (
        record.intake_key != receipt.intake_key
        or record.raw_sha256 != receipt.raw_sha256
    ):
        _fail("BAD_CONVERTER_OUTPUT", "record key/sha256 must match receipt")
    if record.frame_spec != CANONICAL_ZUP_FRAME:
        _fail("BAD_FRAME", "record frame_spec must be CANONICAL_ZUP_FRAME")
    marker_hz = _scalar_float(record.marker_hz, "record.marker_hz")
    markers = _float_array(record.markers_zup_m, "record.markers_zup_m")
    _finite(markers, "record.markers_zup_m")
    expected_shape = (receipt.frame_count, receipt.marker_count, 3)
    if markers.shape != expected_shape:
        _fail(
            "BAD_CONVERTER_OUTPUT",
            f"record markers shape {markers.shape} != expected {expected_shape}",
        )
    if float(np.max(np.abs(markers))) > _MAX_COORD_M:
        _fail("BAD_CONVERTER_OUTPUT", f"record markers exceed {_MAX_COORD_M} m")
    ts = _timestamps(record.marker_timestamps_s, "record.marker_timestamps_s")
    if ts.size != receipt.frame_count:
        _fail("BAD_CONVERTER_OUTPUT", "record timestamps disagree with frame count")
    _validate_rate_timing(
        marker_hz,
        ts,
        min_hz=_MIN_MARKER_HZ,
        max_hz=_MAX_MARKER_HZ,
        rel_tol=_MARKER_RATE_REL_TOL,
        name="record.marker_hz",
        code="BAD_CONVERTER_OUTPUT",
    )
    _validate_uniform_frames(marker_hz, ts, code="BAD_CONVERTER_OUTPUT")
    if not _close(marker_hz, float(payload.marker_hz), _MARKER_RATE_REL_TOL):
        _fail("BAD_CONVERTER_OUTPUT", "record.marker_hz must match the payload rate")
    insole_hz: float | None = None
    insole_ts: np.ndarray | None = None
    if payload.insole is None:
        if record.insole_hz is not None or record.insole_timestamps_s is not None:
            _fail("BAD_CONVERTER_OUTPUT", "unexpected insole data on record")
    else:
        if record.insole_hz is None or record.insole_timestamps_s is None:
            _fail("BAD_CONVERTER_OUTPUT", "missing insole data on record")
        insole_hz = _scalar_float(record.insole_hz, "record.insole_hz")
        insole_ts = _timestamps(
            record.insole_timestamps_s, "record.insole_timestamps_s"
        )
        if insole_ts.shape != np.shape(payload.insole.timestamps_s):
            _fail("BAD_CONVERTER_OUTPUT", "record insole sample count must match")
        _validate_rate_timing(
            insole_hz,
            insole_ts,
            min_hz=_MIN_INSOLE_HZ,
            max_hz=_MAX_INSOLE_HZ,
            rel_tol=_INSOLE_RATE_REL_TOL,
            name="record.insole_hz",
            code="BAD_CONVERTER_OUTPUT",
        )
        _validate_insole_alignment(
            ts, insole_ts, insole_hz, code="BAD_CONVERTER_OUTPUT"
        )
    if record.canonical_sha256 != record_sha256(record):
        _fail("BAD_CONVERTER_OUTPUT", "record canonical_sha256 mismatch")
    return replace(
        record,
        marker_hz=marker_hz,
        markers_zup_m=_readonly(markers),
        marker_timestamps_s=_readonly(ts),
        insole_hz=insole_hz,
        insole_timestamps_s=_readonly(insole_ts) if insole_ts is not None else None,
    )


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
    sealed = _validate_converter_record(record, receipt, payload)
    store[receipt.intake_key] = sealed
    return sealed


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
    marker_hz = _scalar_float(record.marker_hz, "record.marker_hz")
    if not _close(marker_hz, CANONICAL_MARKER_HZ, _MARKER_RATE_REL_TOL):
        _fail("ROUNDTRIP_MISMATCH", f"marker_hz must be ~{CANONICAL_MARKER_HZ}")
    markers = _float_array(record.markers_zup_m, "record.markers_zup_m")
    expected = _float_array(expected_markers_m, "expected_markers_m")
    _finite(markers, "record.markers_zup_m")
    _finite(expected, "expected_markers_m")
    if markers.shape != expected.shape:
        _fail(
            "ROUNDTRIP_MISMATCH", f"shape {markers.shape} != expected {expected.shape}"
        )
    ref_scale = max(1.0, float(np.max(np.abs(expected)))) if expected.size else 1.0
    tol_m = _ROUNDTRIP_REL_TOL * ref_scale
    err = float(np.max(np.abs(markers - expected))) if markers.size else 0.0
    if err > tol_m:
        _fail(
            "ROUNDTRIP_MISMATCH",
            f"round-trip marker error {err:g} m exceeds {tol_m:g} m",
        )
    ts = _timestamps(record.marker_timestamps_s, "record.marker_timestamps_s")
    exp_ts = _float_array(expected_timestamps_s, "expected_timestamps_s")
    _finite(exp_ts, "expected_timestamps_s")
    if ts.shape != exp_ts.shape or not np.allclose(ts, exp_ts, rtol=1e-9, atol=1e-12):
        _fail("ROUNDTRIP_MISMATCH", "record timestamps != expected timestamps")
    if not _close(
        float(np.median(np.diff(ts))), 1.0 / CANONICAL_MARKER_HZ, _MARKER_RATE_REL_TOL
    ):
        _fail("ROUNDTRIP_MISMATCH", "median marker dt not within 1e-3 of 1/96 s")
    if record.insole_timestamps_s is not None:
        if record.insole_hz is None:
            _fail("ROUNDTRIP_MISMATCH", "insole_hz required with insole timestamps")
        insole_hz = _scalar_float(record.insole_hz, "record.insole_hz")
        if not _close(insole_hz, INSOLE_NATIVE_HZ, _INSOLE_RATE_REL_TOL):
            _fail("ROUNDTRIP_MISMATCH", f"insole_hz must be ~{INSOLE_NATIVE_HZ}")
        insole_ts = _timestamps(
            record.insole_timestamps_s, "record.insole_timestamps_s"
        )
        if not _close(float(np.median(np.diff(insole_ts))), 0.1, _INSOLE_RATE_REL_TOL):
            _fail("ROUNDTRIP_MISMATCH", "median insole dt not within 5e-3 of 0.1 s")
        _validate_insole_alignment(ts, insole_ts, insole_hz, code="ROUNDTRIP_MISMATCH")
    if record.canonical_sha256 != record_sha256(record):
        _fail("ROUNDTRIP_MISMATCH", "record canonical_sha256 does not match payload")
