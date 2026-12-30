"""Deterministic WP3 interchange for already fitted, soft-tissue-weighted IK."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from itertools import pairwise
from pathlib import Path
from typing import Any

FORMAT_ID = "FITTED_CANONICAL"
SCHEMA_VERSION = "1.0"
ROUND_DECIMALS = 6
MAX_SIDECAR_DEPTH = 16
VALID_PROVENANCE_TAGS = frozenset({"fitted", "interpolated", "masked"})
EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()


class SidecarExportError(ValueError):
    """Invalid sidecar data."""


class ManifestHashMismatchError(SidecarExportError):
    """Missing or mismatched WP1 digest."""


class SchemaVersionError(SidecarExportError):
    """Unsupported format or version."""


class TrajectoryShapeError(SidecarExportError):
    """Inconsistent frame or joint axes."""


class CyclicSidecarError(SidecarExportError):
    """Cyclic or excessively nested metadata."""


@dataclass(frozen=True, slots=True)
class FittedCanonicalSidecar:
    """Validated snapshot in manifest joint order."""

    format_id: str
    schema_version: str
    manifest_hash: str
    calibration_id: str
    calibration_summary: dict[str, Any]
    solver_settings: dict[str, Any]
    frame_rate_hz: float
    timestamps_s: tuple[float, ...]
    joint_names: tuple[str, ...]
    q_rad: tuple[tuple[float, ...], ...]
    unweighted_residuals_mm: tuple[float, ...]
    observability_masks: tuple[str, ...]


def _number(value: Any, *, nonnegative: bool = False) -> float:
    if type(value) not in (int, float):
        raise SidecarExportError("Expected a number")
    try:
        x = float(value)
    except OverflowError as exc:
        raise SidecarExportError("Numeric overflow") from exc
    if not math.isfinite(x) or (nonnegative and x < 0):
        raise SidecarExportError("Number outside permitted range")
    return round(x, ROUND_DECIMALS) or 0.0


def _metadata(source: Any) -> dict[str, Any]:
    """Copy iteratively, tracking only ancestors so shared subtrees are legal."""
    if not isinstance(source, Mapping):
        raise SidecarExportError("Expected metadata mapping")
    result: dict[str, Any] = {}
    stack: list[tuple[Any, Any, frozenset[int]]] = [(source, result, frozenset())]
    while stack:
        node, target, ancestors = stack.pop()
        if id(node) in ancestors or len(ancestors) >= MAX_SIDECAR_DEPTH:
            raise CyclicSidecarError("Cycle or nesting limit exceeded")
        mapping = isinstance(node, Mapping)
        for key, value in node.items() if mapping else enumerate(node):
            if mapping and type(key) is not str:
                raise SidecarExportError("Expected string metadata key")
            if isinstance(value, Mapping):
                target[key] = {}
            elif isinstance(value, Sequence) and not isinstance(
                value, (str, bytes, bytearray)
            ):
                target[key] = [None] * len(value)
            elif value is None or type(value) is str:
                target[key] = value
                continue
            else:
                number = _number(value)
                target[key] = value if type(value) is int else number
                continue
            stack.append((value, target[key], ancestors | {id(node)}))
    return result


def _axis(value: Any, size: int | None = None) -> tuple[Any, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise TrajectoryShapeError("Expected a sequence")
    if not value or (size is not None and len(value) != size):
        raise TrajectoryShapeError("Unexpected axis length")
    return tuple(value)


def _trajectory(p: Mapping[str, Any], manifest: Sequence[str]) -> dict[str, Any]:
    joints = _axis(p.get("joint_names"))
    if any(type(j) is not str or not j.strip() for j in joints):
        raise TrajectoryShapeError("Invalid joint name")
    if len(set(joints)) != len(joints) or joints != _axis(manifest):
        raise TrajectoryShapeError("Expected unique joints in manifest order")
    rate = _number(p.get("frame_rate_hz"))
    times = tuple(_number(t) for t in _axis(p.get("timestamps_s")))
    if rate <= 0 or any(a >= b for a, b in pairwise(times)):
        raise SidecarExportError("Expected positive rate and increasing timestamps")
    count = len(times)
    masks = _axis(p.get("observability_masks"), count)
    if any(type(m) is not str or m not in VALID_PROVENANCE_TAGS for m in masks):
        raise SidecarExportError("Unknown observability tag")
    return {
        "frame_rate_hz": rate,
        "timestamps_s": times,
        "joint_names": joints,
        "observability_masks": masks,
        "q_rad": tuple(
            tuple(_number(x) for x in _axis(row, len(joints)))
            for row in _axis(p.get("q_rad"), count)
        ),
        "unweighted_residuals_mm": tuple(
            _number(x, nonnegative=True)
            for x in _axis(p.get("unweighted_residuals_mm"), count)
        ),
    }


def validate_sidecar_payload(
    payload: Mapping[str, Any],
    *,
    expected_manifest_hash: str,
    manifest_joint_names: Sequence[str],
    expected_calibration_id: str | None = None,
) -> FittedCanonicalSidecar:
    """Bind a canonical trajectory to its WP1 manifest and WP2 calibration."""
    if not isinstance(payload, Mapping):
        raise SidecarExportError("Expected sidecar mapping")
    for key, expected in (("format_id", FORMAT_ID), ("schema_version", SCHEMA_VERSION)):
        if type(payload.get(key)) is not str or payload[key] != expected:
            raise SchemaVersionError(key)
    digest = payload.get("manifest_hash")
    if (
        type(digest) is not str
        or not re.fullmatch("[0-9a-f]{64}", digest)
        or digest == EMPTY_SHA256
    ):
        raise ManifestHashMismatchError("Invalid digest")
    if type(expected_manifest_hash) is not str or not expected_manifest_hash.isascii():
        raise ManifestHashMismatchError("Invalid expected digest")
    if not hmac.compare_digest(digest, expected_manifest_hash):
        raise ManifestHashMismatchError("Manifest mismatch")
    calibration = payload.get("calibration_id")
    if not isinstance(calibration, str) or not re.fullmatch(
        r"[!-~](?:[ -~]*[!-~])?", calibration
    ):
        raise SidecarExportError("Invalid calibration identifier")
    if expected_calibration_id is not None and calibration != expected_calibration_id:
        raise SidecarExportError("Calibration mismatch")
    settings = payload.get("solver_settings")
    snapshot = _metadata(settings)
    weights = (
        settings.get("soft_tissue_weights") if isinstance(settings, Mapping) else None
    )
    if not isinstance(weights, Mapping) or not weights:
        raise SidecarExportError("Missing soft tissue weights")
    for weight in weights.values():
        _number(weight, nonnegative=True)
    return FittedCanonicalSidecar(
        FORMAT_ID,
        SCHEMA_VERSION,
        digest,
        calibration,
        _metadata(payload.get("calibration_summary")),
        snapshot,
        **_trajectory(payload, manifest_joint_names),
    )


def serialize_fitted_canonical(sidecar: FittedCanonicalSidecar) -> bytes:
    """Encode a normalized snapshot without platform-specific whitespace."""
    data = {f.name: getattr(sidecar, f.name) for f in fields(sidecar)}
    return json.dumps(
        data, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def export_fitted_canonical_sidecar(
    payload: Mapping[str, Any],
    output_path: Path,
    *,
    expected_manifest_hash: str,
    manifest_joint_names: Sequence[str],
    expected_calibration_id: str | None = None,
) -> Path:
    """Validate before touching disk and atomically replace the destination."""
    sidecar = validate_sidecar_payload(
        payload,
        expected_manifest_hash=expected_manifest_hash,
        manifest_joint_names=manifest_joint_names,
        expected_calibration_id=expected_calibration_id,
    )
    data = serialize_fitted_canonical(sidecar)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_path.parent,
            prefix=".fitted_canonical_",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, output_path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return output_path


def load_fitted_canonical_sidecar(
    path: Path,
    *,
    expected_manifest_hash: str,
    manifest_joint_names: Sequence[str],
    expected_calibration_id: str | None = None,
) -> FittedCanonicalSidecar:
    """Read and revalidate external JSON against the caller's manifest."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except RecursionError as exc:
        raise CyclicSidecarError("Excessive nesting") from exc
    except ValueError as exc:
        raise SidecarExportError("Malformed sidecar") from exc
    return validate_sidecar_payload(
        payload,
        expected_manifest_hash=expected_manifest_hash,
        manifest_joint_names=manifest_joint_names,
        expected_calibration_id=expected_calibration_id,
    )
