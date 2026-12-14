"""DbC-validated AffineDrift comparison fixture exporter (#15800, Slice 1).

Publishes only an allowlisted, precomputed JSON fixture (<300 KB). Raw
simulation archives stay upstream; no exported value may reference them.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

MAX_FIXTURE_BYTES = 307_200
ALLOWED_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "provenance",
        "events",
        "skeleton_topology",
        "time_s",
        "runs",
        "traces",
    }
)
SCHEMA_VERSION = "affinedrift-compare/v1"
_FORBIDDEN = (".npz", ".osim", ".sto", ".mot", "mujoco")
_SHA_RE = re.compile(r"[0-9a-f]{40}")
_TIME_TOL_S = 1e-6


class FixtureSchemaError(ValueError):
    """Raised when a run or payload violates the fixture contract."""


class FixtureSizeExceededError(FixtureSchemaError):
    """Raised fail-closed when the serialized fixture would exceed 300 KB."""


@dataclass(frozen=True)
class ExportReceipt:
    byte_size: int
    sha256: str
    max_quantization_error: float
    frame_count: int


def _check_forbidden(value: object, where: str = "payload") -> None:
    if isinstance(value, str):
        low = value.lower()
        if any(token in low for token in _FORBIDDEN):
            raise FixtureSchemaError(
                f"forbidden simulation reference in {where}: {value!r}"
            )
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _check_forbidden(str(key), where)
            _check_forbidden(item, where)
    elif isinstance(value, (Sequence, np.ndarray)) and not isinstance(
        value, (str, bytes)
    ):
        for item in value:
            _check_forbidden(item, where)


def _finite_array(value: object, name: str) -> np.ndarray:
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise FixtureSchemaError(f"{name} is not a numeric array") from exc
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise FixtureSchemaError(f"{name} must be non-empty and finite")
    return arr


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise FixtureSchemaError(f"{name} must be an int")
    return int(value)


def _require_mapping(
    value: object, name: str, keys: frozenset[str]
) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value.keys()) != keys:
        raise FixtureSchemaError(f"{name} must contain exactly {sorted(keys)}")
    return value


def _run_frames(run: Mapping[str, Any], name: str) -> tuple[np.ndarray, int, int]:
    for key in ("time_s", "tos_index", "impact_index", "joints_2d", "angles_deg"):
        if key not in run:
            raise FixtureSchemaError(f"{name} missing required key {key!r}")
    time_s = _finite_array(run["time_s"], f"{name}.time_s")
    if time_s.ndim != 1 or time_s.size < 2 or not np.all(np.diff(time_s) > 0):
        raise FixtureSchemaError(
            f"{name}.time_s must be strictly increasing with >=2 frames"
        )
    tos = _require_int(run["tos_index"], f"{name}.tos_index")
    impact = _require_int(run["impact_index"], f"{name}.impact_index")
    if not 0 <= tos < impact < time_s.size:
        raise FixtureSchemaError(
            f"{name} requires 0 <= tos_index < impact_index < frame_count"
        )
    return time_s, tos, impact


def _rounded_series(
    raw: np.ndarray, precision: int, errors: list[float]
) -> list[float]:
    exported = np.round(raw, precision)
    errors.append(float(np.max(np.abs(exported - raw))))
    return [float(v) for v in exported]


def _export_run(
    run: Mapping[str, Any], name: str, n: int, precision: int, errors: list[float]
) -> dict:
    joints_out: dict[str, list[list[float]]] = {}
    for joint in sorted(run["joints_2d"], key=str):
        coords = run["joints_2d"][joint]
        arr = _finite_array(coords, f"{name}.joints_2d.{joint}")
        if arr.shape != (n, 2):
            raise FixtureSchemaError(
                f"{name}.joints_2d.{joint} must have shape ({n}, 2)"
            )
        rounded = np.round(arr, precision)
        errors.append(float(np.max(np.abs(rounded - arr))))
        joints_out[str(joint)] = [[float(x), float(y)] for x, y in rounded]
    angles_out: dict[str, list[float]] = {}
    for angle, series in run["angles_deg"].items():
        arr = _finite_array(series, f"{name}.angles_deg.{angle}")
        if arr.shape != (n,):
            raise FixtureSchemaError(f"{name}.angles_deg.{angle} must have length {n}")
        angles_out[str(angle)] = _rounded_series(arr, precision, errors)
    if not joints_out or not angles_out:
        raise FixtureSchemaError(f"{name} requires at least one joint and one angle")
    return {"joints_2d": joints_out, "angles_deg": angles_out}


def _unit_for(channel: str) -> str:
    if channel.endswith("_deg_s"):
        return "deg/s"
    if channel.endswith("_deg"):
        return "deg"
    return ""


def _validate_events(events: object, frame_count: int) -> None:
    checked = _require_mapping(
        events, "events", frozenset({"tos_index", "impact_index"})
    )
    tos = _require_int(checked["tos_index"], "events.tos_index")
    impact = _require_int(checked["impact_index"], "events.impact_index")
    if not 0 <= tos < impact < frame_count:
        raise FixtureSchemaError(
            "events require 0 <= tos_index < impact_index < len(time_s)"
        )


def _validate_skeleton_topology(topology: object) -> list[str]:
    checked = _require_mapping(
        topology, "skeleton_topology", frozenset({"joints", "bones"})
    )
    joints = checked["joints"]
    if (
        not isinstance(joints, Sequence)
        or isinstance(joints, (str, bytes))
        or not joints
        or any(not isinstance(joint, str) or not joint for joint in joints)
        or len(set(joints)) != len(joints)
    ):
        raise FixtureSchemaError(
            "skeleton_topology.joints must be unique non-empty strings"
        )
    bones = checked["bones"]
    if not isinstance(bones, Sequence) or isinstance(bones, (str, bytes)):
        raise FixtureSchemaError("skeleton_topology.bones must be a sequence")
    for bone in bones:
        if (
            not isinstance(bone, Sequence)
            or isinstance(bone, (str, bytes))
            or len(bone) != 2
        ):
            raise FixtureSchemaError(
                "skeleton_topology.bones entries must be index pairs"
            )
        first = _require_int(bone[0], "skeleton_topology.bones[0]")
        second = _require_int(bone[1], "skeleton_topology.bones[1]")
        if first == second or not (
            0 <= first < len(joints) and 0 <= second < len(joints)
        ):
            raise FixtureSchemaError(
                "skeleton_topology.bones must reference two distinct valid joints"
            )
    return [str(joint) for joint in joints]


def _validate_run(
    run: object, name: str, frame_count: int, topology_joints: Sequence[str]
) -> None:
    checked = _require_mapping(run, name, frozenset({"joints_2d", "angles_deg"}))
    joints = checked["joints_2d"]
    angles = checked["angles_deg"]
    if not isinstance(joints, Mapping) or not joints:
        raise FixtureSchemaError(f"{name}.joints_2d must be a non-empty mapping")
    if not isinstance(angles, Mapping) or not angles:
        raise FixtureSchemaError(f"{name}.angles_deg must be a non-empty mapping")
    if [str(joint) for joint in joints] != list(topology_joints):
        raise FixtureSchemaError(
            f"{name}.joints_2d must match skeleton_topology.joints in order"
        )
    for joint, coords in joints.items():
        arr = _finite_array(coords, f"{name}.joints_2d.{joint}")
        if arr.shape != (frame_count, 2):
            raise FixtureSchemaError(
                f"{name}.joints_2d.{joint} must have shape ({frame_count}, 2)"
            )
    for angle, series in angles.items():
        arr = _finite_array(series, f"{name}.angles_deg.{angle}")
        if arr.shape != (frame_count,):
            raise FixtureSchemaError(
                f"{name}.angles_deg.{angle} must have length {frame_count}"
            )


def _validate_traces(traces: object, frame_count: int) -> None:
    if not isinstance(traces, list):
        raise FixtureSchemaError("traces must be a list")
    expected = frozenset({"id", "label", "unit", "coupled_trunk", "free_trunk"})
    seen: set[str] = set()
    for trace in traces:
        checked = _require_mapping(trace, "traces entry", expected)
        trace_id = checked["id"]
        if not isinstance(trace_id, str) or not trace_id or trace_id in seen:
            raise FixtureSchemaError("traces ids must be unique non-empty strings")
        seen.add(trace_id)
        if not isinstance(checked["label"], str) or not isinstance(
            checked["unit"], str
        ):
            raise FixtureSchemaError(
                f"traces.{trace_id} label and unit must be strings"
            )
        for side in ("coupled_trunk", "free_trunk"):
            arr = _finite_array(checked[side], f"traces.{trace_id}.{side}")
            if arr.shape != (frame_count,):
                raise FixtureSchemaError(
                    f"traces.{trace_id}.{side} must have length {frame_count}"
                )


def validate_affinedrift_fixture(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate an exported payload against every DbC invariant; return it."""
    raw = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
    if len(raw.encode("utf-8")) >= MAX_FIXTURE_BYTES:
        raise FixtureSizeExceededError(
            "fixture payload meets or exceeds 300 KB ceiling"
        )
    if set(payload.keys()) != ALLOWED_TOP_LEVEL_KEYS:
        raise FixtureSchemaError(
            f"top-level keys must equal {sorted(ALLOWED_TOP_LEVEL_KEYS)}"
        )
    _check_forbidden(payload)
    if payload["schema_version"] != SCHEMA_VERSION:
        raise FixtureSchemaError(f"schema_version must be {SCHEMA_VERSION!r}")
    prov = payload["provenance"]
    if not isinstance(prov, Mapping) or not _SHA_RE.fullmatch(
        str(prov.get("source_commit_sha", ""))
    ):
        raise FixtureSchemaError(
            "provenance.source_commit_sha must be 40 lowercase hex chars"
        )
    if prov.get("angle_unit") != "deg":
        raise FixtureSchemaError("provenance.angle_unit must be 'deg'")
    time_s = _finite_array(payload["time_s"], "time_s")
    if time_s.ndim != 1 or time_s.size < 2 or not np.all(np.diff(time_s) > 0):
        raise FixtureSchemaError("time_s must be strictly increasing with >=2 frames")
    _validate_events(payload["events"], time_s.size)
    topology_joints = _validate_skeleton_topology(payload["skeleton_topology"])
    runs = payload["runs"]
    if not isinstance(runs, Mapping) or set(runs.keys()) != {
        "coupled_trunk",
        "free_trunk",
    }:
        raise FixtureSchemaError("runs keys must equal {'coupled_trunk', 'free_trunk'}")
    for name, run in runs.items():
        _validate_run(run, name, time_s.size, topology_joints)
    coupled_angles = {str(angle) for angle in runs["coupled_trunk"]["angles_deg"]}
    free_angles = {str(angle) for angle in runs["free_trunk"]["angles_deg"]}
    if coupled_angles != free_angles:
        raise FixtureSchemaError("runs must expose identical angles_deg channels")
    _validate_traces(payload["traces"], time_s.size)
    return dict(payload)


def _export_traces(
    coupled_run: Mapping[str, Any],
    free_run: Mapping[str, Any],
    n: int,
    precision: int,
    errors: list[float],
) -> list[dict[str, Any]]:
    """Build quantized paired trace channels for coupled and free runs."""
    coupled_traces = coupled_run.get("traces") or {}
    free_traces = free_run.get("traces") or {}
    if set(coupled_traces.keys()) != set(free_traces.keys()):
        raise FixtureSchemaError(
            "coupled and free runs must expose identical trace channels"
        )
    traces: list[dict[str, Any]] = []
    for channel in coupled_traces:
        c_arr = _finite_array(coupled_traces[channel], f"traces.{channel}")
        f_arr = _finite_array(free_traces[channel], f"traces.{channel}")
        if c_arr.shape != (n,) or f_arr.shape != (n,):
            raise FixtureSchemaError(f"traces.{channel} must have length {n}")
        traces.append(
            {
                "id": str(channel),
                "label": str(channel).replace("_", " ").title(),
                "unit": _unit_for(str(channel)),
                "coupled_trunk": _rounded_series(c_arr, precision, errors),
                "free_trunk": _rounded_series(f_arr, precision, errors),
            }
        )
    return traces


def export_affinedrift_fixture(
    coupled_run: Mapping[str, Any],
    free_run: Mapping[str, Any],
    *,
    output_path: Path,
    source_commit_sha: str,
    precision: int = 4,
    exported_at_utc: str | None = None,
    fixture_id: str = "affinedrift-pilot-001",
) -> ExportReceipt:
    """Export two impact-aligned runs to the allowlisted fixture (fail-closed)."""
    if (
        isinstance(precision, bool)
        or not isinstance(precision, int)
        or not 2 <= precision <= 6
    ):
        raise FixtureSchemaError("precision must be an int with 2 <= precision <= 6")
    if not isinstance(source_commit_sha, str) or not _SHA_RE.fullmatch(
        source_commit_sha
    ):
        raise FixtureSchemaError("source_commit_sha must be 40 lowercase hex chars")
    _check_forbidden(coupled_run, "coupled_run")
    _check_forbidden(free_run, "free_run")

    c_time, c_tos, c_imp = _run_frames(coupled_run, "coupled_run")
    f_time, f_tos, f_imp = _run_frames(free_run, "free_run")
    if c_time.size != f_time.size or not np.allclose(
        c_time, f_time, atol=_TIME_TOL_S, rtol=0.0
    ):
        raise FixtureSchemaError(
            "run time grids must match within 1e-6 s after alignment"
        )
    if (c_tos, c_imp) != (f_tos, f_imp):
        raise FixtureSchemaError("runs must share identical tos_index and impact_index")

    errors: list[float] = []
    n = int(c_time.size)
    traces = _export_traces(coupled_run, free_run, n, precision, errors)

    joints = sorted(str(j) for j in coupled_run["joints_2d"])
    if joints != sorted(str(j) for j in free_run["joints_2d"]):
        raise FixtureSchemaError("runs must expose identical joint sets")
    coupled_angles = {str(angle) for angle in coupled_run["angles_deg"]}
    free_angles = {str(angle) for angle in free_run["angles_deg"]}
    if coupled_angles != free_angles:
        raise FixtureSchemaError("runs must expose identical angle channels")
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "fixture_id": fixture_id,
            "source_commit_sha": source_commit_sha,
            "exported_at_utc": exported_at_utc
            or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "precision_decimals": precision,
            "angle_unit": "deg",
        },
        "events": {"tos_index": c_tos, "impact_index": c_imp},
        "skeleton_topology": {
            "joints": joints,
            "bones": [[i, i + 1] for i in range(len(joints) - 1)],
        },
        "time_s": _rounded_series(c_time, precision, errors),
        "runs": {
            "coupled_trunk": _export_run(
                coupled_run, "coupled_run", n, precision, errors
            ),
            "free_trunk": _export_run(free_run, "free_run", n, precision, errors),
        },
        "traces": traces,
    }
    validate_affinedrift_fixture(payload)
    raw_bytes = json.dumps(
        payload, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    if len(raw_bytes) >= MAX_FIXTURE_BYTES:
        raise FixtureSizeExceededError(
            "fixture payload meets or exceeds 300 KB ceiling"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(raw_bytes)
    return ExportReceipt(
        byte_size=len(raw_bytes),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
        max_quantization_error=max(errors, default=0.0),
        frame_count=n,
    )
