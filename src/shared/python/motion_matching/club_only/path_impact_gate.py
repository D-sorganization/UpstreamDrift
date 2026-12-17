"""Club-path continuity and impact-frame tolerance gate (#15787, slice 4).

Fixed tolerances (no tolerance argument), bool/NaN/inf rejected before conversion,
workbook lookups confined to ``CAPTURE_DATA_DIR``, receipt without raw paths.
"""

from __future__ import annotations

import hashlib
import math
import numbers
import os
from collections.abc import Mapping
from dataclasses import astuple, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

PATH_IMPACT_GATE_SCHEMA = "club-path-impact-gate/1.0.0"

_UNIT_QUATERNION_ATOL = 1e-6


@dataclass(frozen=True)
class GateTolerances:
    """Fixed gate tolerances; constructing one with other values is an error."""

    velocity_jump_m_s: float = 8.0  # per-frame change of finite-difference velocity
    rotation_jump_rad_s: float = 80.0  # per-frame change of angular speed
    impact_time_s: float = 0.0025  # about half a sample at the native 240 Hz clock
    impact_position_m: float = 0.02
    impact_orientation_rad: float = 0.05
    impact_speed_m_s: float = 1.5

    def __post_init__(self) -> None:
        if astuple(self) != tuple(f.default for f in fields(self)):
            raise ValueError("gate tolerances are fixed and cannot be changed")


GATE_TOLERANCES = GateTolerances()


def _contains_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        return value.dtype.kind == "b" or (
            value.dtype.kind == "O" and any(_contains_bool(e) for e in value.flat)
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_bool(e) for e in value)
    return False


def _array(name: str, value: Any, tail: tuple[int, ...]) -> np.ndarray:
    if _contains_bool(value):
        raise TypeError(f"{name} must not contain bool values")
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise TypeError(f"{name} must be numeric")
    arr = raw.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    if arr.shape[arr.ndim - len(tail) if tail else arr.ndim :] != tail:
        raise ValueError(f"{name} must end with shape {tail}")
    return arr


def _scalar(name: str, value: Any) -> float:
    return float(_array(name, value, ()))


def _unit(name: str, quat: np.ndarray) -> np.ndarray:
    if not np.allclose(np.linalg.norm(quat, axis=-1), 1.0, atol=_UNIT_QUATERNION_ATOL):
        raise ValueError(f"{name} must be unit quaternions (w, x, y, z)")
    return quat


def _angle(q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
    dot = np.clip(np.abs(np.sum(q_a * q_b, axis=-1)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


@dataclass(frozen=True)
class ImpactTarget:
    """Reference impact frame the retargeted path must reproduce."""

    time_s: Any
    position_m: Any
    orientation_wxyz: Any
    speed_m_s: Any


@dataclass(frozen=True)
class PathImpactGateResult:
    """Gate verdict plus a JSON-safe receipt."""

    passed: bool
    blockers: tuple[str, ...]
    receipt: Mapping[str, Any]


def _resolve_workbook(name: str) -> tuple[str, str]:
    """Return (label, sha256) of a workbook strictly inside ``CAPTURE_DATA_DIR``."""
    base = os.environ.get("CAPTURE_DATA_DIR", "").strip()
    if not base:
        raise ValueError("CAPTURE_DATA_DIR is not set; workbook lookups fail closed")
    bare = isinstance(name, str) and Path(name).name == name and "\\" not in name
    if not bare or name in ("", ".", ".."):
        raise ValueError("workbook name must be a bare file name in CAPTURE_DATA_DIR")
    root = Path(base).resolve()
    target = (root / name).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise ValueError("workbook is not a file inside CAPTURE_DATA_DIR")
    return name, hashlib.sha256(target.read_bytes()).hexdigest()


def _check(name: str, value: float, limit: float) -> dict[str, Any]:
    return {"name": name, "value": value, "limit": limit, "passed": value <= limit}


def evaluate_path_impact_gate(
    times_s: Any,
    positions_m: Any,
    orientations_wxyz: Any,
    *,
    impact_time_s: Any,
    target: ImpactTarget,
    workbook_name: str | None = None,
) -> PathImpactGateResult:
    """Gate a retargeted club path (positions, unit quaternions) against a target."""
    t = _array("times_s", times_s, ())
    pos = _array("positions_m", positions_m, (3,))
    quat = _unit(
        "orientations_wxyz", _array("orientations_wxyz", orientations_wxyz, (4,))
    )
    event_t = _scalar("impact_time_s", impact_time_s)
    ref_t = _scalar("target.time_s", target.time_s)
    ref_speed = _scalar("target.speed_m_s", target.speed_m_s)
    ref_pos = _array("target.position_m", target.position_m, (3,))
    ref_q = _unit(
        "target.orientation_wxyz", _array("target.q", target.orientation_wxyz, (4,))
    )
    if t.ndim != 1 or t.size < 4 or pos.shape[0] != t.size or quat.shape[0] != t.size:
        raise ValueError("path arrays must share one time axis with at least 4 samples")
    dt = np.diff(t)
    if np.any(dt <= 0.0):
        raise ValueError("times_s must be strictly increasing")
    if not t[0] <= event_t <= t[-1]:
        raise ValueError("impact_time_s must lie inside the path time span")

    tol = GATE_TOLERANCES
    vel = np.diff(pos, axis=0) / dt[:, None]
    omega = _angle(quat[:-1], quat[1:]) / dt
    vel_jump = float(np.max(np.linalg.norm(np.diff(vel, axis=0), axis=1)))
    rot_jump = float(np.max(np.abs(np.diff(omega))))

    mid = 0.5 * (t[:-1] + t[1:])
    at_pos = np.array([np.interp(event_t, t, pos[:, k]) for k in range(3)])
    k = int(np.clip(np.searchsorted(t, event_t) - 1, 0, t.size - 2))
    frac = (event_t - t[k]) / dt[k]
    sign = 1.0 if float(np.dot(quat[k], quat[k + 1])) >= 0.0 else -1.0
    at_q = (1 - frac) * quat[k] + frac * sign * quat[k + 1]
    at_q = at_q / np.linalg.norm(at_q)
    at_speed = float(np.interp(event_t, mid, np.linalg.norm(vel, axis=1)))

    checks = [
        _check("velocity_jump", vel_jump, tol.velocity_jump_m_s),
        _check("rotation_jump", rot_jump, tol.rotation_jump_rad_s),
        _check("impact_time", abs(event_t - ref_t), tol.impact_time_s),
        _check(
            "impact_position",
            float(np.linalg.norm(at_pos - ref_pos)),
            tol.impact_position_m,
        ),
        _check(
            "impact_orientation", float(_angle(at_q, ref_q)), tol.impact_orientation_rad
        ),
        _check("impact_speed", abs(at_speed - ref_speed), tol.impact_speed_m_s),
    ]
    blockers = tuple(c["name"] for c in checks if not c["passed"])
    workbook = None
    if workbook_name is not None:
        label, digest = _resolve_workbook(workbook_name)
        workbook = {"label": label, "sha256": digest}
    receipt = {
        "schema": PATH_IMPACT_GATE_SCHEMA,
        "governing_issue": 15787,
        "slice": 4,
        "passed": not blockers,
        "checks": checks,
        "blockers": list(blockers),
        "workbook": workbook,
    }
    return PathImpactGateResult(not blockers, blockers, receipt)
