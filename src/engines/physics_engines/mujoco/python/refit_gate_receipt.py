"""Receipt sealing, recomputation verification, and verified MP4 gate (Refs #17860).

Provides the hash-bound receipt verification, kinematic error/event recomputation,
diagnostic watermark stamping, and path-confined verified MP4 render gate used by
``refit_kinematic_gate``.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.engines.physics_engines.mujoco.python.skinned_arm_refit import (
    _arm_indices,
    _Model,
)
from src.shared.python.contracts import ContractViolationError
from src.shared.python.core.handedness import lead_side, subject_handedness, trail_side
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
    wrist_joints_in_club_m,
)
from src.shared.python.motion_matching.full_body_spec import canonical_sha256

Array = NDArray[np.float64]

SCHEMA_VERSION = "refit-kinematic-gate/1"
CLOSURE_TOL_MM = 2.0
CLUB_CARRY_TOL_MM = 2.0
REQUIRED_EVENTS: tuple[str, ...] = ("takeaway", "lead_arm_parallel", "top", "impact")
_SEAL_KEY = "receipt_sha256"
_SR = "solid_reference:GolfSwing3D_Kinetic"
_PELVIS = f"{_SR}/Hips and Torso Inputs/LowerTorso"
_FOREARMS = {
    "L": f"{_SR}/Left Forearm/LLowerForearm",
    "R": f"{_SR}/Right Forearm/RLowerForearm",
}
_THANDS = {"L": f"{_SR}/Grip/LHandStandoff", "R": f"{_SR}/Grip/RHandStandoff"}
#: Hard anatomical ceilings so no tolerance config can admit a collapsed arm.
_HARD_CAPS: dict[str, float] = {
    "max_shoulder_center_mm": 85.0,
    "max_elbow_center_mm": 135.0,
    "max_wrist_center_mm": 4.0,
    "max_forearm_hand_deg": 35.0,
    "max_trail_elbow_swivel_deg": 20.0,
    "max_joint_vel_jump_deg_s": 1000.0,
}
FROZEN_TOLERANCES_SOURCE = "frozen_measured_canonical_v2"
REPEATABILITY_TOLERANCES_SOURCE = "canonical_replay_repeatability_v3"
_ALLOWED_TOLERANCE_SOURCES: frozenset[str] = frozenset(
    {FROZEN_TOLERANCES_SOURCE, REPEATABILITY_TOLERANCES_SOURCE}
)
#: Measured canonical swing baseline (driver_v2_bundle.npz[::50], dt_s=0.05)
#: justifying each frozen limit independently of any gated candidate.
FROZEN_CANONICAL_MEASUREMENTS: dict[str, float] = {
    "max_shoulder_center_mm": 84.052,
    "max_elbow_center_mm": 126.407,
    "max_wrist_center_mm": 0.0001,
    "max_forearm_hand_deg": 28.787,
    "max_trail_elbow_swivel_deg": 13.607,
    "max_joint_vel_jump_deg_s": 790.562,
}
FROZEN_DEFAULT_TOLERANCES: dict[str, float] = {
    "max_shoulder_center_mm": 85.0,
    "max_elbow_center_mm": 130.0,
    "max_wrist_center_mm": 3.0,
    "max_forearm_hand_deg": 32.0,
    "max_trail_elbow_swivel_deg": 15.0,
    "max_joint_vel_jump_deg_s": 850.0,
}
_ERR_SPECS: tuple[tuple[str, str, float], ...] = (
    ("max_shoulder_center_mm", "sh", 5.0),
    ("max_elbow_center_mm", "el", 5.0),
    ("max_wrist_center_mm", "wr", 2.0),
    ("max_forearm_hand_deg", "fh", 2.0),
    ("max_trail_elbow_swivel_deg", "sw", 2.0),
)
_ERR_TOL_KEYS: dict[str, str] = {
    "sh": "max_shoulder_center_mm",
    "el": "max_elbow_center_mm",
    "wr": "max_wrist_center_mm",
    "fh": "max_forearm_hand_deg",
    "sw": "max_trail_elbow_swivel_deg",
}


class RefitGateError(ContractViolationError):
    """Raised when a refit or receipt violates the fail-closed kinematic gate."""

    def __init__(self, message: str, receipt: dict[str, Any] | None = None) -> None:
        super().__init__("post-condition", message)
        self.receipt = receipt


@dataclass(frozen=True)
class CanonicalReference:
    """Canonical baseline inputs required to recompute receipt metrics."""

    spec: Mapping[str, Any]
    trajectory_q: NDArray[Any]
    dt_s: float


def _coerce_finite(value: Any, name: str) -> float:
    """Finite-real coercion rejecting bools, wrong types, overflow, NaN/inf."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.number)
    ):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    try:
        out = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be finite, got {value!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.number)
    ):
        raise RefitGateError(f"{name} must be a finite real number")
    try:
        out = float(value)
    except (OverflowError, ValueError) as exc:
        raise RefitGateError(f"{name} must be finite") from exc
    if not math.isfinite(out):
        raise RefitGateError(f"{name} must be finite")
    return out


def shaft_config_of(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return canonical shaft configuration dictionary for ``spec``."""
    shaft = (spec.get("club") or {}).get("shaft")
    return dict(shaft) if isinstance(shaft, Mapping) else {"model": "rigid"}


def trajectory_sha256(q: NDArray[Any]) -> str:
    """SHA-256 of float64 C-contiguous trajectory shape and bytes."""
    raw = np.asarray(q)
    if raw.dtype == bool or raw.dtype == object:
        raise ValueError("trajectory must be a numeric array, not bool/object")
    arr = np.ascontiguousarray(raw, dtype=np.float64)
    arr = np.where(arr == 0.0, 0.0, arr)  # normalize -0.0 -> 0.0 before hashing
    if arr.ndim != 2 or arr.shape[0] < 2 or not np.isfinite(arr).all():
        raise ValueError("trajectory must be a finite 2D array with >= 2 frames")
    h = hashlib.sha256(f"{arr.shape[0]}x{arr.shape[1]}:".encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _check_jsonable(value: Any, depth: int, seen: set[int]) -> None:
    if depth > 32:
        raise ValueError("receipt nesting exceeds depth limit")
    if isinstance(value, Mapping):
        if id(value) in seen:
            raise ValueError("receipt contains a mapping cycle")
        seen.add(id(value))
        for item in value.values():
            _check_jsonable(item, depth + 1, seen)
        seen.discard(id(value))
    elif isinstance(value, (list, tuple)):
        if id(value) in seen:
            raise ValueError("receipt contains a sequence cycle")
        seen.add(id(value))
        for item in value:
            _check_jsonable(item, depth + 1, seen)
        seen.discard(id(value))


def _seal_receipt(payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != _SEAL_KEY}
    _check_jsonable(body, 0, set())
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _frame_kinematics(
    model: _Model, q: Array, handedness: str
) -> tuple[dict[str, Array], dict[str, Array], Array, Array, Array]:
    model.pose(q)
    pb = model.data.body(_PELVIS)
    rp, pp = np.array(pb.xmat).reshape(3, 3), np.array(pb.xpos)
    centers = {
        f"{s}_{p}": rp.T @ (np.array(model.data.joint(f"{s}{j}").xanchor) - pp)
        for s in ("L", "R")
        for p, j in (("sh", "SInputX"), ("el", "EInput"), ("wr", "WInputX"))
    }
    rc, _ = model.club_frame()
    lp, tp = lead_side(handedness), trail_side(handedness)
    rlf = np.array(model.data.body(_FOREARMS[lp]).xmat).reshape(3, 3)
    rtf = np.array(model.data.body(_FOREARMS[tp]).xmat).reshape(3, 3)
    rth = np.array(model.data.body(_THANDS[tp]).xmat).reshape(3, 3)
    fh: dict[str, Array] = {
        lp: np.asarray(rlf.T @ rc, float),
        tp: np.asarray(rtf.T @ rth, float),
    }
    sh, el, wr = centers[f"{tp}_sh"], centers[f"{tp}_el"], centers[f"{tp}_wr"]
    ax = (wr - sh) / max(float(np.linalg.norm(wr - sh)), 1e-9)
    proj = (el - sh) - float(np.dot(el - sh, ax)) * ax
    return centers, fh, proj / max(float(np.linalg.norm(proj)), 1e-9), rc, rp


def detect_swing_events(
    spec: Mapping[str, Any], q: Array, dt_s: float
) -> dict[str, int]:
    """Detect takeaway, lead_arm_parallel, top (club omega reversal), and impact."""
    dt = _coerce_finite(dt_s, "dt_s")
    if not dt > 0.0:
        raise ValueError(f"dt_s must be positive, got {dt}")
    if len(q) < 2:
        raise ValueError("q must contain at least 2 frames")
    lp, model, n = lead_side(subject_handedness(spec)), _Model(spec), len(q)
    crot, hpos, lw, ls = (
        np.empty((n, 3, 3)),
        np.empty((n, 3)),
        np.empty((n, 3)),
        np.empty((n, 3)),
    )
    head_local = np.array([0.0, 0.0, 0.064])
    for i, row in enumerate(q):
        model.pose(row)
        rc, pc = model.club_frame()
        crot[i], hpos[i] = rc, pc + rc @ head_local
        lw[i], ls[i] = (
            model.data.joint(f"{lp}WInputX").xanchor,
            model.data.joint(f"{lp}SInputX").xanchor,
        )
    impact = int(np.argmax(np.linalg.norm(np.diff(hpos, axis=0) / dt, axis=1)))
    moved = np.flatnonzero(np.linalg.norm(lw - lw[0], axis=1) > 0.02)
    takeaway = int(moved[0]) if len(moved) else 0
    omega = np.array(
        [
            Rotation.from_matrix(crot[i + 1] @ crot[i].T).as_rotvec() / dt
            for i in range(n - 1)
        ]
    )
    di = max(0, min(impact - 1, len(omega) - 1))
    dax = omega[di] / max(float(np.linalg.norm(omega[di])), 1e-9)
    neg = np.flatnonzero((omega @ dax)[: max(1, impact)] < 0.0)
    top = max(
        takeaway,
        min(
            int(neg[-1] + 1) if len(neg) else max(takeaway, impact // 2),
            max(takeaway, impact),
        ),
    )
    arm = lw - ls
    arm_z = arm[:, 2] / np.maximum(np.linalg.norm(arm, axis=1), 1e-9)
    lap = takeaway + int(np.argmin(np.abs(arm_z[takeaway : top + 1])))
    return {
        "takeaway": takeaway,
        "lead_arm_parallel": lap,
        "top": top,
        "impact": impact,
    }


def _per_frame_errors(
    spec_from: Mapping[str, Any],
    q_canon: Array,
    spec_to: Mapping[str, Any],
    q_refit: Array,
    dt_s: float,
) -> tuple[dict[str, Array], float]:
    h = subject_handedness(spec_to)
    lp, tp = lead_side(h), trail_side(h)
    wf, wt = wrist_joints_in_club_m(spec_from), wrist_joints_in_club_m(spec_to)
    dw = {lp: wt["lead"] - wf["lead"], tp: wt["trail"] - wf["trail"]}
    mc, mr, n = _Model(spec_from), _Model(spec_to), len(q_canon)
    errs: dict[str, Array] = {
        k: np.zeros(n, dtype=np.float64) for k in ("sh", "el", "wr", "fh", "sw")
    }
    for i in range(n):
        cc, fhc, swc, rcc, rp = _frame_kinematics(mc, q_canon[i], h)
        cr, fhr, swr, _, _ = _frame_kinematics(mr, q_refit[i], h)
        for s in ("L", "R"):
            errs["sh"][i] = max(
                errs["sh"][i],
                float(np.linalg.norm(cr[f"{s}_sh"] - cc[f"{s}_sh"]) * 1e3),
            )
            errs["el"][i] = max(
                errs["el"][i],
                float(np.linalg.norm(cr[f"{s}_el"] - cc[f"{s}_el"]) * 1e3),
            )
            exp_wr = cc[f"{s}_wr"] + rp.T @ (rcc @ dw[s])
            errs["wr"][i] = max(
                errs["wr"][i], float(np.linalg.norm(cr[f"{s}_wr"] - exp_wr) * 1e3)
            )
            deg = float(
                np.degrees(
                    np.linalg.norm(Rotation.from_matrix(fhc[s].T @ fhr[s]).as_rotvec())
                )
            )
            errs["fh"][i] = max(errs["fh"][i], deg)
        errs["sw"][i] = float(
            np.degrees(np.arccos(np.clip(float(swc @ swr), -1.0, 1.0)))
        )
    arms = _arm_indices(list(spec_to["coordinate_order"]))
    vj = float(
        np.max(
            np.abs(
                np.degrees(np.diff(q_refit[:, arms] - q_canon[:, arms], axis=0)) / dt_s
            )
        )
    )
    return errs, vj


def _check_gate_values(
    metrics: Mapping[str, float], tol: Mapping[str, float]
) -> list[str]:
    failures: list[str] = []
    clos = metrics["max_closure_refit_mm"]
    if not math.isfinite(clos) or clos < 0.0 or clos > CLOSURE_TOL_MM:
        failures.append(f"closure {clos:.3f} outside [0, {CLOSURE_TOL_MM}] mm")
    carry = metrics["max_club_carry_mm"]
    if not math.isfinite(carry) or carry < 0.0 or carry > CLUB_CARRY_TOL_MM:
        failures.append(f"club_carry {carry:.3f} outside [0, {CLUB_CARRY_TOL_MM}] mm")
    for key, cap in _HARD_CAPS.items():
        lim, val = tol[key], metrics[key]
        if (
            not (math.isfinite(lim) and 0.0 < lim <= cap)
            or not math.isfinite(val)
            or val < 0.0
            or val > lim
        ):
            failures.append(f"{key} {val:.3f} outside [0, {lim:.3f}]")
    return failures


def _rel_close(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= 1e-6 * max(1.0, abs(actual), abs(expected))


def _recompute_closure_carry_mm(
    canonical_spec: Mapping[str, Any],
    canonical_q: Array,
    model_spec: Mapping[str, Any],
    trajectory_q: Array,
) -> tuple[Array, Array]:
    src, tgt = _Model(canonical_spec), _Model(model_spec)
    carry = np.empty(len(trajectory_q), dtype=np.float64)
    closure = np.empty(len(trajectory_q), dtype=np.float64)
    for i in range(len(trajectory_q)):
        src.pose(canonical_q[i])
        _, club_origin = src.club_frame()
        tgt.pose(trajectory_q[i])
        _, target_origin = tgt.club_frame()
        gap, _ = tgt.closure()
        carry[i] = float(np.linalg.norm(target_origin - club_origin) * 1e3)
        closure[i] = float(np.linalg.norm(gap) * 1e3)
    return carry, closure


def _validate_receipt_envelope(
    receipt: Mapping[str, Any],
    model_spec: Mapping[str, Any],
    trajectory_q: NDArray[Any],
    shaft_config: Mapping[str, Any] | None,
) -> None:
    if (
        not isinstance(receipt, Mapping)
        or receipt.get("schema_version") != SCHEMA_VERSION
    ):
        raise RefitGateError("invalid receipt mapping or schema_version")
    seal = receipt.get(_SEAL_KEY)
    try:
        expected_seal = _seal_receipt(receipt)
    except (ValueError, TypeError) as exc:
        raise RefitGateError("receipt is not sealable") from exc
    if not isinstance(seal, str) or not hmac.compare_digest(seal, expected_seal):
        raise RefitGateError("receipt_sha256 seal mismatch")
    shaft = shaft_config_of(model_spec) if shaft_config is None else dict(shaft_config)
    try:
        traj_hash = trajectory_sha256(trajectory_q)
    except ValueError as exc:
        raise RefitGateError(str(exc)) from exc
    expected = {
        "model_sha256": canonical_sha256(model_spec),
        "trajectory_sha256": traj_hash,
        "shaft_config_sha256": canonical_sha256(shaft),
    }
    for key, digest in expected.items():
        if receipt.get(key) != digest:
            raise RefitGateError(f"{key} mismatch: receipt does not match inputs")
    if receipt.get("passed") is not True or receipt.get("failures"):
        raise RefitGateError("receipt did not pass kinematic gate")


def _validate_tolerances_contract(receipt: Mapping[str, Any]) -> dict[str, float]:
    source = receipt.get("tolerances_source")
    if not isinstance(source, str) or source not in _ALLOWED_TOLERANCE_SOURCES:
        raise RefitGateError(
            f"tolerances_source {source!r} is not an allowed verified source"
        )
    tol = receipt.get("tolerances")
    meas = receipt.get("tolerances_measurements")
    if not isinstance(tol, Mapping):
        raise RefitGateError("receipt missing tolerances mapping")
    if not isinstance(meas, Mapping):
        raise RefitGateError("receipt missing tolerances_measurements mapping")
    tols: dict[str, float] = {}
    for key in _HARD_CAPS:
        lim = _finite_real(tol.get(key), f"tolerances.{key}")
        mval = _finite_real(meas.get(key), f"tolerances_measurements.{key}")
        frozen_lim = FROZEN_DEFAULT_TOLERANCES[key]
        if not (0.0 < lim <= frozen_lim):
            raise RefitGateError(
                f"tolerances.{key} ({lim}) exceeds frozen limit ({frozen_lim})"
            )
        if mval < 0.0 or mval > lim:
            raise RefitGateError(
                f"tolerances_measurements.{key} ({mval}) outside [0, {lim}]"
            )
        if source == FROZEN_TOLERANCES_SOURCE:
            if not _rel_close(lim, frozen_lim):
                raise RefitGateError(
                    f"tolerances.{key} ({lim}) mismatches frozen limit ({frozen_lim})"
                )
            if not _rel_close(mval, FROZEN_CANONICAL_MEASUREMENTS[key]):
                raise RefitGateError(
                    f"tolerances_measurements.{key} mismatches frozen baseline"
                )
        tols[key] = lim
    return tols


def _validate_receipt_metrics_and_events(
    receipt: Mapping[str, Any],
) -> tuple[dict[str, float], Mapping[str, Any]]:
    tols = _validate_tolerances_contract(receipt)
    events = receipt.get("events")
    if not isinstance(events, Mapping) or set(events) != set(REQUIRED_EVENTS):
        raise RefitGateError("receipt missing required events")
    metrics = {
        k: _finite_real(receipt.get(k), k)
        for k in ("max_closure_refit_mm", "max_club_carry_mm", *_HARD_CAPS)
    }
    failures = _check_gate_values(metrics, tols)
    if failures:
        raise RefitGateError("Receipt gate violation: " + "; ".join(failures))
    for name in REQUIRED_EVENTS:
        ev = events[name]
        if not isinstance(ev, Mapping):
            raise RefitGateError(f"event {name} failed 2.0 mm gate")
        ev_clos = _finite_real(ev.get("closure_mm"), f"{name}.closure_mm")
        ev_carry = _finite_real(ev.get("club_carry_mm"), f"{name}.club_carry_mm")
        if (
            ev_clos < 0.0
            or ev_clos > CLOSURE_TOL_MM
            or ev_clos > metrics["max_closure_refit_mm"] + 1e-9
            or ev_carry < 0.0
            or ev_carry > CLUB_CARRY_TOL_MM
            or ev_carry > metrics["max_club_carry_mm"] + 1e-9
        ):
            raise RefitGateError(f"event {name} failed 2.0 mm gate")
        for short, tol_key in _ERR_TOL_KEYS.items():
            val = _finite_real(ev.get(short), f"{name}.{short}")
            if val < 0.0 or val > tols[tol_key] or val > metrics[tol_key] + 1e-9:
                raise RefitGateError(f"event {name}.{short} exceeds tolerance")
    return metrics, events


def _recompute_and_compare_receipt(
    receipt: Mapping[str, Any],
    model_spec: Mapping[str, Any],
    trajectory_q: NDArray[Any],
    canonical: CanonicalReference,
    metrics: Mapping[str, float],
    events: Mapping[str, Any],
) -> None:
    dt = _finite_real(canonical.dt_s, "dt_s")
    if not dt > 0.0:
        raise RefitGateError("dt_s must be positive")
    receipt_dt = _finite_real(receipt.get("dt_s"), "receipt dt_s")
    if not _rel_close(receipt_dt, dt):
        raise RefitGateError("dt_s mismatch: receipt does not match inputs")
    try:
        canon_hash = trajectory_sha256(canonical.trajectory_q)
    except ValueError as exc:
        raise RefitGateError(str(exc)) from exc
    if receipt.get("canonical_trajectory_sha256") != canon_hash:
        raise RefitGateError("canonical_trajectory_sha256 mismatch")
    if receipt.get("canonical_model_sha256") != canonical_sha256(canonical.spec):
        raise RefitGateError("canonical_model_sha256 mismatch")
    q_canon = np.asarray(canonical.trajectory_q, dtype=np.float64)
    q_traj = np.asarray(trajectory_q, dtype=np.float64)
    if q_canon.ndim != 2 or q_traj.ndim != 2 or len(q_canon) != len(q_traj):
        raise RefitGateError("canonical and refit trajectories must align in frames")
    carry_mm, closure_mm = _recompute_closure_carry_mm(
        canonical.spec, q_canon, model_spec, q_traj
    )
    errs, vel_jump = _per_frame_errors(canonical.spec, q_canon, model_spec, q_traj, dt)
    recomputed = {
        "max_closure_refit_mm": float(closure_mm.max()),
        "max_club_carry_mm": float(carry_mm.max()),
        **{name: float(errs[k].max()) for name, k, _ in _ERR_SPECS},
        "max_joint_vel_jump_deg_s": float(vel_jump),
    }
    for key, value in recomputed.items():
        if not _rel_close(metrics[key], value):
            raise RefitGateError(
                f"{key} recomputation mismatch: receipt {metrics[key]:.6f} "
                f"vs recomputed {value:.6f}"
            )
    detected = detect_swing_events(canonical.spec, q_canon, dt)
    for name in REQUIRED_EVENTS:
        ev, idx = events[name], detected[name]
        ev_frame = ev.get("frame")
        if (
            isinstance(ev_frame, bool)
            or ev_frame != idx
            or not _rel_close(
                _finite_real(ev.get("time_s"), f"{name}.time_s"), idx * dt
            )
        ):
            raise RefitGateError(f"event {name} frame/time recomputation mismatch")
        pairs = (
            ("closure_mm", float(closure_mm[idx])),
            ("club_carry_mm", float(carry_mm[idx])),
            *[(k, float(errs[k][idx])) for k in errs],
        )
        for field, value in pairs:
            got = _finite_real(ev.get(field), f"{name}.{field}")
            if not _rel_close(got, value):
                raise RefitGateError(
                    f"event {name}.{field} recomputation mismatch: "
                    f"receipt {got:.6f} vs recomputed {value:.6f}"
                )


def verify_refit_receipt(
    receipt: Mapping[str, Any],
    *,
    model_spec: Mapping[str, Any],
    trajectory_q: NDArray[Any],
    shaft_config: Mapping[str, Any] | None = None,
    canonical_spec: Mapping[str, Any] | None = None,
    canonical_q: NDArray[Any] | None = None,
    dt_s: float | None = None,
) -> None:
    """Verify receipt by recomputing every metric from the bound inputs.

    The unkeyed seal alone is forgeable, so verification recomputes closure,
    club carry, kinematic errors, velocity jump, and event frames from
    ``canonical_spec``/``canonical_q``/``trajectory_q`` and compares them
    (relative tolerance) with the receipt. NO override flag; raise on failure.
    """
    _validate_receipt_envelope(receipt, model_spec, trajectory_q, shaft_config)
    metrics, events = _validate_receipt_metrics_and_events(receipt)
    if canonical_spec is None or canonical_q is None or dt_s is None:
        raise RefitGateError(
            "recomputation inputs required: canonical_spec, canonical_q, dt_s"
        )
    canonical = CanonicalReference(
        spec=canonical_spec, trajectory_q=canonical_q, dt_s=dt_s
    )
    _recompute_and_compare_receipt(
        receipt, model_spec, trajectory_q, canonical, metrics, events
    )


def diagnostic_watermark_stamp(
    receipt: Mapping[str, Any],
    *,
    model_spec: Mapping[str, Any] | None = None,
    trajectory_q: NDArray[Any] | None = None,
    canonical: CanonicalReference | None = None,
    shaft_config: Mapping[str, Any] | None = None,
) -> str:
    """Format watermark stamp; emit ``verified`` only after bound verification."""
    clos = _finite_real(receipt.get("max_closure_refit_mm"), "max_closure_refit_mm")
    carry = _finite_real(receipt.get("max_club_carry_mm"), "max_club_carry_mm")
    if clos < 0.0 or carry < 0.0:
        raise RefitGateError("closure/carry metrics must be non-negative")
    verified = False
    if model_spec is not None and trajectory_q is not None and canonical is not None:
        try:
            verify_refit_receipt(
                receipt,
                model_spec=model_spec,
                trajectory_q=trajectory_q,
                shaft_config=shaft_config,
                canonical_spec=canonical.spec,
                canonical_q=canonical.trajectory_q,
                dt_s=canonical.dt_s,
            )
            verified = True
        except (ValueError, TypeError, RefitGateError):
            verified = False
    tag = "verified" if verified else "WIP / diagnostic"
    return f"{tag} | max_closure_refit_mm={clos:.3f} | max_club_carry_mm={carry:.3f}"


def render_verified_preview_mp4(
    model_spec: Mapping[str, Any],
    trajectory_q: NDArray[Any],
    output_mp4: Path,
    receipt: Mapping[str, Any],
    *,
    encode_fn: Callable[[Path, Array], Any],
    canonical: CanonicalReference | None = None,
    shaft_config: Mapping[str, Any] | None = None,
    allowed_root: Path | None = None,
) -> Path:
    """Refuse to encode verified MP4 without a valid hash-bound passing receipt."""
    if "\x00" in str(output_mp4):
        raise ValueError("output_mp4 must not contain NUL bytes")
    out = Path(output_mp4)
    if ".." in out.parts:
        raise ValueError("output_mp4 must not contain parent traversal ('..')")
    if out.suffix.lower() != ".mp4":
        raise ValueError("output_mp4 must have a .mp4 suffix")
    if out.exists() and out.is_dir():
        raise ValueError("output_mp4 must not be an existing directory")
    verify_refit_receipt(
        receipt,
        model_spec=model_spec,
        trajectory_q=trajectory_q,
        shaft_config=shaft_config,
        canonical_spec=None if canonical is None else canonical.spec,
        canonical_q=None if canonical is None else canonical.trajectory_q,
        dt_s=None if canonical is None else canonical.dt_s,
    )
    if allowed_root is not None:
        root = Path(allowed_root).resolve()
        if not out.resolve().is_relative_to(root):
            raise RefitGateError("output_mp4 escapes allowed_root")
    out.parent.mkdir(parents=True, exist_ok=True)
    encode_fn(out, np.asarray(trajectory_q, dtype=np.float64))
    return out
