"""Fail-closed arm/wrist refit and hash-bound kinematic gate (Refs #17860 WP-A).

Diagnoses grip-site frames and wrist neutral axes before modifying shoulder
motion, refits arm coordinates with delta-continuation warm-start regularized
toward the canonical trajectory, and enforces a no-override, hash-bound receipt
gate on closure (<= 2.0 mm), club carry (<= 2.0 mm), pelvis-relative arm
centers, forearm-relative hand orientation, trail-elbow swivel, joint-velocity
continuity, and event-aligned swing phases before verified MP4 encoding.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.engines.physics_engines.mujoco.python.skinned_arm_refit import (
    _arm_indices,
    _free_coordinates,
    _Model,
    _RefitProblem,
    _solve_refit,
)
from src.shared.python.contracts import ContractViolationError
from src.shared.python.core.handedness import lead_side, subject_handedness, trail_side
from src.shared.python.model_appearance.club_assembly import assembly_from_spec
from src.shared.python.model_appearance.hand_spec import spec_grip_pose
from src.shared.python.model_appearance.skinned_club_hands import forearm_reach_m
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
    CONFIGURATION as SKINNED_WRISTS_CONFIG,
)
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
    uses_skinned_hands,
    wrist_joints_in_club_m,
    wrist_zero_to_cuff_deg,
)
from src.shared.python.motion_matching.full_body_spec import canonical_sha256

logger = logging.getLogger(__name__)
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
_ERR_SPECS: tuple[tuple[str, str, float], ...] = (
    ("max_shoulder_center_mm", "sh", 5.0),
    ("max_elbow_center_mm", "el", 5.0),
    ("max_wrist_center_mm", "wr", 2.0),
    ("max_forearm_hand_deg", "fh", 2.0),
    ("max_trail_elbow_swivel_deg", "sw", 2.0),
)


class RefitGateError(ContractViolationError):
    """Raised when a refit or receipt violates the fail-closed kinematic gate."""

    def __init__(self, message: str, receipt: dict[str, Any] | None = None) -> None:
        super().__init__("post-condition", message)
        self.receipt = receipt


@dataclass(frozen=True)
class GripWristDiagnosis:
    """Pre-refit diagnosis of grip-site frames and wrist neutral axes."""

    lead_wrist_shift_mm: float
    trail_wrist_shift_mm: float
    closure_site_shift_mm: float
    closure_site_turn_deg: float
    wrist_zero_to_cuff_deg: dict[str, float]
    has_skinned_hand_wrists: bool


@dataclass(frozen=True)
class CanonicalRefitConfig:
    """Regularized warm-start tuning (no unconstrained/free arm solve)."""

    stay_weight: float = 1.5
    scapula_stay_weight: float = 20.0
    twist_weight: float = 3.0
    continuity_weight: float = 2.5
    alignment_weight: float = 0.0
    dt_s: float = 0.002

    def __post_init__(self) -> None:
        pos = (
            "stay_weight",
            "scapula_stay_weight",
            "twist_weight",
            "continuity_weight",
            "dt_s",
        )
        for name in pos:
            val = float(getattr(self, name))
            if not (math.isfinite(val) and val > 0.0):
                raise ValueError(f"{name} must be finite and positive, got {val}")
        if not (math.isfinite(self.alignment_weight) and self.alignment_weight >= 0.0):
            raise ValueError("alignment_weight must be finite and non-negative")


@dataclass(frozen=True)
class KinematicGateTolerances:
    """Repeatability-derived kinematic limits plus fixed 2.0 mm closure/carry."""

    max_shoulder_center_mm: float = 80.0
    max_elbow_center_mm: float = 130.0
    max_wrist_center_mm: float = 3.0
    max_forearm_hand_deg: float = 32.0
    max_trail_elbow_swivel_deg: float = 15.0
    max_joint_vel_jump_deg_s: float = 850.0
    source: str = "canonical_replay_repeatability"

    def __post_init__(self) -> None:
        for key, cap in _HARD_CAPS.items():
            val = float(getattr(self, key))
            if not (math.isfinite(val) and 0.0 < val <= cap):
                raise ValueError(f"{key}={val} must lie in (0, {cap}]")


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.number)
    ):
        raise RefitGateError(f"{name} must be a finite real number")
    out = float(value)
    if not math.isfinite(out):
        raise RefitGateError(f"{name} must be finite")
    return out


def shaft_config_of(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return canonical shaft configuration dictionary for ``spec``."""
    shaft = (spec.get("club") or {}).get("shaft")
    return dict(shaft) if isinstance(shaft, Mapping) else {"model": "rigid"}


def trajectory_sha256(q: NDArray[Any]) -> str:
    """SHA-256 of float64 C-contiguous trajectory shape and bytes."""
    arr = np.ascontiguousarray(q, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2 or not np.isfinite(arr).all():
        raise ValueError("trajectory must be a finite 2D array with >= 2 frames")
    h = hashlib.sha256(f"{arr.shape[0]}x{arr.shape[1]}:".encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _seal_receipt(payload: Mapping[str, Any]) -> str:
    body = {k: v for k, v in payload.items() if k != _SEAL_KEY}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def diagnose_grip_and_wrist_axes(
    spec_from: Mapping[str, Any], spec_to: Mapping[str, Any]
) -> GripWristDiagnosis:
    """Diagnose grip-site frames and wrist neutral axes before shoulder refit."""
    wf, wt = wrist_joints_in_club_m(spec_from), wrist_joints_in_club_m(spec_to)
    pa0 = np.asarray(spec_from["closure"]["placement_a"], dtype=float)
    pa1 = np.asarray(spec_to["closure"]["placement_a"], dtype=float)
    drot = Rotation.from_matrix(pa0[:3, :3].T @ pa1[:3, :3]).as_rotvec()
    rev = spec_to.get("spec_revision") or {}
    skinned = uses_skinned_hands(spec_to)
    has_rev = (
        skinned
        and isinstance(rev, Mapping)
        and rev.get("configuration") == SKINNED_WRISTS_CONFIG
    )
    zero = wrist_zero_to_cuff_deg(spec_to) if skinned else {"lead": 0.0, "trail": 0.0}
    return GripWristDiagnosis(
        lead_wrist_shift_mm=float(np.linalg.norm(wt["lead"] - wf["lead"]) * 1e3),
        trail_wrist_shift_mm=float(np.linalg.norm(wt["trail"] - wf["trail"]) * 1e3),
        closure_site_shift_mm=float(np.linalg.norm(pa1[:3, 3] - pa0[:3, 3]) * 1e3),
        closure_site_turn_deg=float(np.degrees(np.linalg.norm(drot))),
        wrist_zero_to_cuff_deg={k: float(v) for k, v in zero.items()},
        has_skinned_hand_wrists=has_rev,
    )


def refit_swing_canonical_warm_start(
    spec_from: Mapping[str, Any],
    spec_to: Mapping[str, Any],
    q_canonical: NDArray[Any],
    *,
    config: CanonicalRefitConfig | None = None,
    start_offset_rad: float = 0.0,
) -> tuple[Array, Array, Array, GripWristDiagnosis]:
    """Warm-started, canonical-regularized refit returning (q, carry_mm, closure_mm, diag)."""
    cfg = config or CanonicalRefitConfig()
    q_in = np.asarray(q_canonical, dtype=np.float64)
    order = list(spec_to["coordinate_order"])
    if list(spec_from["coordinate_order"]) != order:
        raise ValueError("spec_from and spec_to must share coordinate_order")
    if (
        q_in.ndim != 2
        or q_in.shape[0] < 2
        or q_in.shape[1] != len(order)
        or not np.isfinite(q_in).all()
    ):
        raise ValueError(f"q_canonical must be finite (N>=2, {len(order)})")
    diag = diagnose_grip_and_wrist_axes(spec_from, spec_to)
    club = assembly_from_spec(spec_to)
    if club is None:
        raise ValueError("spec_to has no club")
    if subject_handedness(spec_from) != club.handedness:
        raise ValueError("spec_from and spec_to must share handedness")
    src, tgt = _Model(spec_from), _Model(spec_to)
    arms, low, high, _ = _free_coordinates(spec_to, (), cfg.twist_weight)
    stay = np.array(
        [
            cfg.scapula_stay_weight
            if "ScapInput" in order[i]
            else (cfg.twist_weight if "SInputZ" in order[i] else cfg.stay_weight)
            for i in arms
        ],
        dtype=np.float64,
    )
    reach = forearm_reach_m(club, spec_grip_pose(spec_to), handedness=club.handedness)
    out_q = np.empty_like(q_in)
    carry_mm, closure_mm = np.empty(len(q_in)), np.empty(len(q_in))
    prev_delta: Array | None = None
    for i, row in enumerate(q_in):
        src.pose(row)
        c_rot, c_org = src.club_frame()
        cuffs = {side: c_rot @ along for side, (_, along) in reach.items()}
        start, rest, eff_stay = row.copy(), row[arms].copy(), stay
        if prev_delta is not None:
            warm = np.clip(row[arms] + prev_delta, low + 1e-9, high - 1e-9)
            start[arms] = warm
            wc2, wt2 = stay**2, cfg.continuity_weight**2
            eff_stay, rest = np.sqrt(wc2 + wt2), (wc2 * rest + wt2 * warm) / (wc2 + wt2)
        elif start_offset_rad != 0.0:
            start[arms] = np.clip(row[arms] + start_offset_rad, low + 1e-9, high - 1e-9)
        prob = _RefitProblem(
            start, arms, c_rot, c_org, cuffs, low, high, rest, eff_stay
        )
        res = _solve_refit(
            tgt,
            prob,
            alignment_weight=cfg.alignment_weight,
            hold_club=True,
            bent_start_deg={},
        )
        out_q[i], carry_mm[i], closure_mm[i] = (
            res.q,
            res.club_offset_m * 1e3,
            res.closure_m * 1e3,
        )
        prev_delta = res.q[arms] - row[arms]
    return out_q, carry_mm, closure_mm, diag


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
    impact = int(np.argmax(np.linalg.norm(np.diff(hpos, axis=0) / dt_s, axis=1)))
    moved = np.flatnonzero(np.linalg.norm(lw - lw[0], axis=1) > 0.02)
    takeaway = int(moved[0]) if len(moved) else 0
    omega = np.array(
        [
            Rotation.from_matrix(crot[i + 1] @ crot[i].T).as_rotvec() / dt_s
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


def derive_tolerances_from_repeatability(
    spec_from: Mapping[str, Any],
    spec_to: Mapping[str, Any],
    q_canonical: NDArray[Any],
    *,
    config: CanonicalRefitConfig | None = None,
) -> KinematicGateTolerances:
    """Derive kinematic gate tolerances from canonical replay repeatability."""
    cfg, q_c = (
        config or CanonicalRefitConfig(),
        np.asarray(q_canonical, dtype=np.float64),
    )
    q_nom, carry_n, clos_n, _ = refit_swing_canonical_warm_start(
        spec_from, spec_to, q_c, config=cfg
    )
    if float(carry_n.max()) > CLUB_CARRY_TOL_MM or float(clos_n.max()) > CLOSURE_TOL_MM:
        raise RefitGateError(
            f"canonical baseline failed 2.0 mm gate ({clos_n.max():.3f}/{carry_n.max():.3f} mm)"
        )
    q_rep, _, _, _ = refit_swing_canonical_warm_start(
        spec_from, spec_to, q_c, config=cfg, start_offset_rad=np.radians(0.5)
    )
    en, vn = _per_frame_errors(spec_from, q_c, spec_to, q_nom, cfg.dt_s)
    er, vr = _per_frame_errors(spec_to, q_nom, spec_to, q_rep, cfg.dt_s)
    kw = {
        name: min(
            _HARD_CAPS[name],
            max(
                float(en[k].max()) + 3.0 * float(er[k].max()) + pad,
                float(en[k].max()) * 1.2 + pad,
            ),
        )
        for name, k, pad in _ERR_SPECS
    }
    kw["max_joint_vel_jump_deg_s"] = min(
        _HARD_CAPS["max_joint_vel_jump_deg_s"],
        max(vn + 3.0 * vr + 50.0, vn * 1.2 + 50.0),
    )
    return KinematicGateTolerances(**kw, source="canonical_replay_repeatability")


def _check_gate_values(
    metrics: Mapping[str, float], tol: Mapping[str, float]
) -> list[str]:
    failures: list[str] = []
    clos = metrics["max_closure_refit_mm"]
    if not math.isfinite(clos) or clos > CLOSURE_TOL_MM:
        failures.append(f"closure {clos:.3f} > {CLOSURE_TOL_MM} mm")
    carry = metrics["max_club_carry_mm"]
    if not math.isfinite(carry) or carry > CLUB_CARRY_TOL_MM:
        failures.append(f"club_carry {carry:.3f} > {CLUB_CARRY_TOL_MM} mm")
    for key, cap in _HARD_CAPS.items():
        lim, val = tol[key], metrics[key]
        if (
            not (math.isfinite(lim) and 0.0 < lim <= cap)
            or not math.isfinite(val)
            or val > lim
        ):
            failures.append(f"{key} {val:.3f} > {lim:.3f}")
    return failures


def refit_and_gate_swing(
    spec_from: Mapping[str, Any],
    spec_to: Mapping[str, Any],
    q_canonical: NDArray[Any],
    *,
    config: CanonicalRefitConfig | None = None,
    tolerances: KinematicGateTolerances | None = None,
) -> tuple[Array, dict[str, Any]]:
    """Run diagnosis, canonical-regularized warm-start refit, and fail-closed gate."""
    cfg, tol = config or CanonicalRefitConfig(), tolerances or KinematicGateTolerances()
    q_c = np.asarray(q_canonical, dtype=np.float64)
    q_refit, carry_mm, closure_mm, diag = refit_swing_canonical_warm_start(
        spec_from, spec_to, q_c, config=cfg
    )
    errs, vel_jump = _per_frame_errors(spec_from, q_c, spec_to, q_refit, cfg.dt_s)
    events = {
        name: {
            "frame": idx,
            "time_s": round(idx * cfg.dt_s, 6),
            "closure_mm": float(closure_mm[idx]),
            "club_carry_mm": float(carry_mm[idx]),
            **{k: float(errs[k][idx]) for k in errs},
        }
        for name, idx in detect_swing_events(spec_from, q_c, cfg.dt_s).items()
    }
    summary = {
        "max_closure_refit_mm": float(closure_mm.max()),
        "max_club_carry_mm": float(carry_mm.max()),
        **{name: float(errs[k].max()) for name, k, _ in _ERR_SPECS},
        "max_joint_vel_jump_deg_s": float(vel_jump),
    }
    tol_dict = {k: float(getattr(tol, k)) for k in _HARD_CAPS}
    failures = _check_gate_values(summary, tol_dict)
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_sha256": canonical_sha256(spec_to),
        "trajectory_sha256": trajectory_sha256(q_refit),
        "shaft_config_sha256": canonical_sha256(shaft_config_of(spec_to)),
        "grip_wrist_diagnosis": asdict(diag),
        "tolerances_source": tol.source,
        "tolerances": tol_dict,
        "events": events,
        **summary,
        "passed": len(failures) == 0,
        "failures": failures,
    }
    receipt[_SEAL_KEY] = _seal_receipt(receipt)
    if failures:
        logger.warning("Refit kinematic gate failed: %s", "; ".join(failures))
        raise RefitGateError(
            "Refit gate failed: " + "; ".join(failures), receipt=receipt
        )
    return q_refit, receipt


def verify_refit_receipt(
    receipt: Mapping[str, Any],
    *,
    model_spec: Mapping[str, Any],
    trajectory_q: NDArray[Any],
    shaft_config: Mapping[str, Any] | None = None,
) -> None:
    """Verify hash-bound refit receipt with NO override flag; raise on any failure."""
    if (
        not isinstance(receipt, Mapping)
        or receipt.get("schema_version") != SCHEMA_VERSION
    ):
        raise RefitGateError("invalid receipt mapping or schema_version")
    if receipt.get(_SEAL_KEY) != _seal_receipt(receipt):
        raise RefitGateError("receipt_sha256 seal mismatch")
    shaft = shaft_config_of(model_spec) if shaft_config is None else dict(shaft_config)
    expected = {
        "model_sha256": canonical_sha256(model_spec),
        "trajectory_sha256": trajectory_sha256(trajectory_q),
        "shaft_config_sha256": canonical_sha256(shaft),
    }
    for key, digest in expected.items():
        if receipt.get(key) != digest:
            raise RefitGateError(f"{key} mismatch: receipt does not match inputs")
    if receipt.get("passed") is not True or receipt.get("failures"):
        raise RefitGateError("receipt did not pass kinematic gate")
    events, tol = receipt.get("events"), receipt.get("tolerances")
    if (
        not isinstance(events, Mapping)
        or set(events) != set(REQUIRED_EVENTS)
        or not isinstance(tol, Mapping)
    ):
        raise RefitGateError("receipt missing required events or tolerances")
    for name in REQUIRED_EVENTS:
        ev = events[name]
        if (
            not isinstance(ev, Mapping)
            or _finite_real(ev.get("closure_mm"), f"{name}.closure_mm") > CLOSURE_TOL_MM
            or _finite_real(ev.get("club_carry_mm"), f"{name}.club_carry_mm")
            > CLUB_CARRY_TOL_MM
        ):
            raise RefitGateError(f"event {name} failed 2.0 mm gate")
    metrics = {
        k: _finite_real(receipt.get(k), k)
        for k in ("max_closure_refit_mm", "max_club_carry_mm", *_HARD_CAPS)
    }
    tols = {k: _finite_real(tol.get(k), f"tolerances.{k}") for k in _HARD_CAPS}
    failures = _check_gate_values(metrics, tols)
    if failures:
        raise RefitGateError("Receipt gate violation: " + "; ".join(failures))


def diagnostic_watermark_stamp(receipt: Mapping[str, Any]) -> str:
    """Format WIP / diagnostic stamp with exact closure/carry (never verified on fail)."""
    clos = _finite_real(receipt.get("max_closure_refit_mm"), "max_closure_refit_mm")
    carry = _finite_real(receipt.get("max_club_carry_mm"), "max_club_carry_mm")
    tag = (
        "verified"
        if receipt.get("passed") is True
        and clos <= CLOSURE_TOL_MM
        and carry <= CLUB_CARRY_TOL_MM
        else "WIP / diagnostic"
    )
    return f"{tag} | max_closure_refit_mm={clos:.3f} | max_club_carry_mm={carry:.3f}"


def render_verified_preview_mp4(
    model_spec: Mapping[str, Any],
    trajectory_q: NDArray[Any],
    output_mp4: Path,
    receipt: Mapping[str, Any],
    *,
    encode_fn: Callable[[Path, Array], Any],
    shaft_config: Mapping[str, Any] | None = None,
) -> Path:
    """Refuse to encode verified MP4 without a valid hash-bound passing receipt."""
    verify_refit_receipt(
        receipt,
        model_spec=model_spec,
        trajectory_q=trajectory_q,
        shaft_config=shaft_config,
    )
    out = Path(output_mp4)
    out.parent.mkdir(parents=True, exist_ok=True)
    encode_fn(out, np.asarray(trajectory_q, dtype=np.float64))
    return out
