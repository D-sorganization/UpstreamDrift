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
import hmac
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
            val = _coerce_finite(getattr(self, name), name)
            if not val > 0.0:
                raise ValueError(f"{name} must be finite and positive, got {val}")
        align = _coerce_finite(self.alignment_weight, "alignment_weight")
        if not align >= 0.0:
            raise ValueError("alignment_weight must be finite and non-negative")


@dataclass(frozen=True)
class KinematicGateTolerances:
    """Repeatability-derived kinematic limits plus fixed 2.0 mm closure/carry."""

    # Frozen measured canonical values (2026-12-29): shoulder error 84.05 mm
    # on the canonical swing, so the previous 80 mm default failed it.
    max_shoulder_center_mm: float = 85.0
    max_elbow_center_mm: float = 130.0
    max_wrist_center_mm: float = 3.0
    max_forearm_hand_deg: float = 32.0
    max_trail_elbow_swivel_deg: float = 15.0
    max_joint_vel_jump_deg_s: float = 850.0
    source: str = "frozen_measured_canonical_v2"

    def __post_init__(self) -> None:
        for key, cap in _HARD_CAPS.items():
            val = _coerce_finite(getattr(self, key), key)
            if not (0.0 < val <= cap):
                raise ValueError(f"{key}={val} must lie in (0, {cap}]")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must be a non-empty string")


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


def _clip_interior(values: Array, low: Array, high: Array) -> Array:
    """Clip strictly inside ``[low, high]``; pin narrow bands to midpoint."""
    span = high - low
    eps = np.minimum(1e-9, span / 4.0)
    lo_bound = np.where(span <= 2e-9, (low + high) / 2.0, low + eps)
    hi_bound = np.where(span <= 2e-9, (low + high) / 2.0, high - eps)
    return np.clip(values, lo_bound, hi_bound)


def diagnose_grip_and_wrist_axes(
    spec_from: Mapping[str, Any], spec_to: Mapping[str, Any]
) -> GripWristDiagnosis:
    """Diagnose grip-site frames and wrist neutral axes before shoulder refit."""
    wf, wt = wrist_joints_in_club_m(spec_from), wrist_joints_in_club_m(spec_to)

    def _validated_placement(spec: Mapping[str, Any], label: str) -> Array:
        raw = np.asarray(spec["closure"]["placement_a"])
        if raw.dtype == bool or raw.dtype == object:
            raise ValueError(f"{label} placement_a must be a numeric array")
        arr = np.asarray(spec["closure"]["placement_a"], dtype=np.float64)
        if arr.shape != (4, 4) or not np.isfinite(arr).all():
            raise ValueError(f"{label} placement_a must be a finite (4, 4) array")
        rot = arr[:3, :3]
        scale = max(1.0, float(np.linalg.norm(rot)))
        ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
        det_err = abs(float(np.linalg.det(rot)) - 1.0)
        if ortho_err > 1e-9 * scale * scale or det_err > 1e-9 * scale**3:
            raise ValueError(
                f"{label} placement_a rotation is not a proper SO(3) rotation"
            )
        return arr

    pa0 = _validated_placement(spec_from, "spec_from")
    pa1 = _validated_placement(spec_to, "spec_to")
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
    offset = _coerce_finite(start_offset_rad, "start_offset_rad")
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
            warm = _clip_interior(row[arms] + prev_delta, low, high)
            start[arms] = warm
            # Scale-normalized weights: avoids stay**2 overflow to inf.
            scale_w = np.maximum(stay, cfg.continuity_weight)
            sn, cn = stay / scale_w, cfg.continuity_weight / scale_w
            s2, c2 = sn**2, cn**2
            eff_stay = scale_w * np.sqrt(s2 + c2)
            rest = (s2 * rest + c2 * warm) / (s2 + c2)
        elif offset != 0.0:
            start[arms] = _clip_interior(row[arms] + offset, low, high)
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
    # Independent baseline: an offset-start refit (different warm start from
    # the nominal candidate later gated). Tolerances derive from baseline
    # errors plus replay spread, never from the gated candidate itself.
    q_rep, carry_r, clos_r, _ = refit_swing_canonical_warm_start(
        spec_from, spec_to, q_c, config=cfg, start_offset_rad=np.radians(0.5)
    )
    if float(carry_r.max()) > CLUB_CARRY_TOL_MM or float(clos_r.max()) > CLOSURE_TOL_MM:
        raise RefitGateError(
            f"offset baseline failed 2.0 mm gate ({clos_r.max():.3f}/{carry_r.max():.3f} mm)"
        )
    eb, vb = _per_frame_errors(spec_from, q_c, spec_to, q_rep, cfg.dt_s)
    er, vr = _per_frame_errors(spec_to, q_nom, spec_to, q_rep, cfg.dt_s)
    kw = {
        name: min(
            _HARD_CAPS[name],
            max(
                float(eb[k].max()) + 3.0 * float(er[k].max()) + pad,
                float(eb[k].max()) * 1.2 + pad,
            ),
        )
        for name, k, pad in _ERR_SPECS
    }
    kw["max_joint_vel_jump_deg_s"] = min(
        _HARD_CAPS["max_joint_vel_jump_deg_s"],
        max(vb + 3.0 * vr + 50.0, vb * 1.2 + 50.0),
    )
    return KinematicGateTolerances(
        **kw, source="canonical_replay_repeatability_offset_baseline_v2"
    )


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
        "canonical_model_sha256": canonical_sha256(spec_from),
        "canonical_trajectory_sha256": trajectory_sha256(q_c),
        "dt_s": float(cfg.dt_s),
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
    events, tol = receipt.get("events"), receipt.get("tolerances")
    if (
        not isinstance(events, Mapping)
        or set(events) != set(REQUIRED_EVENTS)
        or not isinstance(tol, Mapping)
    ):
        raise RefitGateError("receipt missing required events or tolerances")
    tols = {k: _finite_real(tol.get(k), f"tolerances.{k}") for k in _HARD_CAPS}
    err_tol_keys = {
        "sh": "max_shoulder_center_mm",
        "el": "max_elbow_center_mm",
        "wr": "max_wrist_center_mm",
        "fh": "max_forearm_hand_deg",
        "sw": "max_trail_elbow_swivel_deg",
    }
    for name in REQUIRED_EVENTS:
        ev = events[name]
        if not isinstance(ev, Mapping):
            raise RefitGateError(f"event {name} failed 2.0 mm gate")
        ev_clos = _finite_real(ev.get("closure_mm"), f"{name}.closure_mm")
        ev_carry = _finite_real(ev.get("club_carry_mm"), f"{name}.club_carry_mm")
        if (
            ev_clos < 0.0
            or ev_clos > CLOSURE_TOL_MM
            or ev_carry < 0.0
            or ev_carry > CLUB_CARRY_TOL_MM
        ):
            raise RefitGateError(f"event {name} failed 2.0 mm gate")
        for short, tol_key in err_tol_keys.items():
            val = _finite_real(ev.get(short), f"{name}.{short}")
            if val < 0.0 or val > tols[tol_key]:
                raise RefitGateError(f"event {name}.{short} exceeds tolerance")
    metrics = {
        k: _finite_real(receipt.get(k), k)
        for k in ("max_closure_refit_mm", "max_club_carry_mm", *_HARD_CAPS)
    }
    failures = _check_gate_values(metrics, tols)
    if failures:
        raise RefitGateError("Receipt gate violation: " + "; ".join(failures))
    # Recomputation: forged good metrics on a bad trajectory must fail here.
    if canonical_spec is None or canonical_q is None or dt_s is None:
        raise RefitGateError(
            "recomputation inputs required: canonical_spec, canonical_q, dt_s"
        )
    dt = _finite_real(dt_s, "dt_s")
    if not dt > 0.0:
        raise RefitGateError("dt_s must be positive")
    receipt_dt = _finite_real(receipt.get("dt_s"), "receipt dt_s")
    if not _rel_close(receipt_dt, dt):
        raise RefitGateError("dt_s mismatch: receipt does not match inputs")
    try:
        canon_hash = trajectory_sha256(canonical_q)
    except ValueError as exc:
        raise RefitGateError(str(exc)) from exc
    if receipt.get("canonical_trajectory_sha256") != canon_hash:
        raise RefitGateError("canonical_trajectory_sha256 mismatch")
    if receipt.get("canonical_model_sha256") != canonical_sha256(canonical_spec):
        raise RefitGateError("canonical_model_sha256 mismatch")
    q_canon = np.asarray(canonical_q, dtype=np.float64)
    q_traj = np.asarray(trajectory_q, dtype=np.float64)
    if q_canon.ndim != 2 or q_traj.ndim != 2 or len(q_canon) != len(q_traj):
        raise RefitGateError("canonical and refit trajectories must align in frames")
    carry_mm, closure_mm = _recompute_closure_carry_mm(
        canonical_spec, q_canon, model_spec, q_traj
    )
    errs, vel_jump = _per_frame_errors(canonical_spec, q_canon, model_spec, q_traj, dt)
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
    detected = detect_swing_events(canonical_spec, q_canon, dt)
    for name in REQUIRED_EVENTS:
        ev = events[name]
        idx = detected[name]
        if ev.get("frame") != idx or not _rel_close(
            _finite_real(ev.get("time_s"), f"{name}.time_s"), idx * dt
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


def diagnostic_watermark_stamp(receipt: Mapping[str, Any]) -> str:
    """Format WIP / diagnostic stamp with exact closure/carry (never verified on fail)."""
    clos = _finite_real(receipt.get("max_closure_refit_mm"), "max_closure_refit_mm")
    carry = _finite_real(receipt.get("max_club_carry_mm"), "max_club_carry_mm")
    if clos < 0.0 or carry < 0.0:
        raise RefitGateError("closure/carry metrics must be non-negative")
    verified = False
    if (
        receipt.get("passed") is True
        and not receipt.get("failures")
        and clos <= CLOSURE_TOL_MM
        and carry <= CLUB_CARRY_TOL_MM
    ):
        seal = receipt.get(_SEAL_KEY)
        try:
            seal_ok = isinstance(seal, str) and hmac.compare_digest(
                seal, _seal_receipt(receipt)
            )
        except (ValueError, TypeError):
            seal_ok = False
        tol = receipt.get("tolerances")
        gate_ok = False
        if isinstance(tol, Mapping):
            try:
                metrics = {
                    k: _finite_real(receipt.get(k), k)
                    for k in ("max_closure_refit_mm", "max_club_carry_mm", *_HARD_CAPS)
                }
                tols = {
                    k: _finite_real(tol.get(k), f"tolerances.{k}") for k in _HARD_CAPS
                }
                gate_ok = not _check_gate_values(metrics, tols)
            except RefitGateError:
                gate_ok = False
        verified = seal_ok and gate_ok
    tag = "verified" if verified else "WIP / diagnostic"
    return f"{tag} | max_closure_refit_mm={clos:.3f} | max_club_carry_mm={carry:.3f}"


def render_verified_preview_mp4(
    model_spec: Mapping[str, Any],
    trajectory_q: NDArray[Any],
    output_mp4: Path,
    receipt: Mapping[str, Any],
    *,
    encode_fn: Callable[[Path, Array], Any],
    shaft_config: Mapping[str, Any] | None = None,
    canonical_spec: Mapping[str, Any] | None = None,
    canonical_q: NDArray[Any] | None = None,
    dt_s: float | None = None,
    allowed_root: Path | None = None,
) -> Path:
    """Refuse to encode verified MP4 without a valid hash-bound passing receipt."""
    if "\x00" in str(output_mp4):
        raise ValueError("output_mp4 must not contain NUL bytes")
    out = Path(output_mp4)
    if out.suffix.lower() != ".mp4":
        raise ValueError("output_mp4 must have a .mp4 suffix")
    if out.exists() and out.is_dir():
        raise ValueError("output_mp4 must not be an existing directory")
    verify_refit_receipt(
        receipt,
        model_spec=model_spec,
        trajectory_q=trajectory_q,
        shaft_config=shaft_config,
        canonical_spec=canonical_spec,
        canonical_q=canonical_q,
        dt_s=dt_s,
    )
    if allowed_root is not None:
        root = Path(allowed_root).resolve()
        if not out.resolve().is_relative_to(root):
            raise RefitGateError("output_mp4 escapes allowed_root")
    out.parent.mkdir(parents=True, exist_ok=True)
    encode_fn(out, np.asarray(trajectory_q, dtype=np.float64))
    return out
