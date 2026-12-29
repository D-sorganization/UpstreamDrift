"""Fail-closed arm/wrist refit and hash-bound kinematic gate (Refs #17860 WP-A).

Diagnoses grip-site frames and wrist neutral axes before modifying shoulder
motion, refits arm coordinates with delta-continuation warm-start regularized
toward the canonical trajectory, and enforces a no-override, hash-bound receipt
gate on closure (<= 2.0 mm), club carry (<= 2.0 mm), pelvis-relative arm
centers, forearm-relative hand orientation, trail-elbow swivel, joint-velocity
continuity, and event-aligned swing phases before verified MP4 encoding.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from src.engines.physics_engines.mujoco.python.refit_gate_receipt import (
    _ERR_SPECS,
    _HARD_CAPS,
    _SEAL_KEY,
    CLOSURE_TOL_MM,
    CLUB_CARRY_TOL_MM,
    FROZEN_CANONICAL_MEASUREMENTS,
    FROZEN_DEFAULT_TOLERANCES,
    FROZEN_TOLERANCES_SOURCE,
    REPEATABILITY_TOLERANCES_SOURCE,
    REQUIRED_EVENTS,
    SCHEMA_VERSION,
    Array,
    CanonicalReference,
    RefitGateError,
    _check_gate_values,
    _coerce_finite,
    _finite_real,
    _per_frame_errors,
    _seal_receipt,
    detect_swing_events,
    diagnostic_watermark_stamp,
    render_verified_preview_mp4,
    shaft_config_of,
    trajectory_sha256,
    verify_refit_receipt,
)
from src.engines.physics_engines.mujoco.python.skinned_arm_refit import (
    _free_coordinates,
    _Model,
    _RefitProblem,
    _solve_refit,
)
from src.shared.python.core.handedness import subject_handedness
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

__all__ = [
    "CLOSURE_TOL_MM",
    "CLUB_CARRY_TOL_MM",
    "REQUIRED_EVENTS",
    "SCHEMA_VERSION",
    "Array",
    "CanonicalRefitConfig",
    "CanonicalReference",
    "GripWristDiagnosis",
    "KinematicGateTolerances",
    "RefitGateError",
    "_check_gate_values",
    "_finite_real",
    "_seal_receipt",
    "derive_tolerances_from_repeatability",
    "detect_swing_events",
    "diagnose_grip_and_wrist_axes",
    "diagnostic_watermark_stamp",
    "refit_and_gate_swing",
    "refit_swing_canonical_warm_start",
    "render_verified_preview_mp4",
    "shaft_config_of",
    "trajectory_sha256",
    "verify_refit_receipt",
]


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
    """Frozen canonical kinematic limits plus fixed 2.0 mm closure/carry."""

    # Frozen measured canonical values (driver_v2_bundle.npz[::50], dt_s=0.05);
    # see FROZEN_CANONICAL_MEASUREMENTS for the exact baseline measurements.
    max_shoulder_center_mm: float = FROZEN_DEFAULT_TOLERANCES["max_shoulder_center_mm"]
    max_elbow_center_mm: float = FROZEN_DEFAULT_TOLERANCES["max_elbow_center_mm"]
    max_wrist_center_mm: float = FROZEN_DEFAULT_TOLERANCES["max_wrist_center_mm"]
    max_forearm_hand_deg: float = FROZEN_DEFAULT_TOLERANCES["max_forearm_hand_deg"]
    max_trail_elbow_swivel_deg: float = FROZEN_DEFAULT_TOLERANCES[
        "max_trail_elbow_swivel_deg"
    ]
    max_joint_vel_jump_deg_s: float = FROZEN_DEFAULT_TOLERANCES[
        "max_joint_vel_jump_deg_s"
    ]
    source: str = FROZEN_TOLERANCES_SOURCE
    measurements: Mapping[str, float] = field(
        default_factory=lambda: dict(FROZEN_CANONICAL_MEASUREMENTS)
    )

    def __post_init__(self) -> None:
        for key, cap in _HARD_CAPS.items():
            val = _coerce_finite(getattr(self, key), key)
            if not (0.0 < val <= cap):
                raise ValueError(f"{key}={val} must lie in (0, {cap}]")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("source must be a non-empty string")
        if not isinstance(self.measurements, Mapping):
            raise ValueError("measurements must be a mapping")
        for key in _HARD_CAPS:
            mval = _coerce_finite(self.measurements.get(key), f"measurements.{key}")
            if mval < 0.0 or mval > getattr(self, key):
                raise ValueError(
                    f"measurements.{key}={mval} must lie in [0, {getattr(self, key)}]"
                )


def _clip_interior(values: Array, low: Array, high: Array) -> Array:
    """Clip strictly inside ``[low, high]``; pin narrow bands to midpoint."""
    span = high - low
    eps = np.minimum(1e-9, span / 4.0)
    lo_bound = np.where(span <= 2e-9, (low + high) / 2.0, low + eps)
    hi_bound = np.where(span <= 2e-9, (low + high) / 2.0, high - eps)
    return np.clip(values, lo_bound, hi_bound)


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
        raise ValueError(f"{label} placement_a rotation is not a proper SO(3) rotation")
    return arr


def diagnose_grip_and_wrist_axes(
    spec_from: Mapping[str, Any], spec_to: Mapping[str, Any]
) -> GripWristDiagnosis:
    """Diagnose grip-site frames and wrist neutral axes before shoulder refit."""
    wf, wt = wrist_joints_in_club_m(spec_from), wrist_joints_in_club_m(spec_to)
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
    raw_q = np.asarray(q_canonical)
    if raw_q.dtype == bool or raw_q.dtype == object:
        raise ValueError("q_canonical must be a numeric array, not bool/object")
    q_in = np.asarray(raw_q, dtype=np.float64)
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


def derive_tolerances_from_repeatability(
    spec_from: Mapping[str, Any],
    spec_to: Mapping[str, Any],
    q_canonical: NDArray[Any],
    *,
    config: CanonicalRefitConfig | None = None,
) -> KinematicGateTolerances:
    """Derive repeatability tolerances from canonical perturbed baselines.

    Uses fixed canonical reference tuning with symmetric perturbed starts
    (+/-0.5 deg), never the nominal candidate refit, and caps every limit at
    ``FROZEN_DEFAULT_TOLERANCES`` so derived limits can never widen past the
    frozen canonical gate.
    """
    dt_s = CanonicalRefitConfig().dt_s if config is None else config.dt_s
    ref_cfg = CanonicalRefitConfig(dt_s=dt_s)
    q_pos, carry_p, clos_p, _ = refit_swing_canonical_warm_start(
        spec_from,
        spec_to,
        q_canonical,
        config=ref_cfg,
        start_offset_rad=np.radians(0.5),
    )
    if float(carry_p.max()) > CLUB_CARRY_TOL_MM or float(clos_p.max()) > CLOSURE_TOL_MM:
        raise RefitGateError(
            f"positive-offset baseline failed 2.0 mm gate ({clos_p.max():.3f}/{carry_p.max():.3f} mm)"
        )
    q_neg, carry_n, clos_n, _ = refit_swing_canonical_warm_start(
        spec_from,
        spec_to,
        q_canonical,
        config=ref_cfg,
        start_offset_rad=np.radians(-0.5),
    )
    if float(carry_n.max()) > CLUB_CARRY_TOL_MM or float(clos_n.max()) > CLOSURE_TOL_MM:
        raise RefitGateError(
            f"negative-offset baseline failed 2.0 mm gate ({clos_n.max():.3f}/{carry_n.max():.3f} mm)"
        )
    q_c = np.asarray(q_canonical, dtype=np.float64)
    eb, vb = _per_frame_errors(spec_from, q_c, spec_to, q_pos, ref_cfg.dt_s)
    er, vr = _per_frame_errors(spec_to, q_pos, spec_to, q_neg, ref_cfg.dt_s)
    meas: dict[str, float] = {name: float(eb[k].max()) for name, k, _ in _ERR_SPECS}
    meas["max_joint_vel_jump_deg_s"] = float(vb)
    kw = {
        name: min(
            FROZEN_DEFAULT_TOLERANCES[name],
            max(
                meas[name] + 3.0 * float(er[k].max()) + pad,
                meas[name] * 1.2 + pad,
            ),
        )
        for name, k, pad in _ERR_SPECS
    }
    kw["max_joint_vel_jump_deg_s"] = min(
        FROZEN_DEFAULT_TOLERANCES["max_joint_vel_jump_deg_s"],
        max(vb + 3.0 * vr + 50.0, vb * 1.2 + 50.0),
    )
    for key, lim in kw.items():
        if meas[key] > lim:
            raise RefitGateError(
                f"canonical repeatability baseline {key}={meas[key]:.3f} exceeds frozen limit {lim:.3f}"
            )
    return KinematicGateTolerances(
        **kw,
        source=REPEATABILITY_TOLERANCES_SOURCE,
        measurements=meas,
    )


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
    q_refit, carry_mm, closure_mm, diag = refit_swing_canonical_warm_start(
        spec_from, spec_to, q_canonical, config=cfg
    )
    q_c = np.asarray(q_canonical, dtype=np.float64)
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
    meas_dict = {k: float(tol.measurements[k]) for k in _HARD_CAPS}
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
        "tolerances_measurements": meas_dict,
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
