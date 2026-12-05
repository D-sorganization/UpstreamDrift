"""Canonical-v2 dynamics feasibility gate and capped repair (WP4, #15787).

The gate audits the *output* of an inverse-dynamics solver against repository
contracts; it is not itself a dynamics solver, and nothing here re-declares a
ceiling that ``main`` already governs. Numeric budgets come from the
SHA-pinned ``club_only_canonical_v2_thresholds.json`` (``governing_issue:
15787``) via :func:`canonical_v2_trial.load_canonical_v2_thresholds`, and the
shared physical ceilings from :class:`AcceptanceGates`.

Trunk coupling follows the only content ADR-0059 actually decides — the cited
lumbar:thoracic regional split (ADR-0059 states no torque ceiling in N·m) —
reused from ``V2_TRUNK`` and :class:`RegionalPrior` rather than a boolean the
caller supplies.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from src.shared.python.biomechanics.cop_grf_replay_harness import (
    ContactPointRecord,
    compute_wrench_cop,
    point_in_polygon_2d,
)
from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.motion_matching.acceptance import AcceptanceGates
from src.shared.python.motion_matching.club_only.canonical_v2_trial import (
    load_canonical_v2_thresholds,
)
from src.shared.python.motion_matching.full_body_migration import RegionalPrior
from src.shared.python.motion_matching.full_body_v2 import (
    V2_TRUNK,
    is_trunk_coordinate,
)
from src.shared.python.motion_matching.full_body_v2_coupling import (
    trunk_coupling_ratios,
)

__all__ = [
    "DynamicsFeasibilityThresholds",
    "FootContactWrench",
    "InverseDynamicsFrame",
    "InverseDynamicsGateResult",
    "RepairConfig",
    "build_irreparable_dynamics_fixture",
    "coupled_trunk_angles",
    "evaluate_inverse_dynamics_gate",
    "is_trunk_coordinate",
    "repair_dynamically_infeasible_trajectory",
    "trunk_split_residual_rad",
]

_G = float(GRAVITY_M_S2)
_GATES = AcceptanceGates()
#: A loaded-contact floor is a sensor threshold, so it cannot exceed this
#: fraction of body weight without switching the CoP channel off.
_LOADED_FLOOR_BW_FRACTION = 0.25
_PL = ((0.0, -0.05), (0.24, -0.05), (0.24, 0.05), (0.0, 0.05))
_PR = ((0.0, 0.25), (0.24, 0.25), (0.24, 0.35), (0.0, 0.35))
_TRUNK_COORDS = tuple(V2_TRUNK.coordinates)
_MSG_TAU, _MSG_TRUNK = "torque_ceiling_exceeded", "trunk_torque_ceiling_exceeded"
Evaluator = Callable[
    [Sequence["InverseDynamicsFrame"]], Sequence["InverseDynamicsFrame"]
]


def _req(name: str, v: float, *, pos: bool = False, nn: bool = False) -> float:
    """Validate finite float with optional positive or non-negative check."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name} must be a real number")
    x = float(v)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite")
    if (pos and x <= 0.0) or (nn and x < 0.0):
        raise ValueError(f"{name} out of bounds: {x}")
    return x


def _chk(obj: object, pos: tuple[str, ...], nn: tuple[str, ...]) -> None:
    """Validate positive and non-negative dataclass attributes."""
    for k in pos:
        _req(k, getattr(obj, k), pos=True)
    for k in nn:
        _req(k, getattr(obj, k), nn=True)


def trunk_split_residual_rad(angles_rad: Mapping[str, float]) -> float:
    """Worst per-axis violation (rad) of the cited lumbar:thoracic split.

    Reuses :meth:`RegionalPrior.split_matrix`, whose ``D @ phi = 0`` holds
    exactly when every axis splits as the ``bruno2015_regional`` prior — the
    testable content of ADR-0059.
    """
    prior = RegionalPrior.from_coupling_law("bruno2015_regional")
    missing = [c for c in _TRUNK_COORDS if c not in angles_rad]
    if missing:
        raise ValueError(f"trunk coupling needs every V2_TRUNK coordinate, {missing}")
    phi = [float(angles_rad[c]) for c in _TRUNK_COORDS]
    if not all(math.isfinite(v) for v in phi):
        raise ValueError("trunk angles must be finite")
    residual = prior.split_matrix(V2_TRUNK) @ phi
    return float(max(abs(float(v)) for v in residual))


@dataclass(frozen=True)
class DynamicsFeasibilityThresholds:
    """Dynamic feasibility budgets derived from the pinned #15787 contract."""

    body_mass_kg: float
    body_height_m: float
    tau_max_nm: float
    trunk_tau_max_nm: float
    friction_mu: float
    min_loaded_fz_n: float
    max_normal_force_n: float
    root_force_tol_n: float
    root_moment_tol_nm: float
    grf_balance_tol_n: float
    min_cop_inside_fraction: float
    max_club_tracking_error_m: float
    max_grip_closure_error_m: float
    trunk_split_tol_rad: float
    require_trunk_coupling: bool = True
    ground_z_m: float = 0.0
    joint_tau_max_nm: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Bound every budget, including the floor that gates CoP checking."""
        pos = (
            "body_mass_kg",
            "body_height_m",
            "tau_max_nm",
            "trunk_tau_max_nm",
            "min_loaded_fz_n",
            "max_normal_force_n",
            "root_force_tol_n",
            "root_moment_tol_nm",
            "grf_balance_tol_n",
            "trunk_split_tol_rad",
        )
        nn = ("friction_mu", "max_club_tracking_error_m", "max_grip_closure_error_m")
        _chk(self, pos, nn)
        _req("ground_z_m", self.ground_z_m)
        weight = self.body_mass_kg * _G
        if self.min_loaded_fz_n > _LOADED_FLOOR_BW_FRACTION * weight:
            raise ValueError(
                "min_loaded_fz_n must stay a sensor floor, <= "
                f"{_LOADED_FLOOR_BW_FRACTION} of body weight ({weight:.1f} N)"
            )
        if not 0.0 < self.min_cop_inside_fraction <= 1.0:
            raise ValueError("min_cop_inside_fraction must be in (0, 1]")
        if self.friction_mu > _GATES.max_friction_coefficient:
            raise ValueError(
                f"friction_mu exceeds the accepted ceiling "
                f"{_GATES.max_friction_coefficient}"
            )
        lim: dict[str, float] = {}
        for k, v in self.joint_tau_max_nm.items():
            key = str(k)
            if not key.strip():
                raise ValueError("joint_tau_max_nm keys must be non-empty")
            lim[key] = _req(f"joint_tau_max_nm[{key}]", v, pos=True)
        object.__setattr__(self, "joint_tau_max_nm", MappingProxyType(lim))

    @classmethod
    def from_pinned_contract(
        cls,
        body_mass_kg: float,
        body_height_m: float,
        *,
        joint_tau_max_nm: Mapping[str, float] | None = None,
        trunk_split_tol_rad: float = math.radians(2.0),
        require_trunk_coupling: bool = True,
    ) -> DynamicsFeasibilityThresholds:
        """Build the budgets from ``club_only_canonical_v2_thresholds.json``.

        The athlete's mass and height are required because the contract states
        its root budgets as bodyweight (and bodyweight-height) fractions; a
        hard-coded newton figure would desynchronise for any other athlete.
        """
        tol = load_canonical_v2_thresholds().tolerances
        gates = _GATES
        weight = float(body_mass_kg) * _G
        return cls(
            body_mass_kg=body_mass_kg,
            body_height_m=body_height_m,
            tau_max_nm=gates.max_actuator_torque_n_m,
            trunk_tau_max_nm=gates.max_actuator_torque_n_m,
            friction_mu=gates.max_friction_coefficient,
            min_loaded_fz_n=0.02 * weight,
            max_normal_force_n=gates.max_normal_force_bw_multiplier * weight,
            root_force_tol_n=tol["max_root_force_bw_fraction"] * weight,
            root_moment_tol_nm=tol["max_root_moment_bw_height_fraction"]
            * weight
            * float(body_height_m),
            grf_balance_tol_n=tol["max_grf_residual_bw_fraction"] * weight,
            min_cop_inside_fraction=gates.min_inside_support_polygon_fraction,
            max_club_tracking_error_m=tol["grip_position_rmse_m"],
            max_grip_closure_error_m=tol["grip_closure_max_m"],
            trunk_split_tol_rad=trunk_split_tol_rad,
            require_trunk_coupling=require_trunk_coupling,
            joint_tau_max_nm=dict(joint_tau_max_nm or {}),
        )


@dataclass(frozen=True)
class FootContactWrench:
    """Single-foot ground contacts and active 2D support patch polygon."""

    foot: str
    contacts: tuple[ContactPointRecord, ...]
    support_polygon_2d: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        """Validate foot label and polygon capacity."""
        if not self.foot.strip():
            raise ValueError("foot must be non-empty")
        if len(self.support_polygon_2d) < 3:
            raise ValueError("support_polygon_2d needs at least 3 vertices")


@dataclass(frozen=True)
class InverseDynamicsFrame:
    """One canonical-v2 solver frame: torques, GRF wrenches, and root residual."""

    frame_index: int
    time_s: float
    q_rad: tuple[float, ...]
    joint_torques_nm: Mapping[str, float]
    root_residual_force_n: tuple[float, float, float]
    root_residual_moment_nm: tuple[float, float, float]
    foot_wrenches: tuple[FootContactWrench, ...]
    trunk_angles_rad: Mapping[str, float] = field(default_factory=dict)
    club_tracking_error_m: float = 0.0
    grip_closure_error_m: float = 0.0
    com_accel_z_m_s2: float | None = None

    def __post_init__(self) -> None:
        """Validate frame scalars, torques, root wrenches, and trunk evidence."""
        _chk(self, (), ("club_tracking_error_m", "grip_closure_error_m"))
        if self.com_accel_z_m_s2 is not None:
            _req("com_accel_z_m_s2", self.com_accel_z_m_s2)
        if isinstance(self.frame_index, bool) or self.frame_index < 0:
            raise ValueError("frame_index must be >= 0")
        for v in (self.time_s, *self.q_rad):
            _req("q_or_t", v)
        for v in (*self.root_residual_force_n, *self.root_residual_moment_nm):
            _req("root", v)
        tau = {str(k): _req(k, float(v)) for k, v in self.joint_torques_nm.items()}
        object.__setattr__(self, "joint_torques_nm", MappingProxyType(tau))
        unknown = sorted({str(k) for k in self.trunk_angles_rad} - set(_TRUNK_COORDS))
        if unknown:
            raise ValueError(f"trunk_angles_rad names non-V2_TRUNK keys {unknown}")
        angles = {
            str(k): _req(f"trunk_angles_rad[{k}]", float(v))
            for k, v in self.trunk_angles_rad.items()
        }
        object.__setattr__(self, "trunk_angles_rad", MappingProxyType(angles))


@dataclass(frozen=True)
class RepairConfig:
    """Capped iterative perturbation budget and tolerance bounds for repair."""

    max_iters: int = 10
    max_delta_q_rad: float = 0.02
    step_size_rad: float = 0.005
    max_club_tracking_error_m: float = 0.04
    max_grip_closure_error_m: float = 0.005

    def __post_init__(self) -> None:
        """Validate positive iteration cap, perturbation limit, and tolerances."""
        if isinstance(self.max_iters, bool) or self.max_iters < 1:
            raise ValueError("max_iters must be >= 1")
        pos = ("max_delta_q_rad", "step_size_rad")
        _chk(self, pos, ("max_club_tracking_error_m", "max_grip_closure_error_m"))
        if self.step_size_rad > self.max_delta_q_rad:
            raise ValueError("step_size_rad must not exceed max_delta_q_rad")


@dataclass(frozen=True)
class InverseDynamicsGateResult:
    """Aggregated feasibility gate and optional capped-repair outcome.

    ``cop_inside_fraction`` and ``cop_excursion_count`` are counted over frames,
    the unit ``min_inside_support_polygon_fraction`` is documented in.
    ``trunk_coupling_checked`` records whether the coupling channel was asked to
    run, so ``passed=True`` cannot be read as verified coupling after an opt-out.
    """

    passed: bool
    failure_reasons: tuple[str, ...]
    failing_frame_indices: tuple[int, ...]
    peak_torque_nm: float
    peak_trunk_torque_nm: float
    min_normal_force_n: float
    peak_normal_force_n: float
    peak_friction_ratio: float
    cop_excursion_count: int
    cop_inside_fraction: float
    peak_root_force_n: float
    peak_root_moment_nm: float
    peak_club_tracking_error_m: float
    peak_grip_closure_error_m: float
    grf_vertical_imbalance_n: float
    peak_trunk_split_residual_rad: float
    loaded_contact_frames: int
    trunk_coupling_checked: bool
    repair_attempted: bool = False
    repair_succeeded: bool = False
    repair_iterations: int = 0
    max_applied_delta_q_rad: float = 0.0
    frames: tuple[InverseDynamicsFrame, ...] = ()


def _check_foot(
    w: FootContactWrench, th: DynamicsFeasibilityThresholds, reasons: set[str]
) -> tuple[float | None, float, float, int, int]:
    """Check unilateral normal force, friction cone, and peak force for one foot.

    Returns ``(min_contact_fz_or_None, resultant_fz, friction_ratio, cop_inside,
    cop_checked)``. A contact below the load floor is counted as *checked* but
    not *inside*, so raising ``min_loaded_fz_n`` cannot silently drop the
    support-polygon channel. The gate aggregates these per foot into a
    per-frame verdict; see :func:`evaluate_inverse_dynamics_gate`.
    """
    gz = th.ground_z_m
    nf, _, cop = compute_wrench_cop(w.contacts, (0.0, 0.0, gz), gz, th.min_loaded_fz_n)
    fz, sx, sy = float(nf[2]), float(nf[0]), float(nf[1])
    if not w.contacts:
        return None, 0.0, 0.0, 0, 0
    per_contact = [float(c.force_n[2]) for c in w.contacts]
    min_fz = min(per_contact)
    if min(min_fz, fz) < 0.0:
        reasons.add("unilateral_normal_force_breach")
    shear = math.hypot(sx, sy)
    ratio = shear / fz if fz > 0.0 else (shear / 1e-6 if shear > 1e-9 else 0.0)
    if (shear > th.friction_mu * fz + 1e-12) if fz > 0.0 else (shear > 1e-9):
        reasons.add("friction_cone_breach")
    if abs(fz) > th.max_normal_force_n:
        reasons.add("peak_normal_force_exceeded")
    if cop is None:
        reasons.add("cop_unresolved_below_load_floor")
        return min_fz, fz, ratio, 0, 1
    inside = int(point_in_polygon_2d((cop[0], cop[1]), w.support_polygon_2d))
    return min_fz, fz, ratio, inside, 1


def _check_joint_torques(
    torques: Mapping[str, float],
    th: DynamicsFeasibilityThresholds,
    fr: set[str],
) -> tuple[float, float]:
    """Return ``(peak_torque, peak_trunk_torque)`` and record any torque breach."""
    pt = ptr = 0.0
    for jnt, val in torques.items():
        mag, trunk = abs(val), is_trunk_coordinate(jnt)
        pt = max(pt, mag)
        ptr = max(ptr, mag) if trunk else ptr
        jmax = th.joint_tau_max_nm.get(jnt, th.tau_max_nm)
        lim = min(jmax, th.trunk_tau_max_nm) if trunk else jmax
        if mag > lim:
            fr.add(_MSG_TRUNK if trunk else _MSG_TAU)
    return pt, ptr


def _check_frame_residuals(
    f: InverseDynamicsFrame,
    fz_sum: float,
    th: DynamicsFeasibilityThresholds,
    fr: set[str],
) -> tuple[float, float, float, float]:
    """Check GRF balance, trunk coupling, root residuals, and tracking tolerances."""
    imbalance = split = 0.0
    if f.com_accel_z_m_s2 is None:
        fr.add("com_vertical_accel_missing")
    else:
        expected_fz = th.body_mass_kg * (_G + f.com_accel_z_m_s2)
        imbalance = abs(fz_sum - expected_fz)
        if imbalance > th.grf_balance_tol_n:
            fr.add("grf_vertical_balance_breach")
    if th.require_trunk_coupling:
        missing = [c for c in _TRUNK_COORDS if c not in f.trunk_angles_rad]
        if missing:
            fr.add("trunk_coupling_evidence_missing")
        else:
            split = trunk_split_residual_rad(f.trunk_angles_rad)
            if split > th.trunk_split_tol_rad:
                fr.add("trunk_coupling_split_violated")
    rf = math.sqrt(sum(v * v for v in f.root_residual_force_n))
    rm = math.sqrt(sum(v * v for v in f.root_residual_moment_nm))
    if rf > th.root_force_tol_n:
        fr.add("root_residual_force_exceeded")
    if rm > th.root_moment_tol_nm:
        fr.add("root_residual_moment_exceeded")
    if f.club_tracking_error_m > th.max_club_tracking_error_m:
        fr.add("club_tracking_tolerance_exceeded")
    if f.grip_closure_error_m > th.max_grip_closure_error_m:
        fr.add("grip_closure_tolerance_exceeded")
    return imbalance, split, rf, rm


def evaluate_inverse_dynamics_gate(
    frames: Sequence[InverseDynamicsFrame], th: DynamicsFeasibilityThresholds
) -> InverseDynamicsGateResult:
    """Audit solver output against the contract torque, GRF/CoP and root gates."""
    if not frames:
        raise ValueError("frames must be non-empty")
    reasons: set[str] = set()
    bad: list[int] = []
    pt = ptr = pmu = prf = prm = ptrk = pgrp = pim = ptsr = 0.0
    pfz, mfz = 0.0, float("inf")
    exc = frames_inside = loaded_frames = 0
    for f in frames:
        fr: set[str] = set()
        f_pt, f_ptr = _check_joint_torques(f.joint_torques_nm, th, fr)
        pt, ptr = max(pt, f_pt), max(ptr, f_ptr)
        fz_sum = 0.0
        frame_checked = frame_inside = 0
        for w in f.foot_wrenches:
            wfz, wsum, wmu, win, wchk = _check_foot(w, th, fr)
            if wfz is not None:
                mfz = min(mfz, wfz)
                pfz = max(pfz, abs(wsum))
                fz_sum += wsum
                frame_checked += wchk
                frame_inside += win
            pmu = max(pmu, wmu)
        if frame_checked:
            # Every frame that contributes a CoP check contributes exactly one
            # vote to the fraction, so loaded_frames is the denominator.
            loaded_frames += 1
            # The contract's unit is frames, so a frame is supported only when
            # every foot checked in it is inside its own patch. Averaging the
            # per-foot results instead would credit a whole-frame miss as half
            # a success and let one swing pass here and fail acceptance.py.
            supported = int(frame_inside == frame_checked)
            frames_inside += supported
            exc += 1 - supported
        imbalance, split, rf, rm = _check_frame_residuals(f, fz_sum, th, fr)
        pim, ptsr = max(pim, imbalance), max(ptsr, split)
        prf, prm = max(prf, rf), max(prm, rm)
        ptrk = max(ptrk, f.club_tracking_error_m)
        pgrp = max(pgrp, f.grip_closure_error_m)
        if fr:
            reasons.update(fr)
            bad.append(f.frame_index)
    fraction = (frames_inside / loaded_frames) if loaded_frames else 0.0
    if loaded_frames == 0:
        reasons.add("insufficient_ground_contact")
        mfz = 0.0
    elif fraction < th.min_cop_inside_fraction:
        reasons.add("cop_support_fraction_below_contract")
    rs = tuple(sorted(reasons))
    return InverseDynamicsGateResult(
        passed=not rs,
        failure_reasons=rs,
        failing_frame_indices=tuple(bad),
        peak_torque_nm=pt,
        peak_trunk_torque_nm=ptr,
        min_normal_force_n=mfz,
        peak_normal_force_n=pfz,
        peak_friction_ratio=pmu,
        cop_excursion_count=exc,
        cop_inside_fraction=fraction,
        peak_root_force_n=prf,
        peak_root_moment_nm=prm,
        peak_club_tracking_error_m=ptrk,
        peak_grip_closure_error_m=pgrp,
        grf_vertical_imbalance_n=pim,
        peak_trunk_split_residual_rad=ptsr,
        loaded_contact_frames=loaded_frames,
        trunk_coupling_checked=th.require_trunk_coupling,
        frames=tuple(frames),
    )


def _score(
    g: InverseDynamicsGateResult, th: DynamicsFeasibilityThresholds, cfg: RepairConfig
) -> tuple[bool, float]:
    """Return (tolerances_ok, violation_score) for capped perturbation search."""
    t_ok = g.peak_club_tracking_error_m <= cfg.max_club_tracking_error_m
    g_ok = g.peak_grip_closure_error_m <= cfg.max_grip_closure_error_m
    if g.passed and t_ok and g_ok:
        return True, 0.0
    pairs = (
        (g.peak_torque_nm, th.tau_max_nm),
        (g.peak_trunk_torque_nm, th.trunk_tau_max_nm),
        (g.peak_root_force_n, th.root_force_tol_n),
        (g.peak_root_moment_nm, th.root_moment_tol_nm),
        (g.grf_vertical_imbalance_n, th.grf_balance_tol_n),
    )
    s = float(g.cop_excursion_count)
    s += max(0.0, th.min_cop_inside_fraction - g.cop_inside_fraction)
    s += max(0.0, -g.min_normal_force_n) / max(th.body_mass_kg * _G, 1.0)
    s += max(0.0, g.peak_friction_ratio - th.friction_mu)
    s += max(0.0, g.peak_normal_force_n - th.max_normal_force_n) / max(
        th.max_normal_force_n, 1.0
    )
    s += max(0.0, g.peak_trunk_split_residual_rad - th.trunk_split_tol_rad)
    s += sum(max(0.0, v - lim) / max(lim, 1.0) for v, lim in pairs)
    s += 10.0 * max(0.0, g.peak_club_tracking_error_m - cfg.max_club_tracking_error_m)
    s += 100.0 * max(0.0, g.peak_grip_closure_error_m - cfg.max_grip_closure_error_m)
    return (t_ok and g_ok), (1.0 if (not g.passed and s == 0.0) else s)


def _cand(
    cur: tuple[InverseDynamicsFrame, ...],
    orig: tuple[InverseDynamicsFrame, ...],
    bad: set[int],
    dof_delta: tuple[int, float],
    cap: float,
) -> tuple[InverseDynamicsFrame, ...]:
    """Perturb one DOF on failing frames within +/- cap of original posture."""
    dof, delta = dof_delta
    out: list[InverseDynamicsFrame] = []
    for c, o in zip(cur, orig, strict=True):
        if c.frame_index not in bad:
            out.append(c)
        else:
            q = list(c.q_rad)
            q[dof] = min(o.q_rad[dof] + cap, max(o.q_rad[dof] - cap, q[dof] + delta))
            out.append(replace(c, q_rad=tuple(q)))
    return tuple(out)


def repair_dynamically_infeasible_trajectory(
    frames: Sequence[InverseDynamicsFrame],
    th: DynamicsFeasibilityThresholds,
    cfg: RepairConfig,
    evaluator: Evaluator,
) -> InverseDynamicsGateResult:
    """Apply capped perturbation to fix dynamics breaches preserving tolerances.

    Preconditions: ``frames`` is non-empty and every frame carries a non-empty
    ``q_rad``, since repair perturbs one generalised coordinate at a time.
    """
    orig = cur = tuple(frames)
    if not cur:
        raise ValueError("frames must be non-empty")
    if any(not f.q_rad for f in cur):
        raise ValueError("q_rad must be non-empty on every frame to repair")
    gate = evaluate_inverse_dynamics_gate(cur, th)
    iters, cap = 0, cfg.max_delta_q_rad
    step = cfg.step_size_rad
    tol_ok, cur_s = _score(gate, th, cfg)
    while iters < cfg.max_iters and not (gate.passed and tol_ok):
        iters += 1
        bf, bg, bs, bad = cur, gate, cur_s, set(gate.failing_frame_indices)
        for dof in range(len(cur[0].q_rad)):
            for sgn in (1.0, -1.0):
                co = tuple(evaluator(_cand(cur, orig, bad, (dof, sgn * step), cap)))
                cg = evaluate_inverse_dynamics_gate(co, th)
                ok_t, cs = _score(cg, th, cfg)
                if ok_t and cs < bs:
                    bf, bg, bs = co, cg, cs
        if bs >= cur_s:
            break
        cur, gate, cur_s = bf, bg, bs
        tol_ok, _ = _score(gate, th, cfg)
    dq = 0.0
    for f1, f2 in zip(cur, orig, strict=True):
        dq = max(dq, *(abs(a - b) for a, b in zip(f1.q_rad, f2.q_rad, strict=True)))
    reasons = set(gate.failure_reasons)
    if gate.peak_club_tracking_error_m > cfg.max_club_tracking_error_m:
        reasons.add("club_tracking_tolerance_exceeded")
    if gate.peak_grip_closure_error_m > cfg.max_grip_closure_error_m:
        reasons.add("grip_closure_tolerance_exceeded")
    ok, rs = not reasons, tuple(sorted(reasons))
    kw: dict[str, object] = {
        "passed": ok,
        "failure_reasons": rs,
        "repair_attempted": True,
        "repair_succeeded": ok,
        "repair_iterations": iters,
        "max_applied_delta_q_rad": dq,
        "frames": cur,
    }
    return replace(gate, **kw)  # type: ignore[arg-type]


def coupled_trunk_angles(
    lumbar_by_axis: Mapping[str, float], *, law_id: str = "bruno2015_regional"
) -> dict[str, float]:
    """Build V2_TRUNK angles whose split follows the cited regional prior.

    ``lumbar_by_axis`` keys are ``flexion``, ``lateral_bending`` and
    ``axial_rotation``. The thoracic value of each axis is the lumbar one
    scaled by that axis' own ratio, so the six coordinates of an uncoupled
    spine are not represented by a single number.
    """
    ratios = trunk_coupling_ratios(RegionalPrior.from_coupling_law(law_id))
    out: dict[str, float] = {}
    for coord in _TRUNK_COORDS:
        prefix, stem = coord.split("_", 1)
        lumbar = float(lumbar_by_axis[stem])
        out[coord] = lumbar if prefix == "lumbar" else ratios[stem] * lumbar
    return out


def build_irreparable_dynamics_fixture(
    num_frames: int = 4, n_dofs: int = 4
) -> tuple[InverseDynamicsFrame, ...]:
    """Build a deterministic trajectory whose demands cannot be repaired."""
    if num_frames < 1 or n_dofs < 1:
        raise ValueError("num_frames and n_dofs must be >= 1")
    q0 = tuple(0.0 for _ in range(n_dofs))
    tau = {"lumbar_flexion": 1800.0, "wrist_flex": 950.0}
    fz, rf, rm = (0.0, 0.0, 9000.0), (1200.0, 0.0, 800.0), (450.0, 0.0, 0.0)
    cpr, fcw = ContactPointRecord, FootContactWrench
    angles = coupled_trunk_angles(
        {"flexion": 0.4, "lateral_bending": 0.1, "axial_rotation": 0.2}
    )
    out: list[InverseDynamicsFrame] = []
    for i in range(num_frames):
        c1 = cpr(f"l_{i}", "l", "left", (0.12, 0.0, 0.0), fz)
        c2 = cpr(f"r_{i}", "r", "right", (0.12, 0.3, 0.0), fz)
        ws = (fcw("left", (c1,), _PL), fcw("right", (c2,), _PR))
        out.append(
            InverseDynamicsFrame(
                i, 0.01 * i, q0, tau, rf, rm, ws, angles, com_accel_z_m_s2=0.0
            )
        )
    return tuple(out)
