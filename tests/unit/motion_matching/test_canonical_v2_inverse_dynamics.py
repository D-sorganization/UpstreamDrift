"""TDD unit tests for the canonical-v2 dynamics feasibility gate (WP4, #15787).

Every gate branch is driven with an input that makes it fire, and each budget is
asserted against the repository contract it derives from rather than a literal
copied into the test.
"""

from __future__ import annotations

from collections.abc import Sequence
import math
from dataclasses import replace

import pytest

from src.shared.python.biomechanics.cop_grf_replay_harness import (
    ContactPointRecord as CPR,
)
from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.motion_matching.acceptance import AcceptanceGates
from src.shared.python.motion_matching.club_only.canonical_v2_dynamics import (
    DynamicsFeasibilityThresholds as Thr,
    FootContactWrench as FCW,
    InverseDynamicsFrame as IDF,
    RepairConfig as RCfg,
    build_irreparable_dynamics_fixture as build_irrep,
    coupled_trunk_angles,
    evaluate_inverse_dynamics_gate as eval_gate,
    is_trunk_coordinate,
    repair_dynamically_infeasible_trajectory as repair_traj,
    trunk_split_residual_rad,
)
from src.shared.python.motion_matching.club_only import canonical_v2_dynamics
from src.shared.python.motion_matching.club_only.canonical_v2_trial import (
    load_canonical_v2_thresholds,
)
from src.shared.python.motion_matching.full_body_migration import RegionalPrior
from src.shared.python.motion_matching.full_body_v2 import V2_TRUNK
from src.shared.python.motion_matching.full_body_v2 import (
    is_trunk_coordinate as authority_is_trunk,
)
from src.shared.python.motion_matching.full_body_v2_coupling import (
    trunk_coupling_ratios,
)

pytestmark = pytest.mark.unit
_G = float(GRAVITY_M_S2)
_MASS, _HEIGHT = 80.0, 1.85
_WEIGHT = _MASS * _G
_PL = ((0.0, -0.05), (0.24, -0.05), (0.24, 0.05), (0.0, 0.05))
_PR = ((0.0, 0.25), (0.24, 0.25), (0.24, 0.35), (0.0, 0.35))
_AXES = {"flexion": 0.4, "lateral_bending": 0.1, "axial_rotation": 0.2}
_ANGLES = coupled_trunk_angles(_AXES)


def _f(idx: int, **kw: object) -> IDF:
    """Build a contract-feasible frame with optional fault overrides."""
    tau = kw.get("tau") or {"lumbar_flexion": 45.0, "wrist_flex": 85.0}
    half = _WEIGHT / 2.0
    lf = kw.get("lf", (2.0, 1.0, half))
    rf2 = kw.get("rf2", (-2.0, 1.0, half))
    lm, lmr = kw.get("lm", (0.0, 0.0, 0.0)), kw.get("lmr", (0.0, 0.0, 0.0))
    rf, rm = kw.get("rf", (1.0, -1.0, 2.0)), kw.get("rm", (0.5, -0.5, 0.5))
    ws = kw.get("ws")
    if ws is None:
        c1 = CPR(f"l_{idx}", "foot_l", "left", (0.12, 0.0, 0.0), lf, lm)  # type: ignore[arg-type]
        c2 = CPR(f"r_{idx}", "foot_r", "right", (0.12, 0.3, 0.0), rf2, lmr)  # type: ignore[arg-type]
        ws = (FCW("left", (c1,), _PL), FCW("right", (c2,), _PR))
    return IDF(
        idx,
        0.01 * idx,
        kw.get("q", (0.0, 0.0, 0.0, 0.0)),  # type: ignore[arg-type]
        tau,  # type: ignore[arg-type]
        rf,  # type: ignore[arg-type]
        rm,  # type: ignore[arg-type]
        tuple(ws),  # type: ignore[arg-type]
        kw.get("angles", _ANGLES),  # type: ignore[arg-type]
        kw.get("trk", 0.01),  # type: ignore[arg-type]
        kw.get("grp", 0.001),  # type: ignore[arg-type]
        com_accel_z_m_s2=kw.get("com_accel_z_m_s2", 0.0),  # type: ignore[arg-type]
    )


def _thr(**over: object) -> Thr:
    """Contract-derived thresholds with optional field overrides."""
    base = Thr.from_pinned_contract(_MASS, _HEIGHT)
    return base if not over else replace(base, **over)  # type: ignore[arg-type]


def test_thresholds_derive_from_the_pinned_contract() -> None:
    """Budgets trace to the SHA-pinned #15787 contract and AcceptanceGates."""
    tol = load_canonical_v2_thresholds().tolerances
    gates = AcceptanceGates()
    th = _thr()
    assert th.tau_max_nm == gates.max_actuator_torque_n_m
    assert th.friction_mu == gates.max_friction_coefficient
    assert th.min_cop_inside_fraction == gates.min_inside_support_polygon_fraction
    assert th.max_club_tracking_error_m == tol["grip_position_rmse_m"]
    assert th.max_grip_closure_error_m == tol["grip_closure_max_m"]
    assert th.root_force_tol_n == pytest.approx(
        tol["max_root_force_bw_fraction"] * _WEIGHT
    )
    assert th.root_moment_tol_nm == pytest.approx(
        tol["max_root_moment_bw_height_fraction"] * _WEIGHT * _HEIGHT
    )
    assert th.grf_balance_tol_n == pytest.approx(
        tol["max_grf_residual_bw_fraction"] * _WEIGHT
    )
    assert th.max_normal_force_n == pytest.approx(
        gates.max_normal_force_bw_multiplier * _WEIGHT
    )
    assert pytest.approx(th.trunk_split_tol_rad, rel=1e-12) == math.radians(2.0)


def test_thresholds_follow_the_athlete_instead_of_a_hard_coded_newton_floor() -> None:
    """A different body mass rescales every bodyweight budget (#15886-4)."""
    light, heavy = (
        Thr.from_pinned_contract(50.0, _HEIGHT),
        Thr.from_pinned_contract(100.0, _HEIGHT),
    )
    assert heavy.root_force_tol_n / light.root_force_tol_n == pytest.approx(2.0)
    assert heavy.grf_balance_tol_n / light.grf_balance_tol_n == pytest.approx(2.0)
    assert heavy.max_normal_force_n / light.max_normal_force_n == pytest.approx(2.0)
    assert heavy.root_moment_tol_nm / light.root_moment_tol_nm == pytest.approx(2.0)
    assert heavy.tau_max_nm == light.tau_max_nm, "torque ceiling is not bodyweight"


def test_raising_the_load_floor_cannot_disable_cop_enforcement() -> None:
    """A huge floor fails construction; a sub-floor contact records a reason."""
    with pytest.raises(ValueError, match="sensor floor"):
        _thr(min_loaded_fz_n=1e12)
    with pytest.raises(ValueError, match="sensor floor"):
        _thr(min_loaded_fz_n=0.5 * _WEIGHT)
    light_floor = _thr(min_loaded_fz_n=0.2 * _WEIGHT)
    res = eval_gate([_f(0, lf=(0.0, 0.0, 100.0), rf2=(0.0, 0.0, 100.0))], light_floor)
    assert not res.passed
    assert "cop_unresolved_below_load_floor" in res.failure_reasons
    assert res.cop_inside_fraction == pytest.approx(0.0)
    assert res.loaded_contact_frames == 1


def test_zero_ground_contact_is_not_reported_as_feasible() -> None:
    """No loaded contact yields an explicit reason, not passed=True with 0 N."""
    empty = IDF(
        0,
        0.0,
        (0.0,) * 4,
        {"wrist_flex": 10.0},
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
        (),
        _ANGLES,
        0.01,
        0.001,
        com_accel_z_m_s2=0.0,
    )
    res = eval_gate([empty, empty], _thr())
    assert not res.passed
    assert "insufficient_ground_contact" in res.failure_reasons
    assert res.min_normal_force_n == 0.0
    assert res.loaded_contact_frames == 0
    assert res.cop_inside_fraction == pytest.approx(0.0)


def test_feasible_trajectory_and_each_named_breach() -> None:
    """The nominal trajectory passes; each breach class reports its own reason."""
    th = _thr()
    ok = eval_gate([_f(i) for i in range(6)], th)
    assert ok.passed and ok.failure_reasons == ()
    assert ok.cop_excursion_count == 0 and ok.cop_inside_fraction == pytest.approx(1.0)
    assert ok.min_normal_force_n == pytest.approx(_WEIGHT / 2.0)
    assert ok.loaded_contact_frames == 6
    assert ok.grf_vertical_imbalance_n == pytest.approx(0.0, abs=1e-9)

    rt = eval_gate([_f(0, tau={"lumbar_flexion": -240.0})], th)
    assert not rt.passed and "trunk_torque_ceiling_exceeded" in rt.failure_reasons
    assert rt.peak_trunk_torque_nm == pytest.approx(240.0)
    assert rt.failing_frame_indices == (0,)
    rn = eval_gate([_f(0, tau={"wrist_flex": 240.0})], th)
    assert "torque_ceiling_exceeded" in rn.failure_reasons
    fz = eval_gate([_f(0, lf=(0.0, 0.0, -25.0))], th)
    assert not fz.passed and "unilateral_normal_force_breach" in fz.failure_reasons
    assert fz.min_normal_force_n == pytest.approx(-25.0)
    mu = eval_gate([_f(0, lf=(600.0, 600.0, _WEIGHT / 2.0))], th)
    assert "friction_cone_breach" in mu.failure_reasons
    assert mu.peak_friction_ratio == pytest.approx(
        math.hypot(600.0, 600.0) / (_WEIGHT / 2.0)
    )
    rf = eval_gate([_f(0, rf=(12.0, 12.0, 0.0))], th)
    assert "root_residual_force_exceeded" in rf.failure_reasons
    assert rf.peak_root_force_n == pytest.approx(math.hypot(12.0, 12.0))
    rm = eval_gate([_f(0, rm=(0.0, 40.0, 0.0))], th)
    assert "root_residual_moment_exceeded" in rm.failure_reasons
    assert rm.peak_root_moment_nm == pytest.approx(40.0)
    trk = eval_gate([_f(0, trk=0.09, grp=0.02)], th)
    assert {
        "club_tracking_tolerance_exceeded",
        "grip_closure_tolerance_exceeded",
    } <= set(trk.failure_reasons)


def test_cop_verdict_reconciles_with_acceptance_gates() -> None:
    """One excursion in a long swing is allowed; a majority outside is not."""
    th = _thr()
    out = _f(0, lm=(0.0, -120.0, 0.0))
    single = eval_gate([out] + [_f(i) for i in range(1, 8)], th)
    assert single.cop_excursion_count == 1
    assert single.cop_inside_fraction == pytest.approx(7.0 / 8.0)
    assert single.passed, "85 % of frames inside is the contract on main"
    many = eval_gate([_f(i, lm=(0.0, -120.0, 0.0)) for i in range(4)], th)
    assert not many.passed
    assert "cop_support_fraction_below_contract" in many.failure_reasons
    assert many.cop_excursion_count == 4
    assert many.cop_inside_fraction == pytest.approx(0.0)
    assert many.cop_inside_fraction < th.min_cop_inside_fraction


def test_cop_fraction_counts_frames_not_foot_checks() -> None:
    """The budget's unit is frames, so a two-foot stance cannot dilute it.

    ``AcceptanceGates.min_inside_support_polygon_fraction`` is documented as
    "85 % of frames" and ``receipt_dynamics`` computes it as the mean of one
    boolean per frame. Averaging over ``(frame, foot)`` pairs instead reports a
    frame whose left CoP is outside as half-compliant, so the same swing clears
    WP4 at 21/24 = 0.875 and fails the shared acceptance gate at 9/12 = 0.75.
    """
    th = _thr()
    half_out = [_f(i, lm=(0.0, -120.0, 0.0)) for i in range(3)]
    clean = [_f(i) for i in range(3, 12)]
    res = eval_gate(half_out + clean, th)
    assert res.loaded_contact_frames == 12
    assert res.cop_excursion_count == 3
    assert res.cop_inside_fraction == pytest.approx(9.0 / 12.0)
    assert "cop_support_fraction_below_contract" in res.failure_reasons
    assert not res.passed, "a whole-frame excursion is a whole-frame miss"

    # When both feet miss together the two units agree, which is what pins the
    # difference to partial-frame dilution rather than to the fixture.
    both_out = [_f(i, lm=(0.0, -120.0, 0.0), lmr=(0.0, 120.0, 0.0)) for i in range(2)]
    worse = eval_gate(both_out + clean, th)
    assert worse.loaded_contact_frames == 11
    assert worse.cop_excursion_count == 2
    assert worse.cop_inside_fraction == pytest.approx(9.0 / 11.0)


def test_disabling_the_coupling_channel_is_recorded_on_the_result() -> None:
    """The opt-out must be legible from the result, not only from the thresholds.

    ``require_trunk_coupling=False`` is the caller's explicit way of switching
    the coupling channel off; a reader holding only the gate result could not
    tell "coupling verified" from "coupling never asked for", which is the same
    objection that removed the old ``trunk_coupled`` claim boolean.
    """
    uncoupled = {
        **_ANGLES,
        "thoracic_flexion": _ANGLES["lumbar_flexion"],
        "thoracic_lateral_bending": _ANGLES["lumbar_lateral_bending"],
        "thoracic_axial_rotation": _ANGLES["lumbar_axial_rotation"],
    }
    on = eval_gate([_f(0, angles=uncoupled)], _thr())
    assert not on.passed and on.trunk_coupling_checked is True
    assert on.peak_trunk_split_residual_rad > 0.1

    off = eval_gate([_f(0, angles=uncoupled)], _thr(require_trunk_coupling=False))
    assert off.passed and off.trunk_coupling_checked is False
    assert off.peak_trunk_split_residual_rad == 0.0, (
        "no residual was measured, so reporting one would be a fabricated number"
    )

    cfg = RCfg(max_iters=4, max_delta_q_rad=0.03, step_size_rad=0.01)
    rep = repair_traj(
        [_f(0, angles=uncoupled)],
        _thr(require_trunk_coupling=False),
        cfg,
        lambda c: tuple(c),
    )
    assert rep.trunk_coupling_checked is False, "repair must not imply it was checked"


def test_trunk_coupling_is_computed_from_angles_not_a_boolean() -> None:
    """The cited split is evaluated from the trunk angles (#15886-3)."""
    ratios = trunk_coupling_ratios(
        RegionalPrior.from_coupling_law("bruno2015_regional")
    )
    assert is_trunk_coordinate("lumbar_flexion") and is_trunk_coordinate(
        "thoracic_axial_rotation"
    )
    for other in ("pelvis_tilt", "chest_rot", "spine_bend", "trunk_flex", "hip_flex"):
        assert not is_trunk_coordinate(other), other
    for coord in V2_TRUNK.coordinates:
        assert is_trunk_coordinate(coord), coord
    assert trunk_split_residual_rad(_ANGLES) < 1e-12
    uncoupled = {
        **_ANGLES,
        "thoracic_flexion": _ANGLES["lumbar_flexion"],
        "thoracic_lateral_bending": _ANGLES["lumbar_lateral_bending"],
        "thoracic_axial_rotation": _ANGLES["lumbar_axial_rotation"],
    }
    assert trunk_split_residual_rad(uncoupled) > 0.1
    assert eval_gate([_f(0, angles=uncoupled)], _thr()).failure_reasons == (
        "trunk_coupling_split_violated",
    )
    missing = eval_gate([_f(0, angles={})], _thr())
    assert "trunk_coupling_evidence_missing" in missing.failure_reasons
    assert eval_gate([_f(0, angles={})], _thr(require_trunk_coupling=False)).passed
    with pytest.raises(ValueError, match="V2_TRUNK coordinate"):
        trunk_split_residual_rad({"lumbar_flexion": 0.1})
    with pytest.raises(ValueError, match="non-V2_TRUNK keys"):
        _f(0, angles={"pelvis_tilt": 0.1})
    assert ratios["flexion"] == pytest.approx(49.0 / 51.0)


def test_trunk_rule_is_the_shared_authority_not_a_wp4_copy() -> None:
    """WP4 must reuse ``full_body_v2``'s predicate, not re-declare one (#15888-5).

    Two independent copies of the trunk rule is precisely how WP4 and WP6 came
    to disagree about which DOFs are the trunk; identity against the authority
    module is what keeps them from drifting apart again.
    """
    assert canonical_v2_dynamics.is_trunk_coordinate is authority_is_trunk
    for name, want in (
        ("lumbar_flexion", True),
        ("THORACIC_AXIAL_ROTATION", True),
        ("pelvis_tilt", False),
        ("chest_rot", False),
        ("spine_bend", False),
        ("trunk_flex", False),
    ):
        assert authority_is_trunk(name) is want, name


def test_peak_normal_force_and_per_joint_capacity_are_enforced() -> None:
    """An upper GRF bound and the per-joint capacity map both bite (#15886-5)."""
    th = _thr(joint_tau_max_nm={"wrist_flex": 50.0})
    assert th.joint_tau_max_nm["wrist_flex"] == 50.0
    assert eval_gate([_f(0, tau={"wrist_flex": 40.0})], _thr()).passed
    cap_only = eval_gate([_f(0, tau={"wrist_flex": 60.0})], th)
    assert not cap_only.passed and "torque_ceiling_exceeded" in cap_only.failure_reasons
    assert cap_only.peak_torque_nm == pytest.approx(60.0)
    assert eval_gate([_f(0, tau={"wrist_flex": 60.0})], _thr()).passed, (
        "60 N-m is under the global ceiling, so the override is what rejects it"
    )
    frozen = th.joint_tau_max_nm
    with pytest.raises(TypeError):
        frozen["other"] = 1.0
    huge = eval_gate([_f(0, lf=(0.0, 0.0, 4000.0), rf2=(0.0, 0.0, 0.0))], th)
    assert "peak_normal_force_exceeded" in huge.failure_reasons
    assert huge.peak_normal_force_n > th.max_normal_force_n


def test_grf_balance_cross_checks_contacts_against_newton_vertical_demand() -> None:
    """Vertical GRF closes against m*(g + a_com,z), not static body weight."""
    th = _thr()
    light = eval_gate([_f(0, lf=(0.0, 0.0, 40.0), rf2=(0.0, 0.0, 40.0))], th)
    assert not light.passed and "grf_vertical_balance_breach" in light.failure_reasons
    assert light.grf_vertical_imbalance_n == pytest.approx(_WEIGHT - 80.0, rel=1e-9)
    within = _thr(grf_balance_tol_n=_WEIGHT)
    assert eval_gate([_f(0, lf=(0.0, 0.0, 40.0), rf2=(0.0, 0.0, 40.0))], within).passed

    # Dynamic golf downswing (~1.31 BW, a_com,z = +3.0 m/s^2) must pass when
    # total vertical GRF closes against m*(g + a_com,z).
    az = 3.0
    half_dyn = 0.5 * _MASS * (_G + az)
    dyn_frames = [
        _f(
            i,
            lf=(0.0, 0.0, half_dyn),
            rf2=(0.0, 0.0, half_dyn),
            rf=(0.0, 0.0, 0.0),
            rm=(0.0, 0.0, 0.0),
            com_accel_z_m_s2=az,
        )
        for i in range(10)
    ]
    dyn_ok = eval_gate(dyn_frames, th)
    assert dyn_ok.passed and dyn_ok.failure_reasons == ()
    assert dyn_ok.grf_vertical_imbalance_n == pytest.approx(0.0, abs=1e-9)

    # Same a_com,z = +3.0 m/s^2 with static GRF = m*g fails against m*(g + a_z).
    dyn_mismatch = eval_gate([_f(0, com_accel_z_m_s2=az)], th)
    assert not dyn_mismatch.passed
    assert "grf_vertical_balance_breach" in dyn_mismatch.failure_reasons
    assert dyn_mismatch.grf_vertical_imbalance_n == pytest.approx(_MASS * az, rel=1e-9)

    # Missing vertical CoM acceleration fails closed instead of assuming static.
    missing_az = eval_gate([_f(0, com_accel_z_m_s2=None)], th)
    assert not missing_az.passed
    assert "com_vertical_accel_missing" in missing_az.failure_reasons


def test_repair_converges_and_reports_falsifiable_budget_numbers() -> None:
    """Capped repair fixes a small breach; the reported numbers can be wrong."""
    th = _thr()
    cfg = RCfg(max_iters=12, max_delta_q_rad=0.03, step_size_rad=0.01)

    def _ev(cands: Sequence[IDF]) -> tuple[IDF, ...]:
        """Solver recompute: lumbar torque falls as q[0] rises, split stays cited."""

        def _one(f: IDF) -> IDF:
            q0 = f.q_rad[0]
            tau = {"lumbar_flexion": 260.0 - 3000.0 * q0, "wrist_flex": 85.0}
            angles = coupled_trunk_angles({**_AXES, "flexion": max(0.05, q0)})
            return _f(f.frame_index, q=f.q_rad, tau=tau, angles=angles)

        return tuple(_one(f) for f in cands)

    init = _ev([_f(i) for i in range(3)])
    assert not eval_gate(init, th).passed
    rep = repair_traj(init, th, cfg, _ev)
    assert rep.passed and rep.repair_attempted and rep.repair_succeeded
    assert 0 < rep.repair_iterations < cfg.max_iters
    assert rep.max_applied_delta_q_rad <= cfg.max_delta_q_rad + 1e-12
    assert rep.peak_club_tracking_error_m <= cfg.max_club_tracking_error_m
    assert rep.peak_grip_closure_error_m <= cfg.max_grip_closure_error_m


def test_repair_cap_binds_and_loops_terminate_on_their_own_terms() -> None:
    """The cap and the iteration guard are observable, not tautologies."""
    th = _thr()

    def _slow(cands: Sequence[IDF]) -> tuple[IDF, ...]:
        """Only 1 N·m of torque relief per 0.001 rad, so the cap is unreachable."""

        def _one(f: IDF) -> IDF:
            tau = {"lumbar_flexion": 260.0 - 1000.0 * f.q_rad[0], "wrist_flex": 85.0}
            angles = coupled_trunk_angles({**_AXES, "flexion": max(0.05, f.q_rad[0])})
            return _f(f.frame_index, q=f.q_rad, tau=tau, angles=angles)

        return tuple(_one(f) for f in cands)

    tight = RCfg(max_iters=3, max_delta_q_rad=0.01, step_size_rad=0.002)
    stuck = repair_traj(_slow([_f(0)]), th, tight, _slow)
    assert not stuck.passed and stuck.repair_attempted and not stuck.repair_succeeded
    assert stuck.repair_iterations == tight.max_iters, "stopped by the iteration guard"
    assert stuck.max_applied_delta_q_rad == pytest.approx(
        tight.max_iters * tight.step_size_rad
    ), "the iteration guard bound it, not the cap"

    roomy = RCfg(max_iters=4, max_delta_q_rad=0.03, step_size_rad=0.01)
    capped = repair_traj(_slow([_f(0)]), th, roomy, _slow)
    assert capped.max_applied_delta_q_rad == pytest.approx(roomy.max_delta_q_rad), (
        "the clamp is what stops the search, so the assertion can fail"
    )
    assert not capped.passed, "0.03 rad cannot clear a breach needing 0.06 rad"

    with pytest.raises(ValueError, match="step_size_rad"):
        RCfg(max_delta_q_rad=0.01, step_size_rad=0.05)


def test_repair_fails_closed_when_tolerances_conflict() -> None:
    """Clearing torque necessarily breaks club tracking, so repair reports failure."""
    th = _thr(max_club_tracking_error_m=0.02)
    cfg = RCfg(
        max_iters=8,
        max_delta_q_rad=0.03,
        step_size_rad=0.01,
        max_club_tracking_error_m=0.02,
    )

    def _conflict(cands: Sequence[IDF]) -> tuple[IDF, ...]:
        """Torque and tracking move in opposite directions along q[0]."""

        def _one(f: IDF) -> IDF:
            q0 = f.q_rad[0]
            tau = {"lumbar_flexion": max(100.0, 260.0 - 3000.0 * q0)}
            angles = coupled_trunk_angles({**_AXES, "flexion": max(0.05, q0)})
            return _f(
                f.frame_index,
                q=f.q_rad,
                tau=tau,
                angles=angles,
                trk=0.01 + 2.0 * abs(q0),
            )

        return tuple(_one(f) for f in cands)

    bad = repair_traj(_conflict([_f(0)]), th, cfg, _conflict)
    assert not bad.passed and bad.repair_attempted and not bad.repair_succeeded
    assert "trunk_torque_ceiling_exceeded" in bad.failure_reasons
    assert bad.repair_iterations == 1, (
        "every torque-relieving step breaks tracking, so no move is admissible"
    )
    assert bad.max_applied_delta_q_rad == pytest.approx(0.0)
    assert bad.peak_club_tracking_error_m <= cfg.max_club_tracking_error_m


def test_irreparable_fixture_strictly_rejected_even_after_repair() -> None:
    """Grossly impossible demands stay rejected, for breach reasons not timeouts."""
    th, cfg = _thr(), RCfg(max_iters=10, max_delta_q_rad=0.03, step_size_rad=0.01)
    fix = build_irrep()
    pre = eval_gate(fix, th)
    assert not pre.passed
    expected = {
        "trunk_torque_ceiling_exceeded",
        "torque_ceiling_exceeded",
        "root_residual_force_exceeded",
        "peak_normal_force_exceeded",
    }
    assert expected <= set(pre.failure_reasons)

    def _bounded(cands: Sequence[IDF]) -> tuple[IDF, ...]:
        """Perturbations inside the cap relieve the demands only marginally."""

        def _sc(o: IDF, c: IDF) -> IDF:
            dq = sum(abs(a - b) for a, b in zip(c.q_rad, o.q_rad, strict=True))
            s = max(0.85, 1.0 - 0.5 * dq)
            taus = {k: v * s for k, v in o.joint_torques_nm.items()}
            return IDF(
                c.frame_index,
                c.time_s,
                c.q_rad,
                taus,
                o.root_residual_force_n,
                o.root_residual_moment_nm,
                o.foot_wrenches,
                o.trunk_angles_rad,
                com_accel_z_m_s2=o.com_accel_z_m_s2,
            )

        return tuple(_sc(o, c) for o, c in zip(fix, cands, strict=True))

    rep = repair_traj(fix, th, cfg, _bounded)
    assert not rep.passed and rep.repair_attempted and not rep.repair_succeeded
    assert "trunk_torque_ceiling_exceeded" in rep.failure_reasons


def test_constructors_fail_closed_on_invalid_budgets() -> None:
    """Threshold, wrench and frame invariants reject nonsense rather than clamp."""
    for bad in (0.0, -1.0, float("nan"), True):
        with pytest.raises(ValueError):
            Thr.from_pinned_contract(bad, _HEIGHT)
    with pytest.raises(ValueError, match="min_cop_inside_fraction"):
        _thr(min_cop_inside_fraction=0.0)
    with pytest.raises(ValueError, match="friction_mu"):
        _thr(friction_mu=1.5)
    with pytest.raises(ValueError, match="non-empty"):
        FCW("  ", (), _PL)
    with pytest.raises(ValueError, match="at least 3 vertices"):
        FCW("left", (), ((0.0, 0.0), (1.0, 1.0)))
    with pytest.raises(ValueError, match="joint_tau_max_nm keys"):
        _thr(joint_tau_max_nm={" ": 10.0})
    with pytest.raises(ValueError, match="joint_tau_max_nm"):
        _thr(joint_tau_max_nm={"wrist_flex": -1.0})
    with pytest.raises(ValueError, match="frames must be non-empty"):
        eval_gate([], _thr())
    half = _WEIGHT / 2.0
    with pytest.raises(ValueError, match="q_or_t"):
        _f(0, q=(float("nan"), 0.0, 0.0, 0.0), lf=(0.0, 0.0, half))
    with pytest.raises(ValueError, match="com_accel_z_m_s2"):
        _f(0, com_accel_z_m_s2=float("nan"))
    with pytest.raises(ValueError, match="com_accel_z_m_s2"):
        _f(0, com_accel_z_m_s2=True)


def test_repair_rejects_inputs_it_cannot_perturb() -> None:
    """Repair states its preconditions instead of crashing on empty input."""
    th, cfg = _thr(), RCfg()

    def _ev(cands: Sequence[IDF]) -> tuple[IDF, ...]:
        """Identity solver: the precondition fires before any recompute."""
        return tuple(cands)

    with pytest.raises(ValueError, match="frames must be non-empty"):
        repair_traj([], th, cfg, _ev)
    with pytest.raises(ValueError, match="q_rad must be non-empty"):
        repair_traj([_f(0, q=())], th, cfg, _ev)
