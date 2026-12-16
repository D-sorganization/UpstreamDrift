"""Wiffle/ProV1 pre-impact equivalence and impact badge gate (#15787, slice 5)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.motion_matching.club_only.impact_badge_gate import (
    CANONICAL_PRE_IMPACT_LIMITS,
    ImpactImpulseBounds,
    ImpactImpulseSample,
    PreImpactMetrics,
    PreImpactThresholdRelaxationError,
    ProvenanceBadgeContractError,
    ReplayBadgeInput,
    audit_impact_impulse_interval,
    emit_interval_provenance_badge,
    evaluate_pre_impact_equivalence,
)

pytestmark = pytest.mark.unit

_SRC = (
    Path(__file__).resolve().parents[4]
    / "src/shared/python/motion_matching/club_only/impact_badge_gate.py"
)
_BOUNDS = ImpactImpulseBounds(j_min_ns=1.5, j_max_ns=3.5, consistency_tol_ns=1e-6)


def _check(cond: bool, msg: str = "") -> None:
    if not cond:
        raise AssertionError(msg)


def _vec(y: float) -> np.ndarray:
    return np.array([0.0, y, 0.0], dtype=np.float64)


def _sample(v_post: float, j_cand: float) -> ImpactImpulseSample:
    return ImpactImpulseSample(
        frame_id="z_up_rh",
        ball_type="ProV1",
        club_mass_kg=0.200,
        v_club_pre_mps=_vec(45.0),
        v_club_post_mps=_vec(v_post),
        impulse_cand_ns=_vec(j_cand),
    )


def test_ac01_wiffle_prov1_pre_impact_equivalence_and_no_relaxation() -> None:
    base: dict[str, object] = {
        "frame_id": "z_up_rh",
        "pos_rmse_m": 0.004,
        "rot_rmse_rad": 0.010,
        "speed_err_mps": 0.30,
        "grip_closure_m": 0.003,
    }
    res_w = evaluate_pre_impact_equivalence(
        PreImpactMetrics(ball_type="Wiffle", **base)
    )
    res_p = evaluate_pre_impact_equivalence(PreImpactMetrics(ball_type="ProV1", **base))
    _check(res_w.passed is True and res_p.passed is True, "valid trials must pass")
    _check(res_w.applied_limits == res_p.applied_limits == CANONICAL_PRE_IMPACT_LIMITS)

    breach = {**base, "pos_rmse_m": 0.006}
    fail_w = evaluate_pre_impact_equivalence(
        PreImpactMetrics(ball_type="Wiffle", **breach)
    )
    fail_p = evaluate_pre_impact_equivalence(
        PreImpactMetrics(ball_type="ProV1", **breach)
    )
    _check(fail_w.passed is False and fail_p.passed is False)
    _check(fail_w.failed_gates == fail_p.failed_gates == ("PRE_POS_RMSE",))

    with pytest.raises(PreImpactThresholdRelaxationError):
        evaluate_pre_impact_equivalence(
            PreImpactMetrics(ball_type="Wiffle", **base),
            limits_override={"pos_rmse_max_m": 0.008},
        )
    with pytest.raises(PreImpactThresholdRelaxationError):
        evaluate_pre_impact_equivalence(
            PreImpactMetrics(ball_type="Wiffle", **base),
            limits_override={"unknown_limit": 0.001},
        )
    tightened = evaluate_pre_impact_equivalence(
        PreImpactMetrics(ball_type="ProV1", **base),
        limits_override={"pos_rmse_max_m": 0.003},
    )
    _check(tightened.failed_gates == ("PRE_POS_RMSE",), "tightening must be honored")


def test_ac02_impact_impulse_interval_accepts_consistent_passive_impact() -> None:
    report = audit_impact_impulse_interval(_sample(34.0, -2.2), _BOUNDS)
    _check(report.passed is True and report.failed_gates == ())
    _check(abs(report.impulse_norm_ns - 2.2) <= 1e-12)
    _check(report.delta_ke_club_j < 0.0 and report.impulse_work_j < 0.0)


def test_ac03_impact_impulse_rejects_bounds_mismatch_and_energy_gain() -> None:
    r_low = audit_impact_impulse_interval(_sample(44.5, -0.1), _BOUNDS)
    _check(r_low.passed is False and "IMPULSE_OUT_OF_INTERVAL" in r_low.failed_gates)

    r_mis = audit_impact_impulse_interval(_sample(34.0, -2.5), _BOUNDS)
    _check(r_mis.passed is False and "IMPULSE_MOMENTUM_MISMATCH" in r_mis.failed_gates)

    r_gain = audit_impact_impulse_interval(_sample(55.0, 2.0), _BOUNDS)
    _check(r_gain.passed is False and "IMPACT_ENERGY_GAIN" in r_gain.failed_gates)

    with pytest.raises(ValueError):
        ImpactImpulseBounds(j_min_ns=3.5, j_max_ns=1.5)


def test_ac04_deterministic_interval_scoped_badge_emission() -> None:
    common: dict[str, object] = {
        "t_address_s": 0.0,
        "t_impact_s": 0.85,
        "t_finish_s": 1.40,
        "pre_drift_budget_m": 0.005,
        "post_drift_budget_m": 0.015,
    }

    def emit(pre: bool, post: bool, pre_d: float, post_d: float, **kw: object):
        return emit_interval_provenance_badge(
            ReplayBadgeInput(
                pre_impact_passed=pre,
                post_impact_passed=post,
                pre_drift_m=pre_d,
                post_drift_m=post_d,
                **common,  # type: ignore[arg-type]
                **kw,  # type: ignore[arg-type]
            )
        )

    r_full = emit(True, True, 0.003, 0.010)
    _check(r_full.provenance_badge == "full-swing-replayed")
    _check(r_full.replayed_interval_s == (0.0, 1.40))
    _check(len(r_full.receipt_sha256) == 64)
    _check(r_full.receipt_sha256 == emit(True, True, 0.003, 0.010).receipt_sha256)

    r_pre = emit(True, False, -0.0, 0.030)
    r_pre_pos = emit(True, False, 0.0, 0.030)
    _check(r_pre.provenance_badge == "pre-impact-replayed")
    _check(r_pre.replayed_interval_s == (0.0, 0.85))
    _check(r_pre.receipt_sha256 == r_pre_pos.receipt_sha256, "-0.0 must normalize")

    _check(emit(True, True, 0.003, 0.020).provenance_badge == "pre-impact-replayed")

    r_kin = emit(False, True, 0.009, 0.005)
    _check(r_kin.provenance_badge == "kinematic-only")
    _check(r_kin.replayed_interval_s == (0.0, 0.0))
    _check(emit(True, True, 0.009, 0.005).provenance_badge == "kinematic-only")

    with pytest.raises(ProvenanceBadgeContractError):
        emit(False, False, 0.010, 0.020, claimed_badge="full-swing-replayed")
    with pytest.raises(ProvenanceBadgeContractError):
        emit(True, True, 0.003, 0.010, claimed_badge="gold-star")
    agreed = emit(True, True, 0.003, 0.010, claimed_badge="full-swing-replayed")
    _check(agreed.provenance_badge == "full-swing-replayed")

    with pytest.raises(ValueError):
        emit_interval_provenance_badge(
            ReplayBadgeInput(
                t_address_s=1.0,
                t_impact_s=0.85,
                t_finish_s=1.40,
                pre_impact_passed=True,
                post_impact_passed=True,
                pre_drift_m=0.0,
                post_drift_m=0.0,
                pre_drift_budget_m=0.005,
                post_drift_budget_m=0.015,
            )
        )


def test_ac05_pre_coercion_hygiene_frame_and_immutability() -> None:
    v_pre, v_post, j_cand = _vec(45.0), _vec(34.0), _vec(-2.2)
    snapshot = (v_pre.tobytes(), v_post.tobytes(), j_cand.tobytes())

    audit_impact_impulse_interval(
        ImpactImpulseSample("z_up_rh", "ProV1", 0.2, v_pre, v_post, j_cand), _BOUNDS
    )
    _check((v_pre.tobytes(), v_post.tobytes(), j_cand.tobytes()) == snapshot)

    with pytest.raises(TypeError):
        PreImpactMetrics("Wiffle", "z_up_rh", True, 0.01, 0.2, 0.002)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        PreImpactMetrics("Wiffle", "z_up_rh", np.bool_(True), 0.01, 0.2, 0.002)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PreImpactMetrics("Wiffle", "z_up_rh", float("inf"), 0.01, 0.2, 0.002)
    with pytest.raises(ValueError):
        PreImpactMetrics("Range", "z_up_rh", 0.001, 0.01, 0.2, 0.002)
    with pytest.raises(ValueError):
        ImpactImpulseSample("y_up_lh", "ProV1", 0.2, v_pre, v_post, j_cand)
    with pytest.raises(ValueError):
        ImpactImpulseSample("z_up_rh", "ProV1", 0.2, _vec(float("nan")), v_post, j_cand)
    with pytest.raises(TypeError):
        ImpactImpulseSample(
            "z_up_rh", "ProV1", 0.2, np.array([True, False, True]), v_post, j_cand
        )
    with pytest.raises(ValueError):
        ImpactImpulseSample("z_up_rh", "ProV1", 0.0, v_pre, v_post, j_cand)
    with pytest.raises(ValueError):
        ImpactImpulseSample("z_up_rh", "ProV1", 0.2, np.zeros(4), v_post, j_cand)


def test_ac06_zero_bare_assert_or_print_in_src() -> None:
    tree = ast.parse(_SRC.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        _check(not isinstance(node, ast.Assert), "bare assert forbidden in src/")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            _check(node.func.id != "print", "print() forbidden in src/")
