"""SHOW-C3 (#14559) trust-region step gate, TDD/DbC suite for AC-01..AC-06.

Offline, zero-mock suite for spec band2-upstreamdrift-20261218-2908. The
spec's 9-parameter evaluate_trust_region_step is folded around a frozen
SplineTorqueBounds DTO so functions stay within the repository architecture
budget of 8 parameters; numeric acceptance behaviour is unchanged.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from src.shared.python import contracts
from src.shared.python.impact_optimization import show_c3_trust_region_step as c3
from src.shared.python.impact_optimization.show_c3_trust_region_step import (
    DECOMPOSITION_CONTRACT_14497,
    BindingConstraint,
    ImpactMetrics,
    ImpactTargetSpec,
    ReducedModelRegressionResult,
    ShowC3TrustRegionError,
    SplineTorqueBounds,
    TrustRegionConfig,
    apply_spline_torque_perturbation,
    check_impact_tolerances,
    evaluate_trust_region_step,
    run_reduced_model_determinism_gate,
)

pytestmark = pytest.mark.unit
_SRC = (
    Path(__file__).resolve().parents[3]
    / "src/shared/python/impact_optimization/show_c3_trust_region_step.py"
)


def _bounds(lo: np.ndarray, hi: np.ndarray, radius: float) -> SplineTorqueBounds:
    return SplineTorqueBounds(tau_min_nm=lo, tau_max_nm=hi, trust_radius_nm=radius)


def test_ac01_spline_perturbation_tr_projection_and_binding() -> None:
    curr = np.array([0.0, 0.0], dtype=np.float64)
    delta = np.array([3.0, 4.0], dtype=np.float64)
    cand, step_norm, binding = apply_spline_torque_perturbation(
        curr, delta, _bounds(np.array([-2.0, -2.0]), np.array([1.0, 2.0]), 2.5)
    )
    assert np.allclose(cand, [1.0, 2.0], atol=1e-12), f"Bad cand: {cand}"
    assert abs(step_norm - math.sqrt(5.0)) <= 1e-12, f"Bad step_norm: {step_norm}"
    assert cand.dtype == np.float64 and not cand.flags.writeable
    assert np.array_equal(curr, [0.0, 0.0]) and np.array_equal(delta, [3.0, 4.0])
    sides = [(b.index, b.side) for b in binding]
    assert (0, "upper") in sides and (1, "upper") in sides, f"Missing uppers: {sides}"
    assert sides == sorted(sides), "binding constraints must be sorted"


def test_ac02_rho_accept_expand_keep_reject_and_floor() -> None:
    curr = np.array([0.0, 0.0], dtype=np.float64)
    delta = np.array([0.6, 0.8], dtype=np.float64)
    lo = np.array([-5.0, -5.0], dtype=np.float64)
    hi = np.array([5.0, 5.0], dtype=np.float64)
    cfg = TrustRegionConfig(min_radius_nm=0.1, max_radius_nm=4.0)
    env1 = _bounds(lo, hi, 1.0)
    r_exp = evaluate_trust_region_step(curr, 10.0, 7.3, 3.0, delta, env1, cfg)
    assert r_exp.accepted and r_exp.decision == "ACCEPT_EXPAND", (
        f"Expected expand: {r_exp}"
    )
    assert abs(r_exp.rho - 0.90) <= 1e-12 and abs(r_exp.next_radius_nm - 2.0) <= 1e-12
    assert np.allclose(r_exp.next_theta_nm, [0.6, 0.8], atol=1e-12)
    assert r_exp.next_obj == 7.3 and r_exp.delta_norm_nm == pytest.approx(1.0)
    r_keep = evaluate_trust_region_step(curr, 10.0, 8.5, 3.0, delta, env1, cfg)
    assert r_keep.accepted and r_keep.decision == "ACCEPT_KEEP"
    assert abs(r_keep.rho - 0.50) <= 1e-12 and abs(r_keep.next_radius_nm - 1.0) <= 1e-12
    r_rej = evaluate_trust_region_step(curr, 10.0, 9.7, 3.0, delta, env1, cfg)
    assert not r_rej.accepted and r_rej.decision == "REJECT_SHRINK"
    assert np.array_equal(r_rej.next_theta_nm, curr) and r_rej.next_obj == 10.0
    assert abs(r_rej.next_radius_nm - 0.25) <= 1e-12 and not r_rej.radius_floor_hit
    r_nan = evaluate_trust_region_step(curr, 10.0, float("nan"), 3.0, delta, env1, cfg)
    assert not r_nan.accepted and np.array_equal(r_nan.next_theta_nm, curr)
    r_flr = evaluate_trust_region_step(
        curr, 10.0, 10.5, 1.0, delta, _bounds(lo, hi, 0.2), cfg
    )
    assert not r_flr.accepted and r_flr.radius_floor_hit
    assert abs(r_flr.next_radius_nm - 0.1) <= 1e-12


def test_ac03_impact_tolerances_and_non_widening() -> None:
    tgt = ImpactTargetSpec(0.0, 0.0, 0.0, 46.5)
    assert check_impact_tolerances(ImpactMetrics(0.5, -1.5, 1.0, 47.0), tgt)
    for bad in (
        ImpactMetrics(0.51, 0.0, 0.0, 46.5),
        ImpactMetrics(0.0, -1.51, 0.0, 46.5),
        ImpactMetrics(0.0, 0.0, 1.01, 46.5),
        ImpactMetrics(0.0, 0.0, 0.0, 47.01),
    ):
        assert not check_impact_tolerances(bad, tgt), f"Expected fail for {bad}"
    with pytest.raises(ShowC3TrustRegionError):
        ImpactTargetSpec(0.0, 0.0, 0.0, 46.5, face_atol_deg=0.6)
    for widened in ("path_atol_deg", "aoa_atol_deg", "speed_atol_mps"):
        with pytest.raises(ShowC3TrustRegionError):
            ImpactTargetSpec(0.0, 0.0, 0.0, 46.5, **{widened: 10.0})


def test_ac04_reduced_model_fixed_seed_determinism_and_ztcf_zvcf() -> None:
    theta0 = np.zeros(4, dtype=np.float64)
    env = _bounds(np.full(4, -3.0), np.full(4, 3.0), 1.0)
    tgt = ImpactTargetSpec(0.9, -0.9, 0.8, 47.5)
    baseline = ImpactMetrics(*(float(v) for v in c3._BASELINE_IMPACT))
    assert not check_impact_tolerances(baseline, tgt), "Gate must be able to fail"
    rng_before = np.random.get_state()[1].copy()
    res_a = run_reduced_model_determinism_gate(theta0, env, tgt, seed=0)
    res_b = run_reduced_model_determinism_gate(theta0, env, tgt, seed=0)
    assert np.array_equal(rng_before, np.random.get_state()[1]), "Global RNG mutated"
    assert res_a.converged and res_a.targets_met, f"Did not converge: {res_a}"
    assert res_a.decomposition_contract == DECOMPOSITION_CONTRACT_14497
    assert res_a.ztcf_zvcf_closure_err <= 1e-12
    assert res_a.targets_met == res_a.recompute_targets_met(tgt)
    history = res_a.objective_history
    assert len(history) >= 2
    assert all(b <= a for a, b in zip(history, history[1:], strict=False)), (
        "Non-monotone J"
    )
    assert np.array_equal(res_a.theta_opt_nm, res_b.theta_opt_nm)
    assert res_a.impact == res_b.impact
    assert res_a.binding_constraints == res_b.binding_constraints
    assert res_a.objective_history == res_b.objective_history
    assert not res_a.theta_opt_nm.flags.writeable


def test_ac04_forged_record_is_caught_by_recomputation() -> None:
    forged = ReducedModelRegressionResult(
        converged=True,
        iterations=1,
        seed=0,
        targets_met=True,
        binding_constraints=(),
        decomposition_contract=DECOMPOSITION_CONTRACT_14497,
        ztcf_zvcf_closure_err=0.0,
        theta_opt_nm=np.zeros(4),
        impact=ImpactMetrics(3.0, 3.0, 3.0, 40.0),
        objective_history=(1.0, 0.5),
    )
    assert forged.recompute_targets_met(ImpactTargetSpec(0.0, 0.0, 0.0, 46.5)) is False


@pytest.mark.parametrize("level", list(contracts.ContractLevel))
def test_ac03_unreached_target_raises_at_every_contract_level(
    level: contracts.ContractLevel,
) -> None:
    """OFF is what python -O resolves to; the gate must still fail closed."""
    env = _bounds(np.full(4, -0.01), np.full(4, 0.01), 1.0)
    tgt = ImpactTargetSpec(5.0, -5.0, 5.0, 40.0)
    previous = contracts.get_contract_level()
    contracts.set_contract_level(level)
    try:
        with pytest.raises(ShowC3TrustRegionError, match="AC-03 ceilings"):
            run_reduced_model_determinism_gate(
                np.zeros(4), env, tgt, seed=0, max_iterations=2
            )
    finally:
        contracts.set_contract_level(previous)


@pytest.mark.parametrize("component", ["_full_rollout", "_zvcf_rollout"])
def test_ac04_injected_decomposition_error_is_rejected(
    monkeypatch: pytest.MonkeyPatch, component: str
) -> None:
    original = getattr(c3, component)
    monkeypatch.setattr(c3, component, lambda theta: original(theta) + 1.0e-6)
    env = _bounds(np.full(4, -3.0), np.full(4, 3.0), 1.0)
    tgt = ImpactTargetSpec(0.9, -0.9, 0.8, 47.5)
    with pytest.raises(ShowC3TrustRegionError, match="closure violated"):
        run_reduced_model_determinism_gate(np.zeros(4), env, tgt, seed=0)


@pytest.mark.parametrize(
    "bad", [True, np.bool_(False), math.nan, math.inf, 0.0, -1.0, "1.0", None]
)
def test_ac05_pre_coercion_rejects_bool_nan_inf_range_and_type(bad: object) -> None:
    z = np.zeros(2, dtype=np.float64)
    good = _bounds(-np.ones(2), np.ones(2), 1.0)
    with pytest.raises(ShowC3TrustRegionError):
        _bounds(-z - 1.0, z + 1.0, bad)
    with pytest.raises(ShowC3TrustRegionError):
        _bounds(np.ones(2), np.ones(2), 1.0)
    with pytest.raises(ShowC3TrustRegionError):
        evaluate_trust_region_step(z, 1.0, 0.5, 0.5, z, object(), TrustRegionConfig())
    for bad_arr in (
        np.array([True, False]),
        np.array([1.0, float("nan")]),
        np.array(["a", "b"], dtype=object),
        np.array([[1.0, 2.0]]),
    ):
        with pytest.raises(ShowC3TrustRegionError):
            apply_spline_torque_perturbation(bad_arr, z, good)
    with pytest.raises(ShowC3TrustRegionError):
        apply_spline_torque_perturbation(z, np.array([1.0, 2.0, 3.0]), good)


def test_ac05_seed_hygiene() -> None:
    tgt = ImpactTargetSpec(0.0, 0.0, 0.0, 46.5)
    env4 = _bounds(-np.ones(4), np.ones(4), 1.0)
    for bad_seed in (True, np.bool_(False), -1, 1.5, "0", None):
        with pytest.raises(ShowC3TrustRegionError):
            run_reduced_model_determinism_gate(np.zeros(4), env4, tgt, seed=bad_seed)


@pytest.mark.parametrize(
    "bad", [True, np.bool_(False), math.nan, math.inf, -math.inf, "0.5", None]
)
def test_ac05_impact_metrics_rejects_bool_nan_inf_and_type(bad: object) -> None:
    with pytest.raises(ShowC3TrustRegionError):
        ImpactMetrics(bad, 0.0, 0.0, 46.5)  # type: ignore[arg-type]
    with pytest.raises(ShowC3TrustRegionError):
        check_impact_tolerances(
            ImpactMetrics(bad, 0.0, 0.0, 46.5),  # type: ignore[arg-type]
            ImpactTargetSpec(0.0, 0.0, 0.0, 46.5),
        )


@pytest.mark.parametrize(
    "bad_index", [True, np.bool_(False), -2, 1.5, "0", None, math.nan]
)
@pytest.mark.parametrize("bad_clearance", [True, math.nan, math.inf, -1.0, "0.0", None])
def test_ac05_binding_constraint_rejects_bad_index_and_clearance(
    bad_index: object, bad_clearance: object
) -> None:
    with pytest.raises(ShowC3TrustRegionError):
        BindingConstraint(bad_index, "lower", 0.0)  # type: ignore[arg-type]
    with pytest.raises(ShowC3TrustRegionError):
        BindingConstraint(0, "lower", bad_clearance)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_side", ["", "LOWER", "radius", None, 0])
def test_ac05_binding_constraint_rejects_unknown_side(bad_side: object) -> None:
    with pytest.raises(ShowC3TrustRegionError):
        BindingConstraint(0, bad_side, 0.0)  # type: ignore[arg-type]


def test_ac06_ast_purity_no_assert_no_print() -> None:
    tree = ast.parse(_SRC.read_text(encoding="utf-8"))
    asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    prints = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
    ]
    assert not asserts and not prints, f"asserts={len(asserts)}, prints={len(prints)}"


def test_ac01_current_knots_outside_envelope_fail_closed() -> None:
    curr = np.array([10.0, 10.0])
    env = _bounds(np.full(2, -3.0), np.full(2, 3.0), 1.0)
    with pytest.raises(ShowC3TrustRegionError, match="inside the envelope"):
        evaluate_trust_region_step(
            curr, 10.0, 5.0, 5.0, np.zeros(2), env, TrustRegionConfig()
        )
    tgt = ImpactTargetSpec(0.9, -0.9, 0.8, 47.5)
    env4 = _bounds(np.full(4, -3.0), np.full(4, 3.0), 1.0)
    with pytest.raises(ShowC3TrustRegionError, match="inside the envelope"):
        run_reduced_model_determinism_gate(np.full(4, 10.0), env4, tgt, seed=0)


@pytest.mark.parametrize("magnitude", [1.0e200, 1.0e308])
def test_ac01_huge_finite_delta_projects_onto_the_ball(magnitude: float) -> None:
    env = _bounds(np.full(4, -3.0), np.full(4, 3.0), 1.0)
    cand, step_norm, _ = apply_spline_torque_perturbation(
        np.zeros(4), np.full(4, magnitude), env
    )
    assert np.allclose(cand, 0.5, atol=1e-12) and step_norm == pytest.approx(1.0)


def test_ac05_gate_rejects_non_bounds_object() -> None:
    tgt = ImpactTargetSpec(0.0, 0.0, 0.0, 46.5)
    with pytest.raises(ShowC3TrustRegionError, match="bounds"):
        run_reduced_model_determinism_gate(np.zeros(4), None, tgt, 0)  # type: ignore[arg-type]
