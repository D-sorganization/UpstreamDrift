"""Failing-first offline TDD/DbC suite for SHOW-C3 trust-region gate (Refs #14559)."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest

from scripts.ci.check_architecture_budget import analyze_python_file
from src.optimization.show_c3_trust_region_step import (
    DECOMPOSITION_CONTRACT_14497,
    ImpactMetrics,
    ImpactTargetSpec,
    ShowC3TrustRegionError,
    SplineTorqueBounds,
    TrustRegionConfig,
    apply_spline_torque_perturbation,
    check_impact_tolerances,
    evaluate_trust_region_step,
    run_reduced_model_determinism_gate,
    verify_reduced_model_verdicts,
)

pytestmark = pytest.mark.unit


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_ac01_spline_perturbation_tr_projection_and_binding() -> None:
    curr = np.array([0.0, 0.0], dtype=np.float64)
    delta = np.array([3.0, 4.0], dtype=np.float64)
    lo = np.array([-2.0, -2.0], dtype=np.float64)
    hi = np.array([1.0, 2.0], dtype=np.float64)
    cand, step_norm, binding = apply_spline_torque_perturbation(
        curr, delta, tau_min_nm=lo, tau_max_nm=hi, trust_radius_nm=2.5
    )
    _check(np.allclose(cand, [1.0, 2.0], atol=1e-12), f"Bad cand: {cand}")
    _check(abs(step_norm - math.sqrt(5.0)) <= 1e-12, f"Bad step_norm: {step_norm}")
    _check(not cand.flags.writeable, "Output array must be read-only")
    _check(
        np.array_equal(curr, [0.0, 0.0]) and np.array_equal(delta, [3.0, 4.0]),
        "Input mutated",
    )
    sides = [(b.index, b.side) for b in binding]
    _check(
        (0, "upper") in sides and (1, "upper") in sides,
        f"Missing upper bounds: {sides}",
    )
    _check(
        binding == tuple(sorted(binding, key=lambda b: (b.index, b.side))),
        "Binding not sorted",
    )


def test_ac02_rho_accept_expand_keep_reject_and_floor() -> None:
    curr = np.array([0.0, 0.0], dtype=np.float64)
    delta = np.array([0.6, 0.8], dtype=np.float64)
    lo = np.array([-5.0, -5.0], dtype=np.float64)
    hi = np.array([5.0, 5.0], dtype=np.float64)
    cfg = TrustRegionConfig(min_radius_nm=0.1, max_radius_nm=4.0)
    bounds_1 = SplineTorqueBounds(tau_min_nm=lo, tau_max_nm=hi, trust_radius_nm=1.0)
    bounds_flr = SplineTorqueBounds(tau_min_nm=lo, tau_max_nm=hi, trust_radius_nm=0.2)
    r_exp = evaluate_trust_region_step(
        curr,
        10.0,
        7.3,
        3.0,
        delta,
        bounds=bounds_1,
        config=cfg,
    )
    _check(
        r_exp.accepted and r_exp.decision == "ACCEPT_EXPAND",
        f"Expected expand: {r_exp}",
    )
    _check(
        abs(r_exp.rho - 0.90) <= 1e-12 and abs(r_exp.next_radius_nm - 2.0) <= 1e-12,
        "Expand math",
    )
    _check(
        np.allclose(r_exp.next_theta_nm, [0.6, 0.8], atol=1e-12),
        "Accepted theta mismatch",
    )
    r_keep = evaluate_trust_region_step(
        curr,
        10.0,
        8.5,
        3.0,
        delta,
        bounds=bounds_1,
        config=cfg,
    )
    _check(r_keep.accepted and r_keep.decision == "ACCEPT_KEEP", "Expected keep")
    _check(
        abs(r_keep.rho - 0.50) <= 1e-12 and abs(r_keep.next_radius_nm - 1.0) <= 1e-12,
        "Keep math",
    )
    r_rej = evaluate_trust_region_step(
        curr,
        10.0,
        9.7,
        3.0,
        delta,
        bounds=bounds_1,
        config=cfg,
    )
    _check(not r_rej.accepted and r_rej.decision == "REJECT_SHRINK", "Expected reject")
    _check(
        np.array_equal(r_rej.next_theta_nm, curr) and r_rej.next_obj == 10.0,
        "Rollback failed",
    )
    _check(
        abs(r_rej.next_radius_nm - 0.25) <= 1e-12 and not r_rej.radius_floor_hit,
        "Shrink math",
    )
    r_nan = evaluate_trust_region_step(
        curr,
        10.0,
        float("nan"),
        3.0,
        delta,
        bounds=bounds_1,
        config=cfg,
    )
    _check(
        not r_nan.accepted and np.array_equal(r_nan.next_theta_nm, curr),
        "NaN candidate accepted",
    )
    r_flr = evaluate_trust_region_step(
        curr,
        10.0,
        10.5,
        1.0,
        delta,
        bounds=bounds_flr,
        config=cfg,
    )
    _check(
        not r_flr.accepted
        and r_flr.radius_floor_hit
        and abs(r_flr.next_radius_nm - 0.1) <= 1e-12,
        "Floor",
    )


def test_ac03_impact_tolerances_and_non_widening() -> None:
    tgt = ImpactTargetSpec(
        face_deg=0.0, path_deg=0.0, aoa_deg=0.0, matched_speed_mps=46.5
    )
    _check(
        check_impact_tolerances(ImpactMetrics(0.5, -1.5, 1.0, 47.0), tgt),
        "Exact boundary must pass",
    )
    for bad in (
        ImpactMetrics(0.51, 0.0, 0.0, 46.5),
        ImpactMetrics(0.0, -1.51, 0.0, 46.5),
        ImpactMetrics(0.0, 0.0, 1.01, 46.5),
        ImpactMetrics(0.0, 0.0, 0.0, 47.01),
    ):
        _check(not check_impact_tolerances(bad, tgt), f"Expected fail for {bad}")
    with pytest.raises(ShowC3TrustRegionError):
        ImpactTargetSpec(
            face_deg=0.0,
            path_deg=0.0,
            aoa_deg=0.0,
            matched_speed_mps=46.5,
            face_atol_deg=0.6,
        )


def test_ac04_reduced_model_fixed_seed_determinism_and_ztcf_zvcf() -> None:
    theta0 = np.zeros(4, dtype=np.float64)
    lo, hi = np.full(4, -3.0, dtype=np.float64), np.full(4, 3.0, dtype=np.float64)
    tgt = ImpactTargetSpec(
        face_deg=0.0, path_deg=0.0, aoa_deg=0.0, matched_speed_mps=46.5
    )
    rng_before = np.random.get_state()[1].copy()
    res_a = run_reduced_model_determinism_gate(
        theta0, tau_min_nm=lo, tau_max_nm=hi, target=tgt, initial_radius_nm=1.0, seed=0
    )
    res_b = run_reduced_model_determinism_gate(
        theta0, tau_min_nm=lo, tau_max_nm=hi, target=tgt, initial_radius_nm=1.0, seed=0
    )
    _check(np.array_equal(rng_before, np.random.get_state()[1]), "Global RNG mutated")
    _check(res_a.converged and res_a.targets_met, f"Did not converge: {res_a}")
    _check(
        res_a.decomposition_contract == DECOMPOSITION_CONTRACT_14497, "Bad #14497 tag"
    )
    _check(
        res_a.ztcf_zvcf_closure_err <= 1e-12,
        f"ZTCF/ZVCF closure err: {res_a.ztcf_zvcf_closure_err}",
    )
    _check(
        all(
            b <= a
            for a, b in zip(
                res_a.objective_history, res_a.objective_history[1:], strict=False
            )
        ),
        "Non-monotone J",
    )
    _check(
        np.array_equal(res_a.theta_opt_nm, res_b.theta_opt_nm),
        "Non-deterministic theta",
    )
    _check(
        res_a.impact == res_b.impact
        and res_a.binding_constraints == res_b.binding_constraints,
        "Drift",
    )
    _check(res_a.objective_history == res_b.objective_history, "History drift")
    _check(
        check_impact_tolerances(res_a.impact, tgt) == res_a.targets_met,
        "Verdict not recomputable",
    )
    object.__setattr__(
        res_a, "impact", ImpactMetrics(9.0, 0.0, 0.0, 46.5)
    )  # forged record
    _check(
        not check_impact_tolerances(res_a.impact, tgt),
        "Forged impact must fail recomputation",
    )


@pytest.mark.parametrize(
    "bad_radius",
    [True, np.bool_(False), float("nan"), float("inf"), 0.0, -1.0, "1.0", None],
)
def test_ac05_pre_coercion_rejects_bool_nan_inf_out_of_range_and_wrong_type(
    bad_radius: object,
) -> None:
    z = np.zeros(2, dtype=np.float64)
    lo, hi = -np.ones(2, dtype=np.float64), np.ones(2, dtype=np.float64)
    with pytest.raises(ShowC3TrustRegionError):
        apply_spline_torque_perturbation(
            z, z, tau_min_nm=lo, tau_max_nm=hi, trust_radius_nm=bad_radius
        )  # type: ignore[arg-type]
    for bad_arr in (
        np.array([True, False]),
        np.array([1.0, float("nan")]),
        np.array(["a", "b"], dtype=object),
    ):
        with pytest.raises(ShowC3TrustRegionError):
            apply_spline_torque_perturbation(
                bad_arr, z, tau_min_nm=lo, tau_max_nm=hi, trust_radius_nm=1.0
            )
    with pytest.raises(ShowC3TrustRegionError):
        apply_spline_torque_perturbation(
            z, z, tau_min_nm=hi, tau_max_nm=lo, trust_radius_nm=1.0
        )
    tgt = ImpactTargetSpec(0.0, 0.0, 0.0, 46.5)
    for bad_seed in (True, -1, 1.5, "0"):
        with pytest.raises(ShowC3TrustRegionError):
            run_reduced_model_determinism_gate(
                np.zeros(4),
                tau_min_nm=-np.ones(4),
                tau_max_nm=np.ones(4),
                target=tgt,
                initial_radius_nm=1.0,
                seed=bad_seed,  # type: ignore[arg-type]
            )


@pytest.mark.parametrize(
    "mixed", [[0.0, True], (True, 0.0), [np.bool_(False), 1.0], [0.0, np.array(True)]]
)
def test_ac05_rejects_bool_inside_mixed_sequence(mixed: object) -> None:
    z, ones = np.zeros(2), np.ones(2)
    with pytest.raises(ShowC3TrustRegionError):
        apply_spline_torque_perturbation(
            mixed, z, tau_min_nm=-ones, tau_max_nm=ones, trust_radius_nm=1.0
        )


@pytest.mark.parametrize("flag", ["targets_met", "converged"])
def test_forged_verdict_flag_fails_recomputation(flag: str) -> None:
    tgt = ImpactTargetSpec(0.0, 0.0, 0.0, 46.5)
    res = run_reduced_model_determinism_gate(
        np.zeros(4),
        tau_min_nm=np.full(4, -3.0),
        tau_max_nm=np.full(4, 3.0),
        target=tgt,
        initial_radius_nm=1.0,
    )
    _check(verify_reduced_model_verdicts(res, tgt), "Genuine record must verify")
    object.__setattr__(res, flag, False)  # forged record
    _check(not verify_reduced_model_verdicts(res, tgt), f"Forged {flag} verified")


def test_ac06_ast_purity_no_assert_no_print() -> None:
    src_path = (
        Path(__file__).resolve().parents[2]
        / "src/optimization/show_c3_trust_region_step.py"
    )
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    prints = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "print"
    ]
    _check(
        not asserts and not prints,
        f"Found asserts={len(asserts)}, prints={len(prints)}",
    )


def test_spline_torque_bounds_validation_and_type_gate() -> None:
    lo = np.array([-2.0, -3.0], dtype=np.float64)
    hi = np.array([2.0, 3.0], dtype=np.float64)
    bounds = SplineTorqueBounds(tau_min_nm=lo, tau_max_nm=hi, trust_radius_nm=1.0)
    _check(
        not bounds.tau_min_nm.flags.writeable
        and not bounds.tau_max_nm.flags.writeable
        and bounds.trust_radius_nm == 1.0,
        "SplineTorqueBounds must freeze arrays and preserve radius",
    )
    with pytest.raises(ShowC3TrustRegionError):
        SplineTorqueBounds(tau_min_nm=hi, tau_max_nm=lo, trust_radius_nm=1.0)
    with pytest.raises(ShowC3TrustRegionError):
        SplineTorqueBounds(
            tau_min_nm=lo,
            tau_max_nm=np.array([1.0, 2.0, 3.0], dtype=np.float64),
            trust_radius_nm=1.0,
        )
    for bad_radius in (0.0, -1.0, float("nan"), True):
        with pytest.raises(ShowC3TrustRegionError):
            SplineTorqueBounds(
                tau_min_nm=lo,
                tau_max_nm=hi,
                trust_radius_nm=bad_radius,  # type: ignore[arg-type]
            )
    with pytest.raises(ShowC3TrustRegionError):
        SplineTorqueBounds(
            tau_min_nm=np.array([0.0, True], dtype=object),  # type: ignore[arg-type]
            tau_max_nm=hi,
            trust_radius_nm=1.0,
        )
    curr = np.zeros(2, dtype=np.float64)
    delta = np.array([0.5, 0.5], dtype=np.float64)
    with pytest.raises(ShowC3TrustRegionError):
        evaluate_trust_region_step(
            curr,
            10.0,
            8.0,
            2.0,
            delta,
            bounds=object(),  # type: ignore[arg-type]
        )


def test_ac07_architecture_budget_zero_violations_and_no_waiver() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg = json.loads(
        (repo_root / "scripts/config/architecture_budget.json").read_text(
            encoding="utf-8"
        )
    )
    src_path = repo_root / "src/optimization/show_c3_trust_region_step.py"
    findings = analyze_python_file(
        src_path,
        max_function_lines=int(cfg["max_function_lines"]),
        max_parameters=int(cfg["max_parameters"]),
    )
    _check(findings == [], f"Unexpected architecture budget findings: {findings}")
    waivers = [
        entry
        for entry in cfg["exceptions"]
        if entry.get("path") == "src/optimization/show_c3_trust_region_step.py"
    ]
    _check(waivers == [], f"Unexpected architecture budget waivers: {waivers}")
