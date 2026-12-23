"""Failing-first zero-mock TDD tests for UpstreamDrift#13624 Slice 4."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from scipy.linalg import orth
from scipy.optimize import minimize

from src.shared.python.simulation_backends import zvcf_nullspace_optimizer as zno
from src.shared.python.simulation_backends.zvcf_nullspace_optimizer import (
    ZvcfInfeasibleBoundsError,
    ZvcfNullspaceContractError,
    ZvcfNullspaceProblem,
    ZvcfSolverConvergenceError,
    benchmark_nullspace_vs_full_solver,
    compute_zvcf_nullspace_basis,
    optimize_zvcf_nullspace,
)

pytestmark = pytest.mark.unit


def _a(vals: object) -> np.ndarray:
    return np.array(vals, dtype=np.float64)


_M, _J, _AZ, _TP = (
    np.diag(_a([2.0, 2.0])),
    _a([[1.0, -1.0]]),
    _a([1.0, 1.0]),
    _a([4.0, 0.0, 0.0, 0.0]),
)
_B = _a([[1.0, 0.5, 0.0, 0.0], [0.0, 0.0, 1.0, 0.5]])


def _prob(**ov: object) -> ZvcfNullspaceProblem:
    kw: dict[str, object] = {
        "m_mat": _M,
        "b_mat": _B,
        "j_c": _J,
        "a_zvcf": _AZ,
        "tau_particular": _TP,
        "weight_mat": np.eye(4),
        "tau_prior": np.zeros(4),
        "tau_min": np.full(4, -20.0),
        "tau_max": np.full(4, 20.0),
    }
    return ZvcfNullspaceProblem(**(kw | ov))  # type: ignore[arg-type]


def test_t1_orthonormal_nullspace_basis_and_zvcf_invariance() -> None:
    basis = compute_zvcf_nullspace_basis(m_mat=_M, b_mat=_B, j_c=_J)
    assert basis.rank == 1 and basis.nullity == 3 and basis.null_basis.shape == (4, 3)
    assert np.max(np.abs(basis.a_op @ basis.null_basis)) <= 1e-12
    assert np.max(np.abs(basis.null_basis.T @ basis.null_basis - np.eye(3))) <= 1e-12
    tau_s = _TP + basis.null_basis @ _a([1.5, -2.0, 0.75])
    assert (
        np.max(np.abs(basis.a_op @ tau_s - _AZ)) <= 1e-12
        and np.max(np.abs(_J @ (basis.a_op @ tau_s))) <= 1e-12
    )


def test_t2_unconstrained_minimum_norm_matches_analytic_optimum() -> None:
    res = optimize_zvcf_nullspace(_prob())
    assert np.max(np.abs(res.tau_opt - _a([1.6, 0.8, 1.6, 0.8]))) <= 1e-12
    assert (
        abs(res.objective_value - 3.2) <= 1e-12
        and res.zvcf_residual_inf <= 1e-12
        and not res.is_box_active
    )


def test_t3_box_constrained_active_set_and_infeasible_abstention() -> None:
    res = optimize_zvcf_nullspace(
        _prob(tau_min=np.full(4, -5.0), tau_max=_a([1.0, 5.0, 1.0, 5.0]))
    )
    assert np.max(np.abs(res.tau_opt - _a([1.0, 2.0, 1.0, 2.0]))) <= 1e-10
    assert res.zvcf_residual_inf <= 1e-12 and res.is_box_active
    with pytest.raises(ZvcfInfeasibleBoundsError):
        optimize_zvcf_nullspace(
            _prob(tau_min=np.full(4, -0.5), tau_max=np.full(4, 0.5))
        )


def test_t4_benchmark_harness_parity_against_full_kkt_solver() -> None:
    prob = _prob(
        weight_mat=np.diag(_a([1.0, 2.5, 1.5, 3.0])),
        tau_prior=_a([0.2, -0.1, 0.4, 0.0]),
        tau_min=np.full(4, -5.0),
        tau_max=_a([1.2, 5.0, 5.0, 5.0]),
    )
    b = benchmark_nullspace_vs_full_solver(prob, n_repeats=5)
    assert b.dim_full == 4 and b.dim_nullspace == 3
    assert b.max_tau_diff_inf <= 1e-10 and b.objective_diff_abs <= 1e-11
    assert b.nullspace_zvcf_residual_inf <= 1e-12 and b.full_zvcf_residual_inf <= 1e-12
    assert b.nullspace_kkt_linear_ops < b.full_kkt_linear_ops
    assert b.median_nullspace_time_s > 0.0


def test_t5_zero_nullity_passthrough_and_input_immutability() -> None:
    tp, o, z, lo = _a([6.0]), _a([[1.0]]), _a([0.0]), _a([-10.0])
    p = ZvcfNullspaceProblem(2 * o, o, np.zeros((0, 1)), _a([3.0]), tp, o, z, lo, -lo)
    res = optimize_zvcf_nullspace(p)
    assert res.nullity == 0 and res.null_coords.shape == (0,)
    assert np.allclose(res.tau_opt, [6.0], atol=1e-14) and np.array_equal(tp, _a([6.0]))


def test_t6_pre_coercion_rejects_bool_nan_inf_non_spd_and_legacy_v1() -> None:
    for field, val in (
        ("a_zvcf", np.array([True, False])),
        ("tau_particular", _a([4.0, np.nan, 0.0, 0.0])),
        ("tau_max", _a([10.0, np.inf, 10.0, 10.0])),
        ("weight_mat", np.diag([1.0, -1.0, 1.0, 1.0])),
        ("decomposition_id", "zvcf/1"),
        ("frame_id", "y_up_rh"),
        ("tau_particular", np.zeros(4)),
    ):
        with pytest.raises(ZvcfNullspaceContractError):
            optimize_zvcf_nullspace(_prob(**{field: val}))


def _t4_prob() -> ZvcfNullspaceProblem:
    return _prob(
        weight_mat=np.diag(_a([1.0, 2.5, 1.5, 3.0])),
        tau_prior=_a([0.2, -0.1, 0.4, 0.0]),
        tau_min=np.full(4, -5.0),
        tau_max=_a([1.2, 5.0, 5.0, 5.0]),
    )


def test_t7_benchmark_reference_is_cold_started_and_catches_a_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = benchmark_nullspace_vs_full_solver(_t4_prob(), n_repeats=1)
    assert (
        report.full_cold_start_objective_gap > 1e-3
    )  # never warm-started from the answer
    real_box_qp = zno._box_qp

    def noop_full_solve(*args: np.ndarray, **kw: object) -> tuple[np.ndarray, int]:
        if args[2].shape[0] > 0:  # the full-nu solve carries the ZVCF equality rows
            return np.array(args[5], copy=True), 0
        return real_box_qp(*args, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(zno, "_box_qp", noop_full_solve)
    with pytest.raises(ZvcfNullspaceContractError):
        benchmark_nullspace_vs_full_solver(_t4_prob(), n_repeats=1)


def test_t8_active_set_budget_exhaustion_fails_closed() -> None:
    basis = compute_zvcf_nullspace_basis(m_mat=_M, b_mat=_B, j_c=_J)
    n = basis.null_basis
    lb, ub = np.full(4, -5.0) - _TP, _a([1.0, 5.0, 1.0, 5.0]) - _TP
    z0 = zno._find_z(n, lb, ub, np.zeros(3))
    q, g = n.T @ n, n.T @ _TP
    with pytest.raises(ZvcfSolverConvergenceError):
        zno._box_qp(q, g, np.zeros((0, 3)), n, (lb, ub), z0, max_iter=1)
    z_opt, _ = zno._box_qp(q, g, np.zeros((0, 3)), n, (lb, ub), z0)
    assert np.all(n @ z_opt >= lb - 1e-9) and np.all(n @ z_opt <= ub + 1e-9)


def test_t9_box_optimum_matches_an_independent_scipy_reference() -> None:
    prob = _t4_prob()
    res = optimize_zvcf_nullspace(prob)
    a_op = compute_zvcf_nullspace_basis(m_mat=_M, b_mat=_B, j_c=_J).a_op
    w, tpr = np.asarray(prob.weight_mat), np.asarray(prob.tau_prior)
    u = orth(a_op)  # full-row-rank equivalent of the (rank-deficient) ZVCF rows
    ref = minimize(
        lambda t: 0.5 * (t - tpr) @ w @ (t - tpr),
        x0=np.zeros(4),
        jac=lambda t: w @ (t - tpr),
        bounds=list(zip(prob.tau_min, prob.tau_max, strict=True)),
        constraints=[{"type": "eq", "fun": lambda t: u.T @ (a_op @ t - _AZ)}],
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    assert ref.success and res.is_box_active
    assert np.max(np.abs(res.tau_opt - ref.x)) <= 1e-6
    assert res.objective_value <= float(ref.fun) + 1e-9


def test_t10_spd_symmetry_tolerance_is_relative_to_matrix_scale() -> None:
    # Scale 1e9 with a 1e-4 asymmetry is relatively symmetric (<1e-12 relative).
    big = 1e9 * np.eye(4)
    big[0, 1] += 1e-4
    res = optimize_zvcf_nullspace(_prob(weight_mat=big))
    assert np.max(np.abs(res.tau_opt - _a([1.6, 0.8, 1.6, 0.8]))) <= 1e-9
    # Scale 1e-9 with a 5e-13 asymmetry is relatively asymmetric (~5e-4).
    tiny = 1e-9 * np.eye(4)
    tiny[0, 1] += 5e-13
    with pytest.raises(ZvcfNullspaceContractError):
        optimize_zvcf_nullspace(_prob(weight_mat=tiny))


def test_t11_box_qp_fails_closed_on_rank_deficient_kkt_system() -> None:
    # Duplicate equality rows make the KKT matrix singular; a least-squares
    # step would silently paper over the degenerate working set.
    a_eq = _a([[1.0, 0.0], [1.0, 0.0]])
    with pytest.raises(ZvcfSolverConvergenceError):
        zno._box_qp(
            np.eye(2),
            np.zeros(2),
            a_eq,
            np.zeros((0, 2)),
            (np.full(2, -5.0), np.full(2, 5.0)),
            _a([3.0, 0.0]),
        )


def test_t13_box_active_optimum_is_scale_relative_at_extreme_scales() -> None:
    # Bare absolute tolerances break both ways: at 1e9 the feasible-point
    # search never reaches a 1e-10 absolute residual; at 1e-9 a 1e-11
    # absolute step tolerance stops the active set ~6% from the optimum.
    for scale in (1e9, 1e-9):
        prob = _prob(
            a_zvcf=_AZ * scale,
            tau_particular=_TP * scale,
            tau_min=np.full(4, -5.0) * scale,
            tau_max=_a([1.0, 5.0, 1.0, 5.0]) * scale,
        )
        res = optimize_zvcf_nullspace(prob)
        expected = _a([1.0, 2.0, 1.0, 2.0]) * scale
        assert res.is_box_active
        assert np.max(np.abs(res.tau_opt - expected)) <= 1e-6 * scale


def test_t12_rcond_rejects_wrong_types_bool_nan_and_inf() -> None:
    for bad in (True, np.bool_(True), float("nan"), float("inf"), "1e-11", None):
        with pytest.raises(ZvcfNullspaceContractError):
            compute_zvcf_nullspace_basis(m_mat=_M, b_mat=_B, j_c=_J, rcond=bad)  # type: ignore[arg-type]


def test_t14_rank_threshold_is_relative_at_tiny_singular_value_scales() -> None:
    # The rank cutoff must scale with the largest singular value alone:
    # a bare ``max(1.0, s_max)`` floor mis-ranks ``A`` scaled to 1e-12.
    for scale in (1e-12, 1e-18):
        basis = compute_zvcf_nullspace_basis(m_mat=_M, b_mat=_B * scale, j_c=_J)
        assert basis.rank == 1 and basis.nullity == 3
        assert np.max(np.abs(basis.a_op @ basis.null_basis)) <= 1e-12 * scale


def test_t15_rcond_rejects_out_of_range_relative_cutoffs() -> None:
    for bad in (0.0, -1e-11, 1.0, 2.0):
        with pytest.raises(ZvcfNullspaceContractError):
            compute_zvcf_nullspace_basis(m_mat=_M, b_mat=_B, j_c=_J, rcond=bad)


@pytest.mark.parametrize(
    "bad", [True, False, 0, -1, 1.0, 2.5, "3", None, float("nan"), float("inf")]
)
def test_t16_benchmark_rejects_invalid_n_repeats(bad: object) -> None:
    with pytest.raises(ZvcfNullspaceContractError):
        benchmark_nullspace_vs_full_solver(_prob(), n_repeats=bad)  # type: ignore[arg-type]


def test_t17_benchmark_accepts_n_repeats_one() -> None:
    report = benchmark_nullspace_vs_full_solver(_prob(), n_repeats=1)
    assert report.median_nullspace_time_s >= 0.0


def test_t18_optimize_rejects_tau_min_greater_than_tau_max_elementwise() -> None:
    with pytest.raises(ZvcfNullspaceContractError, match="tau_min must be <= tau_max"):
        optimize_zvcf_nullspace(
            _prob(tau_min=np.full(4, 5.0), tau_max=np.full(4, -5.0))
        )
    with pytest.raises(ZvcfNullspaceContractError, match="tau_min must be <= tau_max"):
        optimize_zvcf_nullspace(
            _prob(tau_min=np.zeros(4), tau_max=_a([1.0, -1.0, 1.0, 1.0]))
        )


def test_t19_equal_tau_bounds_pin_tau_or_typed_infeasible() -> None:
    # Observed at the fix base: equal bounds at tau_particular are feasible
    # and pin tau_opt to it; equal bounds at zero admit no ZVCF-consistent
    # torque and raise the typed infeasible error (never a bare ValueError).
    res = optimize_zvcf_nullspace(_prob(tau_min=_TP.copy(), tau_max=_TP.copy()))
    assert np.max(np.abs(res.tau_opt - _TP)) <= 1e-12
    with pytest.raises(ZvcfInfeasibleBoundsError):
        optimize_zvcf_nullspace(_prob(tau_min=np.zeros(4), tau_max=np.zeros(4)))


def _scaled_prob(scale: float) -> ZvcfNullspaceProblem:
    return _prob(
        a_zvcf=_AZ * scale,
        tau_particular=_TP * scale,
        tau_prior=np.zeros(4),
        tau_min=np.full(4, -5.0) * scale,
        tau_max=_a([1.0, 5.0, 1.0, 5.0]) * scale,
    )


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_t20_residual_postcondition_is_scale_relative(scale: float) -> None:
    # Red at pinned head c70c150e for scale=1e6 (spurious infeasible from
    # the absolute 1e-10 feasibility tolerance); green after the relative
    # forms landed on the #16882 branch. Residual is recomputed from
    # tau_opt here, not trusted from the result record.
    prob = _scaled_prob(scale)
    res = optimize_zvcf_nullspace(prob)
    expected = _a([1.0, 2.0, 1.0, 2.0]) * scale
    assert np.max(np.abs(res.tau_opt - expected)) <= 1e-6 * scale
    a_op = compute_zvcf_nullspace_basis(m_mat=_M, b_mat=_B, j_c=_J).a_op
    recomputed = float(np.max(np.abs(a_op @ res.tau_opt - prob.a_zvcf)))
    assert recomputed <= 1e-11 * scale
    width = np.asarray(prob.tau_max) - np.asarray(prob.tau_min)
    assert np.all(np.asarray(res.tau_opt) >= np.asarray(prob.tau_min) - 1e-9 * width)
    assert np.all(np.asarray(res.tau_opt) <= np.asarray(prob.tau_max) + 1e-9 * width)


def test_t21_large_scale_benchmark_and_tiny_box_infeasibility() -> None:
    # P2: no convergence/feasibility rejection at scale 1e6 (red at c70).
    report = benchmark_nullspace_vs_full_solver(_scaled_prob(1e6), n_repeats=1)
    assert report.median_nullspace_time_s >= 0.0
    # P3: a box far smaller than the feasible set at scale 1e-6 is refused
    # with the typed error, not silently accepted. Green at c70 as well;
    # this pins the behaviour rather than claiming red evidence.
    with pytest.raises(ZvcfInfeasibleBoundsError):
        optimize_zvcf_nullspace(
            _prob(
                a_zvcf=_AZ * 1e-6,
                tau_particular=_TP * 1e-6,
                tau_min=np.full(4, -0.5e-6),
                tau_max=np.full(4, 0.5e-6),
            )
        )


@pytest.mark.parametrize(
    "override",
    [
        {"tau_min": np.zeros(0)},
        {"tau_max": np.zeros(3)},
        {"tau_min": np.array([True, True, True, True])},
        {"tau_min": np.full(4, np.nan)},
        {"tau_max": np.full(4, np.inf)},
    ],
)
def test_t22_tau_bound_shape_bool_and_nonfinite_rejected(
    override: dict[str, object],
) -> None:
    with pytest.raises(ZvcfNullspaceContractError):
        optimize_zvcf_nullspace(_prob(**override))


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_t23_zero_width_box_is_independent_of_nullspace_basis_rotation(
    scale: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    # LAPACK builds return different (equally valid) null bases. With
    # lb = ub = 0 a purely relative tolerance made feasibility depend on that
    # choice: t19 failed on the CI runner while passing elsewhere.
    original = zno.compute_zvcf_nullspace_basis
    rng = np.random.default_rng(17110)

    def _rotated(**kw: object) -> zno.ZvcfNullspaceBasis:
        basis = original(**kw)  # type: ignore[arg-type]
        rot = np.linalg.qr(rng.standard_normal((basis.nullity, basis.nullity)))[0]
        return replace(basis, null_basis=basis.null_basis @ rot)

    monkeypatch.setattr(zno, "compute_zvcf_nullspace_basis", _rotated)
    tp = _TP * scale
    prob = _prob(
        a_zvcf=_AZ * scale, tau_particular=tp, tau_min=tp.copy(), tau_max=tp.copy()
    )
    for _ in range(25):
        res = optimize_zvcf_nullspace(prob)
        assert np.max(np.abs(res.tau_opt - tp)) <= 1e-11 * scale


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_t24_fully_pinned_box_recovers_the_unique_feasible_torque(
    scale: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    # tau_min == tau_max admits exactly one candidate torque. When that
    # candidate is ZVCF-consistent it is the optimum, recoverable from the
    # nullspace projection alone; routing it through the iterative
    # feasibility/QP path left a basis-dependent ~1e-11-relative error.
    original = zno.compute_zvcf_nullspace_basis
    rng = np.random.default_rng(17137)

    def _rotated(**kw: object) -> zno.ZvcfNullspaceBasis:
        basis = original(**kw)  # type: ignore[arg-type]
        rot = np.linalg.qr(rng.standard_normal((basis.nullity, basis.nullity)))[0]
        return replace(basis, null_basis=basis.null_basis @ rot)

    monkeypatch.setattr(zno, "compute_zvcf_nullspace_basis", _rotated)
    basis = original(m_mat=_M, b_mat=_B, j_c=_J)
    cand = (_TP + basis.null_basis @ _a([0.7, -1.3, 2.1])) * scale
    prob = _prob(
        a_zvcf=_AZ * scale,
        tau_particular=_TP * scale,
        tau_min=cand.copy(),
        tau_max=cand.copy(),
    )
    for _ in range(10):
        res = optimize_zvcf_nullspace(prob)
        assert np.max(np.abs(res.tau_opt - cand)) <= 1e-12 * scale
    with pytest.raises(ZvcfInfeasibleBoundsError):
        optimize_zvcf_nullspace(
            _prob(
                a_zvcf=_AZ * scale,
                tau_particular=_TP * scale,
                tau_min=np.zeros(4),
                tau_max=np.zeros(4),
            )
        )


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_t25_zero_zvcf_target_is_accepted(scale: float) -> None:
    # Both residual sides are pure roundoff for a zero target; a purely
    # relative postcondition rejected this valid problem.
    prob = _prob(
        a_zvcf=np.zeros(2),
        tau_particular=np.zeros(4),
        tau_prior=_a([1.0, 2.0, 3.0, 4.0]) * scale,
        tau_min=np.full(4, -20.0) * scale,
        tau_max=np.full(4, 20.0) * scale,
    )
    res = optimize_zvcf_nullspace(prob)
    a_op = compute_zvcf_nullspace_basis(m_mat=_M, b_mat=_B, j_c=_J).a_op
    assert np.max(np.abs(a_op @ res.tau_opt)) <= 1e-12 * scale
    # A nonzero null-space particular torque also reconstructs the zero target.
    null_tp = np.array(res.tau_opt, copy=True)
    again = optimize_zvcf_nullspace(replace(prob, tau_particular=null_tp))
    assert np.max(np.abs(again.tau_opt - res.tau_opt)) <= 1e-12 * scale
    pinned = optimize_zvcf_nullspace(
        replace(prob, tau_min=null_tp.copy(), tau_max=null_tp.copy())
    )
    assert np.max(np.abs(pinned.tau_opt - null_tp)) <= 1e-12 * scale
    report = benchmark_nullspace_vs_full_solver(prob, n_repeats=1)
    assert report.max_tau_diff_inf <= 1e-10 * scale


def test_t26_fully_pinned_box_never_enters_the_iterative_solvers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbidden(*args: object, **kw: object) -> None:
        raise AssertionError("pinned box must be recovered by projection")

    monkeypatch.setattr(zno, "_find_z", _forbidden)
    monkeypatch.setattr(zno, "_box_qp", _forbidden)
    res = optimize_zvcf_nullspace(_prob(tau_min=_TP.copy(), tau_max=_TP.copy()))
    assert res.is_box_active
    assert np.max(np.abs(res.tau_opt - _TP)) <= 1e-12


def test_t27_equality_guards_report_their_own_failure() -> None:
    with pytest.raises(ZvcfInfeasibleBoundsError, match="Pinned torque violates"):
        optimize_zvcf_nullspace(_prob(tau_min=np.zeros(4), tau_max=np.zeros(4)))
    with pytest.raises(ZvcfNullspaceContractError, match="does not reconstruct"):
        optimize_zvcf_nullspace(_prob(tau_particular=np.zeros(4)))


def test_t28_bound_guards_for_zero_nullity_and_fixed_actuator_rows() -> None:
    one, zero = _a([[1.0]]), _a([0.0])
    determined = ZvcfNullspaceProblem(
        2 * one,
        one,
        np.zeros((0, 1)),
        _a([3.0]),
        _a([6.0]),
        one,
        zero,
        _a([-1.0]),
        _a([1.0]),
    )
    with pytest.raises(ZvcfInfeasibleBoundsError, match="Zero-nullity"):
        optimize_zvcf_nullspace(determined)
    # Actuator 0 has no null-space freedom; actuators 1 and 2 are redundant.
    fixed_row = _prob(
        b_mat=_a([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]]),
        j_c=np.zeros((0, 2)),
        a_zvcf=_a([1.5, 0.0]),
        tau_particular=_a([3.0, 0.0, 0.0]),
        weight_mat=np.eye(3),
        tau_prior=np.zeros(3),
        tau_min=np.full(3, -1.0),
        tau_max=np.full(3, 1.0),
    )
    with pytest.raises(ZvcfInfeasibleBoundsError, match="Fixed actuator row"):
        optimize_zvcf_nullspace(fixed_row)


def test_t29_condition_number_and_matrix_shape_guards() -> None:
    with pytest.raises(ZvcfNullspaceContractError, match="condition number"):
        optimize_zvcf_nullspace(_prob(weight_mat=np.diag(_a([1.0, 1.0, 1.0, 1e13]))))
    with pytest.raises(ZvcfNullspaceContractError, match="b_mat must have shape"):
        compute_zvcf_nullspace_basis(m_mat=_M, b_mat=np.ones((3, 2)), j_c=_J)
    for bad_j in (np.ones((1, 3)), np.ones((3, 2))):
        with pytest.raises(ZvcfNullspaceContractError, match="j_c must have shape"):
            compute_zvcf_nullspace_basis(m_mat=_M, b_mat=_B, j_c=bad_j)


def test_t30_large_cancelling_tau_particular_reconstructs_zero_target() -> None:
    # ``tau_particular`` deep in the null space at 1e8: ``A @ tp`` cancels
    # to roundoff (~1e-8), so the reconstruction tolerance must floor at
    # the roundoff of ``A @ tp`` itself, not only at the zero target.
    basis = compute_zvcf_nullspace_basis(m_mat=_M, b_mat=_B, j_c=_J)
    tp = (basis.null_basis @ _a([3.0, -2.0, 5.0])) * 1e8
    assert float(np.max(np.abs(basis.a_op @ tp))) > 0.0
    res = optimize_zvcf_nullspace(
        _prob(
            a_zvcf=np.zeros(2),
            tau_particular=tp,
            tau_prior=np.zeros(4),
            tau_min=np.full(4, -1e10),
            tau_max=np.full(4, 1e10),
        )
    )
    assert np.max(np.abs(res.tau_opt)) <= 1e-6


def test_t31_feasible_problem_is_not_rejected_by_the_active_set_qp() -> None:
    # Exact-head review at 70df613d: [0, 4, 2, 2] is in-box and satisfies
    # B @ x == 0, yet the solver raised ZvcfSolverConvergenceError. The
    # active-set loop stalled at the optimum: the blocking constraint was
    # linearly dependent on the working set, so no step was ever taken.
    b_mat = _a([[-1.0, 1.0, -3.0, 1.0]])
    prob = ZvcfNullspaceProblem(
        np.eye(1),
        b_mat,
        np.zeros((0, 1)),
        np.zeros(1),
        np.zeros(4),
        np.eye(4),
        np.zeros(4),
        _a([-2.0, 4.0, 2.0, 1.0]),
        _a([0.0, 4.0, 3.0, 3.0]),
    )
    res = optimize_zvcf_nullspace(prob)
    assert np.all(res.tau_opt >= prob.tau_min - 1e-9) and np.all(
        res.tau_opt <= prob.tau_max + 1e-9
    )
    assert np.max(np.abs(b_mat @ res.tau_opt)) <= 1e-12
    # The returned torque is a genuine optimum: no feasible null-space
    # torque nearby (the witness) has a smaller objective.
    witness_obj = 0.5 * float(np.sum(_a([0.0, 4.0, 2.0, 2.0]) ** 2))
    assert res.objective_value <= witness_obj + 1e-12


def test_t32_randomized_feasible_by_construction_problems_all_solve() -> None:
    # Exact-head review at 70df613d: a randomized sweep built around a
    # known in-box, ZVCF-consistent witness produced many spurious
    # ZvcfInfeasibleBoundsError rejections (the 800-sweep cyclic search
    # in _find_z does not converge for narrow boxes). Every problem here
    # is feasible by construction, so any typed rejection is a defect.
    rng = np.random.default_rng(17137)
    solved = 0
    for _ in range(150):
        nv = int(rng.integers(2, 6))
        nc = int(rng.integers(0, nv))
        nu = int(rng.integers(nv + 1, nv + 9))
        m_mat = np.eye(nv)
        b_mat = rng.standard_normal((nv, nu))
        j_c = rng.standard_normal((nc, nv)) if nc else np.zeros((0, nv))
        basis = compute_zvcf_nullspace_basis(m_mat=m_mat, b_mat=b_mat, j_c=j_c)
        if basis.nullity == 0:
            continue
        n = basis.null_basis
        tp = n @ (rng.standard_normal(basis.nullity) * 2.0)
        witness = tp + n @ rng.standard_normal(basis.nullity)
        scale_t = max(float(np.max(np.abs(witness))), 1e-9)
        recon = basis.a_op @ tp
        if float(np.max(np.abs(recon))) > zno._eq_tol(
            1e-10, basis.a_op, (recon, np.zeros(nv)), tp
        ):
            continue  # ill-conditioned draw: tp itself fails reconstruction
        margin = float(rng.choice([0.02, 0.05, 0.1, 0.3]))
        half = margin * scale_t * rng.uniform(0.3, 1.0, size=nu)
        tmin, tmax = witness - half, witness + half
        prob = ZvcfNullspaceProblem(
            m_mat,
            b_mat,
            j_c,
            np.zeros(nv),
            tp,
            np.eye(nu),
            rng.standard_normal(nu) * scale_t,
            tmin,
            tmax,
        )
        res = optimize_zvcf_nullspace(prob)
        solved += 1
        assert np.all(res.tau_opt >= tmin - 1e-9 * scale_t)
        assert np.all(res.tau_opt <= tmax + 1e-9 * scale_t)
        assert float(np.max(np.abs(basis.a_op @ res.tau_opt))) <= 1e-9 * scale_t
    assert solved >= 100


def test_t33_narrow_feasible_boxes_are_not_reported_infeasible() -> None:
    # Half-widths near 1e-9 sat at the feasibility LP's solver tolerance, so
    # some boxes holding a known witness were reported empty.
    rng = np.random.default_rng(1)
    for _ in range(3000):
        nv = int(rng.integers(1, 6))
        nu = int(rng.integers(nv + 1, 10))
        nc = int(rng.integers(0, nv + 1))
        b_mat, j_c = rng.normal(size=(nv, nu)), rng.normal(size=(nc, nv))
        tau_p = rng.normal(size=nu)
        basis = zno.compute_zvcf_nullspace_basis(m_mat=np.eye(nv), b_mat=b_mat, j_c=j_c)
        witness = tau_p + basis.null_basis @ rng.normal(size=basis.nullity)
        half = rng.choice([0, 1e-9, 1e-3, 0.3, 2.0]) * rng.uniform(size=nu)
        centre = witness + rng.uniform(-1, 1, nu) * half
        prior = rng.normal(size=nu)
        if not 0.0 < half.max() < 1e-8:
            continue
        zno.optimize_zvcf_nullspace(
            ZvcfNullspaceProblem(
                m_mat=np.eye(nv),
                b_mat=b_mat,
                j_c=j_c,
                a_zvcf=basis.a_op @ tau_p,
                tau_particular=tau_p,
                weight_mat=np.eye(nu),
                tau_prior=prior,
                tau_min=centre - half,
                tau_max=centre + half,
            )
        )


def test_t34_stalled_cyclic_search_bails_to_lp_instead_of_burning_800_sweeps() -> None:
    # CI shard 2/3 at a8ef1ccf: gw1 died running t33. Locally t33 takes
    # ~47 s against the gate's 60 s per-test timeout, and profiling shows
    # ~39 s of it is the first cyclic search burning all 800 sweeps on
    # narrow boxes where it stalls, before the LP decides feasibility in
    # ~2 s total. The first attempt must bail out on stall (the LP polish
    # keeps the full sweep budget) yet still find the feasible point.
    rng = np.random.default_rng(1)
    found = None
    for _ in range(3000):
        nv = int(rng.integers(1, 6))
        nu = int(rng.integers(nv + 1, 10))
        nc = int(rng.integers(0, nv + 1))
        b_mat, j_c = rng.normal(size=(nv, nu)), rng.normal(size=(nc, nv))
        tau_p = rng.normal(size=nu)
        basis = zno.compute_zvcf_nullspace_basis(m_mat=np.eye(nv), b_mat=b_mat, j_c=j_c)
        witness = tau_p + basis.null_basis @ rng.normal(size=basis.nullity)
        half = rng.choice([0, 1e-9, 1e-3, 0.3, 2.0]) * rng.uniform(size=nu)
        centre = witness + rng.uniform(-1, 1, nu) * half
        prior = rng.normal(size=nu)
        if not 0.0 < half.max() < 1e-8 or basis.nullity == 0:
            continue
        lb, ub = centre - half - tau_p, centre + half - tau_p
        scale = float(np.max(np.abs(np.concatenate([lb, ub]))))
        if (
            zno._cyclic_feasible(
                basis.null_basis, lb, ub, np.zeros(basis.nullity), scale
            )
            is None
        ):
            found = (basis, lb, ub, scale)
            break
    assert found is not None, "no stalled narrow box generated (seed drift?)"
    basis, lb, ub, scale = found
    # Stalled first attempt must give up via the stall budget, not sweep 800x.
    assert (
        zno._cyclic_feasible(
            basis.null_basis, lb, ub, np.zeros(basis.nullity), scale, stall_limit=40
        )
        is None
    )
    # ...while _find_z still returns a feasible point (via LP + polish).
    z = zno._find_z(basis.null_basis, lb, ub, np.zeros(basis.nullity))
    nz = basis.null_basis @ z
    assert float(np.max(np.maximum(lb - nz, nz - ub))) <= 1e-9 * max(scale, 1.0)
