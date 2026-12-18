"""Failing-first zero-mock TDD tests for UpstreamDrift#13624 Slice 4."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.simulation_backends.zvcf_nullspace_optimizer import (
    ZvcfInfeasibleBoundsError,
    ZvcfNullspaceContractError,
    ZvcfNullspaceProblem,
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
