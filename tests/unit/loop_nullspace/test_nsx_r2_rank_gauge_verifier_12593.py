from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.loop_nullspace.nsx_r2_rank_gauge_verifier import (
    ConstraintRowGaugePair,
    GaugeShiftInputs,
    NsxR2RankGaugeContractError,
    compare_constraint_row_gauges,
    decompose_r2_four_way_nullspace,
    verify_multiplier_gauge_invariance,
)

pytestmark = pytest.mark.unit


def _canonical_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m_mat = np.diag([2.0, 2.0, 2.0, 2.0]).astype(np.float64)
    # Row 2 duplicates Row 0 -> rank(J_c) = 2 < m = 3, gauge_nullity = 1
    j_c = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    # Col 0: dead; Col 1: closed-loop internal; Col 2: task-null; Col 3: task-range
    b_mat = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    j_t = np.array([[0.0, 0.0, 0.0, 2.0]], dtype=np.float64)
    return m_mat, b_mat, j_c, j_t


def test_r2_four_way_dimensions_and_projectors() -> None:
    m_mat, b_mat, j_c, j_t = _canonical_fixture()
    res = decompose_r2_four_way_nullspace(m_mat, b_mat, j_c, j_t, frame_id="z_up_rh")
    assert (res.d_act_dead, res.d_loop_int, res.d_task_null, res.d_task_range) == (
        1,
        1,
        1,
        1,
    )
    assert np.allclose(res.h_proj, np.diag([0.0, 0.0, 0.5, 0.5]), atol=1e-12)
    assert np.allclose(res.p_act_dead, np.diag([1.0, 0.0, 0.0, 0.0]), atol=1e-12)
    assert np.allclose(res.p_loop_int, np.diag([0.0, 1.0, 0.0, 0.0]), atol=1e-12)
    assert np.allclose(res.p_task_null, np.diag([0.0, 0.0, 1.0, 0.0]), atol=1e-12)
    assert np.allclose(res.p_task_range, np.diag([0.0, 0.0, 0.0, 1.0]), atol=1e-12)
    p_sum = res.p_act_dead + res.p_loop_int + res.p_task_null + res.p_task_range
    assert np.max(np.abs(p_sum - np.eye(4))) <= 1e-12
    assert np.max(np.abs(b_mat @ res.p_act_dead)) <= 1e-12
    assert np.max(np.abs(res.h_proj @ b_mat @ res.p_loop_int)) <= 1e-12
    assert np.max(np.abs(j_t @ res.h_proj @ b_mat @ res.p_task_null)) <= 1e-12
    assert np.max(np.abs(j_c @ res.h_proj)) <= 1e-12


def test_multiplier_gauge_shift_leaves_reaction_and_accel_invariant() -> None:
    m_mat, b_mat, j_c, _ = _canonical_fixture()
    tau = np.array([5.0, 6.0, 4.0, 2.0], dtype=np.float64)
    eta = np.array([10.0, 0.0, -10.0], dtype=np.float64)
    rep = verify_multiplier_gauge_invariance(
        m_mat,
        b_mat,
        j_c,
        tau,
        shift=GaugeShiftInputs(gauge_perturbation=eta),
        frame_id="z_up_rh",
    )
    assert rep.constraint_rank == 2
    assert rep.gauge_nullity == 1
    assert rep.is_unique_multiplier is False
    assert np.allclose(rep.lambda_min_norm, [-3.0, 0.0, -3.0], atol=1e-12)
    assert np.allclose(rep.tau_constraint_nm, [-6.0, 0.0, 0.0, 0.0], atol=1e-12)
    assert np.allclose(rep.qddot_rad_s2, [0.0, 0.0, 2.0, 1.0], atol=1e-12)
    assert np.max(np.abs(j_c.T @ rep.p_gauge)) <= 1e-12
    assert rep.max_reaction_gauge_drift_nm <= 1e-12
    assert rep.max_qddot_gauge_drift_rad_s2 <= 1e-12


def test_invertible_constraint_row_reparameterization_invariance() -> None:
    m_mat, b_mat, j_c, j_t = _canonical_fixture()
    tau = np.array([5.0, 6.0, 4.0, 2.0], dtype=np.float64)
    r_mix = np.array(
        [[2.0, 1.0, 0.0], [0.0, 3.0, 0.0], [1.0, 0.0, -1.0]], dtype=np.float64
    )
    cmp_rep = compare_constraint_row_gauges(
        m_mat,
        b_mat,
        ConstraintRowGaugePair(j_c, r_mix @ j_c),
        j_t,
        tau,
        frame_id="z_up_rh",
    )
    assert cmp_rep.passed is True
    assert cmp_rep.max_projector_diff <= 1e-11
    assert cmp_rep.max_reaction_diff_nm <= 1e-11
    assert cmp_rep.max_qddot_diff_rad_s2 <= 1e-11


def test_non_equivalent_constraint_rows_fail_gauge_comparison() -> None:
    m_mat, b_mat, j_c, j_t = _canonical_fixture()
    tau = np.array([5.0, 6.0, 4.0, 2.0], dtype=np.float64)
    j_c_alt = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    cmp_rep = compare_constraint_row_gauges(
        m_mat,
        b_mat,
        ConstraintRowGaugePair(j_c, j_c_alt),
        j_t,
        tau,
        frame_id="z_up_rh",
    )
    assert cmp_rep.passed is False


@pytest.mark.parametrize(
    "bad_m",
    [
        np.array([[True, False], [False, True]]),
        np.array([[1.0, np.nan], [0.0, 1.0]]),
        np.array([[1.0, 2.0], [2.0, 1.0]]),  # indefinite (non-SPD)
    ],
)
def test_rejects_bool_nonfinite_and_non_spd_inputs(bad_m: np.ndarray) -> None:
    b2 = np.eye(2, dtype=np.float64)
    jc2 = np.array([[1.0, 0.0]], dtype=np.float64)
    jt2 = np.array([[0.0, 1.0]], dtype=np.float64)
    with pytest.raises(NsxR2RankGaugeContractError):
        decompose_r2_four_way_nullspace(bad_m, b2, jc2, jt2, frame_id="z_up_rh")


def test_rejects_invalid_frame_rcond_and_shape_without_mutation() -> None:
    m_mat, b_mat, j_c, j_t = _canonical_fixture()
    m_orig, b_orig, jc_orig, jt_orig = (
        m_mat.copy(),
        b_mat.copy(),
        j_c.copy(),
        j_t.copy(),
    )
    with pytest.raises(NsxR2RankGaugeContractError):
        decompose_r2_four_way_nullspace(m_mat, b_mat, j_c, j_t, frame_id="y_up")
    with pytest.raises(NsxR2RankGaugeContractError):
        decompose_r2_four_way_nullspace(m_mat, b_mat, j_c, j_t, rcond=0.0)
    with pytest.raises(NsxR2RankGaugeContractError):
        decompose_r2_four_way_nullspace(m_mat, b_mat[:3, :], j_c, j_t)
    _ = decompose_r2_four_way_nullspace(m_mat, b_mat, j_c, j_t)
    assert np.array_equal(m_mat, m_orig)
    assert np.array_equal(b_mat, b_orig)
    assert np.array_equal(j_c, jc_orig)
    assert np.array_equal(j_t, jt_orig)


@pytest.mark.parametrize(
    "bad_b",
    [
        np.eye(4) + 1j,
        np.array([["1", "0", "0", "0"]] * 4),
    ],
    ids=["complex", "string"],
)
def test_rejects_non_real_numeric_array_dtypes(bad_b: np.ndarray) -> None:
    m_mat, _, j_c, j_t = _canonical_fixture()
    with pytest.raises(NsxR2RankGaugeContractError):
        decompose_r2_four_way_nullspace(m_mat, bad_b, j_c, j_t)


@pytest.mark.parametrize("bad_atol", [1.0, 1e300, float("inf")])
def test_compare_rejects_atol_above_ceiling(bad_atol: float) -> None:
    m_mat, b_mat, j_c, j_t = _canonical_fixture()
    pair = ConstraintRowGaugePair(j_c, np.eye(4)[:3])
    with pytest.raises(NsxR2RankGaugeContractError):
        compare_constraint_row_gauges(
            m_mat, b_mat, pair, j_t, np.ones(4), atol=bad_atol
        )


def test_inconsistent_constraint_acceleration_fails_closed() -> None:
    m_mat, b_mat, j_c, _ = _canonical_fixture()
    # Rows 0 and 2 are identical, so gamma must agree on them to be consistent.
    shift = GaugeShiftInputs(gamma_c=np.array([1.0, 0.0, 2.0]))
    with pytest.raises(NsxR2RankGaugeContractError):
        verify_multiplier_gauge_invariance(m_mat, b_mat, j_c, np.ones(4), shift=shift)


@pytest.mark.parametrize("bad_rcond", ["x", None, [1e-12]])
def test_rejects_non_real_rcond_with_contract_error(bad_rcond: object) -> None:
    m_mat, b_mat, j_c, j_t = _canonical_fixture()
    with pytest.raises(NsxR2RankGaugeContractError):
        decompose_r2_four_way_nullspace(
            m_mat, b_mat, j_c, j_t, rcond=cast(Any, bad_rcond)
        )


def test_rejects_wrong_type_shift_and_gauge_pair() -> None:
    m_mat, b_mat, j_c, j_t = _canonical_fixture()
    with pytest.raises(NsxR2RankGaugeContractError):
        verify_multiplier_gauge_invariance(
            m_mat, b_mat, j_c, np.ones(4), shift=cast(Any, {})
        )
    with pytest.raises(NsxR2RankGaugeContractError):
        compare_constraint_row_gauges(
            m_mat, b_mat, cast(Any, (j_c, j_c)), j_t, np.ones(4)
        )
