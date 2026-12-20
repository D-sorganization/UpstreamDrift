"""Failing-first offline zero-mock TDD suite for the #12726 conditioning slice (DBC-12726-C-PRE-01/02/03, POST-01/02)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.loop_nullspace.variability_conditioning import (
    CovarianceConditioningError,
    CyclicOrInvalidInputError,
    SwingEnsembleAlignmentError,
    aggregate_multiswing_variability,
    condition_sample_covariance,
    partition_conditioned_ucm,
)

pytestmark = pytest.mark.unit


def test_ucm_orthogonality_and_trace_conservation() -> None:
    rng = np.random.default_rng(12726)
    samples = rng.normal(0.0, 0.4, size=(24, 4))
    cov_res = condition_sample_covariance(samples)
    j_mat = np.array([[1.0, -1.0, 0.5, 0.0], [0.0, 1.0, 2.0, -1.0]], dtype=np.float64)
    part = partition_conditioned_ucm(j_mat, cov_res)

    assert part.fallback_mode == "NOMINAL_REDUNDANT"
    assert part.d_ort == 2 and part.d_ucm == 2
    assert np.max(np.abs(part.p_ucm @ part.p_ort)) <= 1e-12
    assert np.max(np.abs(part.p_ucm + part.p_ort - np.eye(4))) <= 1e-12
    assert abs((part.v_ucm + part.v_ort) - part.v_tot) <= 1e-12 * max(1.0, part.v_tot)
    assert part.v_ucm_per_dof is not None and part.v_ort_per_dof is not None
    dof_sum = part.d_ucm * part.v_ucm_per_dof + part.d_ort * part.v_ort_per_dof
    assert abs(dof_sum - 4.0 * part.v_tot_per_dof) <= 1e-12 * max(1.0, part.v_tot)


def test_singular_and_rank_deficient_jacobian_svd_fallbacks() -> None:
    cov_res = condition_sample_covariance(np.diag([0.2, 0.5, 0.3]), is_covariance=True)

    p_zero = partition_conditioned_ucm(np.zeros((2, 3), dtype=np.float64), cov_res)
    assert p_zero.fallback_mode == "ZERO_RANK_FALLBACK"
    assert p_zero.d_ucm == 3 and p_zero.d_ort == 0
    assert abs(p_zero.v_ucm - p_zero.v_tot) <= 1e-12 and p_zero.v_ort == 0.0
    assert p_zero.delta_v is None

    j_collinear = np.array([[1.0, 2.0, -1.0], [2.0, 4.0, -2.0]], dtype=np.float64)
    p_def = partition_conditioned_ucm(j_collinear, cov_res)
    assert p_def.fallback_mode == "RANK_DEFICIENT_TRUNCATED"
    assert p_def.effective_rank == 1 and p_def.d_ucm == 2
    assert abs((p_def.v_ucm + p_def.v_ort) - p_def.v_tot) <= 1e-12

    p_full = partition_conditioned_ucm(np.eye(3, dtype=np.float64), cov_res)
    assert p_full.fallback_mode == "FULL_RANK_ZERO_NULLITY"
    assert p_full.d_ucm == 0 and abs(p_full.v_ort - p_full.v_tot) <= 1e-12
    assert p_full.delta_v is None


def test_covariance_psd_clipping_shrinkage_and_indefinite_rejection() -> None:
    near_psd = np.diag([1.0, 0.2, -5.0e-14])
    cond = condition_sample_covariance(near_psd, is_covariance=True, shrinkage=0.25)
    assert cond.min_eig >= 0.0
    assert abs(cond.trace_var - float(np.trace(np.diag([1.0, 0.2, 0.0])))) <= 1e-12
    assert not cond.sigma.flags.writeable

    with pytest.raises(CovarianceConditioningError):
        condition_sample_covariance(np.diag([1.0, -1.0e-4]), is_covariance=True)

    with pytest.raises(CovarianceConditioningError):
        condition_sample_covariance(
            np.diag([1.0, 1.0e-12]), is_covariance=True, kappa_max=1.0e6
        )


def test_multiswing_huygens_steiner_and_tnc_additivity() -> None:
    rng = np.random.default_rng(97)
    b1 = rng.normal(-0.3, 0.2, size=(5, 4, 3))
    b2 = rng.normal(0.4, 0.3, size=(7, 4, 3))
    tnc_rows = np.array(
        [
            [-0.40, -0.10, -0.25, -0.75],
            [-0.20, 0.05, -0.15, -0.30],
            [-0.50, -0.05, -0.35, -0.90],
            [-0.30, -0.10, -0.20, -0.60],
        ],
        dtype=np.float64,
    )
    summary = aggregate_multiswing_variability([b1, b2], tnc_rows, phase_index=3)
    all_impact = np.vstack([b1[:, 3, :], b2[:, 3, :]])
    expected_cov = np.cov(all_impact, rowvar=False, ddof=1)

    assert summary.n_swings == 12 and summary.n_phases == 4 and summary.n_dof == 3
    assert np.max(np.abs(summary.pooled_cov - expected_cov)) <= 1e-12
    reconstructed = (summary.within_scatter + summary.between_scatter) / 11.0
    assert np.max(np.abs(summary.pooled_cov - reconstructed)) <= 1e-12
    tnc_sum = summary.tnc_tolerance + summary.tnc_noise + summary.tnc_covariation
    assert abs(tnc_sum - summary.tnc_delta_r) <= 1e-12


def test_input_hygiene_bool_nan_overflow_and_alignment_errors() -> None:
    with pytest.raises(CyclicOrInvalidInputError):
        condition_sample_covariance([[True, False], [False, True]])
    with pytest.raises(CyclicOrInvalidInputError):
        condition_sample_covariance(
            np.array([[1.0, np.bool_(True)], [0.2, 0.3]], dtype=object)
        )
    with pytest.raises(CyclicOrInvalidInputError):
        condition_sample_covariance([[1.0, float("nan")], [0.2, 0.3]])
    with pytest.raises(CyclicOrInvalidInputError):
        condition_sample_covariance([[10**400, 1.0], [1.0, 2.0]])
    with pytest.raises(CyclicOrInvalidInputError):
        condition_sample_covariance([[1.5e151, 0.0], [0.0, 1.0]])
    with pytest.raises(SwingEnsembleAlignmentError):
        condition_sample_covariance(np.zeros((1, 3), dtype=np.float64))
    with pytest.raises(SwingEnsembleAlignmentError):
        condition_sample_covariance(np.eye(2), is_covariance=True, frame_id="y_up_rh")

    b_ok = np.ones((3, 5, 2), dtype=np.float64)
    b_bad = np.ones((3, 4, 2), dtype=np.float64)
    tnc_ok = np.zeros((5, 4), dtype=np.float64)
    with pytest.raises(SwingEnsembleAlignmentError):
        aggregate_multiswing_variability([b_ok, b_bad], tnc_ok)
    with pytest.raises(CyclicOrInvalidInputError):
        aggregate_multiswing_variability([b_ok], tnc_ok, phase_index=True)


def test_cyclic_inputs_fail_closed_without_recursion_error() -> None:
    cyc_list: list[object] = []
    cyc_list.append(cyc_list)
    with pytest.raises(CyclicOrInvalidInputError):
        condition_sample_covariance(cyc_list)

    obj_arr = np.empty((2, 2), dtype=object)
    obj_arr[:] = 1.0
    obj_arr[0, 0] = obj_arr
    with pytest.raises(CyclicOrInvalidInputError):
        condition_sample_covariance(obj_arr)


def test_clean_numeric_plain_inputs_keep_documented_shape() -> None:
    from src.shared.python.loop_nullspace.variability_conditioning import _clean_numeric

    assert _clean_numeric([[1.0, 2.0], [3.0, 4.0]], "list2d").shape == (2, 2)
    assert _clean_numeric(((1.0, 2.0), (3.0, 4.0)), "tuple2d").shape == (2, 2)
    assert _clean_numeric([1.0, 2.0, 3.0], "list1d").shape == (3,)
    assert _clean_numeric(3.0, "s").shape == ()
    obj = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=object)
    out = _clean_numeric(obj, "obj2d")
    assert out.shape == (2, 2) and out.dtype == np.float64
    np.testing.assert_array_equal(out, [[1.0, 2.0], [3.0, 4.0]])


def test_plain_python_and_object_inputs_match_float64_fast_path() -> None:
    rng = np.random.default_rng(12726)
    samples = rng.normal(0.0, 0.4, size=(24, 4))
    ref = condition_sample_covariance(samples)
    samples_list = samples.tolist()
    snapshot = [row[:] for row in samples_list]
    samples_obj = samples.astype(object)
    for variant in (samples_list, tuple(tuple(r) for r in samples_list), samples_obj):
        res = condition_sample_covariance(variant)
        assert res.sigma.shape == (4, 4) and not res.sigma.flags.writeable
        np.testing.assert_allclose(res.sigma, ref.sigma, rtol=0.0, atol=1e-15)
    assert samples_list == snapshot
    assert samples_obj.dtype == object and samples_obj.shape == (24, 4)

    cov_list = [[0.2, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.3]]
    cov_res = condition_sample_covariance(cov_list, is_covariance=True)
    assert cov_res.sigma.shape == (3, 3)

    j_list = [[1.0, -1.0, 0.5, 0.0], [0.0, 1.0, 2.0, -1.0]]
    part = partition_conditioned_ucm(j_list, ref)
    part_ref = partition_conditioned_ucm(np.array(j_list, dtype=np.float64), ref)
    assert part.fallback_mode == part_ref.fallback_mode == "NOMINAL_REDUNDANT"
    assert part.p_ucm.shape == (4, 4) and not part.p_ucm.flags.writeable
    np.testing.assert_allclose(part.p_ucm, part_ref.p_ucm, rtol=0.0, atol=1e-15)
    assert j_list == [[1.0, -1.0, 0.5, 0.0], [0.0, 1.0, 2.0, -1.0]]


def test_multiswing_plain_python_batches_tnc_and_phase_weights() -> None:
    rng = np.random.default_rng(97)
    b1 = rng.normal(-0.3, 0.2, size=(5, 4, 3))
    b2 = rng.normal(0.4, 0.3, size=(7, 4, 3))
    tnc = [
        [-0.40, -0.10, -0.25, -0.75],
        [-0.20, 0.05, -0.15, -0.30],
        [-0.50, -0.05, -0.35, -0.90],
        [-0.30, -0.10, -0.20, -0.60],
    ]
    weights = [1.0, 2.0, 3.0, 4.0]
    ref = aggregate_multiswing_variability(
        [b1, b2], np.array(tnc), phase_weights=np.array(weights), phase_index=3
    )
    b1_list, b2_list = b1.tolist(), b2.tolist()
    got = aggregate_multiswing_variability(
        [b1_list, tuple(b2_list)], tnc, phase_weights=tuple(weights), phase_index=3
    )
    assert got.n_swings == 12 and got.n_phases == 4 and got.n_dof == 3
    assert got.pooled_cov.shape == (3, 3) and not got.pooled_cov.flags.writeable
    np.testing.assert_allclose(got.pooled_cov, ref.pooled_cov, rtol=0.0, atol=1e-15)
    assert abs(got.tnc_delta_r - ref.tnc_delta_r) <= 1e-15
    got_list_w = aggregate_multiswing_variability(
        [b1, b2], tnc, phase_weights=weights, phase_index=3
    )
    assert abs(got_list_w.tnc_tolerance - ref.tnc_tolerance) <= 1e-15
    assert weights == [1.0, 2.0, 3.0, 4.0] and b1_list == b1.tolist()
