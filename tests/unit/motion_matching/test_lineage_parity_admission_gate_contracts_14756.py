"""Contract holes and isolated negatives for the lineage parity admission gate (#14756)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

import src.shared.python.motion_matching.lineage_parity_admission_gate as g

pytestmark = pytest.mark.unit

H1, H_TIP, H_TAU = "1" * 64, "4" * 64, "5" * 64
_Z2, _Z3 = np.zeros((10, 2)), np.zeros((10, 3, 3))
_T = np.linspace(0.0, 0.9, 10)


def _anc(tip=H_TIP, idx=3, model=H1):  # type: ignore[no-untyped-def]
    return g.LineageChainAnchorV1(model, H1, H1, tip, idx)


def _tau(tot=10, ev=10, cap=None, err=4e-4, ok=True, idx=3, eng="drake"):  # type: ignore[no-untyped-def]
    return g.BoundedTorqueSummaryV1(
        ok,
        tot,
        ev,
        cap,
        err,
        H_TAU,
        chain_tip_sha256=H_TIP,
        chain_index=idx,
        engine_id=eng,
    )


def _sub(eng, q=_Z2, p=_Z3, rmse=0.01, anc=None, t=_T):  # type: ignore[no-untyped-def]
    return g.EngineFitSubmissionV1(eng, "z_up_rh", "SI", t, q, p, rmse, anc or _anc())


def _eval(ref, cand, tau=None, slices=()):  # type: ignore[no-untyped-def]
    return g.evaluate_lineage_parity_admission(
        ref, cand, tau or _tau(), H_TIP, 3, quat_wxyz_slices=slices
    )


def _receipt(**kw):  # type: ignore[no-untyped-def]
    base = {
        "admitted": True,
        "reason_codes": (),
        "reference_engine_id": "mujoco",
        "candidate_engine_id": "drake",
        "frame_count": 10,
        "q_pairwise_rms_rad": 0.0,
        "q_pairwise_max_rad": 0.0,
        "pos_pairwise_rms_m": 0.0,
        "terminal_pos_rms_m": 0.0,
        "max_torque_rel_err": 0.0,
        "chain_tip_sha256": H_TIP,
        "chain_index": 3,
        "torque_receipt_sha256": H_TAU,
        "model_sha256": H1,
        "source_capture_sha256": H1,
        "fit_params_sha256": H1,
    }
    return g.LineageParityAdmissionReceiptV1(**{**base, **kw})


def test_valid_receipt_still_seals_and_verifies() -> None:
    assert g.verify_admission_receipt_sha256(_receipt()) is True


@pytest.mark.parametrize(
    "field, bad",
    [
        ("admitted", 1),
        ("reason_codes", ["X"]),
        ("reason_codes", (3,)),
        ("reference_engine_id", "drake"),
        ("candidate_engine_id", "bogus"),
        ("frame_count", -7),
        ("frame_count", True),
        ("q_pairwise_rms_rad", -1.0),
        ("pos_pairwise_rms_m", float("nan")),
        ("max_torque_rel_err", float("inf")),
        ("chain_tip_sha256", "not-a-sha"),
        ("torque_receipt_sha256", g.EMPTY_SHA256),
        ("chain_index", -9),
        ("admitted", False),
    ],
)
def test_receipt_rejects_garbage_at_construction(field: str, bad: object) -> None:
    with pytest.raises((TypeError, g.LineageAdmissionContractError)):
        _receipt(**{field: bad})


def test_receipt_rejects_admitted_with_reason_codes() -> None:
    with pytest.raises(g.LineageAdmissionContractError):
        _receipt(admitted=True, reason_codes=("TORQUE_GATE_FAILED_16812",))


@pytest.mark.parametrize(
    "bad",
    [np.zeros((10, 2), dtype=np.complex128), np.zeros((10, 2), dtype=object)],
)
def test_freeze_rejects_complex_and_object_arrays(bad: np.ndarray) -> None:
    with pytest.raises(TypeError):
        _sub("mujoco", q=bad)


@pytest.mark.parametrize(
    "slices",
    [((50, 54),), ((4, 0),), ((0, 3),), ((0, 4), (2, 6)), ((0.0, 4),), ((-1, 3),)],
)
def test_quaternion_slices_are_validated(slices: tuple) -> None:
    q = np.tile([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (10, 1))
    with pytest.raises(g.LineageAdmissionContextError):
        _eval(_sub("mujoco", q=q), _sub("drake", q=q), slices=slices)


def test_quaternion_sign_alignment_needs_the_slice() -> None:
    q = np.tile([1.0, 0.0, 0.0, 0.0], (10, 1))
    ref, cand = _sub("mujoco", q=q), _sub("drake", q=-q)
    assert _eval(ref, cand, slices=((0, 4),)).admitted is True
    assert "TRAJECTORY_DIVERGENCE_EQUAL_RMSE_10350" in _eval(ref, cand).reason_codes


@pytest.mark.parametrize(
    "field, bad",
    [("engine_id", "bogus"), ("frame_id", "y_up_rh"), ("units", "mm")],
)
def test_submission_context_guards_are_isolated(field: str, bad: str) -> None:
    with pytest.raises(g.LineageAdmissionContextError, match="engine/frame/units"):
        replace(_sub("drake"), **{field: bad})


@pytest.mark.parametrize(
    "ref_engine, cand_engine", [("drake", "pinocchio"), ("mujoco", "mujoco")]
)
def test_engine_pair_guards_are_isolated(ref_engine: str, cand_engine: str) -> None:
    with pytest.raises(g.LineageAdmissionContextError, match="reference/candidate"):
        _eval(_sub(ref_engine), _sub(cand_engine))


def test_evaluate_rejects_wrong_argument_types() -> None:
    sub = _sub("mujoco")
    with pytest.raises(TypeError):
        g.evaluate_lineage_parity_admission(None, sub, _tau(), H_TIP, 3)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        g.evaluate_lineage_parity_admission(sub, None, _tau(), H_TIP, 3)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        g.evaluate_lineage_parity_admission(sub, _sub("drake"), None, H_TIP, 3)  # type: ignore[arg-type]


def _reasons(ref, cand, tau=None):  # type: ignore[no-untyped-def]
    return set(_eval(ref, cand, tau).reason_codes)


STALE = {"STALE_LINEAGE_HASH_CHAIN_16789"}
TRUNC = {"TORQUE_GATE_FRAME_TRUNCATION_16812"}


@pytest.mark.parametrize(
    "cand_anc, ref_anc",
    [
        (_anc(idx=2), None),
        (_anc(model="2" * 64), None),
        (None, _anc(tip="9" * 64)),
        (_anc(tip="9" * 64), None),
    ],
)
def test_each_lineage_mismatch_alone_is_stale(cand_anc, ref_anc) -> None:  # type: ignore[no-untyped-def]
    assert _reasons(_sub("mujoco", anc=ref_anc), _sub("drake", anc=cand_anc)) == STALE


def test_target_rmse_mismatch_alone() -> None:
    got = _reasons(_sub("mujoco"), _sub("drake", rmse=0.0102))
    assert got == {"TARGET_RMSE_PARITY_MISMATCH_10350"}


def test_terminal_residual_alone_and_whole_horizon_alone() -> None:
    divergent = {"TRAJECTORY_DIVERGENCE_EQUAL_RMSE_10350"}
    tail = np.zeros((10, 3, 3))
    tail[8:] = 2.0e-4  # terminal rms 2e-4 > 1.5e-4, whole-horizon 8.9e-5 <= 1e-4
    assert _reasons(_sub("mujoco"), _sub("drake", p=tail)) == divergent
    flat = np.full((10, 3, 3), 1.2e-4)  # whole 1.2e-4 > 1e-4, terminal <= 1.5e-4
    assert _reasons(_sub("mujoco"), _sub("drake", p=flat)) == divergent
    small = np.full((10, 3, 3), 5.0e-5)
    assert _reasons(_sub("mujoco"), _sub("drake", p=small)) == set()


def test_q_rms_and_q_inf_ceilings_are_isolated() -> None:
    divergent = {"TRAJECTORY_DIVERGENCE_EQUAL_RMSE_10350"}
    uniform = np.full((10, 2), 2.5e-3)  # rms 2.5e-3 > 2e-3, max 2.5e-3 <= 5e-3
    assert _reasons(_sub("mujoco"), _sub("drake", q=uniform)) == divergent
    spike = np.zeros((10, 2))
    spike[3, 0] = 6.0e-3  # max 6e-3 > 5e-3, rms 1.34e-3 <= 2e-3
    assert _reasons(_sub("mujoco"), _sub("drake", q=spike)) == divergent


@pytest.mark.parametrize(
    "tau, expected",
    [
        (_tau(ok=False), {"TORQUE_GATE_FAILED_16812"}),
        (_tau(err=2e-3), {"TORQUE_GATE_FAILED_16812"}),
        (_tau(12, 12), TRUNC),
        (_tau(10, 9), TRUNC),
    ],
)
def test_each_torque_defect_alone(tau, expected) -> None:  # type: ignore[no-untyped-def]
    assert _reasons(_sub("mujoco"), _sub("drake"), tau) == expected


def test_torque_cap_contradiction_rejected_at_construction() -> None:
    with pytest.raises(g.LineageAdmissionContractError):
        _tau(10, 10, 5)


def test_context_and_input_checks_fail_closed() -> None:
    ref = _sub("mujoco")
    with pytest.raises(g.LineageAdmissionContextError):
        _eval(ref, _sub("drake", t=_T + 1e-6))  # timestamp skew
    with pytest.raises(g.LineageAdmissionContextError):
        _eval(ref, _sub("drake", q=np.zeros((9, 2)), p=np.zeros((9, 3, 3)), t=_T[:9]))
    with pytest.raises(g.LineageAdmissionContractError):
        _sub("mujoco", t=_T[::-1].copy())  # not increasing
    with pytest.raises(g.LineageAdmissionContractError):
        _sub("mujoco", q=np.where(np.eye(10, 2) > 0, np.nan, 0.0))
    with pytest.raises(g.LineageAdmissionContractError):
        _tau(10, 11)  # evaluated > total


def test_receipt_replace_cannot_forge_admission() -> None:
    rec = _eval(_sub("mujoco"), _sub("drake"))
    with pytest.raises(g.LineageAdmissionContractError):
        replace(rec, admitted=True, reason_codes=("X",))


_HUGE = 10**400


@pytest.mark.parametrize(
    "build",
    [
        lambda: _anc(idx=_HUGE),
        lambda: _tau(tot=_HUGE),
        lambda: _tau(err=_HUGE),
        lambda: _sub("drake", rmse=_HUGE),
        lambda: _receipt(frame_count=_HUGE),
        lambda: g.evaluate_lineage_parity_admission(
            _sub("mujoco"), _sub("drake"), _tau(), H_TIP, _HUGE
        ),
    ],
)
def test_out_of_float_range_integers_raise_the_contract_error(
    build: Callable[[], object],
) -> None:
    with pytest.raises(g.LineageAdmissionContractError):
        build()


def test_torque_receipt_from_another_engine_alone_is_stale() -> None:
    assert _reasons(_sub("mujoco"), _sub("drake"), _tau(eng="pinocchio")) == STALE


def test_torque_receipt_from_another_chain_index_alone_is_stale() -> None:
    assert _reasons(_sub("mujoco"), _sub("drake"), _tau(idx=4)) == STALE


def test_torque_frame_truncation_alone() -> None:
    assert _reasons(_sub("mujoco"), _sub("drake"), _tau(tot=10, ev=6, cap=6)) == TRUNC


def test_torque_gate_failure_alone() -> None:
    assert _reasons(_sub("mujoco"), _sub("drake"), _tau(ok=False)) == {
        "TORQUE_GATE_FAILED_16812"
    }


def test_torque_summary_rejects_an_engine_outside_the_allowlist() -> None:
    with pytest.raises(g.LineageAdmissionContextError):
        _tau(eng="bogus")


def test_max_skew_s_above_the_module_bound_is_rejected() -> None:
    with pytest.raises(g.LineageAdmissionContractError):
        _sub("drake").compute_pairwise_metrics(_sub("mujoco"), max_skew_s=1.0e-9)


@pytest.mark.parametrize(
    "bad_q, bad_p",
    [
        (np.zeros((9, 2)), _Z3),
        (_Z2, np.zeros((10, 3, 2))),
        (_Z2, np.zeros((1, 3, 3))),
    ],
)
def test_array_shape_is_bound_to_the_timestamp_axis(
    bad_q: np.ndarray, bad_p: np.ndarray
) -> None:
    with pytest.raises(g.LineageAdmissionContractError):
        _sub("drake", q=bad_q, p=bad_p)


def test_terminal_window_is_time_based_not_index_based() -> None:
    # Row 7 (t=0.85 s) is inside the last 20 % of the horizon but outside the
    # last 20 % of the sample count, so only a time-based window sees it.
    t = np.array([0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.85, 0.95, 1.0])
    p = np.zeros((10, 3, 3))
    p[7] = 3.0e-4
    divergent = {"TRAJECTORY_DIVERGENCE_EQUAL_RMSE_10350"}
    assert _reasons(_sub("mujoco", t=t), _sub("drake", p=p, t=t)) == divergent


def test_receipt_seal_is_a_pinned_canonical_digest() -> None:
    rec = _receipt()
    assert (
        rec.receipt_sha256
        == "b5decfda44ae71ec5284627a1c45f848d05daa14e7ca3f1a0f40091615fb2327"
    )
    neg_zero = _receipt(q_pairwise_rms_rad=np.float32(-0.0))
    assert neg_zero.receipt_sha256 == rec.receipt_sha256


def test_resealed_forgery_of_over_ceiling_metrics_fails_verification() -> None:
    forged = _receipt()
    object.__setattr__(forged, "q_pairwise_rms_rad", 0.5)
    object.__setattr__(forged, "receipt_sha256", g._digest_receipt(forged))
    assert g.verify_admission_receipt_sha256(forged) is False


def test_each_policy_field_is_bounded_by_its_own_named_ceiling() -> None:
    pol = g.AdmissionPolicyV1()
    for name, ceiling in g.CANONICAL_CEILINGS.items():
        assert getattr(pol, name) == ceiling
        g.AdmissionPolicyV1(**{name: ceiling / 10.0})
        with pytest.raises(g.AdmissionToleranceWideningError):
            g.AdmissionPolicyV1(**{name: ceiling * 10.0})


@pytest.mark.parametrize(
    "field, ceiling",
    [
        ("q_pairwise_rms_rad", 2.0e-3),
        ("q_pairwise_max_rad", 5.0e-3),
        ("pos_pairwise_rms_m", 1.0e-4),
        ("terminal_pos_rms_m", 1.5e-4),
        ("max_torque_rel_err", 1.0e-3),
    ],
)
def test_each_receipt_metric_is_bounded_by_its_own_named_ceiling(
    field: str, ceiling: float
) -> None:
    assert g.CANONICAL_CEILINGS[dict(g._RECEIPT_METRIC_CEILINGS)[field]] == ceiling
    assert _receipt(**{field: ceiling}).admitted is True
    with pytest.raises(g.LineageAdmissionContractError):
        _receipt(**{field: ceiling * 10.0})


def test_canonical_ceiling_values_are_pinned_per_metric() -> None:
    assert dict(g.CANONICAL_CEILINGS) == {
        "max_q_pairwise_rms_rad": 2.0e-3,
        "max_q_pairwise_inf_rad": 5.0e-3,
        "max_pos_pairwise_rms_m": 1.0e-4,
        "max_terminal_pos_rms_m": 1.5e-4,
        "max_torque_rel_err": 1.0e-3,
        "max_target_rmse_diff_rad": 1.0e-4,
        "max_timestamp_skew_s": 1.0e-12,
    }


def test_canonical_ceilings_cannot_be_widened_by_a_caller() -> None:
    with pytest.raises(TypeError):
        g.CANONICAL_CEILINGS["max_q_pairwise_rms_rad"] = 1e9  # type: ignore[index]
