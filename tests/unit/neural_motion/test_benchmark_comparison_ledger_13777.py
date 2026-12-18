"""Offline unit tests for paired ML warm-start benchmark comparison ledger (#13777)."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.neural_motion.benchmark_comparison_ledger import (
    BenchmarkLedgerContractError,
    BlockedPre13758ArtifactError,
    ClubBenchmarkSubmissionV1,
    evaluate_lbfgs60_comparison_ledger,
    hash_stub_knot_proposal,
    verify_benchmark_ledger_digest,
)

pytestmark = pytest.mark.unit


def _valid_digest(seed_offset: float) -> str:
    t_s = np.array([0.0, 0.12, 0.24])
    q = np.array(
        [[0.0, seed_offset], [0.2, seed_offset + 0.1], [0.4, seed_offset + 0.2]]
    )
    return hash_stub_knot_proposal(t_s, q)


def _club_sub(
    club_id: str, warm_rmse_m: float, cold_rmse_m: float, offset: float
) -> ClubBenchmarkSubmissionV1:
    return ClubBenchmarkSubmissionV1(
        club_id=club_id,
        model_kind="stub_deterministic",
        proposal_only=True,
        training_invoked=False,
        corpus_generation_invoked=False,
        hand_fix_13758_merged=False,
        replay_engine="mujoco_native_full_body",
        native_replay_verified=True,
        rk4_anchor_verified=True,
        ood_flagged=False,
        warm_converged=True,
        warm_native_rmse_m=warm_rmse_m,
        cold_native_rmse_m=cold_rmse_m,
        surrogate_rms_m=0.004,
        warm_lbfgs_iters=38,
        cold_lbfgs_iters=60,
        warm_wall_time_s=1.25,
        cold_wall_time_s=2.00,
        stub_proposal_sha256=_valid_digest(offset),
    )


def test_tv01_paired_driver_and_iron_promote_and_seal() -> None:
    drv = _club_sub("canonical_driver", 0.0218, 0.0408, 0.01)
    irn = _club_sub("canonical_7iron", 0.0236, 0.0426, 0.02)
    ledger = evaluate_lbfgs60_comparison_ledger((drv, irn))
    assert ledger.batch_r05_promoted is True
    assert ledger.batch_status == "promoted_r05_paired"
    r0, r1 = ledger.rows
    assert math.isclose(
        r0.delta_vs_pinned_baseline_m, -0.0190, rel_tol=0.0, abs_tol=1e-12
    )
    assert math.isclose(
        r1.delta_vs_pinned_baseline_m, -0.0190, rel_tol=0.0, abs_tol=1e-12
    )
    assert math.isclose(r0.speedup_ratio, 1.60, rel_tol=0.0, abs_tol=1e-12)
    assert verify_benchmark_ledger_digest(ledger) is True
    tampered = replace(ledger, batch_r05_promoted=False)
    assert verify_benchmark_ledger_digest(tampered) is False


def test_tv02_single_club_or_iron_g1_breach_fails_closed() -> None:
    drv = _club_sub("canonical_driver", 0.0195, 0.0408, 0.01)
    with pytest.raises(BenchmarkLedgerContractError):
        evaluate_lbfgs60_comparison_ledger((drv,))
    irn_breach = _club_sub("canonical_7iron", 0.0254, 0.0426, 0.02)
    ledger = evaluate_lbfgs60_comparison_ledger((drv, irn_breach))
    assert ledger.batch_r05_promoted is False
    assert ledger.batch_status == "rejected_paired_gate"


def test_tv03_surrogate_rms_cannot_override_unverified_native_or_iter_regression() -> (
    None
):
    drv_base = _club_sub("canonical_driver", 0.0180, 0.0408, 0.01)
    drv = replace(drv_base, native_replay_verified=False, surrogate_rms_m=0.001)
    irn_base = _club_sub("canonical_7iron", 0.0190, 0.0426, 0.02)
    irn = replace(irn_base, warm_lbfgs_iters=60, cold_lbfgs_iters=45)
    ledger = evaluate_lbfgs60_comparison_ledger((drv, irn))
    assert ledger.batch_r05_promoted is False


def test_tv04_training_corpus_or_non_stub_pre_13758_raises() -> None:
    drv = _club_sub("canonical_driver", 0.0210, 0.0408, 0.01)
    irn = _club_sub("canonical_7iron", 0.0220, 0.0426, 0.02)
    for bad in (
        replace(drv, training_invoked=True),
        replace(drv, corpus_generation_invoked=True),
        replace(drv, model_kind="mlp_inverse_v1", hand_fix_13758_merged=False),
    ):
        with pytest.raises(BlockedPre13758ArtifactError):
            evaluate_lbfgs60_comparison_ledger((bad, irn))


def test_tv05_pre_coercion_bool_nan_inf_and_neg_zero_digest() -> None:
    t_a = np.array([0.0, 0.5], dtype=np.float64)
    q_pos = np.array([[0.0, 1.0], [0.5, 2.0]], dtype=np.float64)
    q_neg = np.array([[-0.0, 1.0], [0.5, 2.0]], dtype=np.float64)
    assert hash_stub_knot_proposal(t_a, q_pos) == hash_stub_knot_proposal(t_a, q_neg)
    drv = _club_sub("canonical_driver", 0.02, 0.0408, 0.01)
    irn = _club_sub("canonical_7iron", 0.0220, 0.0426, 0.02)
    bad_bool = replace(drv, warm_native_rmse_m=True)
    with pytest.raises(TypeError):
        evaluate_lbfgs60_comparison_ledger((bad_bool, irn))
    bad_nan = replace(drv, warm_wall_time_s=float("nan"))
    with pytest.raises(ValueError):
        evaluate_lbfgs60_comparison_ledger((bad_nan, irn))


def test_tv06_non_bool_gate_flags_raise_type_error() -> None:
    drv = _club_sub("canonical_driver", 0.02, 0.0408, 0.01)
    irn = _club_sub("canonical_7iron", 0.0220, 0.0426, 0.02)
    for bad in (
        replace(drv, proposal_only="false"),  # type: ignore[arg-type]
        replace(drv, native_replay_verified="yes"),  # type: ignore[arg-type]
        replace(drv, rk4_anchor_verified=1),  # type: ignore[arg-type]
        replace(drv, ood_flagged=0),  # type: ignore[arg-type]
        replace(drv, warm_converged=np.bool_(True)),  # type: ignore[arg-type]
        replace(drv, training_invoked=0),  # type: ignore[arg-type]
        replace(drv, hand_fix_13758_merged="no"),  # type: ignore[arg-type]
    ):
        with pytest.raises(TypeError):
            evaluate_lbfgs60_comparison_ledger((bad, irn))


def test_tv07_complex_knot_arrays_are_rejected_not_truncated() -> None:
    t_real = np.array([0.0, 0.5], dtype=np.float64)
    q_real = np.array([[0.0, 1.0], [0.5, 2.0]], dtype=np.float64)
    q_complex = q_real.astype(np.complex128)
    q_complex[0, 1] = 1.0 + 9.0j
    with pytest.raises(TypeError):
        hash_stub_knot_proposal(t_real, q_complex)
    with pytest.raises(TypeError):
        hash_stub_knot_proposal(t_real.astype(np.complex128), q_real)


def test_tv08_speedup_overflow_raises_contract_error_not_bare_json_error() -> None:
    drv = _club_sub("canonical_driver", 0.02, 0.0408, 0.01)
    irn = _club_sub("canonical_7iron", 0.0220, 0.0426, 0.02)
    extreme = replace(drv, warm_wall_time_s=1e-308, cold_wall_time_s=1e308)
    with pytest.raises(BenchmarkLedgerContractError):
        evaluate_lbfgs60_comparison_ledger((extreme, irn))


def test_tv09_warm_arm_worse_than_its_paired_cold_arm_is_rejected() -> None:
    drv = _club_sub("canonical_driver", 0.0240, 0.0100, 0.01)
    irn = _club_sub("canonical_7iron", 0.0236, 0.0426, 0.02)
    ledger = evaluate_lbfgs60_comparison_ledger((drv, irn))
    assert ledger.batch_r05_promoted is False
    assert "warm_rmse_regression_vs_cold_arm" in ledger.rows[0].rejection_reasons


@pytest.mark.parametrize("cold_rmse_m", [40.8, 0.0300, 0.0500])
def test_tv10_cold_arm_must_reproduce_the_pinned_lbfgs60_baseline(
    cold_rmse_m: float,
) -> None:
    drv = _club_sub("canonical_driver", 0.0218, cold_rmse_m, 0.01)
    irn = _club_sub("canonical_7iron", 0.0236, 0.0426, 0.02)
    ledger = evaluate_lbfgs60_comparison_ledger((drv, irn))
    assert ledger.batch_r05_promoted is False
    assert "cold_arm_off_pinned_baseline" in ledger.rows[0].rejection_reasons


def _pair() -> tuple[ClubBenchmarkSubmissionV1, ClubBenchmarkSubmissionV1]:
    return (
        _club_sub("canonical_driver", 0.0218, 0.0408, 0.01),
        _club_sub("canonical_7iron", 0.0236, 0.0426, 0.02),
    )


@pytest.mark.parametrize(
    "bad",
    [
        "ab",
        [{}, {}],
        None,
        (s for s in range(2)),
        [{}, {}, {}],
    ],
)
def test_tv11_malformed_top_level_input_raises_contract_error(bad: object) -> None:
    with pytest.raises(BenchmarkLedgerContractError):
        evaluate_lbfgs60_comparison_ledger(cast(Any, bad))


def test_tv12_non_str_club_id_raises_contract_error() -> None:
    drv, irn = _pair()
    with pytest.raises(BenchmarkLedgerContractError):
        evaluate_lbfgs60_comparison_ledger((replace(drv, club_id=cast(Any, [1])), irn))


@pytest.mark.parametrize("bad", ["x", None, object()])
def test_tv13_digest_verifier_rejects_non_ledger_with_contract_error(
    bad: object,
) -> None:
    with pytest.raises(BenchmarkLedgerContractError):
        verify_benchmark_ledger_digest(cast(Any, bad))


@pytest.mark.parametrize("field", ["warm_native_rmse_m", "cold_native_rmse_m"])
def test_tv14_out_of_float_range_integer_raises_contract_error(field: str) -> None:
    drv, irn = _pair()
    huge: dict[str, Any] = {field: 10**400}
    with pytest.raises(BenchmarkLedgerContractError):
        evaluate_lbfgs60_comparison_ledger((replace(drv, **huge), irn))
