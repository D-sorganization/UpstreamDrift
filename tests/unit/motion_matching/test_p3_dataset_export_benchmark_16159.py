"""Failing-first offline TDD & DbC tests for UpstreamDrift#16159 Phase P3."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from src.shared.python.motion_matching.surrogate.p3_dataset_export_benchmark_16159 import (
    ActuationSeparationError,
    BenchmarkAccuracyMismatchError,
    ExportRowV1,
    P3ExportContractError,
    ReplayProvenanceError,
    SyntheticLeakageError,
    WarmStartBenchmarkTrialV1,
    _bundle_payload,
    _canonical_json_sha256,
    _verdict_payload,
    build_p3_export_bundle,
    evaluate_warmstart_benchmark,
    verify_benchmark_verdict_digest,
    verify_bundle_manifest_digest,
)

pytestmark = pytest.mark.unit

MODEL_H = "a" * 64
RECEIPT_H = "b" * 64
COMMIT = "1a2b3c4d5e6f"


def _row(
    row_id: str,
    *,
    actuation_mode: str = "torque_only",
    evidence_level: str = "open_loop_replay",
    is_accepted: bool = True,
    reject_reason: str | None = None,
    replay_receipt_sha256: str | None = RECEIPT_H,
    delivery_error_norm: float = 0.015,
) -> ExportRowV1:
    return ExportRowV1(
        row_id=row_id,
        anchor_id="anchor_14917_driver",
        anchor_commit=COMMIT,
        model_hash=MODEL_H,
        basis_id="phase_poly_deg3_v1",
        actuation_mode=actuation_mode,
        evidence_level=evidence_level,
        is_accepted=is_accepted,
        reject_reason=reject_reason,
        replay_receipt_sha256=replay_receipt_sha256,
        delivery_error_norm=delivery_error_norm,
    )


def test_ac01_ac06_export_retains_rejected_rows_and_seals_rfc8259_manifest() -> None:
    r_acc = _row("row_02", delivery_error_norm=-0.0)
    r_rej = _row(
        "row_01",
        is_accepted=False,
        reject_reason="TORQUE_BOUND_EXCEEDED",
        replay_receipt_sha256=None,
        delivery_error_norm=0.25,
    )
    b1 = build_p3_export_bundle([r_acc, r_rej], consumer_targets=("#14475", "#13777"))
    b2 = build_p3_export_bundle([r_rej, r_acc], consumer_targets=("#13777", "#14475"))
    assert b1.schema_version == "swing-perturbation-dataset-v1"
    assert b1.consumer_targets == ("#13777", "#14475")
    assert (b1.total_rows, b1.accepted_rows, b1.rejected_rows) == (2, 1, 1)
    assert b1.replay_eligible_row_ids == ("row_02",)
    assert b1.retained_rejected_row_ids == ("row_01",)
    assert b1.manifest_sha256 == b2.manifest_sha256
    assert verify_bundle_manifest_digest(b1) is True
    with pytest.raises(dataclasses.FrozenInstanceError):
        b1.total_rows = 99  # type: ignore[misc]


def test_ac02_rejects_activation_mode_and_empty_sha256() -> None:
    with pytest.raises(ActuationSeparationError):
        _row("row_act", actuation_mode="muscle_activation")
    with pytest.raises(P3ExportContractError):
        ExportRowV1(
            row_id="row_bad_hash",
            anchor_id="anchor_14917_driver",
            anchor_commit=COMMIT,
            model_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            basis_id="phase_poly_deg3_v1",
            actuation_mode="torque_only",
            evidence_level="open_loop_replay",
            is_accepted=True,
            reject_reason=None,
            replay_receipt_sha256=RECEIPT_H,
            delivery_error_norm=0.01,
        )


def test_ac03_fails_closed_on_synthetic_leakage_or_missing_replay_provenance() -> None:
    r_syn = _row("row_syn", evidence_level="synthetic", replay_receipt_sha256=None)
    r_ok = _row("row_ok", evidence_level="physical_qualified")
    bundle = build_p3_export_bundle([r_syn, r_ok])
    trial_syn = WarmStartBenchmarkTrialV1(
        "t_syn", 0.05, 40, 0.02, 20, 0.02, ("row_syn",)
    )
    with pytest.raises(SyntheticLeakageError):
        evaluate_warmstart_benchmark(bundle, [trial_syn])
    with pytest.raises(ReplayProvenanceError):
        _row(
            "row_no_rcpt", evidence_level="open_loop_replay", replay_receipt_sha256=None
        )


def test_ac04_benchmark_speedup_gate_and_matched_accuracy() -> None:
    bundle = build_p3_export_bundle([_row("row_1"), _row("row_2")])
    t_fast = WarmStartBenchmarkTrialV1(
        "t1", 0.05, 50, 0.02, 25, 0.019, ("row_1", "row_2")
    )
    verdict = evaluate_warmstart_benchmark(bundle, [t_fast])
    assert verdict.speedup_ratio == pytest.approx(2.0, rel=1e-12)
    assert verdict.speedup_gate_passed is True
    assert verify_benchmark_verdict_digest(verdict) is True

    t_slow = WarmStartBenchmarkTrialV1("t2", 0.05, 20, 0.02, 25, 0.02, ("row_1",))
    slow_v = evaluate_warmstart_benchmark(bundle, [t_slow])
    assert slow_v.speedup_ratio == pytest.approx(0.8, rel=1e-12)
    assert slow_v.speedup_gate_passed is False

    t_inacc = WarmStartBenchmarkTrialV1("t3", 0.05, 40, 0.02, 10, 0.06, ("row_1",))
    with pytest.raises(BenchmarkAccuracyMismatchError):
        evaluate_warmstart_benchmark(bundle, [t_inacc])
    with pytest.raises(P3ExportContractError):
        evaluate_warmstart_benchmark(bundle, [t_fast], min_speedup=0.9)


def test_ac05_pre_coercion_bool_nan_inf_and_python_o_safety() -> None:
    with pytest.raises(TypeError):
        _row("r_bool", delivery_error_norm=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        WarmStartBenchmarkTrialV1("t_b", 0.05, np.bool_(True), 0.01, 10, 0.01, ("r",))  # type: ignore[arg-type]
    with pytest.raises(P3ExportContractError):
        _row("r_nan", delivery_error_norm=float("nan"))
    with pytest.raises(P3ExportContractError):
        WarmStartBenchmarkTrialV1("t_inf", float("inf"), 10, 0.01, 5, 0.01, ("r",))


def test_forged_bundle_with_recomputed_digest_fails_verification() -> None:
    bundle = build_p3_export_bundle([_row("row_1")])
    forged = dataclasses.replace(bundle, total_rows=99, accepted_rows=99)
    forged = dataclasses.replace(
        forged, manifest_sha256=_canonical_json_sha256(_bundle_payload(forged))
    )
    assert verify_bundle_manifest_digest(forged) is False
    trial = WarmStartBenchmarkTrialV1("t1", 0.05, 50, 0.02, 25, 0.019, ("row_1",))
    with pytest.raises(P3ExportContractError):
        evaluate_warmstart_benchmark(forged, [trial])


def test_forged_verdict_with_recomputed_digest_fails_verification() -> None:
    bundle = build_p3_export_bundle([_row("row_1")])
    trial = WarmStartBenchmarkTrialV1("t1", 0.05, 20, 0.02, 25, 0.019, ("row_1",))
    verdict = evaluate_warmstart_benchmark(bundle, [trial])
    assert verdict.speedup_gate_passed is False
    forged = dataclasses.replace(verdict, speedup_ratio=999.0, speedup_gate_passed=True)
    forged = dataclasses.replace(
        forged, verdict_sha256=_canonical_json_sha256(_verdict_payload(forged))
    )
    assert verify_benchmark_verdict_digest(forged) is False
    tampered = dataclasses.replace(verdict, speedup_ratio=999.0)
    assert verify_benchmark_verdict_digest(tampered) is False


def test_validation_edge_cases_bool_nan_inf_wrong_type_out_of_range() -> None:
    bundle = build_p3_export_bundle([_row("row_1")])
    trial = WarmStartBenchmarkTrialV1("t1", 0.05, 50, 0.02, 25, 0.019, ("row_1",))
    for bad_speedup in (True, float("nan"), float("inf"), "2.0", 0.0, -1.0, 0.5):
        with pytest.raises((TypeError, P3ExportContractError)):
            evaluate_warmstart_benchmark(bundle, [trial], min_speedup=bad_speedup)  # type: ignore[arg-type]
    for bad_tol in (True, float("nan"), float("inf"), 0.0, -0.1, "0.05"):
        with pytest.raises((TypeError, P3ExportContractError)):
            WarmStartBenchmarkTrialV1("tx", bad_tol, 10, 0.01, 5, 0.01, ("row_1",))  # type: ignore[arg-type]
    for bad_calls in (True, 0, -1, 1.5, "10", float("nan")):
        with pytest.raises((TypeError, P3ExportContractError)):
            WarmStartBenchmarkTrialV1("tx", 0.05, bad_calls, 0.01, 5, 0.01, ("row_1",))  # type: ignore[arg-type]
    with pytest.raises(P3ExportContractError):
        _row("r_neg", delivery_error_norm=-0.1)
    with pytest.raises(TypeError):
        build_p3_export_bundle([_row("row_1")], consumer_targets="#13777")  # type: ignore[arg-type]
    with pytest.raises(P3ExportContractError):
        build_p3_export_bundle([_row("row_1")], consumer_targets=("#99999",))
    with pytest.raises((TypeError, P3ExportContractError)):
        evaluate_warmstart_benchmark(bundle, [])  # type: ignore[arg-type]
    with pytest.raises(P3ExportContractError):
        evaluate_warmstart_benchmark(bundle, [trial, trial])
    with pytest.raises(P3ExportContractError):
        WarmStartBenchmarkTrialV1(
            "t_dup", 0.05, 50, 0.02, 25, 0.019, ("row_1", "row_1")
        )
