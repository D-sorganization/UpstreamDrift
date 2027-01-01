"""Failing-first offline suite for UpstreamDrift#12583 small-export operator gate."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest

import src.shared.python.loop_nullspace.nsx55_small_export_operator_gate as gate
from src.shared.python.loop_nullspace.nsx55_small_export_operator_gate import (
    EMPTY_SHA256,
    Nsx55DeferredContractError,
    Nsx55OperatorBundleV1,
    Nsx55OperatorContractError,
    Nsx55OperatorGateReceiptV1,
    Nsx55ProvenanceQuarantineError,
    Nsx55ProvenanceV1,
    Nsx55SingularOperatorError,
    Nsx55ToleranceCeilingsV1,
    Nsx55ToleranceWideningError,
    evaluate_nsx55_operator_gate,
    verify_operator_gate_digest,
)

pytestmark = pytest.mark.unit
VALID_SHA_A, VALID_SHA_B = "a" * 64, "b" * 64


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _valid_prov() -> Nsx55ProvenanceV1:
    return Nsx55ProvenanceV1(
        "R2025b",
        "simscape_r2025b_batch_exporter",
        "models/simscape/four_bar_closed_loop.slx",
        VALID_SHA_A,
        VALID_SHA_B,
    )


def _valid_bundle() -> Nsx55OperatorBundleV1:
    f64 = np.float64
    return Nsx55OperatorBundleV1(
        mass_matrix=np.array([[2.0, 0.0], [0.0, 2.0]], dtype=f64),
        bias_h=np.array([-2.0, 0.0], dtype=f64),
        jacobian_c=np.array([[1.0, -1.0]], dtype=f64),
        jdot_c_v=np.array([0.4], dtype=f64),
        actuation_b=np.eye(2, dtype=f64),
        tau=np.array([4.0, 0.0], dtype=f64),
        a_exported=np.array([1.3, 1.7], dtype=f64),
        u_null_probe=np.array([3.0, -1.0], dtype=f64),
    )


def _eval_a(
    ops: Nsx55OperatorBundleV1, prov: Nsx55ProvenanceV1 | None = None, **kw: object
) -> Nsx55OperatorGateReceiptV1:
    return evaluate_nsx55_operator_gate(
        track="SNAPSHOT_EXPORTED_R2025B",
        provenance=prov or _valid_prov(),
        operators=ops,
        **kw,  # type: ignore[arg-type]
    )


def test_ac1_ac3_track_a_exported_r2025b_operators_pass_closure() -> None:
    bundle = _valid_bundle()
    m_orig = bundle.mass_matrix.copy()
    r = _eval_a(bundle)
    _check(r.conformance_passed is True, "Expected Track A conformance pass")
    _check(r.epic_12583_evidence_satisfied is True, "Track A must satisfy evidence")
    ztcf, zvcf = r.a_ztcf, r.a_zvcf
    proj, leak = r.projector_orthogonality_inf, r.nullspace_task_leak_l2
    affine, kin = r.zvcf_affine_closure_inf, r.kinematic_constraint_inf
    if ztcf is None or zvcf is None:
        raise AssertionError("Track A must report ZTCF and ZVCF accelerations")
    if proj is None or leak is None or affine is None or kin is None:
        raise AssertionError("Track A must report every residual")
    _check(np.allclose(ztcf, (0.3, 0.7), atol=1e-12), f"Bad ZTCF: {ztcf}")
    _check(np.allclose(zvcf, (1.0, 1.0), atol=1e-12), f"Bad ZVCF: {zvcf}")
    _check(proj <= 1e-12, "Projector residual breach")
    _check(leak <= 1e-10, "Nullspace leak breach")
    _check(affine <= 1e-10, "Affine closure breach")
    _check(kin <= 1e-10, "Kinematic closure breach")
    _check(np.array_equal(bundle.mass_matrix, m_orig), "Input buffer mutated")
    _check(verify_operator_gate_digest(r) is True, "Digest verification failed")


@pytest.mark.parametrize(
    "field,val",
    [
        ("adapter_origin", "synthetic_simscape_adapter"),
        ("matlab_release", "R2026a"),
        ("slx_relpath", "/Users/alice/loop.slx"),
        ("slx_relpath", "models/capture.mat"),
        ("slx_sha256", EMPTY_SHA256),
        ("frame_id", "y_up_rh"),
    ],
)
def test_ac1_quarantines_synthetic_wrong_release_and_bad_paths(
    field: str, val: str
) -> None:
    with pytest.raises(Nsx55ProvenanceQuarantineError):
        _eval_a(_valid_bundle(), replace(_valid_prov(), **{field: val}))


def test_ac4_track_b_deferred_validation_dv12583_honesty() -> None:
    kw: dict[str, object] = {
        "track": "DEFERRED_VALIDATION",
        "provenance": replace(_valid_prov(), export_sha256=None),
        "catalog_id": "DV-12583",
        "deferred_reason": "MATLAB_R2025B_UNAVAILABLE",
        "requires_owner_workstation_r2025b": True,
    }
    r = evaluate_nsx55_operator_gate(operators=None, **kw)  # type: ignore[arg-type]
    _check(r.conformance_passed is True, "Valid DV-12583 must pass hygiene")
    _check(
        r.epic_12583_evidence_satisfied is False, "Deferral cannot claim R2025b export"
    )
    _check(r.projector_orthogonality_inf is None, "Deferred residuals must be None")
    with pytest.raises(Nsx55DeferredContractError):
        evaluate_nsx55_operator_gate(operators=_valid_bundle(), **kw)  # type: ignore[arg-type]


def test_ac2_ac5_rejects_bool_nan_non_spd_rank_deficiency_and_widening() -> None:
    b = _valid_bundle()
    for bad_tau in (
        np.array([True, False], dtype=np.bool_),
        np.array([4.0, np.nan], dtype=np.float64),
        np.array([4.0, np.inf], dtype=np.float64),
    ):
        with pytest.raises((Nsx55OperatorContractError, TypeError)):
            _eval_a(replace(b, tau=bad_tau))
    bad_m = np.array([[1.0, 2.0], [2.0, 1.0]], dtype=np.float64)
    with pytest.raises(Nsx55SingularOperatorError):
        _eval_a(replace(b, mass_matrix=bad_m))
    with pytest.raises(Nsx55ToleranceWideningError):
        _eval_a(
            b, ceilings=Nsx55ToleranceCeilingsV1(max_projector_orthogonality_inf=1e-9)
        )
    breach = _eval_a(replace(b, a_exported=np.array([1.3, 1.701], dtype=np.float64)))
    _check(breach.conformance_passed is False, "Residual breach must fail closed")
    _check(
        "ZVCF_AFFINE_CLOSURE_EXCEEDED" in breach.failure_reasons, "Missing breach code"
    )


def test_track_a_receipt_is_bound_to_the_export_it_certifies() -> None:
    """Different slx/export provenance must give a different seal."""
    ops = _valid_bundle()
    first = _eval_a(ops)
    other = _eval_a(
        ops,
        Nsx55ProvenanceV1(
            "R2025b",
            "simscape_r2025b_batch_exporter",
            "other/b.slx",
            "c" * 64,
            "d" * 64,
        ),
    )
    _check(first.receipt_sha256 != other.receipt_sha256, "seal ignores provenance")
    _check(
        first.slx_sha256 == VALID_SHA_A and first.export_sha256 == VALID_SHA_B, "bound"
    )
    _check(first.slx_relpath == _valid_prov().slx_relpath, "slx_relpath bound")
    _check(len(first.operator_sha256 or "") == 64, "operator digest sealed")
    changed = replace(ops, tau=np.array([4.0, 0.5], dtype=np.float64))
    _check(_eval_a(changed).operator_sha256 != first.operator_sha256, "operator digest")
    _check(verify_operator_gate_digest(first), "seal verifies")
    _check(
        not verify_operator_gate_digest(replace(first, slx_sha256="e" * 64)), "tamper"
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"adapter_origin": 7},
        {"slx_relpath": 7},
        {"slx_sha256": 7},
        {"export_sha256": 7},
        {"slx_relpath": "https://evil.example/x.slx"},
        {"slx_relpath": "models/a b.slx"},
        {"slx_relpath": "ftp://host/x.slx"},
    ],
)
def test_provenance_fields_are_typed_and_the_path_is_an_allow_list(
    bad: dict[str, Any],
) -> None:
    prov = replace(_valid_prov(), **bad)
    with pytest.raises(Nsx55ProvenanceQuarantineError):
        _eval_a(_valid_bundle(), prov)


def test_non_dataclass_arguments_raise_the_contract_error() -> None:
    with pytest.raises(Nsx55OperatorContractError):
        _eval_a(_valid_bundle(), ceilings="x")
    with pytest.raises(Nsx55OperatorContractError):
        evaluate_nsx55_operator_gate(
            track="SNAPSHOT_EXPORTED_R2025B",
            provenance=cast(Any, None),
            operators=_valid_bundle(),
        )


def _deferred_kw(**over: object) -> dict[str, Any]:
    kw: dict[str, Any] = {
        "track": "DEFERRED_VALIDATION",
        "provenance": replace(_valid_prov(), export_sha256=None),
        "operators": None,
        "catalog_id": "DV-12583",
        "deferred_reason": "MATLAB_R2025B_UNAVAILABLE",
        "requires_owner_workstation_r2025b": True,
    }
    return {**kw, **over}


def test_unhashable_track_or_deferred_reason_raises_the_contract_error() -> None:
    with pytest.raises(Nsx55OperatorContractError):
        evaluate_nsx55_operator_gate(
            track=cast(Any, [1]), provenance=_valid_prov(), operators=_valid_bundle()
        )
    with pytest.raises(Nsx55DeferredContractError):
        evaluate_nsx55_operator_gate(**_deferred_kw(deferred_reason=[1]))


def test_out_of_float_range_ceiling_raises_the_contract_error() -> None:
    huge = Nsx55ToleranceCeilingsV1(max_projector_orthogonality_inf=cast(Any, 10**400))
    with pytest.raises(Nsx55OperatorContractError):
        _eval_a(_valid_bundle(), ceilings=huge)


def test_ragged_or_wrong_type_operators_raise_the_contract_error() -> None:
    ragged = replace(_valid_bundle(), mass_matrix=cast(Any, [[2.0, 0.0], [0.0]]))
    with pytest.raises(Nsx55OperatorContractError):
        _eval_a(ragged)
    with pytest.raises(Nsx55OperatorContractError):
        _eval_a(cast(Any, object()))


def test_verifier_returns_false_on_malformed_receipts() -> None:
    good = _eval_a(_valid_bundle())
    _check(verify_operator_gate_digest(good) is True, "baseline must verify")
    bad: list[object] = [
        None,
        "x",
        replace(good, receipt_sha256=cast(Any, 7)),
        replace(good, projector_orthogonality_inf=float("nan")),
    ]
    for item in bad:
        _check(verify_operator_gate_digest(cast(Any, item)) is False, repr(item)[:60])


def test_verifier_recomputes_the_verdict_and_rejects_a_resealed_forgery() -> None:
    good = _eval_a(_valid_bundle())
    forged = gate._seal(replace(good, projector_orthogonality_inf=9.0))
    _check(verify_operator_gate_digest(forged) is False, "resealed 9.0 residual passed")
    widened = gate._seal(replace(good, ceilings=(10.0, 1e-10, 1e-10, 1e-10)))
    _check(
        verify_operator_gate_digest(widened) is False, "resealed wide ceiling passed"
    )
    flipped = gate._seal(replace(good, conformance_passed=False))
    _check(
        verify_operator_gate_digest(flipped) is False, "resealed flipped verdict passed"
    )
    deferred = evaluate_nsx55_operator_gate(**_deferred_kw())
    _check(verify_operator_gate_digest(deferred) is True, "deferral must verify")
    claim = gate._seal(replace(deferred, epic_12583_evidence_satisfied=True))
    _check(verify_operator_gate_digest(claim) is False, "deferral claimed evidence")


def test_verifier_rejects_resealed_track_a_receipt_without_provenance() -> None:
    good = _eval_a(_valid_bundle())
    stripped = gate._seal(
        replace(
            good,
            slx_sha256="",
            export_sha256=None,
            operator_sha256=None,
            a_ztcf=None,
            a_zvcf=None,
        )
    )
    _check(verify_operator_gate_digest(stripped) is False, "unbound evidence passed")


def test_verifier_rejects_resealed_negative_metrics_and_bad_bindings() -> None:
    good = _eval_a(_valid_bundle())
    negative = gate._seal(
        replace(
            good,
            projector_orthogonality_inf=-5.0,
            nullspace_task_leak_l2=-5.0,
            zvcf_affine_closure_inf=-5.0,
            kinematic_constraint_inf=-5.0,
        )
    )
    _check(verify_operator_gate_digest(negative) is False, "negative residual passed")
    forgeries: dict[str, Any] = {
        "slx_relpath": "../../etc/x",
        "slx_sha256": "not-hex",
        "export_sha256": "not-hex",
        "operator_sha256": "not-hex",
        "a_ztcf": (1.0,),
        "a_zvcf": (),
    }
    for field, val in forgeries.items():
        resealed = gate._seal(replace(good, **{field: val}))
        _check(verify_operator_gate_digest(resealed) is False, f"forged {field} passed")


def test_verifier_rejects_resealed_track_b_receipt_with_bad_provenance() -> None:
    deferred = evaluate_nsx55_operator_gate(**_deferred_kw())
    forgeries: dict[str, Any] = {"slx_relpath": "/home/x/y.slx", "slx_sha256": ""}
    for field, val in forgeries.items():
        resealed = gate._seal(replace(deferred, **{field: val}))
        _check(verify_operator_gate_digest(resealed) is False, f"forged {field} passed")
