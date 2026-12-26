"""SHOW-C3 (#14559): ZTCF/ZVCF sensitivity and trust-region envelope contract."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import math
import random

import numpy as np
import pytest

from src.shared.python.contracts import ContractViolationError
from src.shared.python.optimization.ztcf_zvcf_perturbation_envelope import (
    DeliveryStateDegMps,
    DeliveryTargetDeg,
    PerturbationEnvelopeConfig,
    PerturbationEnvelopeHygieneError,
    PerturbationEnvelopeInput,
    TrustRegionViolationError,
    ZvcfDecompositionContractError,
    evaluate_perturbation_envelope,
    verify_envelope_receipt_sha256,
)

pytestmark = pytest.mark.unit

A_ZTCF = np.array([2.0, -1.5, 0.5], dtype=np.float64)
A_ZVCF = np.array([1.0, 2.5, -0.5], dtype=np.float64)
HB = np.array([[0.2, 0.0], [0.0, 0.25], [0.1, -0.1]], dtype=np.float64)
CFG = PerturbationEnvelopeConfig(min_radius_nm=1.0, max_radius_nm=20.0)


def _valid_input(**over: object) -> PerturbationEnvelopeInput:
    """Build a valid envelope input, overriding any field by keyword."""
    fields: dict[str, object] = {
        "a_ztcf_rad_s2": A_ZTCF,
        "a_zvcf_base_rad_s2": A_ZVCF,
        "a_full_base_rad_s2": A_ZTCF + A_ZVCF,
        "control_operator_hb": HB,
        "delta_tau_nm": np.array([3.0, 4.0], dtype=np.float64),
        "matched_delivery": DeliveryStateDegMps(2.0, 1.0, -3.0, 45.0),
        "candidate_delivery": DeliveryStateDegMps(0.3, -0.8, -2.4, 44.8),
        "target_delivery": DeliveryTargetDeg(0.0, 0.0, -2.0),
        "trust_radius_nm": 6.0,
        "actual_reduction": 0.85,
        "predicted_reduction": 1.0,
        "seed": 14559,
    }
    fields.update(over)
    return PerturbationEnvelopeInput(**fields)  # type: ignore[arg-type]


def test_ac01_ztcf_zvcf_affine_closure_and_sensitivity() -> None:
    """The zvcf/2 baseline plus drift closes on a_full and scales with HB."""
    cfg = PerturbationEnvelopeConfig(n_probes=8)
    report = evaluate_perturbation_envelope(_valid_input(), cfg)
    assert report.affine_closure_err <= 1e-12
    expect = np.array([0.6, 1.0, -0.1], dtype=np.float64)
    assert np.allclose(report.delta_a_zvcf_rad_s2, expect, atol=1e-14, rtol=0.0)
    assert math.isclose(report.delta_tau_l2_nm, 5.0, abs_tol=1e-14)
    denom = np.linalg.norm([2.0, -1.5, 0.5]) + np.linalg.norm([1.0, 2.5, -0.5]) + 1e-12
    assert math.isclose(
        report.control_sensitivity_ratio, math.sqrt(1.37) / denom, rel_tol=1e-12
    )

    zero = evaluate_perturbation_envelope(_valid_input(delta_tau_nm=np.zeros(2)))
    assert float(np.max(np.abs(zero.delta_a_zvcf_rad_s2))) <= 1e-12
    assert zero.control_sensitivity_ratio == 0.0


def test_ac02_trust_region_acceptance_and_delivery_gate() -> None:
    """Rho classifies the step, the radius adapts, and delivery is gated."""
    # rho 0.85 with step_l2 5.0 < 0.90 * radius 6.0: interior, so ACCEPT_KEEP
    # (SHOW-C3 step-gate semantics); boundary expansion is covered separately.
    acc = evaluate_perturbation_envelope(_valid_input(actual_reduction=0.85), CFG)
    assert acc.step_decision == "ACCEPT_KEEP"
    assert acc.step_accepted is True
    assert acc.delivery_targets_met is True
    assert math.isclose(acc.rho, 0.85, abs_tol=1e-15)
    assert math.isclose(acc.next_trust_radius_nm, 6.0, abs_tol=1e-15)

    rej = evaluate_perturbation_envelope(_valid_input(actual_reduction=0.05), CFG)
    assert rej.step_decision == "REJECT_SHRINK"
    assert rej.step_accepted is False
    assert math.isclose(rej.next_trust_radius_nm, 1.5, abs_tol=1e-15)

    with pytest.raises(TrustRegionViolationError):
        evaluate_perturbation_envelope(_valid_input(trust_radius_nm=4.0), CFG)


def test_ac03_fixed_seed_probe_determinism_and_rng_isolation() -> None:
    """Probes are reproducible per seed and never touch global RNG state."""
    py_before = random.getstate()
    np_before = np.random.get_state()
    r1 = evaluate_perturbation_envelope(_valid_input(seed=14559))
    r2 = evaluate_perturbation_envelope(_valid_input(seed=14559))
    r3 = evaluate_perturbation_envelope(_valid_input(seed=14560))

    assert random.getstate() == py_before
    np_after = np.random.get_state()
    assert isinstance(np_before, tuple) and isinstance(np_after, tuple)
    assert np.array_equal(np_after[1], np_before[1])
    assert r1.probe_max_zvcf_norm == r2.probe_max_zvcf_norm
    assert r1.receipt_sha256 == r2.receipt_sha256
    assert len(r1.receipt_sha256) == 64
    assert r1.receipt_sha256 != r3.receipt_sha256


def test_ac04_fail_closed_zvcf_v1_alias_and_closure_breach() -> None:
    """Superseded zvcf/1 tags and affine-closure breaches are rejected."""
    with pytest.raises(ZvcfDecompositionContractError):
        evaluate_perturbation_envelope(_valid_input(zvcf_id="zvcf/1"))
    with pytest.raises(ZvcfDecompositionContractError):
        evaluate_perturbation_envelope(_valid_input(a_full_base_rad_s2=A_ZTCF + 1e-2))


@pytest.mark.parametrize(
    "over",
    [
        {"seed": True},
        {"trust_radius_nm": True},
        {"delta_tau_nm": np.array([True, False], dtype=np.bool_)},
        {"a_full_base_rad_s2": np.array([np.nan, 1.0, 0.0], dtype=np.float64)},
        {"actual_reduction": float("inf")},
        {"frame_id": "y_up_rh"},
        {"units": "imperial"},
    ],
)
def test_ac05_pre_coercion_hygiene_and_unit_frame_lock(over: dict) -> None:
    """Bool, NaN/Inf, wrong-type and wrong-frame inputs fail closed."""
    with pytest.raises(
        (PerturbationEnvelopeHygieneError, ContractViolationError, ValueError)
    ):
        evaluate_perturbation_envelope(_valid_input(**over))


def test_ac06_immutability_zero_canon_and_tamper_evident_sha256() -> None:
    """Outputs are frozen, -0.0 canonicalises, and the receipt is tamper-evident."""
    inp = _valid_input(delta_tau_nm=np.array([-0.0, 0.0], dtype=np.float64))
    assert isinstance(inp.delta_tau_nm, np.ndarray)
    raw = inp.delta_tau_nm.tobytes()
    rep_neg = evaluate_perturbation_envelope(inp)
    rep_pos = evaluate_perturbation_envelope(_valid_input(delta_tau_nm=np.zeros(2)))
    assert inp.delta_tau_nm.tobytes() == raw
    assert rep_neg.delta_a_zvcf_rad_s2.flags.writeable is False
    assert rep_neg.receipt_sha256 == rep_pos.receipt_sha256
    assert verify_envelope_receipt_sha256(rep_neg) is True
    with pytest.raises(FrozenInstanceError):
        rep_neg.step_accepted = False  # type: ignore[misc]
    assert (
        verify_envelope_receipt_sha256(replace(rep_neg, rho=rep_neg.rho + 1e-6))
        is False
    )


def test_ac06b_verifier_recomputes_the_verdict() -> None:
    """A carried-over digest cannot launder a forged record; bad hex fails."""
    report = evaluate_perturbation_envelope(_valid_input())
    forged = replace(report, step_decision="ACCEPT_KEEP", step_accepted=False)
    assert forged.receipt_sha256 == report.receipt_sha256
    assert verify_envelope_receipt_sha256(forged) is False
    assert (
        verify_envelope_receipt_sha256(replace(report, receipt_sha256="0" * 64))
        is False
    )
    assert (
        verify_envelope_receipt_sha256(replace(report, receipt_sha256="nope")) is False
    )


def test_defaults_align_with_show_c3_step_gate() -> None:
    """Defaults must match show_c3_trust_region_step.TrustRegionConfig (#17458)."""
    cfg = PerturbationEnvelopeConfig()
    assert cfg.eta_accept == 0.25
    assert cfg.eta_expand == 0.75
    assert cfg.shrink_factor == 0.25
    assert cfg.expand_factor == 2.0
    assert cfg.min_radius_nm == 1e-4
    assert cfg.max_radius_nm == 50.0
    assert cfg.boundary_ratio == 0.90


def test_rho_020_rejected_and_rho_085_interior_not_expanded() -> None:
    """Gate semantics: rho>=0.25 accepts; expand needs rho>0.75 at boundary."""
    rej = evaluate_perturbation_envelope(_valid_input(actual_reduction=0.20), CFG)
    assert rej.step_decision == "REJECT_SHRINK"
    assert rej.next_trust_radius_nm == pytest.approx(1.5)  # 0.25 * 6

    interior = evaluate_perturbation_envelope(
        _valid_input(actual_reduction=0.85), CFG
    )  # step_l2 5.0 < 0.90 * 6.0
    assert interior.step_decision == "ACCEPT_KEEP"
    assert interior.next_trust_radius_nm == pytest.approx(6.0)

    boundary = evaluate_perturbation_envelope(
        _valid_input(actual_reduction=0.85, trust_radius_nm=5.0), CFG
    )  # step_l2 5.0 >= 0.90 * 5.0
    assert boundary.step_decision == "ACCEPT_EXPAND"
    assert boundary.next_trust_radius_nm == pytest.approx(10.0)


@pytest.mark.parametrize(
    "over",
    [
        {"face_atol_deg": 90.0},
        {"path_atol_deg": 90.0},
        {"aoa_atol_deg": 90.0},
        {"speed_atol_mps": 90.0},
        {"face_atol_deg": 0.0},
        {"face_atol_deg": -1.0},
        {"face_atol_deg": float("nan")},
        {"face_atol_deg": float("inf")},
        {"face_atol_deg": True},
        {"eta_accept": True},
        {"eta_accept": float("nan")},
        {"eta_accept": 0.0},
        {"eta_expand": 1.0},
        {"n_probes": True},
        {"n_probes": 0},
        {"min_radius_nm": -1.0},
    ],
)
def test_config_tolerances_cannot_be_widened_past_canonical_ceilings(
    over: dict,
) -> None:
    """face/path/aoa/speed tolerances are capped at the #14559 ceilings."""
    base = PerturbationEnvelopeConfig(min_radius_nm=1.0, max_radius_nm=20.0)
    cfg = replace(base, **over)
    with pytest.raises(PerturbationEnvelopeHygieneError):
        evaluate_perturbation_envelope(_valid_input(), cfg)


def test_receipt_covers_inputs() -> None:
    """Changing a receipt-relevant input changes fingerprint and receipt."""
    base = evaluate_perturbation_envelope(_valid_input(), CFG)
    other = evaluate_perturbation_envelope(
        _valid_input(candidate_delivery=DeliveryStateDegMps(0.4, -0.8, -2.4, 44.8)),
        CFG,
    )
    assert other.input_fingerprint_sha256 != base.input_fingerprint_sha256
    assert other.receipt_sha256 != base.receipt_sha256
    forged = replace(base, input_fingerprint_sha256="0" * 64)
    assert verify_envelope_receipt_sha256(forged) is False
    # Same inputs recompute the identical fingerprint (deterministic).
    again = evaluate_perturbation_envelope(_valid_input(), CFG)
    assert again.input_fingerprint_sha256 == base.input_fingerprint_sha256
    assert again.receipt_sha256 == base.receipt_sha256


@pytest.mark.parametrize("cfg", [PerturbationEnvelopeConfig(), CFG])
@pytest.mark.parametrize("bound", ["below_min", "above_max"])
def test_trust_radius_outside_configured_bounds_is_refused(
    cfg: PerturbationEnvelopeConfig, bound: str
) -> None:
    """Reject out-of-range radii even when the torque step fits the ball."""
    radius = cfg.min_radius_nm / 2 if bound == "below_min" else 1000.0
    inp = _valid_input(trust_radius_nm=radius, delta_tau_nm=np.zeros(2))
    with pytest.raises(PerturbationEnvelopeHygieneError, match="trust_radius_nm"):
        evaluate_perturbation_envelope(inp, cfg)


@pytest.mark.parametrize("cfg", [PerturbationEnvelopeConfig(), CFG])
@pytest.mark.parametrize("bound", ["min_radius_nm", "max_radius_nm"])
def test_trust_radius_at_configured_bounds_is_accepted(
    cfg: PerturbationEnvelopeConfig, bound: str
) -> None:
    """Both endpoints of the configured radius interval remain admissible."""
    radius = getattr(cfg, bound)
    report = evaluate_perturbation_envelope(
        _valid_input(trust_radius_nm=radius, delta_tau_nm=np.zeros(2)), cfg
    )
    assert report.step_accepted is True
    assert report.next_trust_radius_nm == pytest.approx(radius)


@pytest.mark.parametrize("actual_reduction, accepted", [(0.85, True), (0.05, False)])
@pytest.mark.parametrize("face_deg, delivery_met", [(0.3, True), (0.6, False)])
def test_step_acceptance_and_delivery_are_independent_gates(
    actual_reduction: float, accepted: bool, face_deg: float, delivery_met: bool
) -> None:
    """Rho acceptance and delivery compliance must both pass before use."""
    report = evaluate_perturbation_envelope(
        _valid_input(
            actual_reduction=actual_reduction,
            candidate_delivery=DeliveryStateDegMps(face_deg, -0.8, -2.4, 44.8),
        ),
        CFG,
    )
    assert report.step_accepted is accepted
    assert report.delivery_targets_met is delivery_met
    assert report.step_accepted == (report.step_decision != "REJECT_SHRINK")
