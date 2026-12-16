"""Failing-first tests for #15793 A5: Track B RRA mass & residual reconciliation gate."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.opensim_parity.rra_reconciliation_gate import (
    RraNumericContractError,
    RraPayloadV1,
    RraReconciliationSettings,
    RraSettingsError,
    evaluate_track_b_rra_gate,
)

pytestmark = pytest.mark.unit

MODEL_SHA = "b" * 64


def _make_payload(**overrides: object) -> RraPayloadV1:
    n_nodes = 41
    segments = ("pelvis", "torso", "femur_r", "femur_l")
    pre_masses = np.array([11.8, 26.5, 9.3, 9.3], dtype=np.float64)
    post_masses = np.array([11.9, 26.7, 9.35, 9.25], dtype=np.float64)
    com_shifts = np.full((len(segments), 3), 0.004, dtype=np.float64)
    base: dict[str, object] = {
        "track_id": "track_b_rajagopal_80m",
        "coordinate_frame": "z_up_rh",
        "swing_id": "swing_rra_01",
        "model_sha256": MODEL_SHA,
        "converged": True,
        "segment_names": segments,
        "pre_rra_masses_kg": pre_masses,
        "post_rra_masses_kg": post_masses,
        "com_shift_m": com_shifts,
        "pelvis_residual_force_n": np.full((n_nodes, 3), 3.0, dtype=np.float64),
        "pelvis_residual_moment_nm": np.full((n_nodes, 3), 1.5, dtype=np.float64),
    }
    base.update(overrides)
    return RraPayloadV1(**base)  # type: ignore[arg-type]


def test_rra_gate_passes_within_default_bounds_and_emits_deterministic_receipt() -> (
    None
):
    payload = _make_payload()
    pre_copy = payload.pre_rra_masses_kg.copy()

    r1 = evaluate_track_b_rra_gate(payload)
    r2 = evaluate_track_b_rra_gate(payload)

    assert r1.passed is True
    assert r1.failure_reasons == ()
    assert len(r1.receipt_sha256) == 64
    assert r1.receipt_sha256 == r2.receipt_sha256
    assert r1.n_segments == 4
    assert r1.n_nodes == 41
    assert r1.pelvis_force_rms_n == pytest.approx(
        np.sqrt(3.0) * 3.0, rel=0.0, abs=1e-12
    )
    assert r1.pelvis_moment_rms_nm == pytest.approx(
        np.sqrt(3.0) * 1.5, rel=0.0, abs=1e-12
    )
    assert r1.max_com_shift_m == pytest.approx(np.sqrt(3.0) * 0.004, rel=0.0, abs=1e-12)
    np.testing.assert_array_equal(payload.pre_rra_masses_kg, pre_copy)


def test_rra_gate_flags_mass_adjustment_and_residual_load_breaches() -> None:
    payload = _make_payload(
        post_rra_masses_kg=np.array([13.5, 30.0, 9.3, 9.3], dtype=np.float64),
        com_shift_m=np.full((4, 3), 0.020, dtype=np.float64),
        pelvis_residual_force_n=np.full((41, 3), 10.0, dtype=np.float64),
        pelvis_residual_moment_nm=np.full((41, 3), 6.0, dtype=np.float64),
    )
    receipt = evaluate_track_b_rra_gate(payload)
    assert receipt.passed is False
    joined = " ".join(receipt.failure_reasons)
    assert "max_segment_mass_rel_delta" in joined
    assert "max_total_mass_rel_delta" in joined
    assert "max_total_mass_abs_delta_kg" in joined
    assert "max_com_shift_m" in joined
    assert "pelvis_force_rms_n" in joined
    assert "pelvis_moment_rms_nm" in joined


def test_rra_gate_respects_custom_settings_and_non_convergence() -> None:
    strict = RraReconciliationSettings(
        max_segment_mass_rel_delta=0.001,
        max_pelvis_force_rms_n=2.0,
    )
    receipt = evaluate_track_b_rra_gate(_make_payload(), settings=strict)
    assert receipt.passed is False
    joined = " ".join(receipt.failure_reasons)
    assert "max_segment_mass_rel_delta" in joined
    assert "pelvis_force_rms_n" in joined

    unconverged = evaluate_track_b_rra_gate(_make_payload(converged=False))
    assert unconverged.passed is False
    assert any("not_converged" in r for r in unconverged.failure_reasons)


def test_rra_gate_rejects_invalid_numeric_inputs_and_settings() -> None:
    with pytest.raises(RraNumericContractError):
        evaluate_track_b_rra_gate(
            _make_payload(pre_rra_masses_kg=np.array([True, False, True, True]))
        )

    bad_nan = np.full((41, 3), 1.0, dtype=np.float64)
    bad_nan[0, 0] = np.nan
    with pytest.raises(RraNumericContractError):
        evaluate_track_b_rra_gate(_make_payload(pelvis_residual_force_n=bad_nan))

    with pytest.raises(RraNumericContractError):
        evaluate_track_b_rra_gate(
            _make_payload(pre_rra_masses_kg=np.array([10.0, 0.0, 9.0, 9.0]))
        )

    with pytest.raises(RraNumericContractError):
        evaluate_track_b_rra_gate(_make_payload(segment_names=("a", "a", "b", "c")))

    with pytest.raises(RraSettingsError):
        RraReconciliationSettings(max_pelvis_force_rms_n=-1.0)

    with pytest.raises(RraSettingsError):
        RraReconciliationSettings(min_nodes=1)
