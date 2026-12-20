"""Failing-first tests for #15793 A5: Track B RRA mass & residual reconciliation gate.

Every contract check here must also hold under ``python -O``.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.opensim_parity import gate_common, moco_tracking_gate
from src.shared.python.opensim_parity import rra_reconciliation_gate as rra
from src.shared.python.opensim_parity.rra_reconciliation_gate import (
    RraGateError,
    RraGateReceiptV1,
    RraNumericContractError,
    RraPayloadV1,
    RraReconciliationSettings,
    RraSettingsError,
    evaluate_track_b_rra_gate,
    verify_rra_receipt,
)

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[3]
MODEL_SHA = "b" * 64
N_NODES = 41
DEFAULTS = RraReconciliationSettings()


def _base_fields() -> dict[str, Any]:
    segments = ("pelvis", "torso", "femur_r", "femur_l")
    return {
        "track_id": DEFAULTS.track_id,
        "coordinate_frame": DEFAULTS.coordinate_frame,
        "swing_id": "swing_rra_01",
        "model_sha256": MODEL_SHA,
        "converged": True,
        "segment_names": segments,
        "pre_rra_masses_kg": np.array([11.8, 26.5, 9.3, 9.3], dtype=np.float64),
        "post_rra_masses_kg": np.array([11.9, 26.7, 9.35, 9.25], dtype=np.float64),
        "com_shift_m": np.full((len(segments), 3), 0.004, dtype=np.float64),
        "pelvis_residual_force_n": np.full((N_NODES, 3), 3.0, dtype=np.float64),
        "pelvis_residual_moment_nm": np.full((N_NODES, 3), 1.5, dtype=np.float64),
    }


def _make_payload(**overrides: Any) -> RraPayloadV1:
    fields = _base_fields()
    fields.update(overrides)
    return RraPayloadV1(**fields)


# ---------------------------------------------------------------------------
# Pass path, determinism and receipt identity (defect 1)
# ---------------------------------------------------------------------------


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
    assert r1.n_nodes == N_NODES
    assert r1.pelvis_force_rms_n == pytest.approx(np.sqrt(3.0) * 3.0, abs=1e-12)
    assert r1.pelvis_moment_rms_nm == pytest.approx(np.sqrt(3.0) * 1.5, abs=1e-12)
    assert r1.max_com_shift_m == pytest.approx(np.sqrt(3.0) * 0.004, abs=1e-12)
    np.testing.assert_array_equal(payload.pre_rra_masses_kg, pre_copy)


def test_receipt_identifies_the_model_track_frame_convergence_and_segments() -> None:
    receipt = evaluate_track_b_rra_gate(_make_payload())
    assert receipt.model_sha256 == MODEL_SHA
    assert receipt.track_id == DEFAULTS.track_id
    assert receipt.coordinate_frame == DEFAULTS.coordinate_frame
    assert receipt.converged is True
    assert receipt.segment_names == ("pelvis", "torso", "femur_r", "femur_l")
    assert receipt.bounds_status == DEFAULTS.bounds_status


@pytest.mark.parametrize(
    "override",
    [
        {"model_sha256": "c" * 64},
        {"segment_names": ("pelvis", "torso", "femur_l", "femur_r")},
        {"swing_id": "swing_rra_02"},
    ],
)
def test_distinct_models_or_runs_give_distinct_receipts(
    override: dict[str, Any],
) -> None:
    base = evaluate_track_b_rra_gate(_make_payload())
    other = evaluate_track_b_rra_gate(_make_payload(**override))
    assert other.passed is base.passed
    assert other.receipt_sha256 != base.receipt_sha256


def test_distinct_settings_identity_gives_distinct_receipts() -> None:
    settings = dataclasses.replace(DEFAULTS, track_id="track_b_alt")
    base = evaluate_track_b_rra_gate(_make_payload())
    other = evaluate_track_b_rra_gate(
        _make_payload(track_id="track_b_alt"), settings=settings
    )
    assert other.track_id == "track_b_alt"
    assert other.receipt_sha256 != base.receipt_sha256


# ---------------------------------------------------------------------------
# Provenance of the default bounds (defect 2)
# ---------------------------------------------------------------------------


def test_default_bounds_are_documented_in_the_calculation_reference() -> None:
    doc = ROOT / rra.CALCULATION_REFERENCE
    assert doc.is_file(), doc
    text = doc.read_text(encoding="utf-8")
    assert rra.CALCULATION_REFERENCE in (rra.__doc__ or "")
    for field in dataclasses.fields(RraReconciliationSettings):
        value = getattr(DEFAULTS, field.name)
        assert f"`{field.name}`" in text, field.name
        assert f"`{value}`" in text, (field.name, value)


def test_default_bounds_are_marked_provisional_in_every_receipt() -> None:
    assert DEFAULTS.bounds_status == "provisional"
    assert evaluate_track_b_rra_gate(_make_payload()).bounds_status == "provisional"


# ---------------------------------------------------------------------------
# Failure reasons, including both peak checks (defect 6)
# ---------------------------------------------------------------------------


def _reason_labels(receipt: RraGateReceiptV1) -> set[str]:
    return {r.split(":", 1)[0] for r in receipt.failure_reasons}


def test_rra_gate_flags_mass_adjustment_and_residual_load_breaches() -> None:
    payload = _make_payload(
        post_rra_masses_kg=np.array([13.5, 30.0, 9.3, 9.3], dtype=np.float64),
        com_shift_m=np.full((4, 3), 0.020, dtype=np.float64),
        pelvis_residual_force_n=np.full((N_NODES, 3), 10.0, dtype=np.float64),
        pelvis_residual_moment_nm=np.full((N_NODES, 3), 6.0, dtype=np.float64),
    )
    receipt = evaluate_track_b_rra_gate(payload)
    assert receipt.passed is False
    assert {
        "max_segment_mass_rel_delta",
        "max_total_mass_rel_delta",
        "max_total_mass_abs_delta_kg",
        "max_com_shift_m",
        "pelvis_force_rms_n",
        "pelvis_moment_rms_nm",
    } <= _reason_labels(receipt)


def test_peak_checks_fire_on_a_single_spike_below_the_rms_limit() -> None:
    """One spike node breaches each peak limit while the RMS stays in bounds."""
    force = np.full((N_NODES, 3), 3.0, dtype=np.float64)
    moment = np.full((N_NODES, 3), 1.5, dtype=np.float64)
    spike = 1.2  # spike norm as a multiple of the peak limit
    force[N_NODES // 2] = [DEFAULTS.max_pelvis_force_peak_n * spike, 0.0, 0.0]
    moment[N_NODES // 2] = [0.0, 0.0, DEFAULTS.max_pelvis_moment_peak_nm * spike]
    receipt = evaluate_track_b_rra_gate(
        _make_payload(pelvis_residual_force_n=force, pelvis_residual_moment_nm=moment)
    )
    assert receipt.pelvis_force_rms_n < DEFAULTS.max_pelvis_force_rms_n
    assert receipt.pelvis_moment_rms_nm < DEFAULTS.max_pelvis_moment_rms_nm
    assert _reason_labels(receipt) == {"pelvis_force_peak_n", "pelvis_moment_peak_nm"}


def test_measured_equal_to_limit_passes() -> None:
    measured = evaluate_track_b_rra_gate(_make_payload())
    at_limit = RraReconciliationSettings(
        max_segment_mass_rel_delta=measured.max_segment_mass_rel_delta,
        max_total_mass_rel_delta=measured.total_mass_rel_delta,
        max_total_mass_abs_delta_kg=measured.total_mass_abs_delta_kg,
        max_com_shift_m=measured.max_com_shift_m,
        max_pelvis_force_rms_n=measured.pelvis_force_rms_n,
        max_pelvis_force_peak_n=measured.pelvis_force_peak_n,
        max_pelvis_moment_rms_nm=measured.pelvis_moment_rms_nm,
        max_pelvis_moment_peak_nm=measured.pelvis_moment_peak_nm,
    )
    assert evaluate_track_b_rra_gate(_make_payload(), settings=at_limit).passed


def test_rra_gate_respects_custom_settings_and_non_convergence() -> None:
    strict = RraReconciliationSettings(
        max_segment_mass_rel_delta=0.001, max_pelvis_force_rms_n=2.0
    )
    receipt = evaluate_track_b_rra_gate(_make_payload(), settings=strict)
    assert {"max_segment_mass_rel_delta", "pelvis_force_rms_n"} <= _reason_labels(
        receipt
    )
    unconverged = evaluate_track_b_rra_gate(_make_payload(converged=False))
    assert unconverged.passed is False
    assert unconverged.converged is False
    assert "not_converged" in _reason_labels(unconverged)


# ---------------------------------------------------------------------------
# Numeric rejection (defect 6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field",
    ["pre_rra_masses_kg", "com_shift_m", "pelvis_residual_force_n"],
)
@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(lambda a: np.where(a == a.flat[0], np.inf, a), id="inf"),
        pytest.param(lambda a: np.where(a == a.flat[0], -np.inf, a), id="neg_inf"),
        pytest.param(lambda a: np.where(a == a.flat[0], np.nan, a), id="nan"),
        pytest.param(lambda a: a.astype(np.complex128), id="complex"),
        pytest.param(lambda a: a.astype(object), id="object"),
        pytest.param(lambda a: a > 0, id="bool"),
    ],
)
def test_non_real_or_non_finite_arrays_are_rejected(field: str, bad: Any) -> None:
    with pytest.raises(RraNumericContractError, match=field):
        _make_payload(**{field: bad(_base_fields()[field])})


def test_non_positive_masses_are_rejected() -> None:
    with pytest.raises(RraNumericContractError, match="strictly positive"):
        _make_payload(pre_rra_masses_kg=np.array([10.0, 0.0, 9.0, 9.0]))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("pre_rra_masses_kg", np.ones(3)),
        ("com_shift_m", np.ones((4, 2))),
        ("pelvis_residual_moment_nm", np.ones((N_NODES - 1, 3))),
    ],
)
def test_shape_mismatches_are_rejected(field: str, value: np.ndarray) -> None:
    with pytest.raises(RraNumericContractError):
        _make_payload(**{field: value})


def test_min_nodes_setting_is_enforced() -> None:
    settings = RraReconciliationSettings(min_nodes=N_NODES + 1)
    with pytest.raises(RraNumericContractError, match="min_nodes"):
        evaluate_track_b_rra_gate(_make_payload(), settings=settings)


# ---------------------------------------------------------------------------
# Payload identity contract (defect 4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("payload", [None, "payload", {"track_id": "x"}])
def test_evaluate_rejects_non_payload(payload: object) -> None:
    with pytest.raises(RraNumericContractError, match="RraPayloadV1"):
        evaluate_track_b_rra_gate(payload)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"segment_names": "torso"}, "segment_names"),
        ({"segment_names": ["pelvis", "torso", "femur_r", "femur_l"]}, "tuple"),
        ({"segment_names": ()}, "segment_names"),
        ({"segment_names": ("pelvis", "torso", "femur_r", 7)}, "segment_names"),
        ({"segment_names": ("a", "a", "b", "c")}, "unique"),
        ({"segment_names": (" pelvis", "torso", "femur_r", "femur_l")}, "padded"),
        ({"swing_id": "  swing_rra_01 "}, "padded"),
        ({"swing_id": ""}, "swing_id"),
        ({"model_sha256": "B" * 64}, "model_sha256"),
        ({"model_sha256": "b" * 63}, "model_sha256"),
        ({"model_sha256": None}, "model_sha256"),
        ({"converged": 1}, "converged"),
        ({"converged": np.True_}, "converged"),
        ({"track_id": None}, "track_id"),
    ],
)
def test_payload_contract_is_checked_at_construction(
    override: dict[str, Any], match: str
) -> None:
    with pytest.raises(RraNumericContractError, match=match):
        _make_payload(**override)


@pytest.mark.parametrize(
    ("override", "match"),
    [({"track_id": "track_a"}, "track_id"), ({"coordinate_frame": "y_up"}, "frame")],
)
def test_payload_identity_must_match_settings(
    override: dict[str, Any], match: str
) -> None:
    with pytest.raises(RraNumericContractError, match=match):
        evaluate_track_b_rra_gate(_make_payload(**override))


@pytest.mark.parametrize("settings", ["strict", {}, 3])
def test_settings_must_be_a_settings_instance(settings: object) -> None:
    with pytest.raises(RraSettingsError, match="RraReconciliationSettings"):
        evaluate_track_b_rra_gate(_make_payload(), settings=settings)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Settings contract (defect 3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_total_mass_rel_delta": 50.0},
        {"max_segment_mass_rel_delta": 1.5},
        {"max_pelvis_force_rms_n": 100.0, "max_pelvis_force_peak_n": 1.0},
        {"max_pelvis_moment_rms_nm": 20.0, "max_pelvis_moment_peak_nm": 15.0},
        {"max_pelvis_force_rms_n": -1.0},
        {"max_com_shift_m": float("inf")},
        {"max_com_shift_m": True},
        {"max_com_shift_m": np.True_},
        {"max_com_shift_m": "0.025"},
        {"min_nodes": 1},
        {"min_nodes": 2.0},
        {"min_nodes": True},
        {"min_nodes": np.True_},
        {"track_id": "  "},
        {"track_id": " padded "},
        {"bounds_status": "accepted"},
        {"max_total_mass_abs_delta_kg": 10**400},
    ],
)
def test_unusable_settings_are_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(RraSettingsError):
        RraReconciliationSettings(**overrides)


def test_numpy_scalars_are_accepted_and_normalised() -> None:
    settings = RraReconciliationSettings(
        min_nodes=np.int64(3),  # type: ignore[arg-type]
        max_com_shift_m=np.float32(0.02),  # type: ignore[arg-type]
    )
    assert type(settings.min_nodes) is int
    assert settings.min_nodes == 3
    assert type(settings.max_com_shift_m) is float
    receipt = evaluate_track_b_rra_gate(_make_payload(), settings=settings)
    assert receipt.passed is True


# ---------------------------------------------------------------------------
# Receipt postconditions (defects 6 and 7)
# ---------------------------------------------------------------------------


def _receipt_fields() -> dict[str, Any]:
    receipt = evaluate_track_b_rra_gate(_make_payload())
    return {f.name: getattr(receipt, f.name) for f in dataclasses.fields(receipt)}


@pytest.mark.parametrize(
    "override",
    [
        {"passed": False},
        {"failure_reasons": ("x: 1 > 0",)},
        {"pelvis_force_rms_n": float("nan")},
        {"receipt_sha256": "Z" * 64},
        {"model_sha256": "short"},
    ],
)
def test_receipt_postconditions_raise(override: dict[str, Any]) -> None:
    fields = _receipt_fields()
    fields.update(override)
    with pytest.raises(RraGateError):
        RraGateReceiptV1(**fields)


# ---------------------------------------------------------------------------
# Shared helpers instead of copies of the Moco gate (defect 5)
# ---------------------------------------------------------------------------


def test_both_gates_share_the_opensim_parity_helpers() -> None:
    assert rra.SHA256_RE is gate_common.SHA256_RE
    assert moco_tracking_gate.SHA256 is gate_common.SHA256_RE
    for module in (rra, moco_tracking_gate):
        assert not hasattr(module, "_receipt_hash"), module.__name__


def test_gate_common_receipt_hash_normalises_negative_zero_and_tuples() -> None:
    a = gate_common.receipt_sha256({"x": -0.0, "t": (1, 2), "d": {"y": 0.0}})
    b = gate_common.receipt_sha256({"d": {"y": -0.0}, "t": [1, 2], "x": 0.0})
    assert a == b


def test_gate_common_row_norm_metrics_and_limit_failures() -> None:
    rows = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]])
    assert gate_common.row_norm_rms(rows) == pytest.approx(np.sqrt(12.5))
    assert gate_common.row_norm_peak(rows) == pytest.approx(5.0)
    reasons = gate_common.limit_failures([("a", 2.0, 1.0), ("b", 1.0, 1.0)])
    assert reasons == ("a: 2 > 1.0",)


def test_gate_common_rejects_a_cyclic_payload_with_the_caller_contract_error() -> None:
    cyclic_list: list[Any] = [1.0]
    cyclic_list.append(cyclic_list)
    with pytest.raises(RraNumericContractError, match="acyclic"):
        gate_common.real_f64_copy("metrics", cyclic_list, RraNumericContractError)
    cyclic_dict: dict[str, object] = {}
    cyclic_dict["self"] = cyclic_dict
    with pytest.raises(RraNumericContractError):
        gate_common.real_f64_copy("fields", cyclic_dict, RraNumericContractError)


def test_gate_common_accepts_shared_acyclic_containers() -> None:
    shared = [1.0, 2.0]
    out = gate_common.real_f64_copy(
        "metrics", [shared, shared], RraNumericContractError
    )
    assert out.tolist() == [[1.0, 2.0], [1.0, 2.0]]


def test_gate_common_rejects_payload_nested_beyond_the_depth_cap() -> None:
    deep: Any = 1.0
    for _ in range(40):
        deep = [deep]
    with pytest.raises(RraNumericContractError, match="nested"):
        gate_common.real_f64_copy("metrics", deep, RraNumericContractError)


def test_gate_common_receipt_hash_rejects_a_cyclic_body() -> None:
    body: dict[str, object] = {"swing_id": "swing"}
    body["self"] = body
    with pytest.raises(ValueError, match="acyclic"):
        gate_common.receipt_sha256(body)


# ---------------------------------------------------------------------------
# Review 6381972380: self-consistent, re-verifiable receipts (defect A)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        {"converged": False},
        {"converged": np.True_},
        {"max_com_shift_m": np.float64("nan")},
        {"max_com_shift_m": -5.0},
        {"n_nodes": -1},
        {"passed": 1},
        {"bounds_status": "accepted"},
        {"settings_sha256": "short"},
        {"segment_names": "abc"},
        {"segment_names": ("pelvis", "pelvis", "femur_r", "femur_l")},
        {"segment_names": ["pelvis", "torso", "femur_r", "femur_l"]},
        {"swing_id": ""},
        {"swing_id": 5},
    ],
)
def test_tampered_receipts_are_rejected(override: dict[str, Any]) -> None:
    receipt = evaluate_track_b_rra_gate(_make_payload())
    assert receipt.passed is True
    with pytest.raises(RraGateError):
        dataclasses.replace(receipt, **override)


@pytest.mark.parametrize(
    "bad",
    [
        cast("tuple[str, ...]", ("ok", 5)),
        None,
        5,
        "some: reason",
    ],
)
def test_receipt_rejects_a_non_str_failure_reason(bad: object) -> None:
    receipt = evaluate_track_b_rra_gate(_make_payload(converged=False))
    assert receipt.failure_reasons
    with pytest.raises(RraGateError, match="failure_reasons"):
        dataclasses.replace(receipt, failure_reasons=cast(Any, bad))


def test_receipt_rejects_json_sequences_until_tuples_are_restored() -> None:
    stored = json.loads(
        json.dumps(dataclasses.asdict(evaluate_track_b_rra_gate(_make_payload())))
    )
    # failure_reasons is restored first: the receipt validates it before the
    # identity fields, so leaving it a list would name that field instead.
    with pytest.raises(RraGateError, match="segment_names"):
        RraGateReceiptV1(
            **{**stored, "failure_reasons": tuple(stored["failure_reasons"])}
        )


@pytest.mark.parametrize("converged", [True, False])
def test_a_stored_receipt_round_trips_through_json_and_verifies(
    converged: bool,
) -> None:
    receipt = evaluate_track_b_rra_gate(_make_payload(converged=converged))
    stored = json.loads(json.dumps(dataclasses.asdict(receipt)))
    reloaded = RraGateReceiptV1(
        **{
            **stored,
            "segment_names": tuple(stored["segment_names"]),
            "failure_reasons": tuple(stored["failure_reasons"]),
        }
    )
    verify_rra_receipt(reloaded, settings=DEFAULTS)


def _resealed(receipt: RraGateReceiptV1, **override: Any) -> RraGateReceiptV1:
    tampered = dataclasses.replace(receipt, **override)
    body = {
        k: v for k, v in dataclasses.asdict(tampered).items() if k != "receipt_sha256"
    }
    return dataclasses.replace(
        tampered, receipt_sha256=gate_common.receipt_sha256(body)
    )


def test_verify_rejects_a_resealed_receipt_below_the_settings_min_nodes() -> None:
    receipt = evaluate_track_b_rra_gate(_make_payload())
    settings = dataclasses.replace(DEFAULTS, min_nodes=receipt.n_nodes + 1)
    forged = _resealed(
        receipt,
        settings_sha256=gate_common.receipt_sha256(dataclasses.asdict(settings)),
    )
    with pytest.raises(RraGateError, match="min_nodes"):
        verify_rra_receipt(forged, settings=settings)


def test_receipt_carries_the_settings_digest() -> None:
    receipt = evaluate_track_b_rra_gate(_make_payload())
    expected = gate_common.receipt_sha256(dataclasses.asdict(DEFAULTS))
    assert receipt.settings_sha256 == expected


def test_receipt_digest_is_recomputable_from_the_receipt_alone() -> None:
    receipt = evaluate_track_b_rra_gate(_make_payload())
    body = {
        k: v for k, v in dataclasses.asdict(receipt).items() if k != "receipt_sha256"
    }
    assert gate_common.receipt_sha256(body) == receipt.receipt_sha256


def test_verify_accepts_a_genuine_receipt() -> None:
    for payload in (_make_payload(), _make_payload(converged=False)):
        verify_rra_receipt(evaluate_track_b_rra_gate(payload), settings=DEFAULTS)


def test_verify_rejects_a_receipt_made_with_other_settings() -> None:
    receipt = evaluate_track_b_rra_gate(_make_payload())
    other = dataclasses.replace(DEFAULTS, max_com_shift_m=0.02)
    with pytest.raises(RraGateError, match="settings"):
        verify_rra_receipt(receipt, settings=other)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"max_com_shift_m": 999.0}, "receipt_sha256"),
        ({"swing_id": "other_swing"}, "receipt_sha256"),
        ({"settings_sha256": "c" * 64}, "settings"),
    ],
)
def test_verify_rejects_an_edited_receipt(override: dict[str, Any], match: str) -> None:
    edited = dataclasses.replace(evaluate_track_b_rra_gate(_make_payload()), **override)
    with pytest.raises(RraGateError, match=match):
        verify_rra_receipt(edited, settings=DEFAULTS)


def test_verify_rejects_a_resealed_receipt_whose_verdict_is_wrong() -> None:
    fields = _receipt_fields()
    fields["pelvis_force_rms_n"] = DEFAULTS.max_pelvis_force_rms_n * 2.0
    fields["pelvis_force_peak_n"] = DEFAULTS.max_pelvis_force_rms_n * 2.0
    body = {k: v for k, v in fields.items() if k != "receipt_sha256"}
    fields["receipt_sha256"] = gate_common.receipt_sha256(body)
    forged = RraGateReceiptV1(**fields)
    with pytest.raises(RraGateError, match="verdict"):
        verify_rra_receipt(forged, settings=DEFAULTS)


@pytest.mark.parametrize(("receipt", "settings"), [(None, DEFAULTS), ("r", "strict")])
def test_verify_type_checks_its_arguments(receipt: object, settings: object) -> None:
    if receipt == "r":
        receipt = evaluate_track_b_rra_gate(_make_payload())
    with pytest.raises(RraGateError):
        verify_rra_receipt(receipt, settings=settings)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Review 6381972380: overflowing metrics name their input (defect C)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "make"),
    [
        # A subnormal pre-RRA mass is now rejected at construction by the
        # physiological mass domain (see the audit 3018 section below), so the
        # overflowing-metric checks cover the residual and COM inputs.
        ("pelvis_residual_force_n", lambda base: np.full_like(base, 1.5e308)),
        ("pelvis_residual_moment_nm", lambda base: np.full_like(base, 1.5e308)),
        ("com_shift_m", lambda base: np.full_like(base, 1.5e308)),
    ],
)
def test_overflowing_metrics_raise_a_payload_error_naming_the_input(
    field: str, make: Any
) -> None:
    payload = _make_payload(**{field: make(_base_fields()[field])})
    with pytest.raises(RraNumericContractError, match=field) as info:
        evaluate_track_b_rra_gate(payload)
    assert info.type is RraNumericContractError


# ---------------------------------------------------------------------------
# Audit 16810: bool coercion, receipt invariants, immutability, scaling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        {"pre_rra_masses_kg": [True, 26.5, 9.3, 9.3]},
        {"pre_rra_masses_kg": [np.bool_(True), 26, 9, 9]},
        {
            "com_shift_m": [
                [False, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ]
        },
        {"pre_rra_masses_kg": np.array([2**53, 2**53 + 1, 9, 9], dtype=np.int64)},
        {"pre_rra_masses_kg": None},
    ],
)
def test_mixed_bool_and_imprecise_int_inputs_rejected(override: dict[str, Any]) -> None:
    with pytest.raises(RraNumericContractError):
        _make_payload(**override)


@pytest.mark.parametrize(
    "override",
    [
        {"pelvis_force_rms_n": 9.0, "pelvis_force_peak_n": 1.0},
        {"pelvis_moment_rms_nm": 4.0, "pelvis_moment_peak_nm": 1.0},
        {"total_mass_rel_delta": 0.02, "max_segment_mass_rel_delta": 0.001},
        {"total_mass_abs_delta_kg": 0.0, "total_mass_rel_delta": 0.01},
    ],
)
def test_receipt_rejects_physically_impossible_metric_relations(
    override: dict[str, Any],
) -> None:
    base = evaluate_track_b_rra_gate(_make_payload())
    with pytest.raises(RraGateError):
        verify_rra_receipt(_resealed(base, **override), settings=DEFAULTS)


def test_payload_stores_immutable_float64_copies() -> None:
    arr = np.array([11.8, 26.5, 9.3, 9.3])
    payload = _make_payload(pre_rra_masses_kg=arr)
    arr[0] = np.nan
    assert payload.pre_rra_masses_kg.dtype == np.float64
    assert payload.pre_rra_masses_kg.flags.writeable is False
    assert payload.pre_rra_masses_kg[0] == 11.8
    for name in (
        "post_rra_masses_kg",
        "com_shift_m",
        "pelvis_residual_force_n",
        "pelvis_residual_moment_nm",
    ):
        stored = getattr(payload, name)
        assert stored.dtype == np.float64
        assert stored.flags.writeable is False


@pytest.mark.parametrize("n", [0, 1])
def test_payload_rejects_empty_or_single_node_residuals(n: int) -> None:
    with pytest.raises(RraNumericContractError):
        _make_payload(
            pelvis_residual_force_n=np.ones((n, 3)),
            pelvis_residual_moment_nm=np.ones((n, 3)),
        )


def test_row_norm_rms_handles_large_and_tiny_finite_vectors() -> None:
    large = gate_common.row_norm_rms(np.full((2, 3), 1e160))
    tiny = gate_common.row_norm_rms(np.full((2, 3), 1e-200))
    assert large == pytest.approx(np.sqrt(3.0) * 1e160, rel=1e-12)
    assert tiny == pytest.approx(np.sqrt(3.0) * 1e-200, rel=1e-12)
    peak = gate_common.row_norm_peak(np.full((2, 3), 1e160))
    assert peak == pytest.approx(np.sqrt(3.0) * 1e160, rel=1e-12)


def _transported_payload() -> RraPayloadV1:
    """A payload whose pelvis-COM moment is the origin wrench really transported."""
    offset = np.zeros((N_NODES, 3), dtype=np.float64)
    offset[:, 0] = 0.1
    force = np.zeros((N_NODES, 3), dtype=np.float64)
    force[:, 2] = 10.0
    origin_moment = np.zeros((N_NODES, 3), dtype=np.float64)
    # M_com = M_origin - r x F = [0, 1, 0] for r = [0.1, 0, 0] m, F = [0, 0, 10] N.
    return _make_payload(
        moment_reference_point="pelvis_com",
        pelvis_com_offset_m=offset,
        pelvis_origin_moments_nm=origin_moment,
        pelvis_residual_force_n=force,
        pelvis_residual_moment_nm=origin_moment - np.cross(offset, force),
    )


def test_moment_reference_point_is_bound_into_receipt() -> None:
    payload = _transported_payload()
    receipt = evaluate_track_b_rra_gate(payload)
    assert receipt.moment_reference_point == "pelvis_com"
    verify_rra_receipt(receipt, settings=DEFAULTS)
    assert (
        receipt.receipt_sha256
        != evaluate_track_b_rra_gate(_make_payload()).receipt_sha256
    )
    with pytest.raises(RraNumericContractError):
        _make_payload(moment_reference_point="ground_origin")


def test_receipt_rejects_tiny_rms_above_peak() -> None:
    base = evaluate_track_b_rra_gate(_make_payload())
    with pytest.raises(RraGateError, match="pelvis_force_rms_n"):
        verify_rra_receipt(
            _resealed(base, pelvis_force_rms_n=2e-15, pelvis_force_peak_n=1e-15),
            settings=DEFAULTS,
        )


def test_genuine_tiny_residual_receipt_still_verifies() -> None:
    tiny = np.full((2, 3), 1e-15)
    receipt = evaluate_track_b_rra_gate(
        _make_payload(pelvis_residual_force_n=tiny, pelvis_residual_moment_nm=tiny)
    )
    verify_rra_receipt(receipt, settings=DEFAULTS)


# ---------------------------------------------------------------------------
# Audit 3018: physiological mass domain, wrench transport, acceptance tier
# and canonical receipt floats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        # ulp(2**57) == 32 kg: an 8 kg total-mass breach (192 -> 200 kg) vanishes
        # in raw float64 addition while the per-segment delta stays under 5 %.
        ("pre_rra_masses_kg", np.array([float(2**57), 192.0, 9.3, 9.3])),
        ("post_rra_masses_kg", np.array([float(2**57), 200.0, 9.3, 9.3])),
        # 1e-25 kg of change on a 1e300 kg body underflows the relative delta.
        ("pre_rra_masses_kg", np.array([1.0e300, 1.0e-25, 9.3, 9.3])),
        ("pre_rra_masses_kg", np.array([1.0e-5, 26.5, 9.3, 9.3])),
        ("pre_rra_masses_kg", np.array([1.0e-320, 26.5, 9.3, 9.3])),
    ],
)
def test_segment_masses_outside_the_physiological_domain_are_rejected(
    field: str, value: np.ndarray
) -> None:
    with pytest.raises(RraNumericContractError, match=field):
        _make_payload(**{field: value})


def test_mass_domain_bounds_are_documented() -> None:
    doc = (ROOT / rra.CALCULATION_REFERENCE).read_text(encoding="utf-8")
    assert "1e-4" in doc
    assert "1e3" in doc


def test_pelvis_com_reference_requires_the_offset_and_origin_wrench() -> None:
    with pytest.raises(RraNumericContractError, match="pelvis_com_offset_m"):
        _make_payload(moment_reference_point="pelvis_com")
    with pytest.raises(RraNumericContractError, match="pelvis_origin_moments_nm"):
        _make_payload(
            moment_reference_point="pelvis_com",
            pelvis_com_offset_m=np.zeros((N_NODES, 3)),
        )
    with pytest.raises(RraNumericContractError, match="pelvis_com_offset_m"):
        _make_payload(
            moment_reference_point="pelvis_com",
            pelvis_origin_moments_nm=np.zeros((N_NODES, 3)),
        )


def test_transport_fields_are_rejected_for_an_origin_reference() -> None:
    with pytest.raises(RraNumericContractError, match="pelvis_com"):
        _make_payload(pelvis_com_offset_m=np.zeros((N_NODES, 3)))


def test_transport_arrays_are_shape_and_finiteness_checked() -> None:
    with pytest.raises(RraNumericContractError, match="pelvis_com_offset_m"):
        _make_payload(
            moment_reference_point="pelvis_com",
            pelvis_com_offset_m=np.zeros((N_NODES - 1, 3)),
            pelvis_origin_moments_nm=np.zeros((N_NODES, 3)),
        )
    with pytest.raises(RraNumericContractError, match="pelvis_origin_moments_nm"):
        _make_payload(
            moment_reference_point="pelvis_com",
            pelvis_com_offset_m=np.zeros((N_NODES, 3)),
            pelvis_origin_moments_nm=np.full((N_NODES, 3), np.nan),
        )


def test_mislabeled_pelvis_com_moment_fails_the_wrench_transport_check() -> None:
    """The audit's counterexample: a 24 N*m transport error labelled pelvis_com."""
    offset = np.zeros((N_NODES, 3), dtype=np.float64)
    offset[:, 2] = 0.12
    force = np.zeros((N_NODES, 3), dtype=np.float64)
    force[:, 0] = 200.0
    moments_at_origin = np.zeros((N_NODES, 3), dtype=np.float64)
    moments_at_origin[:, 1] = 2.0
    with pytest.raises(RraNumericContractError, match="wrench"):
        _make_payload(
            moment_reference_point="pelvis_com",
            pelvis_com_offset_m=offset,
            pelvis_origin_moments_nm=moments_at_origin,
            pelvis_residual_force_n=force,
            pelvis_residual_moment_nm=moments_at_origin,
        )


def test_consistent_pelvis_com_transport_is_accepted_and_verifies() -> None:
    payload = _transported_payload()
    receipt = evaluate_track_b_rra_gate(payload)
    assert receipt.passed is True
    assert receipt.pelvis_moment_peak_nm == pytest.approx(1.0, abs=1e-12)
    verify_rra_receipt(receipt, settings=DEFAULTS)
    stored = payload.pelvis_com_offset_m
    assert stored is not None
    assert stored.flags.writeable is False


def test_provisional_receipt_is_not_a5_acceptance_evidence() -> None:
    receipt = evaluate_track_b_rra_gate(_make_payload())
    assert receipt.is_a5_acceptance_evidence is False
    verify_rra_receipt(receipt, settings=DEFAULTS)
    with pytest.raises(RraGateError, match="provisional"):
        verify_rra_receipt(receipt, settings=DEFAULTS, require_calibrated_bounds=True)


@pytest.mark.parametrize(
    "field", ["max_com_shift_m", "pelvis_force_rms_n", "pelvis_moment_rms_nm"]
)
def test_receipt_metric_floats_are_canonical_builtin_floats(field: str) -> None:
    base = evaluate_track_b_rra_gate(_make_payload())
    forged = _resealed(base, **{field: np.float64(-0.0)})
    value = getattr(forged, field)
    assert type(value) is float
    assert math.copysign(1.0, value) == 1.0


@pytest.mark.parametrize(
    "value",
    [
        np.array([np.iinfo(np.int64).min]),
        np.array([2**53 + 1, 0]),
        np.array([-(2**53) - 1, 0]),
        np.array([2**64 - 1], dtype=np.uint64),
    ],
)
def test_integer_arrays_beyond_exact_float64_range_are_rejected(
    value: np.ndarray,
) -> None:
    with pytest.raises(RraNumericContractError, match="imprecise|exact float64 range"):
        gate_common.real_f64_copy("masses", value, RraNumericContractError)


@pytest.mark.parametrize(
    ("offset_row", "force_row"),
    [
        # inf - inf inside np.cross -> NaN residual (would otherwise bypass > check)
        ([1e200, 1e200, 0.0], [1e200, 1e200, 0.0]),
        # +inf inside np.cross -> inf scale (inf > inf is False)
        ([1e200, 0.0, 0.0], [0.0, 1e200, 0.0]),
    ],
)
def test_wrench_transport_overflow_fails_closed(
    offset_row: list[float], force_row: list[float]
) -> None:
    offset = np.zeros((N_NODES, 3), dtype=np.float64)
    offset[0] = offset_row
    force = np.zeros((N_NODES, 3), dtype=np.float64)
    force[0] = force_row
    with pytest.raises(RraNumericContractError, match="wrench transport"):
        _make_payload(
            moment_reference_point="pelvis_com",
            pelvis_com_offset_m=offset,
            pelvis_origin_moments_nm=np.zeros((N_NODES, 3), dtype=np.float64),
            pelvis_residual_force_n=force,
            pelvis_residual_moment_nm=np.zeros((N_NODES, 3), dtype=np.float64),
        )
