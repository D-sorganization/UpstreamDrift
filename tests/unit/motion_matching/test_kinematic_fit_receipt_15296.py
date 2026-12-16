"""Phased kinematic-fit receipt gate for the tour driver (Refs #15296).

The receipts built here are synthetic fixtures that exercise the gate. They are
not evidence: the committed fit receipt stays BLOCKED (see
``test_segment_fit_acceptance_15296.py``) and test_tv07 checks that the real
whole-swing numbers are still rejected by this gate.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.contracts import ContractViolationError
from src.shared.python.motion_matching import segment_fit_acceptance as fit
from src.shared.python.motion_matching.kinematic_fit_receipt import (
    EMPTY_SHA256,
    KinematicFitReceiptError,
    canonical_receipt_sha256,
    evaluate_kinematic_fit_receipt,
    load_kinematic_fit_tolerances,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = ROOT / "src/config/segment_fit_acceptance.json"
FIT_RECEIPT = (
    ROOT
    / "docs/development/full_body_models/evidence/subject_presets"
    / "tour_average_driver_fit_receipt.json"
)


def _phase(n: int, before: float, after: float) -> dict[str, object]:
    return {"n_frames": n, "rms_before_m": before, "rms_after_m": after}


def _seal(payload: dict[str, object]) -> dict[str, object]:
    payload["receipt_sha256"] = canonical_receipt_sha256(payload)
    return payload


def _sealed_receipt(**overrides: object) -> dict[str, object]:
    """Synthetic receipt comfortably inside every configured tolerance."""
    payload: dict[str, object] = {
        "schema_version": "kinematic-fit-receipt/1",
        "issue_ref": "#15296",
        "preset_id": "tour_average_driver",
        "coordinate_frame": "z_up_rh",
        "units": "SI",
        "contains_raw_capture": False,
        "qualification_scope": {
            "kinematic_fit_accepted": True,
            "forward_dynamics_qualified": False,
        },
        "lead_elbow_flexion": {
            "address": {
                "model_angle_rad": 0.1920,
                "marker_derived_angle_rad": 0.1571,
                "angle_error_rad": 0.1920 - 0.1571,
            },
            "impact": {
                "model_angle_rad": 0.2269,
                "marker_derived_angle_rad": 0.1745,
                "angle_error_rad": 0.2269 - 0.1745,
            },
        },
        "marker_rms_phases": {
            "whole_swing": _phase(654, 0.0242, 0.0198),
            "address": _phase(1, 0.0185, 0.0141),
            "to_impact": _phase(477, 0.0228, 0.0179),
        },
    }
    payload.update(overrides)
    return _seal(payload)


def test_tv01_synthetic_receipt_passes_named_tolerances() -> None:
    tolerances = load_kinematic_fit_tolerances(CONFIG_PATH)
    receipt = _sealed_receipt()
    snapshot = copy.deepcopy(receipt)
    verdict = evaluate_kinematic_fit_receipt(receipt, tolerances)
    assert verdict.passed is True
    assert verdict.forward_dynamics_qualified is False
    assert verdict.preset_id == "tour_average_driver"
    assert verdict.receipt_sha256 == receipt["receipt_sha256"] != EMPTY_SHA256
    assert verdict.max_rms_after_m == pytest.approx(0.0198)
    assert verdict.max_elbow_error_rad == pytest.approx(0.2269 - 0.1745)
    assert receipt == snapshot


def test_tolerances_come_from_the_shared_config() -> None:
    shared = fit.load_segment_fit_tolerances(CONFIG_PATH)
    tolerances = load_kinematic_fit_tolerances(CONFIG_PATH)
    for event in ("address", "impact"):
        assert (
            tolerances.elbow_limit_rad(event)
            == shared.max_lead_elbow_flexion_error_rad[event]
        )
    for phase in ("whole_swing", "address", "to_impact"):
        assert tolerances.rms_after_limit_m(phase) == shared.max_marker_rms_after_m
    assert tolerances.max_marker_rms_regression_m == shared.max_marker_rms_regression_m
    with pytest.raises(KinematicFitReceiptError, match="phase"):
        tolerances.rms_after_limit_m("to_top")


def test_tv02_rejects_lead_elbow_flexion_exceeding_named_tolerance() -> None:
    tolerances = load_kinematic_fit_tolerances(CONFIG_PATH)
    bad_err = tolerances.elbow_limit_rad("impact") + 0.01
    receipt = _sealed_receipt()
    receipt["lead_elbow_flexion"]["impact"] = {  # type: ignore[index]
        "model_angle_rad": 0.15 + bad_err,
        "marker_derived_angle_rad": 0.15,
        "angle_error_rad": bad_err,
    }
    with pytest.raises(KinematicFitReceiptError, match="impact"):
        evaluate_kinematic_fit_receipt(_seal(receipt), tolerances)


def test_rejects_inconsistent_elbow_error_and_out_of_range_angle() -> None:
    tolerances = load_kinematic_fit_tolerances(CONFIG_PATH)
    receipt = _sealed_receipt()
    receipt["lead_elbow_flexion"]["address"]["angle_error_rad"] = 0.0  # type: ignore[index]
    with pytest.raises(KinematicFitReceiptError, match="address"):
        evaluate_kinematic_fit_receipt(_seal(receipt), tolerances)
    receipt = _sealed_receipt()
    receipt["lead_elbow_flexion"]["address"] = {  # type: ignore[index]
        "model_angle_rad": -0.01,
        "marker_derived_angle_rad": 0.0,
        "angle_error_rad": -0.01,
    }
    with pytest.raises(KinematicFitReceiptError, match="address"):
        evaluate_kinematic_fit_receipt(_seal(receipt), tolerances)


@pytest.mark.parametrize("phase", ["whole_swing", "address", "to_impact"])
def test_tv03_rejects_marker_rms_regression_in_any_phase(phase: str) -> None:
    tolerances = load_kinematic_fit_tolerances(CONFIG_PATH)
    receipt = _sealed_receipt()
    receipt["marker_rms_phases"][phase] = _phase(50, 0.0180, 0.0185)  # type: ignore[index]
    with pytest.raises(KinematicFitReceiptError, match="regression"):
        evaluate_kinematic_fit_receipt(_seal(receipt), tolerances)


def test_tv04_rejects_marker_rms_exceeding_after_ceiling() -> None:
    tolerances = load_kinematic_fit_tolerances(CONFIG_PATH)
    over = tolerances.rms_after_limit_m("whole_swing") + 0.002
    receipt = _sealed_receipt()
    receipt["marker_rms_phases"]["whole_swing"] = _phase(654, over + 0.003, over)  # type: ignore[index]
    with pytest.raises(KinematicFitReceiptError, match="ceiling"):
        evaluate_kinematic_fit_receipt(_seal(receipt), tolerances)


def test_rejects_missing_phase_and_bad_frame_count() -> None:
    tolerances = load_kinematic_fit_tolerances(CONFIG_PATH)
    receipt = _sealed_receipt()
    del receipt["marker_rms_phases"]["to_impact"]  # type: ignore[attr-defined]
    with pytest.raises(KinematicFitReceiptError, match="phases"):
        evaluate_kinematic_fit_receipt(_seal(receipt), tolerances)
    for bad_n in (0, True, 1.0):
        receipt = _sealed_receipt()
        receipt["marker_rms_phases"]["address"]["n_frames"] = bad_n  # type: ignore[index]
        with pytest.raises(KinematicFitReceiptError, match="n_frames"):
            evaluate_kinematic_fit_receipt(_seal(receipt), tolerances)


def test_tv05_rejects_pii_raw_capture_and_dynamics_escalation() -> None:
    tolerances = load_kinematic_fit_tolerances(CONFIG_PATH)
    pii = _sealed_receipt(source_file="/Users/golfer/private_swing.c3d")
    with pytest.raises(KinematicFitReceiptError, match="anonymity"):
        evaluate_kinematic_fit_receipt(pii, tolerances)
    raw = _sealed_receipt(contains_raw_capture=True)
    with pytest.raises(KinematicFitReceiptError, match="anonymity"):
        evaluate_kinematic_fit_receipt(raw, tolerances)
    dyn = _sealed_receipt(
        qualification_scope={
            "kinematic_fit_accepted": True,
            "forward_dynamics_qualified": True,
        }
    )
    with pytest.raises(KinematicFitReceiptError, match="forward_dynamics_qualified"):
        evaluate_kinematic_fit_receipt(dyn, tolerances)
    wrong_frame = _sealed_receipt(coordinate_frame="y_up")
    with pytest.raises(KinematicFitReceiptError, match="coordinate_frame"):
        evaluate_kinematic_fit_receipt(wrong_frame, tolerances)


@pytest.mark.parametrize("bad", [True, np.bool_(False), math.nan, math.inf, "0.01"])
def test_tv06_rejects_non_finite_or_non_numeric_values(bad: object) -> None:
    tolerances = load_kinematic_fit_tolerances(CONFIG_PATH)
    receipt = _sealed_receipt()
    receipt["marker_rms_phases"]["address"]["rms_after_m"] = bad  # type: ignore[index]
    receipt["receipt_sha256"] = "f" * 64
    with pytest.raises((ContractViolationError, KinematicFitReceiptError)):
        evaluate_kinematic_fit_receipt(receipt, tolerances)


def test_tv06_rejects_tampered_or_empty_sha256() -> None:
    tolerances = load_kinematic_fit_tolerances(CONFIG_PATH)
    for digest in ("0" * 64, EMPTY_SHA256, "not-a-digest"):
        receipt = _sealed_receipt()
        receipt["receipt_sha256"] = digest
        with pytest.raises(KinematicFitReceiptError, match="sha256"):
            evaluate_kinematic_fit_receipt(receipt, tolerances)
    tampered = _sealed_receipt()
    tampered["preset_id"] = "other_preset"
    with pytest.raises(KinematicFitReceiptError, match="sha256"):
        evaluate_kinematic_fit_receipt(tampered, tolerances)


def test_canonical_sha256_normalises_negative_zero_and_ignores_seal() -> None:
    a = {"x": 0.0, "nested": {"y": [-0.0, 1.5]}}
    b = {"nested": {"y": [0.0, 1.5]}, "x": -0.0, "receipt_sha256": "f" * 64}
    assert canonical_receipt_sha256(a) == canonical_receipt_sha256(b)
    assert len(canonical_receipt_sha256(a)) == 64
    with pytest.raises(KinematicFitReceiptError):
        canonical_receipt_sha256({"x": math.nan})


def test_tv07_committed_whole_swing_regression_is_still_rejected() -> None:
    """Real evidence (27.60 -> 29.74 mm whole swing) must not pass this gate."""
    tolerances = load_kinematic_fit_tolerances(CONFIG_PATH)
    rms = json.loads(FIT_RECEIPT.read_text(encoding="utf-8"))["marker_rms_residual"]
    receipt = _sealed_receipt()
    receipt["marker_rms_phases"]["whole_swing"] = _phase(  # type: ignore[index]
        rms["n_frames"], rms["rms_before_m"], rms["rms_after_m"]
    )
    with pytest.raises(KinematicFitReceiptError, match="regression"):
        evaluate_kinematic_fit_receipt(_seal(receipt), tolerances)
