"""Cross-run rollup gate for MuJoCo verification Runs 1-5 (#16735).

Receipts embed the merged #16739 Two-Schema records (``angular_speed_schema``
and ``energy_transfer_schema`` at ``SCHEMA_VERSION``) inside a z-up, SI,
float64 envelope sealed with a canonical SHA-256.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from src.shared.python.biomechanics.two_schema_reporting import (
    ANGULAR_SPEED_SCHEMA_ID,
    ENERGY_TRANSFER_SCHEMA_ID,
    SCHEMA_VERSION,
)
from src.shared.python.biomechanics.verification_rollup import (
    EMPTY_SHA256,
    EXPECTED_RUN_IDS,
    ReceiptDigestError,
    RollupCompletenessError,
    RollupHygieneError,
    TwoSchemaInvariantError,
    VerificationRollupError,
    compute_receipt_sha256,
    evaluate_verification_rollup,
    verify_rollup_report_digest,
)

pytestmark = pytest.mark.unit

_ISSUE = {"run1": 16736, "run2": 16738, "run3": 16737, "run4": 16738, "run5": 16738}


def _schema_a(peak: float) -> dict[str, object]:
    return {
        "schema_id": ANGULAR_SPEED_SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "segment": "club",
        "time_origin": "impact",
        "filtering": "none",
        "rate_kind": "absolute",
        "quantity": "norm",
        "frame": "z_up_rh",
        "axis": None,
        "peak_value_rad_s": peak,
        "peak_time_s": -0.01,
    }


def _schema_b(work: float, ext: float, delta: float | None) -> dict[str, object]:
    return {
        "schema_id": ENERGY_TRANSFER_SCHEMA_ID,
        "schema_version": SCHEMA_VERSION,
        "source_segment": "arm",
        "target_segment": "club",
        "system_boundary": "arm_club",
        "method": "interface_power_integration",
        "interface_work_j": work,
        "source_energy_change_j": -work,
        "target_energy_change_j": work + ext if delta is None else delta,
        "external_work_on_source_j": 0.0,
        "external_work_on_target_j": ext,
        "closure_tolerance_j": 1.0e-6,
    }


def _receipt(
    run_id: str,
    *,
    peak: float = 20.0,
    work: float = 40.0,
    ext: float = -1.0,
    delta: float | None = None,
    passed: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "run_id": run_id,
        "issue_ref": _ISSUE[run_id],
        "passed": passed,
        "frame_id": "z_up_rh",
        "units": "SI",
        "dtype": "float64",
        "gravity_m_s2": [0.0, 0.0, -9.80665],
        "angular_speed": _schema_a(peak),
        "energy_transfer": _schema_b(work, ext, delta),
    }
    payload["canonical_sha256"] = compute_receipt_sha256(payload)
    return payload


def _reseal(receipt: dict[str, Any]) -> dict[str, Any]:
    receipt["canonical_sha256"] = compute_receipt_sha256(receipt)
    return receipt


def _five() -> list[dict[str, Any]]:
    return [
        _receipt("run1", peak=12.0, work=0.0, ext=0.0),
        _receipt("run2", peak=15.5, work=25.0, ext=-0.25),
        _receipt("run3", peak=17.2, work=60.0, ext=-4.0),
        _receipt("run4", peak=24.8, work=85.0, ext=-5.0),
        _receipt("run5", peak=31.4, work=120.0, ext=-8.0),
    ]


def test_valid_rollup_is_order_independent_and_sealed() -> None:
    forward = _five()
    snapshot = copy.deepcopy(forward)
    report_a = evaluate_verification_rollup(forward)
    report_b = evaluate_verification_rollup(list(reversed(copy.deepcopy(forward))))

    assert forward == snapshot  # caller receipts are not mutated
    assert report_a.verified_run_ids == EXPECTED_RUN_IDS
    assert report_a.all_passed is True
    assert report_a.max_energy_residual_j <= 1.0e-9
    assert report_a.max_peak_angular_speed_rad_s == pytest.approx(31.4)
    assert report_a.rollup_sha256 == report_b.rollup_sha256 != EMPTY_SHA256
    assert report_a.to_canonical_json() == report_b.to_canonical_json()
    assert verify_rollup_report_digest(report_a) is True


def test_negative_zero_digest_matches_positive_zero() -> None:
    plus = _receipt("run1", work=0.0, ext=0.0)
    minus = _receipt("run1", work=-0.0, ext=-0.0)
    assert plus["canonical_sha256"] == minus["canonical_sha256"]


@pytest.mark.parametrize(
    "build",
    [
        lambda: _five()[:-1],
        lambda: [*_five()[:-1], _receipt("run1")],
        lambda: [*_five()[:2], _receipt("run3", passed=False), *_five()[3:]],
        list,
    ],
    ids=["missing", "duplicate", "failed", "empty"],
)
def test_incomplete_or_failed_rollup_rejected(
    build: Callable[[], list[dict[str, Any]]],
) -> None:
    with pytest.raises(RollupCompletenessError):
        evaluate_verification_rollup(build())


def test_unknown_run_id_rejected() -> None:
    runs = _five()
    runs[4] = _reseal({**runs[4], "run_id": "run6"})
    with pytest.raises(RollupCompletenessError):
        evaluate_verification_rollup(runs)


def test_two_schema_violations_rejected() -> None:
    missing = _five()
    del missing[0]["energy_transfer"]
    _reseal(missing[0])
    with pytest.raises(TwoSchemaInvariantError):
        evaluate_verification_rollup(missing)

    breach = _five()
    breach[3] = _receipt("run4", work=50.0, ext=0.0, delta=49.005)
    with pytest.raises(TwoSchemaInvariantError):
        evaluate_verification_rollup(breach)

    nan_peak = _five()
    nan_peak[1]["angular_speed"]["peak_value_rad_s"] = float("nan")
    with pytest.raises(TwoSchemaInvariantError):
        evaluate_verification_rollup(nan_peak)


def test_tampered_or_empty_digest_rejected() -> None:
    tampered = _five()
    tampered[0]["angular_speed"]["peak_value_rad_s"] = 99.0
    with pytest.raises(ReceiptDigestError):
        evaluate_verification_rollup(tampered)

    for bad in (EMPTY_SHA256, "ABC", None):
        runs = _five()
        runs[4]["canonical_sha256"] = bad
        with pytest.raises(ReceiptDigestError):
            evaluate_verification_rollup(runs)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("frame_id", "y_up_rh"),
        ("units", "imperial"),
        ("dtype", "float32"),
        ("gravity_m_s2", [0.0, 0.0, 9.80665]),
        ("gravity_m_s2", [0.0, -9.80665]),
        ("gravity_m_s2", [0.0, 0.0, float("nan")]),
        ("gravity_m_s2", [np.bool_(False), 0.0, -9.80665]),
        ("issue_ref", True),
        ("passed", 1),
        ("run_id", 1),
    ],
)
def test_envelope_hygiene_rejected(field: str, value: object) -> None:
    runs = _five()
    runs[0][field] = value
    with pytest.raises(RollupHygieneError):
        evaluate_verification_rollup(runs)


def test_errors_share_contract_hierarchy_and_input_type_checked() -> None:
    assert issubclass(RollupHygieneError, VerificationRollupError)
    assert issubclass(VerificationRollupError, ValueError)
    with pytest.raises(RollupHygieneError):
        evaluate_verification_rollup([object()])  # type: ignore[list-item]
    with pytest.raises(RollupHygieneError):
        evaluate_verification_rollup("run1")  # type: ignore[arg-type]
