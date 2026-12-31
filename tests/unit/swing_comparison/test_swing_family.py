"""Synthetic WP-11 wire examples and rejection cases for epic #17860."""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from src.shared.python.swing_comparison.variation import SwingVariationSpec
from src.shared.python.swing_comparison.swing_family import (
    SwingFamilySpec,
    SwingLibraryRecord,
)

pytestmark = pytest.mark.unit


def completed() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "record_id": "synthetic-1",
        "requested_params": {
            "club": "driver",
            "target_chs_mph": 135,
            "lag_delta_deg": 12,
        },
        "achieved_params": {"achieved_chs_mph": 134.95, "lag_delta_deg": 11.7},
        "shaft_model_id": "test-flex",
        "operator_pipeline_version": "1",
        "unretimed_ref_id": "baseline",
        "achieved_retiming_alpha": 1.2,
        "limiting_constraint": None,
        "provenance_hash": "a" * 64,
        "execution_status": "completed",
        "validity_badge": "unverified",
        "retiming_mode": "uniform",
    }


def test_canonical_json_preserves_distinct_requested_and_achieved() -> None:
    wire = completed()
    record = SwingLibraryRecord.model_validate_json(json.dumps(wire))
    assert record.requested_params.target_chs_mph == 135
    assert record.achieved_params is not None
    assert record.achieved_params.achieved_chs_mph == 134.95
    assert record.achieved_params.lag_delta_deg == 11.7
    assert record.achieved_params.plane_tilt_deg is None
    assert record.alpha_squared == pytest.approx(1.44)
    assert record == SwingLibraryRecord.model_validate_json(record.to_canonical_json())
    wire["achieved_params"]["achieved_chs_mph"] = 133
    changed = SwingLibraryRecord.model_validate(wire)
    assert record.content_sha256() != changed.content_sha256()
    assert (
        record.requested_params.content_sha256()
        == changed.requested_params.content_sha256()
    )
    for obj, key in [
        (record, "record_id"),
        (record.requested_params, "club"),
        (record.achieved_params, "lag_delta_deg"),
    ]:
        with pytest.raises(ValidationError, match="frozen"):
            setattr(obj, key, "changed")


@pytest.mark.parametrize("club", ["driver", "7iron"])
def test_baseline_and_composed_requests(club: str) -> None:
    base = SwingFamilySpec.model_validate({"club": club})
    assert base.shaft_model == "flexible"
    assert base.tempo_scale is base.target_chs_mph is None
    assert (
        base.arc_length_scale
        == base.lateral_shift_scale
        == base.face_rotation_scale
        == 1
    )
    assert base.plane_tilt_deg == base.lag_delta_deg == 0
    request = {
        "club": club,
        "tempo_scale": 1.1,
        "arc_length_scale": 0.88,
        "plane_tilt_deg": -5,
        "face_rotation_scale": 1.25,
        "lag_delta_deg": 10,
        "lateral_shift_scale": 0.6,
    }
    assert (
        SwingFamilySpec.model_validate(request).model_dump(exclude_unset=True)
        == request
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"shaft_model": "rigid"},
        {"club": "wedge"},
        {"tempo_scale": 1, "target_chs_mph": 105},
        {"target_chs_mph": 135.01},
        {"target_chs_mph": 0},
        {"tempo_scale": -1},
        {"lateral_shift_scale": True},
        {"face_rotation_scale": 0},
        {"arc_length_scale": 0},
        {"plane_tilt_deg": float("nan")},
        {"lag_delta_deg": float("inf")},
        {"extra": True},
    ],
)
def test_invalid_requests(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SwingFamilySpec.model_validate({"club": "driver", **bad})


@pytest.mark.parametrize(
    "key",
    [
        "shaft_model_id",
        "operator_pipeline_version",
        "unretimed_ref_id",
        "provenance_hash",
        "limiting_constraint",
        "achieved_retiming_alpha",
        "retiming_mode",
        "achieved_params",
    ],
)
def test_required_metadata(key: str) -> None:
    wire = completed()
    del wire[key]
    with pytest.raises(ValidationError):
        SwingLibraryRecord.model_validate(wire)


@pytest.mark.parametrize(
    "bad",
    [
        {"execution_status": "not_run"},
        {"execution_status": "solver_failed"},
        {"validity_badge": "verified"},
        {"validity_badge": "diagnostic_failed"},
        {"achieved_params": {}},
        {"achieved_params": {"achieved_chs_mph": -1}},
        {"achieved_params": {"achieved_peak_lag_phase": 1.1}},
        {"shaft_model_id": "  "},
        {"provenance_hash": "xyz"},
        {"achieved_retiming_alpha": None},
        {"achieved_retiming_alpha": 0},
        {"achieved_retiming_alpha": 1e300},
        {"retiming_mode": "nonuniform"},
        {"schema_version": "2.0"},
        {"achieved_params": {"lag_delta_deg": True}},
    ],
)
def test_inconsistent_records(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        SwingLibraryRecord.model_validate(completed() | bad)


def test_nonuniform_and_diagnostic_records_have_no_uniform_prediction() -> None:
    wire = completed() | {
        "retiming_mode": "nonuniform",
        "achieved_retiming_alpha": None,
    }
    assert SwingLibraryRecord.model_validate(wire).alpha_squared is None
    wire.update(validity_badge="diagnostic_failed", limiting_constraint="friction")
    assert SwingLibraryRecord.model_validate(wire).execution_status == "completed"


def test_unrun_failure_and_admission_evidence() -> None:
    wire = completed() | {
        "execution_status": "not_run",
        "achieved_params": None,
        "achieved_retiming_alpha": None,
    }
    assert SwingLibraryRecord.model_validate(wire).alpha_squared is None
    wire.update(execution_status="solver_failed", validity_badge="diagnostic_failed")
    with pytest.raises(ValidationError):
        SwingLibraryRecord.model_validate(wire)
    wire["limiting_constraint"] = "no impact"
    assert SwingLibraryRecord.model_validate(wire).achieved_params is None
    verified = completed() | {
        "validity_badge": "verified",
        "admission_receipt_hash": "b" * 64,
    }
    assert SwingLibraryRecord.model_validate(verified).validity_badge == "verified"
    with pytest.raises(ValidationError):
        SwingLibraryRecord.model_validate(verified | {"limiting_constraint": "grip"})


@pytest.mark.parametrize(
    "axes",
    [{}, {"target_chs_mph": 125.0}, {"tempo_scale": 1.1, "arc_length_scale": 0.88}],
)
def test_variation_producers_can_bind_a_request_on_their_own_axes(
    axes: dict[str, Any],
) -> None:
    """WP-1 replay code hashes its own spec, which has no club or distal axes."""
    spec = SwingFamilySpec.model_validate({"club": "driver"} | axes)
    digest = SwingVariationSpec.model_validate(axes).content_sha256()
    assert spec.accepts_spec_hash(digest)
    assert spec.accepts_spec_hash(spec.content_sha256())
    assert not spec.accepts_spec_hash("0" * 64)
    slower = SwingVariationSpec(target_chs_mph=95.0).content_sha256()
    assert not spec.accepts_spec_hash(slower)


@pytest.mark.parametrize(
    "extra",
    [
        {"plane_tilt_deg": 6.0},
        {"lag_delta_deg": 12.0},
        {"face_rotation_scale": 1.25},
        {"lateral_shift_scale": 0.6},
    ],
)
def test_variation_hash_cannot_hide_a_family_axis(extra: dict[str, float]) -> None:
    spec = SwingFamilySpec.model_validate(
        {"club": "driver", "target_chs_mph": 125.0} | extra
    )
    digest = SwingVariationSpec(target_chs_mph=125.0).content_sha256()
    assert not spec.accepts_spec_hash(digest)
    assert spec.accepts_spec_hash(spec.content_sha256())
