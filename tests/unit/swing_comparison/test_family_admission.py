"""Synthetic inverse-dynamics evidence only. No capture or real admission."""

from typing import Any

import pytest

from pydantic import ValidationError

from src.shared.python.swing_comparison.family_admission import (
    RECEIPT_KEY_ENV,
    Evidence,
    admit,
    seal_evidence,
)
from src.shared.python.swing_comparison.swing_family import (
    AchievedParams,
    SwingFamilySpec,
    SwingLibraryRecord,
)
from src.shared.python.swing_comparison.variation import (
    SwingVariationBundle,
    SwingVariationSpec,
)

from .test_variation_view import bundle

pytestmark = pytest.mark.unit

TEST_KEY = "test-admission-receipt-key"


@pytest.fixture(autouse=True)
def _admission_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(RECEIPT_KEY_ENV, TEST_KEY)


def evidence(data: dict[str, Any]) -> Evidence:
    """Seal caller payloads through the trusted-producer boundary helper."""
    return seal_evidence(data, key=TEST_KEY)


def inputs() -> tuple[SwingLibraryRecord, SwingVariationBundle, dict[str, Any]]:
    spec = SwingFamilySpec(club="7iron", target_chs_mph=100)
    trace = bundle("run", spec_hash=spec.content_sha256())
    row = SwingLibraryRecord(
        schema_version="1.0",
        record_id="run",
        requested_params=spec,
        achieved_params=AchievedParams(achieved_chs_mph=100),
        shaft_model_id="shaft-x",
        operator_pipeline_version="synthetic",
        unretimed_ref_id="iron-base",
        achieved_retiming_alpha=1.1,
        limiting_constraint=None,
        provenance_hash="a" * 64,
        execution_status="completed",
        validity_badge="unverified",
        retiming_mode="uniform",
    )
    joint = {
        "source": "strength-calibration-v1",
        "angle_rad": (-1.0, 1.0),
        "velocity_rad_s": (-2.0, 0.0, 2.0),
        "positive_nm": ((18.0, 30.0, 14.0), (22.0, 32.0, 16.0)),
        "negative_nm": ((10.0, 24.0, 28.0), (12.0, 26.0, 30.0)),
    }
    foot = {
        "touching": True,
        "force_n": (0.0, 0.0, 100.0),
        "moment_nm": (0.0, 0.0, 0.0),
        "yaw_rad": 0.0,
        "centre_m": (0.0, 0.0),
    }
    config = {"mu": 0.5, "half_length_m": 0.12, "half_width_m": 0.05}
    return (
        row,
        trace,
        {
            "record_hash": row.content_sha256(),
            "bundle_hash": trace.content_sha256(),
            "producer_id": "constrained-solver-v1",
            "load_sharing_model": "constrained-allocation-v1",
            "left": config,
            "right": config,
            "halving": {
                "club": "iron7",
                "step_s": 0.0001,
                "step_limit_s": 0.0002,
                "speed_change_mph": 0.05,
                "strain_change": 0.02,
                "load_changes": (0.03, 0.02),
                "failures": (),
            },
            "bounds": ((-0.5, 0.5), (-1.0, 1.0)),
            "joints": (joint | {"index": 0}, joint | {"index": 1}),
            "frames": tuple(
                {
                    "time_s": s.time_s,
                    "required_force_n": (0.0, 0.0, 200.0),
                    "required_moment_nm": (0.0, 0.0, 0.0),
                    "velocity_rad_s": (0.0, 0.0),
                    "left": foot.copy(),
                    "right": foot.copy(),
                }
                for s in trace.samples
            ),
        },
    )


def test_admission_is_immutable_bound_and_repeatable() -> None:
    row, trace, data = inputs()
    proof = evidence(data)
    result = admit(row, trace, proof)
    assert result.validity_badge == "verified"
    assert result.admission_receipt_hash == proof.content_sha256()
    assert result == admit(row, trace, proof)
    assert row.validity_badge == "unverified"
    other = evidence(data | {"load_sharing_model": "other"})
    assert (
        admit(row, trace, other).admission_receipt_hash != result.admission_receipt_hash
    )
    with pytest.raises(ValueError):
        admit(result, trace, proof)


@pytest.mark.parametrize(
    "where,change,reason",
    [
        ("left", {"force_n": (0.0, 0.0, -1.0)}, "left.normal"),
        ("right", {"force_n": (36.0, 36.0, 100.0)}, "right.friction"),
        ("left", {"moment_nm": (5.1, 0.0, 0.0)}, "left.cop"),
        ("right", {"moment_nm": (0.0, -12.1, 0.0)}, "right.cop"),
        ("right", {"touching": False}, "right.unloaded"),
        (
            "left",
            {"force_n": (0.0, 0.0, 0.0), "moment_nm": (0.0, 0.0, 1.0)},
            "left.unloaded",
        ),
        (None, {"required_force_n": (0.0, 0.0, 202.0)}, "force_balance"),
        (None, {"required_moment_nm": (0.0, 1.0, 0.0)}, "moment_balance"),
        (None, {"velocity_rad_s": (-2.0, 0.0)}, "torque_velocity"),
        (None, {"velocity_rad_s": (0.0, 3.0)}, "uncalibrated"),
    ],
)
def test_each_frame_must_pass(
    where: str | None, change: dict[str, Any], reason: str
) -> None:
    row, trace, data = inputs()
    frame = data["frames"][1]
    (frame[where] if where else frame).update(change)
    result = admit(row, trace, evidence(data))
    assert result.validity_badge == "diagnostic_failed"
    assert result.limiting_constraint == "frame[1]." + reason
    assert result.admission_receipt_hash is None


def test_sole_coordinates_and_signed_moments() -> None:
    row, trace, data = inputs()
    frame = data["frames"][2]
    frame["left"].update(
        centre_m=(0.3, 0.0), yaw_rad=1.5707963267948966, moment_nm=(10.0, -30.0, 0.0)
    )
    frame["required_moment_nm"] = (10.0, -30.0, 0.0)
    assert admit(row, trace, evidence(data)).validity_badge == "verified"


def test_joint_and_refinement_gates() -> None:
    row, trace, data = inputs()
    data["bounds"] = ((0.1, 1.0), (-1.0, 1.0))
    result = admit(row, trace, evidence(data))
    assert result.limiting_constraint == "frame[0].joint_limit"
    data["halving"]["strain_change"] = 0.0201
    assert admit(row, trace, evidence(data)).limiting_constraint == "timestep_halving"


@pytest.mark.parametrize(
    "change",
    ["record", "bundle", "clock", "width", "short", "fixture", "nan", "calibration"],
)
def test_missing_or_unbound_proof_is_an_error(change: str) -> None:
    row, trace, data = inputs()
    if change == "record":
        row = row.model_copy(update={"provenance_hash": "c" * 64})
    elif change == "bundle":
        data["bundle_hash"] = "0" * 64
    elif change == "clock":
        data["frames"][-1]["time_s"] = 0.0
    elif change == "width":
        data["frames"][-1]["velocity_rad_s"] = (0.0,)
    elif change == "short":
        data["frames"] = data["frames"][:-1]
    elif change == "fixture":
        trace = trace.model_copy(update={"source": "fixture"})
        data["bundle_hash"] = trace.content_sha256()
    elif change == "nan":
        data["frames"][-1]["left"]["yaw_rad"] = float("nan")
    else:
        data["joints"][0]["source"] = " "
    with pytest.raises(ValueError):
        admit(row, trace, evidence(data))


def test_no_promotion_with_contradictory_reported_contact() -> None:
    row, trace, data = inputs()
    reported = AchievedParams(achieved_chs_mph=100.0, min_right_cop_margin_m=-0.01)
    row = row.model_copy(update={"achieved_params": reported})
    data["record_hash"] = row.content_sha256()
    result = admit(row, trace, evidence(data))
    assert result.limiting_constraint == "reported_contact"
    assert result.admission_receipt_hash is None


def test_unsealed_caller_evidence_never_verifies() -> None:
    row, trace, data = inputs()
    unsealed = Evidence.model_validate({**data, "receipt_mac": None})
    result = admit(row, trace, unsealed)
    assert result.validity_badge == "unverified"
    assert result.admission_receipt_hash is None


def test_tampered_or_unkeyed_receipt_never_verifies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    row, trace, data = inputs()
    forged = evidence(data).model_copy(update={"receipt_mac": "0" * 64})
    assert admit(row, trace, forged).validity_badge == "unverified"
    monkeypatch.delenv(RECEIPT_KEY_ENV)
    assert admit(row, trace, evidence(data)).validity_badge == "unverified"


@pytest.mark.parametrize(
    "marker",
    ["fake", "test-only", "synthetic-fixture", "fixture"],
)
def test_synthetic_producer_markers_never_verify(marker: str) -> None:
    row, trace, data = inputs()
    data["producer_id"] = marker
    assert admit(row, trace, evidence(data)).validity_badge == "unverified"
    row, trace, data = inputs()
    data["joints"] = tuple(joint | {"source": marker} for joint in data["joints"])
    assert admit(row, trace, evidence(data)).validity_badge == "unverified"


def test_computed_halving_boundary_ratio_passes() -> None:
    row, trace, data = inputs()
    data["halving"]["strain_change"] = abs(0.0102 - 0.0100) / 0.0100
    assert admit(row, trace, evidence(data)).validity_badge == "verified"


def test_wp1_variation_spec_hash_binds() -> None:
    row, trace, data = inputs()
    wp1_hash = SwingVariationSpec(
        target_chs_mph=100.0, arc_length_scale=1.0
    ).content_sha256()
    trace = trace.model_copy(update={"spec_hash": wp1_hash})
    data["bundle_hash"] = trace.content_sha256()
    assert admit(row, trace, evidence(data)).validity_badge == "verified"


@pytest.mark.parametrize(
    "field,value",
    [
        ("strain_change", True),
        ("strain_change", float("nan")),
        ("strain_change", float("inf")),
        ("strain_change", -0.01),
        ("speed_change_mph", "fast"),
        ("step_s", 0.0),
    ],
)
def test_halving_rejects_invalid_numbers(field: str, value: Any) -> None:
    _, _, data = inputs()
    data["halving"][field] = value
    with pytest.raises((ValidationError, ValueError)):
        Evidence.model_validate(data)


def test_empty_load_changes_and_bool_bounds_rejected() -> None:
    _, _, data = inputs()
    data["halving"]["load_changes"] = ()
    with pytest.raises((ValidationError, ValueError)):
        Evidence.model_validate(data)
    _, _, data = inputs()
    data["halving"]["load_changes"] = (True, 0.02)
    with pytest.raises((ValidationError, ValueError)):
        Evidence.model_validate(data)


@pytest.mark.parametrize(
    "axis,value",
    [
        ("plane_tilt_deg", 6.0),
        ("lag_delta_deg", 12.0),
        ("face_rotation_scale", 1.25),
        ("lateral_shift_scale", 1.4),
    ],
)
def test_wp1_hash_never_binds_operator_axis_requests(axis: str, value: float) -> None:
    row, trace, data = inputs()
    wp1_hash = SwingVariationSpec(target_chs_mph=100.0).content_sha256()
    trace = trace.model_copy(update={"spec_hash": wp1_hash})
    spec = SwingFamilySpec(club="7iron", target_chs_mph=100, **{axis: value})
    row = row.model_copy(update={"requested_params": spec})
    data["record_hash"] = row.content_sha256()
    data["bundle_hash"] = trace.content_sha256()
    with pytest.raises(ValueError, match="bound"):
        admit(row, trace, evidence(data))
