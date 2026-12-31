"""Synthetic inverse-dynamics evidence only. No capture or real admission."""

from typing import Any

import pytest

from src.shared.python.swing_comparison.family_admission import Evidence, admit
from src.shared.python.swing_comparison.swing_family import (
    AchievedParams,
    SwingFamilySpec,
    SwingLibraryRecord,
)
from src.shared.python.swing_comparison.variation import SwingVariationBundle

from .test_variation_view import bundle

pytestmark = pytest.mark.unit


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
        "source": "fake",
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
            "load_sharing_model": "test-only",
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
    proof = Evidence.model_validate(data)
    result = admit(row, trace, proof)
    assert result.validity_badge == "verified"
    assert result.admission_receipt_hash == proof.content_sha256()
    assert result == admit(row, trace, proof)
    assert row.validity_badge == "unverified"
    other = Evidence.model_validate(data | {"load_sharing_model": "other"})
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
    result = admit(row, trace, Evidence.model_validate(data))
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
    assert admit(row, trace, Evidence.model_validate(data)).validity_badge == "verified"


def test_joint_and_refinement_gates() -> None:
    row, trace, data = inputs()
    data["bounds"] = ((0.1, 1.0), (-1.0, 1.0))
    result = admit(row, trace, Evidence.model_validate(data))
    assert result.limiting_constraint == "frame[0].joint_limit"
    data["halving"]["strain_change"] = 0.0201
    assert (
        admit(row, trace, Evidence.model_validate(data)).limiting_constraint
        == "timestep_halving"
    )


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
        admit(row, trace, Evidence.model_validate(data))


def test_no_promotion_with_contradictory_reported_contact() -> None:
    row, trace, data = inputs()
    reported = AchievedParams(achieved_chs_mph=100.0, min_right_cop_margin_m=-0.01)
    row = row.model_copy(update={"achieved_params": reported})
    data["record_hash"] = row.content_sha256()
    result = admit(row, trace, Evidence.model_validate(data))
    assert result.limiting_constraint == "reported_contact"
    assert result.admission_receipt_hash is None
