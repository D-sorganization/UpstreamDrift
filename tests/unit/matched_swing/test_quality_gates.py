"""Independent suppression and numerical boundary tests for WP5."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from src.shared.python.matched_swing import quality_gates as q

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("contact", [np.bool_(True), np.bool_(False)])
def test_numpy_contact(contact: np.bool_) -> None:
    fd = q.ForwardDynamicsGateInput(0.008, 0.012, 0.018, contact, 0.0, 0.2, 12.0, 6.5)
    assert q.evaluate_fd_gate(fd, "optical_p17_p24_v1").passed is bool(contact)


@pytest.mark.parametrize("contact", ["yes", 1, None])
def test_invalid_contact(contact: Any) -> None:
    fd = q.ForwardDynamicsGateInput(0.008, 0.012, 0.018, contact, 0.0, 0.2, 12.0, 6.5)
    with pytest.raises(q.QualityGateError, match="contact_plausible"):
        q.evaluate_fd_gate(fd, "optical_p17_p24_v1")


def test_profiles() -> None:
    assert q.get_fd_thresholds("optical_p17_p24_v1").max_residual_force_n == 25
    assert q.get_fd_thresholds("multimodal_p17_p24_v1").max_residual_force_n == 40


def test_independent_suppression() -> None:
    body = q.BodyIkGateInput(0.012, 0.028, 0.04, {"hip": 0.25}, {"hip": (-0.7, 0.7)})
    club = q.EstimatedClubGateInput(
        "dual_hand_nominal_7iron", "ESTIMATED", 4.2, 0.65, 39.4, 40.0
    )
    fd = q.ForwardDynamicsGateInput(0.008, 0.012, 0.018, True, 0.0, 0.2, 12.0, 6.5)

    def run(
        b: q.BodyIkGateInput = body,
        c: q.EstimatedClubGateInput = club,
        f: q.ForwardDynamicsGateInput = fd,
    ) -> q.QualityGateReport:
        return q.evaluate_all_quality_gates(
            b,
            c,
            f,
            modality_version="optical_p17_p24_v1",
            body_output=1,
            club_output=2,
            fd_output=3,
        )

    assert run().all_passed
    incomplete = run(replace(body, rom_limits_rad={"hip": (-0.7, 0.7), "knee": (0, 2)}))
    assert incomplete.body_ik.reasons == ("IK_ANGLE_MISSING:knee",)
    assert incomplete.outputs == q.SuppressedOutputs(None, 2, 3)
    report = run(
        replace(
            body, marker_rms_m=0.031, marker_max_m=0.044, joint_angles_rad={"hip": 0.95}
        ),
        f=replace(fd, energy_drift_ratio=0.09, contact_plausible=False),
    )
    assert report.outputs == q.SuppressedOutputs(None, 2, None)
    assert report.body_ik.reasons == ("IK_MARKER_RMS_EXCEEDED", "IK_ROM_VIOLATION:hip")
    assert report.forward_dynamics.reasons == (
        "FD_ENERGY_DRIFT_EXCEEDED",
        "FD_CONTACT_IMPLAUSIBLE",
    )
    bad = replace(
        club,
        label="OBSERVED",
        impact_timing_offset_ms=10.5,
        club_path_deg=0.0,
        attack_angle_deg=-4.2,
    )
    report = run(c=bad)
    assert report.outputs == q.SuppressedOutputs(1, None, 3)
    assert set(report.estimated_club.reasons) == {
        "CLUB_LABEL_NOT_ESTIMATED",
        "CLUB_TIMING_WINDOW_EXCEEDED",
        "CLUB_PATH_MUST_BE_UNREPORTED",
        "CLUB_AOA_MUST_BE_UNREPORTED",
    }
    assert not run(f=replace(fd, replay_joint_rms_rad=0.04)).forward_dynamics.passed
    assert not run(b=replace(body, rom_limits_rad={})).body_ik.passed
    assert not run(b=replace(body, joint_rms_rad=0.09)).body_ik.passed
    assert not run(c=replace(club, estimated_club_speed_mps=38.0)).estimated_club.passed
    assert not run(
        c=replace(club, impact_timing_sensitivity_mps=1.51)
    ).estimated_club.passed
    mid = replace(fd, residual_force_rms_n=32.0)
    assert not run(f=mid).forward_dynamics.passed
    assert q.evaluate_fd_gate(mid, "multimodal_p17_p24_v1").passed
    with pytest.raises(q.QualityGateError, match="modality"):
        q.get_fd_thresholds("unknown")
    with pytest.raises(q.QualityGateError):
        q.evaluate_body_ik_gate(body, q.BodyIkThresholds(max_marker_rms_m=-0.01))
    cyc: dict[str, object] = {}
    cyc["self"] = cyc
    with pytest.raises(q.QualityGateError):
        q.validate_metadata_payload(cyc)


def test_stage_input_type_guards() -> None:
    """F-01: missing or wrong-type stage evidence raises a typed error."""
    body = q.BodyIkGateInput(0.012, 0.028, 0.04, {"hip": 0.25}, {"hip": (-0.7, 0.7)})
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_body_ik_gate(None)  # type: ignore[arg-type]
    assert err.value.code == "INVALID_STAGE_INPUT"
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_body_ik_gate(body, "ik_v1")  # type: ignore[arg-type]
    assert err.value.code == "INVALID_STAGE_INPUT"
    club = q.EstimatedClubGateInput(
        "dual_hand_nominal_7iron", "ESTIMATED", 4.2, 0.65, 39.4, 40.0
    )
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_estimated_club_gate(club, object())  # type: ignore[arg-type]
    assert err.value.code == "INVALID_STAGE_INPUT"
    fd = q.ForwardDynamicsGateInput(0.008, 0.012, 0.018, True, 0.0, 0.2, 12.0, 6.5)
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_fd_gate(None, "optical_p17_p24_v1")  # type: ignore[arg-type]
    assert err.value.code == "INVALID_STAGE_INPUT"
    with pytest.raises(q.QualityGateError):
        q.evaluate_fd_gate(fd, 3)  # type: ignore[arg-type]


def test_missing_optional_stage_is_unavailable_not_crash() -> None:
    """F-01: absent stage evidence is an explicit unavailable decision."""
    report = q.evaluate_all_quality_gates(
        None,
        None,
        None,
        modality_version="optical_p17_p24_v1",
        body_output=1,
        club_output=2,
        fd_output=3,
    )
    assert not report.all_passed
    assert report.body_ik.status == "unavailable"
    assert report.estimated_club.status == "unavailable"
    assert report.forward_dynamics.status == "unavailable"
    assert report.outputs == q.SuppressedOutputs(None, None, None)


def test_body_ik_rejects_max_below_rms() -> None:
    """F-02: L_inf >= RMS for any marker set, so max < rms is impossible."""
    bad = q.BodyIkGateInput(0.012, 0.004, 0.03, {"hip": 0.1}, {"hip": (-0.5, 0.5)})
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_body_ik_gate(bad)
    assert err.value.code == "PHYSICAL_INVARIANT_VIOLATION"


def test_decision_status_and_metric_checks() -> None:
    """F-03: decisions carry a status and per-metric provenance."""
    decision = q.evaluate_body_ik_gate(
        q.BodyIkGateInput(0.031, 0.040, 0.04, {"hip": 0.25}, {"hip": (-0.7, 0.7)})
    )
    assert decision.status == "failed"
    assert decision.passed is False
    check = next(c for c in decision.checks if c.name == "marker_rms_m")
    assert check.measured == pytest.approx(0.031)
    assert check.threshold == pytest.approx(0.020)
    assert check.unit == "m"
    assert check.passed is False
    ok = q.evaluate_body_ik_gate(
        q.BodyIkGateInput(0.012, 0.028, 0.04, {"hip": 0.25}, {"hip": (-0.7, 0.7)})
    )
    assert ok.status == "passed"
    assert ok.passed is True


@pytest.mark.parametrize("bad_depth", [True, False, 0, -2, 1.5, "8"])
def test_validate_metadata_payload_rejects_invalid_max_depth(bad_depth: Any) -> None:
    """F-04: max_depth must be a strictly positive non-bool int."""
    with pytest.raises(q.QualityGateError) as err:
        q.validate_metadata_payload({"a": 1}, max_depth=bad_depth)
    assert err.value.code == "INVALID_MAX_DEPTH"


def test_validate_metadata_payload_inspects_set_containers() -> None:
    """F-04: set/frozenset containers are traversed, not treated as leaves."""
    with pytest.raises(q.QualityGateError):
        q.validate_metadata_payload({"bad_set": {float("nan")}})
    with pytest.raises(q.QualityGateError):
        q.validate_metadata_payload({"a": [{1}]}, max_depth=2)


def test_estimated_club_rejects_unvalidated_evidence() -> None:
    """F-05: spline_model type, optional floats and speeds are all validated."""
    club = q.EstimatedClubGateInput(
        "dual_hand_nominal_7iron", "ESTIMATED", 4.2, 0.65, 39.4, 40.0
    )
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_estimated_club_gate(replace(club, spline_model=123))  # type: ignore[arg-type]
    assert err.value.code == "INVALID_SPLINE_MODEL"
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_estimated_club_gate(replace(club, club_path_deg=float("nan")))
    assert err.value.code == "NON_FINITE_VALUE"
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_estimated_club_gate(replace(club, attack_angle_deg=True))  # type: ignore[arg-type]
    assert err.value.code == "BOOL_NOT_NUMERIC"
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_estimated_club_gate(replace(club, estimated_club_speed_mps=0.0))
    assert err.value.code == "INVALID_PHYSICAL_VALUE"
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_estimated_club_gate(
            replace(club, launch_monitor_club_speed_mps=-1.0)
        )
    assert err.value.code in {"NEGATIVE_MAGNITUDE", "INVALID_PHYSICAL_VALUE"}


def test_fd_grf_tolerance_is_versioned_threshold() -> None:
    """F-06: the normal-GRF lower bound lives in the threshold profile."""
    t = q.get_fd_thresholds("optical_p17_p24_v1")
    assert t.min_normal_grf_n_tolerance == pytest.approx(-1e-6)
    decision = q.evaluate_fd_gate(
        q.ForwardDynamicsGateInput(0.008, 0.012, 0.018, True, -2e-6, 0.2, 12.0, 6.5),
        "optical_p17_p24_v1",
    )
    assert decision.status == "failed"
    assert "FD_CONTACT_IMPLAUSIBLE" in decision.reasons
    check = next(c for c in decision.checks if c.name == "min_normal_grf_n")
    assert check.threshold == pytest.approx(-1e-6)
    assert check.passed is False


def test_all_gates_accept_threshold_overrides() -> None:
    """F-07: callers can override stage thresholds and keep version provenance."""
    report = q.evaluate_all_quality_gates(
        q.BodyIkGateInput(0.012, 0.028, 0.04, {"hip": 0.25}, {"hip": (-0.7, 0.7)}),
        q.EstimatedClubGateInput(
            "dual_hand_nominal_7iron", "ESTIMATED", 4.2, 0.65, 39.4, 40.0
        ),
        q.ForwardDynamicsGateInput(0.008, 0.012, 0.018, True, 0.0, 0.2, 12.0, 6.5),
        modality_version="optical_p17_p24_v1",
        body_output=1,
        club_output=2,
        fd_output=3,
        options=q.QualityGateOptions(
            metadata={"run": "override-check"},
            body_ik_thresholds=q.BodyIkThresholds(max_marker_rms_m=0.001),
            estimated_club_thresholds=q.EstimatedClubThresholds(
                max_speed_error_mps=0.001
            ),
        ),
    )
    assert not report.body_ik.passed
    assert not report.estimated_club.passed
    assert report.forward_dynamics.passed
    assert report.body_ik.threshold_version == "ik_v1"
    assert report.estimated_club.threshold_version == "club_v1"


def test_quality_gate_options_validation_and_docstrings() -> None:
    """Invalid options container or nested thresholds/metadata fail with typed errors."""
    assert isinstance(q.GateDecision.passed.__doc__, str)
    assert q.GateDecision.passed.__doc__.strip()

    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_all_quality_gates(
            None,
            None,
            None,
            modality_version="optical_p17_p24_v1",
            body_output=1,
            club_output=2,
            fd_output=3,
            options={"metadata": {}},  # type: ignore[arg-type]
        )
    assert err.value.code == "INVALID_STAGE_INPUT"

    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_all_quality_gates(
            None,
            None,
            None,
            modality_version="optical_p17_p24_v1",
            body_output=1,
            club_output=2,
            fd_output=3,
            options=q.QualityGateOptions(
                body_ik_thresholds=None,  # type: ignore[arg-type]
            ),
        )
    assert err.value.code == "INVALID_STAGE_INPUT"

    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_all_quality_gates(
            None,
            None,
            None,
            modality_version="optical_p17_p24_v1",
            body_output=1,
            club_output=2,
            fd_output=3,
            options=q.QualityGateOptions(
                estimated_club_thresholds="bad",  # type: ignore[arg-type]
            ),
        )
    assert err.value.code == "INVALID_STAGE_INPUT"

    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_all_quality_gates(
            None,
            None,
            None,
            modality_version="optical_p17_p24_v1",
            body_output=1,
            club_output=2,
            fd_output=3,
            options=q.QualityGateOptions(metadata={"bad": float("nan")}),
        )
    assert err.value.code == "INVALID_METADATA_PAYLOAD"


def test_optional_float_fields_are_validated() -> None:
    """F-08: float | None fields go through the numeric guard, not a type skip."""
    club = q.EstimatedClubGateInput(
        "dual_hand_nominal_7iron",
        "ESTIMATED",
        4.2,
        0.65,
        39.4,
        40.0,
        club_path_deg=True,  # type: ignore[arg-type]
    )
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_estimated_club_gate(club)
    assert err.value.code == "BOOL_NOT_NUMERIC"


@pytest.mark.parametrize(
    "value", [True, np.bool_(True), np.nan, np.inf, -np.inf, 10**400]
)
def test_invalid_scalars(value: Any) -> None:
    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_body_ik_gate(
            q.BodyIkGateInput(value, 0.02, 0.03, {"hip": 0.0}, {"hip": (-1.0, 1.0)})
        )
    assert err.value.code in {"BOOL_NOT_NUMERIC", "NON_FINITE_VALUE"}


_VALID_STAGES: dict[str, Any] = {
    "body_ik": q.BodyIkGateInput(
        0.012, 0.028, 0.04, {"hip": 0.25}, {"hip": (-0.7, 0.7)}
    ),
    "estimated_club": q.EstimatedClubGateInput(
        "dual_hand_nominal_7iron", "ESTIMATED", 4.2, 0.65, 39.4, 40.0
    ),
    "forward_dynamics": q.ForwardDynamicsGateInput(
        0.008, 0.012, 0.018, True, 0.0, 0.2, 12.0, 6.5
    ),
}


def _evaluate_stage(stage: str, inp: Any) -> q.GateDecision:
    if stage == "body_ik":
        return q.evaluate_body_ik_gate(inp)
    if stage == "estimated_club":
        return q.evaluate_estimated_club_gate(inp)
    return q.evaluate_fd_gate(inp, "optical_p17_p24_v1")


@pytest.mark.parametrize(
    ("stage", "field"),
    [
        ("body_ik", "marker_rms_m"),
        ("body_ik", "marker_max_m"),
        ("body_ik", "joint_rms_rad"),
        ("estimated_club", "impact_timing_offset_ms"),
        ("estimated_club", "impact_timing_sensitivity_mps"),
        ("estimated_club", "estimated_club_speed_mps"),
        ("estimated_club", "launch_monitor_club_speed_mps"),
        ("forward_dynamics", "energy_drift_ratio"),
        ("forward_dynamics", "momentum_error_ratio"),
        ("forward_dynamics", "replay_joint_rms_rad"),
        ("forward_dynamics", "min_normal_grf_n"),
        ("forward_dynamics", "max_friction_cone_excess_n"),
        ("forward_dynamics", "residual_force_rms_n"),
        ("forward_dynamics", "residual_moment_rms_nm"),
    ],
)
def test_missing_required_measurement_raises_typed_error(
    stage: str, field: str
) -> None:
    """A required measurement set to None names the field in a typed error."""
    with pytest.raises(q.QualityGateError, match=field) as err:
        _evaluate_stage(stage, replace(_VALID_STAGES[stage], **{field: None}))
    assert err.value.code == "INVALID_TYPE"


def test_unreported_club_angles_are_not_missing_measurements() -> None:
    """Path and attack angle are the only measurements that may be None."""
    decision = _evaluate_stage("estimated_club", _VALID_STAGES["estimated_club"])
    assert decision.passed
    assert not {"club_path_deg", "attack_angle_deg"} & set(decision.metrics)
