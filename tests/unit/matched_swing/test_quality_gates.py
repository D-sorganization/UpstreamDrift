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
        replace(body, marker_rms_m=0.031, joint_angles_rad={"hip": 0.95}),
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


@pytest.mark.parametrize(
    "value", [True, np.bool_(True), np.nan, np.inf, -np.inf, 10**400]
)
def test_invalid_scalars(value: Any) -> None:

    with pytest.raises(q.QualityGateError) as err:
        q.evaluate_body_ik_gate(
            q.BodyIkGateInput(value, 0.02, 0.03, {"hip": 0.0}, {"hip": (-1.0, 1.0)})
        )
    assert err.value.code in {"BOOL_NOT_NUMERIC", "NON_FINITE_VALUE"}
