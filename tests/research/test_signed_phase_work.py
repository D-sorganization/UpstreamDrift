"""Independent checks of fixed-state work on synthetic two-arm motion."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from scripts.research.proximal_distal_energy import two_arm_closed_loop as arm
from scripts.research.proximal_distal_energy.forward_two_arm import (
    ForwardTwoArmConfig,
    ForwardTwoArmTrace,
    constant_control,
    rollout_forward_two_arm,
)

pytestmark = [pytest.mark.unit, pytest.mark.scientific]


@pytest.fixture
def motion() -> tuple[ForwardTwoArmTrace, arm.TwoArmParams]:
    params = arm.TwoArmParams.publication_default()
    q = params.consistent_configuration(np.array([0.0, -0.50]), 0.16)
    return rollout_forward_two_arm(
        q,
        np.zeros(7),
        constant_control(arm.TwoArmControl(18, 6, -2.5, 16, 5, 1.5)),
        params,
        ForwardTwoArmConfig(duration_s=0.01, step_s=0.0002),
    ), params


@pytest.mark.parametrize(
    "drift,control,expected",
    [
        ([3, 3], [-2, -2], (300, -200)),
        ([-1, -1], [4, 4], (-100 / 3, 400 / 3)),
        ([3, 3], [-2.1, -2.1], None),
        ([0, 0], [0, 0], None),
        ([10, -9], [0, 0], None),
        ([-4, -4], [1, 1], (400 / 3, -100 / 3)),
    ],
)
def test_signed_percentages(
    drift: list[float], control: list[float], expected: tuple[float, float] | None
) -> None:
    from src.shared.python.biomechanics.drift_control_transfer import phase_shares

    shares = phase_shares(np.array([0.0, 1.0]), np.array(drift), np.array(control))
    if expected is None:
        assert shares is None
    else:
        assert shares == pytest.approx(expected)


def test_segment_closure_and_one_combined_grip(
    motion: tuple[ForwardTwoArmTrace, arm.TwoArmParams],
) -> None:
    from scripts.research.signed_phase_work import export_phase

    trace, params = motion
    report = export_phase(trace.time, trace.q, trace.qdot, trace.controls, params)
    json.dumps(report, allow_nan=False)
    assert "closed" in report["grip_loop"]
    assert "rigid" in report["shaft_spring"]
    assert report["max_segment_error_j"] < 1e-5
    assert report["max_power_error_w"] < 1e-6
    assert set(report["interfaces"]) == {
        "right_shoulder",
        "left_shoulder",
        "right_elbow",
        "left_elbow",
        "hands_club",
    }
    club = report["interfaces"]["hands_club"]
    assert club["total"]["couple_power_w"] == pytest.approx(-trace.qdot[:, 6])
    assert club["drift"]["couple_power_w"] == pytest.approx(np.zeros(len(trace.time)))
    v = trace.qdot[-1]
    energy = (
        params.club_mass_kg
        * (v[4:6] @ v[4:6] / 2 + params.gravity_m_s2 * (trace.q[-1, 5] - trace.q[0, 5]))
        + params.club_inertia_kg_m2 * v[6] ** 2 / 2
    )
    assert club["total"]["work_j"][-1] == pytest.approx(energy, abs=1e-5)
    assert abs(club["drift"]["work_j"][-1]) > 1e-6


def test_wrong_drift_rejected_even_when_split_closes(
    motion: tuple[ForwardTwoArmTrace, arm.TwoArmParams], monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.research.signed_phase_work import export_phase

    trace, params = motion
    wrong = arm.TwoArmControl(right_shoulder_nm=1)
    monkeypatch.setattr(arm.TwoArmControl, "zero", staticmethod(lambda: wrong))
    with pytest.raises(ValueError, match="zero-command"):
        export_phase(trace.time, trace.q, trace.qdot, trace.controls, params)


def test_wrong_clock_fails_energy_check(
    motion: tuple[ForwardTwoArmTrace, arm.TwoArmParams],
) -> None:
    from scripts.research.signed_phase_work import export_phase

    trace, params = motion
    with pytest.raises(ValueError, match="segment energy"):
        export_phase(trace.time * 2, trace.q, trace.qdot, trace.controls, params)


def test_wrong_grip_power_rejected(
    motion: tuple[ForwardTwoArmTrace, arm.TwoArmParams], monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.research.signed_phase_work import export_phase

    trace, params = motion
    original = arm.contact_wrench

    def shifted(*args: np.ndarray) -> arm.ContactWrench:
        result = original(*args)
        return replace(result, moment_about_center_nm=result.moment_about_center_nm + 1)

    monkeypatch.setattr(arm, "contact_wrench", shifted)
    with pytest.raises(ValueError, match="power"):
        export_phase(trace.time, trace.q, trace.qdot, trace.controls, params)


def test_corrupt_elbow_drift_cannot_hide_in_residual(
    motion: tuple[ForwardTwoArmTrace, arm.TwoArmParams], monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts.research.signed_phase_work import export_phase

    trace, params = motion
    tr = arm.two_arm_joint_transfer_trajectory(
        trace.time, trace.q, trace.qdot, trace.controls, params
    )
    tr.force_drift[:, 1, 0] += 1
    tr.force_control[:, 1, 0] -= 1
    monkeypatch.setattr(arm, "two_arm_joint_transfer_trajectory", lambda *args: tr)
    with pytest.raises(ValueError, match="zero-command"):
        export_phase(trace.time, trace.q, trace.qdot, trace.controls, params)


def test_reversed_unsigned_time_rejected() -> None:
    from src.shared.python.biomechanics.drift_control_transfer import phase_shares

    with pytest.raises(ValueError, match="increasing"):
        phase_shares(np.array([2, 1], dtype=np.uint8), np.ones(2), np.zeros(2))


def test_phase_shares_weight_nonuniform_intervals() -> None:
    from src.shared.python.biomechanics.drift_control_transfer import phase_shares

    # 1 J in the first interval and 3 J in the second, despite equal peak power.
    shares = phase_shares(
        np.array([0.0, 1.0, 4.0]), np.array([2, 0, 0]), np.array([0, 0, 2])
    )
    assert shares == pytest.approx((25, 75))
