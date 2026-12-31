"""Closed-form MuJoCo checks for paired torque-pulse sensitivity (#17551).

Every model here is weightless with constant inertia, so the
impact speed, impact time and sensitivity have exact answers to compare with.
"""

from __future__ import annotations

import dataclasses
from typing import Any
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.mujoco_humanoid_golf.torque_pulse_sensitivity import (  # noqa: E501
    PRESET_PULSE_THRESHOLDS,
    BaselineSnapshot,
    ImpactPlaneSpec,
    MarginMode,
    PulseControlMode,
    PulseProtocol,
    PulseRolloutOutcome,
    SensitivityResult,
    SensitivityStatus,
    mujoco_paired_centered_sensitivity,
    paired_centered_sensitivity,
)
from src.engines.physics_engines.mujoco.python.perturbation.analyzer import (
    MuJoCoPerturbationAnalyzer,
)

pytestmark = pytest.mark.unit

RADIUS_M = 0.5
OMEGA = 4.0  # rad/s, so the clubhead moves at 2 m/s


def _pendulum(
    actuator: str = '<motor joint="swing"/>',
    *,
    timestep: float = 0.002,
    head: str = "",
    joint: str = "",
) -> mujoco.MjModel:
    """Weightless rod turning about y; the clubhead frame sits RADIUS_M out."""
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco>
      <option gravity="0 0 0" timestep="{timestep}"/>
      <worldbody>
        <body name="club" pos="0 0 1">
          <joint name="swing" type="hinge" axis="0 1 0" {joint}/>
          <geom type="capsule" size="0.03" fromto="0 0 0 0.5 0 0" mass="1"/>
          <body name="clubhead" pos="{RADIUS_M} 0 0">{head}</body>
        </body>
      </worldbody>
      <actuator>{actuator}</actuator>
    </mujoco>""")


def _inertia(model: mujoco.MjModel) -> float:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return float(data.qM[0])


def _run(model: mujoco.MjModel, *, ctrl0: float = 0.0, **kw: Any) -> SensitivityResult:
    protocol: dict[str, Any] = {
        "joint_index": 0,
        "pulse_time": 0.05,
        "pulse_width": 0.02,
        "pulse_amplitude": 0.5,
        "control_mode": PulseControlMode.OPEN_LOOP_REPLAY,
        "margin_mode": MarginMode.FULL_CAPACITY,
        "thresholds": PRESET_PULSE_THRESHOLDS,
    }
    return mujoco_paired_centered_sensitivity(
        model,
        qpos0=np.array([0.0]),
        qvel0=np.array([OMEGA]),
        ctrl0=np.array([ctrl0]),
        protocol=PulseProtocol(**(protocol | kw)),
        impact_plane=ImpactPlaneSpec("clubhead", 0, 0.0, 1.0),
    )


def test_impact_speed_is_linear_speed_at_the_analytic_crossing() -> None:
    """A quarter turn at 4 rad/s and 0.5 m arrives at 2 m/s after pi/8 s."""
    out = _run(_pendulum(), pulse_amplitude=0.0).plus
    assert out.club_speed_at_impact == pytest.approx(OMEGA * RADIUS_M, rel=1e-5)
    assert out.impact_time == pytest.approx(np.pi / (2 * OMEGA), abs=1e-6)


def test_speed_belongs_to_the_body_origin_that_crosses_the_plane() -> None:
    """An offset head mass moves the centre of mass, not the tracked point."""
    head = '<geom type="sphere" size="0.02" pos="0.2 0 0" mass="0.3"/>'
    out = _run(_pendulum(head=head), pulse_amplitude=0.0).plus
    assert out.club_speed_at_impact == pytest.approx(OMEGA * RADIUS_M, rel=1e-5)


@pytest.mark.parametrize("timestep", [0.002, 0.001, 0.0005, 0.003])
def test_sensitivity_matches_impulse_over_inertia_at_any_step(timestep: float) -> None:
    """S = r * width / I, including steps that do not divide the pulse."""
    model = _pendulum(timestep=timestep)
    result = _run(model)
    assert result.status is SensitivityStatus.OK
    expected = RADIUS_M * 0.02 / _inertia(model)
    assert result.sensitivity == pytest.approx(expected, rel=1e-4)


def test_pulse_shorter_than_one_step_keeps_its_impulse() -> None:
    model = _pendulum()
    result = _run(model, pulse_time=0.0505, pulse_width=0.0005)
    expected = RADIUS_M * 0.0005 / _inertia(model)
    assert result.sensitivity == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("mode", list(MarginMode))
def test_unlimited_actuator_delivers_the_whole_pulse(mode: MarginMode) -> None:
    """MuJoCo reports ctrlrange [0, 0] when an actuator has no limit."""
    model = _pendulum()
    assert not model.actuator_ctrllimited[0]
    result = _run(model, margin_mode=mode)
    assert (result.plus.applied_pulse, result.minus.applied_pulse) == (0.5, -0.5)
    assert result.sensitivity == pytest.approx(
        RADIUS_M * 0.02 / _inertia(model), rel=1e-4
    )


@pytest.mark.parametrize(
    ("actuator", "joint"),
    [
        ('<motor joint="swing" ctrllimited="true" ctrlrange="-1 1"/>', ""),
        ('<motor joint="swing" forcelimited="true" forcerange="-1 1"/>', ""),
        (
            '<motor joint="swing"/>',
            'actuatorfrclimited="true" actuatorfrcrange="-1 1"',
        ),
    ],
)
def test_margin_divides_by_the_torque_the_limit_allowed(
    actuator: str, joint: str
) -> None:
    """With 0.8 of 1 N m in use, +0.5 delivers only +0.2 and -0.5 all of it."""
    model = _pendulum(actuator, joint=joint)
    result = _run(model, ctrl0=0.8, margin_mode=MarginMode.AVAILABLE_MARGIN)
    assert result.plus.applied_pulse == pytest.approx(0.2)
    assert result.minus.applied_pulse == pytest.approx(-0.5)
    # Same slope as a small two-sided pulse, up to the one-sided curvature term.
    # Dividing by the commanded 1.0 instead of 0.7 would be 30% low.
    small = _run(model, ctrl0=0.8, pulse_amplitude=0.05)
    assert result.sensitivity == pytest.approx(small.sensitivity, rel=1e-2)
    with pytest.raises(ValueError, match="AVAILABLE_MARGIN"):
        _run(model, ctrl0=0.8, margin_mode=MarginMode.FULL_CAPACITY)


def test_locked_actuator_reports_no_margin() -> None:
    model = _pendulum(
        '<motor joint="swing" forcelimited="true" forcerange="0 1e-300"/>'
    )
    result = _run(model, margin_mode=MarginMode.AVAILABLE_MARGIN)
    assert result.status is SensitivityStatus.NO_AVAILABLE_MARGIN
    assert result.sensitivity is None


@pytest.mark.parametrize("gear", [100.0, -10.0])
def test_amplitude_is_joint_torque_whatever_the_gear(gear: float) -> None:
    model = _pendulum(f'<motor joint="swing" gear="{gear}"/>')
    result = _run(model)
    assert result.sensitivity == pytest.approx(
        RADIUS_M * 0.02 / _inertia(model), rel=1e-4
    )


def test_position_servo_is_refused() -> None:
    """A servo target is not a torque, and its force would fight the pulse."""
    with pytest.raises(ValueError, match="torque motor"):
        _run(_pendulum('<position joint="swing" kp="50"/>'))


def _slider(timestep: float) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(f"""
    <mujoco><option gravity="0 0 0" timestep="{timestep}"/><worldbody>
      <body name="clubhead"><joint name="x" type="slide" axis="1 0 0"/>
        <geom size="0.1" mass="1"/></body>
    </worldbody><actuator><motor joint="x"/></actuator></mujoco>""")


@pytest.mark.parametrize(
    ("start_steps", "expected"),
    [(-8, SensitivityStatus.OK), (0, SensitivityStatus.MISSING_IMPACT)],
)
def test_a_sample_exactly_on_the_plane(
    start_steps: int, expected: SensitivityStatus
) -> None:
    """Landing on the plane is an impact; starting on it and leaving is not."""
    dt = 2.0**-7
    result = mujoco_paired_centered_sensitivity(
        _slider(dt),
        qpos0=np.array([start_steps * dt]),
        qvel0=np.array([1.0]),
        ctrl0=np.array([0.0]),
        protocol=PulseProtocol(
            0,
            0.0,
            dt,
            0.0,
            PulseControlMode.OPEN_LOOP_REPLAY,
            MarginMode.FULL_CAPACITY,
            PRESET_PULSE_THRESHOLDS,
        ),
        impact_plane=ImpactPlaneSpec("clubhead", 0, 0.0, 0.25),
    )
    assert result.status is expected
    if expected is SensitivityStatus.OK:
        assert result.plus.impact_time == 8 * dt
        assert result.plus.club_speed_at_impact == 1.0


def _with_sensitivity(value: float) -> SensitivityResult:
    result = paired_centered_sensitivity(
        rollout=lambda p: PulseRolloutOutcome(SensitivityStatus.OK, 0.2, 10.0, False),
        protocol=PulseProtocol(
            0,
            0.0,
            0.01,
            0.5,
            PulseControlMode.OPEN_LOOP_REPLAY,
            MarginMode.FULL_CAPACITY,
            PRESET_PULSE_THRESHOLDS,
        ),
    )
    return dataclasses.replace(result, sensitivity=value)


def test_convergence_is_relative_to_the_sensitivity() -> None:
    """Typical values near 0.03 must not pass a 5% test when they differ 50%."""
    assert not _with_sensitivity(0.03).is_converged_against(_with_sensitivity(0.02))
    assert not _with_sensitivity(0.03).is_converged_against(_with_sensitivity(-0.03))
    assert _with_sensitivity(0.030).is_converged_against(_with_sensitivity(0.0295))
    assert _with_sensitivity(0.0).is_converged_against(_with_sensitivity(1e-12))


def test_real_swing_needs_its_preregistration_before_any_rollout() -> None:
    """The analyzer entry point enforces the same gate as the paired driver."""
    analyzer = MuJoCoPerturbationAnalyzer()
    asked: list[str] = []

    def approve(commit: str) -> bool:
        asked.append(commit)
        return True

    kwargs: dict[str, Any] = {
        "qpos0": np.zeros(2),
        "qvel0": np.zeros(2),
        "ctrl0": np.zeros(2),
        "protocol": _with_sensitivity(0.0).protocol,
        "impact_plane": ImpactPlaneSpec("link2", 0, 0.0, 0.05),
    }
    with (
        patch.object(mujoco, "mj_step") as step,
        pytest.raises(ValueError, match="ancestor"),
    ):
        analyzer.paired_torque_pulse_sensitivity(
            **kwargs, real_swing_ancestor_check=lambda _commit: False
        )
    step.assert_not_called()
    analyzer.paired_torque_pulse_sensitivity(
        **kwargs, real_swing_ancestor_check=approve
    )
    assert asked == [PRESET_PULSE_THRESHOLDS.preregistration_commit]


def test_snapshot_restores_actuator_activation() -> None:
    model = _pendulum(
        '<general joint="swing" dyntype="integrator" gainprm="1" biastype="none"/>'
    )
    data = mujoco.MjData(model)
    data.act[:] = 0.4
    snapshot = BaselineSnapshot.capture(data)
    data.act[:] = 3.0
    snapshot.restore(model, data)
    np.testing.assert_array_equal(data.act, [0.4])
