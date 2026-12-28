"""Failing-first acceptance tests for paired torque-pulse sensitivity (#17551)."""

from __future__ import annotations

import hashlib
import json

import mujoco
import numpy as np
import pytest
from mujoco_humanoid_golf.counterfactuals import (
    PRESET_PULSE_THRESHOLDS,
    BaselineSnapshot,
    ImpactPlaneSpec,
    MarginMode,
    MissingImpactPolicy,
    PulseControlMode,
    PulseProtocol,
    PulseRolloutOutcome,
    SensitivityStatus,
    load_pulse_thresholds,
    paired_centered_sensitivity,
)
from mujoco_humanoid_golf.counterfactuals import (
    mujoco_paired_centered_sensitivity,
)

pytestmark = pytest.mark.unit

PENDULUM_XML = """
<mujoco>
  <option gravity="0 0 -9.80665" timestep="0.002"/>
  <worldbody>
    <body name="club" pos="0 0 1">
      <joint name="swing" type="hinge" axis="0 1 0"/>
      <geom type="capsule" size="0.03" fromto="0 0 0 0.5 0 0" mass="1"/>
      <body name="clubhead" pos="0.5 0 0"/>
    </body>
  </worldbody>
  <actuator><motor joint="swing" gear="1"/></actuator>
</mujoco>
"""


def _protocol(**kw):
    base = {
        "joint_index": 0,
        "pulse_time": 0.05,
        "pulse_width": 0.01,
        "pulse_amplitude": 0.5,
        "control_mode": PulseControlMode.OPEN_LOOP_REPLAY,
        "margin_mode": MarginMode.FULL_CAPACITY,
        "thresholds": PRESET_PULSE_THRESHOLDS,
    }
    base.update(kw)
    return PulseProtocol(**base)


def _linear_rollout(speed=10.0, contact=False, impact=True):
    """Fake rollout: impact club speed shifts linearly with pulse impulse."""

    def rollout(pulse: float) -> PulseRolloutOutcome:
        if not impact:
            return PulseRolloutOutcome(
                status=SensitivityStatus.MISSING_IMPACT,
                impact_time=None,
                club_speed_at_impact=None,
                contact_switch=contact,
            )
        return PulseRolloutOutcome(
            status=SensitivityStatus.OK,
            impact_time=0.2,
            club_speed_at_impact=speed + 2.0 * pulse,
            contact_switch=contact,
        )

    return rollout


def test_zero_pulse_identity():
    result = paired_centered_sensitivity(
        rollout=_linear_rollout(), protocol=_protocol(pulse_amplitude=0.0)
    )
    assert result.status is SensitivityStatus.OK
    assert result.sensitivity == pytest.approx(0.0)
    assert result.plus.club_speed_at_impact == result.minus.club_speed_at_impact


def test_centered_sensitivity_value():
    result = paired_centered_sensitivity(
        rollout=_linear_rollout(), protocol=_protocol()
    )
    assert result.sensitivity == pytest.approx(2.0)
    assert result.converged is None  # no finer pulse supplied


def test_reversed_execution_order_invariance():
    state = {"dirty": 0.0}

    def rollout(pulse: float) -> PulseRolloutOutcome:
        # Mutating shared state emulates an unrestored rollout; the paired
        # driver must hand each rollout a clean baseline regardless of order.
        speed = 10.0 + 2.0 * pulse + state["dirty"]
        state["dirty"] += 1.0
        return PulseRolloutOutcome(SensitivityStatus.OK, 0.2, speed, False)

    reset = lambda: state.__setitem__("dirty", 0.0)  # noqa: E731
    fwd = paired_centered_sensitivity(
        rollout=rollout,
        protocol=_protocol(),
        execution_order="plus_first",
        reset_state=reset,
    )
    rev = paired_centered_sensitivity(
        rollout=rollout,
        protocol=_protocol(),
        execution_order="minus_first",
        reset_state=reset,
    )
    # The fake is order-sensitive by construction, so equality here proves the
    # driver resets ``dirty`` via the restore hook before each rollout.
    assert fwd.sensitivity == pytest.approx(rev.sensitivity)
    assert fwd.plus.club_speed_at_impact == pytest.approx(rev.plus.club_speed_at_impact)


def test_missing_impact_typed_status_never_nan():
    # Default policy is explicit status (never NaN sensitivity).
    result = paired_centered_sensitivity(
        rollout=_linear_rollout(impact=False), protocol=_protocol()
    )
    assert result.status is SensitivityStatus.MISSING_IMPACT
    assert result.sensitivity is None


def test_missing_impact_raises_only_under_raise_policy():
    with pytest.raises(RuntimeError, match="missing_impact"):
        paired_centered_sensitivity(
            rollout=_linear_rollout(impact=False),
            protocol=_protocol(),
            missing_impact_policy=MissingImpactPolicy.RAISE,
        )


def test_contact_switch_excluded_explicitly():
    calls = {"n": 0}

    def rollout(pulse: float) -> PulseRolloutOutcome:
        calls["n"] += 1
        return PulseRolloutOutcome(SensitivityStatus.OK, 0.2, 10.0 + pulse, pulse > 0)

    result = paired_centered_sensitivity(rollout=rollout, protocol=_protocol())
    assert result.status is SensitivityStatus.CONTACT_SWITCH_EXCLUDED
    assert result.sensitivity is None


def test_convergence_under_halving():
    coarse = paired_centered_sensitivity(
        rollout=_linear_rollout(), protocol=_protocol()
    )
    fine = paired_centered_sensitivity(
        rollout=_linear_rollout(), protocol=_protocol(pulse_amplitude=0.25)
    )
    assert coarse.is_converged_against(fine) is True
    nonlinear = paired_centered_sensitivity(
        rollout=lambda p: PulseRolloutOutcome(
            SensitivityStatus.OK, 0.2, 10.0 + (5.0 if p > 0 else 1.0) * p, False
        ),
        protocol=_protocol(pulse_amplitude=0.25),
    )
    assert nonlinear.sensitivity == pytest.approx(3.0)
    assert coarse.is_converged_against(nonlinear) is False


@pytest.mark.parametrize(
    "kw",
    [
        {"pulse_width": 0.0},
        {"pulse_width": -0.01},
        {"pulse_amplitude": -1.0},
        {"pulse_amplitude": float("nan")},
        {"pulse_amplitude": float("inf")},
        {"pulse_time": float("nan")},
        {"pulse_time": True},
        {"joint_index": True},
        {"joint_index": -1},
        {"joint_index": 0.5},
    ],
)
def test_protocol_dbc_rejects_bad_inputs(kw):
    with pytest.raises((TypeError, ValueError)):
        _protocol(**kw)


@pytest.mark.parametrize("axis", [1.0, "1", True, -1, 3, None])
def test_impact_plane_rejects_non_int_axis(axis):
    with pytest.raises((TypeError, ValueError)):
        ImpactPlaneSpec("clubhead", axis, 0.0, 1.0)


def test_ok_outcome_rejects_negative_impact_time():
    with pytest.raises((TypeError, ValueError)):
        PulseRolloutOutcome(SensitivityStatus.OK, -0.1, 10.0, False)


def test_thresholds_digest_pinned(tmp_path):
    payload = {
        "convergence_tolerance": 1e-3,
        "preregistration_commit": "a" * 40,
        "ancestors": ["b" * 40],
    }
    path = tmp_path / "pulse_thresholds.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = load_pulse_thresholds(path, expected_sha256=digest)
    assert loaded.convergence_tolerance == pytest.approx(1e-3)
    with pytest.raises(ValueError, match="digest"):
        load_pulse_thresholds(path, expected_sha256="0" * 64)


def test_preregistration_ancestor_enforced_before_real_run():
    # Enforcing preregistration on a "real" (non-synthetic) run without proof
    # that the thresholds commit is an ancestor must fail closed.
    with pytest.raises(ValueError, match="ancestor"):
        paired_centered_sensitivity(
            rollout=_linear_rollout(),
            protocol=_protocol(),
            real_swing=True,
            require_preregistration_ancestor=lambda commit: False,
        )
    seen = []
    ok = paired_centered_sensitivity(
        rollout=_linear_rollout(),
        protocol=_protocol(),
        real_swing=True,
        require_preregistration_ancestor=lambda commit: seen.append(commit) or True,
    )
    assert ok.status is SensitivityStatus.OK
    assert seen == [PRESET_PULSE_THRESHOLDS.preregistration_commit]


def test_baseline_snapshot_restore_mujoco():
    model = mujoco.MjModel.from_xml_string(PENDULUM_XML)
    data = mujoco.MjData(model)
    data.qpos[:] = [0.3]
    data.qvel[:] = [1.5]
    data.ctrl[:] = [0.25]
    data.time = 0.7
    snap = BaselineSnapshot.capture(data)
    data.qpos[:] = [-1.0]
    data.qvel[:] = [0.0]
    data.ctrl[:] = [0.0]
    data.time = 9.0
    snap.restore(model, data)
    assert np.allclose(data.qpos, [0.3])
    assert np.allclose(data.qvel, [1.5])
    assert np.allclose(data.ctrl, [0.25])
    assert data.time == pytest.approx(0.7)


def test_mujoco_rollout_zero_pulse_and_order_invariance():
    model = mujoco.MjModel.from_xml_string(PENDULUM_XML)
    qpos0 = np.array([0.0])  # clubhead horizontal; gravity swings it across x=0
    qvel0 = np.array([0.0])
    ctrl0 = np.array([0.0])
    fwd = mujoco_paired_centered_sensitivity(
        model,
        qpos0=qpos0,
        qvel0=qvel0,
        ctrl0=ctrl0,
        protocol=_protocol(pulse_amplitude=0.0),
        impact_plane=ImpactPlaneSpec(
            club_body_name="clubhead",
            ball_plane_axis=0,
            ball_plane_position=0.0,
            horizon=1.0,
        ),
    )
    assert fwd.status is SensitivityStatus.OK
    assert fwd.sensitivity == pytest.approx(0.0, abs=1e-12)
    assert fwd.plus.impact_time is not None
    rev = mujoco_paired_centered_sensitivity(
        model,
        qpos0=qpos0,
        qvel0=qvel0,
        ctrl0=ctrl0,
        protocol=_protocol(pulse_amplitude=0.0),
        impact_plane=ImpactPlaneSpec(
            club_body_name="clubhead",
            ball_plane_axis=0,
            ball_plane_position=0.0,
            horizon=1.0,
        ),
        execution_order="minus_first",
    )
    assert rev.plus.club_speed_at_impact == pytest.approx(fwd.plus.club_speed_at_impact)
    assert rev.plus.impact_time == pytest.approx(fwd.plus.impact_time)


def test_mujoco_rollout_missing_impact_typed():
    model = mujoco.MjModel.from_xml_string(PENDULUM_XML)
    result = mujoco_paired_centered_sensitivity(
        model,
        qpos0=np.array([0.1]),
        qvel0=np.array([0.0]),
        ctrl0=np.array([0.0]),
        protocol=_protocol(pulse_amplitude=0.0),
        impact_plane=ImpactPlaneSpec(
            club_body_name="clubhead",
            ball_plane_axis=0,
            ball_plane_position=-5.0,  # unreachable plane
            horizon=0.05,
        ),
    )
    assert result.status is SensitivityStatus.MISSING_IMPACT
    assert result.sensitivity is None


def test_mujoco_rollout_rejects_non_open_loop_mode():
    model = mujoco.MjModel.from_xml_string(PENDULUM_XML)
    with pytest.raises(ValueError, match="OPEN_LOOP_REPLAY"):
        mujoco_paired_centered_sensitivity(
            model,
            qpos0=np.array([0.1]),
            qvel0=np.array([0.0]),
            ctrl0=np.array([0.0]),
            protocol=_protocol(control_mode=PulseControlMode.TRACKING_CONTROL),
            impact_plane=ImpactPlaneSpec(
                club_body_name="clubhead",
                ball_plane_axis=0,
                ball_plane_position=0.0,
                horizon=0.1,
            ),
        )
