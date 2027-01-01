"""Native synthetic bench, two compliant hinges with independent six-axis gauges."""

from dataclasses import replace
from typing import Any

import mujoco as mj
import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python.wrist_replay import (
    replay_wrist_limits,
)
from src.shared.python.biomechanics.grip_refit import GripObservation, refit_study

pytestmark = pytest.mark.unit
EVENTS = (0, 18, 32, 52, 90)


def bench():
    parts, motors, sensors = [], [], []
    for name, x, color in (
        ("left", -0.35, "0.08 .65 .75"),
        ("right", 0.35, "1 .51 .1"),
    ):
        parts.append(f"""
        <body pos="{x} 0 .38">
          <joint name="{name}" axis="0 1 0" damping=".02" stiffness=".1"/>
          <site name="{name}" size=".032" rgba=".94 .94 .94 1"/>
          <geom type="box" size=".016 .015 .14" pos="0 0 .14" rgba="{color} 1"/>
          <geom type="box" size=".058 .03 .024" pos=".034 0 .28" rgba="{color} 1"/>
        </body>""")
        motors.append(f'<motor name="drive_{name}" joint="{name}"/>')
        sensors.append(
            f'<force name="{name}_force" site="{name}"/><torque name="{name}_moment" site="{name}"/>'
        )
    return f"""<mujoco><compiler angle="radian"/><option gravity="0 0 0" timestep=".005"/>
      <worldbody><camera name="qc" pos="0 -1.4 .48" xyaxes="1 0 0 0 0 1" fovy="32"/>
      <light pos="0 -1 1.5" dir="0 1 -1"/>{"".join(parts)}</worldbody>
      <actuator>{"".join(motors)}</actuator><sensor>{"".join(sensors)}</sensor></mujoco>"""


@pytest.fixture(scope="module")
def fit():
    t = np.linspace(0, 1, 101)
    q = np.column_stack([-0.62 * np.cos(6 * t), -0.53 * np.cos(6 * t + 0.1)])
    frames = np.tile(np.eye(4), (1, 2, 1, 1))

    def fk(rows):
        n = len(rows)
        wrists = np.zeros((n, 2, 3))
        wrists[:, :, 0] = rows
        return GripObservation(
            wrists, np.repeat(frames, n, axis=0), np.zeros((n, 3)), np.zeros(n)
        )

    return refit_study(q, frames, fk, impact=EVENTS[-1], trail="R")


def run(fit, xml=None, **options):
    config: dict[str, Any] = {
        "ranges_rad": {"left": (-1, 1), "right": (-1, 1)},
        "stiffness_nm_rad": 2,
        "events": EVENTS,
        "window": (87, 93),
    }
    config.update(options)
    return replay_wrist_limits(xml or bench(), fit, **config)


@pytest.fixture(scope="module")
def replay(fit):
    return run(fit)


def test_native_id_caps_deadband_and_five_views(replay, fit):
    assert replay.passed
    assert replay.limit_frames == replay.saturated_steps == 0
    assert replay.rgb.shape[:2] == (5, 2)
    assert replay.events == EVENTS
    assert not replay.rgb.flags.writeable
    assert np.all(replay.baseline_peaks > 0)
    m = mj.MjModel.from_xml_string(replay.xml)
    assert m.actuator_forcelimited.all() and m.jnt_limited.all()
    assert np.allclose(m.jnt_range, [[-1, 1]] * 2)
    np.testing.assert_allclose(m.actuator_forcerange[:, 1], replay.caps_nm, rtol=1e-12)
    # For this uncoupled fixture the two inertias are constant.
    q = fit.full.q_rad
    velocity = np.gradient(q, 0.005, axis=0, edge_order=2)
    acceleration = np.gradient(velocity, 0.005, axis=0, edge_order=2)
    required = acceleration * m.dof_M0 + 0.02 * velocity + 0.1 * q
    np.testing.assert_allclose(replay.caps_nm, 1.05 * np.max(abs(required), axis=0))
    d = mj.MjData(m)
    d.qpos[:] = [0.9, -0.9]
    mj.mj_forward(m, d)
    np.testing.assert_allclose(d.qfrc_passive, [-0.29, 0.29])


def test_rails_gate_limit_saturation_and_each_wrench_channel(replay, fit):
    assert replace(replay, saturated_steps=1).passed
    assert not replace(replay, saturated_steps=2).passed
    for index in np.ndindex(2, 2):
        peaks = replay.baseline_peaks.copy()
        peaks[index] = np.nextafter(peaks[index], np.inf)
        assert not replace(replay, peaks=peaks).passed
    bad = run(fit, controls_nm=np.full((100, 2), 1e3))
    assert bad.saturated_steps == 100 and bad.limit_frames > 0
    assert not bad.passed


def test_fail_before_compilation_without_wp3(fit):
    failed = replace(fit.full, audit=replace(fit.full.audit, impact_m=0.006))
    with pytest.raises(ValueError, match="WP3"):
        replay_wrist_limits(
            "invalid",
            replace(fit, full=failed),
            ranges_rad={},
            stiffness_nm_rad=1,
            events=EVENTS,
            window=(87, 93),
        )


@pytest.mark.parametrize(
    "invalid",
    [
        {"events": (0, 18, 18, 52, 90)},
        {"events": (0, 18, 32, 52, 91)},
        {"window": (91, 93)},
        {"stiffness_nm_rad": True},
        {"ranges_rad": {"left": (-1, 1)}},
        {"controls_nm": np.zeros((101, 2))},
        {"controls_nm": np.full((100, 2), np.nan)},
    ],
)
def test_invalid_evidence_rejected(fit, invalid):
    with pytest.raises(ValueError):
        run(fit, **invalid)


def test_qc_rejects_frozen_or_blank_render(replay):
    images = replay.rgb.copy()
    images[3, 1] = images[2, 1]
    assert not replace(replay, rgb=images).passed
    images[3, 1] = [200, 0, 0]
    assert not replace(replay, rgb=images).passed


@pytest.mark.parametrize("name", ["no_trail", "equal_weights", "no_smoothing"])
def test_ablation_cannot_qualify(fit, name):
    with pytest.raises(ValueError, match="WP3"):
        run(replace(fit, full=getattr(fit, name)))


@pytest.mark.parametrize(
    "old, new",
    [
        ("right_moment", "other"),
        ('name="left_force"', 'name="left_force" cutoff="1"'),
        ('name="drive_left"', 'name="drive_left" gear="2"'),
        ('name="drive_right"', 'name="drive_right" forcerange="-1 1"'),
    ],
)
def test_reject_unmatched_sensors_or_caps(fit, old, new):
    with pytest.raises(ValueError):
        run(fit, xml=bench().replace(old, new))
