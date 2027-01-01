"""Effect of the bent shaft on the delivery and the flight (#15443, child 8).

A planar pendulum club (hub hinge, shaft hinge at ``SHAFT_JOINT_M``) gives the
delivery in closed form: a lead bend ``phi`` adds exactly ``phi`` of loft, and
a bend rate alone adds ``rate * lever`` of head speed.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from src.shared.python.impact_parameters import TargetFrame
from src.shared.python.impact_parameters.adapters import ClubFaceSpec
from src.shared.python.impact_parameters.conditions import Rollout
from src.shared.python.impact_parameters.shaft_delivery_effect import (
    shaft_delivery_effect,
)

mujoco = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit

FRAME = TargetFrame()  # Z-up, target along -Y
SHAFT_JOINT_M, HEAD_M = 0.8, 1.6  # below the hub
LEVER_M = HEAD_M - SHAFT_JOINT_M
SPEED_MPS, LOFT_DEG = 49.0, 11.0
_C, _S = math.cos(math.radians(LOFT_DEG)), math.sin(math.radians(LOFT_DEG))
FACE = ClubFaceSpec(
    normal_body=(0.0, -_C, _S), toe_body=(-1.0, 0.0, 0.0), grip_body=(0.0, _S, _C)
)
# The free ball ahead of the hub makes qpos and dof addresses differ.
XML = f"""
<mujoco><compiler angle="radian"/><worldbody>
  <body name="ball" pos="5 0 0"><freejoint/><geom size="0.02" mass="0.05"/></body>
  <body name="grip"><joint name="hub" axis="-1 0 0"/>
    <geom size="0.02" mass="0.3"/>
    <body name="tip" pos="0 0 -{SHAFT_JOINT_M}">
      <joint name="bend" axis="-1 0 0" stiffness="100"/>
      <body name="head" pos="0 0 -{LEVER_M}"><geom size="0.03" mass="0.2"/></body>
    </body>
  </body>
</worldbody></mujoco>"""


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_string(XML)


def _effect(model, phi=0.0, rate=0.0, **changes):
    """Two equal samples with shaft bend ``phi`` [rad] and bend ``rate`` [rad/s]."""
    hub, bend = model.joint("hub"), model.joint("bend")
    q = np.tile(model.qpos0, (2, 1))
    v = np.zeros((2, model.nv))
    q[:, bend.qposadr[0]] = phi
    v[:, hub.dofadr[0]], v[:, bend.dofadr[0]] = SPEED_MPS / HEAD_M, rate
    args = {
        "body_name": "head",
        "chain_dofs": [int(bend.dofadr[0])],
        "impact_index": 1,
        "frame": FRAME,
        "spec": FACE,
        "club": "driver",
    }
    rollout = Rollout(np.array([0.0, 0.001]), q, v)
    return shaft_delivery_effect(model, rollout, **{**args, **changes}), (q, v)


def test_straight_shaft_has_no_effect(model):
    effect, _ = _effect(model)
    assert effect.straight["clubhead_speed_mps"] == pytest.approx(SPEED_MPS)
    assert effect.straight["dynamic_loft_deg"] == pytest.approx(LOFT_DEG)
    assert effect.delta == pytest.approx(dict.fromkeys(effect.delta, 0.0), abs=1e-9)


def test_lead_bend_adds_its_angle_of_loft_and_changes_the_flight(model):
    phi = math.radians(3.0)
    effect, _ = _effect(model, phi=phi)
    offset, depth = LEVER_M * math.sin(phi), SHAFT_JOINT_M + LEVER_M * math.cos(phi)
    attack = math.degrees(math.atan2(offset, depth))
    speed = SPEED_MPS / HEAD_M * math.hypot(offset, depth)
    assert effect.delta["dynamic_loft_deg"] == pytest.approx(3.0)
    assert effect.delta["attack_angle_deg"] == pytest.approx(attack)
    assert effect.delta["spin_loft_deg"] == pytest.approx(3.0 - attack)
    assert effect.delta["clubhead_speed_mps"] == pytest.approx(speed - SPEED_MPS)
    assert effect.delta["face_angle_deg"] == pytest.approx(0.0, abs=1e-9)
    assert effect.delta["launch_deg"] > 1.0
    assert effect.delta["spin_rpm"] > 100.0
    assert effect.delta["carry_m"] > 1.0


def test_bend_rate_alone_adds_head_speed_not_loft(model):
    effect, _ = _effect(model, rate=2.0)
    assert effect.delta["clubhead_speed_mps"] == pytest.approx(2.0 * LEVER_M)
    assert effect.delta["dynamic_loft_deg"] == pytest.approx(0.0, abs=1e-9)
    assert effect.delta["ball_speed_mph"] > 0.0


def test_delta_is_bent_minus_straight_and_the_input_is_kept(model):
    effect, (q, v) = _effect(model, phi=0.03, rate=1.0)
    for name, value in effect.delta.items():
        assert value == pytest.approx(effect.bent[name] - effect.straight[name])
    assert q[1, model.joint("bend").qposadr[0]] == 0.03
    assert v[1, model.joint("bend").dofadr[0]] == 1.0
    assert json.loads(json.dumps(effect.to_record()))["delta"] == effect.delta


def test_flight_outside_validity_gives_no_flight_number(model):
    """A 25 degree bend spins a driver past its envelope: a reason, no carry."""
    effect, _ = _effect(model, phi=math.radians(25.0))
    assert "bent" in effect.flight_unavailable
    assert effect.bent["carry_m"] is None
    assert effect.straight["carry_m"] is not None
    assert effect.delta["carry_m"] is None
    assert effect.delta["dynamic_loft_deg"] == pytest.approx(25.0)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"chain_dofs": []}, "chain_dofs"),
        ({"chain_dofs": [99]}, "chain_dofs"),
        ({"chain_dofs": [-1]}, "chain_dofs"),
        ({"chain_dofs": [7.5]}, "chain_dofs"),
        ({"chain_dofs": [0]}, "hinge"),  # the ball's free joint is not a shaft
        ({"impact_index": 2}, "impact_index"),
    ],
)
def test_rejects_invalid_inputs(model, changes, match):
    with pytest.raises(ValueError, match=match):
        _effect(model, **changes)
