"""The one post-pose closure step every export runs (panel th_c1d77e90703a)."""

from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from src.tools.native_viewer_export.closed_loop_grip import (  # noqa: E402
    closure_chain_dofs,
    seat_grip_closure,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

#: A trunk with a lead arm holding a club and a trail arm whose hand is welded
#: to it: the trail branch is ``trail_s`` and ``trail_w``, the club side's
#: ``lead_s`` and ``lead_w`` must not move.
_TWO_ARMS = """
<mujoco>
  <worldbody>
    <body name="trunk">
      <joint name="trunk_z" type="hinge" axis="0 0 1"/>
      <geom type="sphere" size="0.05"/>
      <body name="lead_arm" pos="0 0.2 0">
        <joint name="lead_s" type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02"/>
        <body name="club" pos="0.3 0 0">
          <joint name="lead_w" type="hinge" axis="0 0 1"/>
          <geom type="capsule" fromto="0 0 0 0 -0.4 0" size="0.01"/>
          <site name="native_closure_b" pos="0 -0.2 0"/>
        </body>
      </body>
      <body name="trail_arm" pos="0 -0.2 0">
        <joint name="trail_s" type="hinge" axis="0 0 1"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02"/>
        <body name="trail_hand" pos="0.3 0 0">
          <joint name="trail_w" type="hinge" axis="0 0 1"/>
          <geom type="sphere" size="0.02"/>
          <site name="native_closure_a"/>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def test_closure_chain_is_the_trail_branch_only() -> None:
    model = mujoco.MjModel.from_xml_string(_TWO_ARMS)
    assert set(closure_chain_dofs(model)) == {"trail_s", "trail_w"}


def test_closure_chain_needs_both_sites() -> None:
    model = mujoco.MjModel.from_xml_string(_TWO_ARMS)
    with pytest.raises(ValueError, match="no closure site"):
        closure_chain_dofs(model, site_b="missing_site")


def test_a_model_without_a_dual_grip_keeps_its_pose() -> None:
    xml = _TWO_ARMS.replace('<site name="native_closure_a"/>', "")
    model = mujoco.MjModel.from_xml_string(xml)
    q = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    order = ("trunk_z", "lead_s", "lead_w", "trail_s", "trail_w")
    seated = seat_grip_closure(model, mujoco.MjData(model), q, order)
    np.testing.assert_array_equal(seated, q)
    assert seated is not q
