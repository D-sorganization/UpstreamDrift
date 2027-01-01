"""The open collar clears torso and chin up to the top of the backswing (#17211)."""

from __future__ import annotations

import numpy as np
import pytest

from tests.unit.motion_matching.test_mujoco_body_attire_17211 import (
    _apart,
    _swung,
    _xml,
)
from tests.unit.motion_matching.test_mujoco_body_skin import (
    ADDRESS,
    SWING,
    _head_shell,
)

mujoco = pytest.importorskip("mujoco")
pytestmark = pytest.mark.unit


@pytest.mark.parametrize("share", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_the_collar_enters_neither_torso_nor_chin(share: float) -> None:
    posed = _swung("top", share)
    collar = posed["body_skin_collar"][0]
    assert _apart(collar, posed["body_skin_skin"]).min() >= 0.0

    pose = dict(ADDRESS)
    for joint, change in SWING["top"].items():
        pose[joint] = pose.get(joint, 0.0) + share * change
    model = mujoco.MjModel.from_xml_string(_xml(None))
    world, _, faces, _ = _head_shell(model, pose)
    assert _apart(collar, (world, faces)).min() >= 0.0
