"""Known anatomical motions in a rotated world, without a fit or renderer."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from scripts.wrist_evidence import angles, flags
from src.shared.python.anatomical_angles.full_body_v1 import side_chain

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("side", "sign"), [("L", -1), ("R", 1)])
@pytest.mark.parametrize(
    ("flex", "ulnar", "pro"), [(0, 0, 0), (24, -19, 31), (-56, 23, -42)]
)
def test_segment_motion(side, sign, flex, ulnar, pro):
    chain = side_chain(side)
    world = Rotation.from_euler("XYZ", [0.2, 0.6, -0.3]).as_matrix()
    elbow = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    wrist = np.array([[0, -1, 0], [sign, 0, 0], [0, 0, sign]])
    forearm = (
        world
        @ elbow
        @ Rotation.from_euler("ZXY", [45, 0, sign * pro], degrees=True).as_matrix()
        @ elbow.T
    )
    hand = (
        forearm
        @ wrist
        @ Rotation.from_euler("ZXY", [flex, sign * ulnar, 12], degrees=True).as_matrix()
        @ wrist.T
    )
    frames = {
        chain.humerus: world[None],
        chain.forearm_body: forearm[None],
        chain.hand: hand[None],
    }
    neutral = dict.fromkeys(frames, np.eye(3))
    neutral["LowerTorso"] = np.eye(3)
    np.testing.assert_allclose(
        angles(side, neutral, frames), [[flex, ulnar, pro]], atol=1e-9
    )


def test_flags():
    assert flags(np.array([[-70, 30, 80], [81, -21, -81]])).tolist() == [
        [False] * 3,
        [True] * 3,
    ]
    with pytest.raises(ValueError):
        flags(np.array([[np.nan, 0, 0]]))
