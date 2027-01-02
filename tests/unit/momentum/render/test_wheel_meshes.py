"""The wrist wheel is drawn by one helper shared with the comparison views."""

import numpy as np
import pytest

pytest.importorskip("pyvista")

from src.shared.python.momentum.overlays.wrist_wheel import WheelPose
from src.shared.python.momentum.render.views import wheel_meshes

pytestmark = pytest.mark.unit


def test_rim_then_spokes_with_first_spoke_marked() -> None:
    rim = np.array([[1.0, 0, 0], [0, 1.0, 0], [-1.0, 0, 0]])
    centre = np.zeros(3)
    pose = WheelPose(
        center=centre,
        axis=np.array([0.0, 0.0, 1.0]),
        rim=rim,
        spokes=np.array([[centre, point] for point in rim]),
        steer_deg=0.0,
        tilt_deg=0.0,
    )
    meshes = wheel_meshes(pose)
    assert [m.colour for m in meshes] == ["#e8e8e8", "#ff4d4d", "#e8e8e8", "#e8e8e8"]
    assert all(m.data.n_points > 0 for m in meshes)
