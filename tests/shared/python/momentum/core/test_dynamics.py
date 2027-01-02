"""Builder from a dynamics archive, on a synthetic rigid translation."""

import numpy as np
import pytest

from src.shared.python.momentum.core.dynamics import swing_from_dynamics

pytestmark = pytest.mark.unit

BODIES = ("pelvis", "thorax", "l_thigh", "l_upper_arm", "hands_grip", "shaft_1")
JOINTS = ("l_shoulder", "r_shoulder", "thoracic", "l_hip", "r_hip")


def archive(n=41):
    t = (np.arange(n) - 30) / 360
    b = len(BODIES)
    com = np.zeros((n, b, 3))
    com[:, :, 0] = t[:, None]
    com[:, :, 2] = np.arange(b)
    data = {
        "t": t,
        "body_names": np.array(BODIES),
        "body_mass": np.full(b, 2.0),
        "body_com": com,
        "body_R": np.broadcast_to(np.eye(3), (n, b, 3, 3)),
        "body_inertia": np.broadcast_to(5 * np.eye(3), (n, b, 3, 3)),
        "joint_names": np.array(JOINTS),
        "joint_pos": np.zeros((n, len(JOINTS), 3)),
        "hands_pos": com[:, 4],
        "sys_com": com.mean(axis=1),
        "ev_names": np.array(
            ["address", "top", "transition", "delivery", "impact", "finish"]
        ),
        "ev_frames": np.array([2.0, 10, 15, 25, 30, 40]),
        "first_valid": np.array(2),
        "last_trusted": np.array(28),
        "fit_residual_rms_N": np.array(3.0),
        "fit_residual_M_rms_Nm": np.array(4.0),
        "grf_M_com_minus_residual": np.zeros((n, 3)),
    }
    for side, y in (("lead", 0.1), ("trail", -0.1)):
        hand = com[:, 4] + [0, y, 0]
        data[f"{side}_hand_mass"] = np.array(0.5)
        data[f"{side}_hand_com"] = hand
        data[f"{side}_hand_inertia"] = np.broadcast_to(0.01 * np.eye(3), (n, 3, 3))
    return data


@pytest.mark.parametrize("choice", ["A", "B"])
def test_swing_from_dynamics(choice):
    swing = swing_from_dynamics(archive(), choice=choice, height_m=1.8)
    assert swing.scale.mass_kg == pytest.approx(2.0 * len(BODIES))
    assert swing.events["impact"] == pytest.approx(0.0)
    frame = swing.visuals.frames[15]
    total = sum(np.array(g.linear) for g in frame.groups.values())
    np.testing.assert_allclose(total, [12, 0, 0], atol=1e-9)
    assert set(frame.interfaces) == {"hands", "shoulders", "thoracic", "hips", "ground"}
    assert not swing.visuals.frames[-1].interfaces
    assert swing.floors["ground"] == (3.0, 4.0)


@pytest.mark.parametrize(
    ("index", "frame"), [(0, -10.0), (5, 100.0), (2, np.nan), (3, np.inf)]
)
def test_out_of_range_event_frames_are_rejected(index, frame):
    data = archive()
    data["ev_frames"][index] = frame
    with pytest.raises(ValueError, match="ev_frames"):
        swing_from_dynamics(data, height_m=1.8)


def test_missing_required_event_is_rejected():
    data = archive()
    data["ev_names"], data["ev_frames"] = data["ev_names"][:-1], data["ev_frames"][:-1]
    with pytest.raises(ValueError, match="ev_frames"):
        swing_from_dynamics(data, height_m=1.8)


def test_fractional_and_end_event_frames_are_kept():
    data = archive()
    data["ev_frames"] = np.array([0.0, 10.5, 15, 25, 30, 40])
    swing = swing_from_dynamics(data, height_m=1.8)
    assert swing.events["address"] == pytest.approx(data["t"][0])
    assert swing.events["top"] == pytest.approx((data["t"][10] + data["t"][11]) / 2)
    assert swing.events["finish"] == pytest.approx(data["t"][40])
