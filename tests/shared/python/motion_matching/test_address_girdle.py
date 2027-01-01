"""Thorax-relative shoulder geometry and neutral mapping contracts."""

import numpy as np
import pytest

from src.shared.python.motion_matching.address_girdle import angles_deg, address_prior

pytestmark = pytest.mark.unit


def test_rotated_thorax_and_mirrored_shoulders():
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    hub = np.array([1, 2, 3])
    for side, sign in (("L", 1), ("R", -1)):
        shoulder = hub + rotation @ [1, sign, -np.sqrt(2)]
        assert angles_deg(rotation, hub, shoulder, side) == pytest.approx((45, -45))
        with pytest.raises(ValueError):
            angles_deg(rotation, hub, shoulder, "R" if side == "L" else "L")


def test_prior_rejects_mirrored_or_insensitive_coordinate():
    mapping = -np.eye(4)[[1, 0, 3, 2]]
    mapping[1, 0] = mapping[3, 2] = 1
    prior = address_prior(mapping)
    assert prior["LScapInputY"][0] == prior["RScapInputY"][0] < 0
    for bad in (-mapping, np.zeros((4, 4)), mapping[::-1], mapping * np.nan):
        with pytest.raises(ValueError):
            address_prior(bad)


def test_real_axis_sequence_and_marker_sides():
    from src.shared.python.motion_matching.address_girdle import checked_address_prior

    def measure(q):
        rows: list[float] = []
        for sign, side, (x, y) in zip((1, -1), "LR", q.reshape(2, 2), strict=True):
            tip = np.array(
                [-np.sin(y), sign * np.cos(y) * np.cos(x), np.cos(y) * np.sin(x)]
            )
            rows.extend(angles_deg(np.eye(3), np.zeros(3), tip, side))
        return np.radians(rows)

    markers = {
        side + "Shoulder" + loc: (side + "Scap", (0.0, dy, 0.0))
        for side, dy in (("L", 0.16), ("R", -0.16))
        for loc in ("Top", "Back")
    }
    prior = checked_address_prior(measure, markers)
    np.testing.assert_allclose(
        np.degrees(measure(np.array([v[0] for v in prior.values()]))), [10, 0, 10, 0]
    )
    for offset in (("LScap", (0.0, -0.16, 0.0)), ("RScap", (0.0, 0.16, 0.0))):
        with pytest.raises(ValueError, match="RShoulderTop"):
            checked_address_prior(measure, dict(markers, RShoulderTop=offset))
    with pytest.raises(ValueError, match="neutral"):
        checked_address_prior(lambda q: measure(q) + 0.1, markers)


def test_static_trial_allows_bilateral_protraction_and_preserves_offsets(monkeypatch):
    from types import SimpleNamespace
    from typing import Any
    from src.shared.python.motion_matching.pipeline import address
    from src.shared.python.motion_matching.address_girdle import COORDINATES

    markers = {
        side + "Shoulder" + loc: (side + "Scap", (0.0, dy, 0.0))
        for side, dy in (("L", 0.16), ("R", -0.16))
        for loc in ("Top", "Back")
    }
    order = ("x", "y", "z", "rx", "ry", "rz", *COORDINATES)

    def poses(q, names):
        result = {"Hub": (np.eye(3), np.zeros(3)), "Spine": (np.eye(3), np.zeros(3))}
        for side, sign, (x, y) in zip("LR", (1, -1), q[6:].reshape(2, 2), strict=True):
            result[side + "S"] = (
                np.eye(3),
                np.array(
                    [-np.sin(y), sign * np.cos(y) * np.cos(x), np.cos(y) * np.sin(x)]
                ),
            )
        return result

    def solve(points, valid, q0, **opts):
        for side in "LR":
            name = side + "ScapInputY"
            assert name not in (opts["locked"] or {})
            assert opts["bounds"][name][0] < opts["posture_prior"][name][0] < 0
        return SimpleNamespace(q=q0, marker_rms_m=0.01)

    def place(lane, kin, q, seeds, fixed):
        assert {"LScap", "RScap"} <= set(fixed)
        return seeds

    monkeypatch.setattr(address, "static_offsets", place)
    kin: Any = SimpleNamespace(
        coordinate_order=order, arm_mirrored=False, solve_pose=solve, body_poses=poses
    )
    lane: Any = SimpleNamespace(
        kinematics=lambda *args: (None, kin),
        bounds={},
        anthropometric=False,
        labels=tuple(markers),
        points=np.zeros((1, 4, 3)),
        valid=np.ones((1, 4), bool),
        ground=None,
        stance=[()],
        marker_weights={},
        prior_weights={},
        feet=None,
        knees=None,
    )
    address.static_trial(lane, b"", markers, np.zeros(len(order)))
    address._refine_address(lane, kin, np.zeros(len(order)), markers)


def test_missing_seed_cannot_bypass_static_check():
    from src.shared.python.motion_matching.pipeline.address import _girdle_seeds

    with pytest.raises(ValueError, match="Incomplete"):
        _girdle_seeds({"LShoulderTop": ("RScap", (0.0, -0.16, 0.0))})
    assert _girdle_seeds({"HeadTop": ("Head", (0.0, 0.0, 0.1))}) is None
