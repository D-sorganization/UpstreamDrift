"""Wrist zero and wrist angles on the seated hand's own anatomy (#18390).

Synthetic hands and poses only: known flexion and deviation are imposed and
must come back, on either arm, whatever the forearm's rotation.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from src.shared.python.motion_matching.execution import hand_anatomy_zero as haz
from src.shared.python.motion_matching.execution import skinned_hand_wrists as shw

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver_v2.json"
DISTAL = np.array([0.0, 0.0, -1.0])
SEATS = {"lead": [35.0, -20.0, 50.0], "trail": [-15.0, 40.0, 70.0]}


def _points(side: str, turn: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """A curled hand hanging along -z: thumb side +x, back of the hand lateral."""
    out = {"L": 1.0, "R": -1.0}[side]
    points = {
        "wrist": [0.0, 0.0, 0.0],
        "index_knuckle": [0.03, 0.0, -0.09],
        "middle_knuckle": [0.0, 0.0, -0.09],
        "little_knuckle": [-0.04, 0.0, -0.08],
        "middle_tip": [0.0, -0.05 * out, -0.10],
    }
    turn = np.eye(3) if turn is None else turn
    return {name: turn @ np.array(point) for name, point in points.items()}


@pytest.mark.parametrize("side", ["L", "R"])
def test_hand_axes_follow_the_skeleton(side: str) -> None:
    turn = Rotation.from_euler("xyz", [20, -50, 110], degrees=True).as_matrix()
    axes = haz.hand_axes(_points(side, turn))
    arm = haz.forearm_axes(DISTAL, side)
    np.testing.assert_allclose(axes.matrix(), turn @ arm.matrix(), atol=1e-12)


def test_bad_geometry_is_refused() -> None:
    flat = _points("L")
    flat["middle_tip"] = np.array([0.0, 0.0, -0.18])
    with pytest.raises(ValueError, match="flat middle finger"):
        haz.hand_axes(flat)
    with pytest.raises(ValueError, match="side"):
        haz.forearm_axes(DISTAL, "lead")
    with pytest.raises(ValueError, match="flexion side"):
        haz.forearm_axes(np.array([1.0, 0.0, 0.0]), "L")
    with pytest.raises(ValueError, match="orthonormal"):
        haz.AnatomicalAxes(DISTAL, DISTAL, DISTAL)


@pytest.fixture
def document(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The nominal spec with two synthetic hands seated at known turns."""
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    spec["subject"]["hand_visual_backend"] = "skinned_human"
    turns = {
        role: Rotation.from_euler("xyz", seat, degrees=True).as_matrix()
        for role, seat in SEATS.items()
    }
    seated = {
        "lead": _points("L", turns["lead"]),
        "trail": _points("R", turns["trail"]),
    }
    monkeypatch.setattr(haz, "seated_hand_points_m", lambda *_args: seated)
    return spec


def _pose(document: dict[str, Any], **degrees: float) -> np.ndarray:
    names = document["coordinate_order"]
    q = np.zeros((1, len(names)))
    for name, value in degrees.items():
        q[0, names.index(name)] = np.radians(value)
    return q


def test_zero_is_a_straight_hand_and_only_followers_turn(document) -> None:
    before = copy.deepcopy(document)
    out = haz.zero_wrists_on_hand_anatomy(document)
    assert document == before
    for angles in haz.seated_wrist_angles_rad(out, _pose(out)).values():
        np.testing.assert_allclose(angles, 0.0, atol=1e-9)
    for was, now in zip(document["joints"], out["joints"], strict=True):
        if was["child"].endswith(("Clubface Vector", "RHandStandoff")):
            old, new = (np.array(j["child_to_follower"]) for j in (was, now))
            np.testing.assert_array_equal(old[:3, 3], new[:3, 3])
            assert np.linalg.det(new[:3, :3]) == pytest.approx(1.0)
            now["child_to_follower"] = was["child_to_follower"]
    assert out == document


@pytest.mark.parametrize("pronation", [-60.0, 0.0, 60.0])
@pytest.mark.parametrize(
    ("bend", "expected"),
    [
        ({"WInputY": 37.0}, [-37.0, 0.0, 0.0]),
        ({"WInputY": -45.0}, [45.0, 0.0, 0.0]),
        ({"WInputX": 20.0}, [0.0, -20.0, 0.0]),
        ({"WInputX": -30.0}, [0.0, 30.0, 0.0]),
    ],
)
def test_imposed_bends_come_back_alone_and_alike_on_both_arms(
    document, pronation: float, bend: dict[str, float], expected: list[float]
) -> None:
    out = haz.zero_wrists_on_hand_anatomy(document)
    for role, side in (("lead", "L"), ("trail", "R")):
        pose = {f"{side}{name}": value for name, value in bend.items()}
        q = _pose(out, **{f"{side}FInput": pronation}, **pose)
        read = np.degrees(haz.seated_wrist_angles_rad(out, q)[role])
        np.testing.assert_allclose(read, [expected], atol=1e-9)


def test_signs_match_the_direction_the_knuckles_move(document) -> None:
    """Flexion takes the knuckles to the palm's side, ulnar deviation to the
    little finger's: checked on the directions, not through the decomposition."""
    out = haz.zero_wrists_on_hand_anatomy(document)
    for role, side in (("lead", "L"), ("trail", "R")):
        joint = shw._wrist_joints(out)[role]
        base, follower = (
            np.array(joint[key])[:3, :3]
            for key in ("parent_to_base", "child_to_follower")
        )
        arm, hand = haz.forearm_axes(DISTAL, side), haz._hands(out)[role]
        for axis, toward in (("z", arm.dorsal), ("x", arm.radial)):
            bent = Rotation.from_euler(axis, -30, degrees=True).as_matrix()
            knuckles = base @ bent @ follower.T @ hand.distal
            assert knuckles @ toward == pytest.approx(-0.5)


def test_a_zero_on_the_cuff_line_alone_leaves_the_hand_twisted(
    document, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The defect: the least turn onto the cuff lines the hand up with the
    forearm but leaves it turned about it, so radial deviation reads as
    another bend. Zero on the full anatomy has no such turn."""
    hands, weld = haz._hands(document), haz._trail_weld(document)
    cuffs = {"lead": -hands["lead"].distal, "trail": -weld @ hands["trail"].distal}
    monkeypatch.setattr(shw, "_forearm_cuffs", lambda _document: cuffs)
    rolled = haz.zero_wrists_on_hand_anatomy(document)
    for role, joint in shw._wrist_joints(rolled).items():
        roll = Rotation.from_rotvec(np.radians(40.0) * hands[role].distal)
        follower = np.array(joint["child_to_follower"])
        follower[:3, :3] = roll.as_matrix() @ follower[:3, :3]
        joint["child_to_follower"] = follower.tolist()
    cuffed = shw.align_wrist_zero_to_forearm_cuffs(rolled)
    for angles in haz.seated_wrist_angles_rad(cuffed, _pose(cuffed)).values():
        np.testing.assert_allclose(angles[:, :2], 0.0, atol=1e-9)
        assert abs(np.degrees(angles[0, 2])) == pytest.approx(40.0)
    mended = haz.zero_wrists_on_hand_anatomy(cuffed)
    for angles in haz.seated_wrist_angles_rad(mended, _pose(mended)).values():
        np.testing.assert_allclose(angles, 0.0, atol=1e-9)


def test_zeroing_twice_changes_nothing(document) -> None:
    once = haz.zero_wrists_on_hand_anatomy(document)
    again = haz.zero_wrists_on_hand_anatomy(once)
    for a, b in zip(once["joints"], again["joints"], strict=True):
        np.testing.assert_allclose(
            a["child_to_follower"], b["child_to_follower"], atol=1e-12
        )


def test_swapped_hands_and_bad_input_are_refused(document, monkeypatch) -> None:
    with pytest.raises(ValueError, match="finite frames"):
        haz.seated_wrist_angles_rad(document, np.zeros(3))
    capsule = copy.deepcopy(document)
    capsule["subject"]["hand_visual_backend"] = "capsule"
    with pytest.raises(ValueError, match="skinned_human"):
        haz.zero_wrists_on_hand_anatomy(capsule)
    swapped = {"lead": _points("R"), "trail": _points("L")}
    monkeypatch.setattr(haz, "seated_hand_points_m", lambda *_args: swapped)
    with pytest.raises(ValueError, match="is not a L hand"):
        haz.zero_wrists_on_hand_anatomy(document)


@pytest.mark.slow
@pytest.mark.timeout(600)
def test_the_real_seated_pair_has_a_left_lead_and_a_right_trail() -> None:
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    out = haz.zero_wrists_on_hand_anatomy(shw.apply_skinned_hand_wrists(spec))
    for angles in haz.seated_wrist_angles_rad(out, _pose(out)).values():
        np.testing.assert_allclose(angles, 0.0, atol=1e-9)


def test_readout_uses_seated_anatomy_without_reposing_saved_frames(document):
    from src.shared.python.anatomical_angles.swing_wrist_readout import (
        swing_wrist_readout,
    )

    q = np.vstack(
        (_pose(document), _pose(document, LFInput=30, RWInputX=15, LWInputY=20))
    )
    original = copy.deepcopy(document)
    before = q.copy()
    expected = haz.seated_wrist_angles_rad(document, q)
    readout = swing_wrist_readout(document, q)
    for arm in (readout.lead, readout.trail):
        np.testing.assert_allclose(
            np.column_stack((arm.flexion_deg, arm.ulnar_deg)),
            np.rad2deg(expected[arm.role][:, :2]),
            atol=1e-6,
        )
    assert document == original
    np.testing.assert_array_equal(q, before)
    np.testing.assert_allclose(readout.lead.pronation_deg, [0, -30], atol=1e-6)
