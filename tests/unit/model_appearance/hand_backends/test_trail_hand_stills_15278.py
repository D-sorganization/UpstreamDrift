"""Before and after stills of the trail hand, and what they measure (#15278).

The issue asks for face-on, down-the-line and top-down stills before and after,
with the thumb angle and the open space both measured and the hands no further
into each other. The angle is read from the posed thumb, not from the setting.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.model_appearance.hand_backends import trail_hand_stills as stills
from src.shared.python.model_appearance.hand_backends.qa import (
    load_hand_visual_quality,
)
from tests.unit.model_appearance.hand_backends.test_skinned_human import _pair

pytestmark = pytest.mark.unit

_Q = load_hand_visual_quality()
_ROOT = Path(__file__).resolve().parents[4]
_S = stills.load_stills_settings()
_OUT = _ROOT / _S["output_dir"]


def _manifest() -> dict:
    return json.loads((_OUT / _S["manifest"]).read_text(encoding="utf-8"))


def test_the_posed_trail_thumb_lies_on_the_target_side() -> None:
    measured = stills.trail_hand_measures(_pair()["lead"], _pair()["trail"])
    slack = float(_Q["max_thumb_azimuth_error_deg"])
    want = float(_Q["owner_thumb_azimuth_deg"]["trail"])
    assert measured["thumb_target_side_deg"] == pytest.approx(want, abs=slack)


def test_the_stills_show_the_three_views_of_the_issue() -> None:
    """Target to image right face-on and from above; the golfer's camera
    looks down the target line in the other view."""
    target = np.array([0.0, -1.0, 0.0])  # +y of the grip is away from the target
    lie = float(_S["shaft_lie_deg"])
    assert set(_S["views"]) == {"face_on", "down_the_line", "overhead"}
    for name in _S["views"]:
        turn = stills.grip_view_rotation(name, lie)
        assert np.allclose(turn @ turn.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(turn) == pytest.approx(1.0)
        axis = 2 if name == "down_the_line" else 0
        toward = turn @ target
        assert abs(toward[axis]) > 0.98
        assert (toward[axis] < 0) == (name == "down_the_line")
        # The clubhead end hangs down in the two level views.
        assert name == "overhead" or (turn @ np.array([0.0, 0.0, 1.0]))[1] < 0


@pytest.mark.parametrize("lie", [0.0, 90.0, float("nan")])
def test_a_shaft_that_is_level_or_upright_is_refused(lie: float) -> None:
    with pytest.raises(ValueError, match="shaft_lie_deg"):
        stills.grip_view_rotation("face_on", lie)


def test_the_thumb_and_open_space_both_improve_over_before_stills() -> None:
    """Acceptance (#15278): the trail thumb moves to the target side and open
    space (median and share over threshold) both improve over the hand before
    #15278, with no added hand-to-hand penetration and all three views saved."""
    report = _manifest()
    before, after = report["measures"]["before"], report["measures"]["after"]
    assert report["improved"] == stills.improvements(before, after)
    assert all(report["improved"].values()), (
        f"not all #15278 measures improved: {report['improved']} "
        f"(before={before}, after={after})"
    )
    live = stills.trail_hand_measures(_pair()["lead"], _pair()["trail"])
    live_improved = stills.improvements(before, live)
    assert all(live_improved.values()), (
        f"live shipped hand does not improve all #15278 measures: {live_improved} "
        f"(before={before}, live={live})"
    )
    limit = 1e3 * float(_Q["pair_penetration_tolerance_m"])
    assert after["pair_penetration_mm"] <= limit
    for view in _S["views"]:
        assert (_OUT / _S["still_name"].format(view=view)).is_file()


def test_each_improvement_has_its_own_direction() -> None:
    names = tuple(_S["after_tolerance"])
    low, high = dict.fromkeys(names, 1.0), dict.fromkeys(names, 2.0)
    assert stills.improvements(low, high) == {
        name: name == "thumb_target_side_deg" for name in names
    }
    same = stills.improvements(low, low)
    assert [name for name in names if same[name]] == ["pair_penetration_mm"]


def test_an_unknown_case_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown case"):
        stills.build_case("middle")


def test_the_after_stills_are_of_the_hand_as_shipped() -> None:
    """Rerun render_trail_hand_stills.py when the shipped hand changes."""
    live = stills.trail_hand_measures(_pair()["lead"], _pair()["trail"])
    recorded = _manifest()["measures"]["after"]
    for name, tolerance in _S["after_tolerance"].items():
        assert recorded[name] == pytest.approx(live[name], abs=tolerance), name
