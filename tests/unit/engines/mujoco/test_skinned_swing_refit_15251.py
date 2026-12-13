"""Arms refitted over the whole swing onto the moved skinned wrists (#15251).

``skinned_arm_refit.refit_arms_to_club`` solves one pose; item 3 of #15251 is
the swing. ``refit_arms_over_swing`` closes and re-solves every frame of a
fitted trajectory onto the ``skinned_hand_wrists`` revision and reports what it
took. The vectors run on 8 keyframes of the committed 908-frame driver swing
(not all 908 frames), in float64, with zero mocks; kinematic evidence only — a
refitted frame proves reach, not dynamics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.skinned_arm_refit import (
    ARM_COORDINATE_KEYS,
    coordinate_limits_deg,
)
from src.engines.physics_engines.mujoco.python.skinned_swing_refit import (
    CLUB_CARRY_TOL_M,
    WRIST_ANCHOR_TOL_M,
    SwingRefit,
    joint_limit_margin_deg,
    refit_arms_over_swing,
)
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
    apply_skinned_hand_wrists,
    uses_skinned_hands,
)

pytestmark = [pytest.mark.unit, pytest.mark.slow, pytest.mark.timeout(900)]
ROOT = Path(__file__).resolve().parents[4]
SPEC = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver.json"
FIXTURE = ROOT / "tests/fixtures/club_face/swing_q_driver.npz"
#: Address through finish on the committed 908-frame driver swing.
KEYFRAMES = (0, 151, 302, 454, 560, 681, 794, 907)
#: Uncorrected, the revision leaves the club and the weld centimetres apart.
GAP_BEFORE_M = 0.02
#: The weld may sit no more than half a degree from closed at any frame.
CLOSED_DEG = 0.5
#: A trail elbow under this much flexion (deg) is locked straight.
MIN_TRAIL_FLEXION_DEG = 8.0
_TRACKED = ("LEInput", "REInput", "LWInputX", "LWInputY", "RWInputX", "RWInputY")


@pytest.fixture(scope="module")
def base() -> dict[str, Any]:
    return json.loads(SPEC.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def swing_q() -> np.ndarray:
    return np.load(FIXTURE)["q"].astype(float)


@pytest.fixture(scope="module")
def moved(base: dict[str, Any]) -> dict[str, Any]:
    return apply_skinned_hand_wrists(base)


@pytest.fixture(scope="module")
def report(base, moved, swing_q) -> SwingRefit:
    return refit_arms_over_swing(base, moved, swing_q[list(KEYFRAMES)])


def test_joint_limit_margin_is_signed_for_out_of_band_coordinates() -> None:
    """An out-of-band coordinate reports negative room, never a clamped 0, so
    an at-limit pose stays distinguishable from one past its declared band."""
    order = ["LEInput", "LWInputX"]
    ranges = {"LEInput": (-150.0, 5.0), "LWInputX": (-90.0, 90.0)}
    q = np.radians([10.0, -100.0])
    margins = joint_limit_margin_deg(order, ranges, q)
    assert margins["LEInput"] == pytest.approx(-5.0)
    assert margins["LWInputX"] == pytest.approx(-10.0)
    in_band = joint_limit_margin_deg(order, ranges, np.radians([0.0, 0.0]))
    assert in_band["LEInput"] == pytest.approx(5.0)
    assert in_band["LWInputX"] == pytest.approx(90.0)


def test_the_swing_revision_selects_the_skinned_hands(moved: dict[str, Any]) -> None:
    """The model the swing refits onto is the skinned pair, from the registry."""
    from src.shared.python.model_appearance.hand_backends.registry import (
        list_hand_visual_backends,
    )

    assert "skinned_human" in list_hand_visual_backends()
    assert uses_skinned_hands(moved)
    assert moved["spec_revision"]["configuration"] == "skinned_hand_wrists"


def test_an_empty_or_malformed_swing_is_refused(base: dict[str, Any]) -> None:
    """The swing is checked before any model is built (fail-closed)."""
    order = base["coordinate_order"]
    with pytest.raises(ValueError, match="no frames"):
        refit_arms_over_swing(base, base, np.zeros((0, len(order))))
    with pytest.raises(ValueError, match="per coordinate"):
        refit_arms_over_swing(base, base, np.zeros((2, len(order) - 1)))
    bad = np.zeros((2, len(order)))
    bad[1, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        refit_arms_over_swing(base, base, bad)


def test_the_wrists_close_on_the_moved_anchors_at_every_frame(
    report: SwingRefit,
) -> None:
    """The #15251 anchor: each frame joins the moved wrist within 2 mm."""
    assert len(report.frames) == len(KEYFRAMES)
    for i, frame in enumerate(report.frames):
        assert frame.refit.closure_before_m > GAP_BEFORE_M, i
        assert frame.refit.closure_m <= WRIST_ANCHOR_TOL_M, i
        assert frame.refit.closure_deg <= CLOSED_DEG, i


def test_the_club_is_carried_back_to_the_swing_at_every_frame(
    report: SwingRefit,
) -> None:
    """The moved wrists throw the club; the refit returns it within 2 mm."""
    for i, frame in enumerate(report.frames):
        assert frame.refit.club_offset_before_m > GAP_BEFORE_M, i
        assert frame.refit.club_offset_m <= CLUB_CARRY_TOL_M, i
        assert frame.refit.club_turn_deg <= CLOSED_DEG, i


def test_only_the_arms_move_at_every_frame(
    moved: dict[str, Any], report: SwingRefit, swing_q: np.ndarray
) -> None:
    """Every solved frame equals its source outside the arm coordinates."""
    order = list(moved["coordinate_order"])
    arms = [
        i
        for i, name in enumerate(order)
        if name[0] in "LR" and any(key in name for key in ARM_COORDINATE_KEYS)
    ]
    assert len(arms) == 18
    others = [i for i in range(len(order)) if i not in arms]
    for i, frame in enumerate(report.frames):
        source = swing_q[KEYFRAMES[i]]
        assert frame.refit.q.shape == source.shape
        np.testing.assert_array_equal(frame.refit.q[others], source[others])


def test_the_report_shows_every_worst_and_their_signed_joint_limit_margins(
    moved: dict[str, Any], report: SwingRefit
) -> None:
    """Carry/anchor worsts are the sequence maxima; margins are signed, not
    clamped: each one is checked against the raw solved coordinate and its
    declared band computed here, independently of the report, so an
    out-of-band coordinate (negative margin) cannot pass as at-limit, and the
    trail elbow — the hand that grips under the lead — never locks straight.

    The capture drives several wrist coordinates onto (or past) the declared
    bands; where the refit reports 0 (or negative) degrees of room at such a
    frame it inherited the capture's lock, and the margin figures show that
    to a reviewer instead of hiding it behind the pass.
    """
    assert report.worst_club_carry_m == max(
        f.refit.club_offset_m for f in report.frames
    )
    assert report.worst_anchor_error_m == max(f.refit.closure_m for f in report.frames)
    assert report.worst_club_carry_m <= CLUB_CARRY_TOL_M
    assert report.worst_anchor_error_m <= WRIST_ANCHOR_TOL_M
    ranges = coordinate_limits_deg(moved)
    order = list(moved["coordinate_order"])
    for i, frame in enumerate(report.frames):
        assert set(frame.joint_limit_margin_deg) == set(_TRACKED)
        for name in _TRACKED:
            low, high = ranges[name]
            value = float(np.degrees(frame.refit.q[order.index(name)]))
            expected = min(value - low, high - value)
            assert frame.joint_limit_margin_deg[name] == pytest.approx(expected), (
                i,
                name,
            )
        assert frame.elbow_flexion_deg["trail"] >= MIN_TRAIL_FLEXION_DEG, i
