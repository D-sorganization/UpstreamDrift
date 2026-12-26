"""Full-swing render evidence on the skinned hands (#15251 item 3).

``render_swing_refit.py`` refits the committed v2 driver swing onto the skinned
wrists from address to finish and draws it. These tests hold the committed
report to that swing and to its images, and solve the event frames again so an
edited or stale figure fails. Kinematic evidence only.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mujoco")

from src.engines.physics_engines.mujoco.python.skinned_arm_refit import (
    _rotated_wrist_coordinates,
    refit_arms_to_club,
)
from src.engines.physics_engines.mujoco.python.skinned_swing_refit import (
    CLUB_CARRY_TOL_M,
    WRIST_ANCHOR_TOL_M,
    largest_coordinate_step,
    refit_arms_over_swing,
)
from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
    align_wrist_zero_to_forearm_cuffs,
    wrist_zero_to_cuff_deg,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[4]
EVIDENCE = ROOT / "docs/development/full_body_models/evidence/hands_on_club"
SCRIPT = EVIDENCE / "render_swing_refit.py"
REPORT = EVIDENCE / "swing_refit_report.json"
#: Agreement of a fresh solve with the committed one, across platforms.
ANGLE_TOL_DEG = 0.1
#: Wrist zero must sit this close to both skinned forearm cuffs (deg).
WRIST_ZERO_TOL_DEG = 1e-6
#: Follow-through samples where the source trail elbow passes nearly straight.
STRAIGHT_ELBOW_FRAMES = (1400, 1410, 1420)
#: Follow-through samples where unaligned wrist rest flipped the cuff-aligned trail elbow.
ALIGNED_FOLLOW_THROUGH_FRAMES = (1420, 1430, 1440)
#: Wrist coordinates whose limit margins must stay strictly positive at address and impact.
WRIST_COORDINATES = ("LWInputX", "LWInputY", "RWInputX", "RWInputY")
#: The source turns that elbow about 1 deg per sample there; a solve that falls
#: into the overextended solution jumps about 34 deg.
MAX_ELBOW_STEP_DEG = 5.0


@pytest.fixture(scope="module")
def script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("render_swing_refit", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def golfer(script: ModuleType) -> dict[str, Any]:
    spec, _ = script.load_swing()
    return script.skinned_golfer(spec)


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return json.loads(REPORT.read_text(encoding="utf-8"))


def test_the_largest_step_names_its_coordinate_and_frame() -> None:
    q = np.radians([[0.0, 0.0], [1.0, -2.0], [2.0, 5.0]])
    step = largest_coordinate_step(["a", "b"], q)
    assert (step.coordinate, step.index) == ("b", 1)
    assert step.step_deg == pytest.approx(7.0)


@pytest.mark.parametrize(
    "q", [np.zeros((1, 2)), np.zeros((3, 1)), np.full((2, 2), np.nan)]
)
def test_a_step_needs_two_finite_matching_frames(q: np.ndarray) -> None:
    with pytest.raises(ValueError):
        largest_coordinate_step(["a", "b"], q)


def test_the_report_covers_the_swing_from_address_to_finish(
    script: ModuleType, report: dict[str, Any]
) -> None:
    _, frames = script.load_swing()
    sampled = report["sampled_frames"]
    assert sampled["first"] == 0
    assert sampled["last"] == len(frames) - 1
    assert sampled["stride"] <= 10
    assert sampled["count"] >= len(frames) // 10
    assert list(report["events"]) == ["address", "top", "impact", "finish"]
    assert report["worst_club_carry_m"] <= CLUB_CARRY_TOL_M
    assert report["worst_anchor_error_m"] <= WRIST_ANCHOR_TOL_M
    assert report["wrist_zero_to_cuff_deg"] == {"lead": 0.0, "trail": 0.0}


def test_the_report_matches_its_inputs_and_images(
    script: ModuleType, report: dict[str, Any]
) -> None:
    assert report["bundle_sha256"] == script.sha256(script.BUNDLE)
    assert set(report["images_sha256"]) == {"swing_refit.png", "swing_refit.gif"}
    for name, digest in report["images_sha256"].items():
        assert hashlib.sha256((EVIDENCE / name).read_bytes()).hexdigest() == digest


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_the_drawn_model_is_the_current_skinned_golfer(golfer: dict[str, Any]) -> None:
    subject = golfer["subject"]
    assert subject["hand_visual_backend"] == "skinned_human"
    assert subject["body_visual_backend"] == "skinned_cc0"


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_the_drawn_model_aligns_wrist_zero_to_the_forearm_cuffs(
    golfer: dict[str, Any],
) -> None:
    """Wrist zero sits on both hands' skinned forearm cuffs (#15251 / #15297)."""
    misalignment = wrist_zero_to_cuff_deg(golfer)
    assert set(misalignment) == {"lead", "trail"}
    for side, angle_deg in misalignment.items():
        assert angle_deg <= WRIST_ZERO_TOL_DEG, (side, angle_deg)


def test_the_address_and_impact_wrists_are_not_pinned_at_limits(
    report: dict[str, Any],
) -> None:
    """Cuff-aligned wrist zero keeps address and impact wrists off their limits."""
    for event in ("address", "impact"):
        margins = report["events"][event]["joint_limit_margin_deg"]
        for name in WRIST_COORDINATES:
            assert margins[name] > 0.0, (event, name, margins[name])


@pytest.mark.slow
@pytest.mark.timeout(300)
@pytest.mark.parametrize("event", ["address", "top", "impact", "finish"])
def test_each_event_solves_to_the_committed_figures(
    script: ModuleType, golfer: dict[str, Any], report: dict[str, Any], event: str
) -> None:
    spec, frames = script.load_swing()
    committed = report["events"][event]
    solved = script.solve_frame(spec, golfer, frames[committed["frame"]])
    fresh = script.event_record(committed["frame"], solved)
    for key in ("elbow_flexion_deg", "joint_limit_margin_deg", "forearm_to_cuff_deg"):
        assert fresh[key] == pytest.approx(committed[key], abs=ANGLE_TOL_DEG), key


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_the_trail_elbow_does_not_jump_in_the_follow_through(
    script: ModuleType, golfer: dict[str, Any]
) -> None:
    """A nearly straight source elbow must not flip one frame to overextended."""
    spec, frames = script.load_swing()
    swing = refit_arms_over_swing(spec, golfer, frames[list(STRAIGHT_ELBOW_FRAMES)])
    flexion = [frame.elbow_flexion_deg["trail"] for frame in swing.frames]
    assert np.abs(np.diff(flexion)).max() <= MAX_ELBOW_STEP_DEG, flexion
    assert swing.worst_club_carry_m <= CLUB_CARRY_TOL_M
    assert swing.worst_anchor_error_m <= WRIST_ANCHOR_TOL_M


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_the_trail_elbow_does_not_jump_on_cuff_aligned_follow_through(
    script: ModuleType, golfer: dict[str, Any]
) -> None:
    """Rotating wrist frames onto the cuffs must not pull follow-through into an elbow flip."""
    spec, frames = script.load_swing()
    aligned = align_wrist_zero_to_forearm_cuffs(golfer)
    swing = refit_arms_over_swing(
        spec, aligned, frames[list(ALIGNED_FOLLOW_THROUGH_FRAMES)]
    )
    flexion = [frame.elbow_flexion_deg["trail"] for frame in swing.frames]
    assert np.abs(np.diff(flexion)).max() <= MAX_ELBOW_STEP_DEG, flexion
    assert swing.worst_club_carry_m <= CLUB_CARRY_TOL_M
    assert swing.worst_anchor_error_m <= WRIST_ANCHOR_TOL_M


@pytest.mark.slow
@pytest.mark.timeout(300)
def test_the_lead_elbow_stays_straight_through_impact(
    script: ModuleType, golfer: dict[str, Any], report: dict[str, Any]
) -> None:
    """The trail elbow's bent start must not flip the straight lead elbow."""
    impact = report["events"]["impact"]["frame"]
    spec, frames = script.load_swing()
    swing = refit_arms_over_swing(spec, golfer, frames[[1320, impact, 1330]])
    flexion = [frame.elbow_flexion_deg["lead"] for frame in swing.frames]
    assert np.abs(np.diff(flexion)).max() <= MAX_ELBOW_STEP_DEG, flexion


def test_the_largest_refit_step_is_not_in_the_follow_through(
    report: dict[str, Any],
) -> None:
    """The arms move fastest into impact; a later maximum is a solver jump."""
    impact = report["events"]["impact"]["frame"]
    assert report["largest_step_refit"]["from_frame"] <= impact


@pytest.mark.parametrize("bend", [0.0, -10.0, float("nan"), float("inf")])
def test_a_bent_trail_elbow_start_must_be_a_positive_angle(bend: float) -> None:
    with pytest.raises(ValueError, match="bent_trail_elbow_start_deg"):
        refit_arms_to_club({}, {}, np.zeros(1), bent_trail_elbow_start_deg=bend)


def test_rotated_wrist_coordinates_detects_only_turned_wrist_frames(
    script: ModuleType, golfer: dict[str, Any]
) -> None:
    """Only wrist joints whose follower rotation changed reset to aligned neutral."""
    from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
        apply_skinned_hand_wrists,
    )

    spec, _ = script.load_swing()
    moved = apply_skinned_hand_wrists(spec)
    assert _rotated_wrist_coordinates(spec, moved) == frozenset()
    assert _rotated_wrist_coordinates(golfer, golfer) == frozenset()
    assert _rotated_wrist_coordinates(spec, golfer) == frozenset(WRIST_COORDINATES)
