"""Wrist zero turned onto the skinned hands' forearm cuffs (#15297).

``apply_skinned_hand_wrists`` moves the wrist joints to the skinned wrists but
keeps the old fitted grip's turn, so a wrist at zero leaves the forearm tens
of degrees from the forearm the skinned hand is posed with: an address then
reads as a wrist near a limit. ``align_wrist_zero_to_forearm_cuffs`` turns
each wrist joint's frame so zero is the forearm along the cuff.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.execution.skinned_hand_wrists import (
    align_wrist_zero_to_forearm_cuffs,
    apply_skinned_hand_wrists,
    wrist_joints_in_club_m,
    wrist_zero_to_cuff_deg,
)

pytestmark = [pytest.mark.unit, pytest.mark.slow, pytest.mark.timeout(600)]
ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / "docs/development/full_body_models/full_body_spec_anthro_driver_v2.json"
SIDES = ("lead", "trail")
#: Wrist zero must sit this close to the cuff after the alignment (deg).
ALIGNED_DEG = 1e-6
#: Before it, both wrists are further than this from their cuffs (deg).
MISALIGNED_DEG = 40.0


@pytest.fixture(scope="module")
def moved() -> dict[str, Any]:
    return apply_skinned_hand_wrists(json.loads(SPEC.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def aligned(moved: dict[str, Any]) -> dict[str, Any]:
    return align_wrist_zero_to_forearm_cuffs(moved)


def _wrist_turns(document: dict[str, Any]) -> list[np.ndarray]:
    return [
        np.asarray(joint["child_to_follower"], dtype=float)[:3, :3]
        for joint in document["joints"]
        if joint["child"].endswith(("Clubface Vector", "RHandStandoff"))
    ]


def test_the_moved_wrists_keep_a_zero_far_from_the_cuffs(moved) -> None:
    before = wrist_zero_to_cuff_deg(moved)
    assert set(before) == set(SIDES)
    for side in SIDES:
        assert before[side] > MISALIGNED_DEG


def test_alignment_puts_wrist_zero_on_the_cuffs(aligned) -> None:
    after = wrist_zero_to_cuff_deg(aligned)
    for side in SIDES:
        assert after[side] <= ALIGNED_DEG


def test_only_the_wrist_joint_turns_change(moved, aligned) -> None:
    untouched = copy.deepcopy(moved)
    align_wrist_zero_to_forearm_cuffs(moved)
    assert moved == untouched  # the input is never mutated
    # The hands stay where they are on the club: joint centres, the weld, the
    # bodies and the frames are as they were.
    was, now = wrist_joints_in_club_m(moved), wrist_joints_in_club_m(aligned)
    for side in SIDES:
        np.testing.assert_allclose(now[side], was[side], atol=1e-12)
    for key in ("closure", "bodies", "frames", "subject", "spec_revision"):
        assert aligned[key] == moved[key]
    turns = _wrist_turns(aligned)
    assert len(turns) == 2
    for turn, old in zip(turns, _wrist_turns(moved), strict=True):
        np.testing.assert_allclose(turn.T @ turn, np.eye(3), atol=1e-12)
        assert np.linalg.det(turn) == pytest.approx(1.0, abs=1e-12)
        assert not np.allclose(turn, old, atol=1e-3)


def test_aligning_twice_changes_nothing(aligned) -> None:
    assert align_wrist_zero_to_forearm_cuffs(aligned) == aligned


def test_a_document_without_skinned_hands_is_refused(moved) -> None:
    capsule = copy.deepcopy(moved)
    capsule["subject"]["hand_visual_backend"] = "capsule"
    with pytest.raises(ValueError, match="skinned_human"):
        align_wrist_zero_to_forearm_cuffs(capsule)
