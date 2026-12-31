"""The replay API must identify which roster input guard refused the data (#17095)."""

from __future__ import annotations

import re

import pytest

from src.shared.python.workspace.necromatcher_roster_replay_readiness import (
    ReplayCompatibilityError,
    RosterReplayReadinessError,
    evaluate_golfer_replay_compatibility,
)
from tests.unit.workspace.test_necromatcher_roster_replay_readiness_16432 import (
    _make_clip,
    _make_replay_clip,
    _make_slot,
    _with,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("field", "value", "band"),
    [
        ("stature_m", 0.5, "[1.2, 2.3]"),
        ("stature_m", 3.0, "[1.2, 2.3]"),
        ("total_mass_kg", 10.0, "[35.0, 160.0]"),
        ("total_mass_kg", 400.0, "[35.0, 160.0]"),
    ],
)
def test_finite_slot_values_must_be_in_range(
    field: str, value: float, band: str
) -> None:
    slot = _with(_make_slot(0), **{field: value})
    reason = re.escape(f"{field} not in {band}")
    with pytest.raises(RosterReplayReadinessError, match=reason):
        evaluate_golfer_replay_compatibility(slot, _make_replay_clip())


@pytest.mark.parametrize(
    "field",
    ["appearance_manifest_sha256", "physics_sha256_before", "physics_sha256_after"],
)
@pytest.mark.parametrize("value", ["z" * 64, "a1" * 31, "A1" * 32, "not-a-sha"])
def test_malformed_digest_is_rejected_before_comparing_physics(
    field: str, value: str
) -> None:
    slot = _with(_make_slot(0), **{field: value})
    with pytest.raises(RosterReplayReadinessError, match=f"{field} invalid sha256"):
        evaluate_golfer_replay_compatibility(slot, _make_replay_clip())


@pytest.mark.parametrize(
    "indices",
    [
        (-1, 8, 14, 19, 29),
        (0, 14, 8, 19, 29),
        (29, 19, 14, 8, 0),
        (0, 8, 14, 14, 29),
        (0, 8, 14, 19, 30),
        (0, 8, 14, 19, -1),
    ],
    ids=["before-start", "swapped", "reversed", "repeated", "past-end", "negative-end"],
)
def test_phase_indices_must_increase_inside_the_clip(indices: tuple[int, ...]) -> None:
    clip = _make_clip({"phase_indices": indices})
    with pytest.raises(ReplayCompatibilityError, match=r"phase_indices$"):
        evaluate_golfer_replay_compatibility(_make_slot(0), clip)
