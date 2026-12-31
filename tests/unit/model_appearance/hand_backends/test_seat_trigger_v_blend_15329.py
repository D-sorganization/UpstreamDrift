"""A trail seat may set its trigger, its thumb's V and its wrist blend (#15329).

The hand settings already hold a trigger spread, a thumb target and a wrist
blend per hand; a seat of ``owner_trail_seats`` names its own, so that a seat
can be tried without moving the hands of every other seat.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from src.shared.python.model_appearance import skinned_club_hands as sch
from src.shared.python.model_appearance.hand_backends.qa import (
    load_hand_visual_quality,
)
from src.shared.python.model_appearance.hand_backends.skinned_settings import (
    default_settings,
)

pytestmark = pytest.mark.unit

_TRIAL = "trial"
SeatOf = Callable[[dict[str, Any]], sch.TrailSeat]


@pytest.fixture
def seat_of(monkeypatch: pytest.MonkeyPatch) -> SeatOf:
    """The seat a ``owner_trail_seats`` entry gives, without shipping one."""

    def build(entry: dict[str, Any]) -> sch.TrailSeat:
        quality = dict(load_hand_visual_quality())
        quality["owner_trail_seats"] = {_TRIAL: entry}
        monkeypatch.setattr(sch, "load_hand_visual_quality", lambda: quality)
        return sch.trail_seat(_TRIAL)

    return build


def test_a_seat_sets_the_trail_trigger_thumb_v_and_wrist_blend(seat_of: SeatOf) -> None:
    usual = default_settings()
    settings = sch.seat_settings(
        seat_of(
            {
                "trigger_spread_deg": 18.0,
                "thumb_target": "knuckle",
                "wrist_blend_half_width_m": 0.05,
            }
        )
    )
    spread, blend = settings.side_close_trigger_spread_deg, settings.wrist_blend_m
    lead_spread = dict(usual.side_close_trigger_spread_deg)["lead"]
    assert dict(spread) == {"lead": lead_spread, "trail": 18.0}
    assert dict(blend) == {"lead": dict(usual.wrist_blend_m)["lead"], "trail": 0.05}
    assert settings.with_thumb_target("trail").thumb_toward_index_target == "knuckle"
    assert settings.with_thumb_target("lead") is settings
    assert settings.wrist_deg == usual.wrist_deg
    assert settings.metacarpal_arch == usual.metacarpal_arch


def test_a_seat_that_names_the_usual_values_changes_nothing(seat_of: SeatOf) -> None:
    usual = default_settings()
    assert sch.seat_settings(seat_of({})) is usual
    named = {
        "trigger_spread_deg": dict(usual.side_close_trigger_spread_deg)["trail"],
        "thumb_target": usual.thumb_toward_index_target,
        "wrist_blend_half_width_m": dict(usual.wrist_blend_m)["trail"],
    }
    assert sch.seat_settings(seat_of(named)) is usual


def test_a_seat_may_close_the_trigger_finger(seat_of: SeatOf) -> None:
    """Zero is a setting, not a seat that says nothing."""
    settings = sch.seat_settings(seat_of({"trigger_spread_deg": 0.0}))
    assert dict(settings.side_close_trigger_spread_deg)["trail"] == 0.0


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"trigger_spread_deg": -1.0}, "trigger_spread_deg"),
        ({"trigger_spread_deg": float("nan")}, "trigger_spread_deg"),
        ({"wrist_blend_half_width_m": -0.01}, "wrist_blend_half_width_m"),
        ({"thumb_target": "wrist"}, "thumb_target"),
        ({"trigger_spred_deg": 10.0}, "trigger_spred_deg"),
    ],
)
def test_a_seat_with_a_bad_value_or_key_is_refused(
    seat_of: SeatOf, entry: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        seat_of(entry)
