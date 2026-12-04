"""Shot-card impact -> impact-zone slow motion on current simulations (#15524).

Current simulations reach the results panel as a Shot card summary (a contact
verdict and the swing time the face meets the ball), not as a contact-solver
summary. These tests pin the Qt-free adapter from that point impact to the
slow-motion window, and that the window really slows the playback there.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.tools.model_explorer.impact_zone_playback import ImpactZonePlayback
from src.tools.model_explorer.impact_zone_window import (
    DEFAULT_MIN_HALF_WIDTH_S,
    DEFAULT_PAD_S,
    ImpactZoneWindow,
    shot_impact_window,
)
from src.tools.model_explorer.playback_clock import PlaybackClock

pytestmark = pytest.mark.unit

TIME = np.linspace(0.0, 2.0, 201)  # 100 Hz over 2 s


def test_contact_centres_the_zone_on_the_impact_time() -> None:
    win = shot_impact_window(True, 1.0, TIME)
    assert win == ImpactZoneWindow(
        impact_s=1.0, half_width_s=max(DEFAULT_PAD_S, DEFAULT_MIN_HALF_WIDTH_S)
    )


def test_padding_and_floor_set_the_half_width() -> None:
    assert shot_impact_window(True, 1.0, TIME, pad_s=0.05) == ImpactZoneWindow(
        1.0, 0.05
    )
    win = shot_impact_window(True, 1.0, TIME, pad_s=0.0, min_half_width_s=0.02)
    assert win == ImpactZoneWindow(1.0, 0.02)


@pytest.mark.parametrize(
    ("contact", "impact_time_s"),
    [
        (False, 1.0),  # a missed ball has no impact to slow down
        (True, None),  # impact time not computed
        (True, math.nan),
        (True, math.inf),
        (True, -0.5),  # before the run
        (True, 2.5),  # after the run
    ],
)
def test_no_usable_impact_fails_closed(
    contact: bool, impact_time_s: float | None
) -> None:
    assert shot_impact_window(contact, impact_time_s, TIME) is None


def test_bool_is_not_a_time() -> None:
    assert shot_impact_window(True, True, TIME) is None  # type: ignore[arg-type]


def test_empty_run_has_no_window() -> None:
    assert shot_impact_window(True, 0.0, np.array([], dtype=float)) is None


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"pad_s": -0.01}, "pad_s"),
        ({"pad_s": math.nan}, "pad_s"),
        ({"min_half_width_s": 0.0}, "min_half_width_s"),
    ],
)
def test_invalid_padding_is_a_contract_violation(
    kwargs: dict[str, float], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        shot_impact_window(True, 1.0, TIME, **kwargs)


def test_the_shot_window_slows_playback_only_around_impact() -> None:
    """Integration: shot impact -> window -> switchable playback clock."""
    win = shot_impact_window(True, 1.0, TIME, pad_s=0.1)
    assert win is not None
    pb = ImpactZonePlayback(TIME, (win.impact_s, win.half_width_s), slow_factor=0.1)
    plain = PlaybackClock(TIME)
    pb.set_enabled(True, now_s=0.0)
    start = int(np.searchsorted(TIME, 0.95))
    pb.start(start, now_s=0.0)
    plain.start(start, now_s=0.0)
    # Inside the zone ten wall-clock hundredths advance one sample, not ten.
    assert pb.frame_at(0.1) - start < plain.frame_at(0.1) - start
    assert pb.frame_at(0.1) - start <= 1
    # A full pass takes longer than the run: the slow zone stretches it.
    assert pb.loop_wall_s > 2.0
