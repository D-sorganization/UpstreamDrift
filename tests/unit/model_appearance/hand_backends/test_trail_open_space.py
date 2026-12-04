"""Open space between the trail hand and what it closes on (#15278, epic #15150).

Owner review 2026-11-18: the trail hand shows a lot of open space; it should
be more closed and compressed on the grip. This is the measure of that space.
Every tolerance comes from ``scripts/config/hand_visual_quality.json``.
"""

from __future__ import annotations

import dataclasses
from typing import cast

import numpy as np
import pytest

from src.shared.python.model_appearance.hand_backends.qa import (
    load_hand_visual_quality,
    open_space_gaps_m,
)
from tests.unit.model_appearance.hand_backends.test_skinned_human import _pair

pytestmark = pytest.mark.unit

_Q = load_hand_visual_quality()
_BONES = tuple(str(b) for b in cast(list[str], _Q["trail_open_space_bones"]))
_FACING = float(_Q["trail_open_space_facing"])


def _gaps(lead, trail) -> np.ndarray:
    return open_space_gaps_m(trail, lead, bones=_BONES, min_facing=_FACING)


def _moved_away(hand, offset_m: float):
    """``hand`` carried ``offset_m`` along ``x``, out of reach of the other."""
    mesh = dataclasses.replace(
        hand.mesh, vertices=hand.mesh.vertices + np.array([offset_m, 0.0, 0.0])
    )
    return dataclasses.replace(hand, mesh=mesh)


def test_the_open_space_measure_refuses_bad_settings() -> None:
    pair = _pair()
    for facing in (0.0, 1.0, -0.2):
        with pytest.raises(ValueError, match="min_facing"):
            open_space_gaps_m(
                pair["trail"], pair["lead"], bones=_BONES, min_facing=facing
            )
    with pytest.raises(ValueError, match="bones"):
        open_space_gaps_m(pair["trail"], pair["lead"], bones=(), min_facing=_FACING)


def test_the_other_hand_only_closes_space() -> None:
    """The lead hand can only shorten a gap: taken out of reach, every gap is
    the trail skin's radial gap to the grip, and with it in place none is
    longer than that."""
    pair = _pair()
    near = _gaps(pair["lead"], pair["trail"])
    alone = _gaps(_moved_away(pair["lead"], 1.0), pair["trail"])
    assert len(near) == len(alone) > 0
    assert np.all(near <= alone + 1e-12)
    assert np.any(near < alone), "the lead hand closes none of the trail's space"


def test_the_trail_hand_holds_no_more_open_space_than_measured() -> None:
    """No regression past the space measured on 2026-12-03 (see the setting's
    note). The owner's target, a more closed hand, is not met by this: the
    ceilings only stop the hand from opening further."""
    pair = _pair()
    gaps = _gaps(pair["lead"], pair["trail"])
    median = float(np.median(gaps))
    share = float(np.mean(gaps > float(_Q["trail_open_space_m"])))
    assert median <= float(_Q["max_trail_open_space_median_m"]), (
        f"median open space {median * 1e3:.2f} mm"
    )
    assert share <= float(_Q["max_trail_open_space_share"]), (
        f"share of grip-facing skin standing open {share:.3f}"
    )
