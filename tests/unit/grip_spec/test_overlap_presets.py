"""Generic overlap presets with a real signed shaft-roll dimension (#16113).

The published presets moved knuckle contact azimuth only, so lead and trail palms
kept identical rotations and weak / neutral / strong were not separable. These three
generic presets vary signed shaft-axis roll and nothing else.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.grip_spec import GripSpec
from src.shared.python.grip_spec.landmarks import (
    LEAD_PALM_DIAGONAL,
    TRAIL_PALM_CUP_POCKET,
)
from src.shared.python.grip_spec.overlap import (
    OVERLAP_PRESET_NAMES,
    OVERLAP_SHAFT_ROLL_DEG,
    address_v_ray_deg,
    hand_size_for_stature,
    overlap_preset,
    preset_wrist_set_deg,
    require_overlap_preset,
)
from src.shared.python.grip_spec.shaft_roll import SHAFT_ROLL_RANGE_DEG
from src.shared.python.grip_spec.wrist_set import DEFAULT_WRIST_SET_PRIOR

pytestmark = pytest.mark.unit


def test_only_the_three_generic_preset_names_exist() -> None:
    assert OVERLAP_PRESET_NAMES == ("weak_overlap", "neutral_overlap", "strong_overlap")
    for name in OVERLAP_PRESET_NAMES:
        assert re.fullmatch(r"(weak|neutral|strong)_overlap", name), name


def test_module_carries_no_person_or_private_capture_provenance() -> None:
    from src.shared.python.grip_spec import overlap as module

    text = Path(str(module.__file__)).read_text(encoding="utf-8").lower()
    assert (
        re.search(r"palmer|woods|nicklaus|watson|faldo|low_thumb_fold|snow owl", text)
        is None
    )
    assert re.search(r"[a-z]:\\users|/users/|\.fits\b|d-sport", text) is None


def test_signed_shaft_roll_is_strictly_monotonic_across_the_ladder() -> None:
    """The panel's core defect: strength was not a degree of freedom at all."""
    rolls = [OVERLAP_SHAFT_ROLL_DEG[name] for name in OVERLAP_PRESET_NAMES]
    assert rolls == sorted(rolls) and rolls[0] < rolls[1] < rolls[2]
    assert [b - a for a, b in zip(rolls, rolls[1:], strict=False)] == [12.0, 12.0]


@pytest.mark.parametrize("name", OVERLAP_PRESET_NAMES)
def test_preset_changes_only_the_signed_shaft_roll(name: str) -> None:
    preset, neutral = overlap_preset(name), overlap_preset("neutral_overlap")
    for side in ("lead", "trail"):
        got, base = getattr(preset, side), getattr(neutral, side)
        assert got.shaft_roll_deg == pytest.approx(OVERLAP_SHAFT_ROLL_DEG[name])
        changed = {
            f for f in got.__dataclass_fields__ if getattr(got, f) != getattr(base, f)
        }
        assert changed <= {"shaft_roll_deg"}
    # Lead and trail must turn the same signed way, or strength is not one dial.
    assert (preset.lead.shaft_roll_deg > 0.0) == (preset.trail.shaft_roll_deg > 0.0)


@pytest.mark.parametrize("name", OVERLAP_PRESET_NAMES)
def test_every_preset_round_trips_and_stays_in_range(name: str) -> None:
    preset = overlap_preset(name)
    assert isinstance(preset, GripSpec)
    assert GripSpec.from_dict(preset.to_dict()) == preset
    assert (
        SHAFT_ROLL_RANGE_DEG[0]
        <= OVERLAP_SHAFT_ROLL_DEG[name]
        <= SHAFT_ROLL_RANGE_DEG[1]
    )
    assert abs(OVERLAP_SHAFT_ROLL_DEG[name]) <= 45.0


def test_strength_ladder_moves_roll_without_moving_the_wrist_set() -> None:
    """The whole ladder is shaft roll, so gamma cannot be quietly absorbing it."""
    gammas = [
        preset_wrist_set_deg(overlap_preset(name)) for name in OVERLAP_PRESET_NAMES
    ]
    assert len({OVERLAP_SHAFT_ROLL_DEG[name] for name in OVERLAP_PRESET_NAMES}) == 3
    assert len(set(gammas)) == 1
    for gamma in gammas:
        assert gamma == pytest.approx(0.0, abs=1e-12)
        assert DEFAULT_WRIST_SET_PRIOR.contains(gamma)


@pytest.mark.parametrize("name", OVERLAP_PRESET_NAMES)
def test_landmarks_and_seating_lines_come_with_the_preset(name: str) -> None:
    landmarks = overlap_preset(name).grip_landmarks()
    assert landmarks.seating_line(LEAD_PALM_DIAGONAL).length_m() > 0.0
    assert landmarks.seating_line(TRAIL_PALM_CUP_POCKET).length_m() > 0.0


def test_address_v_ray_tracks_the_signed_roll_ladder() -> None:
    """V-rays read at address against the chin and right-eye landmarks."""
    rays = [address_v_ray_deg(name) for name in OVERLAP_PRESET_NAMES]
    assert rays == sorted(rays)
    assert rays[2] - rays[0] == pytest.approx(24.0, abs=1e-9)
    assert rays[0] < 0.0 < rays[1]  # weak leads the chin, neutral sweeps toward the eye


def test_stature_override_scales_the_hand_not_the_authored_angles() -> None:
    tall, short = (
        overlap_preset("neutral_overlap", stature_m=1.98),
        overlap_preset("neutral_overlap", stature_m=1.52),
    )
    assert tall.hand_size.length_m > short.hand_size.length_m
    assert tall.hand_size.length_m == pytest.approx(
        hand_size_for_stature(1.98).length_m
    )
    assert tall.grip_landmarks().hand_length_m == pytest.approx(tall.hand_size.length_m)
    assert tall.grip_landmarks().stature_m == pytest.approx(1.98)
    assert tall.lead.shaft_roll_deg == pytest.approx(short.lead.shaft_roll_deg)
    assert tall.spec_sha256 != short.spec_sha256


@pytest.mark.parametrize(
    "bad", ["", "strong", "palmer_overlap", "STRONG_OVERLAP", "weakInterlock"]
)
def test_unknown_preset_name_is_rejected(bad: str) -> None:
    with pytest.raises(ValueError, match="unknown overlap preset"):
        overlap_preset(bad)
    with pytest.raises(ValueError, match="unknown overlap preset"):
        require_overlap_preset(bad)


@pytest.mark.parametrize("bad", [None, 7, ("weak_overlap",), math.nan])
def test_non_string_preset_name_is_rejected(bad: Any) -> None:
    with pytest.raises(TypeError):
        overlap_preset(bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad_stature", [0.0, 2.9, math.nan, "1.75", True, (1.75,)])
def test_invalid_stature_override_is_rejected(bad_stature: Any) -> None:
    # ``None`` is deliberately excluded: it is the documented "no override" sentinel.
    with pytest.raises((TypeError, ValueError)):
        overlap_preset("neutral_overlap", stature_m=bad_stature)  # type: ignore[arg-type]
