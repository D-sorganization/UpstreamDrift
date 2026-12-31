"""Lead-hand diagonal seat and staged curl plan (#16112, HRG-GB PR-2).

Contracts: the seat comes off the named heel-pad -> index-crease diagonal, not the hard-coded
40 deg palm tilt; the fingers curl before the thumb and a plan saying otherwise is refused,
not reordered; metres scale with the subject while angles do not. No frozen mesh moves here.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from src.shared.python.grip_spec import (
    LEAD_CURL_STAGES,
    GripSpec,
    lead_curl_stages,
    lead_diagonal_seat,
    lead_finger_order,
)
from src.shared.python.grip_spec.defaults import (
    LEAD_FINGERS_STAGE,
    LEGACY_CLUB_CROSS_ANGLE_DEG,
)
from src.shared.python.grip_spec.landmarks import LEAD_PALM_DIAGONAL
from src.shared.python.grip_spec.types import HandSize

pytestmark = pytest.mark.unit

LEGACY_TILT = LEGACY_CLUB_CROSS_ANGLE_DEG


def _spec(length_m: float | None = None, **kwargs: Any) -> GripSpec:
    spec = GripSpec.neutral(**kwargs)
    if length_m is None:
        return spec
    return replace(spec, hand_size=HandSize(length_m=length_m))


def test_seat_resolves_only_through_the_two_named_landmarks() -> None:
    landmarks = _spec().grip_landmarks()
    line = landmarks.seating_line(LEAD_PALM_DIAGONAL)
    seat = lead_diagonal_seat(_spec())
    assert seat.heel_pad_m == pytest.approx(
        landmarks.point_m("lead_hypothenar_heel_pad")
    )
    assert seat.index_crease_m == pytest.approx(
        landmarks.point_m("lead_index_proximal_crease")
    )
    assert seat.axis_m == pytest.approx(line.direction())
    assert seat.span_m == pytest.approx(line.length_m())
    # The seat is one line of unit direction: both named landmarks sit on its axis.
    axis = np.asarray(seat.axis_m)
    offset = np.asarray(seat.index_crease_m) - np.asarray(seat.heel_pad_m)
    assert np.linalg.norm(axis) == pytest.approx(1.0, abs=1e-12)
    assert float(np.linalg.norm(np.cross(offset, axis))) < 1e-12


def test_seat_azimuth_is_measured_and_not_the_legacy_palm_tilt() -> None:
    seat = lead_diagonal_seat(_spec())
    measured = _spec().grip_landmarks().seating_line(LEAD_PALM_DIAGONAL).azimuth_deg()
    assert seat.azimuth_deg == pytest.approx(measured)
    # A real diagonal cannot coincide with the literal, and the reading stays inside the
    # band HandGripSpec.club_cross_angle_deg accepts.
    assert 0.0 < seat.azimuth_deg < 90.0
    assert abs(seat.azimuth_deg - LEGACY_TILT) > 1.0


def test_seat_scales_with_the_subject_and_mirrors_for_a_left_handed_one() -> None:
    short, tall = lead_diagonal_seat(_spec(0.160)), lead_diagonal_seat(_spec(0.200))
    assert tall.span_m / short.span_m == pytest.approx(0.200 / 0.160, rel=1e-9)
    assert tall.azimuth_deg == pytest.approx(short.azimuth_deg, abs=1e-9)
    assert tall.axis_m == pytest.approx(short.axis_m, abs=1e-9)
    right = lead_diagonal_seat(_spec())
    left = lead_diagonal_seat(_spec(handedness="left"))
    assert left.heel_pad_m == pytest.approx(
        [-right.heel_pad_m[0], *right.heel_pad_m[1:]]
    )
    assert left.axis_m == pytest.approx([-right.axis_m[0], *right.axis_m[1:]])
    assert left.azimuth_deg == pytest.approx(-right.azimuth_deg)
    assert left.span_m == pytest.approx(right.span_m)


def test_deviation_reports_the_roll_still_needed_to_seat_the_hand() -> None:
    seat = lead_diagonal_seat(_spec())
    assert seat.deviation_deg(LEGACY_TILT) == pytest.approx(
        seat.azimuth_deg - LEGACY_TILT
    )
    assert seat.deviation_deg(seat.azimuth_deg) == pytest.approx(0.0, abs=1e-12)
    assert seat.deviation_deg(LEGACY_TILT + 10.0) == pytest.approx(
        seat.deviation_deg(LEGACY_TILT) - 10.0
    )


@pytest.mark.parametrize("authored", [-1.0, 91.0, math.nan, math.inf, "40", True])
def test_deviation_refuses_a_cross_angle_outside_the_authored_band(
    authored: Any,
) -> None:
    with pytest.raises((ValueError, TypeError)):
        lead_diagonal_seat(_spec()).deviation_deg(authored)


def test_default_plan_is_the_authored_lead_stages_with_the_thumb_last() -> None:
    for spec in (_spec(), _spec(handedness="left")):
        plan = lead_curl_stages(spec)
        assert tuple(stage.name for stage in plan) == LEAD_CURL_STAGES
        assert tuple(stage.ordinal for stage in plan) == tuple(range(len(plan)))
        assert tuple(stage.channel for stage in plan) == (
            "seat",
            "fingers",
            "palm",
            "thumb",
        )


@pytest.mark.parametrize(
    "tokens",
    [
        ("lead_flat_pose", "lead_thumb_press", LEAD_FINGERS_STAGE),
        ("lead_thumb_press", "lead_flat_pose", LEAD_FINGERS_STAGE),
        ("lead_thumb_press",),
        ("lead_palm_wrap", "lead_thumb_press", LEAD_FINGERS_STAGE),
        (LEAD_FINGERS_STAGE, LEAD_FINGERS_STAGE),
    ],
    ids=["thumb_after_pose", "thumb_first", "thumb_only", "thumb_before", "duplicated"],
)
def test_an_illegally_authored_lead_plan_is_refused(tokens: tuple[str, ...]) -> None:
    spec = replace(GripSpec.neutral(), curl_order=tokens)
    with pytest.raises(ValueError, match="before|twice"):
        lead_curl_stages(spec)


def test_lead_trail_and_legacy_tokens_are_classified_apart() -> None:
    spec = replace(
        GripSpec.neutral(),
        curl_order=(
            "lead_flat_pose",
            "little",
            "ring",
            "middle",
            "index",
            "trail_pinky",
        ),
    )
    plan = lead_curl_stages(spec)
    assert tuple(stage.name for stage in plan) == tuple(spec.curl_order[:-1])
    assert tuple(stage.channel for stage in plan) == (
        "seat",
        "fingers",
        "fingers",
        "fingers",
        "fingers",
    )


def test_finger_order_follows_the_authored_plan() -> None:
    assert lead_finger_order(_spec()) == ("index", "middle", "ring", "little")
    assert lead_finger_order(_spec(0.230)) == ("index", "middle", "ring", "little")
    spec = replace(
        GripSpec.neutral(),
        curl_order=("lead_flat_pose", "ring", "index", "little", "middle"),
    )
    assert lead_finger_order(spec) == ("ring", "index", "little", "middle")


@pytest.mark.parametrize("bad", [None, "curl", 3, object()])
def test_the_builders_require_a_grip_spec(bad: Any) -> None:
    for builder in (lead_diagonal_seat, lead_curl_stages, lead_finger_order):
        with pytest.raises(TypeError):
            builder(bad)


def test_interleaved_foreign_stages_do_not_consume_lead_ordinals() -> None:
    """Only explicitly named fingers survive, in their authored order."""
    tokens = ("trail_pinky", "ring", "extra", "little", "extra", "lead_thumb_press")
    spec = replace(GripSpec.neutral(), curl_order=tokens)
    plan = lead_curl_stages(spec)
    assert [(s.name, s.channel, s.ordinal) for s in plan] == [
        ("ring", "fingers", 0),
        ("little", "fingers", 1),
        ("lead_thumb_press", "thumb", 2),
    ]
    assert lead_finger_order(spec) == ("ring", "little")


@pytest.mark.parametrize(
    ("tokens", "error"),
    [
        (("ring", "trail_pinky", "ring"), "twice"),
        (("ring", "lead_thumb_press", "little"), "before"),
    ],
)
def test_finger_order_refuses_invalid_individual_stages(
    tokens: tuple[str, ...], error: str
) -> None:
    """A thumb after just the first finger is still too early."""
    spec = replace(GripSpec.neutral(), curl_order=tokens)
    with pytest.raises(ValueError, match=error):
        lead_finger_order(spec)
