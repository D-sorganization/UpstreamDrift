"""Stature-scaled GripSpec landmarks and seating lines (#16113, HRG-GB PR-1).

Every landmark is named anatomy, never a person and never a private capture, and
sits at a fraction of the stature-derived hand length, so one description scales
with the subject.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pytest

from src.shared.python.grip_spec import GripSpec
from src.shared.python.grip_spec.landmarks import (
    GRIP_LANDMARK_NAMES,
    LEAD_PALM_DIAGONAL,
    METACARPAL_HEAD_FRACTION,
    REFERENCE_LANDMARK_FRACTIONS,
    SEATING_LINE_NAMES,
    TRAIL_OVERLAP_PINKY_GROOVE,
    TRAIL_PALM_CUP_POCKET,
    TRAIL_PROXIMAL_CREASE,
    address_head_landmarks,
    grip_landmarks,
    v_ray_azimuth_deg,
)

pytestmark = pytest.mark.unit

SHAFT_AXIS = np.array([0.0, 1.0, 0.0])

#: Baselines taken from ``origin/main`` before PR-1. The landmark layer is additive,
#: so the hashed GripSpec field set — and therefore match behaviour — stays frozen.
LEGACY_SPEC_SHA256 = "601903a955b6a6fa5e1c4a761a9b47a6d675e3e69f33bdb4ad5acbe151faba1e"
NEUTRAL_SPEC_SHA256 = "bbdf87c84b97482838991394e803a612543254277c2c33cdc957ebf3044209b1"


def test_panel_landmarks_and_the_four_seating_lines_exist() -> None:
    assert {"lead_hypothenar_heel_pad", "lead_index_proximal_crease"} <= set(
        GRIP_LANDMARK_NAMES
    )
    assert set(SEATING_LINE_NAMES) == {
        LEAD_PALM_DIAGONAL,
        TRAIL_PROXIMAL_CREASE,
        TRAIL_OVERLAP_PINKY_GROOVE,
        TRAIL_PALM_CUP_POCKET,
    }


def test_landmark_names_are_generic_anatomy() -> None:
    names = " ".join((*GRIP_LANDMARK_NAMES, *SEATING_LINE_NAMES))
    assert (
        re.search(r"palmer|woods|nicklaus|watson|faldo|low_thumb_fold", names) is None
    )
    for name in GRIP_LANDMARK_NAMES:
        assert re.fullmatch(r"[a-z][a-z0-9_]*", name), name


@pytest.mark.parametrize("stature_m", [1.55, 1.75, 1.95])
def test_landmarks_are_stature_normalised(stature_m: float) -> None:
    landmarks = grip_landmarks(stature_m)
    for name, offset in REFERENCE_LANDMARK_FRACTIONS.items():
        assert landmarks.point_m(name) == pytest.approx(
            tuple(component * landmarks.hand_length_m for component in offset),
            abs=1e-12,
        )


def test_scaling_is_exactly_proportional_to_stature() -> None:
    short, tall = grip_landmarks(1.60), grip_landmarks(1.92)
    ratio = tall.hand_length_m / short.hand_length_m
    assert ratio == pytest.approx(1.92 / 1.60)
    for name in GRIP_LANDMARK_NAMES:
        assert tall.point_m(name) == pytest.approx(
            np.asarray(short.point_m(name)) * ratio, abs=1e-12
        )


def test_knuckle_line_comes_from_the_governed_de_leva_rows() -> None:
    """0.458 hand lengths is the crease-to-knuckle over crease-to-fingertip ratio."""
    assert 0.40 < METACARPAL_HEAD_FRACTION < 0.52


@pytest.mark.parametrize(
    "line_name",
    [
        LEAD_PALM_DIAGONAL,
        TRAIL_PROXIMAL_CREASE,
        TRAIL_OVERLAP_PINKY_GROOVE,
        TRAIL_PALM_CUP_POCKET,
    ],
)
def test_seating_lines_join_two_named_landmarks(line_name: str) -> None:
    line = grip_landmarks(1.78).seating_line(line_name)
    assert {line.start_name, line.end_name} <= set(GRIP_LANDMARK_NAMES)
    assert line.length_m() > 0.0
    assert np.linalg.norm(line.direction()) == pytest.approx(1.0, abs=1e-12)


def test_lead_palm_diagonal_is_measured_not_hardcoded() -> None:
    azimuth = grip_landmarks(1.75).seating_line(LEAD_PALM_DIAGONAL).azimuth_deg()
    assert 20.0 < azimuth < 70.0
    assert abs(azimuth - 40.0) > 1.0
    invariant = grip_landmarks(1.55).seating_line(LEAD_PALM_DIAGONAL).azimuth_deg()
    assert invariant == pytest.approx(azimuth, abs=1e-9)


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf, 0.5, 2.6, 3.0])
def test_invalid_stature_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        grip_landmarks(bad)
    with pytest.raises(ValueError):
        address_head_landmarks(bad)


@pytest.mark.parametrize("bad", [True, "1.75", None, (1.75,)])
def test_non_numeric_stature_is_rejected(bad: Any) -> None:
    with pytest.raises(TypeError):
        grip_landmarks(bad)  # type: ignore[arg-type]


def test_unknown_landmark_or_line_is_rejected() -> None:
    landmarks = grip_landmarks(1.75)
    with pytest.raises(ValueError, match="unknown grip landmark"):
        landmarks.point_m("thenar_eminence")
    with pytest.raises(ValueError, match="unknown grip seating line"):
        landmarks.seating_line("lead_thumb_wrap")


def test_v_ray_is_measured_against_the_chin_and_right_eye() -> None:
    head = address_head_landmarks(1.75)
    assert head.chin_m[2] > 0.0 < head.right_eye_m[2] - head.chin_m[2]
    assert head.right_eye_m[0] > head.chin_m[0]  # the right eye sits trail of centre
    zero = v_ray_azimuth_deg(head, shaft_axis=SHAFT_AXIS)
    assert v_ray_azimuth_deg(
        head, shaft_axis=SHAFT_AXIS, roll_deg=12.0
    ) - zero == pytest.approx(12.0, abs=1e-9)
    assert v_ray_azimuth_deg(head, shaft_axis=SHAFT_AXIS, roll_deg=-12.0) < zero
    assert v_ray_azimuth_deg(
        address_head_landmarks(1.95), shaft_axis=SHAFT_AXIS
    ) == pytest.approx(zero, abs=1e-9)


def test_grip_spec_carries_the_landmarks_without_digest_drift() -> None:
    legacy, neutral = GripSpec.legacy(), GripSpec.neutral()
    assert legacy.spec_sha256 == LEGACY_SPEC_SHA256
    assert neutral.spec_sha256 == NEUTRAL_SPEC_SHA256
    assert legacy.grip_landmarks().seating_line(LEAD_PALM_DIAGONAL).length_m() > 0.0
    assert legacy.grip_landmarks().hand_length_m == pytest.approx(
        legacy.hand_size.length_m
    )
    assert legacy.grip_landmarks().stature_m == pytest.approx(
        neutral.grip_landmarks().stature_m
    )


def test_degenerate_v_ray_reference_is_refused() -> None:
    """A shaft axis that swallows a reference bearing has no V-ray plane at all."""
    head = address_head_landmarks(1.75)
    with pytest.raises(ValueError, match="along the shaft axis"):
        v_ray_azimuth_deg(head, shaft_axis=np.asarray(head.chin_m, dtype=float))
    with pytest.raises(ValueError, match="along the shaft axis"):
        v_ray_azimuth_deg(head, shaft_axis=(0.0, 0.0, 1.0))
