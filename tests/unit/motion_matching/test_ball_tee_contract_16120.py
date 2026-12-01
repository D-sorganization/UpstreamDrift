"""#16120: the replay ball rests on the ground or a legal tee, never buried.

``ImpactForce.at_address`` centres the ball at the address face-centre height.
Its tee height (face-centre z minus ball radius minus the lane's ground) must
lie in ``[0, MAX_TEE_HEIGHT_M]``: below zero the ball is in the ground, above
the Rules of Golf 4 in tee no legal tee holds it. Out of range fails closed,
naming the measured height; the ball is never moved to fit.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.model_appearance.ball import (
    BALL_RADIUS_M,
    MAX_TEE_HEIGHT_M,
    TeeHeightWarning,
    teed_ball_at_address,
)
from src.shared.python.motion_matching.club_models import (
    CLUBS,
    _address_ground_normal,
    address_lie_deg,
    sole_point_m,
)
from src.shared.python.motion_matching.impact_force import ImpactForce

pytestmark = pytest.mark.unit

GROUND_M = 0.00026  # driver capture lane ground


def _plan() -> ImpactForce:
    return ImpactForce(
        frame="face",
        point_in_frame=np.zeros(3),
        axis_in_frame=np.array([0.0, -1.0, 0.0]),
        t_start_s=1.0,
        swing_span_s=(0.0, 2.0),
    )


def _poses(face_z_m: float):  # noqa: ANN202
    pose = np.eye(4)
    pose[:3, 3] = (0.15, 0.03, face_z_m)
    return lambda _q: {"face": pose}


def test_max_tee_is_the_rules_of_golf_four_inches() -> None:
    assert abs(MAX_TEE_HEIGHT_M - 0.1016) < 1e-12


@pytest.mark.parametrize(
    "face_z_m",
    [GROUND_M + BALL_RADIUS_M, 0.04, 0.1099, GROUND_M + BALL_RADIUS_M + 0.1016],
)
def test_teed_ball_keeps_the_face_height_and_clears_the_ground(face_z_m: float) -> None:
    plan = _plan().at_address(np.zeros(1), _poses(face_z_m), ground_height_m=GROUND_M)
    ball = np.asarray(plan.ball_centre_m)
    assert ball[2] == pytest.approx(face_z_m)
    assert ball[2] - BALL_RADIUS_M >= GROUND_M - 1e-12


def test_a_face_below_the_resting_ball_fails_closed() -> None:
    """The driver run without --fix-club-markers: face centre at -5.6 mm."""
    with pytest.raises(ValueError, match="below the ground"):
        _plan().at_address(np.zeros(1), _poses(-0.0056), ground_height_m=GROUND_M)


@pytest.mark.parametrize(
    "face_z_m",
    [
        0.1279,  # committed anthro_driver_seeds Capture-A receipt: 106.3 mm tee
        0.1704,  # canonical rerun at 832f01c9e2: 148.8 mm tee
    ],
)
def test_a_ball_above_a_legal_tee_fails_closed(face_z_m: float) -> None:
    with pytest.raises(ValueError, match="Rules of Golf"):
        _plan().at_address(np.zeros(1), _poses(face_z_m), ground_height_m=GROUND_M)


def test_unsoled_legacy_plan_warns_instead_of_refusing_a_tall_tee() -> None:
    face = (0.15, 0.03, GROUND_M + BALL_RADIUS_M + 0.1063)
    with pytest.warns(TeeHeightWarning, match="Rules of Golf") as record:
        ball = teed_ball_at_address(
            face, (0.0, -1.0, 0.0), ground_height_m=GROUND_M, enforce_max_tee=False
        )
    assert record[0].message.tee_height_m == pytest.approx(0.1063, abs=1e-12)
    assert ball[2] == pytest.approx(face[2])  # never moved to fit
    with pytest.raises(ValueError, match="below the ground"):  # floor stays hard
        teed_ball_at_address(
            (0.0, 0.0, GROUND_M),
            (0.0, -1.0, 0.0),
            ground_height_m=GROUND_M,
            enforce_max_tee=False,
        )


def test_plan_enforces_the_cap_only_when_the_document_states_its_sole() -> None:
    from src.shared.python.motion_matching import club_face_target as cft

    spec = {"club": {}}
    kw = {"t_start_s": 1.0, "swing_span_s": (0.0, 2.0)}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cft, "face_centre_in_frame", lambda _s: np.zeros(3))
        mp.setattr(cft, "face_axis_in_frame", lambda _s: np.array([0.0, -1.0, 0.0]))
        legacy = ImpactForce.for_spec(spec, **kw)
        soled = ImpactForce.for_spec(
            {"club": {"sole_point_m": [-0.04, 0.016, 0.09]}}, **kw
        )
    assert not legacy.enforce_max_tee and soled.enforce_max_tee
    assert _plan().enforce_max_tee  # a bare plan fails closed


@pytest.mark.parametrize(("elevation", "roll"), [(45.49, 130.4), (43.98, 134.02)])
def test_address_lie_round_trips_the_ground_normal(elevation, roll) -> None:
    lie = address_lie_deg(_address_ground_normal(elevation, roll))
    assert lie == pytest.approx((elevation, roll), abs=1e-9)
    assert sole_point_m(CLUBS["driver"], *lie) == pytest.approx(
        sole_point_m(CLUBS["driver"], elevation, roll), abs=1e-12
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("markers", "lie"),
    [("driver_club_only.json", (45.49, 130.40)), ("driver.json", (43.98, 134.02))],
)
def test_capture_address_lie_matches_the_documented_registration(markers, lie) -> None:
    """The club-only registration documents 45.49 / 130.4 deg (CANONICAL_RUN.md)."""
    import json
    from pathlib import Path

    pytest.importorskip("pydrake")
    from src.shared.python.motion_matching.pipeline.address_club import address_lie_sole
    from src.shared.python.motion_matching.pipeline.constants import capture_path
    from src.shared.python.motion_matching.pipeline.plant import get_plant
    from src.shared.python.motion_matching.tour_capture_contract import (
        load_tour_capture,
    )
    from src.shared.python.motion_matching.ground_support import capture_to_native_world

    root = Path(__file__).resolve().parents[3] / "docs/development/full_body_models"
    spec = json.loads((root / "full_body_spec_anthro_driver.json").read_text("utf-8"))
    offsets = json.loads((root / "evidence/club_markers" / markers).read_text("utf-8"))
    for name, offset in offsets["offsets_m"].items():
        spec["marker_attachments"][name]["offset_m"] = offset
    capture = load_tour_capture(capture_path("driver"))
    record = address_lie_sole(
        spec,
        get_plant("drake", spec).create_ik({}),
        capture.labels,
        capture_to_native_world(capture.points_m),
        ground_normal=(0.0, 0.0, 1.0),
    )
    assert (record["shaft_elevation_deg"], record["head_roll_deg"]) == pytest.approx(
        lie, abs=0.01
    )
    assert record["sole_point_m"] == pytest.approx(
        sole_point_m(CLUBS["driver"], *lie), abs=2e-4
    )


def test_pipeline_keeps_a_stated_sole_and_derives_only_with_club_markers() -> None:
    from types import SimpleNamespace

    from src.shared.python.motion_matching.pipeline import cli

    stated = {"club": {"name": "driver", "sole_point_m": [-0.04, 0.016, 0.09]}}
    no_club = SimpleNamespace(labels=("LASI", "RASI"))
    assert cli._with_address_lie_sole(stated, None, no_club) == (stated, None)
    bare = {"club": {"name": "driver"}}
    assert cli._with_address_lie_sole(bare, None, no_club) == (bare, None)
