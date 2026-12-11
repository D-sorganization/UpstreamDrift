"""Contact-instant resolution for bundles without impact provenance (#16055).

``driver_v2_bundle.npz`` records no ``impact_time_s``, so the export resolved
its "impact" to the *last sample* of the swing. The #15150 strike placement then
searched the follow-through instead of the real delivery, reported a fictional
distance ("passes 0.572 m ... does not come back") and never aligned face and
ball for any provenance-less bundle - even one that delivers. The search must
use the shared post-top rule the impact panel already applies
(:func:`model_appearance.club_face.top_of_backswing_index`), and a strike that
really happened must become the export's contact instant.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.model_appearance.ball import BALL_RADIUS_M
from src.shared.python.motion_matching.same_input import InputBundle
from src.tools.native_viewer_export import ball as ball_mod
from src.tools.native_viewer_export.ball import (
    SOURCE_ADDRESS,
    SOURCE_STRIKE,
    attach_ball,
)
from src.tools.native_viewer_export.club_pose import FaceWorld
from src.tools.native_viewer_export.core import ExportSettings, SwingInput

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

REPO = Path(__file__).resolve().parents[4]
DEMO_BUNDLE = (
    REPO
    / "docs/development/full_body_models/evidence/trunk_visuals/driver_v2_bundle.npz"
)
DT_S = 0.01
N_ROWS = 41
NORMAL = np.array([0.0, 1.0, 0.0])
ADDRESS_FACE = np.array([0.0, -0.05, BALL_RADIUS_M])
TOP_FACE = np.array([0.10, 0.50, 1.20])
FINISH_FACE = np.array([-0.50, -0.50, 2.00])


def _face_path(pass_face: np.ndarray) -> list[np.ndarray]:
    """Address hold, eased backswing to the top (row 20), accelerated return
    to ``pass_face`` (row 30), then a fast away leg (rows 31..40)."""
    rows = [ADDRESS_FACE.copy() for _ in range(5)]
    for i in range(15):  # rows 5..19, decelerating into the top
        s = (i + 1) / 15.0
        rows.append(ADDRESS_FACE + (TOP_FACE - ADDRESS_FACE) * (1.0 - (1.0 - s) ** 2))
    rows.append(TOP_FACE.copy())  # row 20: the turnaround
    for i in range(10):  # rows 21..30, accelerating to the pass
        s = (i + 1) / 10.0
        rows.append(TOP_FACE + (pass_face - TOP_FACE) * s**2)
    for i in range(10):  # rows 31..40, away to the finish
        s = (i + 1) / 10.0
        rows.append(pass_face + (FINISH_FACE - pass_face) * s)
    return rows


def _install_model(monkeypatch: pytest.MonkeyPatch, rows: list[np.ndarray]) -> None:
    class FakeModel:
        head_alias = "driver"
        ground_height_m = 0.0

        def __init__(self, spec_bytes: bytes) -> None:
            assert spec_bytes

        def face_world(self, coords: dict[str, float]) -> FaceWorld:
            centre = rows[int(round(coords["row"]))]
            return FaceWorld(centre, NORMAL, np.array([1.0, 0.0, 0.0]), NORMAL)

    monkeypatch.setattr(ball_mod, "ClubPoseModel", FakeModel)


def _swing() -> SwingInput:
    names = ("row",)
    q = np.arange(N_ROWS, dtype=float).reshape(-1, 1)
    spec: dict[str, Any] = {"coordinate_order": list(names)}
    bundle = InputBundle(
        spec_bytes=json.dumps(spec).encode(),
        coordinate_order=names,
        dt_s=DT_S,
        q0=q[0],
        v0=np.zeros(1),
        efforts=np.zeros((N_ROWS - 1, 1)),
        reference_q=q,
        reference_v=np.zeros_like(q),
        reference_engine="mujoco",
    )
    return SwingInput(bundle, q, "test-swing", "driver", "mujoco")


# --- unknown impact: the search must cover the real pass, not the swing end --


def test_delivering_swing_gets_its_strike_without_impact_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The face returns to the ball mid-clip: strike placement must find it."""
    _install_model(monkeypatch, _face_path(ADDRESS_FACE))
    swing = _swing()
    placed, record = attach_ball(swing, ExportSettings())
    assert placed.ball is not None and record is not None
    assert placed.ball.source == SOURCE_STRIKE, record
    strike = record["strike"]
    assert "unavailable" not in strike
    # the pass is row 30 on a 41-row clip; the swing ends 0.11 s later
    assert strike["contact_time_s"] == pytest.approx(0.30, abs=0.02)


def test_the_miss_reason_states_the_real_pass_not_the_follow_through(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One far pass mid-clip: the recorded distance is that pass, not the end."""
    _install_model(monkeypatch, _face_path(np.array([0.0, 0.30, 0.45])))
    swing = _swing()
    _, record = attach_ball(swing, ExportSettings())
    assert record is not None
    reason = record["strike"]["unavailable"]
    assert reason.startswith("strike placement unavailable")
    stated = float(re.search(r"passes (\d\.\d+) m", reason).group(1))  # type: ignore[union-attr]
    # true pass move ~0.37 m; the away leg at the clip end is > 2 m away
    assert stated == pytest.approx(0.37, abs=0.06)


# --- known impact: the search window behaviour stays as before ---------------


def test_explicit_impact_time_still_searches_only_its_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_model(monkeypatch, _face_path(ADDRESS_FACE))
    swing = _swing()
    placed, record = attach_ball(
        swing,
        ExportSettings(impact_time_s=0.40),  # the away leg, not the pass
    )
    assert placed.ball is not None and record is not None
    assert placed.ball.source == SOURCE_ADDRESS
    assert "more than the 0.150 m limit" in record["strike"]["unavailable"]
    placed2, record2 = attach_ball(swing, ExportSettings(impact_time_s=0.30))
    assert placed2.ball is not None and record2 is not None
    assert placed2.ball.source == SOURCE_STRIKE


# --- the export counts from a strike that really happened --------------------


def test_prepare_shot_counts_a_delivered_strike_as_contact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A face-ball pass (not tee-held) becomes settings.impact_time_s, so the
    card, the inset-strip cursor and the flight all anchor to the contact."""
    from src.tools.native_viewer_export.core import prepare_shot

    _install_model(monkeypatch, _face_path(ADDRESS_FACE))
    swing, settings, record = prepare_shot(_swing(), ExportSettings())
    assert record is not None and "strike" in record
    assert settings.impact_time_s == pytest.approx(
        record["strike"]["contact_time_s"], abs=1e-9
    )
    assert settings.impact_time_s == pytest.approx(0.30, abs=0.02)


def test_a_tee_held_pass_claims_no_contact_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A face passing above the tallest legal tee never delivers: no contact,
    even though the strike placement records where the ball was held."""
    from src.tools.native_viewer_export.core import prepare_shot

    _install_model(monkeypatch, _face_path(np.array([0.0, -0.05, 0.45])))
    swing, settings, record = prepare_shot(_swing(), ExportSettings())
    assert record is not None
    strike = record["strike"]
    assert strike["height_limited_m"] < -0.05  # ball held ~0.33 m below the face
    assert settings.impact_time_s is None


def test_strike_contact_gate_is_numeric() -> None:
    tol = ball_mod.STRIKE_HOLD_TOL_M
    assert 0.0 < tol < 0.01
    record = {"strike": {"contact_time_s": 0.3, "height_limited_m": -0.0005}}
    assert ball_mod.strike_contact_s(record) == pytest.approx(0.3)
    held = {"strike": {"contact_time_s": 0.3, "height_limited_m": -0.33}}
    assert ball_mod.strike_contact_s(held) is None
    assert ball_mod.strike_contact_s({"strike": {"unavailable": "x"}}) is None
    assert ball_mod.strike_contact_s(None) is None


# --- evidence: the best-match delivery must meet a legal ball (#16055) ------

#: Pelvis orientation, trunk turn and side bend, neck. Neither the weight
#: shift (root translation, legs) nor the delivery solve (arms, trunk
#: flexion) may move these.
_HELD_PREFIXES = (
    "HipInput",
    "lumbar_lateral",
    "lumbar_axial",
    "thoracic_lateral",
    "thoracic_axial",
    "Neck",
)


def test_best_match_delivery_meets_a_legal_ball() -> None:
    """The best-match face meets a realistically teed ball at its post-top pass.

    On ``driver_v2_bundle.npz`` that pass is about 90 mm above the tee
    (``closest approach, no contact (miss 90 mm)``). ``prepare_shot`` is the
    export entry point and runs with the shipped strike settings, whose driver
    tee band (35-55 mm, #16386) holds the ball: the delivery alignment must aim
    inside that band, not at the 4-inch rules ceiling, or the strike is held
    below the face pass and reported as a miss. A strike the face reached
    counts as contact near that pass, and the pelvis orientation, trunk
    turn and neck are the same samples.
    """
    pytest.importorskip("mujoco")
    if not DEMO_BUNDLE.is_file():
        pytest.skip("demo bundle not present")
    from src.tools.native_viewer_export.core import load_swing_input, prepare_shot

    swing = load_swing_input(DEMO_BUNDLE, None, swing="driver", club="driver")
    prepared, settings, record = prepare_shot(swing, ExportSettings())
    assert prepared.ball is not None and record is not None
    strike = record.get("strike") or {}
    assert "unavailable" not in strike, strike
    assert strike.get("height_limited_m", -1.0) >= -ball_mod.STRIKE_HOLD_TOL_M
    assert settings.impact_time_s == pytest.approx(1.33, abs=0.05)
    order = swing.bundle.coordinate_order
    held = [i for i, name in enumerate(order) if name.startswith(_HELD_PREFIXES)]
    assert held
    assert np.array_equal(prepared.q[:, held], swing.q[:, held])
    # a functional straight strike: square path and face (single-frame solve:
    # path -10 deg, face to path 11 deg, spin outside the flight envelope)
    from src.tools.native_viewer_export.core import impact_time_s
    from src.tools.native_viewer_export.impact_card import impact_card_for

    card = impact_card_for(
        prepared, impact_time_s(prepared, settings), prepared.ball, "mph"
    )
    d_plane = card.to_dict()["d_plane"]  # type: ignore[union-attr]
    assert abs(d_plane["club_path_deg"]) <= 3.0, d_plane
    assert abs(d_plane["face_to_path_deg"]) <= 2.0, d_plane
