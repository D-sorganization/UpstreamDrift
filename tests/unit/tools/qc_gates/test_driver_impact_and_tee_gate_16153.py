"""B2/B4 driver-impact, tee-height and grip-weld QC gate (#16153).

Pure NumPy, zero mocks; every guard is an explicit ``if/raise`` so the suite
behaves identically under ``python -O``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.tools.qc_gates.driver_impact_and_tee_gate import (
    DriverImpactAndTeeConfig,
    DriverImpactGateError,
    DriverImpactGateInputError,
    PostImpactBallTrack,
    evaluate_driver_impact_and_tee_gate,
    evaluate_driver_impact_contact,
    evaluate_second_hand_grip_weld,
    evaluate_tee_height_precondition,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_VEL = np.array([68.0, 2.0, 14.5], dtype=np.float64)
_DT = 0.002


def _flight(n: int = 5) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(n, dtype=np.float64) * _DT
    return t, t[:, None] * _VEL[None, :]


def _impact_kwargs(**overrides: Any) -> dict[str, Any]:
    t, p = _flight()
    kwargs: dict[str, Any] = {
        "dy_heel_toe_m": 0.004,
        "dz_sole_crown_m": -0.003,
        "ball_visibility_mode": "physical_flight",
        "normal_impulse_ns": 3.25,
        "ball_vel_after_mps": _VEL.copy(),
        "timestamps_s": t,
        "ball_pos_m": p,
        "ball_visible": np.ones(5, dtype=np.bool_),
    }
    return {**kwargs, **overrides}


def _grip(sep_per_frame: list[float]) -> tuple[np.ndarray, np.ndarray]:
    n = len(sep_per_frame)
    grip = np.column_stack([np.linspace(0.0, 0.5, n), np.zeros(n), np.ones(n)])
    hand = grip + np.column_stack([np.zeros(n), np.zeros(n), sep_per_frame])
    return hand, grip


def _contact(kwargs: dict[str, Any]) -> Any:
    rest = dict(kwargs)
    track = PostImpactBallTrack(
        rest.pop("timestamps_s"), rest.pop("ball_pos_m"), rest.pop("ball_visible")
    )
    return evaluate_driver_impact_contact(ball_track=track, **rest)


def _hit(**overrides: Any) -> Any:
    return _contact(_impact_kwargs(**overrides))


def _tee(tee: Any, ball_z: Any, **overrides: Any) -> Any:
    return evaluate_tee_height_precondition(
        tee_height_m=tee, ground_z_m=0.0, ball_center_z0_m=ball_z, **overrides
    )


def _weld(seps: list[float] | None = None, **overrides: Any) -> Any:
    hand, grip = _grip(seps or [0.003] * 6)
    kwargs = {"p_hand2_m": hand, "p_grip2_m": grip, **overrides}
    return evaluate_second_hand_grip_weld(**kwargs)


def test_b2_valid_driver_strike_and_ballistic_flight_passes() -> None:
    verdict = _hit()
    assert verdict.passed is True
    assert verdict.failure_reasons == ()
    assert verdict.max_teleport_excess_m <= 1e-12
    assert verdict.hidden_frame_count == 0
    speed = float(np.linalg.norm(_VEL))
    assert verdict.post_impact_speed_mps == pytest.approx(speed, abs=1e-12)


def test_b2_rejects_documented_off_face_miss_and_teleport_or_hide() -> None:
    off_face = _hit(dy_heel_toe_m=-0.034, dz_sole_crown_m=-0.106)
    assert off_face.passed is False
    assert "B2_OFF_FACE_STRIKE" in off_face.failure_reasons

    t, p = _flight()
    p[3:] += np.array([0.50, 0.0, 0.0]) - (p[3] - p[2])
    visible = np.array([True, True, False, True, True], dtype=np.bool_)
    hidden = _hit(
        ball_visibility_mode="hidden",
        ball_visible=visible,
        timestamps_s=t,
        ball_pos_m=p,
    )
    assert hidden.passed is False
    assert {
        "B2_NON_PHYSICAL_VISIBILITY_MODE",
        "B2_BALL_HIDDEN_FRAME",
        "B2_BALL_TELEPORT_DISCONTINUITY",
    } <= set(hidden.failure_reasons)
    assert hidden.hidden_frame_count == 1
    assert hidden.max_teleport_excess_m == pytest.approx(0.50 - 110.0 * _DT, abs=1e-9)
    assert len(set(hidden.failure_reasons)) == len(hidden.failure_reasons)


def test_b2_rejects_zero_impulse_or_stationary_post_impact_ball() -> None:
    verdict = _hit(normal_impulse_ns=0.0, ball_vel_after_mps=np.zeros(3))
    assert verdict.passed is False
    assert "B2_ZERO_COLLISION_IMPULSE" in verdict.failure_reasons
    assert "B2_ZERO_POST_IMPACT_VELOCITY" in verdict.failure_reasons


def test_b4_tee_height_accepts_usga_ceiling_and_rejects_106_3mm_breach() -> None:
    ceiling = _tee(0.1016, 0.122935)
    assert ceiling.passed is True
    assert abs(ceiling.seat_error_m) <= 1e-12
    assert ceiling.excess_m == 0.0

    breach = _tee(0.1063, 0.127635)
    assert breach.passed is False
    assert "B4_TEE_HEIGHT_EXCEEDS_USGA_LIMIT" in breach.failure_reasons
    assert breach.excess_m == pytest.approx(0.0047, abs=1e-12)

    unseated = _tee(0.070, 0.095)
    assert unseated.failure_reasons == ("B4_BALL_TEE_SEAT_MISMATCH",)
    assert unseated.seat_error_m == pytest.approx(0.003665, abs=1e-12)

    flat = _tee(0.0, 0.021335)
    assert flat.failure_reasons == ("B4_TEE_HEIGHT_NOT_POSITIVE",)


def test_b4_second_hand_grip_weld_accepts_5mm_and_rejects_detachment() -> None:
    ok = _weld([0.0049] * 6)
    assert ok.passed is True
    assert ok.max_separation_m == pytest.approx(0.0049, abs=1e-12)
    assert ok.first_detachment_frame is None

    bad = _weld([0.002] * 4 + [0.012] * 2)
    assert bad.passed is False
    assert "B4_GRIP_WELD_DETACHMENT" in bad.failure_reasons
    assert bad.max_separation_m == pytest.approx(0.012, abs=1e-12)
    assert bad.first_detachment_frame == 4


@pytest.mark.parametrize(
    "call",
    [
        lambda: _tee(True, 0.1),
        lambda: _tee(0.05, 0.071335, frame_id="y_up"),
        lambda: _hit(dy_heel_toe_m=np.bool_(False)),
        lambda: _hit(normal_impulse_ns=float("nan")),
        lambda: _hit(ball_pos_m=np.full((5, 3), np.inf)),
        lambda: _hit(ball_pos_m=np.zeros((4, 3))),
        lambda: _hit(timestamps_s=np.array([0.0, 0.002, 0.002, 0.004, 0.006])),
        lambda: _hit(ball_visible=np.ones(5, dtype=np.float64)),
        lambda: _weld(p_hand2_m=np.ones((6, 3), dtype=np.bool_)),
        lambda: _weld(p_hand2_m=np.zeros((1, 3)), p_grip2_m=np.zeros((1, 3))),
        lambda: _weld(p_hand2_m=np.array([[0.0, 0.0, "a"]] * 6, dtype=object)),
    ],
)
def test_pre_coercion_rejects_bool_nan_inf_and_wrong_frame(call: Any) -> None:
    with pytest.raises(DriverImpactGateInputError):
        call()
    assert issubclass(DriverImpactGateInputError, DriverImpactGateError)
    assert issubclass(DriverImpactGateError, ValueError)


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_tee_height_m": 0.2},
        {"max_grip_separation_m": 0.01},
        {"max_ball_speed_mps": 150.0},
        {"max_heel_toe_offset_m": 0.0},
        {"max_sole_crown_offset_m": float("inf")},
    ],
)
def test_config_cannot_widen_canonical_limits(overrides: dict[str, float]) -> None:
    with pytest.raises(DriverImpactGateInputError):
        DriverImpactAndTeeConfig(**overrides)


def test_combined_gate_preserves_3a_hold_and_never_mutates_inputs() -> None:
    kwargs = _impact_kwargs()
    hand, grip = _grip([0.003] * 6)
    arrays = [v for v in kwargs.values() if isinstance(v, np.ndarray)] + [hand, grip]
    snapshots = [a.copy() for a in arrays]

    report = evaluate_driver_impact_and_tee_gate(
        impact_verdict=_contact(kwargs),
        tee_verdict=_tee(0.05, 0.071335),
        grip_verdict=evaluate_second_hand_grip_weld(p_hand2_m=hand, p_grip2_m=grip),
    )
    assert report.passed is True
    assert report.failure_reasons == ()
    assert report.qualification_status == "unqualified_appearance_only"
    assert report.owner_3a_hold_active is True
    for arr, snap in zip(arrays, snapshots, strict=True):
        assert np.array_equal(arr, snap)


def test_combined_gate_concatenates_failures_in_canonical_order() -> None:
    report = evaluate_driver_impact_and_tee_gate(
        impact_verdict=_hit(dy_heel_toe_m=-0.034),
        tee_verdict=_tee(0.1063, 0.127635),
        grip_verdict=_weld([0.002] * 4 + [0.012] * 2),
    )
    assert report.passed is False
    assert report.failure_reasons == (
        "B2_OFF_FACE_STRIKE",
        "B4_TEE_HEIGHT_EXCEEDS_USGA_LIMIT",
        "B4_GRIP_WELD_DETACHMENT",
    )
    assert report.qualification_status == "unqualified_appearance_only"
