"""B2/B4 driver-impact, tee-height and grip-weld QC gate (#16153).

Pure NumPy, zero mocks; every guard is an explicit ``if/raise`` so the suite
behaves identically under ``python -O``.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.tools.qc_gates.driver_impact_and_tee_gate import (
    DriverImpactAndTeeConfig,
    DriverImpactGateError,
    DriverImpactGateInputError,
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


def _impact_kwargs(**overrides: object) -> dict[str, object]:
    t, p = _flight()
    kwargs: dict[str, object] = {
        "dy_heel_toe_m": 0.004,
        "dz_sole_crown_m": -0.003,
        "ball_visibility_mode": "physical_flight",
        "normal_impulse_ns": 3.25,
        "ball_vel_after_mps": _VEL.copy(),
        "timestamps_s": t,
        "ball_pos_m": p,
        "ball_visible": np.ones(5, dtype=np.bool_),
    }
    kwargs.update(overrides)
    return kwargs


def _grip(sep_per_frame: list[float]) -> tuple[np.ndarray, np.ndarray]:
    n = len(sep_per_frame)
    grip = np.column_stack(
        [np.linspace(0.0, 0.5, n), np.zeros(n), np.full(n, 1.0)]
    ).astype(np.float64)
    hand = grip + np.column_stack([np.zeros(n), np.zeros(n), sep_per_frame])
    return hand, grip


def test_b2_valid_driver_strike_and_ballistic_flight_passes() -> None:
    verdict = evaluate_driver_impact_contact(**_impact_kwargs())
    assert verdict.passed is True
    assert verdict.failure_reasons == ()
    assert verdict.max_teleport_excess_m <= 1e-12
    assert verdict.hidden_frame_count == 0
    assert verdict.post_impact_speed_mps == pytest.approx(
        float(np.linalg.norm(_VEL)), abs=1e-12
    )


def test_b2_rejects_documented_off_face_miss_and_teleport_or_hide() -> None:
    off_face = evaluate_driver_impact_contact(
        **_impact_kwargs(dy_heel_toe_m=-0.034, dz_sole_crown_m=-0.106)
    )
    assert off_face.passed is False
    assert "B2_OFF_FACE_STRIKE" in off_face.failure_reasons

    t, p = _flight()
    p = p.copy()
    p[3:] += np.array([0.50, 0.0, 0.0]) - (p[3] - p[2])
    visible = np.array([True, True, False, True, True], dtype=np.bool_)
    hidden = evaluate_driver_impact_contact(
        **_impact_kwargs(
            ball_visibility_mode="hidden",
            ball_visible=visible,
            timestamps_s=t,
            ball_pos_m=p,
        )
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
    verdict = evaluate_driver_impact_contact(
        **_impact_kwargs(
            normal_impulse_ns=0.0, ball_vel_after_mps=np.zeros(3, dtype=np.float64)
        )
    )
    assert verdict.passed is False
    assert "B2_ZERO_COLLISION_IMPULSE" in verdict.failure_reasons
    assert "B2_ZERO_POST_IMPACT_VELOCITY" in verdict.failure_reasons


def test_b4_tee_height_accepts_usga_ceiling_and_rejects_106_3mm_breach() -> None:
    ceiling = evaluate_tee_height_precondition(
        tee_height_m=0.1016, ground_z_m=0.0, ball_center_z0_m=0.122935
    )
    assert ceiling.passed is True
    assert abs(ceiling.seat_error_m) <= 1e-12
    assert ceiling.excess_m == 0.0

    breach = evaluate_tee_height_precondition(
        tee_height_m=0.1063, ground_z_m=0.0, ball_center_z0_m=0.127635
    )
    assert breach.passed is False
    assert "B4_TEE_HEIGHT_EXCEEDS_USGA_LIMIT" in breach.failure_reasons
    assert breach.excess_m == pytest.approx(0.0047, abs=1e-12)

    unseated = evaluate_tee_height_precondition(
        tee_height_m=0.070, ground_z_m=0.0, ball_center_z0_m=0.095
    )
    assert unseated.passed is False
    assert unseated.failure_reasons == ("B4_BALL_TEE_SEAT_MISMATCH",)
    assert unseated.seat_error_m == pytest.approx(0.003665, abs=1e-12)


def test_b4_tee_height_rejects_non_positive_tee() -> None:
    verdict = evaluate_tee_height_precondition(
        tee_height_m=0.0, ground_z_m=0.0, ball_center_z0_m=0.021335
    )
    assert verdict.passed is False
    assert "B4_TEE_HEIGHT_NOT_POSITIVE" in verdict.failure_reasons


def test_b4_second_hand_grip_weld_accepts_5mm_and_rejects_detachment() -> None:
    hand, grip = _grip([0.0049] * 6)
    ok = evaluate_second_hand_grip_weld(p_hand2_m=hand, p_grip2_m=grip)
    assert ok.passed is True
    assert ok.max_separation_m == pytest.approx(0.0049, abs=1e-12)
    assert ok.first_detachment_frame is None

    hand, grip = _grip([0.002] * 4 + [0.012] * 2)
    bad = evaluate_second_hand_grip_weld(p_hand2_m=hand, p_grip2_m=grip)
    assert bad.passed is False
    assert "B4_GRIP_WELD_DETACHMENT" in bad.failure_reasons
    assert bad.max_separation_m == pytest.approx(0.012, abs=1e-12)
    assert bad.first_detachment_frame == 4


@pytest.mark.parametrize(
    "call",
    [
        lambda: evaluate_tee_height_precondition(
            tee_height_m=True, ground_z_m=0.0, ball_center_z0_m=0.1
        ),
        lambda: evaluate_driver_impact_contact(
            **_impact_kwargs(dy_heel_toe_m=np.bool_(False))
        ),
        lambda: evaluate_driver_impact_contact(
            **_impact_kwargs(normal_impulse_ns=float("nan"))
        ),
        lambda: evaluate_driver_impact_contact(
            **_impact_kwargs(ball_pos_m=np.full((5, 3), np.inf))
        ),
        lambda: evaluate_second_hand_grip_weld(
            p_hand2_m=np.ones((6, 3), dtype=np.bool_), p_grip2_m=np.zeros((6, 3))
        ),
        lambda: evaluate_tee_height_precondition(
            tee_height_m=0.05, ground_z_m=0.0, ball_center_z0_m=0.07, frame_id="y_up"
        ),
        lambda: evaluate_driver_impact_contact(
            **_impact_kwargs(timestamps_s=np.array([0.0, 0.002, 0.002, 0.004, 0.006]))
        ),
        lambda: evaluate_driver_impact_contact(
            **_impact_kwargs(ball_visible=np.ones(5, dtype=np.float64))
        ),
        lambda: evaluate_driver_impact_contact(
            **_impact_kwargs(ball_pos_m=np.zeros((4, 3)))
        ),
        lambda: evaluate_second_hand_grip_weld(
            p_hand2_m=np.zeros((1, 3)), p_grip2_m=np.zeros((1, 3))
        ),
        lambda: evaluate_second_hand_grip_weld(
            p_hand2_m=np.array([[0.0, 0.0, "a"]], dtype=object),
            p_grip2_m=np.zeros((1, 3)),
        ),
    ],
)
def test_pre_coercion_rejects_bool_nan_inf_and_wrong_frame(call: object) -> None:
    with pytest.raises(DriverImpactGateInputError):
        call()  # type: ignore[operator]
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
    snapshots = {
        k: np.array(v, copy=True)
        for k, v in kwargs.items()
        if isinstance(v, np.ndarray)
    }
    hand0, grip0 = hand.copy(), grip.copy()

    report = evaluate_driver_impact_and_tee_gate(
        impact_verdict=evaluate_driver_impact_contact(**kwargs),
        tee_verdict=evaluate_tee_height_precondition(
            tee_height_m=0.05, ground_z_m=0.0, ball_center_z0_m=0.071335
        ),
        grip_verdict=evaluate_second_hand_grip_weld(p_hand2_m=hand, p_grip2_m=grip),
    )
    assert report.passed is True
    assert report.failure_reasons == ()
    assert report.qualification_status == "unqualified_appearance_only"
    assert report.owner_3a_hold_active is True
    for key, snap in snapshots.items():
        assert np.array_equal(kwargs[key], snap)
    assert np.array_equal(hand, hand0)
    assert np.array_equal(grip, grip0)


def test_combined_gate_concatenates_failures_in_canonical_order() -> None:
    hand, grip = _grip([0.002] * 4 + [0.012] * 2)
    report = evaluate_driver_impact_and_tee_gate(
        impact_verdict=evaluate_driver_impact_contact(
            **_impact_kwargs(dy_heel_toe_m=-0.034)
        ),
        tee_verdict=evaluate_tee_height_precondition(
            tee_height_m=0.1063, ground_z_m=0.0, ball_center_z0_m=0.127635
        ),
        grip_verdict=evaluate_second_hand_grip_weld(p_hand2_m=hand, p_grip2_m=grip),
    )
    assert report.passed is False
    assert report.failure_reasons == (
        "B2_OFF_FACE_STRIKE",
        "B4_TEE_HEIGHT_EXCEEDS_USGA_LIMIT",
        "B4_GRIP_WELD_DETACHMENT",
    )
    assert report.qualification_status == "unqualified_appearance_only"
