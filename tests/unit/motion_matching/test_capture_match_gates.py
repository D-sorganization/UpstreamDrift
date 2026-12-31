"""Synthetic-trajectory tests for the capture match gates (#18192)."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.motion_matching.capture_match_gates import (
    DeliveryComparison,
    GateLimits,
    ImpactDelivery,
    LandmarkResidual,
    Verdict,
    added_slide_m,
    compare_delivery,
    delivery_verdicts,
    impact_delivery,
    landmark_residuals,
    lowpass_split,
    overall,
    pooled_rms,
    position_verdicts,
    velocity_split,
)

pytestmark = pytest.mark.unit

RATE, FRAMES, IMPACT = 200.0, 120, 79
TARGET, LEFT = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)


def _line(speed: float, path_deg: float) -> np.ndarray:
    a = np.radians(path_deg)
    t = np.arange(FRAMES)[:, None] / RATE
    return speed * t * np.array([np.cos(a), np.sin(a), 0.0])


def test_filter_and_velocity_never_cross_impact() -> None:
    x = np.sin(np.arange(FRAMES) / 9.0)[:, None]
    y = x.copy()
    y[IMPACT + 1 :] += 50.0
    before = slice(0, IMPACT + 1)
    for f in (
        lambda z: lowpass_split(z, RATE, 20.0, IMPACT),
        lambda z: velocity_split(z, RATE, IMPACT),
    ):
        assert f(y)[before] == pytest.approx(f(x)[before])


def test_filter_has_zero_lag_and_attenuates_noise() -> None:
    t = np.arange(FRAMES) / RATE
    slow, fast = np.sin(2 * np.pi * 2 * t), np.sin(2 * np.pi * 80 * t)
    out = lowpass_split(slow + fast, RATE, 20.0, IMPACT)
    assert np.abs(out - slow)[10 : IMPACT - 10].max() < 0.02


def test_delivery_recovers_known_speed_and_path() -> None:
    d = impact_delivery(_line(40.0, 3.0), RATE, 25.0, IMPACT, TARGET, LEFT)
    assert (d.speed, d.path_deg) == pytest.approx((40.0, 3.0), abs=1e-4)


def test_speed_ratio_is_independent_of_the_time_base() -> None:
    errors = [
        compare_delivery(
            _line(41.0, 1.0), _line(40.0, 0.0), r, [r / 8], IMPACT, TARGET, LEFT
        )[0]
        for r in (RATE, 2 * RATE)
    ]
    assert errors[0].speed_error == pytest.approx(0.025)
    assert errors[1].speed_error == pytest.approx(errors[0].speed_error)
    assert errors[1].path_error_deg == pytest.approx(1.0)


def test_cutoff_dependent_verdict_is_inconclusive() -> None:
    capture = ImpactDelivery(100.0, 0.0)
    good = DeliveryComparison(20.0, capture, ImpactDelivery(101.0, 0.5))
    bad = DeliveryComparison(40.0, capture, ImpactDelivery(106.0, 0.5))
    limits = GateLimits()
    assert delivery_verdicts([good, bad], limits) == {
        "impact_speed": Verdict.INCONCLUSIVE,
        "impact_path": Verdict.PASS,
    }
    assert delivery_verdicts([bad], limits)["impact_speed"] is Verdict.FAIL


def test_path_error_wraps() -> None:
    c = DeliveryComparison(1.0, ImpactDelivery(1.0, 179.5), ImpactDelivery(1.0, -179.5))
    assert c.path_error_deg == pytest.approx(1.0)


def test_residuals_report_rms_max_worst_frame_and_impact() -> None:
    capture = np.zeros((FRAMES, 2, 3))
    model = capture.copy()
    model[:, 0, 0] = 0.01
    model[30, 1, 2] = 0.2
    r = landmark_residuals(model, capture, ("a", "b"), slice(20, 100), IMPACT)
    assert r["a"].rms_m == pytest.approx(0.01)
    assert (r["b"].max_m, r["b"].worst_frame) == (pytest.approx(0.2), 30)
    assert (r["a"].impact_m, r["b"].impact_m) == pytest.approx((0.01, 0.0))
    assert pooled_rms(r, ("a",)) == pytest.approx(0.01)


def test_one_bad_landmark_fails_even_when_the_mean_passes() -> None:
    def res(x: float) -> LandmarkResidual:
        return LandmarkResidual(x, x, 0, x)

    r = {f"j{i}": res(0.005) for i in range(9)} | {"hip": res(0.06)}
    r |= {"grip": res(0.01), "heel": res(0.02)}
    body = [n for n in r if n not in ("grip", "heel")]
    v = position_verdicts(r, body, ["grip"], ["heel"], GateLimits())
    assert v["body_rms"] is Verdict.PASS
    assert v["each_landmark"] is Verdict.FAIL
    assert overall(v) is Verdict.FAIL
    assert overall({"a": Verdict.PASS, "b": Verdict.INCONCLUSIVE}) == "inconclusive"
    assert overall({"a": Verdict.PASS}) is Verdict.PASS


def test_added_slide_ignores_motion_shared_with_the_capture() -> None:
    capture = np.zeros((50, 3))
    capture[:, 0] = np.linspace(0, 0.05, 50)
    planted = np.zeros(50, bool)
    planted[5:40] = True
    offset = np.array([0.02, 0.0, 0.01])
    assert added_slide_m(capture + offset, capture, planted) == pytest.approx(0.0)
    model = capture.copy()
    model[20, 1] += 0.012
    model[45, 1] += 1.0
    assert added_slide_m(model, capture, planted) == pytest.approx(0.012)
    assert added_slide_m(model, capture, ~planted & False) == 0.0


@pytest.mark.parametrize("cutoff", [0.0, 100.0, 150.0])
def test_invalid_cutoffs_are_rejected(cutoff: float) -> None:
    with pytest.raises(ValueError, match="Cutoff"):
        lowpass_split(np.zeros((FRAMES, 3)), RATE, cutoff, IMPACT)


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="Impact"):
        velocity_split(np.zeros((FRAMES, 3)), RATE, 2)
    with pytest.raises(ValueError, match="must both be"):
        landmark_residuals(
            np.zeros((5, 1, 3)), np.zeros((5, 2, 3)), ("a",), slice(None), 0
        )
    with pytest.raises(ValueError, match="positive"):
        GateLimits(path_deg=0.0)
