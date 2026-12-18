"""WP-3 player metrics per matched rollout (#15824).

Analytic fixtures only: every expected value is derived in closed form from
the synthetic series, so the tests pin behaviour rather than a golden file.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.analysis.shaft_flex_player_metrics import (
    PLAYER_METRIC_KEYS,
    PlayerMetricsSettings,
    RolloutPlayerSeries,
    compute_player_metrics,
)

pytestmark = pytest.mark.unit

N = 201
T_END = 0.2


def _time() -> np.ndarray:
    return np.linspace(0.0, T_END, N)


def _series(**overrides: object) -> RolloutPlayerSeries:
    t = _time()
    # Elastic power P = -dU/dt: loading (P<0) before t0, unloading after.
    t0 = 0.12
    fields: dict[str, object] = {
        "time_s": t,
        "clubhead_speed_m_s": 10.0 + 200.0 * t,
        "impact_time_s": 0.18,
        "hand_wrench_6d": np.tile([3.0, 4.0, 0.0, 0.0, 0.0, 2.0], (N, 1)),
        "hand_twist_6d": np.tile([1.0, 0.0, 0.0, 0.0, 0.0, 0.5], (N, 1)),
        "elastic_power_w": 50.0 * (t - t0),
        "lead_deflection_m": 0.01 * t,
        "toe_droop_m": None,
    }
    fields.update(overrides)
    return RolloutPlayerSeries(**fields)  # type: ignore[arg-type]


def test_keys_match_bundle_v2_player_metrics_exactly() -> None:
    metrics = compute_player_metrics(_series(), PlayerMetricsSettings())
    assert set(metrics.as_schema_dict()) == set(PLAYER_METRIC_KEYS)
    assert len(PLAYER_METRIC_KEYS) == 9


def test_impact_values_are_interpolated_at_impact_time() -> None:
    m = compute_player_metrics(_series(), PlayerMetricsSettings())
    assert m.impact_clubhead_speed_m_s == pytest.approx(10.0 + 200.0 * 0.18)
    assert m.impact_lead_deflection_m == pytest.approx(0.01 * 0.18)
    assert m.impact_toe_droop_m is None


def test_unloading_sign_change_is_interpolated_zero_crossing() -> None:
    m = compute_player_metrics(_series(), PlayerMetricsSettings())
    assert m.t_unloading_sign_change_s == pytest.approx(0.12, abs=1e-12)


def test_peak_elastic_power_and_time() -> None:
    m = compute_player_metrics(_series(), PlayerMetricsSettings())
    assert m.peak_elastic_power_w == pytest.approx(50.0 * (T_END - 0.12))
    assert m.t_peak_elastic_power_s == pytest.approx(T_END)


def test_no_unloading_gives_null_sign_change() -> None:
    t = _time()
    m = compute_player_metrics(
        _series(elastic_power_w=-1.0 - t), PlayerMetricsSettings()
    )
    assert m.t_unloading_sign_change_s is None
    # Power is never positive: there is no release peak either.
    assert m.peak_elastic_power_w is None
    assert m.t_peak_elastic_power_s is None


def test_deadband_ignores_noise_crossings() -> None:
    t = _time()
    noise = 1e-6 * np.where(np.arange(N) % 2 == 0, 1.0, -1.0)
    power = np.where(t < 0.1, -5.0, 5.0) + noise
    m = compute_player_metrics(
        _series(elastic_power_w=power),
        PlayerMetricsSettings(sign_change_deadband_w=1e-3),
    )
    assert m.t_unloading_sign_change_s is not None
    assert 0.099 <= m.t_unloading_sign_change_s <= 0.1


def test_rigid_shaft_rollout_has_null_shaft_metrics() -> None:
    m = compute_player_metrics(
        _series(elastic_power_w=None, lead_deflection_m=None),
        PlayerMetricsSettings(),
    )
    assert m.peak_elastic_power_w is None
    assert m.t_peak_elastic_power_s is None
    assert m.t_unloading_sign_change_s is None
    assert m.impact_lead_deflection_m is None


def test_hand_wrench_peaks_and_net_work() -> None:
    m = compute_player_metrics(_series(), PlayerMetricsSettings())
    assert m.peak_hand_wrench_n == pytest.approx(5.0)
    assert m.peak_hand_torque_nm == pytest.approx(2.0)
    # Power = F.v + M.w = 3*1 + 2*0.5 = 4 W over 0.2 s.
    assert m.net_hand_work_j == pytest.approx(4.0 * T_END)


def test_net_hand_work_sign_follows_power() -> None:
    twist = np.tile([-1.0, 0.0, 0.0, 0.0, 0.0, -0.5], (N, 1))
    m = compute_player_metrics(_series(hand_twist_6d=twist), PlayerMetricsSettings())
    assert m.net_hand_work_j == pytest.approx(-4.0 * T_END)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        ({"time_s": np.array([0.0, 0.1, 0.1] + [0.2] * (N - 3))}, "increasing"),
        ({"impact_time_s": 0.5}, "impact_time_s"),
        ({"impact_time_s": float("nan")}, "impact_time_s"),
        ({"impact_time_s": True}, "impact_time_s"),
        ({"clubhead_speed_m_s": np.full(N, -1.0)}, "clubhead_speed"),
        ({"clubhead_speed_m_s": np.ones(N - 1)}, "clubhead_speed"),
        ({"hand_wrench_6d": np.ones((N, 5))}, "hand_wrench_6d"),
        ({"hand_twist_6d": np.ones((N, 6)) * np.inf}, "hand_twist_6d"),
        ({"elastic_power_w": np.full(N, np.nan)}, "elastic_power_w"),
        ({"lead_deflection_m": "0.1"}, "lead_deflection_m"),
        ({"time_s": np.array([0.0])}, "time_s"),
    ],
)
def test_preconditions_raise_value_or_type_error(
    override: dict[str, object], match: str
) -> None:
    with pytest.raises((ValueError, TypeError), match=match):
        compute_player_metrics(_series(**override), PlayerMetricsSettings())


@pytest.mark.parametrize("deadband", [-1.0, float("nan"), float("inf"), True, "0.1"])
def test_settings_reject_bad_deadband(deadband: object) -> None:
    with pytest.raises((ValueError, TypeError), match="deadband"):
        PlayerMetricsSettings(sign_change_deadband_w=deadband)  # type: ignore[arg-type]


def test_settings_type_is_checked() -> None:
    with pytest.raises(TypeError, match="settings"):
        compute_player_metrics(_series(), object())  # type: ignore[arg-type]


def test_schema_dict_is_json_ready_floats() -> None:
    d = compute_player_metrics(_series(), PlayerMetricsSettings()).as_schema_dict()
    for key, value in d.items():
        assert value is None or type(value) is float, key
