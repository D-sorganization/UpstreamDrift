"""Engineering limits for bilateral wrist trajectories (#17982)."""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from src.shared.python.anatomical_angles.rw3_wrist import radial_positive_angles
from src.shared.python.anatomical_angles.wrist_rom import audit_trajectory, evaluate_rom

pytestmark = pytest.mark.unit
Array = NDArray[np.float64]


@pytest.mark.parametrize("side,sign", [("L", 1), ("R", -1)])
def test_raw_yzx_to_flexion_radial_pronation(side: str, sign: int) -> None:
    raw = np.deg2rad([[-sign * 60, 15, sign * 19], [sign * 70, -5, -sign * 34]])
    angles = radial_positive_angles(raw, side)
    np.testing.assert_allclose(np.rad2deg(angles), [[15, 19, 60], [-5, -34, -70]])
    with pytest.raises(ValueError):
        radial_positive_angles(raw, "lead")


@pytest.mark.parametrize(
    "axis,hard,free",
    [(0, (-70, 80), (-55, 65)), (1, (-35, 20), (-28, 15)), (2, (-85, 80), (-70, 65))],
)
@pytest.mark.parametrize("end,sign", [(0, -1), (1, 1)])
def test_inclusive_limits(
    axis: int, hard: tuple[int, int], free: tuple[int, int], end: int, sign: int
) -> None:
    angles = np.zeros((4, 3))
    angles[:, axis] = [free[end], free[end] + sign, hard[end], hard[end] + sign]
    result = evaluate_rom(np.deg2rad(angles))
    assert result.penalty[0] == 0
    assert np.all(result.penalty[1:] > 0)
    np.testing.assert_allclose(result.axis_excess_deg[:, axis], [0, 0, 0, 1])
    np.testing.assert_array_equal(result.violated, [False, False, False, True])


def test_coupling_penalizes_same_sign_and_detects_box_interior_violation() -> None:
    result = evaluate_rom(np.deg2rad(np.array([[56, 14, 0], [56, -24.5, 0]])))
    np.testing.assert_allclose(result.q, [2.6 * 0.7**2, 1.4 * 0.7**2])
    assert not result.axis_excess_deg.any()
    assert result.penalty[0] > 0 == result.penalty[1]
    np.testing.assert_array_equal(result.violated, [True, False])


def test_coupled_penalty_has_zero_value_slope_and_curvature_at_onset() -> None:
    h = np.array([0.002, 0.001, 0.0005])
    q = 0.8 + np.r_[-h, 0, h]
    # Both components remain inside their independent penalty-free intervals.
    scale = np.sqrt(q / 2.6)
    cost = evaluate_rom(np.deg2rad(np.c_[80 * scale, 20 * scale, 0 * scale])).penalty
    np.testing.assert_allclose(cost[:4], 0, atol=1e-40)
    assert np.all(cost[4:] > 0)
    # Cubic onset gives first and second difference quotients O(h²) and O(h).
    np.testing.assert_allclose(cost[4:] / cost[4], [1, 1 / 8, 1 / 64], rtol=1e-9)


def series() -> dict[str, Array]:
    phase = np.linspace(0, 2 * np.pi, 654)
    wrist = np.deg2rad(
        np.c_[40 * np.sin(phase), 10 * np.cos(phase), 65 * np.sin(phase)]
    )
    return {
        "left_rad": wrist,
        "right_rad": wrist[::-1].copy(),
        "bushing_m": np.zeros((654, 2, 3)),
        "bushing_rad": np.zeros((654, 2)),
        "clubhead_error_m": np.zeros((654, 3)),
        "clubhead_error_rad": np.zeros(654),
    }


def test_synthetic_swing_reports_all_frames_without_clipping() -> None:
    inputs = series()
    inputs["bushing_m"][0, 0, 0] = 0.003
    inputs["bushing_rad"][-1, 1] = np.deg2rad(3)
    inputs["clubhead_error_m"][11] = [0.003, -0.004, 0]
    inputs["clubhead_error_rad"][5] = np.deg2rad(1.25)
    report = audit_trajectory(**inputs)
    assert report.frames == 654 and report.within_limits
    assert report.max_axis_excess_deg == 0 and report.max_q <= 1
    assert report.max_clubhead_mm == pytest.approx(5)
    assert report.max_clubhead_deg == pytest.approx(1.25)
    inputs["right_rad"][-1, 2] = np.deg2rad(81)
    bad = audit_trajectory(**inputs)
    assert not bad.within_limits and bad.max_axis_excess_deg == pytest.approx(1)
    inputs["right_rad"][-1] = np.deg2rad([56, 14, 0])
    assert not audit_trajectory(**inputs).within_limits


@pytest.mark.parametrize("key", ["bushing_m", "bushing_rad"])
def test_independent_bushing_failures(key: str) -> None:
    data = series()
    data[key][-1, 1] = [0.002] * 3 if key == "bushing_m" else np.deg2rad(3.01)
    assert not audit_trajectory(**data).within_limits


def test_archived_driver_bushing_exceeds_both_bounds() -> None:
    data = series()
    folder = (
        Path(__file__).resolve().parents[3]
        / "docs/development/full_body_models/evidence/grip_kinetics"
    )
    with np.load(folder / "driver_bushing_series_full_window.npz") as z:
        data["bushing_m"] = np.stack([z[f"deflection_{s}_m"] for s in "LR"], axis=1)
        data["bushing_rad"] = np.column_stack(
            [z[f"rotation_deflection_{s}_rad"] for s in "LR"]
        )
    report = audit_trajectory(**data)
    assert not report.within_limits
    assert report.max_bushing_mm == pytest.approx(26.753079)
    assert report.max_bushing_deg == pytest.approx(37.163716)


@pytest.mark.parametrize("key", list(series()))
def test_missing_or_invalid_sample_is_never_a_pass(key: str) -> None:
    data = series()
    data[key].flat[-1] = np.nan
    with pytest.raises(ValueError):
        audit_trajectory(**data)
    data[key] = data[key][:-1]
    with pytest.raises(ValueError):
        audit_trajectory(**data)


def test_active_penalty_has_matching_derivatives_across_neutral() -> None:
    # At high flexion the coupled cost is active even as deviation changes sign.
    h = 1e-4
    d = np.arange(-3, 4) * h
    cost = evaluate_rom(np.deg2rad(np.c_[0 * d + 78, d, 0 * d])).penalty
    left, right = cost[3::-1], cost[3:]
    slope = np.array([-3, 4, -1, 0]) / (2 * h)
    curvature = np.array([2, -5, 4, -1]) / h**2
    assert left @ slope == pytest.approx(-(right @ slope), abs=1e-6)
    assert left @ curvature == pytest.approx(right @ curvature, abs=1e-5)


@pytest.mark.parametrize(
    "key,limit", [("bushing_m", 0.003), ("bushing_rad", np.deg2rad(3))]
)
def test_first_value_above_limit_is_rejected(key: str, limit: float) -> None:
    data = series()
    data[key].flat[0] = np.nextafter(limit, np.inf)
    assert not audit_trajectory(**data).within_limits


@pytest.mark.parametrize(
    "invalid",
    [
        np.zeros((0, 3)),
        np.zeros((3, 1)),
        np.ones((1, 3), dtype=bool),
        np.full((1, 3), 60.0),
    ],
)
def test_rejects_empty_misshaped_boolean_and_nonprincipal_angles(
    invalid: Array,
) -> None:
    with pytest.raises(ValueError):
        evaluate_rom(invalid)


def test_rejects_invalid_rotation_and_vector_channels() -> None:
    data = series()
    data["clubhead_error_rad"][0] = 4
    with pytest.raises(ValueError, match="rotation"):
        audit_trajectory(**data)
    data = series()
    data["bushing_m"] = data["bushing_m"][:, 0]
    with pytest.raises(ValueError, match="shape"):
        audit_trajectory(**data)


@pytest.mark.parametrize("key", list(series()))
def test_masked_sample_cannot_be_scored_as_a_valid_reading(key: str) -> None:
    data = series()
    missing = np.zeros_like(data[key], dtype=bool)
    missing[-1] = True
    data[key] = np.ma.array(data[key], mask=missing)
    with pytest.raises(ValueError, match="masked"):
        audit_trajectory(**data)


def test_raw_wrist_conversion_preserves_missing_sample_guard() -> None:
    raw = np.ma.array([[0.0, 0.0, 0.0]], mask=[[False, True, False]])
    with pytest.raises(ValueError, match="masked"):
        radial_positive_angles(raw, "R")
