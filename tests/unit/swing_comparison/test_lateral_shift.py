"""Pelvis-only intervention and synthetic free-body checks (#17884)."""

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, strategies as st

from src.shared.python.swing_comparison.lateral_shift import (
    FootContact,
    ShiftEvidence,
    apply_lateral_shift,
    evaluate_balance,
)
from src.shared.python.swing_comparison.operator_phase import Array, SwingPhases

pytestmark = pytest.mark.unit


def grid() -> SwingPhases:
    return SwingPhases(np.array([0.0, 0.15, 0.3, 0.45, 0.6, 1.0]), 2, 4)


@given(st.floats(0.4, 1.6), st.floats(-5, 5))
def test_only_target_excursion_changes(scale: float, offset: float) -> None:
    g = grid()
    p = np.column_stack((g.phase, g.phase**2, g.phase**3)) + offset
    axis = np.array([3.0, -4.0, 0.0])
    shifted = apply_lateral_shift(g, p, lateral_shift_scale=scale, target_line=axis)
    np.testing.assert_array_equal(shifted[[0, 4, 5]], p[[0, 4, 5]])
    np.testing.assert_allclose((shifted - p) @ [4, 3, 0], 0, atol=5e-15)
    np.testing.assert_array_equal(shifted[:, 2], p[:, 2])
    assert (shifted[2] - p[0]) @ axis == pytest.approx(scale * ((p[2] - p[0]) @ axis))
    np.testing.assert_array_equal(apply_lateral_shift(g, p, lateral_shift_scale=1), p)
    assert not np.shares_memory(p, shifted)


@pytest.mark.parametrize("join,side", [(0.0, 1), (0.8, -1)])
def test_zero_velocity_and_acceleration_change(join: float, side: int) -> None:
    near = join + side * np.array([1e-4, 2e-4])
    t = np.sort(np.r_[0.0, 0.4, 0.8, 1.0, near])
    g = SwingPhases(t, int(np.searchsorted(t, 0.4)), 4)
    p = np.column_stack((t, t, t))
    delta = apply_lateral_shift(g, p, lateral_shift_scale=1.4) - p
    a, b = delta[np.searchsorted(t, near), 1]
    assert b / a == pytest.approx(16 if join == 0 else 8, rel=0.005)


def evidence(p: Array) -> ShiftEvidence:
    n = len(p)
    z = np.zeros_like(p)
    foot = FootContact(
        origin_m=z + [-0.15, 0, 0],
        force_n=z + [0, 0, 100],
        moment_nm=z.copy(),
        support_xy_m=np.tile(
            [[-0.125, -0.0625], [0.125, -0.0625], [0.125, 0.0625], [-0.125, 0.0625]],
            (n, 1, 1),
        ),
        friction=0.5,
    )
    return ShiftEvidence(
        masses_kg=np.array([5.0, 15.0]),
        segment_com_m=np.stack((p, z + [0, 0, 1]), axis=1),
        left=foot,
        right=replace(
            foot,
            origin_m=z + [0.15, 0, 0],
            force_n=foot.force_n.copy(),
            moment_nm=foot.moment_nm.copy(),
            support_xy_m=foot.support_xy_m.copy(),
        ),
        required_force_n=z + [0, 0, 200],
        required_moment_nm=z.copy(),
    )


def test_fk_uses_shifted_pose_without_prescribing_com() -> None:
    g = grid()
    pelvis = np.zeros((6, 3))
    pelvis[2, 1] = 0.1
    shifted = apply_lateral_shift(g, pelvis, lateral_shift_scale=1.4)
    report = evaluate_balance(g, shifted, evaluate=evidence, min_loaded_n=10)
    np.testing.assert_allclose(report.com_m[2], [0, 0.035, 0.75])
    m = report.metrics
    assert m.max_force_residual_n == 0
    assert m.max_moment_residual_nm == pytest.approx(7)
    assert m.min_friction_margin_n == 50
    assert m.min_left_cop_margin_m == m.min_right_cop_margin_m == 0.0625


def test_contact_violations_are_signed_and_reported_per_foot() -> None:
    g = grid()
    p = np.zeros((6, 3))
    data = evidence(p)
    data.left.moment_nm[1, 1] = -15.625
    data.right.force_n[3] = [36, 48, 100]
    m = evaluate_balance(g, p, evaluate=lambda _: data, min_loaded_n=10).metrics
    assert m.min_left_cop_margin_m == -0.03125
    assert m.min_right_cop_margin_m == 0.0625
    assert m.min_friction_margin_n == -10
    assert m.max_force_residual_n == 60


def test_unloaded_cop_is_unavailable() -> None:
    g = grid()
    p = np.zeros((6, 3))
    data = evidence(p)
    data.left.force_n[:] = 0
    report = evaluate_balance(g, p, evaluate=lambda _: data, min_loaded_n=10)
    assert report.metrics.min_left_cop_margin_m is None
    assert report.metrics.min_right_cop_margin_m == 0.0625
    assert report.metrics.max_force_residual_n == 100


def test_lifted_foot_has_no_friction_margin() -> None:
    g = grid()
    p = np.zeros((6, 3))
    data = evidence(p)
    data.left.force_n[:] = 0
    metrics = evaluate_balance(g, p, evaluate=lambda _: data, min_loaded_n=10).metrics
    assert metrics.min_friction_margin_n == 50
    # A drag force without compression is a violation, not an absent contact.
    data.left.force_n[2, 0] = 5
    metrics = evaluate_balance(g, p, evaluate=lambda _: data, min_loaded_n=10).metrics
    assert metrics.min_friction_margin_n == -5
    data.left.force_n[:] = data.right.force_n[:] = 0
    metrics = evaluate_balance(g, p, evaluate=lambda _: data, min_loaded_n=10).metrics
    assert metrics.min_friction_margin_n is None


def test_cop_is_taken_on_the_ground_below_a_raised_origin() -> None:
    g = grid()
    p = np.zeros((6, 3))
    data = evidence(p)
    data.left.origin_m[:, 2] = 0.5
    data.left.force_n[:, 0] = 10
    metrics = evaluate_balance(g, p, evaluate=lambda _: data, min_loaded_n=10).metrics
    # The ground reaction acts 0.05 m toward -X, not below the origin.
    assert metrics.min_left_cop_margin_m == pytest.approx(0.0625)
    data.left.force_n[:, 0] = 20
    metrics = evaluate_balance(g, p, evaluate=lambda _: data, min_loaded_n=10).metrics
    assert metrics.min_left_cop_margin_m == pytest.approx(0.025)


@pytest.mark.parametrize(
    "case", ["mass", "com", "friction", "hull", "normal", "demand", "threshold"]
)
def test_bad_fk_and_contact_evidence(case: str) -> None:
    g = grid()
    p = np.zeros((6, 3))
    data = evidence(p)
    if case == "mass":
        data.masses_kg[0] = 0
    if case == "com":
        data.segment_com_m[0, 0, 1] = np.nan
    if case == "friction":
        data = replace(data, left=replace(data.left, friction=-1))
    if case == "hull":
        data.left.support_xy_m[2] = 0
    if case == "normal":
        data.right.force_n[2, 2] = -1
    if case == "demand":
        data = replace(data, required_force_n=p[:-1])
    with pytest.raises(ValueError):
        evaluate_balance(
            g, p, evaluate=lambda _: data, min_loaded_n=0 if case == "threshold" else 10
        )


def test_invalid_scale_or_nonhorizontal_line() -> None:
    for k, axis in [(0, [1, 0, 0]), (np.nan, [1, 0, 0]), (1, [0, 0, 1])]:
        with pytest.raises(ValueError):
            apply_lateral_shift(
                grid(), np.ones((6, 3)), lateral_shift_scale=k, target_line=axis
            )
