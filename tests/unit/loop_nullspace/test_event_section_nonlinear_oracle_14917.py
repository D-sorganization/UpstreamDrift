"""Event section and saltation against an exact nonlinear event solve (#14917, N1).

The goldens in ``test_event_section.py`` fix the formulas. These tests check the
physics independently: a curved surface ``g`` is solved exactly for its event
time (no linearization), and the first-order response of the event state and
the post-reset state is compared with ``Pi`` and ``S``. The error must shrink
quadratically with the perturbation, and two planted mistakes must fail:
applying the time shift twice, and dropping the shift from the reset state.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import brentq

from src.shared.python.loop_nullspace.event_section import (
    event_projection,
    event_time_shift_row,
    saltation_matrix,
)

pytestmark = pytest.mark.unit

X0 = np.array([0.30, -0.20, 0.50, 0.10])
F_MINUS = np.array([-0.4, 0.2, -1.1, 0.3])
F_PLUS = np.array([0.1, -0.3, 0.9, 0.2])
R_X = np.diag([1.0, -0.5, 0.8, 1.2]) + 0.05 * np.ones((4, 4))
CURVE = np.array([0.4, -0.3, 0.2, 0.1])
G_T = 0.15


def _g(x: np.ndarray, t: float, g_t: float = G_T) -> float:
    """Curved, time-dependent event surface with a transversal crossing."""
    return float(x[2] + 0.5 * CURVE @ (x * x) + g_t * t)


def _grad(x: np.ndarray) -> np.ndarray:
    return np.array([0.0, 0.0, 1.0, 0.0]) + CURVE * x


def _reset(x: np.ndarray) -> np.ndarray:
    """Smooth reset whose Jacobian at the nominal event is ``R_X``."""
    return R_X @ x + 0.2 * np.sin(x) ** 2


def _event_time(x_start: np.ndarray, g_t: float = G_T) -> float:
    return brentq(lambda t: _g(x_start + F_MINUS * t, t, g_t), -1.0, 2.0, xtol=1e-14)


def _nominal(g_t: float = G_T):
    t_star = _event_time(X0, g_t)
    x_event = X0 + F_MINUS * t_star
    grad = _grad(x_event)
    r_x = R_X + 0.4 * np.diag(np.sin(x_event) * np.cos(x_event))
    return t_star, x_event, grad, r_x


def _direction() -> np.ndarray:
    d = np.array([0.7, -0.4, 0.3, 0.5])
    return d / np.linalg.norm(d)


def _event_state_error(eps: float, shift_twice: bool = False) -> float:
    t_star, x_event, grad, _ = _nominal()
    pi = event_projection(grad, F_MINUS, G_T)
    dx = eps * _direction()
    t_new = _event_time(X0 + dx)
    exact = X0 + dx + F_MINUS * t_new - x_event
    predicted = pi @ dx
    if shift_twice:
        predicted = pi @ predicted
    return float(np.linalg.norm(exact - predicted))


def _post_reset_error(eps: float, drop_shift: bool = False) -> float:
    t_star, x_event, grad, r_x = _nominal()
    dx = eps * _direction()
    t_new = _event_time(X0 + dx)
    x_new = X0 + dx + F_MINUS * t_new
    # State at the nominal event time: reset at the shifted event, then flow on.
    exact = _reset(x_new) + F_PLUS * (t_star - t_new) - (_reset(x_event))
    s_mat = saltation_matrix(r_x, F_MINUS, F_PLUS, grad, G_T)
    if drop_shift:
        s_mat = r_x @ event_projection(grad, F_MINUS, G_T)
    return float(np.linalg.norm(exact - s_mat @ dx))


@pytest.mark.parametrize("builder", [_event_state_error, _post_reset_error])
def test_first_order_error_shrinks_quadratically(builder) -> None:
    coarse, fine = builder(1e-2), builder(5e-3)
    assert fine < coarse / 3.0
    assert builder(1e-3) < 1e-4


def test_a_pure_along_flow_shift_changes_no_event_outcome() -> None:
    """With a static surface, starting later along the flow moves only the time."""
    _, x_event, grad, _ = _nominal(0.0)
    pi = event_projection(grad, F_MINUS, 0.0)
    outcome_rows = np.array([[1.0, 0.0, 0.0, 0.0], [0.2, -1.0, 0.5, 0.3]])
    np.testing.assert_allclose(outcome_rows @ pi @ F_MINUS, 0.0, atol=1e-12)
    eps = 1e-3
    later = X0 + eps * F_MINUS
    moved = later + F_MINUS * _event_time(later, 0.0) - x_event
    np.testing.assert_allclose(outcome_rows @ moved, 0.0, atol=1e-6)
    np.testing.assert_allclose(moved, pi @ (eps * F_MINUS), atol=1e-6)


def test_the_correction_is_applied_once_at_the_event_boundary() -> None:
    _, _, grad, r_x = _nominal()
    pi = event_projection(grad, F_MINUS, G_T)
    row = event_time_shift_row(grad, F_MINUS, G_T)
    s_mat = saltation_matrix(r_x, F_MINUS, F_PLUS, grad, G_T)
    # S = R_x Pi - f+ r: the shift enters the post-reset state exactly once.
    np.testing.assert_allclose(s_mat, r_x @ pi - np.outer(F_PLUS, row), atol=1e-12)
    # S f- = f+ holds on a static surface (g_t = 0), as the docstring states.
    _, _, grad0, r0 = _nominal(0.0)
    s0 = saltation_matrix(r0, F_MINUS, F_PLUS, grad0, 0.0)
    np.testing.assert_allclose(s0 @ F_MINUS, F_PLUS, atol=1e-12)
    # A projection only on a static surface: twice is once there.
    _, _, grad0, _ = _nominal(0.0)
    pi0 = event_projection(grad0, F_MINUS, 0.0)
    assert np.allclose(pi0 @ pi0, pi0, atol=1e-12)


def test_planted_double_shift_and_dropped_shift_are_caught() -> None:
    honest_event = _event_state_error(1e-2)
    honest_post = _post_reset_error(1e-2)
    # On a time-dependent surface Pi is not idempotent, so a doubled shift shows.
    assert _event_state_error(1e-2, shift_twice=True) > 10.0 * honest_event
    assert _post_reset_error(1e-2, drop_shift=True) > 10.0 * honest_post


def test_covariance_through_the_section_stays_symmetric_psd_on_the_surface() -> None:
    _, _, grad, _ = _nominal(0.0)
    pi = event_projection(grad, F_MINUS, 0.0)
    a = np.array(
        [
            [2.0, 0.3, 0.0, 0.1],
            [0.3, 1.0, 0.2, 0.0],
            [0.0, 0.2, 1.5, 0.4],
            [0.1, 0.0, 0.4, 0.8],
        ]
    )
    cov = pi @ a @ pi.T
    np.testing.assert_allclose(cov, cov.T, atol=1e-12)
    assert np.linalg.eigvalsh(cov).min() > -1e-12
    # Section covariance lies on the surface (g_x cov = 0) and drops the flow term.
    np.testing.assert_allclose(grad @ cov, 0.0, atol=1e-11)
    flow_only = pi @ np.outer(F_MINUS, F_MINUS) @ pi.T
    np.testing.assert_allclose(flow_only, 0.0, atol=1e-12)
    assert abs(cov[0, 1]) > 1e-6  # off-diagonal terms survive the projection
