"""Unit tests for the pure-numpy gradient math in fit_swing_pinocchio.

These tests exercise the polynomial-torque chain rule and the rotation
matrix -> quaternion helper without importing pinocchio. They run on
every CI lane and serve as the executable spec for the analytical
Jacobian's polynomial layer.

The full LM driver is exercised in
``tests/heavy_integration/test_pinocchio_fit_swing.py``.
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

# Lazy import so unit lane does not pull pinocchio (we only touch the
# pure-numpy helpers).
fit_swing_mod = importlib.import_module(
    "src.engines.physics_engines.pinocchio.python.motion_matching.fit_swing"
)
polynomial_basis = fit_swing_mod.polynomial_basis
polynomial_torque_chain_rule = fit_swing_mod.polynomial_torque_chain_rule
rotmat_to_quat_wxyz = fit_swing_mod.rotmat_to_quat_wxyz

simulate_mod = importlib.import_module(
    "src.engines.physics_engines.pinocchio.python.motion_matching.simulate"
)
COEFFS_PER_JOINT = simulate_mod.COEFFS_PER_JOINT
evaluate_polynomial_torque = simulate_mod.evaluate_polynomial_torque


pytestmark = pytest.mark.unit


# --------------------------------------------------------------------------- #
# polynomial_basis
# --------------------------------------------------------------------------- #


class TestPolynomialBasis:
    """B[i, k] = t[i]**k contract."""

    def test_shape_and_values_at_t_one(self) -> None:
        B = polynomial_basis(np.array([1.0]))
        assert B.shape == (1, COEFFS_PER_JOINT)
        # 1**k == 1 for all k.
        np.testing.assert_array_equal(B[0], 1.0)

    def test_t_zero_only_constant(self) -> None:
        B = polynomial_basis(np.array([0.0]))
        # 0**0 conventionally 1; t**k for k>=1 is zero.
        np.testing.assert_array_equal(B[0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    def test_powers_are_correct(self) -> None:
        ts = np.array([0.0, 0.5, 1.0, 2.0])
        B = polynomial_basis(ts)
        for i, t in enumerate(ts):
            for k in range(COEFFS_PER_JOINT):
                assert B[i, k] == pytest.approx(t**k)

    def test_rejects_nonfinite(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            polynomial_basis(np.array([np.nan]))


# --------------------------------------------------------------------------- #
# polynomial_torque_chain_rule
# --------------------------------------------------------------------------- #


class TestPolynomialTorqueChainRule:
    """``∂tau / ∂theta`` is block-diagonal with [1, t, t^2, ..., t^6] blocks."""

    @pytest.mark.parametrize("n_joints", [1, 3, 7, 23])
    def test_shape(self, n_joints: int) -> None:
        J = polynomial_torque_chain_rule(0.5, n_joints)
        assert J.shape == (n_joints, n_joints * COEFFS_PER_JOINT)

    def test_block_diagonal_structure(self) -> None:
        n_joints = 4
        t = 0.7
        J = polynomial_torque_chain_rule(t, n_joints)
        for j in range(n_joints):
            for jp in range(n_joints):
                block = J[j, jp * COEFFS_PER_JOINT : (jp + 1) * COEFFS_PER_JOINT]
                if j == jp:
                    expected = np.array([t**k for k in range(COEFFS_PER_JOINT)])
                    np.testing.assert_allclose(block, expected)
                else:
                    np.testing.assert_array_equal(block, 0.0)

    def test_chain_rule_matches_finite_difference(self) -> None:
        """Numerical sanity: J @ delta_theta ≈ tau(theta+delta) - tau(theta)."""
        rng = np.random.default_rng(0)
        n_joints = 5
        t = 0.4
        nx = n_joints * COEFFS_PER_JOINT
        theta = rng.standard_normal(nx)
        delta = 1e-6 * rng.standard_normal(nx)

        J = polynomial_torque_chain_rule(t, n_joints)

        coeffs = theta.reshape(n_joints, COEFFS_PER_JOINT)
        coeffs_p = (theta + delta).reshape(n_joints, COEFFS_PER_JOINT)
        tau = evaluate_polynomial_torque(coeffs, t)
        tau_p = evaluate_polynomial_torque(coeffs_p, t)

        analytic = J @ delta
        numeric = tau_p - tau
        np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-9)

    def test_rejects_invalid_inputs(self) -> None:
        with pytest.raises(ValueError, match="finite"):
            polynomial_torque_chain_rule(np.nan, 3)
        with pytest.raises(ValueError, match="positive int"):
            polynomial_torque_chain_rule(0.5, 0)
        with pytest.raises(ValueError, match="positive int"):
            polynomial_torque_chain_rule(0.5, -1)


# --------------------------------------------------------------------------- #
# rotmat_to_quat_wxyz
# --------------------------------------------------------------------------- #


class TestRotmatToQuatWxyz:
    """Round-trip: known rotations -> known quaternions, scalar-positive."""

    def test_identity_is_unit_w(self) -> None:
        R = np.eye(3)
        q = rotmat_to_quat_wxyz(R)
        np.testing.assert_allclose(q, [1.0, 0.0, 0.0, 0.0], atol=1e-12)

    def test_rotation_about_x_pi_over_2(self) -> None:
        c, s = np.cos(np.pi / 4), np.sin(np.pi / 4)
        R = np.array(
            [
                [1, 0, 0],
                [0, np.cos(np.pi / 2), -np.sin(np.pi / 2)],
                [0, np.sin(np.pi / 2), np.cos(np.pi / 2)],
            ]
        )
        q = rotmat_to_quat_wxyz(R)
        np.testing.assert_allclose(q, [c, s, 0.0, 0.0], atol=1e-9)

    def test_unit_norm_invariant(self) -> None:
        rng = np.random.default_rng(7)
        # Build a stack of random rotations from random axis-angles.
        n = 16
        R_stack = np.empty((n, 3, 3))
        for i in range(n):
            axis = rng.standard_normal(3)
            axis = axis / np.linalg.norm(axis)
            angle = rng.uniform(-np.pi, np.pi)
            K = np.array(
                [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
            )
            R_stack[i] = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        Q = rotmat_to_quat_wxyz(R_stack)
        norms = np.linalg.norm(Q, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-9)
        # Scalar-positive convention:
        assert np.all(Q[:, 0] >= 0.0)

    def test_single_matrix_returns_1d(self) -> None:
        q = rotmat_to_quat_wxyz(np.eye(3))
        assert q.shape == (4,)

    def test_stacked_matrices_returns_2d(self) -> None:
        R = np.tile(np.eye(3), (5, 1, 1))
        Q = rotmat_to_quat_wxyz(R)
        assert Q.shape == (5, 4)

    def test_rejects_wrong_shape(self) -> None:
        with pytest.raises(ValueError, match=r"\(\.\.\., 3, 3\)"):
            rotmat_to_quat_wxyz(np.zeros((3, 3, 3, 3)))


# --------------------------------------------------------------------------- #
# FitOptions / FitResult invariants
# --------------------------------------------------------------------------- #


class TestFitOptionsInvariants:
    """Frozen dataclass + sane defaults."""

    def test_default_jac_mode_is_analytical(self) -> None:
        FitOptions = fit_swing_mod.FitOptions
        opts = FitOptions()
        assert opts.jac_mode == "analytical"

    def test_default_max_iter_under_spec_target(self) -> None:
        # Spec target: < 50 LM outer iterations on the recovery problem.
        FitOptions = fit_swing_mod.FitOptions
        opts = FitOptions()
        assert opts.max_iter <= 50

    def test_options_are_frozen(self) -> None:
        from dataclasses import FrozenInstanceError

        FitOptions = fit_swing_mod.FitOptions
        opts = FitOptions()
        with pytest.raises(FrozenInstanceError):
            opts.max_iter = 100  # type: ignore[misc]


# --------------------------------------------------------------------------- #
# orientation_residual_gradient_axis & test_orientation_jacobian_fd (UD-01)
# --------------------------------------------------------------------------- #


class TestOrientationResidualGradient:
    """Analytical gradient of geodesic angle matches finite difference to 1e-6 (UD-01)."""

    def test_orientation_jacobian_fd(self) -> None:
        """Analytic orientation row matches finite-difference Jacobian to 1e-6."""
        orientation_residual_gradient_axis = getattr(
            fit_swing_mod, "orientation_residual_gradient_axis", None
        )
        assert orientation_residual_gradient_axis is not None, (
            "orientation_residual_gradient_axis must be implemented in fit_swing"
        )

        rng = np.random.default_rng(42)
        # Random axis and angle for target vs sim
        axis = rng.standard_normal(3)
        axis = axis / np.linalg.norm(axis)
        angle = 0.35  # ~20 degrees
        q_target = np.array([1.0, 0.0, 0.0, 0.0])
        # q_sim rotated by angle about axis
        q_sim = np.concatenate([[np.cos(angle / 2.0)], np.sin(angle / 2.0) * axis])

        u_analytic = orientation_residual_gradient_axis(q_sim, q_target)

        # Finite difference gradient with respect to world angular perturbation delta_phi
        eps = 1e-7
        u_fd = np.zeros(3)
        for k in range(3):
            dphi = np.zeros(3)
            dphi[k] = eps
            # Perturb q_sim by delta_phi: q_pert = [1, 0.5 * dphi] * q_sim
            qw, qx, qy, qz = q_sim
            pw, px, py, pz = 1.0, 0.5 * dphi[0], 0.5 * dphi[1], 0.5 * dphi[2]
            q_plus = np.array(
                [
                    pw * qw - px * qx - py * qy - pz * qz,
                    pw * qx + px * qw + py * qz - pz * qy,
                    pw * qy - px * qz + py * qw + pz * qx,
                    pw * qz + px * qy - py * qx + pz * qw,
                ]
            )
            q_plus = q_plus / np.linalg.norm(q_plus)

            dot_orig = np.clip(abs(float(np.dot(q_sim, q_target))), -1.0, 1.0)
            dot_plus = np.clip(abs(float(np.dot(q_plus, q_target))), -1.0, 1.0)
            theta_orig = 2.0 * np.arccos(dot_orig)
            theta_plus = 2.0 * np.arccos(dot_plus)
            u_fd[k] = (theta_plus - theta_orig) / eps

        np.testing.assert_allclose(u_analytic, u_fd, rtol=1e-5, atol=1e-6)


# --------------------------------------------------------------------------- #
# UD-02 (#13872): Residual regulariser and torque bounds
# --------------------------------------------------------------------------- #


class TestResidualAndBoundsUD02:
    """Acceptance for UD-02 (#13872):
    1. _build_residual_vector includes regulariser residual (scalar weighted by sqrt(lambda_)).
    2. Residual vector layout matches docstring: [r_butt, r_ch, r_anc, r_ori, r_reg] with length 7*N + 4.
    3. fit_swing_pinocchio enforces torque coefficient box bounds via method='trf'.
    """

    def test_residual_includes_regulariser(self) -> None:
        from src.shared.python.motion_matching.club_target import (
            ClubTarget,
            SourceProvenance,
        )
        from src.shared.python.motion_matching.cost import CostOptions

        N = 10
        t = np.linspace(0.0, 0.05, N)
        out = simulate_mod.SimOut(
            time=t,
            q=np.zeros((N, 2)),
            qd=np.zeros((N, 2)),
            qdd=np.zeros((N, 2)),
            tau=np.zeros((N, 2)),
            grip=np.zeros((N, 3)),
            grip_quat=np.tile([1.0, 0.0, 0.0, 0.0], (N, 1)),
            clubhead=np.zeros((N, 3)),
            club_quat=np.tile([1.0, 0.0, 0.0, 0.0], (N, 1)),
        )
        target = ClubTarget(
            time=t,
            butt=np.zeros((N, 3)),
            clubhead=np.zeros((N, 3)),
            club_quat=np.tile([1.0, 0.0, 0.0, 0.0], (N, 1)),
            impact_idx=5,
            source=SourceProvenance(
                filename="synth",
                format="synth",
                subject_id="sub",
                trial_id="t1",
                sha256="0" * 64,
            ),
        )
        opts = CostOptions(lambda_=1e-4, regularizer="coeff_l2")
        theta = np.ones(14, dtype=np.float64) * 2.0  # dot(theta, theta) = 14 * 4 = 56

        _build_residual_vector = fit_swing_mod._build_residual_vector
        r = _build_residual_vector(out, target, opts, theta=theta)

        # Expected layout: [r_pos_butt (3N), r_pos_clubhead (3N), r_anchor (3),
        #                   r_orientation (N), r_regularizer (1)]
        expected_len = 7 * N + 4
        assert len(r) == expected_len, (
            f"Residual vector length must be 7*N + 4 = {expected_len}, got {len(r)}"
        )
        expected_r_reg = np.sqrt(opts.lambda_ * np.dot(theta, theta))
        assert r[-1] == pytest.approx(expected_r_reg)

    def test_least_squares_respects_torque_bounds(self) -> None:
        from unittest.mock import MagicMock, patch

        from src.engines.physics_engines.pinocchio.python.simulate_with_coefficients import (
            polynomial_torque_bounds,
        )
        from src.shared.python.motion_matching.club_target import (
            ClubTarget,
            SourceProvenance,
        )

        N = 10
        t = np.linspace(0.0, 0.05, N)
        target = ClubTarget(
            time=t,
            butt=np.zeros((N, 3)),
            clubhead=np.zeros((N, 3)),
            club_quat=np.tile([1.0, 0.0, 0.0, 0.0], (N, 1)),
            impact_idx=5,
            source=SourceProvenance(
                filename="synth",
                format="synth",
                subject_id="sub",
                trial_id="t1",
                sha256="0" * 64,
            ),
        )

        n_joints = 2
        nx = n_joints * simulate_mod.COEFFS_PER_JOINT
        lb, ub = polynomial_torque_bounds(n_joints)

        mock_result = MagicMock()
        mock_result.x = np.clip(np.zeros(nx), lb, ub)
        mock_result.cost = 0.0
        mock_result.nfev = 5
        mock_result.njev = 2
        mock_result.status = 1
        mock_result.message = "Converged"

        mock_model = MagicMock()
        mock_model.nv = n_joints

        dummy_simout = simulate_mod.SimOut(
            time=t,
            q=np.zeros((N, n_joints)),
            qd=np.zeros((N, n_joints)),
            qdd=np.zeros((N, n_joints)),
            tau=np.zeros((N, n_joints)),
            grip=np.zeros((N, 3)),
            grip_quat=np.tile([1.0, 0.0, 0.0, 0.0], (N, 1)),
            clubhead=np.zeros((N, 3)),
            club_quat=np.tile([1.0, 0.0, 0.0, 0.0], (N, 1)),
        )

        with (
            patch.object(fit_swing_mod, "_get_cached_model", return_value=mock_model),
            patch.object(
                fit_swing_mod, "simulate_with_coefficients", return_value=dummy_simout
            ),
            patch("scipy.optimize.least_squares", return_value=mock_result) as mock_lsq,
        ):
            fit_opts = fit_swing_mod.FitOptions(max_iter=5)
            fit_res = fit_swing_mod.fit_swing_pinocchio(target, fit_opts)

            assert mock_lsq.called
            _, lsq_kwargs = mock_lsq.call_args
            assert lsq_kwargs.get("method") == "trf", (
                f"least_squares must use bounded method 'trf', got {lsq_kwargs.get('method')!r}"
            )
            assert "bounds" in lsq_kwargs, "least_squares must receive bounds parameter"
            b_lb, b_ub = lsq_kwargs["bounds"]
            np.testing.assert_allclose(b_lb, lb)
            np.testing.assert_allclose(b_ub, ub)
            assert np.all(fit_res.theta_optimal >= lb)
            assert np.all(fit_res.theta_optimal <= ub)


def test_fit_driver_option_helpers_enforce_their_contracts() -> None:
    """Initial guess, Jacobian mode, bounds and grid helpers fail loudly."""
    from types import SimpleNamespace

    fit_options = fit_swing_mod.FitOptions
    lb, ub = -np.ones(2), np.ones(2)
    clipped = fit_swing_mod._initial_theta(
        fit_options(theta0=np.array([5.0, -5.0])), 2, lb, ub
    )
    np.testing.assert_array_equal(clipped, [1.0, -1.0])
    with pytest.raises(ValueError, match="theta0 has shape"):
        fit_swing_mod._initial_theta(fit_options(theta0=np.zeros(3)), 2, lb, ub)
    seeded = [
        fit_swing_mod._initial_theta(fit_options(rng_seed=3), 2, lb, ub)
        for _ in range(2)
    ]
    np.testing.assert_array_equal(seeded[0], seeded[1])

    fd = fit_options(jac_mode="finite_difference")
    assert fit_swing_mod._jacobian_arg(fd, None, None, [0]) == ("2-point", "trf-fd")
    with pytest.raises(ValueError, match="jac_mode"):
        fit_swing_mod._jacobian_arg(fit_options(jac_mode="bogus"), None, None, [0])

    fit_swing_mod._require_within_bounds(np.array([1.0 + 1e-9, 0.0]), lb, ub)
    with pytest.raises(ValueError, match="box bounds"):
        fit_swing_mod._require_within_bounds(np.array([1.1, 0.0]), lb, ub)

    target = SimpleNamespace(time=np.array([0.0, 0.002, 0.004]))
    sim_options = fit_swing_mod._target_sim_options(target)
    assert (sim_options.dt, sim_options.t_final) == (0.002, 0.004)
    with pytest.raises(ValueError, match="at least 2"):
        fit_swing_mod._target_sim_options(SimpleNamespace(time=np.zeros(1)))


def test_residual_row_weights_scale_by_inverse_sqrt_samples() -> None:
    """Position/orientation rows scale by 1/sqrt(n); the impact anchor does not."""
    from src.shared.python.motion_matching.cost import CostOptions

    opts = CostOptions(w_position=4.0, w_orientation=9.0, w_anchor_impact=16.0)
    assert fit_swing_mod._residual_row_weights(opts, 4) == (1.0, 1.5, 4.0)


def test_regulariser_jacobian_is_unit_direction_or_zero() -> None:
    """Only the coeff_l2 regulariser contributes; a zero theta gives a zero row."""
    from src.shared.python.motion_matching.cost import CostOptions

    theta = np.array([3.0, 4.0])
    l2 = CostOptions(regularizer="coeff_l2", lambda_=4.0)
    np.testing.assert_allclose(
        fit_swing_mod._regulariser_jacobian(theta, l2, 2), [[1.2, 1.6]]
    )
    assert not fit_swing_mod._regulariser_jacobian(np.zeros(2), l2, 2).any()
    other = CostOptions(regularizer="total_work", lambda_=4.0)
    assert fit_swing_mod._regulariser_jacobian(theta, other, 2).shape == (1, 2)
    assert not fit_swing_mod._regulariser_jacobian(theta, other, 2).any()
