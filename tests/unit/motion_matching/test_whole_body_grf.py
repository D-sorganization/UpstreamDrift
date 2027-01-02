"""Synthetic whole-body WP7a to WP7b solves with independent drift checks."""

from dataclasses import replace
import sys

import numpy as np
import pytest

from src.shared.python.core.constants import STANDARD_GRAVITY as G
from src.shared.python.loop_nullspace import solvers
from src.shared.python.motion_matching.contact_law import (
    ContactParameters,
    GroundPlane,
    sphere_ground_contact,
)
from src.shared.python.motion_matching.contact_wrench_qp import skew
from src.shared.python.motion_matching.estimated_grf_problem import (
    ConicAssemblyWeights,
    ContactPatchSpec,
    WholeBodyDynamicsState,
    assemble_estimated_grf_problem,
    verify_residual_report,
)
from src.shared.python.motion_matching.estimated_grf_solver import (
    EstimatedGRFPayloadError,
    EstimatedGRFSolveStatus as Status,
    SolverUnavailable,
    solve_whole_body_grf,
)

pytestmark = pytest.mark.unit
MASS = 70.0
INERTIA = 12.0
PATCH = ContactPatchSpec("stance", 0.5, 0.03, 0.11, 0.05)
WEIGHTS = ConicAssemblyWeights(30, 2, 0.1, 1e-8, 1e-5)
GROUND = GroundPlane((0, 0, 1), 0)
LAW = ContactParameters(50_000, 0.2, 0.5, 0.4, 0, 0.1)
RADIUS = 0.04
DEPTH = MASS * G / (2 * LAW.stiffness_n_m)


@pytest.fixture
def clarabel_backend():
    pytest.importorskip("clarabel")


def _problem(origins, accel=(0, 0, 0)):
    contacts = tuple(replace(PATCH, contact_id=str(i)) for i in range(len(origins)))
    jc = np.tile(np.eye(6, 7), (len(origins), 1))
    for i, origin in enumerate(origins):
        jc[6 * i : 6 * i + 3, 3:6] = -skew(np.asarray(origin, dtype=float))
    state = WholeBodyDynamicsState(
        grf_source="estimated",
        frame_id="z_up_rh",
        units="SI",
        total_mass_kg=MASS,
        ref_length_m=1.0,
        mass_matrix=np.diag([MASS] * 3 + [INERTIA] * 3 + [2.0]),
        bias_vector=np.array([0, 0, MASS * G, 0, 0, 0, 0]),
        actuation_selector=np.eye(7)[:, 6:],
        contacts=contacts,
        contact_jacobian=jc,
        weld_jacobian=np.eye(7)[6:],
        weld_jdot_v=np.array([0.2]),
        qdd_ref=np.array([*accel, 0, 0, 0, -0.2]),
        tau_ref=np.array([1.5]),
    )
    return assemble_estimated_grf_problem(state, WEIGHTS)


def _drift(forces, dt):
    acceleration = np.asarray(forces) / MASS - np.array([0, 0, G])
    velocities = np.cumsum(acceleration, axis=0) * dt
    positions = np.cumsum(velocities - 0.5 * acceleration * dt, axis=0) * dt
    return np.sqrt(np.mean(np.sum(positions**2, axis=1)))


@pytest.mark.parametrize(
    ("seed", "hunt_crossley", "reference_only", "whole_body"),
    [
        (11, 2.056, 5.984, 6.982),
        (22, 3.951, 4.392, 13.263),
        (33, 2.309, 17.801, 17.801),
    ],
)
@pytest.mark.usefixtures("clarabel_backend")
def test_equal_information_drift_comparison(
    seed, hunt_crossley, reference_only, whole_body
):
    """#18446: the published table, with the reference-only control."""
    drift = _noisy_stance(seed)

    assert drift == pytest.approx((hunt_crossley, reference_only, whole_body), abs=5e-3)
    # With marker-only information the estimator beats neither comparator.
    assert drift[2] >= drift[1] - 1e-3
    assert drift[2] > drift[0]


def _noisy_stance(seed):
    """Return (Hunt-Crossley, reference-only, whole-body) drift in mm.

    All three see the same input: foot heights with 1 mm RMS marker noise. The
    root acceleration reference is differentiated from those heights.
    """
    rng = np.random.default_rng(seed)
    dt = 1 / 120
    heights = RADIUS - DEPTH + rng.normal(0, 0.001, (48, 2))
    rates = np.gradient(heights, dt, axis=0)
    references = np.gradient(rates, dt, axis=0).mean(axis=1)
    baseline, control, estimated = [], [], []
    for z, v, a in zip(
        heights.tolist(), rates.tolist(), references.tolist(), strict=True
    ):
        samples = [
            sphere_ground_contact(
                np.array([0, y, q]), np.array([0, 0, b]), RADIUS, GROUND, LAW
            )
            for y, q, b in zip((-0.15, 0.15), z, v, strict=True)
        ]
        origins = [s.contact_point_m - [0, 0, 1] for s in samples]
        baseline.append(sum(s.normal_force_n + s.friction_force_n for s in samples))
        control.append(MASS * np.array([0, 0, a + G]))
        estimated.append(_solve_stance_force(_problem(origins, (0, 0, a))))
    return tuple(1000 * _drift(f, dt) for f in (baseline, control, estimated))


def _solve_stance_force(problem):
    """Solve one frame, audit its residuals and return the net contact force."""
    result = solve_whole_body_grf(problem)
    assert result.status is Status.OPTIMAL and result.feasible
    x, report = result.x, result.residuals
    assert x is not None and report is not None and not x.flags.writeable
    verify_residual_report(problem, x, report)
    assert result.max_cop_violation_m is not None
    assert report.is_feasible and report.weld_residual_inf <= 1e-6
    assert (
        max(
            report.scaled_force_residual,
            report.scaled_moment_residual,
            report.friction_cone_violation,
            report.cop_violation,
            report.torsional_violation,
            result.max_cop_violation_m,
        )
        <= 1e-6
    )
    force = x[problem.slices.f_grf].reshape(-1, 6)[:, :3].sum(axis=0)
    np.testing.assert_allclose(force / MASS - [0, 0, G], x[:3], atol=1e-8)
    assert x[6] == pytest.approx(-0.2)
    assert x[problem.slices.tau_act][0] == pytest.approx(1.5, abs=0.01)
    return force


@pytest.mark.usefixtures("clarabel_backend")
def test_soft_reference_retains_the_assembled_quadratic_objective():
    problem = _problem([[0, -0.15, -1], [0, 0.15, -1]])
    result = solve_whole_body_grf(problem)
    # Symmetry gives each foot half the load m (g + a).
    penalty = WEIGHTS.grf_reg_weight * MASS**2 / 2
    expected = -G * penalty / (WEIGHTS.root_qdd_weight**2 + penalty)
    assert result.x is not None
    assert result.x[2] == pytest.approx(expected, abs=1e-9)


@pytest.mark.usefixtures("clarabel_backend")
def test_static_hunt_crossley_equilibrium_and_flight():
    center = np.array([0, 0, RADIUS - DEPTH])
    contact = sphere_ground_contact(center, np.zeros(3), RADIUS, GROUND, LAW)
    assert 2 * contact.normal_force_n[2] == pytest.approx(MASS * G)
    problem = _problem([])
    shot = solve_whole_body_grf(problem)
    assert shot.feasible and shot.x is not None
    assert shot.x[2] == pytest.approx(-G)
    assert shot.x[problem.slices.f_grf].size == 0


@pytest.mark.parametrize("violation", ["diagonal_friction", "cop", "torsion"])
@pytest.mark.usefixtures("clarabel_backend")
def test_prescribed_acceleration_rejects_impossible_wrenches(violation):
    problem = _problem([[0, 0, -1]])
    root = np.zeros(6)
    if violation == "diagonal_friction":
        # Each axis alone fits the friction box. Their norm exceeds the cone.
        root[:2] = 0.4 * G
        root[3:5] = np.array([1, -1]) * MASS * 0.4 * G / INERTIA
    elif violation == "cop":
        root[4] = (PATCH.half_length_x_m + 0.01) * MASS * G / INERTIA
    else:
        root[5] = 2 * PATCH.mu_torsional_m * MASS * G / INERTIA
    shot = solve_whole_body_grf(problem, required_root_qdd=root)
    assert shot.status is Status.PRIMAL_INFEASIBLE and not shot.feasible
    assert shot.x is None and shot.residuals is None and shot.reason
    assert shot.dual_ray is not None
    control = solve_whole_body_grf(problem, required_root_qdd=root / 2)
    assert control.feasible and control.x is not None
    np.testing.assert_allclose(control.x[:6], root / 2, atol=1e-7)


def test_invalid_prescribed_root():
    problem = _problem([[0, 0, -1]])
    for bad in (np.zeros(5), np.ones(6, dtype=bool), np.full(6, np.nan)):
        with pytest.raises(EstimatedGRFPayloadError):
            solve_whole_body_grf(problem, required_root_qdd=bad)


@pytest.mark.parametrize("origins", ([[0, 0, -1]], []), ids=("stance", "flight"))
def test_missing_backend_fails_closed(monkeypatch, origins):
    problem = _problem(origins)
    monkeypatch.setitem(sys.modules, "clarabel", None)
    with pytest.raises(SolverUnavailable):
        solve_whole_body_grf(problem)


def test_failed_residual_gate_withholds_candidate(monkeypatch):
    problem = _problem([[0, 0, -1]])
    bogus = solvers.ConicResult(solvers.SolveStatus.OPTIMAL, x=np.zeros(problem.n_vars))
    monkeypatch.setattr(solvers, "solve_socp", lambda *a, **kw: bogus)
    result = solve_whole_body_grf(problem)
    assert result.status is Status.NUMERICAL_ERROR
    assert result.x is None and not result.feasible and result.reason


def test_meter_based_corner_violation_is_not_hidden_by_small_load(monkeypatch):
    problem = _problem([[0, 0, -1]])
    x = np.zeros(problem.n_vars)
    fz = 0.01
    moment = np.array(
        [(PATCH.half_width_y_m + 8e-7) * fz, (PATCH.half_length_x_m + 8e-7) * fz, 0]
    )
    x[problem.slices.f_grf] = np.r_[0, 0, fz, moment]
    x[2] = fz / MASS - G
    x[3:6] = moment / INERTIA
    x[6] = -0.2
    x[problem.slices.lambda_weld] = -0.4
    raw = solvers.ConicResult(solvers.SolveStatus.OPTIMAL, x=x)
    monkeypatch.setattr(solvers, "solve_socp", lambda *a, **kw: raw)
    result = solve_whole_body_grf(problem)
    assert result.residuals is not None and result.residuals.is_feasible
    assert result.max_cop_violation_m == pytest.approx(np.sqrt(2) * 8e-7)
    assert not result.feasible and result.x is None
