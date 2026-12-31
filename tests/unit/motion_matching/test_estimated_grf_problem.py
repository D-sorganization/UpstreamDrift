"""Failing-first contract tests for the estimated-GRF conic problem (#18082)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from src.shared.python.motion_matching.estimated_grf_problem import (
    ConicAssemblyWeights,
    ConicModelError,
    ConicPayloadError,
    ConicShapeError,
    ConicSourceError,
    ContactPatchSpec,
    WholeBodyDynamicsState,
    assemble_estimated_grf_problem,
    evaluate_problem_residuals,
    verify_residual_report,
)

pytestmark = pytest.mark.unit

G0 = 9.80665
FOOT = ContactPatchSpec("lead_foot", 0.8, 0.05, 0.12, 0.05)
WEIGHTS = ConicAssemblyWeights(10.0, 1.0, 0.1, 1e-4, 1e-4)


def _state(
    mass: float = 80.0,
    n_act: int = 1,
    contacts: tuple[ContactPatchSpec, ...] = (FOOT,),
    with_weld: bool = False,
) -> WholeBodyDynamicsState:
    nv = 6 + n_act
    h = np.zeros(nv)
    h[2] = mass * G0
    j_c = np.zeros((6 * len(contacts), nv))
    for i in range(len(contacts)):
        j_c[6 * i : 6 * i + 6, :6] = np.eye(6)
    n_w = int(with_weld)
    j_w = np.eye(nv)[6 : 6 + n_w]
    return WholeBodyDynamicsState(
        grf_source="estimated",
        frame_id="z_up_rh",
        units="SI",
        total_mass_kg=mass,
        ref_length_m=1.0,
        mass_matrix=np.diag([mass] * 3 + [12.0, 12.0, 10.0] + [2.0] * n_act),
        bias_vector=h,
        actuation_selector=np.eye(nv)[:, 6:],
        contacts=contacts,
        contact_jacobian=j_c,
        weld_jacobian=j_w,
        weld_jdot_v=np.zeros(n_w),
        qdd_ref=np.zeros(nv),
        tau_ref=np.zeros(n_act),
    )


def test_static_equilibrium_assembly_and_zero_residuals() -> None:
    bundle = assemble_estimated_grf_problem(_state(with_weld=True), WEIGHTS)
    assert bundle.n_vars == 7 + 1 + 6 + 1
    assert bundle.slices.f_grf == slice(8, 14)
    assert bundle.slices.lambda_weld == slice(14, 15)
    assert bundle.a_eq_rank == bundle.a_eq.shape[0]
    assert not bundle.a_eq.flags.writeable
    x = np.zeros(bundle.n_vars)
    x[10] = 80.0 * G0
    report = evaluate_problem_residuals(bundle, x)
    assert report.is_feasible
    assert report.scaled_force_residual == pytest.approx(0.0, abs=1e-12)
    assert report.weld_residual_inf == 0.0
    block = bundle.soc_blocks[0]
    assert np.allclose(-block.g_soc @ x, [0.8 * x[10], 0.0, 0.0])


def test_flight_phase_free_fall_is_feasible() -> None:
    bundle = assemble_estimated_grf_problem(_state(n_act=0, contacts=()), WEIGHTS)
    assert bundle.soc_blocks == ()
    assert bundle.g_lin.shape == (0, bundle.n_vars)
    x = np.zeros(bundle.n_vars)
    x[2] = -G0
    assert evaluate_problem_residuals(bundle, x).is_feasible


def test_infeasible_state_reports_exact_violations() -> None:
    bundle = assemble_estimated_grf_problem(_state(mass=50.0), WEIGHTS)
    fz = 50.0 * G0
    x = np.zeros(bundle.n_vars)
    x[bundle.slices.f_grf] = [1.2 * fz, 0.0, fz, 0.0, 0.25 * fz, 0.10 * fz]
    report = evaluate_problem_residuals(bundle, x)
    assert not report.is_feasible
    assert report.friction_cone_violation == pytest.approx(0.4 * fz, rel=1e-12)
    assert report.cop_violation == pytest.approx(0.13 * fz, rel=1e-12)
    assert report.torsional_violation == pytest.approx(0.05 * fz, rel=1e-12)
    assert report.scaled_force_residual > 0.0
    assert np.max(bundle.g_lin @ x) > 0.0


def test_forged_report_is_rejected_by_recomputation() -> None:
    bundle = assemble_estimated_grf_problem(_state(), WEIGHTS)
    x = np.zeros(bundle.n_vars)
    honest = evaluate_problem_residuals(bundle, x)
    verify_residual_report(bundle, x, honest)
    with pytest.raises(ConicModelError) as exc:
        verify_residual_report(bundle, x, replace(honest, is_feasible=True))
    assert exc.value.code == "FORGED_REPORT"


def test_outputs_are_read_only_copies() -> None:
    bundle = assemble_estimated_grf_problem(_state(), WEIGHTS)
    assert not bundle.a_eq.flags.writeable


@pytest.mark.parametrize(
    ("change", "error", "code"),
    [
        ({"total_mass_kg": True}, ConicPayloadError, "BOOL_NOT_NUMERIC"),
        ({"total_mass_kg": 0.0}, ConicModelError, "NON_POSITIVE_MASS"),
        ({"total_mass_kg": float("nan")}, ConicPayloadError, "NON_FINITE_VALUE"),
        ({"total_mass_kg": 10**400}, ConicPayloadError, "NON_FINITE_VALUE"),
        ({"total_mass_kg": "80"}, ConicPayloadError, "NOT_NUMERIC"),
        ({"bias_vector": [True] + [0.0] * 6}, ConicPayloadError, "BOOL_NOT_NUMERIC"),
        ({"bias_vector": np.full(7, np.inf)}, ConicPayloadError, "NON_FINITE_VALUE"),
        ({"grf_source": "measured"}, ConicSourceError, "INVALID_GRF_SOURCE"),
        ({"units": "cgs"}, ConicSourceError, "INVALID_CONVENTION"),
        ({"contact_jacobian": np.zeros((12, 7))}, ConicShapeError, "SHAPE_MISMATCH"),
        ({"mass_matrix": -np.eye(7)}, ConicModelError, "MASS_MATRIX_NOT_SPD"),
        ({"actuation_selector": np.ones((7, 1))}, ConicModelError, "ROOT_ACTUATED"),
        (
            {"contacts": (replace(FOOT, half_width_y_m=0.0),)},
            ConicModelError,
            "INVALID_SUPPORT_POLYGON",
        ),
    ],
)
def test_invalid_inputs_raise_typed_errors(
    change: dict[str, Any], error: type[Exception], code: str
) -> None:
    with pytest.raises(error) as exc:
        assemble_estimated_grf_problem(replace(_state(), **change), WEIGHTS)
    assert getattr(exc.value, "code", None) == code
