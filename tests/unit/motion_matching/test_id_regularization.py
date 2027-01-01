"""Analytic and native inverse-dynamics contracts for #18079."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.loop_nullspace.capacity import CapacitySubject, capacity_for
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    FullBodySimulator,
    ROOT_COORDINATES,
)
from src.shared.python.motion_matching.id_regularization import (
    IDOptions,
    solve_weighted,
)

pytestmark = pytest.mark.unit
SUBJECT = CapacitySubject(78, 1.71)
PAIR = np.ones((2, 2)) / 2
SCALE = np.array([1.0, 2.0])


def test_closed_loop_split_and_inertia_projection():
    mass = np.array([[3.0, 1.0], [1.0, 5.0]])
    options = IDOptions(projection="mass", damping=1e-8)
    d = np.array([1.0, 0.0])
    # Weld q1=q2 leaves tangent (1, 1), with inertia [1, 1] M [1, 1]^T = 10.
    response = np.ones((2, 2)) / 10
    tau, projection = solve_weighted(response, d, SCALE, options, mass)
    np.testing.assert_allclose(projection, [0.4, 0.4])
    residual_scale = np.linalg.norm(response) * np.linalg.norm(mass) * np.linalg.norm(d)
    np.testing.assert_allclose(
        response.T @ mass @ (d - projection) / residual_scale, 0, atol=1e-14
    )
    np.testing.assert_allclose(tau, [0.8, 3.2])
    np.testing.assert_allclose(response @ tau, projection)
    for factor in (1e-16, 1e16):
        scaled_mass = factor * mass
        _, scaled_projection = solve_weighted(response, d, SCALE, options, scaled_mass)
        np.testing.assert_allclose(scaled_projection, [0.4, 0.4])
        scaled_residual = (
            np.linalg.norm(response) * np.linalg.norm(scaled_mass) * np.linalg.norm(d)
        )
        np.testing.assert_allclose(
            response.T @ scaled_mass @ (d - scaled_projection) / scaled_residual,
            0,
            atol=1e-14,
        )
    _, euclidean = solve_weighted(response, d, SCALE, IDOptions())
    np.testing.assert_allclose(euclidean, [0.5, 0.5])


def test_smooth_at_legacy_boundary_and_relative_rank():
    def torque(sigma):
        a = np.diag([1.0, sigma])
        tau, _ = solve_weighted(a, np.ones(2), np.ones(2), IDOptions(damping=0.02))
        return tau[1]

    h = 1e-7
    left, mid, right = (torque(0.01 + k * h) for k in (-1, 0, 1))
    assert mid == pytest.approx(20)
    assert (mid - left) / h == pytest.approx((right - mid) / h, rel=5e-5)
    options = IDOptions(rcond=1e-8)
    for scale in (1e-5, 1e5):
        a = np.diag([scale, 1e-10 * scale])
        tau, p = solve_weighted(a, np.ones(2), SCALE, options)
        assert tau[1] == p[1] == 0
    tau, p = solve_weighted(np.zeros((2, 2)), SCALE, SCALE, options)
    assert not tau.any() and not p.any()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"damping": 0},
        {"damping": np.nan},
        {"damping": np.inf},
        {"damping": -np.inf},
        {"damping": True},
        {"damping": "1e-6"},
        {"damping": None},
        {"rcond": -1},
        {"rcond": 1},
        {"rcond": np.nan},
        {"rcond": np.inf},
        {"rcond": -np.inf},
        {"rcond": True},
        {"rcond": "1e-12"},
        {"rcond": None},
        {"projection": "unknown"},
        {"capacity_provider": "not-callable"},
        {"subject": SUBJECT, "capacity_provider": lambda q, v: None},
    ],
)
def test_rejects_invalid_policy(kwargs):
    with pytest.raises(ValueError):
        IDOptions(**kwargs)


def test_rejects_wrong_subject_type():
    with pytest.raises(TypeError):
        IDOptions(subject="not-a-subject")  # type: ignore[arg-type]


def test_bad_metric_or_scale_fails_closed():
    options = IDOptions(projection="mass")
    asymmetric = np.array([[1.0, 9.0], [0.0, 1.0]])
    for mass in (
        None,
        np.eye(3),
        PAIR,
        np.zeros((2, 2)),
        np.array([[1, 1], [0, 1]]),
        asymmetric,
        1e-16 * asymmetric,
        1e16 * asymmetric,
    ):
        with pytest.raises(ValueError):
            solve_weighted(
                np.ones((2, 2)), np.array([1.0, 0.0]), np.ones(2), options, mass
            )
    for scale in ([0, 1], [1], [np.inf, 1]):
        with pytest.raises(ValueError):
            solve_weighted(PAIR, SCALE, np.array(scale), IDOptions())


class _Loop:
    coordinate_order = (*ROOT_COORDINATES, "SpineInputX", "passive", "SpineInputY")
    passive_coordinates = ("passive",)
    upper_body_coordinates = 9

    def affine_dynamics(self, q, v):
        response = np.zeros((9, 2))
        response[[6, 8]] = PAIR
        return response, np.ones(9)

    def mass_matrix(self, q):
        return np.diag([1.0] * 8 + [4.0])


def test_configured_provider_respects_offset_and_passive_rows():
    sim = FullBodySimulator(_Loop())
    base = capacity_for(sim.names, SUBJECT, ("SpineInputX", "SpineInputY"))

    def provider(q, v):
        scale = np.array([1.0, q[6] + v[8]])
        return replace(base, tau_max_positive_nm=scale, tau_max_negative_nm=scale)

    options = IDOptions(projection="mass", capacity_provider=provider)
    sim.configure_inverse_dynamics(
        id_regularization="capacity_weighted", options=options
    )
    q = np.ones(9)
    tau = sim.inverse_dynamics(q, q, np.array([2.0, 1.0]))
    np.testing.assert_allclose(tau[[6, 8]], [0.08, 0.32])
    assert not tau[:6].any() and tau[7] == 0
    with pytest.raises(ValueError):
        sim.configure_inverse_dynamics(id_regularization="typo")
    sim.configure_inverse_dynamics()
    np.testing.assert_allclose(
        sim.inverse_dynamics(q, q, np.array([2.0, 1.0]))[[6, 8]], [0.5, 0.5]
    )


def test_native_registry_and_run_metadata():
    from src.engines.physics_engines.mujoco.python.full_body_model import (
        NativeMujocoFullBodyModel,
    )

    root = Path(__file__).resolve().parents[3]
    spec = root / "docs/development/full_body_models/full_body_spec_v1.json"
    sim = FullBodySimulator(NativeMujocoFullBodyModel(spec.read_bytes()))
    golden = root / "tests/fixtures/motion_matching/legacy_id_trajectory.jsonl"
    frame = json.loads(golden.read_text().splitlines()[1])
    q, v, d = (np.array(frame[k]) for k in ("q", "v", "qdd_target"))
    assert sim.id_regularization == "legacy"
    sim.configure_inverse_dynamics(
        id_regularization="capacity_weighted",
        options=IDOptions(subject=SUBJECT, projection="mass"),
    )
    tau = sim.inverse_dynamics(q, v, d)
    assert np.isfinite(tau).all() and not tau[sim.root].any()
    record = sim.run(q, v, lambda *_: tau, duration_s=0.0001, dt_s=0.0001)
    assert record.id_regularization == "capacity_weighted"


def test_capacity_provider_must_match_actuation_and_directions():
    sim = FullBodySimulator(_Loop())
    base = capacity_for(sim.names, SUBJECT, ("SpineInputX", "SpineInputY"))
    for bad in (
        replace(base, actuated_names=base.actuated_names[::-1]),
        replace(base, tau_max_positive_nm=np.array([-1.0, 1.0])),
        replace(base, tau_max_negative_nm=np.array([1.0])),
    ):

        def provider(q, v, cap=bad):
            return cap

        sim.configure_inverse_dynamics(
            id_regularization="capacity_weighted",
            options=IDOptions(capacity_provider=provider),
        )
        with pytest.raises(ValueError, match="Capacity"):
            sim.inverse_dynamics(np.ones(9), np.ones(9), SCALE)
    with pytest.raises(ValueError, match="subject"):
        sim.configure_inverse_dynamics(
            id_regularization="capacity_weighted", options=IDOptions()
        )
