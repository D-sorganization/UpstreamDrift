"""Matched two-link algebra checks against MuJoCo for the M1 hub model (#18196)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("mujoco")

from src.engines.pendulum_models.python.double_pendulum_model import (
    DoublePendulumDynamics,
    DoublePendulumParameters,
    DoublePendulumState,
    PlanarHub,
    reduction,
)
from src.engines.pendulum_models.python.double_pendulum_model.matched import (
    ACCELERATION_ATOL,
    ACCELERATION_RTOL,
    MatchedModel,
    accelerations_agree,
    solve_free,
)
from src.shared.python.motion_matching.execution.golfer_reference_specs import (
    reference_spec,
)
from src.shared.python.motion_matching.same_input import InputBundle

pytestmark = [pytest.mark.unit, pytest.mark.requires_mujoco]

TORQUES = (5.3, -1.2)
STATES = (
    DoublePendulumState(0.0, 0.0, 0.0, 0.0),
    DoublePendulumState(0.43, -0.71, 1.2, -2.4),
    DoublePendulumState(-1.35, 2.2, -3.1, 0.8),
    DoublePendulumState(2.05, 0.35, 0.6, 3.3),
)
COMBINED_HUB = PlanarHub(
    position_m=(0.8, -0.4),
    velocity_m_s=(-2.1, 1.9),
    acceleration_m_s2=(3.4, -5.2),
    angle_rad=-0.27,
    omega_rad_s=2.7,
    alpha_rad_s2=-4.2,
)
ROTATING_HUB = PlanarHub(
    position_m=(0.8, -0.4), angle_rad=-0.27, omega_rad_s=2.7, alpha_rad_s2=-4.2
)
HUBS = (
    pytest.param(PlanarHub(), id="stationary"),
    pytest.param(
        PlanarHub(position_m=(0.8, -0.4), velocity_m_s=(-2.1, 1.9)),
        id="uniform-translation",
    ),
    pytest.param(ROTATING_HUB, id="rotation"),
    pytest.param(COMBINED_HUB, id="combined"),
)


def _driver_bundle() -> InputBundle:
    """Rebuild the WP2 synthetic driver bundle without touching golfer specs."""
    spec = reference_spec("driver")
    order = tuple(spec["coordinate_order"])
    t = np.arange(4) / 8
    q = np.zeros((len(t), len(order)))
    v = np.zeros_like(q)
    for name, pos, vel in (
        ("TranslationInputX", t**2, 2 * t),
        ("LSInputY", t, np.ones_like(t)),
    ):
        q[:, order.index(name)] = pos
        v[:, order.index(name)] = vel
    return InputBundle(
        json.dumps(spec, sort_keys=True).encode(),
        order,
        float(t[1]),
        q[0],
        v[0],
        np.zeros_like(q[1:]),
        q,
        v,
        "synthetic-open-grip",
    )


@pytest.fixture(scope="module")
def reduced() -> reduction.Reduction:
    return reduction.reduce_bundle(_driver_bundle())


@pytest.fixture(
    scope="module",
    params=["default", "reduced"],
)
def parameters(
    request: pytest.FixtureRequest, reduced: reduction.Reduction
) -> DoublePendulumParameters:
    if request.param == "default":
        return DoublePendulumParameters.default()
    return reduced.parameters


def _engine(
    parameters: DoublePendulumParameters, torques: tuple[float, float] = TORQUES
) -> DoublePendulumDynamics:
    return DoublePendulumDynamics(
        parameters, (lambda *_: torques[0], lambda *_: torques[1])
    )


@pytest.mark.parametrize("state", STATES, ids=lambda s: f"q={s.theta1},{s.theta2}")
@pytest.mark.parametrize("hub", HUBS)
def test_prescribed_hub_accelerations_match_mujoco(
    parameters: DoublePendulumParameters, state: DoublePendulumState, hub: PlanarHub
) -> None:
    expected = MatchedModel(parameters).acceleration(state, hub, TORQUES)
    actual = _engine(parameters).derivatives(0.0, state, hub=hub)[2:]
    assert accelerations_agree(actual, expected)


def test_reduced_export_hubs_match_mujoco(reduced: reduction.Reduction) -> None:
    fixture = MatchedModel(reduced.parameters)
    engine = _engine(reduced.parameters)
    state = DoublePendulumState(0.1, -0.3, 0.7, -1.1)
    dt_s = reduced.evidence["dt_s"]
    for index, hub in enumerate(reduced.hubs):
        expected = fixture.acceleration(state, hub, TORQUES)
        actual = engine.derivatives(index * dt_s, state, hub=hub)[2:]
        assert accelerations_agree(actual, expected)


def test_zero_acceleration_floor() -> None:
    fixture = MatchedModel(DoublePendulumParameters.default())
    zero = DoublePendulumState(0.0, 0.0, 0.0, 0.0)
    acceleration = fixture.acceleration(zero, PlanarHub(), (0.0, 0.0))
    np.testing.assert_allclose(acceleration, (0.0, 0.0), atol=ACCELERATION_ATOL)
    assert accelerations_agree(acceleration, (0.0, 0.0))


def test_changed_mass_disagrees() -> None:
    parameters = DoublePendulumParameters.default()
    changed = replace(
        parameters,
        upper_segment=replace(
            parameters.upper_segment,
            mass_kg=parameters.upper_segment.mass_kg + 1.0,
        ),
    )
    engine = _engine(parameters)
    actual = engine.derivatives(0.0, STATES[1], hub=COMBINED_HUB)[2:]
    other = MatchedModel(changed).acceleration(STATES[1], COMBINED_HUB, TORQUES)
    assert not accelerations_agree(actual, other)
    assert np.max(np.abs(np.asarray(actual) - np.asarray(other))) > 1e3 * (
        ACCELERATION_ATOL + ACCELERATION_RTOL
    )


def test_flipped_hub_acceleration_disagrees() -> None:
    parameters = DoublePendulumParameters.default()
    expected = MatchedModel(parameters).acceleration(STATES[1], COMBINED_HUB, TORQUES)
    ax, ay = COMBINED_HUB.acceleration_m_s2
    flipped = replace(COMBINED_HUB, acceleration_m_s2=(-ax, -ay))
    actual = _engine(parameters).derivatives(0.0, STATES[1], hub=flipped)[2:]
    assert not accelerations_agree(actual, expected)
    assert np.max(np.abs(np.asarray(actual) - np.asarray(expected))) > 1e-3


def test_contracts_refuse_invalid_inputs() -> None:
    parameters = DoublePendulumParameters.default()
    upper = parameters.upper_segment
    fixture = MatchedModel(parameters)
    zero = DoublePendulumState(0.0, 0.0, 0.0, 0.0)
    calls = (
        lambda: fixture.acceleration(replace(zero, phi=0.2), PlanarHub(), (1.0, 1.0)),
        lambda: fixture.acceleration(zero, PlanarHub(), (1.0, float("nan"))),
        lambda: fixture.acceleration(zero, "hub", (1.0, 1.0)),
        lambda: MatchedModel("parameters"),
        lambda: MatchedModel(replace(parameters, constrained_to_plane=False)),
        lambda: MatchedModel(replace(parameters, damping_wrist=-0.1)),
        lambda: MatchedModel(
            replace(parameters, upper_segment=replace(upper, mass_kg=-1.0))
        ),
        lambda: MatchedModel(
            replace(parameters, upper_segment=replace(upper, inertia_about_com=0.0))
        ),
        lambda: accelerations_agree((1.0,), (1.0, 2.0)),
    )
    for call in calls:
        with pytest.raises(ValueError):
            call()


def test_solve_free_rejects_asymmetric_inertia() -> None:
    # Regression: the leading-minor test assumed symmetry, so this indefinite
    # matrix returned (-3, 1) even though x=(1, -1) gives x^T M x = -2.
    free = np.array([[1.0, 4.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="symmetric"):
        solve_free(free, np.array([1.0, 1.0]))


def test_solve_free_contracts() -> None:
    identity = np.eye(2)
    assert solve_free(identity, np.array([1.0, -2.0])) == (1.0, -2.0)
    # Near-symmetric within a norm-scaled tolerance still solves.
    near = np.array([[2.0, 1.0 + 1e-15], [1.0, 2.0]])
    solve_free(near, np.array([1.0, 1.0]))

    bad_calls = (
        # bool must not silently promote to 1.0/0.0
        lambda: solve_free(identity, np.array([True, False])),
        lambda: solve_free(np.array([[True, False], [False, True]]), np.ones(2)),
        # non-finite values
        lambda: solve_free(np.array([[np.nan, 0.0], [0.0, 1.0]]), np.ones(2)),
        lambda: solve_free(identity, np.array([np.inf, 1.0])),
        lambda: solve_free(identity, np.array([1.0, np.nan])),
        # wrong types: complex, strings, non-arrays
        lambda: solve_free(identity, np.array([1.0 + 1j, 1.0])),
        lambda: solve_free(identity, np.array(["1", "1"])),
        lambda: solve_free([[1.0, 0.0], [0.0, 1.0]], np.ones(2)),
        lambda: solve_free(identity, [1.0, 1.0]),
        lambda: solve_free(identity, None),
        # wrong shapes
        lambda: solve_free(np.eye(3), np.ones(2)),
        lambda: solve_free(identity, np.ones(3)),
        lambda: solve_free(identity, np.ones((2, 1))),
        # invalid ranges: indefinite / singular inertia
        lambda: solve_free(np.array([[1.0, 0.0], [0.0, -1.0]]), np.ones(2)),
        lambda: solve_free(np.array([[1.0, 1.0], [1.0, 1.0]]), np.ones(2)),
        lambda: solve_free(np.zeros((2, 2)), np.ones(2)),
    )
    for call in bad_calls:
        with pytest.raises((TypeError, ValueError)):
            call()

    # accelerations_agree shares the strict numeric contract.
    for call in (
        lambda: accelerations_agree((True, 0.0), (1.0, 0.0)),
        lambda: accelerations_agree((float("nan"), 0.0), (1.0, 0.0)),
        lambda: accelerations_agree((1.0, 0.0), (float("inf"), 0.0)),
        lambda: accelerations_agree((1.0, 0.0), (1.0, 0.0), rtol=-1.0),
        lambda: accelerations_agree((1.0, 0.0), (1.0, 0.0), atol=float("inf")),
    ):
        with pytest.raises((TypeError, ValueError)):
            call()
