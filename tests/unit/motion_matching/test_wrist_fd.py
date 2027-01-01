"""Synthetic hold-level wrist tests for #18298."""

import numpy as np
import pytest

from src.shared.python.motion_matching.wrist_fd import (
    WristLimits,
    bounded_source,
    wrist_report,
)
from src.shared.python.biomechanics.grip_wrench import HandWrench, analyze_grip

pytestmark = pytest.mark.unit


def limits(**kw):
    return WristLimits(("flex", "dev"), 2.0, 10.0, 1.0, 0.3, "synthetic", **kw)


def test_saturation_slew_and_reversal_across_missing_observations():
    demand = np.array([10.0, -10.0, 5.0])
    source = bounded_source(
        lambda t, q, v: demand, ("flex", "dev", "body"), 0.1, limits()
    )
    q = v = np.zeros(3)
    for j, expected in enumerate([1.0, 2.0, 2.0, 1.0, 0.0, -1.0]):
        if j == 3:
            demand[:2] *= -1
        np.testing.assert_allclose(source(j, j * 0.1, q, v), [expected, -expected, 5.0])
    with pytest.raises(ValueError, match="hold"):
        source(8, 0.8, q, v)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.inf, np.nan, True])
def test_caps(bad):
    with pytest.raises(ValueError):
        WristLimits(("flex",), bad, 1.0, 1.0, 1.0, "synthetic")


def test_passive_and_impulse():
    q = v = np.zeros(3)

    def run(passive):
        return bounded_source(
            lambda t, q, v: np.full(3, 20.0),
            ("flex", "dev", "body"),
            0.1,
            limits(passive=lambda q, v: np.full(2, passive)),
        )

    with pytest.raises(ValueError, match="passive"):
        run(1.01)(0, 0.0, q, v)
    source = run(1.0)
    for i in range(5):
        np.testing.assert_allclose(
            source(i, i * 0.1, q, v), [min(i + 2, 3), min(i + 2, 3), 20.0]
        )


def test_net_wrench_first_and_asymmetric_intervals():
    zero = (0.0, 0.0, 0.0)
    grip = analyze_grip(
        HandWrench("L", zero, zero, (1.0, 0.0, 0.0)),
        HandWrench("R", zero, zero, zero),
        split_method="logged",
    )
    report = wrist_report(grip, lead_side="R", force_n=40.0, torque_nm=2.0)
    assert next(iter(report)) == "net_wrench_at_midpoint"
    assert report["net_wrench_at_midpoint"] == [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    assert report["torque_intervals_nm"]["lead_tx"] == (-1.0, 2.0)


def test_rk4_impulse_through_occlusion():
    from src.shared.python.motion_matching.same_input.integrator import (
        ROOT_COORDINATES,
        StepPolicy,
        integrate,
    )

    class Inertias:
        coordinate_order = (*ROOT_COORDINATES, "flex", "dev")

        def acceleration(self, q, v, tau):
            return tau / 2.0

        def closure_pose_residual(self, q):
            return np.zeros(1)

        def closure_rate_matrix(self, q):
            return np.zeros((1, q.size))

    plant = Inertias()
    zero = np.zeros(len(plant.coordinate_order))

    def track(t, q, v):
        # No visual measurements for the central interval.
        target = 1.0 if t < 0.025 else -1.0 if t >= 0.075 else 0.0
        return 50 * (target - q) - v

    dt = 0.001
    bounds = WristLimits(("flex", "dev"), 2.0, 100.0, 1.0, 0.0006, "synthetic")
    out = integrate(
        plant,
        zero,
        zero,
        bounded_source(track, plant.coordinate_order, dt, bounds),
        steps=50,
        dt_s=2 * dt,
        policy=StepPolicy(substeps=4, effort_holds=2, project=False),
    )
    tau = out.efforts[:, -1]
    assert np.max(np.abs(tau)) == pytest.approx(0.6)
    assert np.max(np.abs(np.diff(tau))) <= 0.1 + 1e-15
    np.testing.assert_allclose(
        2 * np.diff(out.v[:, -1]), dt * tau.reshape(-1, 2).sum(axis=1), atol=1e-16
    )
    assert np.isfinite(out.q).all()
