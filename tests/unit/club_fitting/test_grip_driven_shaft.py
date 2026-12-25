"""Grip-driven shaft simulation on a synthetic planar-arc grip motion (#15684)."""

from __future__ import annotations

import dataclasses
import functools
import json
import math
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip("mujoco")

from src.shared.python.club_fitting import grip_driven_shaft as g  # noqa: E402
from src.shared.python.club_fitting.grip_driven_shaft import (  # noqa: E402
    HeadGeometry,
    simulate_grip_driven_shaft,
)
from src.shared.python.club_fitting.grip_motion import (  # noqa: E402
    ClubPoseTrack,
    GripMotion,
    grip_point_in_club,
    load_settings,
)
from src.shared.python.motion_matching import club_models as cm  # noqa: E402
from src.shared.python.motion_matching.club_shaft_chain import (  # noqa: E402
    build_shaft_chain,
)

pytestmark = pytest.mark.unit

OMEGA = 12.0  # rad/s about world z, constant
IMPACT_S = 0.0
SAMPLE_DT = 0.002
HEAD = HeadGeometry(np.array([0.0, 0.0, cm.HEAD_HEIGHT_M]), np.array([0.0, 0.0, 1.0]))
FAST = dataclasses.replace(
    load_settings(),
    lead_in_s=0.06,
    post_impact_s=0.005,
    integration_dt_s=2e-4,
    record_every=1,
)


def arc_track(accel: float = 0.0) -> ClubPoseTrack:
    """Club swung about the vertical through the grip at a constant rate.

    The shaft stays horizontal (club +y along the world x axis at t=0) and the
    grip point moves along +x with constant ``accel`` so the arc is planar.
    """
    t = np.arange(-0.6, 0.05, SAMPLE_DT)
    base = Rotation.from_euler("z", -90.0, degrees=True)
    rot = Rotation.from_rotvec(np.outer(OMEGA * t, [0.0, 0.0, 1.0])) * base
    grip = np.stack([0.5 * accel * t**2, 0.0 * t, 1.0 + 0.0 * t], axis=1)
    return ClubPoseTrack(t, grip, rot.as_matrix())


@functools.cache
def run(scale: float, flex: str = "Stiff"):
    chain = build_shaft_chain(cm.DRIVER, flex=flex, stiffness_scale=scale)
    return simulate_grip_driven_shaft(arc_track(), chain, HEAD, IMPACT_S, FAST)


#: Grip acceleration (m/s^2) of the fixture whose static bend is itself moving:
#: on a constant-rate arc the bend is almost steady, so it cannot show #17197.
MOVING_BEND_ACCEL = 200.0
#: Start of the moving-bend fixture and the longest span a test integrates.
T0_S = -0.20
TRANSIENT_S = 0.03


def moving_bend_sim(
    accel: float = MOVING_BEND_ACCEL, *, links: int = 4, scale: float = 1.0
) -> g._ChainSim:
    """Sim of the moving-static-bend arc, on a wide enough motion window."""
    cfg = dataclasses.replace(load_settings(), integration_dt_s=FAST.integration_dt_s)
    motion = GripMotion(
        arc_track(accel), grip_point_in_club(cm.DRIVER), -0.30, -0.002, cfg
    )
    chain = build_shaft_chain(cm.DRIVER, links, stiffness_scale=scale)
    return g._ChainSim(g.chain_model(chain, FAST.integration_dt_s), motion)


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_soft_shaft_bend_balances_load_at_each_start_sample(offset: int) -> None:
    """The old fixed point oscillates on this two-link shaft (#17343)."""
    sim = moving_bend_sim(links=2, scale=0.4)
    t = T0_S + offset * g._STATIC_RATE_STEP_S
    q = sim.quasi_static(t)
    # Reconstruct the generalized load independently of the acceleration solve.
    root_accel = sim.set_state(t, q, np.zeros(sim.nc))
    sim.mujoco.mj_forward(sim.m, sim.d)
    sim.mujoco.mj_fullM(sim.m, sim.M, sim.d.qM)
    load = sim.d.qfrc_passive[6:] - sim.d.qfrc_bias[6:] - sim.M[6:, :6] @ root_accel
    assert np.max(np.abs(load / sim.stiff)) < 1e-12


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_no_equilibrium_stops_run_before_integration(
    monkeypatch: pytest.MonkeyPatch, offset: int
) -> None:
    """A constant nonzero load has no root, even for a rate-only sample."""
    sim = moving_bend_sim()
    bad_time = T0_S + offset * g._STATIC_RATE_STEP_S
    sim.M[:] = np.eye(sim.m.nv)

    def unbalanced(t: float, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        return sim.stiff if t == bad_time else np.zeros_like(q)

    monkeypatch.setattr(sim, "accel", unbalanced)
    with pytest.raises(FloatingPointError, match="static bend"):
        sim.run(T0_S, T0_S + FAST.integration_dt_s, FAST.integration_dt_s, 1)


def test_nonfinite_bend_load_stops_before_another_model_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Never pass a nonfinite trial bend to the dynamics engine."""
    sim = moving_bend_sim()

    def invalid_load(t: float, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        assert np.all(np.isfinite(q))
        return np.full_like(q, np.nan)

    monkeypatch.setattr(sim, "accel", invalid_load)
    with pytest.raises(FloatingPointError, match="static bend"):
        sim.quasi_static(T0_S)


def drift_from_static(sim: g._ChainSim, span: float) -> float:
    """Largest chain-coordinate departure from the quasi-static bend."""
    every = round(0.005 / FAST.integration_dt_s)
    times, qcs, _ = sim.run(T0_S, T0_S + span, FAST.integration_dt_s, every)
    return max(
        float(np.max(np.abs(q - sim.quasi_static(t))))
        for t, q in zip(times, qcs, strict=True)
    )


def test_the_fixture_static_bend_is_moving() -> None:
    """Precondition of the two tests below: the start state is not at rest."""
    rate = moving_bend_sim().static_bend_rate(T0_S)
    assert float(np.max(np.abs(rate))) > 1e-2


def test_run_starts_at_the_static_bends_own_rate() -> None:
    """#17197: the chain starts with the bend's rate, not at zero."""
    sim = moving_bend_sim()
    rate = sim.static_bend_rate(T0_S)
    span = T0_S + 4 * FAST.integration_dt_s
    _, _, vcs = sim.run(T0_S, span, FAST.integration_dt_s, 1)
    assert vcs[0] == pytest.approx(rate, abs=1e-9)


def test_the_start_state_leaves_no_lead_in_transient() -> None:
    """#17197: a rest start rings; the bend's own rate keeps the run on it."""
    assert drift_from_static(moving_bend_sim(), TRANSIENT_S) < 6e-3


@pytest.mark.slow
def test_rigid_limit_head_speed_is_omega_r() -> None:
    result = run(scale=4.0)
    # grip to face centre lies along the horizontal shaft (same height)
    expected = OMEGA * -grip_point_in_club(cm.DRIVER)[1]
    assert result.head_speed_mps[-1] == pytest.approx(expected, rel=0.01)
    assert result.rigid_head_speed_mps[-1] == pytest.approx(expected, rel=0.01)
    assert result.peak_tip_deflection_m < 0.4 * run(1.0, "Stiff").peak_tip_deflection_m


@pytest.mark.slow
def test_softer_flex_deflects_more() -> None:
    soft = run(1.0, "Ladies").peak_tip_deflection_m
    stiff = run(1.0, "X-Stiff").peak_tip_deflection_m
    assert soft > stiff > 0.0


@pytest.mark.slow
def test_series_are_aligned_and_finite() -> None:
    r = run(1.0, "Stiff")
    n = len(r.times_s)
    for name in ("tip_deflection_m", "head_velocity_mps", "head_centre_m"):
        arr = getattr(r, name)
        assert arr.shape == (n, 3) and np.all(np.isfinite(arr))
    for name in ("face_delta_deg", "loft_delta_deg", "lie_delta_deg"):
        assert getattr(r, name).shape == (n,)
    assert r.times_s[-1] == pytest.approx(IMPACT_S + FAST.post_impact_s, abs=1e-9)


def test_input_contracts() -> None:
    chain = build_shaft_chain(cm.DRIVER)
    track = arc_track()
    with pytest.raises(ValueError, match="horizontal"):
        simulate_grip_driven_shaft(track, chain, HEAD, 0.0, FAST, (0.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="cover"):
        simulate_grip_driven_shaft(track, chain, HEAD, -0.55, FAST)
    with pytest.raises(ValueError, match="finite"):
        simulate_grip_driven_shaft(track, chain, HEAD, float("nan"), FAST)
    with pytest.raises(ValueError):
        ClubPoseTrack(track.times_s[::-1], track.grip_m, track.rotation)
    with pytest.raises(ValueError):
        HeadGeometry(np.zeros(3), np.zeros(3))


# --- numerical state of a run -----------------------------------------------


def test_run_reports_a_converged_start() -> None:
    result = run(1.0)
    assert result.static_bend_residual_rad is not None
    assert 0.0 <= result.static_bend_residual_rad < 1e-12


@pytest.mark.parametrize("residual", [True, "1e-9", 1 + 1j, np.nan, np.inf, -1e-9])
def test_run_record_refuses_an_invalid_residual(residual: Any) -> None:
    with pytest.raises((TypeError, ValueError), match="static_bend_residual_rad"):
        dataclasses.replace(run(1.0), static_bend_residual_rad=residual)


def arc_sim(links: int) -> g._ChainSim:
    """Sim of :func:`run` for the Stiff driver with ``links`` links."""
    t0 = IMPACT_S - FAST.lead_in_s - FAST.history_before_start_s
    motion = GripMotion(
        arc_track(), grip_point_in_club(cm.DRIVER), t0, -SAMPLE_DT, FAST
    )
    chain = build_shaft_chain(cm.DRIVER, links)
    return g._ChainSim(g.chain_model(chain, FAST.integration_dt_s), motion)


def test_start_residual_is_the_load_of_the_returned_bends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With two iterations another solver finds the bends; its load is reported.

    The last step of the two iterations is above 1e-6 rad and describes no bend
    that the run uses.
    """
    exact = moving_bend_sim().quasi_static(T0_S)
    monkeypatch.setattr(g, "_QUASI_STATIC_ITERATIONS", 2)
    sim = moving_bend_sim()
    sim.run(T0_S, T0_S, 1e-4, 1)
    loads = []
    for t in (T0_S - g._STATIC_RATE_STEP_S, T0_S, T0_S + g._STATIC_RATE_STEP_S):
        bend = sim.quasi_static(t)
        acceleration = sim.accel(t, bend, np.zeros(sim.nc))
        loads.append(np.abs(sim.M[6:, 6:] @ acceleration / sim.stiff).max())
    assert max(loads) < 1e-12
    assert sim.start_bend_residual_rad == pytest.approx(max(loads), abs=1e-13)
    assert sim.quasi_static(T0_S) == pytest.approx(exact, abs=1e-11)


def test_folded_over_bend_is_no_equilibrium(monkeypatch: pytest.MonkeyPatch) -> None:
    """A joint that balances beyond a right angle is refused although balanced."""
    sim = moving_bend_sim()
    sim.M[:] = np.eye(sim.m.nv)
    folded = 0.75 * math.pi

    def balances_folded(t: float, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        return sim.stiff * (folded - q)

    monkeypatch.setattr(sim, "accel", balances_folded)
    with pytest.raises(FloatingPointError, match="did not converge"):
        sim.quasi_static(T0_S)
    folded = 0.25 * math.pi
    assert sim.quasi_static(T0_S) == pytest.approx(folded)


@pytest.mark.parametrize("offset", [-1, 0, 1])
def test_start_residual_covers_the_bends_of_the_rate(
    offset: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A load left at any one of the three bends shows, not only at the first.

    The tolerance is raised so that the small load is accepted and reported; at
    the real tolerance it stops the run (#17343, see the tests above).
    """
    sim = moving_bend_sim()
    late = T0_S + offset * g._STATIC_RATE_STEP_S
    sim.M[:] = np.eye(sim.m.nv)

    def slightly_unbalanced(t: float, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        return 1e-7 * sim.stiff if t == late else np.zeros_like(q)

    monkeypatch.setattr(sim, "accel", slightly_unbalanced)
    monkeypatch.setattr(g, "_QUASI_STATIC_TOL", 1e-6)
    sim.run(T0_S, T0_S, 1e-4, 1)
    assert sim.start_bend_residual_rad == pytest.approx(1e-7)


def test_fastest_rate_of_one_link_is_its_natural_frequency() -> None:
    """For a lightly damped joint the eigenvalue magnitude is sqrt(k / m)."""
    sim = arc_sim(1)
    bend = np.zeros(sim.nc)
    rate = sim.fastest_rate(-0.06, bend)
    eigenvalues = np.linalg.eigvals(np.linalg.solve(sim.M[6:, 6:], np.diag(sim.stiff)))
    assert rate == pytest.approx(float(np.sqrt(eigenvalues.real.max())), rel=1e-6)


def test_step_stability_number_is_the_step_times_the_fastest_rate() -> None:
    result = run(1.0)
    sim = arc_sim(4)
    rate = sim.fastest_rate(-0.06, result.chain_q[0])
    assert result.step_stability_number == pytest.approx(2e-4 * rate)
