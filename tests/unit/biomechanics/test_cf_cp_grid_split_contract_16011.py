"""Tests for the #16028 review finding 5: grid-valid CP expectations and a
realized-vs-requested held-out check.

At head 3b3ccd56677a921053a05fca6f1e969bd2358b5f the CP fixture accepted any
``n_samples >= 5`` while its analytic-versus-finite-difference agreement is
grid-dependent (measured 2026-11-29 on 8d27369db8d47c2a4fda4de7be6ae280a8bdd753
with the defaults tau=0.04 s, duration=0.20 s: max relative kappa error
0.0032 @ dt=tau/20, 0.0050 @ dt=tau/16, 0.0128 @ dt=tau/10, 0.0757 @ dt=tau/4),
so sparse capture grids silently broke the registered rtol=5e-3. Separately
``split_cohort_by_golfer`` stored the *requested* ``held_out_fraction`` with no
realized-vs-requested check (2 golfers @ 0.30 realizes 0.50).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config.parity_tolerances_loader import registered_maximum
from src.shared.python.biomechanics.cf_cp_cohort import (
    CP_ANGLE_ATOL_RAD,
    CP_KAPPA_RTOL,
    CP_MIN_SAMPLES_PER_TAU,
    HUB_SPEED_FLOOR_MPS,
    KAPPA_FLOOR_PER_M,
    RADIUS_RECIP_RTOL,
    AnatomicalHubLandmark,
    BlindedCoachTag,
    CohortSplit,
    GolferCovariates,
    SwingTrialRecord,
    build_analytic_circular_cf_fixture,
    build_analytic_tight_cp_fixture,
    compute_release_observables,
    radius_is_capped,
    split_cohort_by_golfer,
)

pytestmark = pytest.mark.unit
_CP_TAU_S = 0.04
_CP_DURATION_S = 0.20


def _trial(tid: str, gid: str) -> SwingTrialRecord:
    """Minimal valid record so cohort tests need only the golfer identity."""
    fx = build_analytic_circular_cf_fixture(n_samples=31)
    tag = BlindedCoachTag.seal(tid, "CF", salt="lane-fixture-salt-16011")
    cov = GolferCovariates(4.2, 46.0, 1.80, "scratch", "driver")
    lm = AnatomicalHubLandmark.LEFT_WRIST_JOINT_CENTER
    right = fx.hub_pos_m + np.array([0.0, 0.04, 0.0])
    return SwingTrialRecord(
        tid,
        gid,
        lm,
        cov,
        tag,
        fx.times_s,
        fx.hub_pos_m,
        fx.head_pos_m,
        fx.hub_pos_m,
        right,
    )


def _trials(n_golfers: int) -> list[SwingTrialRecord]:
    """Build one trial per golfer for g0..g(n-1)."""
    return [_trial(f"t_{g}", f"g_{g}") for g in range(n_golfers)]


def test_cp_fixture_floor_is_registered_and_matches_the_measured_grid() -> None:
    """The floor is 20 samples per tau: dt <= tau/20 on the default fixture."""
    assert CP_MIN_SAMPLES_PER_TAU == 20
    assert CP_KAPPA_RTOL == 5e-3
    n_floor = round(_CP_DURATION_S / (_CP_TAU_S / CP_MIN_SAMPLES_PER_TAU)) + 1
    assert n_floor == 101  # dt = 2.00 ms = tau/20


def test_wp1_budgets_are_recorded_in_the_parity_tolerances_registry() -> None:
    """Every budget the module calls "registered" must exist in the record.

    The module docstrings and the change fragment call ``HUB_SPEED_FLOOR_MPS``
    "Preregistered" and ``CP_KAPPA_RTOL`` "Registered", yet at head dc02cac59f
    ``parity_tolerances.yaml`` had no CF/CP regime: the "registered" word was a
    comment, ``validate_parity_capability_matrix.py`` only detects loosening of
    *recorded* budgets, and the pins above compared literals to literals, so
    widening ``CP_KAPPA_RTOL`` to 5e-1 kept every gate on main green. Each bound
    is now read from the record in the abuse direction the registry documents
    (a floor recorded as an upper bound, per the ``torque_floor_nm`` precedent).
    """
    assert registered_maximum("cf_cp_cohort", "hub_speed_floor_mps") == pytest.approx(
        HUB_SPEED_FLOOR_MPS
    )
    assert registered_maximum(
        "cf_cp_cohort", "hub_curvature_floor_per_m"
    ) == pytest.approx(KAPPA_FLOOR_PER_M)
    assert registered_maximum(
        "cf_cp_cohort", "cp_kappa_relative_error"
    ) == pytest.approx(CP_KAPPA_RTOL)
    assert registered_maximum(
        "cf_cp_cohort", "cp_hub_angle_error_rad"
    ) == pytest.approx(CP_ANGLE_ATOL_RAD)
    # "20 samples per tau" in the registry's max-only arithmetic is dt/tau <= 1/20.
    assert registered_maximum("cf_cp_cohort", "cp_grid_dt_over_tau") == pytest.approx(
        1.0 / CP_MIN_SAMPLES_PER_TAU
    )
    assert registered_maximum(
        "cf_cp_cohort", "radius_reciprocal_rtol"
    ) == pytest.approx(RADIUS_RECIP_RTOL)


def test_epsilon_cannot_be_widened_past_the_recorded_speed_floor() -> None:
    """A call-site epsilon above the record is refused, not honoured.

    Reproduced at head dc02cac59f: ``epsilon`` was validated only as
    ``finite and >= 1e-15`` with no ceiling, so
    ``compute_release_observables(..., epsilon=1e3)`` returned a fully valid,
    JSON-safe bundle in which every kappa, psi and hub-rate sample was zero and
    every radius was the ceiling -- a vacuous measurement presented as computed,
    1e11 times the "recorded budget" the constant's own docstring names. This is
    the call-site widening #15794 exists to refuse.
    """
    fx = build_analytic_tight_cp_fixture()
    with pytest.raises(ValueError, match="hub_speed_floor_mps"):
        compute_release_observables(
            fx.times_s, fx.hub_pos_m, fx.head_pos_m, epsilon=1e-3
        )
    with pytest.raises(ValueError, match="hub_curvature_floor_per_m"):
        radius_is_capped(np.array([0.5]), floor_per_m=1e-3)
    # Tighter-than-record values stay legal, and the recorded default is exact.
    obs = compute_release_observables(
        fx.times_s, fx.hub_pos_m, fx.head_pos_m, epsilon=1e-9
    )
    assert obs.kappa_h_inv_m.shape == fx.times_s.shape


def test_cp_fixture_refuses_grids_too_sparse_for_its_registered_rtol() -> None:
    """dt above tau/20 makes the FD pipeline miss the analytic expectation."""
    for n_samples in (51, 81, 100):
        with pytest.raises(ValueError, match="samples per tau"):
            build_analytic_tight_cp_fixture(n_samples=n_samples)


def test_cp_fixture_at_the_floor_still_matches_the_closed_form() -> None:
    """The coarsest admitted grid still honors CP_KAPPA_RTOL on all four channels."""
    fx = build_analytic_tight_cp_fixture(n_samples=101)
    obs = compute_release_observables(fx.times_s, fx.hub_pos_m, fx.head_pos_m)
    sl = slice(3, -3)
    for name in (
        "kappa_h_inv_m",
        "shaft_rotation_rate_rad_s",
        "hub_rotation_rate_rad_s",
    ):
        np.testing.assert_allclose(
            getattr(obs, name)[sl], getattr(fx.expected, name)[sl], rtol=CP_KAPPA_RTOL
        )
    # psi_hub_rad is an angle whose CP values reach down to 1.8e-3 rad, where a
    # pure relative bound is dominated by the small-angle denominator of the
    # arccos argument rather than by lost accuracy. Measured 2026-11-30 at the
    # n=101 floor: max relative psi error 8.16e-3 (1.63x CP_KAPPA_RTOL) against
    # a worst absolute error of only 3.43e-4 rad, so an angle-appropriate atol
    # validates the channel without widening the kappa budget. Asserting rtol
    # alone here fails, and asserting nothing at all is how this channel
    # escaped the fixture's accuracy condition.
    np.testing.assert_allclose(
        obs.psi_hub_rad[sl],
        fx.expected.psi_hub_rad[sl],
        rtol=CP_KAPPA_RTOL,
        atol=CP_ANGLE_ATOL_RAD,
    )


def test_cp_psi_channel_is_actually_asserted_against_the_closed_form() -> None:
    """The psi bound is load-bearing: a 10x-atol angle bias must fail it."""
    fx = build_analytic_tight_cp_fixture(n_samples=101)
    obs = compute_release_observables(fx.times_s, fx.hub_pos_m, fx.head_pos_m)
    sl = slice(3, -3)
    biased = obs.psi_hub_rad[sl] + 10.0 * CP_ANGLE_ATOL_RAD
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(
            biased,
            fx.expected.psi_hub_rad[sl],
            rtol=CP_KAPPA_RTOL,
            atol=CP_ANGLE_ATOL_RAD,
        )


def test_default_cp_fixture_is_unaffected_by_the_floor() -> None:
    """The 201-sample default grid is far above tau/20 and keeps working."""
    fx = build_analytic_tight_cp_fixture()
    dt = fx.times_s[1] - fx.times_s[0]
    assert dt <= _CP_TAU_S / CP_MIN_SAMPLES_PER_TAU


def test_split_records_the_realized_held_out_fraction() -> None:
    """Quantization is honest: the split states the fraction it achieved."""
    split = split_cohort_by_golfer(_trials(2), held_out_fraction=0.30, seed=7)
    assert split.held_out_fraction == 0.30
    assert split.realized_held_out_fraction == pytest.approx(0.5)
    six = split_cohort_by_golfer(_trials(6), held_out_fraction=1 / 3, seed=42)
    assert six.realized_held_out_fraction == pytest.approx(1 / 3)


def test_split_fails_closed_when_the_requested_fraction_is_not_realizable() -> None:
    """A clamp beyond half a golfer quantum is a caller error, not a silent 0.5."""
    with pytest.raises(ValueError, match="not realizable"):
        split_cohort_by_golfer(_trials(3), held_out_fraction=0.90, seed=7)
    with pytest.raises(ValueError, match="not realizable"):
        split_cohort_by_golfer(_trials(4), held_out_fraction=0.05, seed=7)


def test_directly_built_split_computes_realized_fraction_from_members() -> None:
    """The realized fraction is derived from the records, never asserted."""
    a, b, c = _trials(3)
    split = CohortSplit(discovery=(a, b), held_out=(c,), seed=1, held_out_fraction=0.4)
    assert split.realized_held_out_fraction == pytest.approx(1 / 3)
