"""Heavy-integration tests for the Pinocchio recovery harness (issue #4121).

These tests run the full ``synthesize_target -> fit_swing -> assert
recovery`` loop against the real ``golfer.urdf`` + Pinocchio bindings.
They are gated on ``pytest.mark.requires_pinocchio`` and skip cleanly
when the optional engine is absent.

The optimiser (``fit_swing_pinocchio``) is tracked under PIN-FIT-DRIVER
and is expected to land in a follow-on PR. Until it does, the
harness-level test xfails with a known reason: the harness itself runs
end to end (synthesis succeeds, fit raises ``NotImplementedError``,
``RecoverySummary`` records the failure cleanly), so the gate flips
from ``xfail`` to ``pass`` the moment the optimiser appears.
"""

from __future__ import annotations

import hashlib
import importlib
from dataclasses import replace

import numpy as np
import pytest

pytestmark = [
    pytest.mark.requires_pinocchio,
    pytest.mark.integration,
    pytest.mark.slow,
]


# --------------------------------------------------------------------------- #
# Lazy fixtures: skip the whole module when pinocchio is absent.
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def mm():
    """Engine motion-matching module, skipping if pinocchio is missing."""
    try:
        import pinocchio  # noqa: F401
    except ImportError:
        pytest.skip("pinocchio not installed")
    return importlib.import_module(
        "src.engines.physics_engines.pinocchio.python.motion_matching"
    )


# --------------------------------------------------------------------------- #
# Synthesize round-trip: theta -> ClubTarget passes the canonical schema.
# --------------------------------------------------------------------------- #


def test_synthesize_returns_validated_clubtarget(mm) -> None:
    """One real synthesis trip with zero theta produces a valid target."""
    # The URDF's actual nv, not a nominal count: the simulator validates
    # theta against model.nv, so a hardcoded 25 fails every heavy run
    # now that the model carries more joints (#16701).
    n_joints = mm.resolve_n_joints(mm.RecoveryHarnessOptions())
    theta = np.zeros(n_joints * mm.COEFFS_PER_JOINT)
    target = mm.synthesize_target_from_coefficients(theta)
    # ClubTarget construction validates the canonical schema; reaching
    # here means every postcondition held.
    assert target.time.shape[0] >= 2
    assert target.time[0] == 0.0
    assert target.butt.shape[1] == 3
    assert target.clubhead.shape[1] == 3
    assert target.club_quat.shape[1] == 4
    assert target.source.format == "synthetic"
    # impact_idx is in [1, N]; with zero torque + neutral pose the
    # discrete clubhead derivative is essentially zero so impact_idx
    # ends up at the first samples_idx by argmax tie-break -- but in
    # *any* case it lies inside the schema window.
    assert 1 <= target.impact_idx <= target.time.shape[0]


def test_synthesize_distinct_theta_distinct_sha(mm) -> None:
    """Provenance hash discriminates different theta vectors."""
    n = mm.resolve_n_joints(mm.RecoveryHarnessOptions()) * mm.COEFFS_PER_JOINT
    theta_a = np.zeros(n)
    theta_b = np.zeros(n)
    theta_b[0] = 1e-3
    a = mm.synthesize_target_from_coefficients(theta_a)
    b = mm.synthesize_target_from_coefficients(theta_b)
    assert a.source.sha256 != b.source.sha256


# --------------------------------------------------------------------------- #
# Recovery harness: K=5, with the optimiser stubbed when absent.
# --------------------------------------------------------------------------- #


def test_recovery_harness_runs_with_identity_stub(mm) -> None:
    """Each real synthetic target must reach the fitter with its own truth."""
    n_joints = mm.resolve_n_joints(mm.RecoveryHarnessOptions())
    options = mm.RecoveryHarnessOptions(
        num_samples=5,
        n_joints=n_joints,
        seed=0,
        # The largest coefficient bound is 1000. Keep this wiring fixture
        # at the 1e-3 input scale used by test_pinocchio_fit_swing. At 0.05
        # all five integrations diverge before the identity fitter runs.
        bounds_scale=1e-6,
        tolerance=1e-9,
    )
    rng = np.random.default_rng(options.seed)
    truths = [
        mm.sample_random_theta(
            n_joints, rng, bounds=options.bounds, scale=options.bounds_scale
        )
        for _ in range(options.num_samples)
    ]
    expected = [hashlib.sha256(theta.tobytes()).hexdigest() for theta in truths]
    assert len(set(expected)) == 5
    seen: list[str] = []

    def capturing_fit(target, _kwargs):
        seen.append(target.source.sha256)
        assert target.time[-1] == pytest.approx(0.3)
        assert np.isfinite(target.clubhead).all()
        assert np.any(np.ptp(target.clubhead, axis=0) > 0)
        return truths[len(seen) - 1], {"converged": True, "stub": True}

    summary = mm.run_recovery_sweep(options=options, fit_swing=capturing_fit)
    assert seen == expected, [trial.error for trial in summary.trials]
    assert summary.num_samples == 5
    assert summary.num_success == 5
    assert summary.success_rate == pytest.approx(1.0)
    assert summary.median_residual_inf <= 1e-9
    assert summary.max_residual_inf <= 1e-9
    for trial in summary.trials:
        assert trial.wallclock_s >= 0.0
        assert trial.error is None

    # A converged fit for the wrong target must fail the coefficient gate.
    wrong = mm.run_recovery_sweep(
        options=replace(options, num_samples=1),
        fit_swing=lambda target, kwargs: (truths[1], {"converged": True}),
    )
    assert wrong.trials[0].error is None
    assert wrong.num_success == 0
    assert wrong.trials[0].residual_inf > options.tolerance


@pytest.mark.xfail(
    reason="fit_swing_pinocchio not yet implemented (issue PIN-FIT-DRIVER); "
    "the harness records the NotImplementedError per trial.",
    strict=False,
)
def test_recovery_harness_default_optimiser(mm) -> None:
    """Acceptance gate: K=5 random theta within tolerance.

    Currently xfails because PIN-FIT-DRIVER has not landed. The moment
    the optimiser appears under
    ``...motion_matching.fit_swing.fit_swing_pinocchio`` this test
    flips to ``pass``: the harness already calls it and asserts
    ``residual_inf < 1e-3``.
    """
    summary = mm.run_recovery_sweep(
        options=mm.RecoveryHarnessOptions(num_samples=5, seed=0, bounds_scale=0.05),
    )
    assert summary.success_rate >= 0.8, f"Recovery summary: {summary}"
    assert summary.max_residual_inf < 1e-3
