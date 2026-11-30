"""Unit tests for CF/CP WP-1 cohort design and coordinate-invariant observables."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.shared.python.biomechanics.cf_cp_cohort import (
    CP_ANGLE_ATOL_RAD,
    CP_KAPPA_RTOL,
    AnatomicalHubLandmark,
    BlindedCoachTag,
    CohortLock,
    CohortSplit,
    GolferCovariates,
    ReleaseObservables,
    SwingTrialRecord,
    build_analytic_circular_cf_fixture,
    build_analytic_tight_cp_fixture,
    compute_release_observables,
    split_cohort_by_golfer,
)

pytestmark = pytest.mark.unit
_FIELDS = (
    "kappa_h_inv_m",
    "psi_hub_rad",
    "shaft_rotation_rate_rad_s",
    "hub_rotation_rate_rad_s",
    "radius_of_curvature_m",
)


def _rot(axis: np.ndarray, angle: float) -> np.ndarray:
    """Build a 3D SO(3) rotation matrix using Rodrigues' formula."""
    k = axis / np.linalg.norm(axis)
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * kx + (1.0 - math.cos(angle)) * (kx @ kx)


def _trial(tid: str, gid: str, offset: float) -> SwingTrialRecord:
    """Create a valid synthetic SwingTrialRecord for cohort splitting tests."""
    fx = build_analytic_circular_cf_fixture(n_samples=31)
    cov = GolferCovariates(4.2 + offset, 46.0 + offset, 1.80, "scratch", "driver")
    tag = BlindedCoachTag.seal(
        tid, "CF" if int(offset) % 2 == 0 else "CP", salt="lane-fixture-salt-16011"
    )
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


def test_landmarks_covariates_and_blinded_tags_fail_closed() -> None:
    """Validate landmarks, covariates, and fail-closed blinded coach tags."""
    for lm in AnatomicalHubLandmark:
        assert AnatomicalHubLandmark.validate(lm.value) is lm and lm.description.strip()
    with pytest.raises(ValueError, match="Unknown anatomical hub landmark"):
        AnatomicalHubLandmark.validate("elbow_center")
    with pytest.raises(ValueError, match="clubhead_speed_mps"):
        GolferCovariates(5.0, -1.0, 1.8, "amateur")
    with pytest.raises(ValueError, match="handicap_index"):
        GolferCovariates(99.0, 40.0, 1.8, "amateur")

    tag = BlindedCoachTag.seal("trial_001", "CF", salt="panel-16010-secret-salt")
    assert "CF" not in repr(tag)
    assert not hasattr(tag, "label")
    lock = CohortLock.from_tags([tag], salt="panel-16010-secret-salt")
    revealed = tag.unblind(salt="panel-16010-secret-salt", lock=lock)
    assert revealed.label == "CF"


def test_split_cohort_by_golfer_enforces_zero_overlap_and_determinism() -> None:
    """Verify golfer-level split prevents leakage and is deterministic by seed."""
    trials = [
        _trial(f"t_{g}_{r}", f"g_{g}", float(g)) for g in range(6) for r in range(3)
    ]
    sa = split_cohort_by_golfer(trials, held_out_fraction=0.33, seed=42)
    sb = split_cohort_by_golfer(trials, held_out_fraction=0.33, seed=42)
    dg, hg = {r.golfer_id for r in sa.discovery}, {r.golfer_id for r in sa.held_out}
    assert dg.isdisjoint(hg) and len(dg) + len(hg) == 6
    assert [r.trial_id for r in sa.discovery] == [r.trial_id for r in sb.discovery]
    assert [r.trial_id for r in sa.held_out] == [r.trial_id for r in sb.held_out]
    with pytest.raises(ValueError, match="Golfer overlap"):
        CohortSplit((trials[0],), (trials[1],), seed=42, held_out_fraction=0.5)
    with pytest.raises(ValueError, match="at least two"):
        split_cohort_by_golfer(trials[:3], held_out_fraction=0.3, seed=42)


def test_release_observables_are_se3_invariant() -> None:
    """Verify observables are invariant under SE(3) rotation and translation."""
    fx = build_analytic_tight_cp_fixture()
    base = compute_release_observables(fx.times_s, fx.hub_pos_m, fx.head_pos_m)
    assert isinstance(base, ReleaseObservables)
    rot, tr = _rot(np.array([1.0, -2.0, 0.5]), 1.23), np.array([12.5, -4.3, 8.1])
    hub_tf, head_tf = fx.hub_pos_m @ rot.T + tr, fx.head_pos_m @ rot.T + tr
    moved = compute_release_observables(fx.times_s, hub_tf, head_tf)
    for name in _FIELDS:
        np.testing.assert_allclose(
            getattr(moved, name), getattr(base, name), rtol=1e-9, atol=1e-9
        )
    assert np.array_equal(moved.radius_is_capped, base.radius_is_capped)


def test_analytic_cf_and_cp_fixtures_match_closed_form_expectations() -> None:
    """Verify CF circular and CP pull-turn fixtures match analytic observables."""
    cf = build_analytic_circular_cf_fixture(radius_m=0.5, omega_rad_s=10.0)
    cf_obs = compute_release_observables(cf.times_s, cf.hub_pos_m, cf.head_pos_m)
    sl = slice(3, -3)
    for name in _FIELDS[:-1]:
        np.testing.assert_allclose(
            getattr(cf_obs, name)[sl],
            getattr(cf.expected, name)[sl],
            rtol=5e-4,
            atol=5e-4,
        )
    cp = build_analytic_tight_cp_fixture()
    cp_obs = compute_release_observables(cp.times_s, cp.hub_pos_m, cp.head_pos_m)
    assert float(np.max(cp_obs.kappa_h_inv_m)) > 5.0 * float(
        np.mean(cf_obs.kappa_h_inv_m)
    )
    for name in (
        "kappa_h_inv_m",
        "shaft_rotation_rate_rad_s",
        "hub_rotation_rate_rad_s",
    ):
        np.testing.assert_allclose(
            getattr(cp_obs, name)[sl],
            getattr(cp.expected, name)[sl],
            rtol=CP_KAPPA_RTOL,
        )
    # psi_hub_rad needs the angle-appropriate absolute bound as well; see the
    # measurement recorded in test_cf_cp_grid_split_contract_16011.
    np.testing.assert_allclose(
        cp_obs.psi_hub_rad[sl],
        cp.expected.psi_hub_rad[sl],
        rtol=CP_KAPPA_RTOL,
        atol=CP_ANGLE_ATOL_RAD,
    )


def test_release_observables_fail_closed_on_bad_inputs() -> None:
    """Verify invalid times, shapes, or degenerate shaft lengths fail closed."""
    t, pts = np.array([0.0, 0.1, 0.2, 0.3]), np.zeros((4, 3))
    with pytest.raises(ValueError, match="Degenerate shaft"):
        compute_release_observables(t, pts, pts)
    with pytest.raises(ValueError, match="strictly increasing"):
        compute_release_observables(np.array([0.0, 0.1, 0.1, 0.2]), pts, pts + 1.0)
