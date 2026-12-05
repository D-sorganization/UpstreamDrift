"""The WP-3 budgets live in the recorded contract, and three claims are earned.

Pinned against the #16030 exact-head review's "minimum to reach acceptance",
the parts that survived heads ``edb9da3d4d`` and ``3b6cf12e31``:

* item 1 still wanted "a ``parity_tolerances.yaml`` CF/CP regime entry". The
  digest-pinned registry shipped; the recorded contract did not, because
  #16049 was not merged when those lanes ran. It is now, so the WP-3 decision
  budgets are read from the versioned record instead of being mirrored here.
* item 4 still wanted the dip's reference family stated next to the statistic:
  the dip is only affine-invariant, and the review measured the null p95 at
  0.0219 (normal) against 0.0278 (uniform), so a bare ``dip_statistic`` invites
  comparison against published uniform-calibrated critical values it was not
  produced under.
* item 4 also wanted the power estimate connected to the screen so the ~24-50 %
  sensitivity at a plausible 1.43 sigma separation is visible in the output.
  The screen emits ``effect_size_d`` and the power function consumes
  ``effect_size``, but nothing composed them.
* item 5 still wanted ``analysis_locked`` backed by a lock artifact: the review
  named it "a self-asserted flag with no lock record behind it", the same hole
  as WP-1's ``unblind(lock_verified=...)``.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml

from src.config.parity_tolerances_loader import (
    TOLERANCES_PATH,
    registered_maximum,
)
from src.shared.python.biomechanics import cf_cp_inference as cfi

pytestmark = pytest.mark.unit


def _bimodal(size: int = 160, seed: int = 7) -> np.ndarray:
    """A two-clump sample that the GMM screen separates."""
    rng = np.random.default_rng(seed)
    low = rng.normal(-1.4, 0.35, size // 2)
    high = rng.normal(1.4, 0.35, size - size // 2)
    return np.concatenate([low, high])


def test_wp3_budgets_are_recorded_in_the_parity_contract() -> None:
    """The decision values have a regime in parity_tolerances.yaml."""
    document = yaml.safe_load(TOLERANCES_PATH.read_text(encoding="utf-8"))
    assert cfi.WP3_BUDGET in document["regimes"], f"{cfi.WP3_BUDGET} regime missing"
    bounds = document["regimes"][cfi.WP3_BUDGET]["bounds"]
    for name in ("alpha", "bootstrap_replicates", "power_target"):
        assert name in bounds, f"{cfi.WP3_BUDGET}.{name} unrecorded"
    assert document["regimes"][cfi.WP3_BUDGET]["issues"] == [16013]


def test_registry_reads_the_record_and_not_a_local_copy() -> None:
    """The frozen decisions dict is the record, so the two cannot drift."""
    assert cfi.PREREGISTERED_WP3_DECISIONS["alpha"] == pytest.approx(
        registered_maximum(cfi.WP3_BUDGET, "alpha")
    )
    assert cfi.PREREGISTERED_WP3_DECISIONS["n_boot"] == pytest.approx(
        registered_maximum(cfi.WP3_BUDGET, "bootstrap_replicates")
    )
    assert cfi.PREREGISTERED_WP3_DECISIONS["power_target"] == pytest.approx(
        registered_maximum(cfi.WP3_BUDGET, "power_target")
    )


def test_alpha_record_is_a_ceiling_matching_the_screen_default() -> None:
    """0.05 stays the level; the record only allows tighter, per the loader."""
    assert registered_maximum(cfi.WP3_BUDGET, "alpha") == pytest.approx(0.05)
    screen = cfi.hartigan_dip_screen(_bimodal(), n_permutations=40, seed=1)
    assert screen.alpha == pytest.approx(0.05)


def test_dip_result_names_its_reference_family() -> None:
    """The statistic cannot be read as uniform-calibrated without being told."""
    screen = cfi.hartigan_dip_screen(_bimodal(), n_permutations=40, seed=1)
    assert screen.reference_family == "standard_normal"
    assert "n(0,1)" in screen.reference_note.lower()
    assert "not uniform" in screen.reference_note.lower()


def test_screen_power_composes_the_screen_effect_size() -> None:
    """The screen's own separation drives the power estimate (#16013 item 4)."""
    est = cfi.screen_h0_vs_h1_gmm_bic(_bimodal(), seed=3)
    power = cfi.estimate_screen_cluster_power(est, 120, 2.0, 0.25)
    assert power.plan_digest == cfi.WP3_PLAN_DIGEST
    expected = cfi.estimate_golfer_cluster_power(120, 2.0, 0.25, est.effect_size_d)
    assert power.power == pytest.approx(expected.power)
    # The defect was the unit, not the arithmetic: delta_bic is in nats and the
    # slot wants a standardized mean difference, so ncp must carry the fitted
    # separation squared and not the BIC gap, which saturated power at 1.0.
    assert power.noncentrality == pytest.approx(
        power.n_effective * est.effect_size_d**2
    )
    assert est.delta_bic > est.effect_size_d
    assert power.noncentrality != pytest.approx(power.n_effective * est.delta_bic**2)


def test_concordance_refuses_a_bare_self_asserted_lock() -> None:
    """analysis_locked=True alone is no longer enough to reach the metric."""
    probs = np.array([0.9, 0.1, 0.8, 0.2])
    with pytest.raises((TypeError, ValueError)):
        cfi.compute_post_lock_concordance(  # type: ignore[call-arg]
            probs, [1, 0, 1, 0], analysis_locked=True
        )


def test_concordance_accepts_a_lock_bound_to_this_plan() -> None:
    """A lock record that names this plan authorizes the post-lock metric."""
    lock = cfi.Wp3AnalysisLock(
        lock_ref="issue-16010-analysis-lock", locked_at="2026-11-29T00:00:00Z"
    )
    assert lock.plan_digest == cfi.WP3_PLAN_DIGEST
    res = cfi.compute_post_lock_concordance(
        np.array([0.9, 0.1, 0.8, 0.2]), [1, 0, 1, 0], lock=lock
    )
    assert res.n_samples == 4
    assert res.lock_ref == "issue-16010-analysis-lock"


def test_a_lock_for_another_plan_does_not_authorize_anything() -> None:
    """A stale or foreign digest is refused rather than silently trusted."""
    with pytest.raises(ValueError, match="plan"):
        cfi.Wp3AnalysisLock(
            lock_ref="other",
            locked_at="2026-11-29T00:00:00Z",
            plan_digest="0" * 64,
        )


def test_lock_refuses_an_empty_provenance() -> None:
    """A lock must point at something; a blank ref is the bool in costume."""
    with pytest.raises(ValueError, match="lock_ref"):
        cfi.Wp3AnalysisLock(lock_ref="  ", locked_at="2026-11-29T00:00:00Z")
    with pytest.raises(ValueError, match="locked_at"):
        cfi.Wp3AnalysisLock(lock_ref="issue-16010", locked_at="")
