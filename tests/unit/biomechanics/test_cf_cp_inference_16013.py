"""Tests for #16013 WP-3: Preregistered H0 vs. H1 inference and held-out ELPD."""

from __future__ import annotations

import numpy as np
import pytest

from src.shared.python.biomechanics import cf_cp_inference as cfi

pytestmark = pytest.mark.unit


def _bimodal(seed: int, n_each: int = 80, sep: float = 3.0) -> np.ndarray:
    """Generate a deterministic symmetric two-mode Gaussian mixture sample."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(-sep, 0.4, n_each), rng.normal(sep, 0.4, n_each)])


def test_residualize_covariates_recovers_slope_and_fail_closed() -> None:
    """OLS residualization removes covariates and rejects bad shapes or NaNs."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=(80, 2))
    y = 2.0 + 3.0 * x[:, 0] - 1.5 * x[:, 1] + rng.normal(scale=0.05, size=80)
    resid, r2, beta = cfi.residualize_covariates(y, x)
    assert resid.shape == (80,) and r2 > 0.99
    assert np.allclose(beta, [2.0, 3.0, -1.5], atol=0.05)
    assert np.allclose(x.T @ resid, 0.0, atol=1e-10)
    with pytest.raises(ValueError):
        cfi.residualize_covariates(y[:10], x)
    bad = y.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError):
        cfi.residualize_covariates(bad, x)


def test_gmm_bic_screen_distinguishes_unimodal_and_bimodal() -> None:
    """GMM BIC favors H0 on unimodal residuals and H1 on bimodal residuals."""
    uni = np.random.default_rng(11).normal(0.0, 1.0, size=160)
    ru = cfi.screen_h0_vs_h1_gmm_bic(uni, seed=42)
    assert isinstance(ru, cfi.GmmBicScreenResult) and not ru.bic_favors_h1
    assert ru.delta_bic <= 0.0

    bi = _bimodal(seed=13, n_each=80, sep=3.0)
    rb = cfi.screen_h0_vs_h1_gmm_bic(bi, seed=42)
    assert rb == cfi.screen_h0_vs_h1_gmm_bic(bi, seed=42)
    assert rb.bic_favors_h1 and rb.delta_bic > 20.0
    assert sum(rb.component_weights) == pytest.approx(1.0)
    assert rb.component_means[0] == pytest.approx(-3.0, abs=0.25)
    assert rb.component_means[1] == pytest.approx(3.0, abs=0.25)
    assert all(s > 0.0 for s in rb.component_stds)


def test_hartigan_dip_screen_unimodal_vs_bimodal() -> None:
    """Hartigan Dip rejects unimodality on bimodal data and retains normal H0."""
    uni = np.random.default_rng(19).normal(0.0, 1.0, size=180)
    du = cfi.hartigan_dip_screen(uni, n_permutations=120, seed=42)
    assert isinstance(du, cfi.HartiganDipResult) and du.dip_statistic < 0.05
    assert du.p_value > 0.05 and not du.rejects_unimodal

    bi = _bimodal(seed=23, n_each=90, sep=3.0)
    db = cfi.hartigan_dip_screen(bi, n_permutations=120, seed=42)
    assert db.dip_statistic > 0.10 and db.p_value < 0.05 and db.rejects_unimodal
    assert db == cfi.hartigan_dip_screen(bi, n_permutations=120, seed=42)
    with pytest.raises(ValueError):
        cfi.hartigan_dip_screen(np.array([1.0, 2.0, np.inf, 4.0]))


def test_estimate_golfer_cluster_power_deff_and_monotonicity() -> None:
    """Cluster power computes DEFF, N_eff, 80% delta_min, and monotonic bounds."""
    est = cfi.estimate_golfer_cluster_power(20, 10, 0.25, 0.5, alpha=0.05)
    assert isinstance(est, cfi.ClusterPowerEstimate)
    assert est.design_effect == pytest.approx(3.25)
    assert est.n_effective == pytest.approx(200.0 / 3.25) and 0.05 < est.power < 1.0
    at_min = cfi.estimate_golfer_cluster_power(20, 10, 0.25, est.delta_min, alpha=0.05)
    assert at_min.power == pytest.approx(0.80, abs=1e-3)

    hi = cfi.estimate_golfer_cluster_power(20, 10, 0.70, 0.5, alpha=0.05)
    assert hi.n_effective < est.n_effective and hi.power < est.power
    assert hi.delta_min > est.delta_min
    more = cfi.estimate_golfer_cluster_power(40, 10, 0.25, 0.5, alpha=0.05)
    assert more.power > est.power and more.delta_min < est.delta_min
    with pytest.raises(ValueError):
        cfi.estimate_golfer_cluster_power(20, 10, 1.2, 0.5)


def test_evaluate_heldout_elpd_replication_and_non_replication() -> None:
    """Held-out ELPD replicates H1 on bimodal data and rejects unimodal."""
    disc = _bimodal(seed=31, n_each=90, sep=3.0)
    held = _bimodal(seed=37, n_each=50, sep=3.0)
    gids = [f"g_{i // 10}" for i in range(len(held))]
    rep = cfi.evaluate_heldout_elpd(disc, held, gids, seed=42, n_boot=150)
    assert isinstance(rep, cfi.HeldOutElpdResult) and rep.delta_elpd > 0.0
    assert rep.cluster_se > 0.0 and rep.n_golfers == 10 and rep.replicates_h1

    uni = np.random.default_rng(41).normal(0.0, 2.5, size=100)
    assert not cfi.evaluate_heldout_elpd(
        disc, uni, gids, seed=42, n_boot=150
    ).replicates_h1
    with pytest.raises(ValueError):
        cfi.evaluate_heldout_elpd(disc, held, gids[:-1])


def test_post_lock_concordance_requires_lock_and_computes_kappa() -> None:
    """Post-lock concordance fails closed when unlocked and computes kappa."""
    probs = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.9, 0.3, 0.2])
    labels = [1, 1, 0, 0, 0, 1, 1, 0]
    with pytest.raises(ValueError, match="locked"):
        cfi.compute_post_lock_concordance(probs, labels, analysis_locked=False)

    res = cfi.compute_post_lock_concordance(probs, labels, analysis_locked=True)
    assert isinstance(res, cfi.CoachConcordanceResult)
    assert (res.tp, res.fp, res.fn, res.tn) == (3, 1, 1, 3)
    assert res.agreement_rate == pytest.approx(0.75)
    assert res.cohens_kappa == pytest.approx(0.50)
    perf = cfi.compute_post_lock_concordance(
        np.array([0.9, 0.1, 0.8, 0.2]), [1, 0, 1, 0], analysis_locked=True
    )
    assert perf.agreement_rate == pytest.approx(
        1.0
    ) and perf.cohens_kappa == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cfi.compute_post_lock_concordance(
            np.array([1.2, 0.1]), [1, 0], analysis_locked=True
        )
