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
    disc_gids = [f"d_{i // 10}" for i in range(len(disc))]
    gids = [f"g_{i // 10}" for i in range(len(held))]
    rep = cfi.evaluate_heldout_elpd(disc, disc_gids, held, gids, seed=42)
    assert isinstance(rep, cfi.HeldOutElpdResult) and rep.delta_elpd > 0.0
    assert rep.cluster_se > 0.0 and rep.n_golfers == 10 and rep.replicates_h1

    uni = np.random.default_rng(41).normal(0.0, 2.5, size=100)
    assert not cfi.evaluate_heldout_elpd(
        disc, disc_gids, uni, gids, seed=42
    ).replicates_h1
    with pytest.raises(ValueError):
        cfi.evaluate_heldout_elpd(disc, disc_gids, held, gids[:-1])


def test_post_lock_concordance_requires_lock_and_computes_kappa() -> None:
    """Post-lock concordance needs a lock record and computes kappa.

    The ``analysis_locked=True`` this test used to pass is gone: #16013 review
    item 5 called the bare bool "a self-asserted flag with no lock record behind
    it", so a lock that names the plan is what authorizes the metric now.
    """
    probs = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.9, 0.3, 0.2])
    labels = [1, 1, 0, 0, 0, 1, 1, 0]
    lock = cfi.Wp3AnalysisLock("issue-16010-lock", "2026-11-29T00:00:00Z")
    with pytest.raises(ValueError, match="lock_ref"):
        cfi.Wp3AnalysisLock("", "2026-11-29T00:00:00Z")

    res = cfi.compute_post_lock_concordance(probs, labels, lock=lock)
    assert isinstance(res, cfi.CoachConcordanceResult)
    assert (res.tp, res.fp, res.fn, res.tn) == (3, 1, 1, 3)
    assert res.agreement_rate == pytest.approx(0.75)
    assert res.cohens_kappa == pytest.approx(0.50)
    perf = cfi.compute_post_lock_concordance(
        np.array([0.9, 0.1, 0.8, 0.2]), [1, 0, 1, 0], lock=lock
    )
    assert perf.agreement_rate == pytest.approx(
        1.0
    ) and perf.cohens_kappa == pytest.approx(1.0)
    with pytest.raises(ValueError):
        cfi.compute_post_lock_concordance(np.array([1.2, 0.1]), [1, 0], lock=lock)


def test_heldout_cohorts_must_be_disjoint() -> None:
    """A replication cannot be manufactured by reusing the discovery golfers."""
    disc = _bimodal(seed=31, n_each=90, sep=3.0)
    held = _bimodal(seed=37, n_each=50, sep=3.0)
    disc_gids = [f"d_{i // 10}" for i in range(len(disc))]
    same = [f"d_{i // 10}" for i in range(len(held))]
    with pytest.raises(ValueError, match="disjoint"):
        cfi.evaluate_heldout_elpd(disc, disc_gids, disc[: len(held)], same)


def test_heldout_verdict_records_its_simulation_budget() -> None:
    """n_boot decides marginal verdicts, so it is pinned and travels with it."""
    disc = _bimodal(seed=31, n_each=90, sep=3.0)
    held = _bimodal(seed=37, n_each=50, sep=3.0)
    disc_gids = [f"d_{i // 10}" for i in range(len(disc))]
    gids = [f"g_{i // 10}" for i in range(len(held))]
    rep = cfi.evaluate_heldout_elpd(disc, disc_gids, held, gids, seed=7)
    assert (rep.n_boot, rep.seed, rep.alpha) == (200, 7, pytest.approx(0.05))
    for kw in ({"n_boot": 1}, {"n_boot": 2000}, {"alpha": 0.01}, {"alpha": 0.0}):
        with pytest.raises(ValueError, match="preregistered"):
            cfi.evaluate_heldout_elpd(disc, disc_gids, held, gids, seed=7, **kw)
    with pytest.raises(ValueError, match="residual lengths"):
        cfi.evaluate_heldout_elpd(disc, disc_gids[:5], held, gids)


def test_dip_screen_alpha_is_a_recorded_parameter() -> None:
    """The level is reported on the result and pinned to the preregistered plan."""
    bi = _bimodal(seed=23, n_each=90, sep=3.0)
    default = cfi.hartigan_dip_screen(bi, n_permutations=60, seed=42)
    assert default.alpha == pytest.approx(0.05)
    assert default.rejects_unimodal == (default.p_value < 0.05)

    for bad in (0.50, 1.0, 0.0):
        with pytest.raises(ValueError, match="preregistered"):
            cfi.hartigan_dip_screen(bi, n_permutations=60, seed=42, alpha=bad)


def test_screen_emits_the_standardized_separation_the_power_function_consumes() -> None:
    """effect_size_d is Cohen's d of the fitted modes, not the BIC difference."""
    bi = _bimodal(seed=13, n_each=80, sep=3.0)
    screen = cfi.screen_h0_vs_h1_gmm_bic(bi, seed=42)
    analytic_d = (2.0 * 3.0) / 0.4
    assert screen.effect_size_d == pytest.approx(analytic_d, rel=0.20)
    assert screen.effect_size_d != screen.delta_bic
    est = cfi.estimate_golfer_cluster_power(
        20, 10, 0.25, screen.effect_size_d, alpha=0.05
    )
    assert est.power <= 1.0 and est.alpha == pytest.approx(0.05)


def test_bic_screen_records_the_em_knobs_behind_its_effect_size() -> None:
    """The EM budget moves the fitted separation, so it travels with the number.

    Measured on this fixture: ``max_iter=1`` reports ``effect_size_d`` of 5.58
    against 14.69 at the default 100, a 62 % swing in the value that
    :func:`estimate_screen_cluster_power` turns into a published power
    statement. An unrecorded ``n_boot`` was already called a shoppable level
    above; an unrecorded EM budget is the same defect (#16013 review item 4).
    """
    bi = _bimodal(seed=13, n_each=80, sep=3.0)
    screen = cfi.screen_h0_vs_h1_gmm_bic(bi, seed=42)
    assert (screen.seed, screen.max_iter) == (42, 100)
    truncated = cfi.screen_h0_vs_h1_gmm_bic(bi, seed=9, max_iter=1)
    assert (truncated.seed, truncated.max_iter) == (9, 1)
    # Non-vacuous: the recorded budget is the one that actually moved output.
    assert truncated.effect_size_d != pytest.approx(screen.effect_size_d, rel=0.05)


def test_dip_screen_records_the_seed_behind_its_permutation_draws() -> None:
    """The p-value is Monte Carlo, so its null draws have to be recoverable."""
    bi = _bimodal(seed=23, n_each=90, sep=3.0)
    screen = cfi.hartigan_dip_screen(bi, n_permutations=60, seed=5)
    assert (screen.n_permutations, screen.seed) == (60, 5)


def test_constant_predictor_reports_kappa_as_undefined() -> None:
    """Zero information cannot score perfect concordance."""
    res = cfi.compute_post_lock_concordance(
        np.array([0.9, 0.9, 0.9, 0.9]),
        [1, 1, 1, 1],
        lock=cfi.Wp3AnalysisLock("issue-16010-lock", "2026-11-29T00:00:00Z"),
    )
    assert res.agreement_rate == pytest.approx(1.0)
    assert res.cohens_kappa is None
    assert (res.tp, res.fp, res.fn, res.tn) == (4, 0, 0, 0)
