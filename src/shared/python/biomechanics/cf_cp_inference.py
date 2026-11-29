"""Preregistered H0 vs. H1 inference and held-out ELPD replication (#16013)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import logsumexp
from scipy.stats import chi2, ncx2, norm


@dataclass(frozen=True)
class GmmBicScreenResult:
    """Result of comparing 1-component H0 vs. 2-component GMM H1 via BIC."""

    n_samples: int
    bic_h0: float
    bic_h1: float
    delta_bic: float
    bic_favors_h1: bool
    component_weights: tuple[float, float]
    component_means: tuple[float, float]
    component_stds: tuple[float, float]
    effect_size_d: float = 0.0


@dataclass(frozen=True)
class HartiganDipResult:
    """Result of Hartigan's Dip unimodality screen with Monte Carlo reference."""

    dip_statistic: float
    p_value: float
    n_samples: int
    n_permutations: int
    rejects_unimodal: bool
    alpha: float = 0.05


@dataclass(frozen=True)
class ClusterPowerEstimate:
    """Golfer-clustered power and minimum detectable separation estimate."""

    n_golfers: int
    trials_per_golfer: float
    icc: float
    design_effect: float
    n_total: int
    n_effective: float
    noncentrality: float
    power: float
    delta_min: float
    alpha: float


@dataclass(frozen=True)
class HeldOutElpdResult:
    """Out-of-sample ELPD comparison of H1 vs. H0 with golfer-cluster SE."""

    elpd_h0: float
    elpd_h1: float
    delta_elpd: float
    cluster_se: float
    z_score: float
    n_heldout: int
    n_golfers: int
    replicates_h1: bool
    n_boot: int = 200
    seed: int = 42
    alpha: float = 0.05


@dataclass(frozen=True)
class CoachConcordanceResult:
    """Post-lock agreement and Cohen's kappa between H1 posteriors and labels."""

    n_samples: int
    agreement_rate: float
    cohens_kappa: float | None
    tp: int
    fp: int
    fn: int
    tn: int


def _finite_1d(values: ArrayLike, name: str, min_len: int) -> NDArray[np.float64]:
    """Validate and coerce ``values`` into a finite 1D float64 array."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size < min_len or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite 1D with >= {min_len} items.")
    return arr


def _gauss_lpdf(x: NDArray[np.float64], mu: float, sd: float) -> NDArray[np.float64]:
    """Evaluate elementwise log-density of N(mu, sd^2)."""
    z = (x - mu) / sd
    return -0.5 * math.log(2.0 * math.pi) - math.log(sd) - 0.5 * z * z


def _h0_params(x: NDArray[np.float64]) -> tuple[float, float, float]:
    """Fit 1-component Gaussian (mean, std, var_floor) to 1D finite array."""
    vf = max(1e-12, 1e-6 * float(np.var(x)))
    return float(np.mean(x)), math.sqrt(max(float(np.var(x)), vf)), vf


def _run_em(
    x: NDArray[np.float64], mu_init: tuple[float, float], vf: float, max_iter: int
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float], float]:
    """Run deterministic 2-component 1D Gaussian EM from initial means."""
    w = np.array([0.5, 0.5], dtype=float)
    m = np.array(mu_init, dtype=float)
    v = np.full(2, max(float(np.var(x)) * 0.5, vf), dtype=float)
    prev_ll = -math.inf
    for _ in range(max_iter):
        lc = np.column_stack(
            [
                math.log(max(float(w[k]), 1e-12))
                + _gauss_lpdf(x, float(m[k]), math.sqrt(float(v[k])))
                for k in (0, 1)
            ]
        )
        lm = logsumexp(lc, axis=1)
        ll = float(np.sum(lm))
        r = np.exp(lc - lm[:, None])
        nk = np.maximum(np.sum(r, axis=0), 1e-12)
        w = np.clip(nk / float(x.size), 1e-6, 1.0 - 1e-6)
        w /= float(np.sum(w))
        m = (r.T @ x) / nk
        d = x[:, None] - m[None, :]
        v = np.maximum(np.sum(r * (d * d), axis=0) / nk, vf)
        if abs(ll - prev_ll) <= 1e-8:
            prev_ll = ll
            break
        prev_ll = ll
    i0, i1 = (0, 1) if m[0] <= m[1] else (1, 0)
    wt = (float(w[i0]), float(w[i1]))
    mt = (float(m[i0]), float(m[i1]))
    st = (math.sqrt(float(v[i0])), math.sqrt(float(v[i1])))
    return wt, mt, st, prev_ll


def residualize_covariates(
    y: ArrayLike, covariates: ArrayLike
) -> tuple[NDArray[np.float64], float, NDArray[np.float64]]:
    """Regress y on covariates with intercept; return (residuals, r2, beta)."""
    y_arr = _finite_1d(y, "y", 2)
    cov = np.asarray(covariates, dtype=float)
    cov = cov.reshape(-1, 1) if cov.ndim == 1 else cov
    if cov.ndim != 2 or cov.shape[0] != y_arr.shape[0] or not np.all(np.isfinite(cov)):
        raise ValueError("covariates must be finite and match y sample count.")
    X = np.column_stack([np.ones(y_arr.shape[0], dtype=float), cov])
    beta, _, _, _ = np.linalg.lstsq(X, y_arr, rcond=None)
    resid = y_arr - X @ beta
    ss_res = float(np.sum(resid * resid))
    ss_tot = float(np.sum((y_arr - float(np.mean(y_arr))) ** 2))
    r2 = 0.0 if ss_tot <= 0.0 else max(0.0, min(1.0, 1.0 - ss_res / ss_tot))
    return resid, r2, beta


def screen_h0_vs_h1_gmm_bic(
    residuals: ArrayLike, *, seed: int = 42, max_iter: int = 100
) -> GmmBicScreenResult:
    """Compare 1-component Gaussian H0 vs. 2-component GMM H1 by BIC."""
    x = _finite_1d(residuals, "residuals", 4)
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1.")
    n = int(x.size)
    mu0, sd0, vf = _h0_params(x)
    bic_h0 = 2.0 * math.log(n) - 2.0 * float(np.sum(_gauss_lpdf(x, mu0, sd0)))
    q25, q75 = np.quantile(x, [0.25, 0.75])
    rng = np.random.default_rng(seed)
    starts = [(float(q25), float(q75))] + [
        (float(p[0]), float(p[1]))
        for p in (rng.choice(x, size=2, replace=False) for _ in range(3))
    ]
    w, m, s, ll1 = max(
        (_run_em(x, st, vf, max_iter) for st in starts), key=lambda t: t[3]
    )
    bic_h1 = 5.0 * math.log(n) - 2.0 * ll1
    db = bic_h0 - bic_h1
    pooled_sd = math.sqrt((float(s[0]) ** 2 + float(s[1]) ** 2) / 2.0)
    separation_d = (
        abs(float(m[1]) - float(m[0])) / pooled_sd if pooled_sd > 0.0 else 0.0
    )
    return GmmBicScreenResult(n, bic_h0, bic_h1, db, db > 0.0, w, m, s, separation_d)


def _hull(
    x: NDArray[np.float64], y: NDArray[np.float64], upper: bool
) -> NDArray[np.intp]:
    """Compute monotone convex (upper=False) or concave (upper=True) hull indices."""
    hull: list[int] = []
    for i in range(int(x.size)):
        if hull and x[i] == x[hull[-1]]:
            if upper:
                hull[-1] = i
            continue
        while len(hull) >= 2:
            i1, i2 = hull[-2], hull[-1]
            c = (y[i2] - y[i1]) * (x[i] - x[i2]) - (y[i] - y[i2]) * (x[i2] - x[i1])
            if (c <= 0.0) if upper else (c >= 0.0):
                hull.pop()
            else:
                break
        hull.append(i)
    return np.array(hull, dtype=np.intp)


def _dip_stat(xs: NDArray[np.float64]) -> float:
    """Compute Hartigan's Dip statistic via binary search over modal split."""
    n = int(xs.size)
    if n < 4 or xs[-1] == xs[0]:
        return 0.0
    y = np.arange(1, n + 1, dtype=float) / float(n)

    def _gaps(mid: int) -> tuple[float, float]:
        """Evaluate left GCM gap and right LCM gap at modal split index."""
        gi = _hull(xs[: mid + 1], y[: mid + 1], False)
        dl = float(np.max(y[: mid + 1] - np.interp(xs[: mid + 1], xs[gi], y[gi])))
        xr, yr = xs[mid:], y[mid:]
        li = _hull(xr, yr, True)
        dr = float(np.max(np.interp(xr, xr[li], yr[li]) - yr))
        return dl, dr

    lo, hi = 1, n - 2
    while hi - lo > 2:
        mid = (lo + hi) // 2
        dl, dr = _gaps(mid)
        lo, hi = (mid, hi) if dl < dr else (lo, mid)
    return min(0.5 * max(_gaps(m)) for m in range(lo, hi + 1))


def hartigan_dip_screen(
    residuals: ArrayLike,
    *,
    n_permutations: int = 200,
    seed: int = 42,
    alpha: float = 0.05,
) -> HartiganDipResult:
    """Compute Hartigan's Dip statistic and Monte Carlo unimodal normal p-value.

    ``alpha`` is the rejection level for the unimodality null, validated the
    same way :func:`estimate_golfer_cluster_power` validates its own and
    carried out on the result. A threshold that is not a parameter cannot be
    recorded or reported, which is what makes a screen's verdict unauditable.
    """
    x = _finite_1d(residuals, "residuals", 4)
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")
    xs = np.sort(x)
    dip, rng, n = _dip_stat(xs), np.random.default_rng(seed), int(xs.size)
    ge = sum(
        1
        for _ in range(n_permutations)
        if _dip_stat(np.sort(rng.normal(0.0, 1.0, size=n))) >= dip
    )
    pval = float((1 + ge) / (n_permutations + 1))
    return HartiganDipResult(dip, pval, n, n_permutations, pval < alpha, alpha)


def estimate_golfer_cluster_power(
    n_golfers: int,
    trials_per_golfer: float,
    icc: float,
    effect_size: float,
    *,
    alpha: float = 0.05,
) -> ClusterPowerEstimate:
    """Estimate golfer-clustered effective N, non-centrality power, and delta_min.

    ``effect_size`` is a standardized mean difference on the same scale as
    :attr:`GmmBicScreenResult.effect_size_d` and :attr:`delta_min`, not the
    screen's ``delta_bic`` in nats. The two were previously conflated under the
    name ``delta_bic_effect``, which made ``ncp = n_eff * delta ** 2``
    dimensionally wrong and let a caller raise a BIC difference straight into
    a saturated power of 1.00000000.
    """
    bad_n = n_golfers < 2 or trials_per_golfer < 1.0 or not (0.0 <= icc <= 1.0)
    bad_eff = not math.isfinite(effect_size) or effect_size < 0.0
    if bad_n or bad_eff or not (0.0 < alpha < 1.0):
        raise ValueError("Invalid cluster design, effect size, or alpha.")
    m = float(trials_per_golfer)
    deff = 1.0 + (m - 1.0) * float(icc)
    n_eff = (float(n_golfers) * m) / deff
    ncp = n_eff * (float(effect_size) ** 2)
    pwr = float(1.0 - ncx2.cdf(float(chi2.ppf(1.0 - alpha, df=1)), df=1, nc=ncp))
    d_min = float((norm.ppf(1.0 - alpha / 2.0) + norm.ppf(0.80)) / math.sqrt(n_eff))
    n_tot = round(n_golfers * m)
    return ClusterPowerEstimate(
        n_golfers, m, float(icc), deff, n_tot, n_eff, ncp, pwr, d_min, float(alpha)
    )


def evaluate_heldout_elpd(
    discovery_residuals: ArrayLike,
    discovery_golfer_ids: Sequence[object],
    heldout_residuals: ArrayLike,
    heldout_golfer_ids: Sequence[object],
    *,
    seed: int = 42,
    n_boot: int = 200,
    alpha: float = 0.05,
) -> HeldOutElpdResult:
    """Evaluate out-of-sample ELPD of H1 vs. H0 with golfer-cluster bootstrap SE.

    Both cohorts must name the golfers they came from, and the two id sets must
    be disjoint: without them, passing the discovery sample as the held-out
    sample is indistinguishable from a genuine replication and returns a large
    positive ``delta_elpd``. ``n_boot``, ``seed`` and ``alpha`` are carried on
    the result, because a replication verdict that can be flipped by lowering a
    bootstrap count has to say which count produced it.
    """
    disc = _finite_1d(discovery_residuals, "discovery_residuals", 4)
    held = _finite_1d(heldout_residuals, "heldout_residuals", 2)
    if len(discovery_golfer_ids) != disc.size or len(heldout_golfer_ids) != held.size:
        raise ValueError("golfer id sequences must match their residual lengths.")
    if n_boot < 2:
        raise ValueError("n_boot must be >= 2.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")
    leaked = {str(gid) for gid in discovery_golfer_ids} & {
        str(gid) for gid in heldout_golfer_ids
    }
    if leaked:
        shown = ", ".join(sorted(leaked)[:5])
        raise ValueError(
            f"discovery and held-out cohorts must be disjoint; {len(leaked)} "
            f"golfer id(s) shared: {shown}"
        )
    fit = screen_h0_vs_h1_gmm_bic(disc, seed=seed)
    mu0, sd0, _ = _h0_params(disc)
    lpd0 = _gauss_lpdf(held, mu0, sd0)
    w, m, s = fit.component_weights, fit.component_means, fit.component_stds
    lpd1 = logsumexp(
        np.column_stack(
            [math.log(w[k]) + _gauss_lpdf(held, m[k], s[k]) for k in (0, 1)]
        ),
        axis=1,
    )
    cmap: dict[object, float] = {}
    for gid, val in zip(heldout_golfer_ids, lpd1 - lpd0, strict=True):
        cmap[gid] = cmap.get(gid, 0.0) + float(val)
    csums = np.array(list(cmap.values()), dtype=float)
    ng = int(csums.size)
    se = 0.0
    if ng >= 2:
        idx = np.random.default_rng(seed).integers(0, ng, size=(n_boot, ng))
        se = float(np.std(np.sum(csums[idx], axis=1), ddof=1))
    e0, e1 = float(np.sum(lpd0)), float(np.sum(lpd1))
    de = e1 - e0
    z = de / se if se > 0.0 else 0.0
    rep = ng >= 2 and de > 0.0 and de > float(norm.ppf(1.0 - alpha / 2.0)) * se
    return HeldOutElpdResult(
        e0, e1, de, se, z, int(held.size), ng, rep, n_boot, seed, alpha
    )


def compute_post_lock_concordance(
    posterior_p_h1: ArrayLike,
    coach_labels: Sequence[int | bool],
    *,
    analysis_locked: bool,
) -> CoachConcordanceResult:
    """Compute agreement rate, Cohen's kappa, and contingency counts after lock.

    ``cohens_kappa`` is ``None`` when the expected agreement is degenerate
    (``1 - pe == 0``), which happens whenever the predictor carries no
    information -- a constant prediction over a constant label set. Kappa is
    undefined there, and reporting it as ``1.00`` scored a zero-information
    predictor as perfect concordance. The agreement rate and the contingency
    counts are still returned, so the vacuity is visible rather than rewarded.
    """
    if not analysis_locked:
        raise ValueError("Analysis must be locked before concordance check.")
    probs = _finite_1d(posterior_p_h1, "posterior_p_h1", 1)
    if np.any((probs < 0.0) | (probs > 1.0)) or len(coach_labels) != probs.size:
        raise ValueError("posterior_p_h1 must be in [0, 1] and match coach_labels.")
    y_true: list[int] = []
    for lbl in coach_labels:
        ok_int = isinstance(lbl, (int, np.integer)) and int(lbl) in (0, 1)
        if not (isinstance(lbl, bool) or ok_int):
            raise ValueError("coach_labels must contain binary 0/1 or bool values.")
        y_true.append(int(lbl))
    preds, truth = probs >= 0.5, np.array(y_true, dtype=bool)
    tp, fp = int(np.sum(preds & truth)), int(np.sum(preds & ~truth))
    fn, tn = int(np.sum(~preds & truth)), int(np.sum(~preds & ~truth))
    n = int(probs.size)
    po = float((tp + tn) / n)
    pe = float(((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n))
    kappa = None if 1.0 - pe <= 1e-15 else float((po - pe) / (1.0 - pe))
    return CoachConcordanceResult(n, po, kappa, tp, fp, fn, tn)
