"""Preregistered H0 vs. H1 inference and held-out ELPD replication (#16013).

The decision budgets live in one frozen record (``PREREGISTERED_WP3_DECISIONS``)
that is published as a sha256 digest (``WP3_PLAN_DIGEST``); the screens refuse a
caller override that deviates from it, following
``optimization/admission.py::PREREGISTERED_TOLERANCES`` and the WP-2 ledger's
``PREREGISTERED_CF_CP_TOLERANCES``. The four ~5 %-level screens run on the same
residuals are registered in ``WP3_SCREEN_FAMILY``, and a combined verdict over
them goes through ``holm_reject_family`` so multiplicity is controlled rather
than bought screen-by-screen.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import logsumexp
from scipy.stats import chi2, ncx2, norm

from src.config.parity_tolerances_loader import registered_maximum
from src.shared.python.biomechanics import cf_cp_holm

#: The recorded budget the WP-3 decision values are read from (#16049). The
#: review's minimum asked for a CF/CP regime in ``parity_tolerances.yaml``; the
#: lanes before this one could not add it because #16049 had not landed, so the
#: values were mirrored here instead. They are now the record's.
WP3_BUDGET: Final[str] = "cf_cp_inference"
#: The single recorded home of the WP-3 decision budgets (#16013 review:
#: "nothing here is preregistered"). A level a caller can shop after seeing
#: its own p-value is not a preregistration, so screens refuse deviation.
PREREGISTERED_WP3_DECISIONS: Final[Mapping[str, float]] = MappingProxyType(
    {
        # Nominal rejection level for every screen in the registered family.
        "alpha": registered_maximum(WP3_BUDGET, "alpha"),
        # Cluster-bootstrap resamples behind the held-out ELPD z-score; the
        # review measured the replication verdict flipping on this knob alone.
        "n_boot": registered_maximum(WP3_BUDGET, "bootstrap_replicates"),
        # Power the delta_min design calculation is solved against.
        "power_target": registered_maximum(WP3_BUDGET, "power_target"),
    }
)
#: The registered family of ~5 %-level screens run on the same residuals.
#: Combining their verdicts requires ``holm_reject_family`` (#16013 review:
#: "no multiplicity control across four ~5 %-level screens").
WP3_SCREEN_FAMILY: Final[tuple[str, ...]] = (
    "gmm_bic",
    "dip",
    "heldout_elpd",
    "concordance",
)
#: The one reference null :func:`hartigan_dip_screen` draws, and the disclosure
#: that must travel with it. The dip is only affine-invariant, so this decides
#: which published critical values a statistic may be read against — measured at
#: null p95 0.0219 (normal) against 0.0278 (uniform). The table holds only what
#: the code can produce: a family nobody draws is not a reportable calibration,
#: and pairing the note with it here is what stops either half being edited
#: alone (#16013 review item 4).
DIP_REFERENCE_FAMILY: Final[str] = "standard_normal"
WP3_DIP_REFERENCE_NOTES: Final[Mapping[str, str]] = MappingProxyType(
    {
        DIP_REFERENCE_FAMILY: (
            "Monte Carlo null drawn from N(0,1), not uniform; not comparable to "
            "published uniform-calibrated Hartigan critical values."
        ),
    }
)
#: sha256 over the canonical JSON of the registry; carried on every result so
#: a verdict provably came from this record and not an edited copy.
WP3_PLAN_DIGEST: Final[str] = hashlib.sha256(
    json.dumps(
        {
            "decisions": {
                name: float(value)
                for name, value in PREREGISTERED_WP3_DECISIONS.items()
            },
            "family": list(WP3_SCREEN_FAMILY),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
).hexdigest()


def _registered(name: str, value: float | None) -> float:
    """Return the preregistered decision value, refusing a deviating override."""
    expected = float(PREREGISTERED_WP3_DECISIONS[name])
    if value is None:
        return expected
    shoppable = (
        isinstance(value, bool)
        or not math.isfinite(float(value))
        or not math.isclose(float(value), expected, rel_tol=0.0, abs_tol=1e-12)
    )
    if shoppable:
        raise ValueError(
            f"{name} must stay at the preregistered value {expected:g}, got {value}"
        )
    return expected


def _require_current_plan(owner: str, plan_digest: str) -> None:
    """Refuse a record restamped against a plan other than the live one.

    ``WP3_PLAN_DIGEST`` travels on every WP-3 result so a published verdict
    provably came from ``PREREGISTERED_WP3_DECISIONS`` and not an edited copy —
    but a default that nobody checks is not a check. Restamping a screen record
    from a retired plan with the current budgets, or a current one with a retired
    digest, read as a live WP-3 statement either way (#16013).
    """
    if plan_digest != WP3_PLAN_DIGEST:
        raise ValueError(
            f"{owner} was recorded against a different WP-3 plan; its digest "
            f"{plan_digest!r} is not the live {WP3_PLAN_DIGEST!r}"
        )


def _missing_registered_screens(names: Iterable[str]) -> tuple[str, ...]:
    """Registered WP-3 screens that a submitted verdict leaves out.

    Holm's step-down bound is ``(m - rank) * p``, so ``m`` is the family size and
    a caller who withholds the screens with the weakest p-values shrinks ``m`` and
    loosens every remaining threshold. Omitting a member is therefore exactly as
    shoppable as inventing one, and the plan was priced against the whole family:
    a partial submission is refused, never silently re-normalised (#16013).
    """
    present = set(names)
    return tuple(name for name in WP3_SCREEN_FAMILY if name not in present)


def _unregistered_screens(names: Iterable[str]) -> tuple[str, ...]:
    """Names a submitted verdict carries that the plan never registered.

    The mirror of :func:`_missing_registered_screens`. ``holm_reject_family``
    refuses such a name on the way in, but the verdict object is what a report
    publishes, so the refusal has to sit there too: a hand-built family otherwise
    claims multiplicity control over a screen no WP-3 residual produced and reports
    it among the rejections, with ``family_size`` no longer meaning the registered
    four (#16013).
    """
    registered = set(WP3_SCREEN_FAMILY)
    return tuple(sorted(set(names) - registered))


def _is_probability(value: float) -> bool:
    """Whether a submitted p-value is a finite probability and not a token.

    The bound :func:`holm_reject_family` puts on a caller's p-values and the bound
    the verdict it returns must put on its adjusted ones are the same statement --
    a proportion of reference draws, capped at 1.0 by the step-down -- so it is
    written once here rather than living on the consumer alone (#16013).
    """
    if isinstance(value, bool):
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return bool(math.isfinite(number) and 0.0 <= number <= 1.0)


def _require_finite_numbers(owner: str, **premises: float) -> None:
    """Refuse a record that publishes a number its producer cannot return.

    Every screen validates its residuals through :func:`_finite_1d`, so the BICs,
    fitted components and ELPD totals it emits are finite floats by construction.
    ``math.isclose`` reports ``inf`` equal to ``inf``, so an infinite premise walks
    straight through the recompute guards this module depends on and certifies the
    verdict bit beside it, and an infinite trial count reaches :func:`round` and
    escapes as ``OverflowError`` instead of the refusal every other premise gets.
    This bounds the reachable domain, never the value inside it, which is what the
    dip p-value and cluster-SE rounds did one field earlier (#16013).
    """
    for name, value in premises.items():
        if not math.isfinite(float(value)):
            raise ValueError(
                f"{owner}.{name} must be a finite number the screen could actually "
                f"compute, got {value!r}"
            )


def _require_drawable_seed(owner: str, seed: object) -> None:
    """Refuse a seed the Monte Carlo producer cannot open.

    ``seed`` attests which draw a record reproduced, and every factory hands it to
    ``numpy.random.default_rng`` -- so that call is the field's domain: it raises on a
    negative seed, reads ``None`` as fresh entropy rather than a recorded key, and
    accepts the bool the factory really emits, which keeps an artifact no stricter than
    the call behind it (#16013).
    """
    if not isinstance(seed, (int, np.integer)):
        raise ValueError(f"{owner}.seed must be a default_rng integer: {seed!r}")
    try:
        np.random.default_rng(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{owner}.seed is not a seed default_rng accepts: {seed!r}"
        ) from exc


def _require_registered_reference(owner: str, family: str, note: str) -> None:
    """Refuse a calibration claim this module could not have produced.

    ``reference_family`` and ``reference_note`` are a dip record's only statement
    of what its p-value is comparable against, yet both were free strings that
    nothing read: the factory built positionally so the defaults always won, and a
    hand-built record could claim the uniform null — measured ~35 % away at p95 —
    while keeping the note that says N(0,1), or name the drawn null and describe
    another. The family is therefore bounded to what the code draws and the note
    to the entry registered under it, the same way the level and plan rounds
    bound the fields their factories refuse to deviate from (#16013).
    """
    try:
        registered = WP3_DIP_REFERENCE_NOTES[family]
    except KeyError:
        raise ValueError(
            f"{owner} reports a reference family this module never draws: "
            f"{family!r} is not one of {sorted(WP3_DIP_REFERENCE_NOTES)}"
        ) from None
    if note != registered:
        raise ValueError(
            f"{owner}.reference_note must be the disclosure registered for "
            f"{family!r}; the pair is what makes the statistic comparable, so "
            "neither half travels alone"
        )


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
    #: The EM restart draws and iteration budget that produced these numbers.
    #: ``max_iter`` is not cosmetic: stopping the ascent after one pass moves
    #: ``effect_size_d`` from 14.69 to 5.58 on the suite's own fixture, and
    #: that value is what :func:`estimate_screen_cluster_power` publishes a
    #: power statement against. A separation with no recorded budget cannot be
    #: reproduced, which is the same hole the review named for ``n_boot``.
    seed: int = 42
    max_iter: int = 100
    plan_digest: str = WP3_PLAN_DIGEST

    def __post_init__(self) -> None:
        """Bind the plan, re-derive the BIC verdict and the fitted separation."""
        _require_current_plan(type(self).__name__, self.plan_digest)
        # Before the difference: an infinite BIC reproduces its own delta under
        # ``math.isclose``, so the verdict bit below would be certified on a
        # comparison the screen cannot evaluate.
        _require_finite_numbers(
            type(self).__name__, bic_h0=self.bic_h0, bic_h1=self.bic_h1
        )
        separation = self.bic_h0 - self.bic_h1
        if not math.isclose(self.delta_bic, separation, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"delta_bic must be bic_h0 - bic_h1 = {separation}, "
                f"got {self.delta_bic}"
            )
        if self.bic_favors_h1 != (self.delta_bic > 0.0):
            raise ValueError(
                "bic_favors_h1 must recompute from delta_bic: expected "
                f"{self.delta_bic > 0.0}, got {self.bic_favors_h1}"
            )
        if len(self.component_means) != 2 or len(self.component_stds) != 2:
            raise ValueError(
                "this screen fits a two-component H1, got "
                f"component_means={self.component_means}, "
                f"component_stds={self.component_stds}"
            )
        # Ahead of the separation: |inf - mu| / pooled_sd is inf, and the recompute
        # below agrees with an ``effect_size_d`` of inf, so an infinite location
        # would otherwise be published as an infinite fitted separation.
        if not all(math.isfinite(mu) for mu in self.component_means):
            raise ValueError(
                "component_means must be finite fitted locations -- the EM takes "
                "both from the residual array -- got "
                f"{self.component_means}"
            )
        if min(self.component_stds) <= 0.0 or not all(
            math.isfinite(sd) for sd in self.component_stds
        ):
            raise ValueError(
                "component_stds must be positive, finite scale parameters -- the "
                f"fit only ever emits sqrt(variance) -- got {self.component_stds}"
            )
        # Squaring cannot see a sign, so the positivity refusal has to sit ahead
        # of this one instead of being inferred from the separation.
        pooled_sd = math.sqrt(
            (self.component_stds[0] ** 2 + self.component_stds[1] ** 2) / 2.0
        )
        expected_d = abs(self.component_means[1] - self.component_means[0]) / pooled_sd
        if not math.isclose(
            self.effect_size_d, expected_d, rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(
                "effect_size_d must recompute from the fitted components as "
                f"|mu_1 - mu_0| / pooled_sd = {expected_d}, "
                f"got {self.effect_size_d}"
            )
        # Last, so every earlier refusal still fires on its own input. These are
        # the premises the screen imposes on the way in and this record is the only
        # surviving statement of them: ``_finite_1d`` refuses a fit on fewer than
        # four residuals, ``screen_h0_vs_h1_gmm_bic`` raises on an EM budget below
        # one, and ``_run_em`` clips every weight into [1e-6, 1 - 1e-6] before
        # renormalising the pair to 1.0 -- so a weight tuple outside that domain is
        # not the mixture whose log-likelihood produced ``bic_h1``, and the BIC
        # difference the record certifies would be scored on a density this module
        # cannot evaluate (#16013).
        if self.n_samples < 4:
            raise ValueError(
                "n_samples must be at least the four residuals the screen refuses "
                f"a fit below, got {self.n_samples}"
            )
        if self.max_iter < 1:
            raise ValueError(
                "max_iter must be at least one EM pass, the budget the factory "
                f"raises below, got {self.max_iter}"
            )
        unweighted = (
            len(self.component_weights) != 2
            or not all(math.isfinite(w) and w > 0.0 for w in self.component_weights)
            or not math.isclose(
                float(sum(self.component_weights)), 1.0, rel_tol=1e-9, abs_tol=1e-12
            )
        )
        if unweighted:
            raise ValueError(
                "component_weights must be the two positive mixture weights the EM "
                "renormalises to 1; anything else is not the mixture H1 was scored "
                f"on, got {self.component_weights}"
            )
        _require_drawable_seed(type(self).__name__, self.seed)


@dataclass(frozen=True)
class HartiganDipResult:
    """Result of Hartigan's Dip unimodality screen with Monte Carlo reference."""

    dip_statistic: float
    p_value: float
    n_samples: int
    n_permutations: int
    rejects_unimodal: bool
    alpha: float = 0.05
    #: The seed behind the Monte Carlo null. ``n_permutations`` already travels
    #: on the record, but the count of draws means nothing for reproduction
    #: without the draws themselves; the ELPD result keeps both (#16013).
    seed: int = 42
    #: The null the p-value was measured under and the disclosure registered for
    #: it. Both defaults come from ``WP3_DIP_REFERENCE_NOTES``, so the pair the
    #: factory produces and the pair a report reads cannot drift apart, and
    #: ``__post_init__`` refuses either half being edited alone (#16013 review
    #: item 4: the dip is only affine-invariant, so the family decides which
    #: published critical values the statistic is comparable against).
    reference_family: str = DIP_REFERENCE_FAMILY
    reference_note: str = WP3_DIP_REFERENCE_NOTES[DIP_REFERENCE_FAMILY]
    plan_digest: str = WP3_PLAN_DIGEST

    def __post_init__(self) -> None:
        """Bind the level, the verdict bit, the Monte Carlo floor and the null.

        The run count is disclosed rather than pinned because coarsening it
        *raises* the smallest reportable p, so it cannot buy a rejection; that
        same bound makes a p below ``1 / (n_permutations + 1)`` unreachable from
        the draws that were actually taken, and reporting one would claim a
        sharper significance than the reference family can produce (#16013).
        """
        _require_current_plan(type(self).__name__, self.plan_digest)
        _registered("alpha", self.alpha)
        # The p-value is a probability and the statistic is a supremum of
        # ECDF-minus-hull gaps, so neither leaves the domain the draws produce:
        # ``_dip_stat`` is non-negative and finite on any array the screen accepts
        # and 0.0 below four residuals, which is the input minimum
        # ``_finite_1d`` enforces. ``holm_reject_family`` already refuses a
        # submitted p outside [0, 1]; the record a report publishes is upstream of
        # that family, so the bound has to sit here as well and not only on the
        # consumer (#16013).
        if not 0.0 <= self.p_value <= 1.0:
            raise ValueError(
                f"p_value must be a probability in [0, 1], got {self.p_value}"
            )
        if not math.isfinite(self.dip_statistic) or self.dip_statistic < 0.0:
            raise ValueError(
                "dip_statistic must be a finite, non-negative supremum of the ECDF "
                f"gaps the hull search maximises, got {self.dip_statistic}"
            )
        if self.n_samples < 4:
            raise ValueError(
                "n_samples must be at least the four residuals the screen refuses a "
                f"dip below, got {self.n_samples}"
            )
        if self.rejects_unimodal != (self.p_value < self.alpha):
            raise ValueError(
                "rejects_unimodal must recompute from p_value < alpha: expected "
                f"{self.p_value < self.alpha}, got {self.rejects_unimodal}"
            )
        if self.n_permutations < 1:
            raise ValueError("n_permutations must be >= 1.")
        floor = 1.0 / (self.n_permutations + 1)
        if self.p_value < floor - 1e-12:
            raise ValueError(
                f"p_value {self.p_value:g} is below the Monte Carlo floor "
                f"1/(n_permutations + 1) = {floor:g} for "
                f"{self.n_permutations} reference draws"
            )
        _require_drawable_seed(type(self).__name__, self.seed)
        # Last, so every earlier refusal still fires on its own input.
        _require_registered_reference(
            type(self).__name__, self.reference_family, self.reference_note
        )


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
    power_target: float = 0.80
    plan_digest: str = WP3_PLAN_DIGEST

    def __post_init__(self) -> None:
        """Re-derive the design and both figures the budgets determine.

        ``power_target`` left an inline literal and became a recorded budget, so
        an estimate restamped at 0.999 advertises a design the plan never priced.
        The bound has to sit on the published estimate, not only on the function
        that built it (#16013). Binding the two budgets was only half of that:
        ``power``, ``delta_min`` and the effective sample size they are solved on
        are the numbers a report prints, and each follows from the premises this
        record already carries, so a free one is a self-consistent over-claim
        rather than an arithmetical error.
        """
        _require_current_plan(type(self).__name__, self.plan_digest)
        _registered("alpha", self.alpha)
        _registered("power_target", self.power_target)
        bad_design = (
            self.n_golfers < 2
            or not math.isfinite(self.trials_per_golfer)
            or self.trials_per_golfer < 1.0
            or not 0.0 <= self.icc <= 1.0
            or not math.isfinite(self.noncentrality)
            or self.noncentrality < 0.0
        )
        if bad_design:
            raise ValueError(
                "Invalid cluster design or effect size: at least two golfers, a "
                "finite trial count of at least one each, an ICC in [0, 1] and a "
                "finite non-negative non-centrality, got "
                f"n_golfers={self.n_golfers}, "
                f"trials_per_golfer={self.trials_per_golfer}, icc={self.icc}, "
                f"noncentrality={self.noncentrality}"
            )
        m = float(self.trials_per_golfer)
        deff = 1.0 + (m - 1.0) * self.icc
        if not math.isclose(self.design_effect, deff, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"design_effect must be 1 + (m - 1) * icc = {deff}, "
                f"got {self.design_effect}"
            )
        n_total = round(self.n_golfers * m)
        if self.n_total != n_total:
            raise ValueError(
                f"n_total must be n_golfers * trials_per_golfer = {n_total}, "
                f"got {self.n_total}"
            )
        n_eff = (float(self.n_golfers) * m) / deff
        if not math.isclose(self.n_effective, n_eff, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"n_effective must be n_golfers * m / design_effect = {n_eff}, "
                f"got {self.n_effective}"
            )
        d_min = float(
            (norm.ppf(1.0 - self.alpha / 2.0) + norm.ppf(self.power_target))
            / math.sqrt(n_eff)
        )
        if not math.isclose(self.delta_min, d_min, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                "delta_min must recompute from the recorded alpha and "
                f"power_target on this design: expected {d_min}, got {self.delta_min}"
            )
        critical = float(chi2.ppf(1.0 - self.alpha, df=1))
        expected_power = float(1.0 - ncx2.cdf(critical, df=1, nc=self.noncentrality))
        if not math.isclose(self.power, expected_power, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                "power must recompute from noncentrality and the recorded "
                f"alpha: expected {expected_power}, got {self.power}"
            )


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
    plan_digest: str = WP3_PLAN_DIGEST

    def __post_init__(self) -> None:
        """Bind the recorded budgets and recompute the replication claim.

        The review measured this verdict flipping on ``n_boot`` alone, and the
        factory pins both knobs; the record is what a report publishes, so the
        same refusal plus the arithmetic that produced ``replicates_h1`` has to
        live here too, otherwise one flipped bit turns a failed replication into
        a held-out success (#16013).
        """
        _require_current_plan(type(self).__name__, self.plan_digest)
        _registered("alpha", self.alpha)
        _registered("n_boot", float(self.n_boot))
        # The two totals before anything derived from them: an infinite one makes
        # both the delta and the z recompute self-consistent at infinity, so the
        # replication bit below would be certified against a log-density sum the
        # screen cannot produce.
        _require_finite_numbers(
            type(self).__name__, elpd_h0=self.elpd_h0, elpd_h1=self.elpd_h1
        )
        # The cluster SE is the divisor of the claim this record publishes, so its
        # domain has to be bound before any arithmetic that branches on it. The
        # screen takes it from ``np.std(..., ddof=1)``, which is never negative, and
        # the z recompute below turns a non-positive SE into ``z_score = 0.0``
        # instead of refusing it -- so without this bound a record can carry a
        # replication whose significance test had no spread left to clear. The
        # cohort counts travel with it: ``heldout_residuals`` needs at least two
        # samples and distinct golfer ids cannot outnumber them.
        if not math.isfinite(self.cluster_se) or self.cluster_se < 0.0:
            raise ValueError(
                "cluster_se must be a finite, non-negative bootstrap dispersion -- "
                "the screen takes it from np.std(..., ddof=1), so a negative one is "
                f"not a value this module can emit -- got {self.cluster_se}"
            )
        if self.n_heldout < 2 or not 1 <= self.n_golfers <= self.n_heldout:
            raise ValueError(
                "the held-out cohort must be at least two samples grouped into at "
                f"least one and at most n_heldout golfers, got n_heldout="
                f"{self.n_heldout}, n_golfers={self.n_golfers}"
            )
        delta = self.elpd_h1 - self.elpd_h0
        if not math.isclose(self.delta_elpd, delta, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"delta_elpd must be elpd_h1 - elpd_h0 = {delta}, got {self.delta_elpd}"
            )
        expected_z = self.delta_elpd / self.cluster_se if self.cluster_se > 0.0 else 0.0
        if not math.isclose(self.z_score, expected_z, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"z_score must be delta_elpd / cluster_se = {expected_z}, "
                f"got {self.z_score}"
            )
        critical = float(norm.ppf(1.0 - self.alpha / 2.0))
        if self.replicates_h1 and self.cluster_se <= 0.0:
            raise ValueError(
                "replicates_h1 requires a positive cluster_se: at or below zero the "
                "comparison degenerates to delta_elpd > 0, so the bit would report a "
                f"held-out replication measured against no spread at all "
                f"(cluster_se={self.cluster_se}, delta_elpd={self.delta_elpd})"
            )
        replicated = (
            self.n_golfers >= 2
            and self.delta_elpd > 0.0
            and self.delta_elpd > critical * self.cluster_se
        )
        if self.replicates_h1 != replicated:
            raise ValueError(
                "replicates_h1 must recompute from delta_elpd, cluster_se and the "
                f"recorded alpha: expected {replicated}, got {self.replicates_h1}"
            )
        _require_drawable_seed(type(self).__name__, self.seed)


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
    lock_ref: str
    plan_digest: str = WP3_PLAN_DIGEST

    def __post_init__(self) -> None:
        """Require the lock this metric is named after and recompute its kappa.

        Review item 5 removed the self-asserted ``analysis_locked`` bool from the
        signature in favour of a :class:`Wp3AnalysisLock`; a record still able to
        carry a blank ``lock_ref`` put that assertion back within reach through
        the artifact instead of the call. ``cohens_kappa`` is recomputed for the
        same reason the factory returns ``None`` on a degenerate expected
        agreement: scoring a zero-information predictor as perfect concordance
        (#16013).
        """
        _require_current_plan(type(self).__name__, self.plan_digest)
        if not isinstance(self.lock_ref, str) or not self.lock_ref.strip():
            raise ValueError(
                "post-lock concordance must name the lock it was computed under, "
                f"got lock_ref={self.lock_ref!r}"
            )
        counts = (self.tp, self.fp, self.fn, self.tn)
        if min(counts) < 0 or self.n_samples < 1 or sum(counts) != self.n_samples:
            raise ValueError(
                "confusion counts must be non-negative and sum to n_samples "
                f"{self.n_samples}, got {counts}"
            )
        expected_rate = (self.tp + self.tn) / self.n_samples
        if not math.isclose(
            self.agreement_rate, expected_rate, rel_tol=1e-9, abs_tol=1e-12
        ):
            raise ValueError(
                "agreement_rate must be (tp + tn) / n_samples = "
                f"{expected_rate}, got {self.agreement_rate}"
            )
        n = float(self.n_samples)
        pe = (
            (self.tp + self.fp) * (self.tp + self.fn)
            + (self.tn + self.fn) * (self.tn + self.fp)
        ) / (n * n)
        expected_kappa = (
            None if 1.0 - pe <= 1e-15 else (expected_rate - pe) / (1.0 - pe)
        )
        both_none = self.cohens_kappa is None and expected_kappa is None
        agree = (
            self.cohens_kappa is not None
            and expected_kappa is not None
            and math.isclose(
                self.cohens_kappa, expected_kappa, rel_tol=1e-9, abs_tol=1e-12
            )
        )
        if not (both_none or agree):
            raise ValueError(
                "cohens_kappa must recompute from the contingency counts: "
                f"expected {expected_kappa}, got {self.cohens_kappa}"
            )


@dataclass(frozen=True)
class Wp3AnalysisLock:
    """A lock record: the #16013 review named ``analysis_locked`` a bare bool.

    "Post-lock" only means something if a lock exists somewhere a reader can
    check, so the concordance metric is issued against this record instead of
    against a caller's assertion. ``plan_digest`` defaults to the live WP-3
    plan and is checked on construction, which makes a lock recorded against a
    superseded plan unable to authorize the metric.
    """

    lock_ref: str
    locked_at: str
    plan_digest: str = WP3_PLAN_DIGEST

    def __post_init__(self) -> None:
        """Require real provenance and a lock taken against this exact plan."""
        if not isinstance(self.lock_ref, str) or not self.lock_ref.strip():
            raise ValueError(
                f"lock_ref must name where the lock is recorded, got {self.lock_ref!r}"
            )
        if not isinstance(self.locked_at, str) or not self.locked_at.strip():
            raise ValueError(
                f"locked_at must record when the lock was taken, got {self.locked_at!r}"
            )
        _require_current_plan(type(self).__name__, self.plan_digest)


@dataclass(frozen=True)
class HolmFamilyVerdict:
    """Holm step-down verdict over registered WP-3 screens (#16013 multiplicity).

    ``rejected`` is recomputed from ``adjusted_p`` in ``__post_init__``, so a
    hand-built verdict cannot claim a rejection its own adjusted p-values do
    not support, and ``adjusted_p`` must name every registered screen, so the
    step-down cannot be tightened or loosened by choosing who is in the family.
    The level and the plan are bound the same way: re-derivation is consistent at
    *any* alpha, so an unvalidated ``alpha`` lets a caller publish a verdict the
    factory would refuse, and a stale ``plan_digest`` lets a verdict outlive the
    budgets it was priced against, which the sibling :class:`Wp3AnalysisLock`
    already refuses (#16013).
    """

    rejected: tuple[str, ...]
    adjusted_p: Mapping[str, float] = field(default_factory=dict)
    alpha: float = 0.05
    family_size: int = 0
    plan_digest: str = WP3_PLAN_DIGEST
    raw_p: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Freeze the mappings and refuse a verdict that does not recompute."""
        object.__setattr__(self, "adjusted_p", MappingProxyType(dict(self.adjusted_p)))
        object.__setattr__(self, "raw_p", MappingProxyType(dict(self.raw_p)))
        object.__setattr__(self, "rejected", tuple(self.rejected))
        _registered("alpha", self.alpha)
        _require_current_plan(type(self).__name__, self.plan_digest)
        if self.family_size != len(self.adjusted_p):
            raise ValueError("family_size must equal the number of adjusted p-values")
        ordered = sorted(self.adjusted_p.items(), key=lambda kv: (kv[1], kv[0]))
        expected = tuple(name for name, p in ordered if p <= self.alpha)
        if self.rejected != expected:
            raise ValueError(
                f"rejected set must recompute from adjusted_p at alpha "
                f"{self.alpha:g}: expected {expected}, got {self.rejected}"
            )
        missing = _missing_registered_screens(self.adjusted_p)
        if missing:
            raise ValueError(
                "Holm verdict must cover the registered WP-3 screen family; "
                f"missing: {', '.join(missing)}"
            )
        # Last, so every earlier refusal still fires on its own input. The other
        # half of membership and the probability domain live only on the factory:
        # it refuses an unknown name on the way in and caps every value with
        # ``min(1.0, running)``, so a verdict carrying either was never produced
        # there -- and a negative value simply re-derives as a rejection the plan
        # prices at 0.06, while a NaN drops its screen out of ``rejected`` without
        # ever being stated (#16013).
        stray = _unregistered_screens(self.adjusted_p)
        if stray:
            raise ValueError(
                "Holm verdict reports screen(s) not in WP3_SCREEN_FAMILY: "
                f"{', '.join(stray)}"
            )
        unbounded = sorted(
            name for name, adj in self.adjusted_p.items() if not _is_probability(adj)
        )
        if unbounded:
            raise ValueError(
                "Holm verdict adjusted_p must be a probability in [0, 1] for every "
                "registered screen, the way the step-down caps it; out of range: "
                f"{', '.join(unbounded)}"
            )
        cf_cp_holm.require_holm_adjustment(self.raw_p, self.adjusted_p)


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
    """Compare 1-component Gaussian H0 vs. 2-component GMM H1 by BIC.

    ``max_iter`` decides where the EM ascent stops and therefore how wide the
    fitted separation looks, and ``seed`` picks the restart set that finds it,
    so both travel on the result next to the ``effect_size_d`` that
    :func:`estimate_screen_cluster_power` turns into a power statement (#16013).
    """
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
    return GmmBicScreenResult(
        n,
        bic_h0,
        bic_h1,
        db,
        db > 0.0,
        w,
        m,
        s,
        separation_d,
        seed=seed,
        max_iter=max_iter,
    )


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
    alpha: float | None = None,
) -> HartiganDipResult:
    """Compute Hartigan's Dip statistic and Monte Carlo unimodal normal p-value.

    ``alpha`` defaults to the preregistered level and a deviating override is
    refused, the way :func:`evaluate_heldout_elpd` pins its bootstrap count;
    recording a threshold that any caller may still rewrite leaves the verdict
    as shoppable as the inline literal it replaced (#16030 review).

    ``n_permutations`` and ``seed`` travel on the result rather than being
    pinned: the count sets the resolution of the p-value, which cannot fall
    below ``1 / (n_permutations + 1)``, and the seed fixes which null was drawn
    against the statistic. Coarsening the count therefore raises the smallest
    reportable p (at 19 permutations the screen cannot reject at all), so the
    knob buries rejections rather than buying them and is disclosed instead of
    refused.
    """
    x = _finite_1d(residuals, "residuals", 4)
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1.")
    lvl = _registered("alpha", alpha)
    xs = np.sort(x)
    dip, rng, n = _dip_stat(xs), np.random.default_rng(seed), int(xs.size)
    # This draw is what DIP_REFERENCE_FAMILY names; switching the null means
    # registering the family it becomes, not editing a report.
    ge = sum(
        1
        for _ in range(n_permutations)
        if _dip_stat(np.sort(rng.normal(0.0, 1.0, size=n))) >= dip
    )
    pval = float((1 + ge) / (n_permutations + 1))
    return HartiganDipResult(
        dip,
        pval,
        n,
        n_permutations,
        pval < lvl,
        lvl,
        seed=seed,
        reference_family=DIP_REFERENCE_FAMILY,
        reference_note=WP3_DIP_REFERENCE_NOTES[DIP_REFERENCE_FAMILY],
        plan_digest=WP3_PLAN_DIGEST,
    )


def estimate_golfer_cluster_power(
    n_golfers: int,
    trials_per_golfer: float,
    icc: float,
    effect_size: float,
    *,
    alpha: float | None = None,
) -> ClusterPowerEstimate:
    """Estimate golfer-clustered effective N, non-centrality power, and delta_min.

    ``effect_size`` is a standardized mean difference on the same scale as
    :attr:`GmmBicScreenResult.effect_size_d` and :attr:`delta_min`, not the
    screen's ``delta_bic`` in nats. The two were previously conflated under the
    name ``delta_bic_effect``, which made ``ncp = n_eff * delta ** 2``
    dimensionally wrong and let a caller raise a BIC difference straight into
    a saturated power of 1.00000000. ``alpha`` is pinned to the preregistered
    level and the 0.80 that was an inline literal inside ``delta_min`` is now
    the recorded ``power_target`` carried out on the result.
    """
    lvl = _registered("alpha", alpha)
    bad_n = (
        n_golfers < 2
        or not math.isfinite(trials_per_golfer)
        or trials_per_golfer < 1.0
        or not (0.0 <= icc <= 1.0)
    )
    bad_eff = not math.isfinite(effect_size) or effect_size < 0.0
    if bad_n or bad_eff:
        raise ValueError("Invalid cluster design or effect size.")
    target = float(PREREGISTERED_WP3_DECISIONS["power_target"])
    m = float(trials_per_golfer)
    deff = 1.0 + (m - 1.0) * float(icc)
    n_eff = (float(n_golfers) * m) / deff
    ncp = n_eff * (float(effect_size) ** 2)
    pwr = float(1.0 - ncx2.cdf(float(chi2.ppf(1.0 - lvl, df=1)), df=1, nc=ncp))
    d_min = float((norm.ppf(1.0 - lvl / 2.0) + norm.ppf(target)) / math.sqrt(n_eff))
    n_tot = round(n_golfers * m)
    return ClusterPowerEstimate(
        n_golfers,
        m,
        float(icc),
        deff,
        n_tot,
        n_eff,
        ncp,
        pwr,
        d_min,
        lvl,
        target,
        WP3_PLAN_DIGEST,
    )


def estimate_screen_cluster_power(
    screen: GmmBicScreenResult,
    n_golfers: int,
    trials_per_golfer: float,
    icc: float,
    *,
    alpha: float | None = None,
) -> ClusterPowerEstimate:
    """Power of the design against the separation this screen actually fitted.

    The #16013 review's finding was that no call site connected the screen to
    its own power estimate, which is why the PR never stated that the dip
    rejects only ~24-50 % of the time at a plausible 1.43 sigma separation.
    Composing them here means the sensitivity is in the output rather than
    something a reader has to derive; ``effect_size_d`` is the standardized
    separation, so no caller converts nats by hand and saturates the estimate.
    """
    return estimate_golfer_cluster_power(
        n_golfers, trials_per_golfer, icc, screen.effect_size_d, alpha=alpha
    )


def evaluate_heldout_elpd(
    discovery_residuals: ArrayLike,
    discovery_golfer_ids: Sequence[object],
    heldout_residuals: ArrayLike,
    heldout_golfer_ids: Sequence[object],
    *,
    seed: int = 42,
    n_boot: int | None = None,
    alpha: float | None = None,
) -> HeldOutElpdResult:
    """Evaluate out-of-sample ELPD of H1 vs. H0 with golfer-cluster bootstrap SE.

    Both cohorts must name the golfers they came from, and the two id sets must
    be disjoint: without them, passing the discovery sample as the held-out
    sample is indistinguishable from a genuine replication and returns a large
    positive ``delta_elpd``. ``n_boot`` and ``alpha`` are pinned to the
    preregistered record — the review measured the verdict flipping on
    ``n_boot`` alone (2/3/5 → True, 10/200/2000 → False), which is exactly a
    threshold a caller shops — and both travel on the result with the plan
    digest that fixed them.
    """
    disc = _finite_1d(discovery_residuals, "discovery_residuals", 4)
    held = _finite_1d(heldout_residuals, "heldout_residuals", 2)
    if len(discovery_golfer_ids) != disc.size or len(heldout_golfer_ids) != held.size:
        raise ValueError("golfer id sequences must match their residual lengths.")
    nb = int(_registered("n_boot", None if n_boot is None else float(n_boot)))
    lvl = _registered("alpha", alpha)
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
        idx = np.random.default_rng(seed).integers(0, ng, size=(nb, ng))
        se = float(np.std(np.sum(csums[idx], axis=1), ddof=1))
    e0, e1 = float(np.sum(lpd0)), float(np.sum(lpd1))
    de = e1 - e0
    z = de / se if se > 0.0 else 0.0
    rep = ng >= 2 and de > 0.0 and de > float(norm.ppf(1.0 - lvl / 2.0)) * se
    return HeldOutElpdResult(
        e0, e1, de, se, z, int(held.size), ng, rep, nb, seed, lvl, WP3_PLAN_DIGEST
    )


def compute_post_lock_concordance(
    posterior_p_h1: ArrayLike,
    coach_labels: Sequence[int | bool],
    *,
    lock: Wp3AnalysisLock,
) -> CoachConcordanceResult:
    """Compute agreement rate, Cohen's kappa, and contingency counts after lock.

    ``lock`` replaces the old ``analysis_locked: bool``. The #16013 review
    called that flag "a self-asserted flag with no lock record behind it -- the
    same hole as WP-1 ``unblind(lock_verified=...)``", and it is what the
    "post-lock" wording is supposed to mean; a caller can no longer reach this
    metric by passing ``True``.

    ``cohens_kappa`` is ``None`` when the expected agreement is degenerate
    (``1 - pe == 0``), which happens whenever the predictor carries no
    information -- a constant prediction over a constant label set. Kappa is
    undefined there, and reporting it as ``1.00`` scored a zero-information
    predictor as perfect concordance. The agreement rate and the contingency
    counts are still returned, so the vacuity is visible rather than rewarded.
    """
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
    return CoachConcordanceResult(n, po, kappa, tp, fp, fn, tn, lock.lock_ref)


def holm_reject_family(
    p_values: Mapping[str, float], *, alpha: float | None = None
) -> HolmFamilyVerdict:
    """Holm step-down rejection over registered WP-3 screens (#16013 multiplicity).

    The wave runs four ~5 %-level screens on the same residuals, so five
    percent per screen is not five percent for the family. ``rejected`` is the
    prefix passing the monotone Holm-adjusted p-values at the preregistered
    level; a per-screen boolean is nominal until this function has judged the
    family it belongs to. The submission must carry all four registered screens
    under those names: a subset would be corrected against a smaller ``m`` and
    hand back a rejection the full record does not support.
    """
    lvl = _registered("alpha", alpha)
    if not p_values:
        raise ValueError("p_values must not be empty.")
    unknown = _unregistered_screens(p_values)
    if unknown:
        raise ValueError(f"screen(s) not in WP3_SCREEN_FAMILY: {', '.join(unknown)}")
    raw_p: dict[str, float] = {}
    for name, raw in p_values.items():
        if not _is_probability(raw):
            raise ValueError(f"{name} p-value must be in [0, 1], got {raw!r}")
        raw_p[name] = float(raw)
    missing = _missing_registered_screens(p_values)
    if missing:
        raise ValueError(
            "holm_reject_family must judge the registered WP-3 screen family; "
            f"missing: {', '.join(missing)}"
        )
    adjusted = cf_cp_holm.holm_step_down(raw_p)
    rejected = tuple(
        name
        for name, adj in sorted(adjusted.items(), key=lambda kv: (kv[1], kv[0]))
        if adj <= lvl
    )
    return HolmFamilyVerdict(
        rejected, adjusted, lvl, len(adjusted), WP3_PLAN_DIGEST, raw_p
    )
