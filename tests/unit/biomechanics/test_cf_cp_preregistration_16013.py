"""Tests for the #16013 WP-3 preregistration record (review finding: nothing was preregistered).

The exact-head review at e3bcb7c229 found the module advertised preregistered
inference while every decision constant was an inline literal a caller could
still shop (``alpha=0.50``, ``n_boot=2000``). These tests pin the repair: the
thresholds live in one frozen, hashed registry; the screens refuse a deviating
caller override exactly as ``optimization/admission.py`` and the WP-2 ledger
(``PREREGISTERED_CF_CP_TOLERANCES``) already do; and the four-screen family has
a Holm step-down so a replication verdict cannot be bought by running every
screen at its own nominal 5 %.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math

import numpy as np
import pytest

from src.shared.python.biomechanics import cf_cp_inference as cfi

pytestmark = pytest.mark.unit


def _bimodal(seed: int, n_each: int = 80, sep: float = 3.0) -> np.ndarray:
    """Generate a deterministic symmetric two-mode Gaussian mixture sample."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.normal(-sep, 0.4, n_each), rng.normal(sep, 0.4, n_each)])


def _gids(prefix: str, n: int, per: int = 10) -> list[str]:
    """Build golfer ids: ``per`` consecutive trials share one golfer."""
    return [f"{prefix}_{i // per}" for i in range(n)]


def test_registry_is_frozen_and_matches_the_recorded_plan() -> None:
    """Every decision constant appears once, and the digest binds the record."""
    reg = cfi.PREREGISTERED_WP3_DECISIONS
    assert reg["alpha"] == pytest.approx(0.05)
    assert reg["n_boot"] == pytest.approx(200.0)
    assert reg["power_target"] == pytest.approx(0.80)
    with pytest.raises(TypeError):
        reg["alpha"] = 0.5  # type: ignore[index]
    assert cfi.WP3_SCREEN_FAMILY == (
        "gmm_bic",
        "dip",
        "heldout_elpd",
        "concordance",
    )
    canonical = {
        "decisions": {k: float(v) for k, v in reg.items()},
        "family": list(cfi.WP3_SCREEN_FAMILY),
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(blob.encode("utf-8")).hexdigest() == cfi.WP3_PLAN_DIGEST
    assert len(cfi.WP3_PLAN_DIGEST) == 64


def test_dip_screen_refuses_a_deviating_alpha() -> None:
    """A level that can be shopped after seeing p is not preregistration."""
    bi = _bimodal(seed=23, n_each=90, sep=3.0)
    default = cfi.hartigan_dip_screen(bi, n_permutations=60, seed=42)
    assert default.alpha == pytest.approx(0.05)
    assert default.rejects_unimodal == (default.p_value < 0.05)
    assert default.plan_digest == cfi.WP3_PLAN_DIGEST
    with pytest.raises(ValueError, match="preregistered"):
        cfi.hartigan_dip_screen(bi, n_permutations=60, seed=42, alpha=0.50)
    with pytest.raises(ValueError, match="preregistered"):
        cfi.hartigan_dip_screen(bi, n_permutations=60, seed=42, alpha=0.04)


def test_heldout_elpd_refuses_knob_shopping() -> None:
    """The review measured the verdict flipping on n_boot alone; the knob is pinned."""
    disc = _bimodal(seed=31, n_each=90, sep=3.0)
    held = _bimodal(seed=37, n_each=50, sep=3.0)
    rep = cfi.evaluate_heldout_elpd(
        disc, _gids("d", len(disc)), held, _gids("g", len(held)), seed=7
    )
    assert (rep.n_boot, rep.alpha) == (200, pytest.approx(0.05))
    assert rep.plan_digest == cfi.WP3_PLAN_DIGEST
    with pytest.raises(ValueError, match="preregistered"):
        cfi.evaluate_heldout_elpd(
            disc,
            _gids("d", len(disc)),
            held,
            _gids("g", len(held)),
            seed=7,
            n_boot=2000,
        )
    with pytest.raises(ValueError, match="preregistered"):
        cfi.evaluate_heldout_elpd(
            disc,
            _gids("d", len(disc)),
            held,
            _gids("g", len(held)),
            seed=7,
            alpha=0.01,
        )


def test_power_function_pins_alpha_and_reports_the_power_target() -> None:
    """0.80 was an inline literal inside delta_min; it is now recorded output."""
    est = cfi.estimate_golfer_cluster_power(20, 10, 0.25, 0.5)
    assert est.alpha == pytest.approx(0.05)
    assert est.power_target == pytest.approx(0.80)
    assert est.plan_digest == cfi.WP3_PLAN_DIGEST
    at_min = cfi.estimate_golfer_cluster_power(20, 10, 0.25, est.delta_min)
    assert at_min.power == pytest.approx(est.power_target, abs=1e-3)
    with pytest.raises(ValueError, match="preregistered"):
        cfi.estimate_golfer_cluster_power(20, 10, 0.25, 0.5, alpha=0.10)


def test_holm_family_verdict_controls_multiplicity() -> None:
    """Four ~5 % screens on the same residuals must not all keep 5 % each."""
    # p_(1)=0.001 passes 0.05/4; p_(2)=0.02 fails 0.05/3, so the family stops.
    verdict = cfi.holm_reject_family(
        {
            "dip": 0.001,
            "heldout_elpd": 0.02,
            "gmm_bic": 0.03,
            "concordance": 0.04,
        }
    )
    assert verdict.rejected == ("dip",)
    assert verdict.alpha == pytest.approx(0.05)
    assert verdict.family_size == 4
    assert verdict.plan_digest == cfi.WP3_PLAN_DIGEST
    adj = dict(verdict.adjusted_p)
    assert adj["dip"] == pytest.approx(0.004)
    assert adj["heldout_elpd"] == pytest.approx(0.06)
    assert adj["gmm_bic"] == pytest.approx(0.06)
    assert adj["concordance"] == pytest.approx(0.06)
    # All four below the tightest bound: everything rejects.
    strong = cfi.holm_reject_family(
        {"dip": 1e-6, "heldout_elpd": 1e-5, "gmm_bic": 1e-4, "concordance": 1e-3}
    )
    assert len(strong.rejected) == 4


def test_holm_refuses_unregistered_members_and_bad_inputs() -> None:
    """The family is the registered one, and p-values must be probabilities."""
    with pytest.raises(ValueError, match="not in"):
        cfi.holm_reject_family({"dip": 0.01, "astrology": 0.02})
    with pytest.raises(ValueError, match="empty"):
        cfi.holm_reject_family({})
    with pytest.raises(ValueError, match="0, 1"):
        cfi.holm_reject_family({"dip": 1.5})
    with pytest.raises(ValueError, match="preregistered"):
        cfi.holm_reject_family({"dip": 0.01}, alpha=0.10)


def test_holm_refuses_a_partial_family_that_buys_an_extra_rejection() -> None:
    """DbC: leaving a weak screen out must not loosen the step-down correction.

    The registered family is four screens on the same residuals. With all four,
    Holm pushes p_(2)=0.02 up to an adjusted 0.06 and only ``dip`` rejects;
    submitting the same two numbers alone makes m=2, that p stays at 0.02, and
    the verdict gains a rejection the recorded plan does not support. Omitting a
    screen is therefore as shoppable as renaming one, so membership is checked in
    both directions (#16013 review finding 1).
    """
    full = {
        "dip": 0.001,
        "heldout_elpd": 0.02,
        "gmm_bic": 0.30,
        "concordance": 0.44,
    }
    verdict = cfi.holm_reject_family(full)
    assert verdict.rejected == ("dip",)
    assert dict(verdict.adjusted_p)["heldout_elpd"] == pytest.approx(0.06)
    with pytest.raises(ValueError, match="missing"):
        cfi.holm_reject_family({"dip": 0.001, "heldout_elpd": 0.02})


def test_holm_verdict_cannot_be_hand_built_on_a_partial_family() -> None:
    """The bound lives on the verdict, not only on the function that builds it.

    These adjusted p-values are internally consistent, so the recompute guard
    alone lets the pair through; only requiring the registered family blocks a
    caller who skips ``holm_reject_family`` and constructs the verdict directly.
    """
    with pytest.raises(ValueError, match="missing"):
        cfi.HolmFamilyVerdict(
            rejected=("dip", "heldout_elpd"),
            adjusted_p={"dip": 0.002, "heldout_elpd": 0.02},
            alpha=0.05,
            family_size=2,
            plan_digest=cfi.WP3_PLAN_DIGEST,
        )


def test_holm_verdict_cannot_be_hand_built_at_a_shopped_level() -> None:
    """The bound on the level has to live on the artifact, not only the factory.

    Membership was closed above; the *level* was still open. ``holm_reject_family``
    refuses ``alpha=0.40``, but the verdict it returns is the object a report
    publishes, and re-deriving ``rejected`` from ``adjusted_p`` is self-consistent
    at any level. So replaying the factory's own adjusted numbers at 0.40 claims
    ``dip`` and ``heldout_elpd`` where the recorded plan supports only ``dip``: a
    guard that checks internal consistency alone lets a shopped threshold through
    wearing correct arithmetic (#16013 review finding 1, same class as membership).
    """
    truth = cfi.holm_reject_family(
        {
            "dip": 0.001,
            "heldout_elpd": 0.02,
            "gmm_bic": 0.30,
            "concordance": 0.44,
        }
    )
    assert truth.rejected == ("dip",)
    with pytest.raises(ValueError, match="preregistered"):
        cfi.HolmFamilyVerdict(
            rejected=("dip", "heldout_elpd"),
            adjusted_p=dict(truth.adjusted_p),
            alpha=0.40,
            family_size=4,
            plan_digest=cfi.WP3_PLAN_DIGEST,
        )
    # Non-vacuous: the identical record at the registered level is accepted, so
    # the refusal above is the level and not the numbers.
    honest = cfi.HolmFamilyVerdict(
        rejected=("dip",),
        adjusted_p=dict(truth.adjusted_p),
        alpha=0.05,
        family_size=4,
        plan_digest=cfi.WP3_PLAN_DIGEST,
        raw_p=dict(truth.raw_p),
    )
    assert honest.rejected == ("dip",)


def test_holm_verdict_refuses_a_superseded_plan_digest() -> None:
    """The verdict must name the plan it was priced against, as the lock does.

    ``Wp3AnalysisLock`` already refuses a foreign digest; the family verdict did
    not, so a verdict carrying a stale plan still read as a valid WP-3 statement
    even though the budgets it was judged under had moved.
    """
    adjusted = {"dip": 0.004, "heldout_elpd": 0.06, "gmm_bic": 0.6, "concordance": 0.6}
    with pytest.raises(ValueError, match="plan"):
        cfi.HolmFamilyVerdict(
            rejected=("dip",),
            adjusted_p=adjusted,
            alpha=0.05,
            family_size=4,
            plan_digest="0" * 64,
        )


def test_holm_verdict_cannot_be_self_asserted() -> None:
    """DbC: a hand-built verdict must recompute from its own adjusted p-values."""
    with pytest.raises(ValueError, match="recomput"):
        cfi.HolmFamilyVerdict(
            rejected=("dip", "gmm_bic"),
            adjusted_p={"dip": 0.004, "gmm_bic": 0.06},
            alpha=0.05,
            family_size=2,
            plan_digest=cfi.WP3_PLAN_DIGEST,
        )


def test_results_from_both_screens_share_one_digest() -> None:
    """One plan, one digest: the two verdicts provably came from the same record."""
    bi = _bimodal(seed=13, n_each=80, sep=3.0)
    dip = cfi.hartigan_dip_screen(bi, n_permutations=50, seed=3)
    disc_gids = _gids("d", len(bi))
    held = _bimodal(seed=37, n_each=50, sep=3.0)
    elpd = cfi.evaluate_heldout_elpd(bi, disc_gids, held, _gids("g", len(held)), seed=3)
    assert dip.plan_digest == elpd.plan_digest == cfi.WP3_PLAN_DIGEST


def _elpd_replicating() -> cfi.HeldOutElpdResult:
    """Factory output for a genuine held-out replication."""
    disc = _bimodal(seed=31, n_each=90, sep=3.0)
    held = _bimodal(seed=37, n_each=50, sep=3.0)
    return cfi.evaluate_heldout_elpd(
        disc, _gids("d", len(disc)), held, _gids("g", len(held)), seed=42
    )


def _elpd_failing() -> cfi.HeldOutElpdResult:
    """Factory output for a held-out cohort that does not replicate H1."""
    disc = _bimodal(seed=31, n_each=90, sep=3.0)
    uni = np.random.default_rng(41).normal(0.0, 2.5, size=100)
    return cfi.evaluate_heldout_elpd(
        disc, _gids("d", len(disc)), uni, _gids("g", len(uni)), seed=42
    )


def _dip_pair() -> tuple[cfi.HartiganDipResult, cfi.HartiganDipResult]:
    """Retained (unimodal) and rejecting (bimodal) dip records from the factory."""
    uni = np.random.default_rng(19).normal(0.0, 1.0, size=180)
    bi = _bimodal(seed=23, n_each=90, sep=3.0)
    return (
        cfi.hartigan_dip_screen(uni, n_permutations=120, seed=42),
        cfi.hartigan_dip_screen(bi, n_permutations=120, seed=42),
    )


def test_screen_records_cannot_be_hand_built_on_a_superseded_plan() -> None:
    """The digest is carried on every result, so every result must check it.

    ``WP3_PLAN_DIGEST`` is documented as proof that "a verdict provably came from
    this record and not an edited copy", but only :class:`Wp3AnalysisLock` and
    :class:`HolmFamilyVerdict` enforced it. A screen record restamped with a
    retired plan still read as a live WP-3 statement, so the claim held for the
    family verdict and failed for the four per-screen verdicts it is built from.
    """
    probs = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.9, 0.3, 0.2])
    labels = [1, 1, 0, 0, 0, 1, 1, 0]
    lock = cfi.Wp3AnalysisLock("issue-16010-lock", "2026-11-29T00:00:00Z")
    bi = _bimodal(seed=13, n_each=80, sep=3.0)
    records = [
        cfi.screen_h0_vs_h1_gmm_bic(bi, seed=42),
        _dip_pair()[0],
        cfi.estimate_golfer_cluster_power(20, 10, 0.25, 0.5),
        _elpd_replicating(),
        cfi.compute_post_lock_concordance(probs, labels, lock=lock),
    ]
    for record in records:
        assert record.plan_digest == cfi.WP3_PLAN_DIGEST
        with pytest.raises(ValueError, match="plan"):
            dataclasses.replace(record, plan_digest="0" * 64)


def test_elpd_result_cannot_be_hand_built_against_its_own_bootstrap() -> None:
    """DbC: the published replication claim has to recompute from its own record.

    ``evaluate_heldout_elpd`` refuses a shopped ``n_boot``/``alpha`` and derives
    ``replicates_h1`` from the cluster SE, but the object it returns is the
    artifact a report publishes and it was a bare frozen dataclass. Flipping that
    one bit on a failing cohort still asserts a replication, which is the same
    bypass route the family verdict was closed for one layer up: the guard lived
    on the factory, not on the verdict (#16013 review finding 1, same class).
    """
    honest = _elpd_replicating()
    assert honest.replicates_h1 and honest.delta_elpd > 0.0
    failing = _elpd_failing()
    assert not failing.replicates_h1

    with pytest.raises(ValueError, match="replicates_h1 must recompute"):
        dataclasses.replace(failing, replicates_h1=True)
    # Each perturbation leaves the other guards satisfied, so the refusal below
    # can only come from the one bound named in it.
    with pytest.raises(ValueError, match="delta_elpd must be"):
        dataclasses.replace(honest, elpd_h0=honest.elpd_h0 - 1.0)
    with pytest.raises(ValueError, match="z_score must be"):
        dataclasses.replace(honest, z_score=9.0)
    with pytest.raises(ValueError, match="preregistered"):
        dataclasses.replace(honest, alpha=0.40)
    with pytest.raises(ValueError, match="preregistered"):
        dataclasses.replace(honest, n_boot=2000)


def test_elpd_result_cannot_claim_a_replication_without_a_standard_error() -> None:
    """DbC: the divisor of the significance test is not a free field either.

    ``replicates_h1`` is ``delta_elpd > critical * cluster_se``, so the SE is the
    premise that claim stands on -- and the record never read it, while
    :func:`evaluate_heldout_elpd` sets it from ``np.std(..., ddof=1)``, which is
    never negative. Its own z-guard already collapses a non-positive SE to
    ``z_score = 0.0`` rather than refusing it, so the two together let a record
    publish a held-out replication with no uncertainty measured against it.
    Measured here: the honest replication is ``delta 84.939768`` against
    ``crit*se 28.476431``; restate the improvement as ``8.494e-05`` (which fails
    that comparison) and it still becomes a success the moment the SE is set to
    ``-14.529058`` or to ``0.0`` -- the same n_boot-driven flip the round above
    names, bought one field over (#16013).
    """
    honest = _elpd_replicating()
    assert honest.replicates_h1 and honest.cluster_se > 0.0

    # A real improvement that its own cluster spread does not clear.
    tiny = honest.delta_elpd * 1e-6
    weak = dataclasses.replace(
        honest,
        elpd_h1=honest.elpd_h0 + tiny,
        delta_elpd=tiny,
        z_score=tiny / honest.cluster_se,
        replicates_h1=False,
    )
    assert not weak.replicates_h1 and weak.delta_elpd > 0.0

    with pytest.raises(ValueError, match="non-negative"):
        dataclasses.replace(
            weak, cluster_se=-abs(weak.cluster_se), z_score=0.0, replicates_h1=True
        )
    # Retaining the verdict bit is not enough to escape the bound: a negative SE is
    # not a dispersion this module can emit whichever way the bit reads, and this
    # case is refused only by the domain guard, not by the one below it.
    with pytest.raises(ValueError, match="non-negative"):
        dataclasses.replace(weak, cluster_se=-abs(weak.cluster_se), z_score=0.0)
    with pytest.raises(ValueError, match="positive cluster_se"):
        dataclasses.replace(weak, cluster_se=0.0, z_score=0.0, replicates_h1=True)
    # A cohort cannot outnumber the held-out rows it was grouped out of.
    with pytest.raises(ValueError, match="n_golfers"):
        dataclasses.replace(weak, n_golfers=weak.n_heldout + 1)
    # Non-vacuous: the identical claim carrying its real SE still builds.
    assert dataclasses.replace(honest, replicates_h1=True).replicates_h1


def test_dip_result_cannot_be_hand_built_at_a_shopped_level() -> None:
    """A retained null cannot be republished as a rejection after the fact.

    Two separate over-claims are reachable on the record: the verdict bit
    disagreeing with its own ``p_value``/``alpha``, and a ``p_value`` below the
    Monte Carlo floor ``1 / (n_permutations + 1)`` that the reference draws
    cannot produce. The floor is the reason the run count is disclosed rather
    than pinned, so pinning the statistic to it is what stops a coarse run
    being reported as an arbitrarily sharp p.
    """
    retained, rejecting = _dip_pair()
    assert not retained.rejects_unimodal and rejecting.rejects_unimodal

    with pytest.raises(ValueError, match="rejects_unimodal must recompute"):
        dataclasses.replace(retained, rejects_unimodal=True)
    with pytest.raises(ValueError, match="preregistered"):
        dataclasses.replace(rejecting, alpha=0.40)
    # Consistent at the recorded level, but unreachable from 120 draws.
    with pytest.raises(ValueError, match="below the Monte Carlo floor"):
        dataclasses.replace(rejecting, p_value=1e-9)


def test_dip_result_cannot_publish_a_statistic_outside_its_own_domain() -> None:
    """DbC: the family bounds a submitted p, and so must the record that feeds it.

    :func:`holm_reject_family` refuses a p-value outside ``[0, 1]`` with the words
    "must be in [0, 1]", yet the per-screen record it is built from accepted
    ``p_value=5.0`` (measured) -- with ``rejects_unimodal`` left consistent, so the
    only thing refusing it would be a bound on the record itself. The same record
    took a negative and an infinite ``dip_statistic``, which :func:`_dip_stat`
    cannot return (it is a maximum of ECDF-minus-hull gaps, and 0.0 on arrays
    shorter than the four residuals the screen refuses), and ``n_samples=3`` below
    that same input minimum. A rejection reported at p = 5 is not a conservative
    claim, it is not a probability at all, and the bound living one layer up is the
    factory-versus-artifact gap every round of this review has closed (#16013).
    """
    _, rejecting = _dip_pair()
    assert 0.0 <= rejecting.p_value <= 1.0 and rejecting.n_samples >= 4

    with pytest.raises(ValueError, match="p_value must be"):
        dataclasses.replace(rejecting, p_value=5.0, rejects_unimodal=False)
    with pytest.raises(ValueError, match="dip_statistic"):
        dataclasses.replace(rejecting, dip_statistic=-1.0)
    with pytest.raises(ValueError, match="dip_statistic"):
        dataclasses.replace(rejecting, dip_statistic=float("inf"))
    with pytest.raises(ValueError, match="n_samples"):
        dataclasses.replace(rejecting, n_samples=3)
    # Non-vacuous: rebuilding the honest record unchanged still passes.
    assert dataclasses.replace(rejecting).p_value == pytest.approx(rejecting.p_value)


def test_dip_result_cannot_claim_a_null_the_module_never_drew() -> None:
    """DbC: the calibration a record names must be one this code can produce.

    ``reference_family`` exists because the dip is only affine-invariant, so a
    bare statistic invites comparison against published critical values it was
    not produced under (#16013 review item 4). Nothing read the field: the
    factory builds positionally, so the default always won, and a hand-built
    record could name any family at all — ``uniform`` among them, whose null the
    review measured at p95 0.0278 against 0.0219 for the normal one, ~35 %
    apart. A claim no check backs is the defect the level and digest rounds
    closed, one field over.
    """
    retained, rejecting = _dip_pair()
    assert retained.reference_family == "standard_normal"

    with pytest.raises(ValueError, match="never draws"):
        dataclasses.replace(rejecting, reference_family="uniform")
    with pytest.raises(ValueError, match="never draws"):
        dataclasses.replace(rejecting, reference_family="")


def test_dip_result_cannot_pair_a_foreign_note_with_its_family() -> None:
    """The note is a consequence of the family it labels, not free text.

    The disclosure is what makes the family usable, so a record that names the
    null it drew and describes another is worse than one that says nothing: it
    reports N(0,1) calibration while steering the reader away from uniform
    critical values, or the reverse. The pair is registered together, so neither
    half can move alone.
    """
    _, rejecting = _dip_pair()
    assert "n(0,1)" in rejecting.reference_note.lower()

    with pytest.raises(ValueError, match="reference_note must be"):
        dataclasses.replace(
            rejecting,
            reference_note="Calibrated against Hartigan's uniform null.",
        )


def test_gmm_result_cannot_be_hand_built_against_its_own_bic() -> None:
    """DbC: ``bic_favors_h1`` is an arithmetic consequence, not a free field."""
    record = cfi.screen_h0_vs_h1_gmm_bic(_bimodal(seed=13, n_each=80, sep=3.0))
    assert record.bic_favors_h1 and record.delta_bic > 0.0

    with pytest.raises(ValueError, match="delta_bic must be"):
        dataclasses.replace(record, bic_h0=record.bic_h0 + 1.0)
    with pytest.raises(ValueError, match="bic_favors_h1 must recompute"):
        dataclasses.replace(record, bic_favors_h1=False)


def test_gmm_result_cannot_publish_a_separation_it_did_not_fit() -> None:
    """DbC: ``effect_size_d`` is a consequence of the fitted components, not a free float.

    The previous round bound ``seed`` and ``max_iter`` to this record because the
    width of the fitted separation is what they determine, and
    :func:`estimate_screen_cluster_power` turns ``effect_size_d`` into a published
    power statement -- yet nothing on the record ever read the field. Measured on
    this fixture: the stored components give d = 14.6854, republishing the field at
    its own default 0.0 moves the composed power from 1.000000 to 0.050000, and d =
    99.0 re-saturates it for a separation no component pair holds. So the screen
    could publish a sensitivity its own fit never supported, which is the level,
    digest and reference-round defect one field further along (#16013).
    """
    record = cfi.screen_h0_vs_h1_gmm_bic(_bimodal(seed=13, n_each=80, sep=3.0))
    means, stds = record.component_means, record.component_stds
    pooled = math.sqrt((stds[0] ** 2 + stds[1] ** 2) / 2.0)
    assert record.effect_size_d == pytest.approx(abs(means[1] - means[0]) / pooled)

    with pytest.raises(ValueError, match="effect_size_d must recompute"):
        dataclasses.replace(record, effect_size_d=0.0)
    with pytest.raises(ValueError, match="effect_size_d must recompute"):
        dataclasses.replace(record, effect_size_d=99.0)
    # Squaring removes the sign, so a negative scale survives the separation
    # check above while naming a density this module cannot even evaluate
    # (``_gauss_lpdf`` takes ``log(sd)``), and the factory only ever emits
    # ``sqrt(variance)``.
    with pytest.raises(ValueError, match="component_stds"):
        dataclasses.replace(record, component_stds=(-stds[0], -stds[1]))
    # Non-vacuous: the value re-derived from the record's own components is
    # accepted, so the refusals above are the mismatch and not the magnitude.
    honest = dataclasses.replace(
        record, effect_size_d=abs(means[1] - means[0]) / pooled
    )
    assert honest.effect_size_d == pytest.approx(record.effect_size_d)


def test_gmm_result_cannot_publish_a_mixture_the_fit_could_not_produce() -> None:
    """DbC: the weight pair is a probability mixture, not three free floats.

    ``delta_bic`` scores a five-parameter H1 against a two-parameter H0 through
    :func:`_run_em`, which clips every weight into ``[1e-6, 1 - 1e-6]`` and
    renormalises the pair to 1.0 -- the sibling suite asserts that sum on honest
    output. Nothing on the record ever read it: measured on this fixture,
    ``(2.0, -1.0)``, a one-element ``(0.5,)``, the three-element ``(0.5, 0.5, 0.5)``
    and the unnormalised ``(0.3, 0.3)`` were each accepted, as were ``n_samples`` of
    3 (below the four residuals the screen refuses) and ``max_iter=0``, which the
    factory raises on. The record could therefore certify a BIC difference for a
    density this module cannot evaluate, exactly as the negative ``component_stds``
    round did one field earlier.
    """
    record = cfi.screen_h0_vs_h1_gmm_bic(_bimodal(seed=13, n_each=80, sep=3.0))
    assert sum(record.component_weights) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="component_weights"):
        dataclasses.replace(record, component_weights=(2.0, -1.0))
    # Three weights that are positive and already sum to 1.0, so only the arity
    # clause can refuse them -- the screen fits a two-component H1 and scores its
    # BIC penalty on exactly that parameter count.
    with pytest.raises(ValueError, match="component_weights"):
        dataclasses.replace(record, component_weights=(0.4, 0.4, 0.2))
    # Two positive weights that do not sum to 1: only normalisation refuses this.
    with pytest.raises(ValueError, match="component_weights"):
        dataclasses.replace(record, component_weights=(0.3, 0.3))
    with pytest.raises(ValueError, match="n_samples"):
        dataclasses.replace(record, n_samples=3)
    with pytest.raises(ValueError, match="max_iter"):
        dataclasses.replace(record, max_iter=0)
    # Non-vacuous: a legal mixture at the screen's own input minimum is accepted.
    assert dataclasses.replace(
        record, component_weights=(0.5, 0.5)
    ).component_weights == (0.5, 0.5)


def test_power_estimate_cannot_be_hand_built_at_a_shopped_target() -> None:
    """``power_target`` left the inline literal and became a recorded budget.

    Recording it only means something if the published estimate cannot carry a
    different one: ``delta_min`` is solved against ``power_target``, so an
    estimate restamped at 0.999 advertises a design that was never priced.
    """
    est = cfi.estimate_golfer_cluster_power(20, 10, 0.25, 0.5)
    assert (est.alpha, est.power_target) == (
        pytest.approx(0.05),
        pytest.approx(0.80),
    )
    with pytest.raises(ValueError, match="preregistered"):
        dataclasses.replace(est, power_target=0.999)
    with pytest.raises(ValueError, match="preregistered"):
        dataclasses.replace(est, alpha=0.40)


def test_power_estimate_cannot_publish_numbers_its_design_denies() -> None:
    """DbC: the budgets are only half of what this record has to re-derive.

    Binding ``alpha`` and ``power_target`` still left every headline output of the
    estimate free: ``power``, ``delta_min``, the effective sample size they are
    solved on, and the design effect behind that. Measured on a 20-golfer,
    10-trial, ICC 0.25 design at d = 0.5 -- whose own arithmetic gives 0.975139 --
    a record republished at ``power=0.999`` was accepted, and is precisely the
    number a report prints; ``n_effective=1e9`` rescales ``delta_min`` without
    touching the cohort. An ICC of 5.0 reproduces its own design effect, so the
    range is a premise of its own and not something the recompute can infer.
    """
    est = cfi.estimate_golfer_cluster_power(20, 10, 0.25, 0.5)
    assert est.power == pytest.approx(0.9751396343220246)
    assert est.design_effect == pytest.approx(3.25)
    assert est.n_effective == pytest.approx(200.0 / 3.25)

    with pytest.raises(ValueError, match="power must recompute"):
        dataclasses.replace(est, power=0.999)
    with pytest.raises(ValueError, match="delta_min must recompute"):
        dataclasses.replace(est, delta_min=10.0)
    with pytest.raises(ValueError, match="n_effective must be"):
        dataclasses.replace(est, n_effective=1e9)
    with pytest.raises(ValueError, match="design_effect must be"):
        dataclasses.replace(est, design_effect=0.001)
    with pytest.raises(ValueError, match="n_total must be"):
        dataclasses.replace(est, n_total=7)
    # Each of these reproduces every downstream figure consistently, so only a
    # premise check refuses them: an ICC is a correlation and a non-centrality
    # built from a squared effect size cannot be negative.
    with pytest.raises(ValueError, match="cluster design"):
        dataclasses.replace(est, icc=5.0)
    with pytest.raises(ValueError, match="cluster design"):
        dataclasses.replace(est, noncentrality=-1.0)
    with pytest.raises(ValueError, match="cluster design"):
        dataclasses.replace(est, n_golfers=1)
    # Non-vacuous: the factory's own record satisfies every bound above.
    assert cfi.estimate_golfer_cluster_power(20, 10, 0.25, 0.5) == est


def test_concordance_result_requires_a_lock_and_a_recomputable_kappa() -> None:
    """Post-lock concordance must name its lock and re-derive its own kappa.

    :class:`Wp3AnalysisLock` refuses an empty ``lock_ref`` and
    ``compute_post_lock_concordance`` returns ``None`` kappa for a degenerate
    expected agreement, yet the result both flow into accepted either. A
    concordance record could therefore be published with no lock behind it --
    the exact self-asserted flag review item 5 removed from the signature -- or
    with the zero-information ``1.00`` the ``None`` was introduced to avoid.
    """
    probs = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.9, 0.3, 0.2])
    labels = [1, 1, 0, 0, 0, 1, 1, 0]
    lock = cfi.Wp3AnalysisLock("issue-16010-lock", "2026-11-29T00:00:00Z")
    record = cfi.compute_post_lock_concordance(probs, labels, lock=lock)
    assert record.lock_ref == "issue-16010-lock"
    assert record.cohens_kappa == pytest.approx(0.50)

    with pytest.raises(ValueError, match="lock_ref"):
        dataclasses.replace(record, lock_ref="")
    with pytest.raises(ValueError, match="cohens_kappa must recompute"):
        dataclasses.replace(record, cohens_kappa=0.99)
    # Sum mismatch only: (tp + tn) / n_samples still reproduces the recorded
    # agreement rate, so this refusal can only come from the counts bound.
    with pytest.raises(ValueError, match="non-negative and sum"):
        dataclasses.replace(record, fp=2)
    with pytest.raises(ValueError, match="agreement_rate must be"):
        dataclasses.replace(record, agreement_rate=0.5)


def _holm(
    adjusted: dict[str, float],
    rejected: tuple[str, ...],
    raw_p: dict[str, float] | None = None,
) -> cfi.HolmFamilyVerdict:
    """Hand-build a family verdict exactly as a caller who skips the factory would."""
    return cfi.HolmFamilyVerdict(
        rejected=rejected,
        adjusted_p=adjusted,
        alpha=0.05,
        family_size=len(adjusted),
        plan_digest=cfi.WP3_PLAN_DIGEST,
        raw_p=raw_p or {},
    )


def test_holm_verdict_cannot_publish_a_non_probability_adjusted_p() -> None:
    """DbC: the family verdict is the artifact the multiplicity control ships.

    :func:`holm_reject_family` refuses a submitted p outside ``[0, 1]`` and caps
    every adjusted value with ``min(1.0, running)``, so the verdict it returns can
    only ever hold probabilities -- yet nothing on the record read them. Measured at
    this head on the review's own four numbers: replaying the registered names at
    ``-0.5``/``-0.2`` published ``rejected=('dip', 'heldout_elpd')``, a second
    rejection the plan prices at an adjusted ``0.06``, because re-deriving the set is
    self-consistent at any value however impossible. ``3.0`` was accepted beside it,
    and a ``nan`` silently dropped its screen from ``rejected`` rather than being
    refused. This is the consumer-versus-artifact gap the dip record closed for its
    own p-value one round earlier, on the one artifact that carries the family claim
    (#16013).
    """
    truth = cfi.holm_reject_family(
        {
            "dip": 0.001,
            "heldout_elpd": 0.02,
            "gmm_bic": 0.30,
            "concordance": 0.44,
        }
    )
    assert truth.rejected == ("dip",)
    assert all(0.0 <= adj <= 1.0 for adj in truth.adjusted_p.values())

    with pytest.raises(ValueError, match="adjusted_p must be"):
        _holm(
            {"dip": -0.5, "heldout_elpd": -0.2, "gmm_bic": 0.3, "concordance": 0.44},
            ("dip", "heldout_elpd"),
        )
    with pytest.raises(ValueError, match="adjusted_p must be"):
        _holm(
            {"dip": 0.004, "heldout_elpd": 3.0, "gmm_bic": 6.0, "concordance": 9.0},
            ("dip",),
        )
    # The nan case leaves the recompute honest (nan <= alpha is False, so the
    # screen is simply absent from `rejected`), which is how it was accepted: only
    # a domain bound refuses it.
    with pytest.raises(ValueError, match="adjusted_p must be"):
        _holm(
            {
                "dip": float("nan"),
                "heldout_elpd": 0.06,
                "gmm_bic": 0.6,
                "concordance": 0.6,
            },
            (),
        )
    # Non-vacuous: the factory's own verdict still builds unchanged under the bound.
    assert _holm(dict(truth.adjusted_p), truth.rejected, dict(truth.raw_p)) == truth


def test_holm_verdict_cannot_widen_the_registered_family() -> None:
    """Membership was closed in one direction only, and on the way in.

    ``_missing_registered_screens`` refuses a withheld screen because the Holm bound
    ``(m - rank) * p`` shrinks with ``m``, but the record never refused the reverse:
    measured here a fifth name was accepted at ``family_size=5`` and led the
    published ``rejected`` tuple. A verdict could therefore claim multiplicity
    control over a family the plan never registered and publish a rejection for a
    screen no WP-3 residual produced, while ``family_size`` stopped meaning the
    registered four. :func:`holm_reject_family` refuses that same name with "not in
    WP3_SCREEN_FAMILY"; the artifact a report publishes sits upstream of it, which is
    the route the level and digest rounds sealed (#16013).
    """
    with pytest.raises(ValueError, match="not in"):
        _holm(
            {
                "dip": 0.004,
                "heldout_elpd": 0.06,
                "gmm_bic": 0.6,
                "concordance": 0.6,
                "posthoc_look": 0.001,
            },
            ("posthoc_look", "dip"),
        )
    # Non-vacuous: the same numbers over only registered screens still build.
    assert (
        cfi.holm_reject_family(
            {
                "dip": 0.001,
                "heldout_elpd": 0.02,
                "gmm_bic": 0.30,
                "concordance": 0.44,
            }
        ).family_size
        == 4
    )


def test_screen_records_cannot_publish_a_non_finite_premise() -> None:
    """DbC: every figure these screens print is finite arithmetic on finite input.

    ``_finite_1d`` refuses a non-finite residual array and every emitted figure is a
    finite float, so ``inf`` here is not an extreme value but one the producing code
    cannot return -- and no record bounded it. Measured on this suite's own fixtures:
    ``component_means=(0.0, inf)`` published ``effect_size_d=inf``, the figure
    :func:`estimate_screen_cluster_power` turns into a power statement;
    ``component_stds=(inf, inf)`` was accepted beside the BIC difference those
    densities scored; ``bic_h0=inf`` certified ``bic_favors_h1=True`` on
    ``inf - 414.34``, which its own recompute cannot see; ``elpd_h1=inf`` published
    ``replicates_h1=True`` at ``z_score=inf``; and an infinite ``trials_per_golfer``
    reached :func:`round` and escaped the power record as ``OverflowError`` rather
    than the refusal every other premise gets (#16013).
    """
    gmm = cfi.screen_h0_vs_h1_gmm_bic(_bimodal(seed=13, n_each=80, sep=3.0))
    assert math.isfinite(gmm.bic_h0) and math.isfinite(gmm.effect_size_d)

    with pytest.raises(ValueError, match="bic_h0 must be a finite"):
        dataclasses.replace(
            gmm, bic_h0=float("inf"), delta_bic=float("inf"), bic_favors_h1=True
        )
    with pytest.raises(ValueError, match="bic_h1 must be a finite"):
        dataclasses.replace(
            gmm, bic_h1=float("inf"), delta_bic=float("-inf"), bic_favors_h1=False
        )
    with pytest.raises(ValueError, match="component_means"):
        dataclasses.replace(
            gmm, component_means=(0.0, float("inf")), effect_size_d=float("inf")
        )
    with pytest.raises(ValueError, match="component_stds"):
        dataclasses.replace(
            gmm, component_stds=(float("inf"), float("inf")), effect_size_d=0.0
        )
    # Non-vacuous: the screen's own fit satisfies every bound above.
    assert cfi.screen_h0_vs_h1_gmm_bic(_bimodal(seed=13, n_each=80, sep=3.0)) == gmm

    elpd = _elpd_replicating()
    assert elpd.replicates_h1 and math.isfinite(elpd.delta_elpd)
    with pytest.raises(ValueError, match="elpd_h1 must be a finite"):
        dataclasses.replace(
            elpd,
            elpd_h1=float("inf"),
            delta_elpd=float("inf"),
            z_score=float("inf"),
            replicates_h1=True,
        )
    with pytest.raises(ValueError, match="elpd_h0 must be a finite"):
        dataclasses.replace(
            elpd,
            elpd_h0=float("-inf"),
            delta_elpd=float("inf"),
            z_score=float("inf"),
            replicates_h1=True,
        )

    est = cfi.estimate_golfer_cluster_power(20, 10, 0.25, 0.5)
    with pytest.raises(ValueError, match="cluster design"):
        dataclasses.replace(est, trials_per_golfer=float("inf"))
    with pytest.raises(ValueError, match="cluster design"):
        cfi.estimate_golfer_cluster_power(20, float("inf"), 0.25, 0.5)
    # Non-vacuous: the finite trial count the factory used still builds both ways.
    assert cfi.estimate_golfer_cluster_power(20, 10, 0.25, 0.5) == est


def test_screen_records_cannot_attest_a_seed_they_cannot_run() -> None:
    """DbC: the reproduction field must be a seed the Monte Carlo call accepts.

    ``seed`` travels on these records precisely so a published draw can be re-run --
    the round that added it says the seed "fixes which null was drawn against the
    statistic" -- and every factory hands it straight to
    :func:`numpy.random.default_rng`. Measured at head ``f279270a02ea`` through all
    three producers: ``screen_h0_vs_h1_gmm_bic(bi, seed=-1)`` raises
    ``ValueError: expected non-negative integer`` and ``seed=42.0`` raises
    ``TypeError: SeedSequence expects int or sequence of ints``, and
    :func:`hartigan_dip_screen` and :func:`evaluate_heldout_elpd` refuse the same two.
    Nothing on the records read the field, so one could attest "reproduce me with this
    seed" for a seed that yields no stream at all -- and ``seed=None`` built too, which
    ``default_rng`` silently reads as *fresh entropy*, the one value that makes the
    field's entire purpose false. This is the claim-without-a-check class the level,
    digest, finite-premise and reference-null rounds each closed one field earlier
    (#16013).
    """
    bi = _bimodal(seed=13, n_each=80, sep=3.0)
    gmm = cfi.screen_h0_vs_h1_gmm_bic(bi, seed=42)
    dip = _dip_pair()[1]
    elpd = _elpd_replicating()
    assert gmm.seed == dip.seed == elpd.seed == 42

    for record in (gmm, dip, elpd):
        for unusable in (-1, -(10**6), 42.0, None, "42"):
            with pytest.raises(ValueError, match="default_rng"):
                dataclasses.replace(record, seed=unusable)

    # Non-vacuous, and it pins the bound to the producer rather than to a type rule
    # the module does not itself follow: ``default_rng(True)`` *is* a stream and the
    # factory really returns a record carrying ``seed=True``, so a guard that refused
    # bools would make the artifact stricter than the call that built it -- which is
    # the one thing these rounds must never do.
    assert cfi.screen_h0_vs_h1_gmm_bic(bi, seed=True).seed is True
    # ``np.int64`` opens the same generator, so an int-like count from an array
    # operation stays legal on the record the factory builds with it.
    assert cfi.screen_h0_vs_h1_gmm_bic(bi, seed=np.int64(7)).seed == 7
    assert dataclasses.replace(gmm) == gmm
