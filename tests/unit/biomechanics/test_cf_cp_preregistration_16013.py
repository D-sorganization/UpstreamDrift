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

import hashlib
import json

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
