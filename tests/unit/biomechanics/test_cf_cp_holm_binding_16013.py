"""Holm verdicts must be the step-down of the raw p-values they publish (#16013).

Exact-head review of PR #16030 at ``fd3e09d4e184``: ``HolmFamilyVerdict``
re-derived ``rejected`` from ``adjusted_p`` but never tied ``adjusted_p`` to any
raw p-value, so a hand-built record could claim all four family-wise rejections
where the step-down over the same screens supports one, and no artifact held the
numbers to recompute it from.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from src.shared.python.biomechanics import cf_cp_inference as cfi
from src.shared.python.biomechanics.cf_cp_holm import holm_step_down

pytestmark = pytest.mark.unit

_RAW = {"dip": 0.001, "heldout_elpd": 0.02, "gmm_bic": 0.30, "concordance": 0.44}


def _verdict(**overrides: Any) -> cfi.HolmFamilyVerdict:
    """Rebuild the factory's own verdict with the named fields replaced."""
    return dataclasses.replace(cfi.holm_reject_family(_RAW), **overrides)


def test_the_factory_publishes_the_raw_p_values_it_adjusted() -> None:
    """The record carries what the correction was computed from."""
    verdict = cfi.holm_reject_family(_RAW)
    assert dict(verdict.raw_p) == _RAW
    assert dict(verdict.adjusted_p) == holm_step_down(_RAW)
    assert verdict.rejected == ("dip",)


def test_the_step_down_matches_the_review_arithmetic() -> None:
    """``max``-monotone ``min(1, (m - rank) * p)`` on the review's four numbers."""
    assert holm_step_down(_RAW) == pytest.approx(
        {"dip": 0.004, "heldout_elpd": 0.06, "gmm_bic": 0.6, "concordance": 0.6}
    )


def test_fabricated_adjusted_p_values_are_refused() -> None:
    """The review's probe: four rejections claimed over one supported."""
    fabricated = dict.fromkeys(_RAW, 0.001)
    with pytest.raises(ValueError, match="step-down"):
        _verdict(rejected=tuple(sorted(_RAW)), adjusted_p=fabricated)


def test_an_unreachable_zero_adjusted_p_is_refused() -> None:
    """An adjusted 0 needs a raw 0, which this record does not carry."""
    adjusted = dict(holm_step_down(_RAW), dip=0.0)
    with pytest.raises(ValueError, match="step-down"):
        _verdict(adjusted_p=adjusted)


def test_a_verdict_without_raw_p_values_is_refused() -> None:
    """Omitting the raw numbers cannot be a way around the binding."""
    with pytest.raises(ValueError, match="raw_p"):
        _verdict(raw_p={})


def test_raw_p_values_must_cover_the_same_screens() -> None:
    raw = {k: v for k, v in _RAW.items() if k != "concordance"}
    with pytest.raises(ValueError, match="raw_p"):
        _verdict(raw_p=raw)


def test_raw_p_values_must_be_probabilities() -> None:
    with pytest.raises(ValueError, match="raw_p"):
        _verdict(raw_p=dict(_RAW, gmm_bic=float("nan")))


def test_the_honest_round_trip_is_accepted() -> None:
    """Non-vacuous: the factory's own record rebuilds unchanged."""
    truth = cfi.holm_reject_family(_RAW)
    assert dataclasses.replace(truth) == truth
