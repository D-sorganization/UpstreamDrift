"""Senteler degraded-regime classifier (SPN-14b, #12770).

Thresholds are caller-declared test values only; no published Senteler
limit is asserted. Tests cover classification, DbC rejection, and the
forged-summary verifier recomputing counts from the raw samples.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, cast

import pytest

from src.engines.physics_engines.opensim.python.spine.spn14b_senteler_regime import (
    SentelerRegimeContractError,
    SentelerRegimeIntegrityError,
    SentelerRegimeThresholds,
    SentelerSample,
    classify_senteler_regime,
    summarize_senteler_regimes,
    verify_senteler_regime_summary,
)

pytestmark = pytest.mark.unit

_THRESHOLDS = SentelerRegimeThresholds(
    extension_onset_deg=10.0, heavy_load_onset_n=2000.0
)


def _samples() -> tuple[SentelerSample, ...]:
    return (
        SentelerSample("L4_L5", extension_deg=-20.0, compression_n=500.0),
        SentelerSample("L4_L5", extension_deg=10.0, compression_n=500.0),
        SentelerSample("L5_S1", extension_deg=5.0, compression_n=2000.0),
        SentelerSample("L5_S1", extension_deg=25.0, compression_n=3000.0),
    )


def test_classify_each_regime_at_and_below_onsets() -> None:
    assert classify_senteler_regime(-20.0, 500.0, _THRESHOLDS).regime == (
        "within_declared_envelope"
    )
    assert classify_senteler_regime(10.0, 500.0, _THRESHOLDS).regime == (
        "extension_degraded"
    )
    assert classify_senteler_regime(5.0, 2000.0, _THRESHOLDS).regime == (
        "heavy_load_degraded"
    )
    both = classify_senteler_regime(25.0, 3000.0, _THRESHOLDS)
    assert both.regime == "extension_and_heavy_load_degraded"
    assert both.in_extension_regime and both.in_heavy_load_regime


def test_summary_counts_fractions_and_first_entry_indexes() -> None:
    summary = summarize_senteler_regimes(_samples(), _THRESHOLDS)
    assert summary.counts == {
        "within_declared_envelope": 1,
        "extension_degraded": 1,
        "heavy_load_degraded": 1,
        "extension_and_heavy_load_degraded": 1,
    }
    assert summary.degraded_fraction == pytest.approx(0.75)
    assert summary.first_extension_index == 1
    assert summary.first_heavy_load_index == 2
    assert summary.levels_in_extension_regime == ("L4_L5", "L5_S1")
    assert summary.levels_in_heavy_load_regime == ("L5_S1",)
    verify_senteler_regime_summary(summary, _samples(), _THRESHOLDS)


def test_forged_summary_is_rejected_by_recomputation() -> None:
    summary = summarize_senteler_regimes(_samples(), _THRESHOLDS)
    forged = replace(
        summary,
        counts={**summary.counts, "within_declared_envelope": 4},
        degraded_fraction=0.0,
    )
    with pytest.raises(SentelerRegimeIntegrityError):
        verify_senteler_regime_summary(forged, _samples(), _THRESHOLDS)


def test_forged_scientific_status_is_rejected() -> None:
    summary = summarize_senteler_regimes(_samples(), _THRESHOLDS)
    forged = replace(summary, scientific_status="qualified")
    with pytest.raises(SentelerRegimeIntegrityError, match="scientific_status"):
        verify_senteler_regime_summary(forged, _samples(), _THRESHOLDS)


@pytest.mark.parametrize(
    "bad",
    [True, math.nan, math.inf, -math.inf, "10", 1 + 2j, None],
)
def test_thresholds_reject_bool_nan_inf_wrong_type(bad: Any) -> None:
    with pytest.raises(SentelerRegimeContractError):
        SentelerRegimeThresholds(
            extension_onset_deg=cast(Any, bad), heavy_load_onset_n=2000.0
        )
    with pytest.raises(SentelerRegimeContractError):
        SentelerRegimeThresholds(
            extension_onset_deg=10.0, heavy_load_onset_n=cast(Any, bad)
        )


def test_numpy_bool_is_rejected_like_python_bool() -> None:
    np = pytest.importorskip("numpy")
    with pytest.raises(SentelerRegimeContractError):
        classify_senteler_regime(
            cast(Any, np.bool_(True)), np.bool_(False), _THRESHOLDS
        )
    with pytest.raises(SentelerRegimeContractError):
        SentelerRegimeThresholds(
            extension_onset_deg=cast(Any, np.bool_(True)), heavy_load_onset_n=2000.0
        )
    with pytest.raises(SentelerRegimeContractError):
        SentelerSample(
            "L4_L5", extension_deg=cast(Any, np.bool_(False)), compression_n=0.0
        )


@pytest.mark.parametrize(
    ("extension", "load"),
    [(180.1, 0.0), (-180.1, 0.0), (0.0, -1.0), (math.nan, 0.0), (0.0, math.inf)],
)
def test_classifier_rejects_out_of_range_samples(extension: float, load: float) -> None:
    with pytest.raises(SentelerRegimeContractError):
        classify_senteler_regime(extension, load, _THRESHOLDS)


def test_threshold_ranges_and_empty_summary_are_refused() -> None:
    with pytest.raises(SentelerRegimeContractError):
        SentelerRegimeThresholds(extension_onset_deg=0.0, heavy_load_onset_n=1.0)
    with pytest.raises(SentelerRegimeContractError):
        SentelerRegimeThresholds(extension_onset_deg=180.1, heavy_load_onset_n=1.0)
    with pytest.raises(SentelerRegimeContractError):
        summarize_senteler_regimes((), _THRESHOLDS)
    with pytest.raises(SentelerRegimeContractError):
        SentelerSample("  ", extension_deg=0.0, compression_n=0.0)
