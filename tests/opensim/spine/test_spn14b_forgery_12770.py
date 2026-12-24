"""Forged-record refusals for the SPN-14b table and regime verifier (#12770).

The comparison table and the Senteler regime summary are quotable only
through their verifiers.  These tests pin the fail-closed edges a forged
record must not cross: a table claiming qualified/acceptance status must
not render or write, a verifier must recompute the table note, and the
regime verifier must not let ``bool``/``float`` stand in for the exact
``int`` counts and indexes it recomputes.  All numbers are invented.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest

from src.engines.physics_engines.opensim.python.spine.cross_model_comparison import (
    ComparisonArm,
)
from src.engines.physics_engines.opensim.python.spine.cross_model_table import (
    ComparisonTable,
    ComparisonTableIntegrityError,
    build_comparison_table,
    render_markdown,
    verify_comparison_table,
    write_table_csv,
)
from src.engines.physics_engines.opensim.python.spine.spn14b_senteler_regime import (
    SentelerRegimeIntegrityError,
    SentelerRegimeThresholds,
    SentelerSample,
    summarize_senteler_regimes,
    verify_senteler_regime_summary,
)
from tests.opensim.spine.test_cross_model_table_12770 import (
    _delta,
    _empty_report_pair,
    _pair_report,
)

pytestmark = pytest.mark.unit

_THRESHOLDS = SentelerRegimeThresholds(10.0, 1000.0)


def _legit_table() -> tuple[ComparisonTable, object]:
    report = _pair_report(_empty_report_pair())
    return build_comparison_table(report), report


def test_render_refuses_a_table_claiming_qualified_status() -> None:
    forged = ComparisonTable(
        rows=(), unmatched=(), scientific_status="qualified", is_acceptance=True
    )
    with pytest.raises(ComparisonTableIntegrityError, match="scientific status"):
        render_markdown(forged)


def test_csv_refuses_a_forged_table_and_writes_nothing(tmp_path: Path) -> None:
    forged = ComparisonTable(
        rows=(), unmatched=(), scientific_status="qualified", is_acceptance=False
    )
    target = tmp_path / "forged.csv"
    with pytest.raises(ComparisonTableIntegrityError, match="scientific status"):
        write_table_csv(forged, target)
    assert not target.exists()


def test_verify_refuses_a_forged_note() -> None:
    table, report = _legit_table()
    verify_comparison_table(table, report)  # type: ignore[arg-type]
    with pytest.raises(ComparisonTableIntegrityError, match="note"):
        verify_comparison_table(replace(table, note="forged"), report)  # type: ignore[arg-type]


def test_legit_table_still_renders_and_verifies() -> None:
    table, report = _legit_table()
    assert "Scientific status: unqualified" in render_markdown(table)
    assert _delta().delta == 150.0


def _summary_and_samples() -> tuple[object, list[SentelerSample]]:
    samples = [SentelerSample("L5_S1", extension_deg=20.0, compression_n=2000.0)]
    return summarize_senteler_regimes(samples, _THRESHOLDS), samples


def test_regime_verify_refuses_bool_counts_and_fraction() -> None:
    summary, samples = _summary_and_samples()
    verify_senteler_regime_summary(summary, samples, _THRESHOLDS)  # type: ignore[arg-type]
    forged = replace(
        summary,
        counts={
            "within_declared_envelope": 0,
            "extension_degraded": False,
            "heavy_load_degraded": False,
            "extension_and_heavy_load_degraded": True,
        },
        degraded_fraction=True,
    )
    with pytest.raises(SentelerRegimeIntegrityError, match="counts"):
        verify_senteler_regime_summary(forged, samples, _THRESHOLDS)  # type: ignore[arg-type]


def test_regime_verify_refuses_float_counts_and_bool_indexes() -> None:
    summary, samples = _summary_and_samples()
    forged_counts = replace(
        summary,
        counts={
            "within_declared_envelope": 0.0,
            "extension_degraded": 0.0,
            "heavy_load_degraded": 0.0,
            "extension_and_heavy_load_degraded": 1.0,
        },
    )
    with pytest.raises(SentelerRegimeIntegrityError, match="counts"):
        verify_senteler_regime_summary(forged_counts, samples, _THRESHOLDS)  # type: ignore[arg-type]
    forged_index = replace(summary, first_extension_index=True)
    with pytest.raises(SentelerRegimeIntegrityError, match="first_extension_index"):
        verify_senteler_regime_summary(forged_index, samples, _THRESHOLDS)  # type: ignore[arg-type]


def test_regime_verify_refuses_non_finite_fraction() -> None:
    summary, samples = _summary_and_samples()
    forged = replace(summary, degraded_fraction=math.nan)
    with pytest.raises(SentelerRegimeIntegrityError, match="degraded_fraction"):
        verify_senteler_regime_summary(forged, samples, _THRESHOLDS)  # type: ignore[arg-type]


def test_comparison_arm_rejects_wrong_types() -> None:
    with pytest.raises(TypeError, match="unavailable_reason"):
        ComparisonArm("a", "model-a", True, unavailable_reason=123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="receipt_path"):
        ComparisonArm("a", "model-a", True, receipt_path="receipt.json")  # type: ignore[arg-type]
