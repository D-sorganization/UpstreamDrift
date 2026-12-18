"""NSX-95 (#12724): comparison campaign catalogue is data; first campaign is named."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.shared.python.loop_nullspace.strategy_campaign import ComparisonMode
from src.shared.python.loop_nullspace.strategy_campaign_catalogue import (
    CAMPAIGN_CATALOGUE,
    CampaignStatus,
    ComparisonCampaignSpec,
    IMPLEMENTED_STRATEGY_IDS,
    campaign_for,
    export_campaign_catalogue,
    not_evaluated_strategies,
)
from src.shared.python.loop_nullspace.strategy_spec import CATALOGUE, Availability

pytestmark = pytest.mark.unit

_CONFIG = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "config"
    / "nsx_comparison_campaigns.json"
)


def test_first_campaign_is_available_and_lists_implemented_arms_only() -> None:
    first = campaign_for("variability_toy_matched_chs")
    assert first.status is CampaignStatus.AVAILABLE
    assert ComparisonMode.MATCHED_CHS in first.comparison_modes
    assert first.requires_holdout_seeds and first.requires_prior_variants
    assert set(first.strategy_ids) == set(IMPLEMENTED_STRATEGY_IDS)
    assert "S4" not in first.strategy_ids


def test_deferred_campaigns_name_missing_evaluators_not_fake_results() -> None:
    full = CAMPAIGN_CATALOGUE["variability_full_catalogue_matched_chs"]
    assert full.status is CampaignStatus.DEFERRED
    assert "S4" in full.defer_reason and "S10" in full.defer_reason
    muscle = CAMPAIGN_CATALOGUE["muscle_biarticular_matched_effort"]
    assert muscle.status is CampaignStatus.DEFERRED
    assert muscle.strategy_ids == ("S9",)


def test_unknown_campaign_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown campaign"):
        campaign_for("not_a_campaign")


def test_implemented_and_not_evaluated_ids_come_from_the_catalogue() -> None:
    implemented = [e.id.value for e in CATALOGUE.values() if e.availability.implemented]
    assert list(IMPLEMENTED_STRATEGY_IDS) == implemented

    rows = not_evaluated_strategies()
    expected = [
        e for e in CATALOGUE.values() if e.availability is not Availability.IMPLEMENTED
    ]
    assert [r["id"] for r in rows] == [e.id.value for e in expected]
    for row, entry in zip(rows, expected, strict=True):
        assert row["availability"] == entry.availability.value
        assert row["reason"]
    by_id = {r["id"]: r for r in rows}
    assert by_id["S10"]["availability"] == Availability.UNAVAILABLE.value
    assert "ucm_decompose" in by_id["S6"]["reason"]


def test_export_rows_carry_structured_not_evaluated_strategies() -> None:
    for row in export_campaign_catalogue():
        assert [r["id"] for r in row["not_evaluated"]] == [
            r["id"] for r in not_evaluated_strategies()
        ]


def test_an_available_campaign_cannot_claim_an_unevaluated_arm() -> None:
    with pytest.raises(ValueError, match="available campaign"):
        ComparisonCampaignSpec(
            id="bogus_available",
            description="claims S4 although it has no evaluator",
            status=CampaignStatus.AVAILABLE,
            comparison_modes=(ComparisonMode.MATCHED_CHS,),
            requires_holdout_seeds=False,
            requires_prior_variants=False,
            strategy_ids=("S4",),
        )


def test_duplicate_and_unknown_strategy_ids_are_rejected() -> None:
    base = {
        "description": "d",
        "status": CampaignStatus.DEFERRED,
        "comparison_modes": (ComparisonMode.MATCHED_CHS,),
        "requires_holdout_seeds": False,
        "requires_prior_variants": False,
        "defer_reason": "r",
    }
    with pytest.raises(ValueError, match="duplicate"):
        ComparisonCampaignSpec(id="dup", strategy_ids=("S1", "S1"), **base)
    with pytest.raises(ValueError, match="unknown strategy"):
        ComparisonCampaignSpec(id="unk", strategy_ids=("S99",), **base)


def test_committed_campaign_json_matches_python_export() -> None:
    on_disk = json.loads(_CONFIG.read_text(encoding="utf-8"))
    assert on_disk == export_campaign_catalogue()
