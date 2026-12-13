"""Output-authority contract for WP-1 preview and WP-2 coaching outputs (#16390)."""

from __future__ import annotations

import pytest

from src.motion_capture.markerless_output_contract import (
    FORBIDDEN_SCOPES,
    MODEL_SCENARIO,
    WP1_PREVIEW,
    WP2_COACHING,
    ModelScenarioClaim,
)

pytestmark = pytest.mark.unit


def test_a_wp1_preview_claim_is_model_scenario_and_non_authoritative() -> None:
    claim = ModelScenarioClaim(WP1_PREVIEW, "quick_preview")
    assert claim.provenance_tag == MODEL_SCENARIO
    assert claim.authoritative is False


@pytest.mark.parametrize(
    "scope", ["ik_seed_pose", "two_d_geometry", "tempo", "within_golfer_trend"]
)
def test_wp2_coaching_claims_allow_only_the_registered_scopes(scope: str) -> None:
    assert ModelScenarioClaim(WP2_COACHING, scope).scope == scope


@pytest.mark.parametrize("scope", sorted(FORBIDDEN_SCOPES))
@pytest.mark.parametrize("pipeline", [WP1_PREVIEW, WP2_COACHING])
def test_absolute_authority_scopes_are_refused(pipeline: str, scope: str) -> None:
    with pytest.raises(Exception, match="authority"):
        ModelScenarioClaim(pipeline, scope)


def test_a_scope_from_the_other_work_package_is_refused() -> None:
    with pytest.raises(Exception, match="scope"):
        ModelScenarioClaim(WP1_PREVIEW, "tempo")


@pytest.mark.parametrize("tag", ["observed", "derived", "model_conditioned", ""])
def test_only_the_model_scenario_badge_is_accepted(tag: str) -> None:
    with pytest.raises(Exception, match="model_scenario"):
        ModelScenarioClaim(WP1_PREVIEW, "quick_preview", provenance_tag=tag)


@pytest.mark.parametrize("authoritative", [True, "false", 1])
def test_a_wp1_wp2_claim_is_never_authoritative(authoritative: object) -> None:
    with pytest.raises(Exception, match="authoritative"):
        ModelScenarioClaim(WP1_PREVIEW, "quick_preview", authoritative=authoritative)


def test_an_unknown_pipeline_is_refused() -> None:
    with pytest.raises(Exception, match="pipeline"):
        ModelScenarioClaim("wp3_multiview", "ik_seed_pose")
