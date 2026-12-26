"""Standalone schema, hygiene, and distinctness tests for flagship golfer configs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
SWING_DIR = ROOT / "src/config/necromatcher_swings"
APP_DIR = ROOT / "src/config/necromatcher_appearances"
SLUGS = ("bobby_jones", "tiger_woods")
FORBIDDEN_TOKENS = ("footage", "historic", "photo", "reference", "screenshot")


@pytest.mark.parametrize("slug", SLUGS)
def test_flagship_configs_valid_and_hygienic(slug: str) -> None:
    sp, ap = SWING_DIR / f"{slug}.json", APP_DIR / f"{slug}.json"
    assert sp.is_file() and ap.is_file()
    for p in (sp, ap):
        assert not any(tok in p.name.lower() for tok in FORBIDDEN_TOKENS)
    s, a = json.loads(sp.read_text()), json.loads(ap.read_text())
    assert s["golfer_slug"] == a["golfer_slug"] == slug
    assert s["evidence_tier"] in {"video-fitted", "biomechanics-calibrated", "hybrid"}
    assert s["timing_uncertainty_ms"] > 0 and s["unscored_observables"]
    assert 0.9 <= s["stance_width_shoulder_ratio"] <= 1.65
    assert s["backswing_duration_s"] > s["downswing_duration_s"] > 0
    assert len(s["reference_benchmarks"]) >= 4
    assert a["body_attire"] and a["club_id"] and a["club_finish"]


def test_flagships_have_distinct_signature_biomechanics() -> None:
    bj = json.loads((SWING_DIR / "bobby_jones.json").read_text())
    tw = json.loads((SWING_DIR / "tiger_woods.json").read_text())
    assert bj["lead_heel_lift_top_m"] >= 0.05 and tw["lead_heel_lift_top_m"] <= 0.01
    assert tw["stance_width_shoulder_ratio"] - bj["stance_width_shoulder_ratio"] >= 0.20
    assert (tw["thorax_turn_top_deg"] - tw["pelvis_turn_top_deg"]) - (
        bj["thorax_turn_top_deg"] - bj["pelvis_turn_top_deg"]
    ) >= 20.0
    assert bj["backswing_duration_s"] / bj["downswing_duration_s"] > (
        tw["backswing_duration_s"] / tw["downswing_duration_s"]
    )
    assert bj["club_id"] != tw["club_id"]
