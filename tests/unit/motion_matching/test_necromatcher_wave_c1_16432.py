"""Standalone schema, hygiene, and distinctness tests for Wave C1 golfers (#16432)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
SWING_DIR = ROOT / "src/config/necromatcher_swings"
APP_DIR = ROOT / "src/config/necromatcher_appearances"
SLUGS = ("rory_mcilroy", "jon_rahm")
FORBIDDEN_TOKENS = ("footage", "historic", "photo", "reference", "screenshot")
REQUIRED_BENCHMARKS = {
    "stance_width_shoulder_ratio",
    "tempo_ratio",
    "x_factor_deg",
    "lead_heel_lift_top_mm",
    "pelvis_turn_top_deg",
    "thorax_turn_top_deg",
}


@pytest.mark.parametrize("slug", SLUGS)
def test_wave_c1_configs_valid_and_hygienic(slug: str) -> None:
    sp, ap = SWING_DIR / f"{slug}.json", APP_DIR / f"{slug}.json"
    assert sp.is_file() and ap.is_file()
    for p in (sp, ap):
        assert not any(tok in p.name.lower() for tok in FORBIDDEN_TOKENS)
    s, a = json.loads(sp.read_text()), json.loads(ap.read_text())
    assert s["golfer_slug"] == a["golfer_slug"] == slug
    assert s["wave"] == 3 and s["era"] == "Modern Tour"
    assert s["club_id"] == a["club_id"] == "modern_tour_driver"
    assert s["evidence_tier"] in {"video-fitted", "biomechanics-calibrated", "hybrid"}
    assert s["timing_uncertainty_ms"] > 0 and s["unscored_observables"] and s["sources"]
    assert s["address_hold_s"] == 0.04 and s["dt_s"] == 0.004
    assert s["scapula_relax_offset_rad"] == -0.03
    assert 0.01 <= s["transition_pause_s"] <= 0.03
    assert 0.9 <= s["stance_width_shoulder_ratio"] <= 1.65
    assert s["backswing_duration_s"] > s["downswing_duration_s"] > 0
    rb = s["reference_benchmarks"]
    assert set(rb) == REQUIRED_BENCHMARKS
    assert (
        rb["stance_width_shoulder_ratio"]["target"] == s["stance_width_shoulder_ratio"]
    )
    assert rb["tempo_ratio"]["target"] == pytest.approx(
        s["backswing_duration_s"] / s["downswing_duration_s"], abs=0.01
    )
    assert rb["x_factor_deg"]["target"] == pytest.approx(
        s["thorax_turn_top_deg"] - s["pelvis_turn_top_deg"]
    )
    assert rb["lead_heel_lift_top_mm"]["target"] == pytest.approx(
        s["lead_heel_lift_top_m"] * 1000.0
    )
    assert rb["pelvis_turn_top_deg"]["target"] == s["pelvis_turn_top_deg"]
    assert rb["thorax_turn_top_deg"]["target"] == s["thorax_turn_top_deg"]
    assert a["body_attire"] == "modern_tour_athletic"
    assert a["club_finish"] == "modern_carbon" and a["era_theme"] == "tour"


def test_wave_c1_signature_biomechanics_distinct() -> None:
    rm = json.loads((SWING_DIR / "rory_mcilroy.json").read_text())
    jr = json.loads((SWING_DIR / "jon_rahm.json").read_text())
    jr_app = json.loads((APP_DIR / "jon_rahm.json").read_text())
    assert jr_app["facial_hair"] == "short_beard"
    assert rm["thorax_turn_top_deg"] - jr["thorax_turn_top_deg"] >= 25.0
    assert (rm["thorax_turn_top_deg"] - rm["pelvis_turn_top_deg"]) - (
        jr["thorax_turn_top_deg"] - jr["pelvis_turn_top_deg"]
    ) >= 20.0
    assert jr["lead_wrist_flexion_top_deg"] - rm["lead_wrist_flexion_top_deg"] >= 20.0
    assert rm["backswing_duration_s"] - jr["backswing_duration_s"] >= 0.12
    assert rm["shaft_plane_offset_deg"] - jr["shaft_plane_offset_deg"] >= 10.0
    assert rm["release_rate"] - jr["release_rate"] >= 0.15
