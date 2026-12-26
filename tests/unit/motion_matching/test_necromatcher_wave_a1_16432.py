"""Standalone schema, hygiene, and distinctness tests for Wave A1 golfer configs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
SWING_DIR = ROOT / "src/config/necromatcher_swings"
APP_DIR = ROOT / "src/config/necromatcher_appearances"
SLUGS = ("ben_hogan", "seve_ballesteros", "jack_nicklaus")
FORBIDDEN_TOKENS = ("footage", "historic", "photo", "reference", "screenshot")
REQUIRED_BENCHMARKS = {
    "stance_width_shoulder_ratio",
    "tempo_ratio",
    "x_factor_deg",
    "lead_heel_lift_top_mm",
    "pelvis_turn_top_deg",
    "thorax_turn_top_deg",
}


def _load(slug: str) -> tuple[dict, dict]:
    sp, ap = SWING_DIR / f"{slug}.json", APP_DIR / f"{slug}.json"
    assert sp.is_file() and ap.is_file()
    return json.loads(sp.read_text()), json.loads(ap.read_text())


@pytest.mark.parametrize("slug", SLUGS)
def test_wave_a1_configs_valid_and_hygienic(slug: str) -> None:
    for p in (SWING_DIR / f"{slug}.json", APP_DIR / f"{slug}.json"):
        assert not any(tok in p.name.lower() for tok in FORBIDDEN_TOKENS)
    s, a = _load(slug)
    assert s["golfer_slug"] == a["golfer_slug"] == slug
    assert s["wave"] == 1
    assert s["address_hold_s"] == 0.04 and s["dt_s"] == 0.004
    assert s["scapula_relax_offset_rad"] == -0.03
    assert 0.01 <= s["transition_pause_s"] <= 0.06
    assert s["evidence_tier"] in {"video-fitted", "biomechanics-calibrated", "hybrid"}
    assert s["timing_uncertainty_ms"] > 0 and s["sources"] and s["unscored_observables"]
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
        s["thorax_turn_top_deg"] - s["pelvis_turn_top_deg"], abs=1e-6
    )
    assert rb["lead_heel_lift_top_mm"]["target"] == pytest.approx(
        s["lead_heel_lift_top_m"] * 1000.0, abs=1e-6
    )
    assert rb["pelvis_turn_top_deg"]["target"] == s["pelvis_turn_top_deg"]
    assert rb["thorax_turn_top_deg"]["target"] == s["thorax_turn_top_deg"]
    assert a["body_attire"] and a["club_id"] == s["club_id"] and a["club_finish"]
    assert len(a["shirt_rgb"]) == 3 and len(a["trousers_rgb"]) == 3


def test_wave_a1_signature_distinctness() -> None:
    bh, _ = _load("ben_hogan")
    sb, _ = _load("seve_ballesteros")
    jn, _ = _load("jack_nicklaus")
    assert bh["stance_open_deg"] < 0 and bh["shaft_plane_offset_deg"] <= -15.0
    assert (
        bh["lead_wrist_flexion_top_deg"] >= 20.0
        and bh["release_rate"] < sb["release_rate"]
    )
    assert (
        sb["release_rate"] >= 1.3
        and sb["thorax_turn_top_deg"] > bh["thorax_turn_top_deg"]
    )
    assert (
        jn["trail_elbow_flare_top_deg"] >= 25.0
        and jn["finish_spine_extension_deg"] >= 25.0
    )
    assert jn["lead_heel_lift_top_m"] >= 0.06 and bh["lead_heel_lift_top_m"] <= 0.01
    assert jn["shaft_plane_offset_deg"] - bh["shaft_plane_offset_deg"] >= 30.0
