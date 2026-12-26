"""Standalone schema, hygiene, and distinctness tests for Wave B2 golfer configs."""

from __future__ import annotations

import json
import math
from itertools import combinations
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
SWING_DIR = ROOT / "src/config/necromatcher_swings"
APP_DIR = ROOT / "src/config/necromatcher_appearances"
SLUGS = ("moe_norman", "george_knudson", "john_schlee")
FORBIDDEN_TOKENS = ("footage", "historic", "photo", "reference", "screenshot")
REQUIRED_BENCHMARKS = {
    "stance_width_shoulder_ratio",
    "tempo_ratio",
    "x_factor_deg",
    "lead_heel_lift_top_mm",
    "pelvis_turn_top_deg",
    "thorax_turn_top_deg",
}
TEXT_SWING_KEYS = {
    "golfer_slug",
    "display_name",
    "era",
    "club_id",
    "evidence_tier",
}
LIST_SWING_KEYS = {"sources", "unscored_observables"}
NUMERIC_SWING_KEYS = {
    "wave",
    "timing_uncertainty_ms",
    "address_hold_s",
    "backswing_duration_s",
    "transition_pause_s",
    "downswing_duration_s",
    "follow_through_duration_s",
    "dt_s",
    "stance_width_shoulder_ratio",
    "stance_open_deg",
    "address_spine_tilt_deg",
    "address_knee_flex_deg",
    "scapula_relax_offset_rad",
    "arm_extension_bias",
    "pelvis_turn_top_deg",
    "thorax_turn_top_deg",
    "lead_heel_lift_top_m",
    "transition_squat_m",
    "pelvis_slide_impact_m",
    "hand_height_top_offset_m",
    "shaft_plane_offset_deg",
    "trail_elbow_flare_top_deg",
    "lead_wrist_flexion_top_deg",
    "downswing_lag_deg",
    "release_rate",
    "finish_pelvis_turn_deg",
    "finish_spine_extension_deg",
    "finish_hand_height_offset_m",
    "tee_height_m",
}
REQUIRED_SWING_KEYS = (
    TEXT_SWING_KEYS | LIST_SWING_KEYS | NUMERIC_SWING_KEYS | {"reference_benchmarks"}
)
REQUIRED_APP_KEYS = {
    "golfer_slug",
    "era_theme",
    "body_attire",
    "club_id",
    "club_finish",
    "glove",
    "cap_style",
    "cap_material",
    "hair_style",
    "shoe_material",
    "shirt_rgb",
    "trousers_rgb",
}


def _load(slug: str) -> tuple[dict, dict]:
    return (
        json.loads((SWING_DIR / f"{slug}.json").read_text()),
        json.loads((APP_DIR / f"{slug}.json").read_text()),
    )


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


@pytest.mark.parametrize("slug", SLUGS)
def test_wave_b2_fields_are_complete_and_typed(slug: str) -> None:
    s, a = _load(slug)
    assert set(s) == REQUIRED_SWING_KEYS
    for key in NUMERIC_SWING_KEYS:
        assert _is_finite_number(s[key]), key
    for key in TEXT_SWING_KEYS:
        assert isinstance(s[key], str) and s[key].strip(), key
    for key in LIST_SWING_KEYS:
        assert s[key] and all(isinstance(v, str) and v.strip() for v in s[key]), key
    for name, bench in s["reference_benchmarks"].items():
        assert set(bench) == {"target", "uncertainty"}, name
        assert all(_is_finite_number(v) for v in bench.values()), name
    for key in set(a) - {"shirt_rgb", "trousers_rgb"}:
        assert isinstance(a[key], str) and a[key].strip(), key
    assert all(map(_is_finite_number, a["shirt_rgb"] + a["trousers_rgb"]))


def test_wave_b2_ids_are_unique_across_directories() -> None:
    for directory in (SWING_DIR, APP_DIR):
        ids = [
            json.loads(p.read_text())["golfer_slug"] for p in directory.glob("*.json")
        ]
        assert len(ids) == len(set(ids)), directory.name


@pytest.mark.parametrize("slug", SLUGS)
def test_wave_b2_configs_valid_and_hygienic(slug: str) -> None:
    sp, ap = SWING_DIR / f"{slug}.json", APP_DIR / f"{slug}.json"
    assert sp.is_file() and ap.is_file()
    for p in (sp, ap):
        assert not any(tok in p.name.lower() for tok in FORBIDDEN_TOKENS)
    s, a = _load(slug)
    assert s["golfer_slug"] == a["golfer_slug"] == slug
    assert s["wave"] == 2 and s["club_id"] == a["club_id"] == "classic_persimmon_steel"
    assert s["address_hold_s"] == pytest.approx(0.04)
    assert s["dt_s"] == pytest.approx(0.004)
    assert s["scapula_relax_offset_rad"] == pytest.approx(-0.03)
    assert 0.01 <= s["transition_pause_s"] <= 0.05
    assert s["evidence_tier"] in {"video-fitted", "biomechanics-calibrated", "hybrid"}
    assert s["timing_uncertainty_ms"] > 0 and s["sources"] and s["unscored_observables"]
    assert 0.9 <= s["stance_width_shoulder_ratio"] <= 1.65
    assert s["backswing_duration_s"] > s["downswing_duration_s"] > 0
    rb = s["reference_benchmarks"]
    assert set(rb) == REQUIRED_BENCHMARKS
    assert rb["stance_width_shoulder_ratio"]["target"] == pytest.approx(
        s["stance_width_shoulder_ratio"]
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
    assert rb["pelvis_turn_top_deg"]["target"] == pytest.approx(
        s["pelvis_turn_top_deg"]
    )
    assert rb["thorax_turn_top_deg"]["target"] == pytest.approx(
        s["thorax_turn_top_deg"]
    )
    assert set(a) == REQUIRED_APP_KEYS
    for rgb_key in ("shirt_rgb", "trousers_rgb"):
        assert len(a[rgb_key]) == 3 and all(0.0 <= c <= 1.0 for c in a[rgb_key])


def test_wave_b2_configs_have_distinct_biomechanics_and_attire() -> None:
    swings = {slug: _load(slug)[0] for slug in SLUGS}
    apps = {slug: _load(slug)[1] for slug in SLUGS}
    for s1, s2 in combinations(SLUGS, 2):
        a, b = swings[s1], swings[s2]
        assert (
            abs(a["stance_width_shoulder_ratio"] - b["stance_width_shoulder_ratio"])
            >= 0.08
        )
        assert abs(a["downswing_lag_deg"] - b["downswing_lag_deg"]) >= 5.0
        assert apps[s1]["shirt_rgb"] != apps[s2]["shirt_rgb"]
    assert swings["moe_norman"]["arm_extension_bias"] >= 0.9
    assert swings["moe_norman"]["downswing_lag_deg"] == 0.0
    assert apps["moe_norman"]["glove"] == "none"
    assert swings["john_schlee"]["lead_wrist_flexion_top_deg"] >= 15.0
    assert (
        swings["george_knudson"]["backswing_duration_s"]
        / swings["george_knudson"]["downswing_duration_s"]
        >= 3.05
    )
