"""Standalone schema, hygiene, and distinctness tests for Wave A2 golfer configs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
SWING_DIR = ROOT / "src/config/necromatcher_swings"
APP_DIR = ROOT / "src/config/necromatcher_appearances"
PRESETS = ROOT / "src/config/player_appearance_presets.json"
SLUGS = ("sam_snead", "byron_nelson")
FORBIDDEN_TOKENS = ("footage", "historic", "photo", "reference", "screenshot")
REQUIRED_BENCHMARKS = {
    "stance_width_shoulder_ratio",
    "tempo_ratio",
    "x_factor_deg",
    "lead_heel_lift_top_mm",
    "pelvis_turn_top_deg",
    "thorax_turn_top_deg",
}
# Tiers a consumer would select as evidence fitted or calibrated against data.
CALIBRATED_TIERS = {"video-fitted", "biomechanics-calibrated"}
SWING_TEXT_KEYS = {"golfer_slug", "display_name", "era", "club_id", "evidence_tier"}
SWING_LIST_KEYS = {"sources", "unscored_observables"}
SWING_NUMBER_KEYS = {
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
APP_TEXT_KEYS = {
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
}
APP_RGB_KEYS = {"shirt_rgb": "polo_white", "trousers_rgb": "trousers_charcoal"}


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    record = dict(pairs)
    assert len(record) == len(pairs), "duplicate JSON key"
    return record


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)


def _load(slug: str) -> tuple[dict, dict]:
    sp, ap = SWING_DIR / f"{slug}.json", APP_DIR / f"{slug}.json"
    assert sp.is_file() and ap.is_file()
    return _read(sp), _read(ap)


@pytest.mark.parametrize("directory", [SWING_DIR, APP_DIR])
def test_file_names_match_unique_player_ids(directory: Path) -> None:
    for path in directory.glob("*.json"):
        if (slug := _read(path)["golfer_slug"]) in SLUGS:
            assert path.stem == slug


@pytest.mark.parametrize("slug", SLUGS)
def test_wave_a2_configs_valid_and_hygienic(slug: str) -> None:
    for p in (SWING_DIR / f"{slug}.json", APP_DIR / f"{slug}.json"):
        assert not any(tok in p.name.lower() for tok in FORBIDDEN_TOKENS)
    s, a = _load(slug)
    assert s["golfer_slug"] == a["golfer_slug"] == slug
    assert s["wave"] == 1
    assert s["address_hold_s"] == 0.04 and s["dt_s"] == 0.004
    assert s["scapula_relax_offset_rad"] == -0.03
    assert 0.01 <= s["transition_pause_s"] <= 0.06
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


def test_wave_a2_signature_distinctness() -> None:
    ss, ss_app = _load("sam_snead")
    bn, bn_app = _load("byron_nelson")
    assert ss["transition_squat_m"] >= 0.05 and bn["transition_squat_m"] <= 0.035
    assert ss["pelvis_turn_top_deg"] - bn["pelvis_turn_top_deg"] >= 15.0
    assert ss["thorax_turn_top_deg"] - bn["thorax_turn_top_deg"] >= 15.0
    assert ss["lead_heel_lift_top_m"] - bn["lead_heel_lift_top_m"] >= 0.035
    assert bn["pelvis_slide_impact_m"] > ss["pelvis_slide_impact_m"]
    assert ss["shaft_plane_offset_deg"] < 0 < bn["shaft_plane_offset_deg"]
    assert ss_app["cap_style"] == "straw_hat" and bn_app["cap_style"] == "none"


@pytest.mark.parametrize("slug", SLUGS)
def test_wave_a2_full_key_set_and_value_types(slug: str) -> None:
    s, a = _load(slug)
    assert set(s) == (
        SWING_TEXT_KEYS | SWING_LIST_KEYS | SWING_NUMBER_KEYS | {"reference_benchmarks"}
    )
    assert set(a) == APP_TEXT_KEYS | set(APP_RGB_KEYS)
    for record, keys in ((s, SWING_TEXT_KEYS), (a, APP_TEXT_KEYS)):
        for key in keys:
            assert isinstance(record[key], str) and record[key].strip(), key
    for key in SWING_LIST_KEYS:
        assert s[key] and all(isinstance(v, str) and v.strip() for v in s[key]), key
    for key in SWING_NUMBER_KEYS:
        assert _is_finite_number(s[key]), key
    for name, benchmark in s["reference_benchmarks"].items():
        assert set(benchmark) == {"target", "uncertainty"}, name
        assert all(_is_finite_number(v) for v in benchmark.values()), name


@pytest.mark.parametrize("slug", SLUGS)
def test_wave_a2_colors_match_player_presets(slug: str) -> None:
    _, a = _load(slug)
    presets = _read(PRESETS)
    materials = presets["players"][slug]["appearance"]["materials"]
    for key, material in APP_RGB_KEYS.items():
        assert a[key] == materials[material]["base_color"][:3], key


@pytest.mark.parametrize("slug", SLUGS)
def test_wave_a2_values_are_labelled_authored_estimates(slug: str) -> None:
    s, _ = _load(slug)
    assert s["sources"][0].startswith("Authored estimate:")
    assert s["evidence_tier"] == "hybrid"
    assert s["sources"][1].startswith("Hybrid combines the classic_persimmon_steel")


def test_wave_a2_estimates_stay_out_of_calibrated_selection() -> None:
    records = [_load(slug)[0] for slug in SLUGS]
    selected = [
        r["golfer_slug"] for r in records if r["evidence_tier"] in CALIBRATED_TIERS
    ]
    assert selected == []
