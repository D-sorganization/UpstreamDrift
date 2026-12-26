"""Standalone schema, hygiene, and distinctness tests for Wave C2 golfers (#16432)."""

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
SLUGS = ("dustin_johnson", "sergio_garcia")
FORBIDDEN_TOKENS = ("footage", "historic", "photo", "reference", "screenshot")
UNSCORED_METRICS = {
    "stance_width_shoulder_ratio",
    "tempo_ratio",
    "x_factor_deg",
    "lead_heel_lift_top_mm",
    "pelvis_turn_top_deg",
    "thorax_turn_top_deg",
}


@pytest.mark.parametrize("slug", SLUGS)
def test_wave_c2_configs_valid_and_hygienic(slug: str) -> None:
    sp, ap = SWING_DIR / f"{slug}.json", APP_DIR / f"{slug}.json"
    assert sp.is_file() and ap.is_file()
    for p in (sp, ap):
        assert not any(tok in p.name.lower() for tok in FORBIDDEN_TOKENS)
    s, a = _read(sp), _read(ap)
    assert s["golfer_slug"] == a["golfer_slug"] == slug
    assert s["wave"] == 3 and s["era"] == "Modern Tour"
    assert s["club_id"] == a["club_id"] == "modern_tour_driver"
    assert s["timing_uncertainty_ms"] > 0 and s["unscored_observables"] and s["sources"]
    assert s["address_hold_s"] == 0.04 and s["dt_s"] == 0.004
    assert s["scapula_relax_offset_rad"] == -0.03
    assert 0.01 <= s["transition_pause_s"] <= 0.03
    assert 0.9 <= s["stance_width_shoulder_ratio"] <= 1.65
    assert s["backswing_duration_s"] > s["downswing_duration_s"] > 0
    # Inputs cannot also be independent validation measurements.
    assert s["reference_benchmarks"] == {}
    assert set(s["unscored_observables"]) >= UNSCORED_METRICS
    assert s["evidence_tier"] == "hybrid"
    assert all(isinstance(line, str) and line.strip() for line in s["sources"])
    assert "authored estimates" in s["sources"][0].lower()
    assert a["body_attire"] == "modern_tour_athletic"
    assert a["club_finish"] == "modern_carbon" and a["era_theme"] == "tour"


def test_wave_c2_signature_biomechanics_distinct() -> None:
    dj = json.loads((SWING_DIR / "dustin_johnson.json").read_text())
    sg = json.loads((SWING_DIR / "sergio_garcia.json").read_text())
    sg_app = json.loads((APP_DIR / "sergio_garcia.json").read_text())
    assert sg_app["cap_style"] == "none" and sg_app["hair_style"] == "short_crop"
    assert dj["lead_wrist_flexion_top_deg"] - sg["lead_wrist_flexion_top_deg"] >= 10.0
    assert sg["transition_squat_m"] - dj["transition_squat_m"] >= 0.025
    assert dj["shaft_plane_offset_deg"] - sg["shaft_plane_offset_deg"] >= 20.0
    assert sg["downswing_lag_deg"] - dj["downswing_lag_deg"] >= 4.0
    assert dj["arm_extension_bias"] - sg["arm_extension_bias"] >= 0.3


NUMERIC_FIELDS = {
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


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    record = dict(pairs)
    assert len(record) == len(pairs), "duplicate JSON key"
    return record


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)


@pytest.mark.parametrize("directory", [SWING_DIR, APP_DIR])
def test_file_names_match_unique_player_ids(directory: Path) -> None:
    for path in directory.glob("*.json"):
        if (slug := _read(path)["golfer_slug"]) in SLUGS:
            assert path.stem == slug


@pytest.mark.parametrize("slug", SLUGS)
def test_estimate_fields_and_appearance_catalogue(slug: str) -> None:
    swing = _read(SWING_DIR / f"{slug}.json")
    assert set(swing) == NUMERIC_FIELDS | {
        "golfer_slug",
        "display_name",
        "wave",
        "era",
        "club_id",
        "evidence_tier",
        "sources",
        "unscored_observables",
        "reference_benchmarks",
    }
    for key in NUMERIC_FIELDS:
        value = swing[key]
        assert type(value) in (int, float) and math.isfinite(value), key
    assert swing["follow_through_duration_s"] > 0
    assert 0 <= swing["tee_height_m"] <= 0.1
    assert isinstance(swing["era"], str) and swing["era"].strip()
    player = _read(ROOT / "src/config/player_appearance_presets.json")["players"][slug]
    assert swing["display_name"] == player["display_name"]
    canonical = player["appearance"]
    appearance = _read(APP_DIR / f"{slug}.json")
    assert appearance["glove"] == "lead"
    assert appearance["era_theme"] == "tour"
    assert appearance["shoe_material"] in {"shoe_leather", "shoe_white"}
    for key in ("cap_style", "cap_material", "hair_style", "facial_hair"):
        assert appearance.get(key) == canonical["head"].get(key)
    for key, material in (
        ("shirt_rgb", "polo_white"),
        ("trousers_rgb", "trousers_charcoal"),
    ):
        rgb = appearance[key]
        assert len(rgb) == 3
        assert all(type(c) in (int, float) and 0 <= c <= 1 for c in rgb)
        if material in canonical["materials"]:
            assert rgb == canonical["materials"][material]["base_color"][:3]
