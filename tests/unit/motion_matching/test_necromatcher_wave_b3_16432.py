"""Standalone schema, hygiene, and distinctness tests for Wave B3 golfer configs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
SWING_DIR = ROOT / "src/config/necromatcher_swings"
APP_DIR = ROOT / "src/config/necromatcher_appearances"
SLUGS = ("johnny_miller", "lee_trevino")
FORBIDDEN_TOKENS = ("footage", "historic", "photo", "reference", "screenshot")
REQUIRED_BENCHMARKS = {
    "stance_width_shoulder_ratio",
    "tempo_ratio",
    "x_factor_deg",
    "lead_heel_lift_top_mm",
    "pelvis_turn_top_deg",
    "thorax_turn_top_deg",
}
NUMERIC_SWING_KEYS = frozenset(
    """timing_uncertainty_ms address_hold_s backswing_duration_s transition_pause_s
    downswing_duration_s follow_through_duration_s dt_s stance_width_shoulder_ratio
    stance_open_deg address_spine_tilt_deg address_knee_flex_deg
    scapula_relax_offset_rad arm_extension_bias pelvis_turn_top_deg
    thorax_turn_top_deg lead_heel_lift_top_m transition_squat_m
    pelvis_slide_impact_m hand_height_top_offset_m shaft_plane_offset_deg
    trail_elbow_flare_top_deg lead_wrist_flexion_top_deg downswing_lag_deg
    release_rate finish_pelvis_turn_deg finish_spine_extension_deg
    finish_hand_height_offset_m tee_height_m""".split()  # noqa: SIM905
)
REQUIRED_SWING_KEYS = NUMERIC_SWING_KEYS | {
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


def _unique_keys(pairs: list[tuple[str, object]]) -> dict:
    keys = [key for key, _ in pairs]
    assert len(keys) == len(set(keys)), f"duplicate JSON key in {keys}"
    return dict(pairs)


def _load(slug: str) -> tuple[dict, dict]:
    swing, appearance = (
        json.loads(
            (folder / f"{slug}.json").read_text(encoding="utf-8"),
            object_pairs_hook=_unique_keys,
        )
        for folder in (SWING_DIR, APP_DIR)
    )
    return swing, appearance


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


@pytest.mark.parametrize("slug", SLUGS)
def test_wave_b3_swing_fields_are_complete_finite_numbers(slug: str) -> None:
    swing, _ = _load(slug)
    assert set(swing) == REQUIRED_SWING_KEYS
    for key in NUMERIC_SWING_KEYS:
        assert _is_finite_number(swing[key]), key
    for name, benchmark in swing["reference_benchmarks"].items():
        assert set(benchmark) == {"target", "uncertainty"}, name
        assert all(_is_finite_number(v) for v in benchmark.values()), name
    assert 0.0 <= swing["tee_height_m"] <= 0.1


@pytest.mark.parametrize("slug", SLUGS)
def test_wave_b3_configs_valid_and_hygienic(slug: str) -> None:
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


def test_wave_b3_configs_have_distinct_biomechanics_and_attire() -> None:
    jm, jm_app = _load("johnny_miller")
    lt, lt_app = _load("lee_trevino")
    assert lt["stance_open_deg"] - jm["stance_open_deg"] >= 7.0
    assert jm["shaft_plane_offset_deg"] - lt["shaft_plane_offset_deg"] >= 35.0
    assert jm["lead_heel_lift_top_m"] >= 0.04 and lt["lead_heel_lift_top_m"] == 0.0
    assert jm["pelvis_slide_impact_m"] >= 0.11
    assert jm["finish_hand_height_offset_m"] - lt["finish_hand_height_offset_m"] >= 0.20
    assert jm_app["shirt_rgb"] != lt_app["shirt_rgb"]
    assert lt_app["cap_style"] == "baseball_cap"
