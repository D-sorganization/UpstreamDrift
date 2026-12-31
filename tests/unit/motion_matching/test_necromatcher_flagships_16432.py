"""Standalone schema, hygiene, and distinctness tests for flagship golfer configs."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.shared.python.motion_matching import golfer_swing_schema as gss

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
SWING_DIR = ROOT / "src/config/necromatcher_swings"
APP_DIR = ROOT / "src/config/necromatcher_appearances"
PRESETS = ROOT / "src/config/player_appearance_presets.json"
SLUGS = ("bobby_jones", "tiger_woods")
FORBIDDEN_TOKENS = ("footage", "historic", "photo", "reference", "screenshot")
UNSCORED_METRICS = {
    "stance_width_shoulder_ratio",
    "tempo_ratio",
    "x_factor_deg",
    "lead_heel_lift_top_mm",
    "pelvis_turn_top_deg",
    "thorax_turn_top_deg",
}
SWING_TEXT_KEYS = {"golfer_slug", "display_name", "era", "club_id", "evidence_tier"}
SWING_LIST_KEYS = {"sources", "unscored_observables"}
SWING_NUMBER_KEYS = {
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
APP_RGB_KEYS = {"shirt_rgb": "polo_white", "trousers_rgb": "trousers_charcoal"}
# Values the player catalogue does not define. The club finish follows the
# record's club_id, so it departs from the catalogue's generic satin_steel.
PERIOD_STYLING = {
    "bobby_jones": {
        "era_theme": "classic_1920s",
        "body_attire": "classic_1920s_knickers",
        "club_id": "hickory_persimmon_1920s",
        "club_finish": "wood_hickory",
        "shoe_material": "shoe_oxford_twotone",
    },
    "tiger_woods": {
        "era_theme": "tour",
        "body_attire": "sunday_red_2000",
        "club_id": "titleist_975d_x100",
        "club_finish": "titanium_975d",
        "shoe_material": "shoe_leather",
    },
}
HEAD_KEYS = {"cap_style", "cap_material", "hair_style"}


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    record = dict(pairs)
    assert len(record) == len(pairs), "duplicate JSON key"
    return record


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)


def _load(slug: str) -> tuple[dict[str, Any], dict[str, Any]]:
    return _read(SWING_DIR / f"{slug}.json"), _read(APP_DIR / f"{slug}.json")


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)  # type: ignore[arg-type]


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_list_of(value: object, valid: Callable[[object], bool]) -> bool:
    # A JSON object also iterates, over its keys, so check the container first.
    return isinstance(value, list) and bool(value) and all(valid(v) for v in value)


@pytest.mark.parametrize("directory", [SWING_DIR, APP_DIR])
def test_file_names_match_unique_player_ids(directory: Path) -> None:
    paths = sorted(directory.glob("*.json"))
    assert {p.stem for p in paths} >= set(SLUGS)
    for path in paths:
        assert _read(path)["golfer_slug"] == path.stem


@pytest.mark.parametrize("slug", SLUGS)
def test_flagship_swing_schema_is_exact_and_finite(slug: str) -> None:
    assert not any(tok in slug for tok in FORBIDDEN_TOKENS)
    s, _ = _load(slug)
    assert set(s) == (
        SWING_TEXT_KEYS
        | SWING_LIST_KEYS
        | SWING_NUMBER_KEYS
        | {"wave", "reference_benchmarks"}
    )
    assert type(s["wave"]) is int and s["wave"] == 0
    for key in SWING_TEXT_KEYS:
        assert _is_text(s[key]), key
    for key in SWING_LIST_KEYS:
        assert _is_list_of(s[key], _is_text), key
    for key in SWING_NUMBER_KEYS:
        assert _is_finite_number(s[key]), key
    assert s["timing_uncertainty_ms"] > 0
    assert 0.9 <= s["stance_width_shoulder_ratio"] <= 1.65
    assert s["backswing_duration_s"] > s["downswing_duration_s"] > 0
    assert s["follow_through_duration_s"] > 0 and s["dt_s"] > 0
    assert 0 <= s["tee_height_m"] <= 0.1


@pytest.mark.parametrize("slug", SLUGS)
def test_flagship_swings_are_labelled_authored_estimates(slug: str) -> None:
    s, _ = _load(slug)
    assert "authored estimates" in s["sources"][0].lower()
    # Never selectable as calibrated, hybrid or video-fitted evidence.
    assert s["evidence_tier"] == "authored-estimate"
    # Inputs cannot also be independent validation measurements.
    assert s["reference_benchmarks"] == {}
    assert set(s["unscored_observables"]) >= UNSCORED_METRICS


@pytest.mark.parametrize("slug", SLUGS)
def test_flagship_render_record_carries_the_authored_note(slug: str) -> None:
    pytest.importorskip("cv2")
    pytest.importorskip("mujoco")
    from scripts import render_necromatcher_matched_swing as render

    profile = gss.load_golfer_swing_profile(slug)
    replay: Any = SimpleNamespace(
        keyframes={"top": 1}, dt_s=profile.dt_s, trajectory_sha256="ab"
    )
    record = render.swing_record(profile, replay)
    assert record.get("evidence_note") == gss.AUTHORED_ESTIMATE_NOTE


@pytest.mark.parametrize("slug", SLUGS)
def test_flagship_appearance_matches_player_catalogue(slug: str) -> None:
    s, a = _load(slug)
    player = _read(PRESETS)["players"][slug]
    canonical = player["appearance"]
    styling = PERIOD_STYLING[slug]
    assert s["display_name"] == player["display_name"]
    assert set(a) == (
        {"golfer_slug", "glove"} | set(styling) | HEAD_KEYS | set(APP_RGB_KEYS)
    )
    assert {key: a[key] for key in styling} == styling
    assert a["club_id"] == s["club_id"]
    assert a["glove"] == canonical["glove"]
    for key in HEAD_KEYS:
        assert a[key] == canonical["head"][key], key
    for key, material in APP_RGB_KEYS.items():
        rgb = a[key]
        assert _is_list_of(rgb, _is_finite_number), key
        assert len(rgb) == 3 and all(0 <= c <= 1 for c in rgb), key
        assert rgb == canonical["materials"][material]["base_color"][:3], key


@pytest.mark.parametrize("slug", SLUGS)
@pytest.mark.parametrize("key", sorted(SWING_LIST_KEYS | set(APP_RGB_KEYS)))
def test_object_in_place_of_a_list_is_rejected(
    slug: str, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    s, a = _load(slug)
    record, check = (
        (s, test_flagship_swing_schema_is_exact_and_finite)
        if key in SWING_LIST_KEYS
        else (a, test_flagship_appearance_matches_player_catalogue)
    )
    monkeypatch.setitem(globals(), "_load", lambda _slug: (s, a))
    check(slug)
    record[key] = dict.fromkeys(record[key])
    with pytest.raises(AssertionError, match=key):
        check(slug)


def test_flagships_have_distinct_signature_biomechanics() -> None:
    bj, _ = _load("bobby_jones")
    tw, _ = _load("tiger_woods")
    assert bj["lead_heel_lift_top_m"] >= 0.05 and tw["lead_heel_lift_top_m"] <= 0.01
    assert tw["stance_width_shoulder_ratio"] - bj["stance_width_shoulder_ratio"] >= 0.20
    assert (tw["thorax_turn_top_deg"] - tw["pelvis_turn_top_deg"]) - (
        bj["thorax_turn_top_deg"] - bj["pelvis_turn_top_deg"]
    ) >= 20.0
    assert bj["backswing_duration_s"] / bj["downswing_duration_s"] > (
        tw["backswing_duration_s"] / tw["downswing_duration_s"]
    )
    assert bj["club_id"] != tw["club_id"]
