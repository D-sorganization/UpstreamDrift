"""Appearance records for Wave C1 (Rory McIlroy, Jon Rahm): structure, hygiene and motion parity (#16432)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from tests.unit.motion_matching.necromatcher_appearance_parity import (
    assert_changes_looks_only,
    assert_detects_a_moved_body,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
APP_DIR = ROOT / "src/config/necromatcher_appearances"
PRESETS = ROOT / "src/config/player_appearance_presets.json"
SLUGS = ("rory_mcilroy", "jon_rahm")
FORBIDDEN_TOKENS = ("footage", "historic", "photo", "reference", "screenshot")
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


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    record = dict(pairs)
    assert len(record) == len(pairs), "duplicate JSON key"
    return record


def _load(slug: str) -> dict[str, Any]:
    text = (APP_DIR / f"{slug}.json").read_text(encoding="utf-8")
    return json.loads(text, object_pairs_hook=_unique)


@pytest.mark.parametrize("slug", SLUGS)
def test_wave_c1_appearance_records_are_complete_and_hygienic(slug: str) -> None:
    record = _load(slug)
    assert not any(token in slug for token in FORBIDDEN_TOKENS)
    assert set(record) == APP_TEXT_KEYS | set(APP_RGB_KEYS)
    assert record["golfer_slug"] == slug
    assert record["club_id"] == "modern_tour_driver"
    for key in APP_TEXT_KEYS:
        assert isinstance(record[key], str) and record[key].strip(), key
    for key in APP_RGB_KEYS:
        assert len(record[key]) == 3, key
        assert all(math.isfinite(c) and 0.0 <= c <= 1.0 for c in record[key]), key


@pytest.mark.parametrize("slug", SLUGS)
def test_wave_c1_colors_match_player_presets(slug: str) -> None:
    presets = json.loads(PRESETS.read_text(encoding="utf-8"))
    materials = presets["players"][slug]["appearance"]["materials"]
    for key, material in APP_RGB_KEYS.items():
        assert _load(slug)[key] == materials[material]["base_color"][:3], key


def test_wave_c1_appearance_signatures() -> None:
    looks = {
        "body_attire": "modern_tour_athletic",
        "club_finish": "modern_carbon",
        "era_theme": "tour",
        "glove": "lead",
        "cap_style": "baseball_cap_structured",
        "cap_material": "cap_white",
    }
    for slug in SLUGS:
        assert looks.items() <= _load(slug).items(), slug
    assert _load("rory_mcilroy")["hair_style"] == "side_swept"
    assert _load("rory_mcilroy")["shoe_material"] == "shoe_white"
    assert _load("jon_rahm")["hair_style"] == "short_crop"
    assert _load("jon_rahm")["shoe_material"] == "shoe_black"


@pytest.mark.timeout(600)
@pytest.mark.parametrize("slug", SLUGS)
def test_wave_c1_appearance_changes_looks_only(slug: str) -> None:
    assert_changes_looks_only(slug, _load(slug))


@pytest.mark.timeout(600)
def test_wave_c1_parity_check_detects_a_changed_body() -> None:
    assert_detects_a_moved_body()
