"""Appearance-only tests for the Wave A1 golfer records (#16432)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tests.unit.motion_matching.test_necromatcher_appearance_parity_16432 import (
    assert_motion_parity,
    catalogue_model_xml,
    mujoco,
    record_model_xml,
)

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]
APP_DIR = ROOT / "src/config/necromatcher_appearances"
PRESETS = ROOT / "src/config/player_appearance_presets.json"
SLUGS = ("ben_hogan", "seve_ballesteros", "jack_nicklaus")
FORBIDDEN_TOKENS = ("footage", "historic", "photo", "reference", "screenshot")


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    record = dict(pairs)
    assert len(record) == len(pairs), "duplicate JSON key"
    return record


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)


@pytest.mark.parametrize("slug", SLUGS)
def test_appearance_record_matches_player_catalogue(slug: str) -> None:
    assert not any(token in slug for token in FORBIDDEN_TOKENS)
    appearance = _read(APP_DIR / f"{slug}.json")
    assert appearance["golfer_slug"] == slug
    assert appearance["body_attire"] == "classic_tour_polo"
    assert appearance["club_id"] == "classic_persimmon_steel"
    assert appearance["club_finish"] == "persimmon_mahogany"
    assert appearance["glove"] == ("none" if slug == "ben_hogan" else "lead")
    assert appearance["era_theme"] == (
        "classic_1950s" if slug == "ben_hogan" else "tour"
    )
    assert appearance["shoe_material"] in {"shoe_leather", "shoe_white"}
    canonical = _read(PRESETS)["players"][slug]["appearance"]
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


@pytest.mark.parametrize("slug", SLUGS)
def test_appearance_changes_looks_only(slug: str) -> None:
    before = catalogue_model_xml(slug)
    after = record_model_xml(_read(APP_DIR / f"{slug}.json"))
    assert before != after
    assert_motion_parity(
        mujoco.MjModel.from_xml_string(before), mujoco.MjModel.from_xml_string(after)
    )
