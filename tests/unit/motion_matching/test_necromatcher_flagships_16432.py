"""Appearance-only tests for the flagship golfer records (#16432)."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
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
SLUGS = ("bobby_jones", "tiger_woods")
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


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)  # type: ignore[arg-type]


def _is_list_of(value: object, valid: Callable[[object], bool]) -> bool:
    # A JSON object also iterates, over its keys, so check the container first.
    return isinstance(value, list) and bool(value) and all(valid(v) for v in value)


def test_file_names_match_unique_player_ids() -> None:
    paths = sorted(APP_DIR.glob("*.json"))
    assert {p.stem for p in paths} >= set(SLUGS)
    for path in paths:
        assert _read(path)["golfer_slug"] == path.stem


@pytest.mark.parametrize("slug", SLUGS)
def test_flagship_appearance_matches_player_catalogue(slug: str) -> None:
    a = _read(APP_DIR / f"{slug}.json")
    canonical = _read(PRESETS)["players"][slug]["appearance"]
    styling = PERIOD_STYLING[slug]
    assert set(a) == (
        {"golfer_slug", "glove"} | set(styling) | HEAD_KEYS | set(APP_RGB_KEYS)
    )
    assert a["golfer_slug"] == slug
    assert {key: a[key] for key in styling} == styling
    assert a["glove"] == canonical["glove"]
    for key in HEAD_KEYS:
        assert a[key] == canonical["head"][key], key
    for key, material in APP_RGB_KEYS.items():
        rgb = a[key]
        assert _is_list_of(rgb, _is_finite_number), key
        assert len(rgb) == 3 and all(0 <= c <= 1 for c in rgb), key
        assert rgb == canonical["materials"][material]["base_color"][:3], key


@pytest.mark.parametrize("slug", SLUGS)
@pytest.mark.parametrize("key", sorted(APP_RGB_KEYS))
def test_object_in_place_of_a_list_is_rejected(
    slug: str, key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = _read(APP_DIR / f"{slug}.json")
    monkeypatch.setitem(
        globals(), "_read", lambda path: record if path != PRESETS else presets
    )
    presets = json.loads(PRESETS.read_text(encoding="utf-8"))
    test_flagship_appearance_matches_player_catalogue(slug)
    record[key] = dict.fromkeys(record[key])
    with pytest.raises(AssertionError, match=key):
        test_flagship_appearance_matches_player_catalogue(slug)


@pytest.mark.parametrize("slug", SLUGS)
def test_appearance_changes_looks_only(slug: str) -> None:
    before = catalogue_model_xml(slug)
    after = record_model_xml(_read(APP_DIR / f"{slug}.json"))
    assert before != after
    assert_motion_parity(
        mujoco.MjModel.from_xml_string(before), mujoco.MjModel.from_xml_string(after)
    )
