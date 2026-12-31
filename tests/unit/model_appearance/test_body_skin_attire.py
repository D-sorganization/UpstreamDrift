"""Attire settings of the skinned golfer: plain garment colours (#17211)."""

from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.model_appearance import body_skin_attire as attire
from src.shared.python.model_appearance import library

pytestmark = pytest.mark.unit

RAW = json.loads((attire.ASSET_DIR / "attire_settings.json").read_text())
WHITE = library.MATERIALS["polo_white"].rgba
CHARCOAL = library.MATERIALS["trousers_charcoal"].rgba
POLO = RAW["attires"]["tipped_polo"]


def _polo(**changes: object) -> dict[str, object]:
    """Settings change: the shipped polo with ``changes``; ``...`` drops a key."""
    entry = {k: v for k, v in {**POLO, **changes}.items() if v is not ...}
    return {"attires": {"tipped_polo": entry}}


def _trim(**changes: object) -> dict[str, object]:
    return _polo(trim={**POLO.get("trim", {}), **changes})


def _belt(**changes: object) -> dict[str, object]:
    return _polo(belt={**POLO.get("belt", {}), **changes})


def _placket(**changes: object) -> dict[str, object]:
    return _polo(placket={**POLO.get("placket", {}), **changes})


def _crest(**changes: object) -> dict[str, object]:
    return _polo(crest={**POLO.get("crest", {}), **changes})


def test_the_attire_is_deep_navy_and_keeps_none_and_custom_colours() -> None:
    settings, red = attire.load_attire_settings(), (0.6, 0.1, 0.1, 1.0)
    navy = settings.attires[settings.default].shirt_rgba
    assert navy is not None and navy[3] == 1.0
    assert max(navy[:3]) < 0.5 * max(library.MATERIALS["polo_navy"].rgba[:3])
    rgba = functools.partial(attire.garment_rgba, settings)
    assert rgba(None, "shirt", WHITE, WHITE) == navy
    assert rgba(None, "trousers", CHARCOAL, CHARCOAL) == CHARCOAL
    assert rgba(attire.NO_ATTIRE, "shirt", WHITE, WHITE) == WHITE
    assert rgba(None, "shirt", red, WHITE) == rgba(None, "shirt", red, None) == red
    with pytest.raises(ValueError, match="attire"):
        rgba("kilt", "shirt", WHITE, WHITE)
    with pytest.raises(ValueError, match="layer"):
        rgba(None, "skin", WHITE, WHITE)


@pytest.mark.parametrize(
    "changes",
    [
        {"default": "kilt"},
        _polo(shirt_rgba=[0, 0, 1.5, 1]),
        _polo(shirt_rgba=[0, 0, 0.2, 0.5]),
        _polo(shirt_rgba=[0, 0, 0.2]),
        _polo(shirt_rgba=[0, 0, float("nan"), 1]),
        _polo(trousers_rgba=...),
        _polo(trim=...),
        _trim(stand_m="tall"),
        _trim(stand_m=True),
        _trim(clearance_m=float("inf")),
        _trim(tip_m=0.026),
        _trim(cuff_m=0.0),
        _trim(leaf_m=-0.01),
        _trim(tip_rgba=[1, 1, 2, 1]),
        _trim(cuff_rgba=None),  # only the collar may follow the shirt
        _trim(piping_m=0.01),  # unknown value
        _polo(belt=...),
        _belt(height_m="wide"),
        _belt(gap_m=0.001),  # thinner than half the belt
        _belt(above_m=0.05),  # the waist edge would hang out under the belt
        _belt(buckle_rim_m=0.03),  # no opening left
        _belt(buckle_specular=1.5),
        _belt(buckle_rgba=None),
        _belt(loops=5),  # unknown value
        _polo(placket=...),
        _placket(width_m="wide"),
        _placket(button_rgba=[1, 1, 2, 1]),
        _placket(zip_m=0.1),  # unknown value
        _polo(crest=...),
        _crest(mark_rgba=[1, 1, 2, 1]),
        _crest(motto_m=0.1),  # unknown value
        {"attires": {"none": POLO, "tipped_polo": POLO}},
        {"default": None},  # written without the key
    ],
)
def test_bad_settings_raise(tmp_path: Path, changes: dict[str, object]) -> None:
    """Unknown default, bad rgba, a missing key or the reserved name all raise."""
    raw = {**RAW, **changes}
    if changes == {"default": None}:
        del raw["default"]
    path = tmp_path / "attire_settings.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError):
        attire.load_attire_settings(path)


def test_default_modern_polo_has_white_tipping_and_blue_cuffs() -> None:
    settings = attire.load_attire_settings()
    navy, trim = (0.05, 0.09, 0.22, 1.0), settings.worn_trim(None)
    assert trim is not None and trim.rgba("collar", navy) == navy
    assert (trim.stand_m, trim.leaf_m, trim.front_leaf_m) == (0.010, 0.031, 0.026)
    assert (trim.point_m, trim.tip_m, trim.cuff_m) == (0.016, 0.004, 0.016)
    assert trim.clearance_m == 0.0035
    assert min(trim.rgba("collar_tip", navy)[:3]) > 0.85
    for name in ("cuff_l", "cuff_r"):
        assert trim.rgba(name, navy) == (0.13, 0.31, 0.6, 1.0)
    assert "#17975" in RAW["sources"]["tipped_polo.trim.collar"]
    assert settings.worn_trim(attire.NO_ATTIRE) is None
    with pytest.raises(ValueError, match="trim"):
        trim.rgba("belt", navy)


def test_the_belt_is_black_and_an_attire_may_have_none(tmp_path: Path) -> None:
    settings = attire.load_attire_settings()
    belt = settings.worn_belt(None)
    assert belt is not None and max(belt.belt_rgba[:3]) < 0.05
    assert max(belt.buckle_rgba[:3]) - min(belt.buckle_rgba[:3]) < 0.05  # grey
    assert settings.worn_belt(attire.NO_ATTIRE) is None
    path = tmp_path / "attire_settings.json"
    path.write_text(json.dumps({**RAW, **_polo(belt=None)}))
    assert attire.load_attire_settings(path).worn_belt(None) is None


def test_the_placket_takes_the_shirts_colour_and_may_be_left_out(
    tmp_path: Path,
) -> None:
    settings = attire.load_attire_settings()
    placket, navy = settings.worn_placket(None), (0.05, 0.09, 0.22, 1.0)
    assert placket is not None
    cloth = placket.rgba("placket", navy)
    assert cloth[3] == 1.0 and max(cloth[:3]) < 0.4  # still a deep navy
    assert np.array(cloth[:3]) == pytest.approx(placket.shade * np.array(navy[:3]))
    assert placket.rgba("placket", (1.0, 1.0, 1.0, 1.0)) == (1.0, 1.0, 1.0, 1.0)
    assert min(placket.rgba("buttons", navy)[:3]) > 0.8  # off-white
    with pytest.raises(ValueError, match="placket"):
        placket.rgba("collar", navy)
    assert settings.worn_placket(attire.NO_ATTIRE) is None
    path = tmp_path / "attire_settings.json"
    path.write_text(json.dumps({**RAW, **_polo(placket=None)}))
    assert attire.load_attire_settings(path).worn_placket(None) is None


def test_the_crest_reads_on_the_navy_and_may_be_left_out(tmp_path: Path) -> None:
    settings = attire.load_attire_settings()
    crest = settings.worn_crest(None)
    assert crest is not None and min(crest.rgba("crest")[:3]) > 0.8  # off-white
    assert max(crest.rgba("crest_mark")[:2]) < 0.5  # a blue that shows on it
    assert settings.worn_crest(attire.NO_ATTIRE) is None
    path = tmp_path / "attire_settings.json"
    path.write_text(json.dumps({**RAW, **_polo(crest=None)}))
    assert attire.load_attire_settings(path).worn_crest(None) is None


@pytest.mark.parametrize("part", ["placket", "crest"])
def test_every_placket_and_crest_value_has_a_source(part: str) -> None:
    text = " ".join(v for k, v in RAW["sources"].items() if f".{part}." in k)
    assert [key for key in POLO[part] if key not in text] == []
