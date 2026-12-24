"""Attire settings of the skinned golfer: plain garment colours (#17211)."""

from __future__ import annotations

import functools
import json
from pathlib import Path

import pytest

from src.shared.python.model_appearance import body_skin_attire as attire
from src.shared.python.model_appearance import library

pytestmark = pytest.mark.unit

RAW = json.loads((attire.ASSET_DIR / "attire_settings.json").read_text())
WHITE = library.MATERIALS["polo_white"].rgba
CHARCOAL = library.MATERIALS["trousers_charcoal"].rgba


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
        {"attires": {"tipped_polo": {"shirt_rgba": [0, 0, 1.5, 1]}}},
        {"attires": {"tipped_polo": {"shirt_rgba": [0, 0, 0.2, 0.5]}}},
        {"attires": {"tipped_polo": {"shirt_rgba": [0, 0, 0.2]}}},
        {"attires": {"tipped_polo": {"shirt_rgba": [0, 0, float("nan"), 1]}}},
        {"attires": {"tipped_polo": {"shirt_rgba": None}}},  # trousers key missing
        {"attires": {"none": {"shirt_rgba": None, "trousers_rgba": None}}},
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
