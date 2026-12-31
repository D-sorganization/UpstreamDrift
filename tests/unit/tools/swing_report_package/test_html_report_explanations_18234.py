"""Every item a report can show has a plain-language text (#18234)."""

import json
from pathlib import Path
from typing import Any

import pytest

from src.tools.swing_report_package.html_report import explanations

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
CATALOG = Path(explanations.__file__).parents[1] / "package_catalog.json"


def _catalog() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(CATALOG.read_text("utf-8"))
    return loaded


def _unexplained(catalog: dict[str, Any], texts: dict[str, Any]) -> set[str]:
    """Showcase videos and package items of ``catalog`` that have no text."""
    return (set(catalog["showcase"]) | set(catalog["items"])) - set(texts["items"])


def test_every_showcase_and_package_item_is_explained() -> None:
    catalog, texts = _catalog(), explanations.load_explanations()
    assert catalog["showcase"] and catalog["items"]
    assert _unexplained(catalog, texts) == set()
    for item in texts["items"].values():
        assert item["section"] in texts["sections"]
        assert all(item[key].strip() for key in ("title", "shows", "read", "caution"))


@pytest.mark.parametrize("half", ["showcase", "items"])
def test_a_new_catalogue_entry_without_a_text_is_reported(half: str) -> None:
    catalog = _catalog()
    catalog[half] = {**catalog[half], "brand-new": {}}
    assert _unexplained(catalog, explanations.load_explanations()) == {"brand-new"}


def test_every_section_has_a_title_and_an_intro() -> None:
    sections = explanations.load_explanations()["sections"]
    assert sections
    for name, section in sections.items():
        assert section["title"].strip() and section["intro"].strip(), name
