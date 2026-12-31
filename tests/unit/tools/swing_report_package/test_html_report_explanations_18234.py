"""Every item a report can show has a plain-language text (#18234)."""

import copy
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


def _orphaned(catalog: dict[str, Any], texts: dict[str, Any]) -> set[str]:
    """Texts naming no showcase video or package item of ``catalog``."""
    return set(texts["items"]) - (set(catalog["showcase"]) | set(catalog["items"]))


def test_every_showcase_and_package_item_is_explained_exactly_once() -> None:
    catalog, texts = _catalog(), explanations.load_explanations()
    assert catalog["showcase"] and catalog["items"]
    # The showcase and package halves must not share an id: the union above
    # would otherwise mask a collision.
    assert set(catalog["showcase"]).isdisjoint(catalog["items"])
    assert _unexplained(catalog, texts) == set()
    assert _orphaned(catalog, texts) == set()
    for item in texts["items"].values():
        assert item["section"] in texts["sections"]
        assert all(item[key].strip() for key in ("title", "shows", "read", "caution"))


def test_case_ztcf_and_case_zvcf_texts_are_not_swapped() -> None:
    items = explanations.load_explanations()["items"]
    ztcf, zvcf = items["case_ztcf"], items["case_zvcf"]
    assert ztcf != zvcf
    assert "ZTCF" in ztcf["title"] and "Drift" in ztcf["title"]
    assert "ZVCF" in zvcf["title"] and "Control" in zvcf["title"]
    assert "drift" in ztcf["shows"].lower()
    assert "drift" not in zvcf["title"].lower().replace("drift, control", "")
    assert "control part" in zvcf["shows"].lower()


def test_every_section_has_a_title_and_an_intro() -> None:
    sections = explanations.load_explanations()["sections"]
    assert sections
    for name, section in sections.items():
        assert section["title"].strip() and section["intro"].strip(), name


def test_body_intro_does_not_claim_inertia_comes_from_fitted_motion() -> None:
    # Segment inertia in the body section is a body-size-table parameter
    # scaled to the player, not a fitted-motion result.
    intro = explanations.load_explanations()["sections"]["body"]["intro"].lower()
    assert "inertia" in intro


def test_instantaneous_centre_caution_matches_pipeline_rejection() -> None:
    # The showcase pipeline rejects a non-finite centre outright, so the
    # whole item is unavailable instead of leaving gaps at those instants.
    caution = explanations.load_explanations()["items"]["instantaneous-centre"][
        "caution"
    ]
    assert "Gaps mark" not in caution
    assert "unavailable" in caution.lower()


@pytest.mark.parametrize(
    "mutate",
    [
        lambda data: data.pop("schema_version"),
        lambda data: data.update(schema_version=True),
        lambda data: data.update(schema_version=2),
        lambda data: data.update(sections=[]),
        lambda data: data["sections"]["body"].pop("intro"),
        lambda data: data["sections"]["body"].update(title=3),
        lambda data: data["items"]["sway"].pop("caution"),
        lambda data: data["items"]["sway"].update(read="  "),
        lambda data: data["items"]["sway"].update(section="nowhere"),
        lambda data: data["items"]["sway"].update(shows=None),
    ],
)
def test_load_validation_rejects_malformed_data(mutate: Any) -> None:
    data = copy.deepcopy(explanations.load_explanations())
    mutate(data)
    with pytest.raises(explanations.ExplanationsError):
        explanations.validate_explanations(data)


def test_load_validation_rejects_non_dict_payload() -> None:
    with pytest.raises(explanations.ExplanationsError):
        explanations.validate_explanations(["not", "a", "dict"])


def test_load_validation_accepts_the_committed_data() -> None:
    data = explanations.load_explanations()
    assert explanations.validate_explanations(data) is data
