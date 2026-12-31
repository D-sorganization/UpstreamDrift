"""Every item a report can show has a plain-language text (#18234)."""

import json
from pathlib import Path

import pytest

from src.tools.swing_report_package.html_report import explanations

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]
CATALOG = Path(explanations.__file__).parents[1] / "package_catalog.json"
#: The fifteen showcase videos, by the names the showcase renderer gives them.
SHOWCASE = {
    "sway",
    "x-factor",
    "inertia",
    "swing-plane",
    "closure-rate",
    "screw-axes",
    "instantaneous-centre",
    "grip-impulse",
    "intersegment-forces",
    "grf-impulse",
    "joint-power",
    "energy-flow",
    "ztcf-zvcf",
    "drift-control",
    "tour-average",
}


def test_every_showcase_and_package_item_is_explained() -> None:
    texts = explanations.load_explanations()
    catalog = json.loads(CATALOG.read_text("utf-8"))
    wanted = SHOWCASE | set(catalog["items"])
    assert wanted <= set(texts["items"])
    for item in texts["items"].values():
        assert item["section"] in texts["sections"]
        assert all(item[key].strip() for key in ("title", "shows", "read", "caution"))
