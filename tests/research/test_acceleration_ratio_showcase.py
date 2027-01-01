"""The offline comparison preserves analytic values and shows undefined gaps."""

from __future__ import annotations

from pathlib import Path

from defusedxml import ElementTree as ET

import pytest

from scripts.research.acceleration_ratio_cases import cases
from scripts.research.acceleration_ratio_showcase import main, page

pytestmark = pytest.mark.unit


def test_all_choices_report_the_same_numbers_as_the_table() -> None:
    root = ET.fromstring(page())
    assert len(root.findall(".//input[@type='radio']")) == 6
    active = root.findall(".//input[@checked='checked']")
    assert len(active) == 1 and active[0].get("id") == "example"
    assert not root.findall(".//script") and not root.findall(".//img")
    assert root.find(".//link") is None
    for row in cases():
        key = row["id"]
        assert root.find(f".//label[@for='{key}']") is not None
        panel = root.find(f".//section[@id='view-{key}']")
        table = root.find(f".//tr[@id='row-{key}']")
        assert panel is not None and table is not None
        assert panel.get("data-zero-capacity") == str(row["zero_capacity"]).lower()
        for field in ("dcr", "dir"):
            for parent in (panel, table):
                cell = parent.find(f".//data[@data-key='{field}']")
                assert cell is not None
                if row[field] is None:
                    assert cell.text == "—" and cell.get("value") == ""
                    assert "undefined" in cell.get("aria-label", "").lower()
                else:
                    assert float(cell.get("value", "")) == row[field]
        text = " ".join(panel.itertext())
        for part in (
            "Normalized acceleration",
            "Euclidean",
            "W = diag",
            "ε = 0",
            "‖u‖",
            "Zero command",
        ):
            assert part in text
        if row["zero_capacity"]:
            assert "Zero capacity" in text
        if key == "idle":
            assert "Zero input" in text


def test_declared_scope_source_and_offline_output(tmp_path: Path) -> None:
    dest = tmp_path / "ratios.html"
    assert main(["--out", str(dest)]) == 0
    assert dest.read_text(encoding="utf-8") == page()
    document = ET.fromstring(page())
    text = " ".join(document.itertext())
    assert "energy shares" in text and "reachability" in text and "torque" in text
    assert "36320a0fc71f2adef9fcfb92c9f6a1c218f60478" in page()
    assert "speed sweep" not in text and "downswing" not in text
    with pytest.raises(FileExistsError):
        main(["--out", str(dest)])
