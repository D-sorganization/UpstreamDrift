"""Report data folder to report document (#18234). Invented values only."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from src.tools.swing_report_package.html_report.report_data_source import (
    document_from_report_data,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _channel(name: str, table: str, title: str, columns: str, **more: Any) -> dict:
    return {
        "id": name,
        "table": table,
        "title": title,
        "units": "N",
        "columns": columns.split(),
        "source_class": "estimated",
        "uncertainty": None,
        "note": "Rigid club",
    } | more


TABLES = {
    "club": "time_s,f,f_z,p__x,p__y\n0.0,1,2,3,4\n0.5,,2,3,4\n1.0,5,2,3,4\n",
    "reference": "time_s,swing_deg__hip,tour_low_deg__hip,tour_high_deg__hip\n"
    "0.0,1,0,2\n0.5,1,0,2\n1.0,1,0,2\n",
}
CHANNELS = [
    _channel("f", "club", "Path Force: Total", "f"),
    _channel("f_z", "club", "Path Force: ZTCF Drift", "f_z"),
    _channel("p", "club", "Momentum", "p__x p__y", source_class="fitted"),
    _channel("swing_deg", "reference", "Angle: This Swing", "swing_deg__hip"),
    _channel("tour_low_deg", "reference", "Angle: Low", "tour_low_deg__hip"),
    _channel("tour_high_deg", "reference", "Angle: High", "tour_high_deg__hip"),
]
COVERAGE = [
    {"video": "ztcf-zvcf", "channels": ["f", "f_z"], "missing": []},
    {"video": "grip-impulse", "channels": ["p", "q"], "missing": ["q"]},
    {"video": "tour-average", "channels": ["swing_deg"], "missing": []},
    {"video": "sway", "channels": ["sway_m"], "missing": ["sway_m"]},
]
EVENTS = [{"id": "impact", "title": "Impact", "value": 0.5}]


def _entry(path: Path) -> dict[str, str]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path": path.name, "sha256": f"sha256:{digest}"}


@pytest.fixture()
def folder(tmp_path: Path) -> Path:
    tables = []
    for name, text in TABLES.items():
        (tmp_path / f"{name}.csv").write_text(text, "utf-8")
        tables.append({"id": name, "files": {"csv": _entry(tmp_path / f"{name}.csv")}})
    (tmp_path / "events.json").write_text(json.dumps(EVENTS), "utf-8")
    tables.append({"id": "events", "files": {"json": _entry(tmp_path / "events.json")}})
    manifest = {
        "schema": "upstreamdrift.report_data",
        "schema_version": "1.0.0",
        "synthetic": True,
        "tables": tables,
        "channels": CHANNELS,
        "coverage": COVERAGE,
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), "utf-8")
    return tmp_path


def test_cases_share_a_chart_and_gaps_stay_gaps(folder: Path) -> None:
    (chart,) = document_from_report_data(folder)["items"]["ztcf-zvcf"]["charts"]
    assert chart["title"] == "Path Force"
    assert [line["name"] for line in chart["series"]] == ["Total", "ZTCF Drift"]
    assert chart["series"][0]["values"] == [1.0, None, 5.0]


def test_axes_share_a_chart_and_missing_channels_are_named(folder: Path) -> None:
    item = document_from_report_data(folder)["items"]["grip-impulse"]
    assert [line["name"] for line in item["charts"][0]["series"]] == ["x", "y"]
    assert item["note"] == "Not in the data folder: q."


def test_reference_band_and_unavailable_item(folder: Path) -> None:
    items = document_from_report_data(folder)["items"]
    assert items["tour-average"]["charts"][0]["band"]["high"] == [2.0, 2.0, 2.0]
    assert items["sway"] == {"unavailable": "The data folder lacks sway_m."}


def test_the_report_says_how_far_to_trust_the_data(folder: Path) -> None:
    doc = document_from_report_data(folder)
    states = {check["check"]: check["status"] for check in doc["data_quality"]}
    assert states["Channels with missing samples"] == "warn"
    assert states["Channels without a stated uncertainty"] == "unknown"
    assert states["Flags and outliers"] == "unknown"
    assert doc["flags"] == []
    assert doc["assumptions"][0]["text"] == "Rigid club"


def test_a_video_is_matched_by_name(folder: Path, tmp_path: Path) -> None:
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "sway.mp4").write_bytes(b"clip")
    item = document_from_report_data(folder, videos=videos)["items"]["sway"]
    assert item == {"videos": [{"label": "Showcase Video", "file": "sway.mp4"}]}


def test_changed_or_unknown_data_is_refused(folder: Path) -> None:
    with (folder / "club.csv").open("a", encoding="utf-8") as file:
        file.write("1.5,1,1,1,1\n")
    with pytest.raises(ValueError, match="was changed"):
        document_from_report_data(folder)
    (folder / "manifest.json").write_text('{"schema": "other"}', "utf-8")
    with pytest.raises(ValueError, match="not report data"):
        document_from_report_data(folder)


@pytest.mark.parametrize("kind", ["csv", "json"])
@pytest.mark.parametrize("name", ["../secret", "C:/secret", "..\\secret", "/secret"])
def test_a_file_outside_the_folder_is_never_read(
    folder: Path, name: str, kind: str
) -> None:
    manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
    file = next(t["files"][kind] for t in manifest["tables"] if kind in t["files"])
    file["path"] = f"{name}.{kind}"
    (folder / "manifest.json").write_text(json.dumps(manifest), "utf-8")
    with pytest.raises(ValueError, match="not a file name of a data folder"):
        document_from_report_data(folder)


def test_a_changed_event_list_is_refused(folder: Path) -> None:
    (folder / "events.json").write_text("[]", "utf-8")
    with pytest.raises(ValueError, match="events.json was changed"):
        document_from_report_data(folder)
