"""Report data folder to report document (#18234). Invented values only."""

from collections.abc import Callable
import json
from pathlib import Path

import numpy as np
import pytest

from src.tools.swing_report_package.html_report.__main__ import main
from src.tools.swing_report_package.html_report.report_data_source import (
    document_from_report_data,
)
from src.tools.swing_report_package.report_data import (
    Channel,
    ReportData,
    Scalar,
    load_dictionary,
    write_report_data,
)
from src.tools.swing_report_package.report_data_fixture import synthetic_report_data

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _channel(values: list, source_class: str = "estimated", *labels: str) -> Channel:
    return Channel(np.array(values), source_class, labels, None, "Rigid club")


def _data() -> ReportData:
    """Three made-up samples of a few dictionary channels, one of them with a gap."""
    channels = {
        "path_force_N": _channel([1.0, np.nan, 5.0]),
        "path_force_ztcf_N": _channel([2.0, 2.0, 2.0]),
        "cop_xy_m": _channel([[3.0, 4.0]] * 3, "fitted"),
        "swing_deg": _channel([[1.0]] * 3, "estimated", "pelvis"),
        "tour_low_deg": _channel([[0.0]] * 3, "estimated", "pelvis"),
        "tour_high_deg": _channel([[2.0]] * 3, "estimated", "pelvis"),
    }
    absent = set(load_dictionary()) - set(channels)
    return ReportData(
        time_s=np.array([0.0, 0.5, 1.0]),
        channels=channels,
        missing=dict.fromkeys(absent, "Not part of this made-up swing"),
        target_direction=(1.0, 0.0, 0.0),
        handedness="right",
        synthetic=True,
        events=[Scalar("impact", "Impact", 0.5, "s", "estimated")],
    )


@pytest.fixture()
def folder(tmp_path: Path) -> Path:
    """A folder as the report data writer (#18229) leaves it."""
    out = tmp_path / "report_data"
    return write_report_data(_data(), out, parquet=False).parent


def _edit(folder: Path, change: Callable[[dict], None]) -> None:
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text("utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), "utf-8")


def test_cases_share_a_chart_and_gaps_stay_gaps(folder: Path) -> None:
    (chart,) = document_from_report_data(folder)["items"]["ztcf-zvcf"]["charts"]
    assert chart["title"] == "Force Along Hand Path"
    assert [line["name"] for line in chart["series"]] == ["Total", "ZTCF Drift"]
    assert chart["series"][0]["values"] == [1.0, None, 5.0]


def test_axes_share_a_chart_and_missing_channels_are_named(folder: Path) -> None:
    item = document_from_report_data(folder)["items"]["grf-impulse"]
    assert [line["name"] for line in item["charts"][0]["series"]] == ["x", "y"]
    missing = "external_F, grf_impulse_Ns, com_xy_m"
    assert item["note"] == f"Not in the data folder: {missing}."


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
        file.write("1.5,1,1\n")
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


def _wrong_unit(manifest: dict) -> None:
    manifest["channels"][0]["units"] = "kg"


@pytest.mark.parametrize("extra", [[], ["--single-file"]])
def test_the_command_writes_no_page_from_a_folder_with_a_wrong_unit(
    folder: Path, tmp_path: Path, extra: list[str], capsys: pytest.CaptureFixture
) -> None:
    _edit(folder, _wrong_unit)
    out = tmp_path / "page"
    with pytest.raises(SystemExit) as stopped:
        main([str(folder), "--out", str(out), *extra])
    assert stopped.value.code == 2 and not out.exists()
    assert "path_force_N differs from the dictionary" in capsys.readouterr().err


def test_the_command_reads_a_complete_written_folder(tmp_path: Path) -> None:
    data = write_report_data(synthetic_report_data(), tmp_path / "data").parent
    assert main([str(data), "--out", str(tmp_path / "page")]) == 0
    assert (tmp_path / "page" / "report.html").is_file()
