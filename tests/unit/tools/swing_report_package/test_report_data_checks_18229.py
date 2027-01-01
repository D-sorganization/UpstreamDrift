"""What the report data validator and writer refuse (#18229). Invented values only."""

from __future__ import annotations

from collections.abc import Callable
import csv
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.tools.swing_report_package.report_data import (
    Channel,
    ReportData,
    Scalar,
    validate_report_data,
    write_report_data,
)
from src.tools.swing_report_package.report_data_fixture import synthetic_report_data

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _write(out: Path, data: ReportData | None = None, **options: Any) -> Path:
    return write_report_data(data or synthetic_report_data(), out, **options).parent


def _manifest(folder: Path) -> dict[str, Any]:
    return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))


def _save_manifest(folder: Path, manifest: dict[str, Any]) -> None:
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _table(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    return next(table for table in manifest["tables"] if table["id"] == name)


def _rehash(folder: Path, manifest: dict[str, Any]) -> None:
    """Record the present bytes of every file, as an editor covering tracks would."""
    for table in manifest["tables"]:
        for file in table["files"].values():
            digest = hashlib.sha256((folder / file["path"]).read_bytes()).hexdigest()
            file["sha256"] = f"sha256:{digest}"
    _save_manifest(folder, manifest)


def _rows(path: Path) -> list[list[str]]:
    return list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"))))


def _save_rows(path: Path, rows: list[list[str]]) -> None:
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows(rows)
    path.write_text(text.getvalue(), encoding="utf-8", newline="\n")


def _set_cell(path: Path, column: str, value: str) -> None:
    rows = _rows(path)
    rows[1][rows[0].index(column)] = value
    _save_rows(path, rows)


def _refused(folder: Path, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        validate_report_data(folder)


# Undeclared columns in every table, not only the time series.


@pytest.mark.parametrize("name", ["events", "metrics", "data_dictionary"])
def test_an_undeclared_column_in_a_record_table_fails(
    tmp_path: Path, name: str
) -> None:
    folder = _write(tmp_path / "out")
    manifest = _manifest(folder)
    rows = _rows(folder / f"{name}.csv")
    _save_rows(
        folder / f"{name}.csv",
        [[*rows[0], "undeclared"], *([*row, "1"] for row in rows[1:])],
    )
    if "json" in _table(manifest, name)["files"]:
        records = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        edited = [record | {"undeclared": "1"} for record in records]
        (folder / f"{name}.json").write_text(json.dumps(edited), encoding="utf-8")
    _table(manifest, name)["columns"].append("undeclared")
    _rehash(folder, manifest)
    _refused(folder, "undeclared")


def test_an_undeclared_series_column_fails_even_when_every_list_names_it(
    tmp_path: Path,
) -> None:
    folder = _write(tmp_path / "out", parquet=False)
    manifest = _manifest(folder)
    rows = _rows(folder / "club.csv")
    _save_rows(
        folder / "club.csv",
        [[*rows[0], "hands_vel__extra"], *([*row, "1"] for row in rows[1:])],
    )
    _table(manifest, "club")["columns"].append("hands_vel__extra")
    last_club = [c for c in manifest["channels"] if c["table"] == "club"][-1]
    last_club["columns"].append("hands_vel__extra")
    _rehash(folder, manifest)
    _refused(folder, "columns")


# CSV, JSON and Parquet hold the same values.


def test_an_edited_csv_with_a_stale_parquet_twin_fails(tmp_path: Path) -> None:
    folder = _write(tmp_path / "out")
    _set_cell(folder / "kinematics.csv", "clubhead_speed_m_s", "99.0")
    _rehash(folder, _manifest(folder))
    _refused(folder, "kinematics.parquet differs")


def test_a_stale_parquet_twin_cannot_be_left_off_the_manifest(tmp_path: Path) -> None:
    folder = _write(tmp_path / "out")
    _set_cell(folder / "kinematics.csv", "clubhead_speed_m_s", "99.0")
    manifest = _manifest(folder)
    del _table(manifest, "kinematics")["files"]["parquet"]
    _rehash(folder, manifest)
    _refused(folder, "kinematics.parquet is not listed")


@pytest.mark.parametrize(
    ("name", "column", "value"),
    [
        ("events", "value", "0.5"),
        ("metrics", "units", "mph"),
        ("data_dictionary", "units", "lbf"),
    ],
)
def test_an_edited_record_csv_fails_even_with_a_new_hash(
    tmp_path: Path, name: str, column: str, value: str
) -> None:
    folder = _write(tmp_path / "out")
    _set_cell(folder / f"{name}.csv", column, value)
    _rehash(folder, _manifest(folder))
    _refused(folder, "differs")


@pytest.mark.parametrize("name", ["events", "metrics"])
def test_an_edited_json_table_fails_even_with_a_new_hash(
    tmp_path: Path, name: str
) -> None:
    folder = _write(tmp_path / "out")
    path = folder / f"{name}.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    records[0]["value"] += 1.0
    path.write_text(json.dumps(records), encoding="utf-8")
    _rehash(folder, _manifest(folder))
    _refused(folder, f"{name}.json differs")


def test_json_holds_every_digit_the_csv_holds(tmp_path: Path) -> None:
    metric = Scalar("third", "Third", 1 / 3, "1", "estimated")
    folder = _write(
        tmp_path / "out", replace(synthetic_report_data(), metrics=[metric])
    )
    held = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    table = pd.read_csv(folder / "metrics.csv", float_precision="round_trip")
    assert held[0]["value"] == table["value"][0] == 1 / 3


# Row counts.


def test_a_wrong_row_count_fails(tmp_path: Path) -> None:
    folder = _write(tmp_path / "out")
    manifest = _manifest(folder)
    manifest["tables"][0]["rows"] = 99999
    _save_manifest(folder, manifest)
    _refused(folder, "rows")


@pytest.mark.parametrize("name", ["club", "events", "data_dictionary"])
def test_a_truncated_csv_with_a_new_hash_fails(tmp_path: Path, name: str) -> None:
    folder = _write(tmp_path / "out", parquet=False)
    _save_rows(folder / f"{name}.csv", _rows(folder / f"{name}.csv")[:-1])
    _rehash(folder, _manifest(folder))
    _refused(folder, "rows")


def test_one_shortened_series_table_fails_even_with_a_new_count(
    tmp_path: Path,
) -> None:
    folder = _write(tmp_path / "out", parquet=False)
    _save_rows(folder / "club.csv", _rows(folder / "club.csv")[:-1])
    manifest = _manifest(folder)
    _table(manifest, "club")["rows"] -= 1
    _rehash(folder, manifest)
    _refused(folder, "time_s")


# Coverage and the reason for each missing channel.


def _without_sway(**changes: Any) -> ReportData:
    data = synthetic_report_data()
    channels = {k: v for k, v in data.channels.items() if k != "sway_m"}
    return replace(data, channels=channels, **changes)


def test_a_missing_channel_needs_a_reason(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sway_m: say why it is missing"):
        _write(tmp_path / "out", _without_sway())
    assert not list(tmp_path.iterdir())


def test_the_coverage_list_says_why_a_channel_is_missing(tmp_path: Path) -> None:
    reason = "The pelvis was not tracked"
    folder = _write(tmp_path / "out", _without_sway(missing={"sway_m": reason}))
    rows = {row["video"]: row for row in validate_report_data(folder)["coverage"]}
    assert rows["sway"]["missing"] == ["sway_m"]
    assert rows["sway"]["reasons"] == {"sway_m": reason}
    assert rows["x-factor"]["reasons"] == {}


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ({"x_factor_deg": "Not tracked"}, "x_factor_deg has a reason but is present"),
        ({"made_up": "Not tracked"}, "made_up is not in the dictionary"),
        ({"sway_m": "  "}, "sway_m"),
    ],
)
def test_a_misplaced_or_blank_reason_is_refused(
    tmp_path: Path, missing: dict[str, str], message: str
) -> None:
    reasons = {"sway_m": "Not tracked"} | missing
    with pytest.raises(ValueError, match=message):
        _write(tmp_path / "out", _without_sway(missing=reasons))


def _bogus_video(coverage: list[dict[str, Any]]) -> None:
    coverage.append(
        {"video": "made-up", "channels": ["sway_m"], "missing": [], "reasons": {}}
    )


def _claim_present(coverage: list[dict[str, Any]]) -> None:
    row = next(row for row in coverage if row["video"] == "sway")
    row["missing"], row["reasons"] = [], {}


@pytest.mark.parametrize(
    "change",
    [
        _bogus_video,
        _claim_present,
        lambda coverage: coverage.pop(),
        lambda coverage: coverage.append(coverage[0]),
        lambda coverage: coverage[0]["channels"].pop(),
    ],
)
def test_an_edited_coverage_list_fails(
    tmp_path: Path, change: Callable[[list[dict[str, Any]]], object]
) -> None:
    folder = _write(tmp_path / "out", _without_sway(missing={"sway_m": "Not tracked"}))
    manifest = _manifest(folder)
    change(manifest["coverage"])
    _save_manifest(folder, manifest)
    _refused(folder, "coverage")


# No file paths or names of people.


@pytest.mark.parametrize(
    "role",
    ["/home/someone/swing.c3d", "C:\\captures\\swing.c3d", "Jane Doe", "jane_doe"],
)
def test_an_input_role_is_one_of_a_fixed_list(tmp_path: Path, role: str) -> None:
    (capture := tmp_path / "file.c3d").write_bytes(b"synthetic")
    data = replace(synthetic_report_data(), inputs={role: capture})
    with pytest.raises(ValueError, match="role"):
        _write(tmp_path / "out", data)
    assert not (tmp_path / "out").exists()


PATHS = [
    "/home/someone/swing.c3d",
    "Read from /data/golfers/one",
    "Read from C:\\captures\\one",
    "See ~/captures",
    "From ../private/one",
    "file:///tmp/one",
    "Fitted to captures/golfers/one",
    "Taken from someone_driver.c3d",
    "\\\\server\\share",
]


def _with_note(text: str) -> ReportData:
    data = synthetic_report_data()
    channel = replace(data.channels["sway_m"], note=text)
    return replace(data, channels={**data.channels, "sway_m": channel})


def _with_metric(**changes: Any) -> ReportData:
    metric = Scalar("carry", "Carry", 230.0, "m", "estimated")
    return replace(synthetic_report_data(), metrics=[replace(metric, **changes)])


@pytest.mark.parametrize("text", PATHS)
def test_a_path_in_a_note_is_refused(tmp_path: Path, text: str) -> None:
    with pytest.raises(ValueError, match="file path"):
        _write(tmp_path / "out", _with_note(text))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("field", ["title", "units", "assumption"])
def test_a_path_in_a_metric_is_refused(tmp_path: Path, field: str) -> None:
    with pytest.raises(ValueError, match="file path"):
        _write(tmp_path / "out", _with_metric(**{field: "/home/someone/one"}))


def test_a_path_in_a_reason_is_refused(tmp_path: Path) -> None:
    data = _without_sway(missing={"sway_m": "No file at /home/someone/one"})
    with pytest.raises(ValueError, match="file path"):
        _write(tmp_path / "out", data)


@pytest.mark.parametrize("name", ["/home/one", "Jane Doe", "a__b"])
def test_ids_and_labels_are_plain_identifiers(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="identifier"):
        _write(tmp_path / "out", _with_metric(id=name))
    data = synthetic_report_data()
    channel = Channel(np.zeros((121, 1)), "fitted", (name,))
    data = replace(data, channels={**data.channels, "joint_power_W": channel})
    with pytest.raises(ValueError, match="identifier"):
        _write(tmp_path / "other", data)


@pytest.mark.parametrize(
    "text",
    ["Speed in m/s and/or deg/s", "Torque in N m / rad", "Spin axis, (kg m)/s^2"],
)
def test_units_and_prose_with_slashes_are_kept(tmp_path: Path, text: str) -> None:
    _write(tmp_path / "out", _with_note(text), parquet=False)


@pytest.mark.parametrize(
    "change",
    [
        lambda m: m.update(golfer="Someone"),
        lambda m: m["channels"][0].update(source_path="/home/someone"),
        lambda m: m["tables"][0].update(source="one"),
        lambda m: m["inputs"][0].update(path="swing.c3d"),
        lambda m: m["inputs"][0].update(sha256="/home/someone/swing.c3d"),
        lambda m: m["inputs"][0].update(role="jane_doe"),
        lambda m: m.update(axes="right-handed, z up, millimetres"),
        lambda m: m.update(target_direction=[2.0, 0.0, 0.0]),
    ],
)
def test_an_addition_or_change_to_the_manifest_fails(
    tmp_path: Path, change: Callable[[dict[str, Any]], object]
) -> None:
    (capture := tmp_path / "file.c3d").write_bytes(b"synthetic")
    data = replace(synthetic_report_data(), inputs={"capture": capture})
    folder = _write(tmp_path / "out", data, parquet=False)
    manifest = _manifest(folder)
    change(manifest)
    _save_manifest(folder, manifest)
    _refused(folder, "schema|target_direction")


def test_a_path_edited_into_a_folder_fails(tmp_path: Path) -> None:
    folder = _write(tmp_path / "out", parquet=False)
    manifest = _manifest(folder)
    manifest["channels"][0]["note"] = "/home/someone/one"
    rows = _rows(folder / "data_dictionary.csv")
    rows[1][rows[0].index("note")] = "/home/someone/one"
    _save_rows(folder / "data_dictionary.csv", rows)
    _rehash(folder, manifest)
    _refused(folder, "file path")


# Smaller faults.


def test_a_table_listed_twice_fails(tmp_path: Path) -> None:
    folder = _write(tmp_path / "out", parquet=False)
    manifest = _manifest(folder)
    manifest["tables"].append(manifest["tables"][0])
    _save_manifest(folder, manifest)
    _refused(folder, "repeated")


def test_a_zero_dimensional_channel_is_a_value_error(tmp_path: Path) -> None:
    data = synthetic_report_data()
    channels = {**data.channels, "sway_m": Channel(np.asarray(1.0), "fitted")}
    with pytest.raises(ValueError, match="shape"):
        _write(tmp_path / "out", replace(data, channels=channels))


def test_a_setting_that_is_no_json_value_is_a_value_error(tmp_path: Path) -> None:
    data = replace(synthetic_report_data(), settings={"model": Path("one")})
    with pytest.raises(ValueError, match="settings"):
        _write(tmp_path / "out", data)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("value", [True, np.bool_(False), "1.0", None])
def test_a_metric_value_must_be_a_number(tmp_path: Path, value: Any) -> None:
    with pytest.raises(ValueError, match="carry"):
        _write(tmp_path / "out", _with_metric(value=value))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "direction", [(True, False, False), np.array([True, False, False])]
)
def test_a_boolean_target_direction_is_refused(tmp_path: Path, direction: Any) -> None:
    data = replace(synthetic_report_data(), target_direction=direction)
    with pytest.raises(ValueError, match="target_direction"):
        _write(tmp_path / "out", data)
    assert not list(tmp_path.iterdir())


def _axis(row: list[float]) -> ReportData:
    data = synthetic_report_data()
    values = np.tile([1.0, 0.0, 0.0], (121, 1))
    values[3] = row
    channels = {**data.channels, "axis_direction": Channel(values, "fitted")}
    return replace(data, channels=channels)


@pytest.mark.parametrize("row", [[2.0, 0.0, 0.0], [np.nan, 0.0, 0.0]])
def test_a_screw_axis_that_is_not_a_unit_vector_is_refused(
    tmp_path: Path, row: list[float]
) -> None:
    with pytest.raises(ValueError, match="unit"):
        _write(tmp_path / "out", _axis(row))


def test_a_wholly_missing_unit_vector_sample_is_a_gap(tmp_path: Path) -> None:
    _write(tmp_path / "out", _axis([np.nan] * 3))


def test_a_folder_without_channels_is_refused(tmp_path: Path) -> None:
    data = replace(synthetic_report_data(), channels={})
    with pytest.raises(ValueError, match="channel"):
        _write(tmp_path / "out", data)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("kind", ["events", "metrics"])
def test_a_repeated_scalar_id_is_refused(tmp_path: Path, kind: str) -> None:
    item = Scalar("impact", "Impact", 1.0, "s", "estimated")
    base, twice = synthetic_report_data(), [item, item]
    data = (
        replace(base, events=twice)
        if kind == "events"
        else replace(base, metrics=twice)
    )
    with pytest.raises(ValueError, match="unique"):
        _write(tmp_path / "out", data)
    assert not list(tmp_path.iterdir())
