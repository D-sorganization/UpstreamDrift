"""Report data contract: written folder, dictionary and validation (#18229)."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.tools.swing_report_package.catalog import load_catalog
from src.tools.swing_report_package.report_data import (
    Channel,
    validate_report_data,
    write_report_data,
)
from src.tools.swing_report_package.report_data_fixture import synthetic_report_data

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("package") / "report_data"
    return write_report_data(synthetic_report_data(), out).parent


def _with(name: str, channel: Channel):
    data = synthetic_report_data()
    return replace(data, channels={**data.channels, name: channel})


def test_fixture_covers_every_showcase_video(folder: Path) -> None:
    manifest = validate_report_data(folder)
    coverage = {row["video"]: row["missing"] for row in manifest["coverage"]}
    assert set(coverage) == set(load_catalog().showcase)
    assert not any(coverage.values())
    columns = {c["id"]: c["columns"] for c in manifest["channels"]}
    assert columns["external_F"][1] == "external_F__lead_foot__y"
    assert columns["plane_force_N"][1] == "plane_force_N__normal"


def test_csv_and_parquet_hold_the_same_numbers(folder: Path) -> None:
    held = [table["files"] for table in validate_report_data(folder)["tables"]]
    pairs = [files for files in held if "parquet" in files]
    assert len(pairs) == 6
    for files in pairs:
        csv = pd.read_csv(folder / files["csv"]["path"], float_precision="round_trip")
        parquet = pd.read_parquet(folder / files["parquet"]["path"])
        pd.testing.assert_frame_equal(csv, parquet, check_exact=True)


def test_gaps_stay_empty_and_missing_channels_are_listed(tmp_path: Path) -> None:
    values = np.arange(121.0)
    values[3] = np.nan
    data = _with("closure_deg_s", Channel(values, "fitted"))
    channels = {k: v for k, v in data.channels.items() if k != "sway_m"}
    data = replace(data, channels=channels, missing={"sway_m": "Not tracked"})
    write_report_data(data, tmp_path / "out")
    coverage = validate_report_data(tmp_path / "out")["coverage"]
    assert {r["video"]: r["missing"] for r in coverage}["sway"] == ["sway_m"]
    table = pd.read_csv(tmp_path / "out" / "kinematics.csv")
    assert list(table["closure_deg_s"].isna().to_numpy().nonzero()[0]) == [3]


def test_inputs_are_hashed_and_no_path_is_written(tmp_path: Path) -> None:
    (capture := tmp_path / "private_name.c3d").write_bytes(b"synthetic")
    data = replace(synthetic_report_data(), inputs={"capture": capture})
    text = write_report_data(data, tmp_path / "out").read_text(encoding="utf-8")
    assert "private_name" not in text and '"role": "capture"' in text
    leaky = replace(data, settings={"model": str(capture)})
    with pytest.raises(ValueError, match="local path"):
        write_report_data(leaky, tmp_path / "leaky")


BAD = [
    ("made_up", Channel(np.zeros(121), "fitted"), "not in the dictionary"),
    ("sway_m", Channel(np.zeros(121), "guessed"), "guessed"),
    ("sway_m", Channel(np.zeros(5), "fitted"), "shape"),
    ("sway_m", Channel(np.full(121, np.inf), "fitted"), "infinite"),
    ("joint_power_W", Channel(np.zeros((121, 2)), "fitted"), "labels"),
    ("segment_quat_wxyz", Channel(np.ones((121, 4)), "fitted", ("a",)), "unit"),
]


@pytest.mark.parametrize(("name", "channel", "message"), BAD)
def test_bad_channels_leave_no_folder(
    tmp_path: Path, name: str, channel: Channel, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        write_report_data(_with(name, channel), tmp_path / "out")
    assert not list(tmp_path.iterdir())


def _csv(manifest: dict) -> dict:
    return manifest["tables"][0]["files"]["csv"]


EDITS = [
    (lambda m: m["channels"][0].update(units="lbf"), "dictionary"),
    (lambda m: m["channels"].pop(), "undeclared"),
    (lambda m: m.update(schema_version="2.0.0"), "schema"),
    (lambda m: _csv(m).update(path="../x"), "schema"),
    (lambda m: _csv(m).update(path="metrics.csv"), "changed"),
    (lambda m: m.update(settings={"plane": "raw"}), "schema"),
    (lambda m: m.pop("settings_sha256"), "schema"),
    (lambda m: m.pop("synthetic"), "schema"),
    (lambda m: m.pop("coverage"), "schema"),
]


@pytest.mark.parametrize(("change", "message"), EDITS)
def test_an_edited_manifest_fails(tmp_path: Path, change, message: str) -> None:
    path = write_report_data(synthetic_report_data(), tmp_path / "out", parquet=False)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        validate_report_data(path.parent)


def test_a_folder_is_never_overwritten(folder: Path) -> None:
    with pytest.raises(ValueError, match="already exists"):
        write_report_data(synthetic_report_data(), folder)


def test_settings_are_recorded_by_digest_only(tmp_path: Path) -> None:
    data = replace(synthetic_report_data(), settings={"b": "raw-marker", "a": 2})
    path = write_report_data(data, tmp_path / "out", parquet=False)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    digest = hashlib.sha256(b'{"a": 2, "b": "raw-marker"}').hexdigest()
    assert manifest["settings_sha256"] == f"sha256:{digest}"
    assert "settings" not in manifest
    assert not [
        f.name for f in path.parent.iterdir() if b"raw-marker" in f.read_bytes()
    ]


def _bytes(folder: Path) -> dict[str, bytes]:
    return {file.name: file.read_bytes() for file in folder.iterdir()}


def test_a_supplied_time_makes_the_folder_byte_stable(tmp_path: Path) -> None:
    hour = timezone(timedelta(hours=1))
    times = [
        datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        datetime(2026, 1, 2, 4, 4, 5, tzinfo=hour),  # the same instant
    ]
    folders = [tmp_path / "a", tmp_path / "b"]
    for out, when in zip(folders, times, strict=True):
        write_report_data(synthetic_report_data(), out, generated_utc=when)
    assert _bytes(folders[0]) == _bytes(folders[1])
    manifest = validate_report_data(folders[0])
    assert manifest["generated_utc"] == "2026-01-02T03:04:05+00:00"
    texts = [v for k, v in _bytes(folders[0]).items() if not k.endswith(".parquet")]
    assert not any(b"\r" in text for text in texts)  # the same on every platform


def test_a_time_without_a_zone_is_refused(tmp_path: Path) -> None:
    when = datetime(2026, 1, 2, 3, 4, 5)
    with pytest.raises(ValueError, match="time zone"):
        write_report_data(synthetic_report_data(), tmp_path / "out", generated_utc=when)
    assert not list(tmp_path.iterdir())


def _add_csv_column(path: Path) -> None:
    head, *rows = path.read_text(encoding="utf-8").splitlines()
    lines = [f"{head},undeclared", *(f"{row},1" for row in rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _add_parquet_column(path: Path) -> None:
    pd.read_parquet(path).assign(undeclared=1.0).to_parquet(path, index=False)


@pytest.mark.parametrize(
    ("kind", "add"), [("csv", _add_csv_column), ("parquet", _add_parquet_column)]
)
def test_an_added_column_fails_even_with_a_new_hash(
    tmp_path: Path, kind: str, add
) -> None:
    path = write_report_data(synthetic_report_data(), tmp_path / "out")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    file = manifest["tables"][0]["files"][kind]
    add(path.parent / file["path"])
    digest = hashlib.sha256((path.parent / file["path"]).read_bytes()).hexdigest()
    file["sha256"] = f"sha256:{digest}"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="undeclared"):
        validate_report_data(path.parent)
