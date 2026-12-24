"""The fill-in file of a shaft bench record. Every number here is made up."""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.bench_sheet import (
    bench_record_from_sheet,
    bench_sheet_text,
)
from src.shared.python.prediction_validation.errors import ContractError
from tests.unit.prediction_validation.paired_study_fixtures import BENCH

pytestmark = pytest.mark.unit


def _value_of(document: Any, path: str) -> str:
    for part in path.split("."):
        document = document[int(part)] if isinstance(document, list) else document[part]
    return str(document).lower() if isinstance(document, bool) else str(document)


def _filled(tmp_path: Path, **edits: str) -> tuple[Path, Path]:
    """Return a sheet holding the numbers of a fixture record, and its raw data."""
    record = BENCH[0].to_dict()
    stations = len(record["bending_stiffness"]["stations"])
    torsion = record["torsional_stiffness"].get("stations")
    text = bench_sheet_text(
        "ref", stations=stations, torsion_stations=len(torsion or ())
    )
    rows = list(csv.DictReader(io.StringIO(text)))
    for row in rows:
        assert row["value"] == "" or row["field"] == "shaft_id"
        row["value"] = edits.get(row["field"], _value_of(record, row["field"]))
    sheet = tmp_path / "bench-ref.csv"
    with sheet.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    raw = tmp_path / "raw.bin"
    raw.write_bytes(b"loads and deflections")
    return sheet, raw


def test_a_filled_sheet_gives_the_record_with_the_digest_of_the_raw_data(
    tmp_path: Path,
) -> None:
    sheet, raw = _filled(tmp_path)
    record = bench_record_from_sheet(sheet, raw)
    expected = BENCH[0].to_dict() | {
        "raw_data_sha256": hashlib.sha256(raw.read_bytes()).hexdigest()
    }
    assert record.to_dict() == expected


@pytest.mark.parametrize(
    ("field", "value", "words"),
    [
        ("length.value", "", "length.value"),
        ("length.value", "long", "not a number"),
        ("length.procedure.repeats", "2.5", "whole number"),
        ("measured", "yes", "true or false"),
        ("length.procedure.repeats", "2", "repeats"),
        ("length.value", "45", "length 45 m lies outside 0.5 to 1.5 m.*unit"),
        ("length.value", "114.3", "length 114.3 m"),
        ("mass.value", "65", "mass 65 kg"),
        ("mass.value", "2.3", "mass 2.3 kg"),
        ("clamped_frequency.frequency.value", "250", "clamped_frequency 250 Hz"),
        ("clamped_frequency.tip_mass_kg", "205", "tip_mass_kg 205 kg"),
        ("bending_stiffness.stations.0.value", "3400", "stiffness 3400 N"),
    ],
)
def test_a_bad_entry_is_refused(
    tmp_path: Path, field: str, value: str, words: str
) -> None:
    sheet, raw = _filled(tmp_path, **{field: value})
    with pytest.raises(ContractError, match=words):
        bench_record_from_sheet(sheet, raw)


def test_an_unknown_field_is_refused(tmp_path: Path) -> None:
    sheet, raw = _filled(tmp_path)
    sheet.write_text(sheet.read_text("utf-8") + "colour,red,\n", encoding="utf-8")
    with pytest.raises(ContractError, match="colour"):
        bench_record_from_sheet(sheet, raw)
