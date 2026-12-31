"""Direct contract tests for strict CSV fill-in reading (epic #17175).

``fill_in`` previously had no direct tests (only indirect coverage through
``bench_sheet``/``study_*``). These pin the reader refusals: typed
``ContractError`` naming file/row/column, header rules, blank-row skipping,
identity checks, and number parsing (blank, non-numeric, non-finite, huge).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.shared.python.prediction_validation.errors import ContractError
from src.shared.python.prediction_validation.fill_in import (
    FillInRow,
    cell_error,
    check_identity,
    fill_in_text,
    identity_cells,
    parse_number,
    read_fill_in,
)
from src.shared.python.prediction_validation.study_plan import BlockPlan

pytestmark = pytest.mark.unit

COLUMNS = ("shot_id", "value")


def _write(tmp_path: Path, text: str, name: str = "fill.csv") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_fill_in_text_and_read_roundtrip(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        fill_in_text(COLUMNS, [{"shot_id": "s1", "value": "1.5"}]),
    )
    rows = read_fill_in(path, COLUMNS)
    assert rows == (FillInRow(2, {"shot_id": "s1", "value": "1.5"}),)


def test_read_skips_fully_blank_rows(tmp_path: Path) -> None:
    path = _write(tmp_path, "shot_id,value\ns1,1\n,\ns2,2\n")
    rows = read_fill_in(path, COLUMNS)
    assert [r.number for r in rows] == [2, 4]


def test_read_accepts_bom_and_any_column_order(tmp_path: Path) -> None:
    path = tmp_path / "bom.csv"
    path.write_bytes(b"\xef\xbb\xbfvalue,shot_id\n1,s1\n")
    rows = read_fill_in(path, COLUMNS)
    assert rows[0].cells == {"value": "1", "shot_id": "s1"}


def test_read_rejects_empty_file(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="is empty"):
        read_fill_in(_write(tmp_path, ""), COLUMNS)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("shot_id,shot_id\ns1,s1\n", "twice"),
        ("shot_id,other\ns1,x\n", "unknown column"),
        ("shot_id\ns1\n", "missing column"),
    ],
)
def test_read_rejects_bad_header(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(ContractError, match=match):
        read_fill_in(_write(tmp_path, text), COLUMNS)


def test_read_rejects_short_row_with_row_number(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="row 2"):
        read_fill_in(_write(tmp_path, "shot_id,value\ns1\n"), COLUMNS)


def test_parse_number_reads_plain_number(tmp_path: Path) -> None:
    row = FillInRow(3, {"value": "-2.5"})
    assert parse_number(tmp_path / "f.csv", row, "value") == -2.5


@pytest.mark.parametrize("text", ["", "abc", "nan", "inf", "1e999", "1" + "0" * 60])
def test_parse_number_refuses_bad_cells(tmp_path: Path, text: str) -> None:
    row = FillInRow(5, {"value": text})
    with pytest.raises(ContractError, match="row 5, column value"):
        parse_number(tmp_path / "f.csv", row, "value")


def test_cell_error_names_path_row_column(tmp_path: Path) -> None:
    err = cell_error(tmp_path / "f.csv", 7, "value", "bad")
    assert "row 7" in str(err) and "column value" in str(err)


def _shot():
    from src.shared.python.prediction_validation.fill_in import PlannedShot

    block = BlockPlan(
        block_id="b1",
        epoch_id="e1",
        golfer_id="g1",
        shaft_sequence=("sh1",),
        shots_per_shaft=3,
        warm_up_shots=1,
    )
    return PlannedShot(block, "sh1", 0, block.shot_ids("sh1")[0], False)


def test_identity_cells_match_plan_shape() -> None:
    cells = identity_cells(_shot())
    assert cells["shot_id"] == "b1/sh1/001"
    assert cells["block_id"] == "b1"
    assert cells["visit"] == "1"  # visits count from 0 internally, 1 in the file
    assert cells["warm_up"] == "no"


def test_check_identity_accepts_match_and_refuses_change(tmp_path: Path) -> None:
    shot = _shot()
    good = FillInRow(2, identity_cells(shot))
    check_identity(tmp_path / "f.csv", good, shot)  # must not raise
    changed = FillInRow(2, {**identity_cells(shot), "shot_id": "other"})
    with pytest.raises(ContractError, match="shot_id"):
        check_identity(tmp_path / "f.csv", changed, shot)
