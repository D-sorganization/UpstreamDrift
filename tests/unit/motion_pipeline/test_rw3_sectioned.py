"""Synthetic sectioned text only. No captured trajectories or subject metadata."""

import json
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_pipeline.inspect_rw3 import inspect_rw3, main
from src.shared.python.motion_pipeline.sources import UnverifiedRW3SchemaError, load_any

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _report(tmp_path: Path, text: str) -> dict[str, Any]:
    path = tmp_path / "private_path.rw3"
    path.write_text(text, encoding="utf-8")
    return inspect_rw3(path).model_dump()


def test_sectioned_cli_keeps_counts_separate_and_identifiers_private(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "private_path.rw3"
    path.write_text(
        "\ufeff[Header]\r\nSubject=private_name,alias\r\n"
        "Comment=rate=99 units=m right_handed_z_up\r\n"
        "Sampling Rate = 240 Hz\r\nLength Units = mm\r\nFrames=2\r\n"
        "ItemCount=2\r\n[Items]\r\nItem1=private_item\r\nItem2=other\r\n"
        "[Data]\r\nFrame\tTime\tprivate_x\tprivate_y\tprivate_z\r\n"
        "0\t0\t81234.5\t1\t2\r\n1\t.004\t3\t4\t5\r\n2\t.008\t6\t7\t8\r\n"
        "[Notes]\r\nprivate_note=anything\r\n",
        encoding="utf-8",
    )
    before = path.read_bytes()
    assert main([str(path)]) == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert all(
        secret not in out for secret in ("private", "81234", str(tmp_path), "alias")
    )
    payload = json.loads(out)
    assert payload["rate_hz_hint"] == 240
    assert payload["units_hint"] == "millimeters"
    assert payload["handedness_hint"] is None
    assert payload["channel_count_hint"] == 3
    assert payload["frame_count_hint"] == 2
    table = payload["table"]
    assert table["declared_items"] == table["observed_items"] == 2
    assert table["declared_frames"] == 2
    assert table["observed_rows"] == 3
    assert table["column_count"] == 5
    assert table["malformed_rows"] == 0
    assert table["discrepancies"] == ["frame_count"]
    assert path.read_bytes() == before
    with pytest.raises(UnverifiedRW3SchemaError):
        load_any(path)


def test_bad_cells_and_ragged_rows_keep_physical_counts(tmp_path: Path) -> None:
    result = _report(
        tmp_path,
        "[Metadata]\nRate_Hz: 120\nUnits: cm\nSample Count=6\nItems=2\n"
        "[Items]\n1=private_identifier\n[Data]\nFrame\tX\tY\n"
        "0\t1\t2\n1\t\t4\n2\t5\t\n3\t6\n4\t7\t8\t9\n5\tNaN\tbad\n",
    )
    assert result["units_hint"] == "centimeters"
    assert result["rate_hz_hint"] == 120
    table = result["table"]
    assert table["observed_rows"] == 6
    assert table["malformed_rows"] == 5
    assert table["min_columns"] == 2 and table["max_columns"] == 4
    assert table["observed_items"] == 1
    assert set(table["discrepancies"]) == {"item_count", "malformed_rows"}
    assert "private_identifier" not in json.dumps(result)


@pytest.mark.parametrize("block", ["", "[Data]\n", "[Data]\nFrame\tX\n"])
def test_incomplete_table_and_invalid_hints(tmp_path: Path, block: str) -> None:
    result = _report(
        tmp_path,
        "[General]\nRate=1e999\nUnits=mm-private\nItemCount=-2\n"
        "Frames=2abc\nComment=private,secret,other\n" + block,
    )
    assert result["rate_hz_hint"] is None and result["units_hint"] is None
    assert result["frame_count_hint"] is None
    table = result["table"]
    assert table["declared_items"] is None
    assert table["observed_rows"] == 0
    assert set(table["discrepancies"]) >= {"invalid_metadata", "empty_table"}


def test_full_scan_duplicate_declarations_and_missing_header(tmp_path: Path) -> None:
    result = _report(
        tmp_path,
        "[Header]\nRate=120\nFPS=90\nFrames=2100\n[Data]\n" + "1\t2\n" * 2100,
    )
    assert result["rate_hz_hint"] is None
    assert result["channel_count_hint"] is None
    table = result["table"]
    assert table["observed_rows"] == 2100
    assert set(table["discrepancies"]) == {"invalid_metadata", "missing_header"}


def test_generic_ascii_and_binary_keep_their_manifest_shape(tmp_path: Path) -> None:
    for text in ("Rate: 50\nframe,x,y\n0,1,2\n", "\x00\x01raw"):
        assert "table" not in _report(tmp_path, text)


def test_invalid_header_is_distinct_from_a_missing_header(tmp_path: Path) -> None:
    result = _report(
        tmp_path,
        "[Header]\nFrames=1\n[Data]\nFrame\t\tprivate_z\n1\t2\t3\n",
    )
    assert result["channel_count_hint"] is None
    assert result["table"]["observed_rows"] == 1
    assert result["table"]["discrepancies"] == ("invalid_header",)


def test_item_sections_are_counted_without_reading_their_values(tmp_path: Path) -> None:
    result = _report(
        tmp_path,
        "[File Info]\nNumber of Items=2\nNumber of Frames=1\n"
        "[Item 1]\nName=private\nRate=999\n[Item 2]\nName=other\n"
        "[Data]\nTime,X,Y\n0,1,2\n",
    )
    assert result["table"]["observed_items"] == 2
    assert result["table"]["discrepancies"] == ()
    assert result["rate_hz_hint"] is None
    assert "private" not in json.dumps(result)
