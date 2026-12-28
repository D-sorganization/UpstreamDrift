"""Sectioned text fixtures contain invented labels and measurements only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.shared.python.motion_pipeline.inspect_rw3 import inspect_rw3, main

pytestmark = pytest.mark.unit

HEADER = (
    "[Subject]\nHidden Person, Hidden Club\n[Notes]\nrate=17 right_handed_y_up\n"
    "[Sample Rate]\n125.5\n[Units]\ncms\n[Samples]\n2\n"
    "[Items]\n2\n[Subitems]\n2\n[Event Channels]\n0\n"
)
LABELS = "secret1|X\tsecret1|Y\tsecret2|X\tsecret2|Y\t\n"
ROWS = "0.12345678\t1\t2\t3\n4\t5\t6\t7\n8\t9\t-3.1e-4\t0\n"


def _capture(tmp_path: Path, text: str) -> Path:
    file = tmp_path / "Private-Name.rw3"
    file.write_bytes(text.replace("\n", "\r\n").encode())
    return file


def test_cli_keeps_both_counts_and_discards_all_source_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An extra numeric row is evidence, never a reason to silently crop."""
    file = _capture(tmp_path, HEADER + "[Data]\n" + LABELS + ROWS)
    original = file.read_bytes()
    assert main([str(file)]) == 0
    output = capsys.readouterr().out
    assert all(
        s not in output
        for s in ("Hidden", "secret", "Private", "0.12345678", str(tmp_path))
    )
    result = json.loads(output)
    assert result["rate_hz_hint"] == 125.5
    assert result["units_hint"] == "centimeters"
    assert result["handedness_hint"] is None
    assert result["channel_count_hint"] == 4
    assert result["frame_count_hint"] is None
    assert result["declared_samples"] == 2
    assert result["event_channels"] == 0
    assert result["observed_rows"] == 3
    assert result["malformed_rows"] == 0
    assert result["sample_count_delta"] == 1
    assert result["column_count_delta"] == 0
    assert file.read_bytes() == original


def test_inspection_reaches_past_sniff_buffer_and_stops_at_next_section(
    tmp_path: Path,
) -> None:
    """Only rows in the data section qualify as observed rows."""
    text = (
        "[Notes]\n" + "a" * 9500 + "\n" + HEADER.replace("[Samples]\n2", "[Samples]\n3")
    )
    file = _capture(
        tmp_path, text + "[DATA]\n" + LABELS + ROWS + "\n[Extra]\n5\t6\t7\t8"
    )
    result = inspect_rw3(file)
    assert result.channel_count_hint == 4
    assert result.frame_count_hint == 3
    assert result.model_dump()["sample_count_delta"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        "1\t2",
        "1\t2\t3\t",
        "1\t2\t\t3",
        "1\t2\t3\t4\t5",
        "inf\t2\t3\t4",
        "1\t2\tNaN\t4",
        "1\t2\t3\tprivate",
    ],
)
def test_malformed_rows_suppress_frame_hint(tmp_path: Path, bad: str) -> None:
    """Never certify dimensions with incomplete or non-finite measurements."""
    text = HEADER + "[Data]\n" + LABELS + "0\t1\t2\t3\n" + bad
    result = inspect_rw3(_capture(tmp_path, text)).model_dump()
    assert result["malformed_rows"] == 1
    assert result["observed_rows"] == 2
    assert result["frame_count_hint"] is None


def test_conflicting_sections_and_malformed_fields_do_not_leak_into_hints(
    tmp_path: Path,
) -> None:
    """A duplicate rate or untrusted value must not be guessed."""
    extra = "[Sample Rate]\n240\n[Units]\nsecret\n[Samples]\n" + "9" * 5000 + "\n"
    result = inspect_rw3(
        _capture(tmp_path, HEADER + extra + "[Data]\n" + LABELS + ROWS)
    ).model_dump()
    assert result["rate_hz_hint"] is None
    assert result["units_hint"] is None
    assert result["declared_samples"] is None
    assert result["sample_count_delta"] is None
    assert result["frame_count_hint"] is None


def test_wrong_width_is_visible_and_suppresses_comparable_counts(
    tmp_path: Path,
) -> None:
    """A table must match the declared item topology for a channel hint."""
    header = HEADER.replace("[Items]\n2", "[Items]\n3")
    result = inspect_rw3(
        _capture(tmp_path, header + "[Data]\n" + LABELS + ROWS)
    ).model_dump()
    assert result["column_count_delta"] == -2
    assert result["channel_count_hint"] is None
    assert result["frame_count_hint"] is None


@pytest.mark.parametrize(
    "table",
    [
        "",
        "a\tb\t\td\n",
        "a\tb\tb\td\n",
        "1\t2\t3\t4\n",
        LABELS + ROWS + "[Data]\n" + LABELS + ROWS,
    ],
)
def test_missing_or_ambiguous_table_is_not_a_valid_capture(
    tmp_path: Path, table: str
) -> None:
    """Ambiguous tables cannot justify channel or frame counts."""
    result = inspect_rw3(_capture(tmp_path, HEADER + "[Data]\n" + table))
    assert result.channel_count_hint is None
    assert result.frame_count_hint is None


def test_empty_data_section_never_reads_the_next_section(tmp_path: Path) -> None:
    """The heading and lines after an empty table are not labels and samples."""
    header = HEADER.replace("[Samples]\n2", "[Samples]\n1").replace("\n2\n", "\n1\n")
    file = _capture(tmp_path, header + "[Data]\n[Extra]\n12.5\n")
    result = inspect_rw3(file).model_dump()
    assert result["declared_items"] == result["declared_subitems"] == 1
    assert result["observed_columns"] is None
    assert result["observed_rows"] is None
    assert result["frame_count_hint"] is None


def test_bracketed_row_is_counted_as_malformed(tmp_path: Path) -> None:
    """A damaged row must not end the table and certify the rows before it."""
    header = HEADER.replace("[Samples]\n2", "[Samples]\n1")
    table = LABELS + "0\t1\t2\t3\n[4\t5\t6\t7]\n8\t9\t10\t11\n"
    result = inspect_rw3(_capture(tmp_path, header + "[Data]\n" + table)).model_dump()
    assert result["observed_rows"] == 3
    assert result["malformed_rows"] == 1
    assert result["frame_count_hint"] is None


def test_csv_manifest_keeps_its_original_shape(tmp_path: Path) -> None:
    """Non-sectioned records keep the v1 output contract."""
    file = _capture(tmp_path, "RATE_HZ: 100\nUNITS: m\ntime,x,y,z\n0,1,2,3\n")
    result = inspect_rw3(file).model_dump()
    assert "observed_rows" not in result
    assert result["channel_count_hint"] == 3


def test_missing_field_never_consumes_the_next_key(tmp_path: Path) -> None:
    """Keep valid neighbouring fields independent of broken declarations."""
    header = HEADER.replace("125.5\n", "")
    result = inspect_rw3(_capture(tmp_path, header + "[Data]\n" + LABELS + ROWS))
    assert result.rate_hz_hint is None
    assert result.units_hint == "centimeters"


def test_all_missing_cells_are_a_bad_row_not_a_blank_line(tmp_path: Path) -> None:
    """Explicit empty tab-separated cells still occupy a record."""
    header = HEADER.replace("[Samples]\n2", "[Samples]\n3")
    table = LABELS + ROWS + "\t\t\t\n"
    result = inspect_rw3(_capture(tmp_path, header + "[Data]\n" + table)).model_dump()
    assert result["observed_rows"] == 4
    assert result["malformed_rows"] == 1
    assert result["frame_count_hint"] is None


def test_partial_numeric_record_cannot_be_a_header(tmp_path: Path) -> None:
    """A nonfinite sample among numeric cells cannot establish a valid table."""
    table = "1\t2\t3\tnan\n" + ROWS
    result = inspect_rw3(_capture(tmp_path, HEADER + "[Data]\n" + table))
    assert result.channel_count_hint is None
