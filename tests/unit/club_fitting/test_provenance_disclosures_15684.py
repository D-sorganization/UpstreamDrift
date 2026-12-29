"""EI provenance and scientific disclosures in the headless fitting outputs (#15684).

Every shaft-flex and club-fitting payload must state that the EI profile is
synthesised from frequency ratings rather than measured on a bench
(``default_not_measured``), and carry the two limits the owner requires with
every result: the hands follow one matched motion (the golfer does not adapt to
the shaft) and the capture already contains the real shaft bend that the fit
absorbed.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.club_fitting.__main__ import write_outputs
from src.shared.python.club_fitting.flex_sweep import (
    DISCLOSURES,
    EI_PROVENANCE_DEFAULT,
    EI_PROVENANCES,
    FlexRow,
    _row,
)
from src.shared.python.club_fitting.grip_driven_shaft import ShaftRun
from src.shared.python.club_fitting.shaft_report import (
    SweepResult,
    load_sweep_result,
    write_report,
)

pytestmark = pytest.mark.unit


def _run() -> ShaftRun:
    """A minimal ShaftRun with a small constant bend and no head motion."""
    times = np.linspace(-0.1, 0.02, 6)
    bend = np.full(6, 0.02)
    defl = np.column_stack([bend, np.zeros(6), np.zeros(6)])
    vec, rot = np.zeros((6, 3)), np.tile(np.eye(3), (6, 1, 1))
    zero = np.zeros(6)
    return ShaftRun(
        times, np.zeros((6, 8)), defl, vec, vec, vec, vec, rot, rot,
        zero, zero, zero, np.array([]),
    )  # fmt: skip


def _row_with(provenance: str) -> FlexRow:
    return dataclasses.replace(
        _row("Stiff", 258.0, _run(), 0.0, None), ei_profile_provenance=provenance
    )


def test_the_default_ei_provenance_is_not_measured() -> None:
    """#15684 / #15150 C8: no sourced bench EI data exists, so never claim it."""
    assert EI_PROVENANCE_DEFAULT == "default_not_measured"
    assert EI_PROVENANCES == ("default_not_measured", "measured_bench_ei_v1")
    assert _row("Stiff", 258.0, _run(), 0.0, None).ei_profile_provenance == (
        EI_PROVENANCE_DEFAULT
    )


def test_the_owner_limits_are_disclosed() -> None:
    text = " ".join(DISCLOSURES.values()).lower()
    assert "same" in text and "adapt" in text
    assert "capture" in text and "bend" in text
    assert set(DISCLOSURES) == {
        "open_loop_same_motion_assumption",
        "capture_absorbed_bend_caveat",
        "start_state_lead_in_sensitivity",
    }
    assert "lead-in" in DISCLOSURES["start_state_lead_in_sensitivity"].lower()
    assert all(value.strip() for value in DISCLOSURES.values())


def test_a_flex_row_records_its_provenance() -> None:
    record = _row("Stiff", 258.0, _run(), 0.0, None).record()
    assert record["ei_profile_provenance"] == EI_PROVENANCE_DEFAULT


def test_the_sweep_json_carries_provenance_and_disclosures(tmp_path: Path) -> None:
    json_path, _ = write_outputs([_row_with(EI_PROVENANCE_DEFAULT)], tmp_path)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["ei_profile_provenance"] == "default_not_measured"
    assert payload["disclosures"] == DISCLOSURES
    assert payload["rows"][0]["ei_profile_provenance"] == "default_not_measured"


def test_sweep_result_round_trips_provenance_and_disclosures(tmp_path: Path) -> None:
    json_path, _ = write_outputs([_row_with(EI_PROVENANCE_DEFAULT)], tmp_path)
    result = load_sweep_result(json_path)
    assert result.ei_profile_provenance == "default_not_measured"
    assert result.disclosures == DISCLOSURES


def test_sweep_result_defaults_to_no_provenance_for_old_files() -> None:
    result = SweepResult(({"flex": "Stiff"},), {})
    assert result.ei_profile_provenance == ""
    assert result.disclosures == {}


def test_the_report_json_and_markdown_carry_provenance_and_disclosures(
    tmp_path: Path,
) -> None:
    sweep_path, _ = write_outputs([_row_with(EI_PROVENANCE_DEFAULT)], tmp_path)
    result = load_sweep_result(sweep_path)
    out = tmp_path / "report"
    paths = write_report(result, out)
    table = json.loads((out / "shaft_report.json").read_text(encoding="utf-8"))
    assert table["ei_profile_provenance"] == "default_not_measured"
    assert table["disclosures"] == DISCLOSURES
    markdown = (out / "shaft_report.md").read_text(encoding="utf-8")
    assert "default_not_measured" in markdown
    assert "same" in markdown.lower() and "capture" in markdown.lower()
    assert all(path.exists() for path in paths)


def test_write_report_rejects_a_sweep_without_a_provenance(tmp_path: Path) -> None:
    result = SweepResult(({"flex": "Stiff"},), {})
    with pytest.raises(ValueError, match="provenance"):
        write_report(result, tmp_path)
