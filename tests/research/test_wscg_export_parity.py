"""Strict parity tests for the portable WSCG CSV export verifier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scripts.research.proximal_distal_energy.verify_wscg_export_parity import (
    CASE_NAMES,
    ParityError,
    REFERENCE_DIRECTORY,
    compare_case,
    compare_directories,
    load_export,
)

pytestmark = pytest.mark.unit

# Claude exact-head CHANGES_REQUESTED at 19fe6a59e6 finding 2: the gate is only
# meaningful if the shipped reference really is full-swing resolution. Measured
# from the tracked archive, BASE/ZTCF/DELTA .mat tables are 2801 rows.
REFERENCE_SHAPE = (2801, 76)
# generate_ztcf_data emits one row per killswitch activation: loop index
# 0..28 scaled by ztcf_time_scale=100, i.e. 0 to 0.28 s (29 rows).
ZTCF_SWEEP_ROWS = 29

HEADER = ("time_s", "force_x_n", "force_y_n")
VALUES = np.array([[0.0, 1.0, 2.0], [0.1, 3.0, 4.0]])


def write_case(directory: Path, case: str, values: np.ndarray = VALUES) -> Path:
    """Write one synthetic export with the shared header."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{case}.csv"
    np.savetxt(path, values, delimiter=",", header=",".join(HEADER), comments="")
    return path


def write_cache(directory: Path) -> Path:
    """Write a complete three-case cache."""
    for case in CASE_NAMES:
        write_case(directory, case)
    return directory


def test_identical_cache_verifies(tmp_path: Path) -> None:
    reports = compare_directories(
        write_cache(tmp_path / "reference"), write_cache(tmp_path / "candidate")
    )

    assert [report[0] for report in reports] == sorted(CASE_NAMES)


def test_one_ulp_change_fails_with_location(tmp_path: Path) -> None:
    reference = write_case(tmp_path / "reference", "base")
    changed = VALUES.copy()
    changed[1, 2] = np.nextafter(changed[1, 2], np.inf)

    with pytest.raises(ParityError, match=r"row 1, column force_y_n"):
        compare_case(reference, write_case(tmp_path / "candidate", "base", changed))


def test_nan_positions_must_match(tmp_path: Path) -> None:
    reference_values = VALUES.copy()
    reference_values[0, 0] = np.nan
    reference = write_case(tmp_path / "reference", "base", reference_values)

    compare_case(reference, write_case(tmp_path / "matched", "base", reference_values))
    with pytest.raises(ParityError, match="row 0, column time_s"):
        compare_case(reference, write_case(tmp_path / "finite", "base", VALUES))


def test_column_order_change_fails(tmp_path: Path) -> None:
    reference = write_case(tmp_path / "reference", "base")
    candidate = tmp_path / "candidate" / "base.csv"
    candidate.parent.mkdir()
    candidate.write_text("force_x_n,time_s,force_y_n\n1,0,2\n", encoding="utf-8")

    with pytest.raises(ParityError, match="column names or order changed"):
        compare_case(reference, candidate)


def test_row_count_change_fails(tmp_path: Path) -> None:
    reference = write_case(tmp_path / "reference", "base")
    candidate = write_case(tmp_path / "candidate", "base", VALUES[:1])

    with pytest.raises(ParityError, match="shape changed"):
        compare_case(reference, candidate)


def test_incomplete_cache_is_rejected(tmp_path: Path) -> None:
    write_case(tmp_path / "candidate", "base")

    with pytest.raises(ValueError, match="must contain exactly"):
        compare_directories(write_cache(tmp_path / "reference"), tmp_path / "candidate")


def write_shaped_case(path: Path, header: tuple[str, ...], values: np.ndarray) -> Path:
    """Write one candidate CSV carrying the reference header and given values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, values, delimiter=",", header=",".join(header), comments="")
    return path


def test_shipped_reference_cache_is_full_swing_resolution() -> None:
    """Claude finding 2 evidence: certify the reference the gate compares against."""
    for case in CASE_NAMES:
        names, values = load_export(REFERENCE_DIRECTORY / f"{case}.csv")
        assert values.shape == REFERENCE_SHAPE, case
        assert len(names) == REFERENCE_SHAPE[1], case


def test_gate_rejects_pipeline_killswitch_sweep_height(tmp_path: Path) -> None:
    """A pipeline-shaped ZTCF sweep cannot satisfy the archived-cache gate.

    The killswitch sweep carries one row per activation while the portable
    cache stores the uniformly resampled full-swing table, so the gate must
    reject it on shape rather than silently comparing a partial table.
    """
    reference = REFERENCE_DIRECTORY / "ztcf.csv"
    header, _reference_values = load_export(reference)
    sweep = np.zeros((ZTCF_SWEEP_ROWS, len(header)))
    candidate = write_shaped_case(tmp_path / "candidate" / "ztcf.csv", header, sweep)

    with pytest.raises(ParityError, match=r"shape changed to \(29, 76\)"):
        compare_case(reference, candidate)


def test_gate_accepts_full_resolution_tables(tmp_path: Path) -> None:
    """The gate passes only when the candidate carries the cache's resolution."""
    reference = REFERENCE_DIRECTORY / "ztcf.csv"
    header, reference_values = load_export(reference)
    candidate = write_shaped_case(
        tmp_path / "candidate" / "ztcf.csv", header, reference_values
    )

    case, rows, columns = compare_case(reference, candidate)

    assert (case, rows, columns) == ("ztcf", *REFERENCE_SHAPE)
