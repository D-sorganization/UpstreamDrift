"""Verify a portable WSCG CSV export against the archived cache exactly."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CASE_NAMES = ("base", "ztcf", "delta")
DELIMITER = ","
REFERENCE_DIRECTORY = (
    Path(__file__).resolve().parents[3]
    / "docs/research/proximal_distal_energy_transfer/data/wscg_two_hand_raw"
)


class ParityError(AssertionError):
    """Raised when a candidate export differs from the reference."""


def load_export(path: Path) -> tuple[tuple[str, ...], np.ndarray]:
    """Load one CSV export, returning its ordered header and value matrix."""
    if not path.is_file():
        raise ValueError(f"export does not exist: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError(f"export must contain a header and data: {path}")
    names = tuple(lines[0].split(DELIMITER))
    if not names or any(not name for name in names):
        raise ValueError(f"export has an invalid header: {path}")
    values = np.loadtxt(path, delimiter=DELIMITER, skiprows=1, ndmin=2)
    if values.shape[1] != len(names):
        raise ValueError(f"export has {values.shape[1]} columns, expected {len(names)}")
    return names, values


def compare_case(reference: Path, candidate: Path) -> tuple[str, int, int]:
    """Compare one reference CSV with its candidate using zero tolerance."""
    if reference.name != candidate.name:
        raise ValueError("reference and candidate must name the same case")
    reference_names, reference_values = load_export(reference)
    candidate_names, candidate_values = load_export(candidate)
    if reference_names != candidate_names:
        raise ParityError(f"{candidate.name}: column names or order changed")
    if reference_values.shape != candidate_values.shape:
        raise ParityError(
            f"{candidate.name}: shape changed to {candidate_values.shape}"
        )
    mismatch = ~(
        (reference_values == candidate_values)
        | (np.isnan(reference_values) & np.isnan(candidate_values))
    )
    if np.any(mismatch):
        row, column = (int(index) for index in np.argwhere(mismatch)[0])
        raise ParityError(
            f"{candidate.name}: row {row}, column {reference_names[column]} is "
            f"{candidate_values[row, column]!r}, expected "
            f"{reference_values[row, column]!r}"
        )
    return candidate.stem, reference_values.shape[0], reference_values.shape[1]


def compare_directories(
    reference: Path, candidate: Path
) -> tuple[tuple[str, int, int], ...]:
    """Compare every WSCG case CSV in two directories."""
    expected = {f"{case}.csv" for case in CASE_NAMES}
    for directory in (reference, candidate):
        if not directory.is_dir():
            raise ValueError(f"export directory does not exist: {directory}")
        present = {path.name for path in directory.glob("*.csv")}
        if present != expected:
            raise ValueError(f"{directory} must contain exactly {sorted(expected)}")
    return tuple(
        compare_case(reference / name, candidate / name) for name in sorted(expected)
    )


def main(argv: list[str] | None = None) -> int:
    """Run the strict parity check and return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE_DIRECTORY)
    parser.add_argument("--candidate", type=Path, required=True)
    arguments = parser.parse_args(argv)
    try:
        reports = compare_directories(arguments.reference, arguments.candidate)
    except ParityError as error:
        print(f"PARITY FAILURE: {error}")
        return 1
    for case, rows, columns in reports:
        print(f"{case}: {rows}x{columns}, exact")
    print("STRICT PARITY VERIFIED (zero tolerance)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
