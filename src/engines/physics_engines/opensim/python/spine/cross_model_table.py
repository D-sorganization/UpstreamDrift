"""Deterministic cross-model comparison tables (SPN-14b, #12770).

:func:`build_cross_model_comparison` returns a :class:`CrossModelReport` in
memory; the research reference needs the comparison *table* as a reproducible
artifact.  This module only projects that report -- it runs no solver, adds no
coupling or load code, and never re-derives a peak.

Every row repeats the arithmetic it was given and is checked against it:

* ``delta`` equals ``variant_peak - baseline_peak``;
* ``ratio`` equals ``variant_peak / baseline_peak``, or is ``None`` when the
  baseline peak is exactly zero (a ratio would be undefined, not infinite).

Comparisons are relative (``rel_tol = 1e-12``) because a peak of 1e-3 N and one
of 1e3 N cannot share an absolute tolerance.

Rows are ordered by pair (report order), then observable, then
caudal-to-cranial level (:class:`~src.shared.python.spine.levels.SpinalLevel`
order), then quantity.  Rendering is byte-deterministic for a given table.

``scientific_status`` is always ``unqualified`` and ``is_acceptance`` always
``False``: the fixtures are invented and no licensed receipt exists yet.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.engines.physics_engines.opensim.python.spine.cross_model_comparison import (
    ArmPair,
    ArmRecord,
    CrossModelReport,
)
from src.engines.physics_engines.opensim.python.spine.study_aggregation import (
    VariantDelta,
)
from src.engines.physics_engines.opensim.python.spine.study_receipt import round_sig
from src.shared.python.contracts import ContractViolationError, ensure, require
from src.shared.python.spine.levels import parse_level

__all__ = [
    "ComparisonTable",
    "ComparisonTableContractError",
    "ComparisonTableIntegrityError",
    "TableRow",
    "UnmatchedRow",
    "build_comparison_table",
    "render_markdown",
    "verify_comparison_table",
    "write_table_csv",
]

_REL_TOL = 1e-12
_CSV_HEADER = (
    "pair",
    "baseline",
    "variant",
    "attribution",
    "observable",
    "level",
    "quantity",
    "units",
    "baseline_peak",
    "variant_peak",
    "delta",
    "ratio",
)


class ComparisonTableContractError(ContractViolationError):
    """A peak, ratio or pair entry violates its precondition."""


class ComparisonTableIntegrityError(ValueError):
    """A table row does not recompute from the report it claims to summarise."""


def _check(condition: bool, message: str) -> None:
    # ``require`` is inert when contracts are disabled, so the trailing guard
    # keeps the check live under ``python -O``.
    try:
        require(condition, message)
    except ContractViolationError as exc:
        raise ComparisonTableContractError("pre-condition", message) from exc
    if not condition:
        raise ComparisonTableContractError("pre-condition", message)


def _is_numpy_bool(raw: Any) -> bool:
    # ``numpy.bool_`` is neither a Python ``bool`` nor a ``float``, so
    # ``float(raw)`` would silently coerce it to 0.0/1.0.
    raw_type = type(raw)
    return raw_type.__name__ in ("bool", "bool_") and raw_type.__module__ == "numpy"


def _finite(raw: Any, name: str) -> float:
    _check(
        not isinstance(raw, (bool, str, bytes, complex)) and not _is_numpy_bool(raw),
        f"{name} must be a real number",
    )
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ComparisonTableContractError("pre-condition", f"{name}: {exc}") from exc
    _check(math.isfinite(value), f"{name} must be finite")
    return value


def _require_unqualified_status(scientific_status: Any, is_acceptance: Any) -> None:
    """Refuse records claiming more than the unqualified status permits."""
    if scientific_status != "unqualified" or is_acceptance is not False:
        raise ComparisonTableIntegrityError(
            "scientific status must be 'unqualified' and is_acceptance False; "
            f"got {scientific_status!r}/{is_acceptance!r}"
        )


def _valid_arms(arms: Any) -> bool:
    if not isinstance(arms, tuple) or not all(_valid_arm(arm) for arm in arms):
        return False
    return len({arm.arm_id for arm in arms}) == len(arms)


def _valid_arm(arm: Any) -> bool:
    return (
        isinstance(arm, ArmRecord)
        and isinstance(arm.passive_stiffness, bool)
        and isinstance(arm.arm_id, str)
        and isinstance(arm.base_model, str)
        and isinstance(arm.status, str)
        and isinstance(arm.reasons, tuple)
        and all(isinstance(reason, str) for reason in arm.reasons)
        and (arm.law is None or isinstance(arm.law, str))
        and (arm.request_sha256 is None or isinstance(arm.request_sha256, str))
    )


def _valid_unmatched(entries: Any) -> bool:
    return isinstance(entries, tuple) and all(
        _valid_unmatched_entry(e) for e in entries
    )


def _valid_unmatched_entry(entry: Any) -> bool:
    return isinstance(entry, UnmatchedRow) and all(
        isinstance(value, str)
        for value in (
            entry.variant,
            entry.observable,
            entry.level,
            entry.quantity,
            entry.reason,
        )
    )


def _check_peak_arithmetic(
    baseline_peak: Any,
    variant_peak: Any,
    delta_raw: Any,
    ratio_raw: Any,
    where: str,
) -> None:
    base = _finite(baseline_peak, f"{where} baseline_peak")
    variant = _finite(variant_peak, f"{where} variant_peak")
    delta = _finite(delta_raw, f"{where} delta")
    ratio = None if ratio_raw is None else _finite(ratio_raw, f"{where} ratio")
    if not _close(delta, variant - base):
        raise ComparisonTableIntegrityError(
            f"{where}: delta {delta!r} is not variant_peak - baseline_peak "
            f"({variant!r} - {base!r})"
        )
    expected = _expected_ratio(base, variant)
    if (ratio is None) != (expected is None):
        raise ComparisonTableIntegrityError(f"{where}: ratio definedness changed")
    if ratio is not None and expected is not None and not _close(ratio, expected):
        raise ComparisonTableIntegrityError(
            f"{where}: ratio {ratio!r} is not variant_peak / baseline_peak "
            f"({expected!r})"
        )


def _require_text_cells(row: TableRow, where: str) -> None:
    for name in (
        "baseline",
        "variant",
        "attribution",
        "observable",
        "level",
        "quantity",
        "units",
    ):
        if not isinstance(getattr(row, name), str):
            raise ComparisonTableIntegrityError(f"{where}: {name} must be a string")
    factors = row.differing_factors
    if not isinstance(factors, tuple) or not all(isinstance(f, str) for f in factors):
        raise ComparisonTableIntegrityError(
            f"{where}: differing_factors must be a tuple of strings"
        )


def _require_unique_keys(rows: tuple[TableRow, ...]) -> None:
    """Refuse two rows for one (pair, observable, level, quantity) cell."""
    seen: set[tuple[str, str, str, str]] = set()
    for index, row in enumerate(rows):
        key = (row.pair, row.observable, row.level, row.quantity)
        if key in seen:
            raise ComparisonTableIntegrityError(f"row {index}: duplicate key {key}")
        seen.add(key)


def _require_quotable(table: ComparisonTable) -> None:
    """Refuse a table whose status, containers or row arithmetic are forged.

    ``build_comparison_table`` always emits ``unqualified``/``False`` with
    validated rows and arms; a record carrying anything else was not built
    that way and must not be rendered or written as if it were.
    """
    _require_unqualified_status(table.scientific_status, table.is_acceptance)
    if not isinstance(table.rows, tuple):
        raise ComparisonTableIntegrityError("rows must be a tuple")
    for index, row in enumerate(table.rows):
        if not isinstance(row, TableRow):
            raise ComparisonTableIntegrityError(f"row {index} must be a TableRow")
        _check_peak_arithmetic(
            row.baseline_peak,
            row.variant_peak,
            row.delta,
            row.ratio,
            f"row {index}",
        )
        _require_text_cells(row, f"row {index}")
    _require_unique_keys(table.rows)
    if not _valid_arms(table.arms):
        raise ComparisonTableIntegrityError("arm statuses are malformed")
    if not _valid_unmatched(table.unmatched):
        raise ComparisonTableIntegrityError("unmatched entries are malformed")
    if not isinstance(table.note, str):
        raise ComparisonTableIntegrityError("note must be a string")


def _close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=_REL_TOL, abs_tol=_REL_TOL)


def _expected_ratio(baseline_peak: float, variant_peak: float) -> float | None:
    if baseline_peak == 0.0:
        return None
    return variant_peak / baseline_peak


@dataclass(frozen=True, slots=True)
class TableRow:
    """One (pair, observable, level, quantity) cell of the comparison table."""

    baseline: str
    variant: str
    attribution: str
    differing_factors: tuple[str, ...]
    observable: str
    level: str
    quantity: str
    units: str
    baseline_peak: float
    variant_peak: float
    delta: float
    ratio: float | None

    @property
    def pair(self) -> str:
        """Stable pair key of the form ``baseline|variant``."""
        return f"{self.baseline}|{self.variant}"


@dataclass(frozen=True, slots=True)
class UnmatchedRow:
    """A key one side lacks, or two sources that must not be pooled."""

    variant: str
    observable: str
    level: str
    quantity: str
    reason: str


@dataclass(frozen=True, slots=True)
class ComparisonTable:
    """Rows, unmatched keys, per-arm status and the fixed scientific status."""

    rows: tuple[TableRow, ...]
    unmatched: tuple[UnmatchedRow, ...]
    arms: tuple[ArmRecord, ...] = ()
    note: str = ""
    scientific_status: str = "unqualified"
    is_acceptance: bool = False

    @property
    def n_pairs(self) -> int:
        """Number of distinct compared pairs."""
        return len({row.pair for row in self.rows})


def _check_delta(row: VariantDelta, pair: ArmPair, index: int) -> None:
    where = f"{pair.baseline} vs {pair.variant} deltas[{index}]"
    _check_peak_arithmetic(
        row.baseline_peak, row.variant_peak, row.delta, row.ratio, where
    )


def _row(pair: ArmPair, delta: VariantDelta) -> TableRow:
    return TableRow(
        baseline=pair.baseline,
        variant=pair.variant,
        attribution=pair.attribution,
        differing_factors=pair.differing_factors,
        observable=delta.observable,
        level=delta.level,
        quantity=delta.quantity,
        units=delta.units,
        baseline_peak=delta.baseline_peak,
        variant_peak=delta.variant_peak,
        delta=delta.delta,
        ratio=delta.ratio,
    )


def _sort_key(observable: str, level: str, quantity: str) -> tuple[str, int, str]:
    return observable, parse_level(level).ordinal, quantity


def build_comparison_table(report: CrossModelReport) -> ComparisonTable:
    """Project a report into one table row per delta, plus its exclusions.

    Raises:
        TypeError: ``report`` is not a :class:`CrossModelReport`.
        ComparisonTableContractError: a peak or ratio is a bool, a non-number,
            NaN or infinite.
        ComparisonTableIntegrityError: a delta or ratio does not equal the
            arithmetic of the peaks it was given, or two deltas share one
            (pair, observable, level, quantity) key.

    Postconditions: rows are ordered by pair, observable, caudal-to-cranial
    level and quantity; every arm of the report is listed with its status
    whether or not it was compared; ``scientific_status`` is ``unqualified``.
    """
    if not isinstance(report, CrossModelReport):
        raise TypeError(
            f"report must be a CrossModelReport, got {type(report).__name__}"
        )
    _require_unqualified_status(report.scientific_status, report.is_acceptance)
    if not _valid_arms(report.arms):
        raise ComparisonTableIntegrityError("arm statuses are malformed")
    if not isinstance(report.note, str):
        raise ComparisonTableIntegrityError("note must be a string")
    if not isinstance(report.pairs, tuple):
        raise ComparisonTableIntegrityError("pairs must be a tuple")
    rows: list[TableRow] = []
    unmatched: list[UnmatchedRow] = []
    for pair in report.pairs:
        if not isinstance(pair, ArmPair):
            raise TypeError(f"pairs must hold ArmPair, got {type(pair).__name__}")
        first = len(rows)
        for index, delta in enumerate(pair.deltas):
            if not isinstance(delta, VariantDelta):
                raise TypeError(f"deltas must hold VariantDelta, got {index}")
            _check_delta(delta, pair, index)
            row = _row(pair, delta)
            _require_text_cells(
                row, f"{pair.baseline} vs {pair.variant} deltas[{index}]"
            )
            rows.append(row)
        rows[first:] = sorted(
            rows[first:],
            key=lambda r: _sort_key(r.observable, r.level, r.quantity),
        )
        for entry in pair.unmatched:
            if len(entry) != 5 or not all(isinstance(value, str) for value in entry):
                raise ComparisonTableIntegrityError("unmatched entries are malformed")
            unmatched.append(UnmatchedRow(*entry))
    unmatched.sort(
        key=lambda u: (u.variant, *_sort_key(u.observable, u.level, u.quantity))
    )
    expected = sum(len(pair.deltas) for pair in report.pairs)
    table = ComparisonTable(
        rows=tuple(rows),
        unmatched=tuple(unmatched),
        arms=tuple(report.arms),
        note=report.note,
    )
    _require_unique_keys(table.rows)
    ensure(len(table.rows) == expected, "every delta becomes one row", table)
    return table


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{round_sig(value):g}"


def _yes_no(flag: bool) -> str:
    return "yes" if flag else "no"


def _arm_lines(arms: tuple[ArmRecord, ...]) -> list[str]:
    lines = ["## Arms", "| arm | base model | passive | status | reasons |"]
    lines.append("| --- | --- | --- | --- | --- |")
    for arm in arms:
        reasons = "; ".join(arm.reasons)
        lines.append(
            f"| `{arm.arm_id}` | {arm.base_model} | {_yes_no(arm.passive_stiffness)} "
            f"| {arm.status} | {reasons} |"
        )
    return lines


def _pair_lines(rows: list[TableRow]) -> list[str]:
    head = rows[0]
    factors = ", ".join(head.differing_factors)
    lines = [
        f"### {head.baseline} vs {head.variant} --- attribution: "
        f"{head.attribution} ({factors})",
        f"| level | quantity | units | {head.baseline} | {head.variant} "
        "| delta | ratio |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.level} | {row.quantity} | {row.units} "
            f"| {_num(row.baseline_peak)} | {_num(row.variant_peak)} "
            f"| {_num(row.delta)} | {_num(row.ratio)} |"
        )
    return lines


def render_markdown(table: ComparisonTable) -> str:
    """Render the table as markdown; the same table always yields the same text.

    Raises:
        TypeError: ``table`` is not a :class:`ComparisonTable`.

    Postconditions: the status banner is present, every pair with rows gets a
    heading naming its attribution and differing factors, and unmatched keys
    are listed one per line rather than pooled.
    """
    if not isinstance(table, ComparisonTable):
        raise TypeError(f"table must be a ComparisonTable, got {type(table).__name__}")
    _require_quotable(table)
    lines = [
        "# Cross-model lumbar comparison (SPN-14b)",
        "",
        f"Scientific status: {table.scientific_status}. Invented fixtures only; "
        "not an acceptance artifact.",
        "",
    ]
    lines += _arm_lines(table.arms)
    if table.note:
        lines += ["", f"Note: {table.note}"]
    by_pair: dict[str, list[TableRow]] = {}
    for row in table.rows:
        by_pair.setdefault(row.pair, []).append(row)
    for rows in by_pair.values():
        lines += ["", *_pair_lines(rows)]
    if table.unmatched:
        lines += [
            "",
            "## Unmatched",
            "| level | observable | quantity | reason |",
            "| --- | --- | --- | --- |",
        ]
        lines += [
            f"| {u.level} | {u.observable} | {u.quantity} | {u.reason} |"
            for u in table.unmatched
        ]
    return "\n".join(lines) + "\n"


def _csv_row(row: TableRow) -> list[Any]:
    return [
        row.pair,
        row.baseline,
        row.variant,
        row.attribution,
        row.observable,
        row.level,
        row.quantity,
        row.units,
        round_sig(row.baseline_peak),
        round_sig(row.variant_peak),
        round_sig(row.delta),
        "" if row.ratio is None else round_sig(row.ratio),
    ]


def write_table_csv(table: ComparisonTable, path: str | Path) -> Path:
    """Write the rows as CSV (LF newlines, fixed column order).

    Unlike the per-run aggregate the units are a column, because one table
    mixes N and N*m rows.

    Raises:
        TypeError: ``table`` is not a :class:`ComparisonTable`.

    Postcondition: the bytes depend only on ``table``.
    """
    if not isinstance(table, ComparisonTable):
        raise TypeError(f"table must be a ComparisonTable, got {type(table).__name__}")
    _require_quotable(table)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(_CSV_HEADER)
        for row in table.rows:
            writer.writerow(_csv_row(row))
    return out


def _close_recorded(recorded: Any, expected: float) -> bool:
    try:
        value = _finite(recorded, "recorded")
    except ComparisonTableContractError:
        return False
    return _close(value, expected)


def _same_row(recorded: Any, expected: TableRow) -> str:
    if not isinstance(recorded, TableRow):
        return "type"
    if recorded.observable != expected.observable:
        return "observable"
    if (recorded.level, recorded.quantity) != (expected.level, expected.quantity):
        return "level/quantity"
    for name in ("baseline", "variant", "attribution", "units"):
        if getattr(recorded, name) != getattr(expected, name):
            return name
    if recorded.differing_factors != expected.differing_factors:
        return "differing_factors"
    for name in ("baseline_peak", "variant_peak", "delta"):
        if not _close_recorded(getattr(recorded, name), getattr(expected, name)):
            return name
    if (recorded.ratio is None) != (expected.ratio is None):
        return "ratio"
    left, right = recorded.ratio, expected.ratio
    if left is not None and right is not None and not _close_recorded(left, right):
        return "ratio"
    return ""


def verify_comparison_table(table: ComparisonTable, report: CrossModelReport) -> None:
    """Recompute the table from ``report`` and refuse any difference.

    Raises:
        TypeError: an argument has the wrong type.
        ComparisonTableIntegrityError: a row is missing, extra, reordered or
            carries a field that does not recompute (``message`` names the
            first offending row and field).
    """
    if not isinstance(table, ComparisonTable):
        raise TypeError(f"table must be a ComparisonTable, got {type(table).__name__}")
    if not isinstance(report, CrossModelReport):
        raise TypeError(
            f"report must be a CrossModelReport, got {type(report).__name__}"
        )
    expected = build_comparison_table(report)
    if not isinstance(table.rows, tuple):
        raise ComparisonTableIntegrityError("rows must be a tuple")
    if len(table.rows) != len(expected.rows):
        raise ComparisonTableIntegrityError(
            f"row count {len(table.rows)} != recomputed {len(expected.rows)}"
        )
    for index, (recorded, wanted) in enumerate(
        zip(table.rows, expected.rows, strict=True)
    ):
        field_name = _same_row(recorded, wanted)
        if field_name:
            raise ComparisonTableIntegrityError(
                f"row {index} {field_name} does not recompute"
            )
    if table.unmatched != expected.unmatched:
        raise ComparisonTableIntegrityError("unmatched keys do not recompute")
    if not _valid_arms(table.arms) or table.arms != expected.arms:
        raise ComparisonTableIntegrityError("arm statuses do not recompute")
    if table.note != expected.note:
        raise ComparisonTableIntegrityError("note does not recompute")
    if (
        table.scientific_status != expected.scientific_status
        or table.is_acceptance is not expected.is_acceptance
    ):
        raise ComparisonTableIntegrityError("scientific status does not recompute")
