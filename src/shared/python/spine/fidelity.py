"""Published-versus-reproduced comparison for one model (SPN-11a, #12763).

Pure and engine-independent. It answers one question: does our integration
return the values the model's authors published for the same tasks? It says
nothing about the physiological validity of golf loads.

The comparison fails closed. A task with no published or no reproduced value,
or a table with no admitted model run, is ``UNQUALIFIED`` and never ``pass``.
Correlation is reported but never decides a status, because a biased
reproduction can correlate perfectly.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol, TypeVar

import numpy as np

from src.shared.python.contracts import ensure

__all__ = [
    "DeclaredTolerance",
    "FidelityRow",
    "FidelityStatus",
    "FidelityTable",
    "ModelRun",
    "PublishedValue",
    "ReproducedValue",
    "compare_published",
]

FidelityStatus = Literal["pass", "fail", "UNQUALIFIED"]

_SHA256 = re.compile(r"[0-9a-f]{64}")
# Two points always correlate at +/-1, so they carry no information.
_MIN_CORRELATION_POINTS = 3


def _require(condition: bool, message: str, value: object = None) -> None:
    """Refuse input at every ``DBC_LEVEL``; fail-closed cannot be switched off."""
    if not condition:
        detail = "" if value is None else f" (got {value!r})"
        raise ValueError(f"{message}{detail}")


def _is_finite_number(value: object) -> bool:
    """True for a finite real number; ``bool`` and strings do not count."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _require_value(task_id: str, value: float, unit: str) -> None:
    _require(bool(task_id.strip()), "task_id must be non-empty", task_id)
    _require(_is_finite_number(value), f"{task_id}: value must be finite", value)
    _require(bool(unit.strip()), f"{task_id}: unit must be non-empty", unit)


@dataclass(frozen=True)
class PublishedValue:
    """One published model output; ``locator`` cites its page or figure."""

    task_id: str
    value: float
    unit: str
    locator: str

    def __post_init__(self) -> None:
        _require_value(self.task_id, self.value, self.unit)
        _require(bool(self.locator.strip()), f"{self.task_id}: locator is required")


@dataclass(frozen=True)
class ReproducedValue:
    """One output of our pipeline for the same task."""

    task_id: str
    value: float
    unit: str

    def __post_init__(self) -> None:
        _require_value(self.task_id, self.value, self.unit)


@dataclass(frozen=True)
class DeclaredTolerance:
    """Absolute-error tolerance and the public record that declared it."""

    absolute: float
    unit: str
    declared_in: str
    declared_at: datetime

    def __post_init__(self) -> None:
        _require(
            _is_finite_number(self.absolute) and self.absolute > 0.0,
            "absolute tolerance must be finite and positive",
            self.absolute,
        )
        _require(bool(self.unit.strip()), "tolerance unit must be non-empty")
        _require(bool(self.declared_in.strip()), "tolerance needs its declaration")
        _require_aware(self.declared_at, "declared_at")


@dataclass(frozen=True)
class ModelRun:
    """The admitted model file, by hash, and when its run started."""

    model_sha256: str
    started_at: datetime

    def __post_init__(self) -> None:
        _require(
            _SHA256.fullmatch(self.model_sha256) is not None,
            "model_sha256 must be a lowercase sha256 digest",
            self.model_sha256,
        )
        _require_aware(self.started_at, "started_at")


@dataclass(frozen=True)
class FidelityRow:
    """Comparison of one task; values are ``None`` where they are missing."""

    task_id: str
    unit: str
    published: float | None
    reproduced: float | None
    absolute_error: float | None
    tolerance: float
    declared_in: str
    locator: str | None
    status: FidelityStatus


@dataclass(frozen=True)
class FidelityTable:
    """Every requested task in request order, with the overall status."""

    rows: tuple[FidelityRow, ...]
    model_sha256: str | None
    correlation: float | None
    status: FidelityStatus


class _HasTask(Protocol):
    @property
    def task_id(self) -> str:
        """Identifier of the task this value belongs to."""


_T = TypeVar("_T", bound=_HasTask)


def _require_aware(moment: datetime, name: str) -> None:
    _require(moment.utcoffset() is not None, f"{name} must be timezone-aware", moment)


def _by_task(values: Iterable[_T], tasks: Sequence[str], name: str) -> dict[str, _T]:
    indexed: dict[str, _T] = {}
    for item in values:
        task_id = item.task_id
        _require(task_id in tasks, f"{name} task was not requested", task_id)
        _require(task_id not in indexed, f"duplicate {name} task", task_id)
        indexed[task_id] = item
    return indexed


def _row(
    task_id: str,
    published: PublishedValue | None,
    reproduced: ReproducedValue | None,
    tolerance: DeclaredTolerance,
) -> FidelityRow:
    for item in (published, reproduced):
        _require(
            item is None or item.unit == tolerance.unit,
            f"{task_id}: unit differs from the tolerance unit {tolerance.unit!r}",
            item,
        )
    error: float | None = None
    status: FidelityStatus = "UNQUALIFIED"
    if published is not None and reproduced is not None:
        error = abs(reproduced.value - published.value)
        status = "pass" if error <= tolerance.absolute else "fail"
    return FidelityRow(
        task_id=task_id,
        unit=tolerance.unit,
        published=None if published is None else published.value,
        reproduced=None if reproduced is None else reproduced.value,
        absolute_error=error,
        tolerance=tolerance.absolute,
        declared_in=tolerance.declared_in,
        locator=None if published is None else published.locator,
        status=status,
    )


def _correlation(rows: Sequence[FidelityRow]) -> float | None:
    """Pearson r over compared tasks, or ``None`` where it is undefined."""
    compared = [row for row in rows if row.absolute_error is not None]
    if len(compared) < _MIN_CORRELATION_POINTS or len({r.unit for r in compared}) > 1:
        return None
    published = np.array([row.published for row in compared], dtype=float)
    reproduced = np.array([row.reproduced for row in compared], dtype=float)
    if np.ptp(published) == 0.0 or np.ptp(reproduced) == 0.0:
        return None
    return float(np.corrcoef(published, reproduced)[0, 1])


def _overall(rows: Sequence[FidelityRow]) -> FidelityStatus:
    statuses = {row.status for row in rows}
    if "fail" in statuses:
        return "fail"
    return "UNQUALIFIED" if "UNQUALIFIED" in statuses else "pass"


def compare_published(
    tasks: Sequence[str],
    *,
    published: Iterable[PublishedValue],
    reproduced: Iterable[ReproducedValue],
    tolerances: Mapping[str, DeclaredTolerance],
    run: ModelRun | None,
) -> FidelityTable:
    """Compare reproduced outputs with published ones, task by task.

    Args:
        tasks: Every task the comparison must cover, unique and non-empty.
        published: Published values; a missing task is ``UNQUALIFIED``.
        reproduced: Pipeline values; a missing task is ``UNQUALIFIED``.
        tolerances: One declared absolute tolerance per task.
        run: The admitted model run, or ``None`` if the asset is unavailable.

    Raises:
        ValueError: no or duplicate tasks; a value for a task not requested; a
            task without a tolerance; a unit mismatch; reproduced values without
            a run; a tolerance not declared before the run started.

    Postconditions: one row per task in request order. ``status`` is ``pass``
    only if every task was compared and is within its tolerance; one task out
    of tolerance makes it ``fail``.
    """
    _require(not isinstance(tasks, str), "tasks must be a sequence of ids", tasks)
    _require(len(tasks) > 0, "at least one task is required")
    _require(len(set(tasks)) == len(tasks), "duplicate task requested", tasks)
    reference = _by_task(published, tasks, "published")
    results = _by_task(reproduced, tasks, "reproduced")
    _require(run is not None or not results, "reproduced values need a model run")
    for task_id in tasks:
        _require(task_id in tolerances, "task has no declared tolerance", task_id)
        _require(
            run is None or tolerances[task_id].declared_at < run.started_at,
            f"{task_id}: tolerance must be declared before the run started",
        )
    rows = tuple(
        _row(task_id, reference.get(task_id), results.get(task_id), tolerances[task_id])
        for task_id in tasks
    )
    table = FidelityTable(
        rows=rows,
        model_sha256=None if run is None else run.model_sha256,
        correlation=_correlation(rows),
        status=_overall(rows),
    )
    ensure(
        table.status != "pass" or all(row.status == "pass" for row in rows),
        "a passing table has only passing tasks",
        table,
    )
    return table
