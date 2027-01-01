"""Published-versus-reproduced comparator (SPN-11a, #12763).

Every number here is invented. None is a Bruno 2015 value.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from src.shared.python.contracts import ContractLevel, set_contract_level
from src.shared.python.spine.fidelity import (
    DeclaredTolerance,
    FidelityTable,
    ModelRun,
    PublishedValue,
    ReproducedValue,
    compare_published,
)

pytestmark = pytest.mark.unit

_DECLARED_AT = datetime(2026, 1, 1, tzinfo=UTC)
_RUN = ModelRun(model_sha256="a" * 64, started_at=_DECLARED_AT + timedelta(days=1))
_TASKS = ("standing", "flexion", "extension")
_PUBLISHED = {"standing": 1.0, "flexion": 2.0, "extension": 3.0}
_LOCATOR = "Invented test fixture, table 1"


def _tolerance(absolute: float = 0.1, unit: str = "MPa") -> DeclaredTolerance:
    return DeclaredTolerance(
        absolute=absolute,
        unit=unit,
        declared_in="https://example.invalid/issues/1#issuecomment-1",
        declared_at=_DECLARED_AT,
    )


def _compare(
    reproduced: dict[str, float],
    *,
    published: dict[str, float] | None = None,
    run: ModelRun | None = _RUN,
    tolerances: dict[str, DeclaredTolerance] | None = None,
    unit: str = "MPa",
) -> FidelityTable:
    reference = _PUBLISHED if published is None else published
    return compare_published(
        _TASKS,
        published=[PublishedValue(t, v, "MPa", _LOCATOR) for t, v in reference.items()],
        reproduced=[ReproducedValue(t, v, unit) for t, v in reproduced.items()],
        tolerances=tolerances or dict.fromkeys(_TASKS, _tolerance()),
        run=run,
    )


def test_all_tasks_within_tolerance_pass_with_units_and_model_hash() -> None:
    table = _compare({"standing": 1.05, "flexion": 2.0, "extension": 2.95})

    assert table.status == "pass"
    assert table.model_sha256 == "a" * 64
    assert [row.task_id for row in table.rows] == list(_TASKS)
    assert {row.unit for row in table.rows} == {"MPa"}
    assert table.rows[0].locator == _LOCATOR
    assert table.rows[0].absolute_error == pytest.approx(0.05)


def test_compare_published_fails_out_of_tolerance_task_and_is_unqualified_without_reference() -> (
    None
):
    table = _compare(
        {"standing": 1.05, "flexion": 2.5, "extension": 3.0},
        published={"standing": 1.0, "flexion": 2.0},
    )

    assert [row.status for row in table.rows] == ["pass", "fail", "UNQUALIFIED"]
    assert table.rows[1].absolute_error == pytest.approx(0.5)
    assert table.rows[2].absolute_error is None
    assert table.status == "fail"


def test_missing_reference_or_result_never_passes() -> None:
    exact = dict(_PUBLISHED)
    partial = {"standing": 1.0, "flexion": 2.0}

    assert _compare(exact, published=partial).status == "UNQUALIFIED"
    assert _compare(partial).status == "UNQUALIFIED"


def test_missing_model_asset_is_unqualified() -> None:
    table = _compare({}, run=None)

    assert table.status == "UNQUALIFIED"
    assert table.model_sha256 is None
    assert {row.status for row in table.rows} == {"UNQUALIFIED"}
    with pytest.raises(ValueError, match="run"):
        _compare(dict(_PUBLISHED), run=None)


def test_perfect_correlation_does_not_rescue_a_biased_reproduction() -> None:
    table = _compare({"standing": 2.0, "flexion": 4.0, "extension": 6.0})

    assert table.correlation == pytest.approx(1.0)
    assert table.status == "fail"


@pytest.mark.parametrize(
    "reproduced",
    [
        {"standing": 1.0, "flexion": 2.0},
        {"standing": 1.0, "flexion": 1.0, "extension": 1.0},
    ],
    ids=["two-points", "zero-variance"],
)
def test_undefined_correlation_is_none(reproduced: dict[str, float]) -> None:
    assert _compare(reproduced).correlation is None


@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan"), float("inf")])
def test_non_positive_or_non_finite_tolerance_is_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="tolerance"):
        _tolerance(bad)


def test_undeclared_or_late_tolerance_is_refused() -> None:
    with pytest.raises(ValueError, match="tolerance"):
        _compare(dict(_PUBLISHED), tolerances={"standing": _tolerance()})
    late = ModelRun(model_sha256="a" * 64, started_at=_DECLARED_AT)
    with pytest.raises(ValueError, match="before"):
        _compare(dict(_PUBLISHED), run=late)


@pytest.mark.parametrize("level", ["off", "warn"])
def test_refusals_survive_contracts_being_switched_off(
    monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    monkeypatch.setenv("DBC_LEVEL", level)
    set_contract_level(ContractLevel(level))
    late = ModelRun(model_sha256="a" * 64, started_at=_DECLARED_AT)
    try:
        with pytest.raises(ValueError, match="unit"):
            _compare(dict(_PUBLISHED), unit="kPa")
        with pytest.raises(ValueError, match="run"):
            _compare(dict(_PUBLISHED), run=None)
        with pytest.raises(ValueError, match="before"):
            _compare(dict(_PUBLISHED), run=late)
        with pytest.raises(ValueError, match="tolerance"):
            _compare(dict(_PUBLISHED), tolerances={"standing": _tolerance()})
    finally:
        set_contract_level(ContractLevel.ENFORCE)


@pytest.mark.parametrize("bad", [True, False, float("nan"), float("inf"), "100", None])
def test_non_numeric_values_are_refused(bad: Any) -> None:
    with pytest.raises(ValueError, match="finite"):
        PublishedValue("standing", bad, "MPa", _LOCATOR)
    with pytest.raises(ValueError, match="finite"):
        ReproducedValue("standing", bad, "MPa")
    with pytest.raises(ValueError, match="tolerance"):
        _tolerance(bad)


def test_bare_string_of_tasks_is_refused() -> None:
    with pytest.raises(ValueError, match="sequence"):
        compare_published("load", published=[], reproduced=[], tolerances={}, run=None)


def test_malformed_comparison_inputs_are_refused() -> None:
    with pytest.raises(ValueError, match="finite"):
        _compare({"standing": float("nan")})
    with pytest.raises(ValueError, match="unit"):
        _compare({"standing": 1.0}, unit="kPa")
    with pytest.raises(ValueError, match="not requested"):
        _compare({"lifting": 1.0})
    with pytest.raises(ValueError, match="sha256"):
        ModelRun(model_sha256="not-a-hash", started_at=_DECLARED_AT)
    with pytest.raises(ValueError, match="task"):
        compare_published([], published=[], reproduced=[], tolerances={}, run=None)
