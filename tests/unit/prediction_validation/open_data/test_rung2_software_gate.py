"""The open-data rung touches no record before the software self-check (#17181).

Every number here is synthetic, see ``test_rung2.py``, whose fixtures are reused.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation import synthetic_validation
from src.shared.python.prediction_validation.errors import (
    PreRegistrationError,
    ScoringRefusedError,
    SplitLeakError,
)
from src.shared.python.prediction_validation.open_data.rung2 import run_rung2
from src.shared.python.prediction_validation.open_data.rung2_records import (
    Rung2Inputs,
)
from src.shared.python.prediction_validation.preregistration import (
    load_preregistration,
)
from src.shared.python.prediction_validation.scorecard import Scorecard
from src.shared.python.prediction_validation.synthetic_validation import (
    software_rung_digest,
)
from tests.unit.prediction_validation.open_data import test_rung2 as base
from tests.unit.prediction_validation.software_rung_fixtures import fail_software_rung

pytestmark = pytest.mark.unit

SELF_CHECK = "self-check"
SOURCES = {
    "calibration_features",
    "content_digest_by_swing",
    "load_calibration",
    "load_held_out_features",
    "load_held_out",
}


class WatchedTable(Mapping[str, Any]):
    """A table that notes every look into it."""

    def __init__(self, name: str, table: Mapping[str, Any], events: list[str]) -> None:
        """Wrap ``table``."""
        self._name, self._table, self._events = name, table, events

    def __getitem__(self, key: str) -> Any:
        self._events.append(self._name)
        return self._table[key]

    def __iter__(self) -> Iterator[str]:
        self._events.append(self._name)
        return iter(self._table)

    def __len__(self) -> int:
        self._events.append(self._name)
        return len(self._table)


def watched(run: Rung2Inputs, events: list[str]) -> Rung2Inputs:
    """Return ``run`` with every source of dataset content noting its use."""

    def noting(name: str) -> Callable[..., Any]:
        source = getattr(run, name)

        def load(*arguments: Any) -> Any:
            events.append(name)
            return source(*arguments)

        return load

    loaders = {name: noting(name) for name in SOURCES if name.startswith("load_")}
    tables = {
        name: WatchedTable(name, getattr(run, name), events)
        for name in SOURCES - set(loaders)
    }
    return replace(run, **loaders, **tables)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Rung2Inputs:
    """Return a signed run that would compare the baselines."""
    root = tmp_path_factory.mktemp("rung2")
    return base.inputs(root, base.synthetic(slope=1.0), base.registration(root))


def test_a_failed_self_check_leaves_every_source_unread(
    run: Rung2Inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    seen = fail_software_rung(monkeypatch)
    with pytest.raises(ScoringRefusedError, match="software rung is failed"):
        run_rung2(watched(run, events))
    assert seen == [run.preregistration]
    assert events == []


def test_the_real_self_check_passes_before_any_source_is_read(
    run: Rung2Inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    cards: list[Scorecard] = []
    real = synthetic_validation.run_synthetic_validation

    def noting(config: Any) -> Any:
        """Run the real self-check and note when it is done."""
        result = real(config)
        cards.append(result.scorecard)
        events.append(SELF_CHECK)
        return result

    synthetic_validation._software_rung.cache_clear()
    monkeypatch.setattr(synthetic_validation, "run_synthetic_validation", noting)
    result = run_rung2(watched(run, events))
    assert result.baseline_benchmark
    assert events[0] == SELF_CHECK
    assert events.count(SELF_CHECK) == 1
    assert set(events[1:]) == SOURCES
    assert [card.verdict.value for card in cards] == ["passed"]


def test_a_failed_self_check_comes_before_an_error_in_the_data(
    run: Rung2Inputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    held_out = run.load_held_out_features()
    leaking = replace(
        run, calibration_features={**run.calibration_features, **held_out}
    )
    with pytest.raises(SplitLeakError, match="calibration_features"):
        run_rung2(leaking)
    fail_software_rung(monkeypatch)
    with pytest.raises(ScoringRefusedError, match="software rung is failed"):
        run_rung2(leaking)


def test_rules_of_another_driver_are_refused_without_a_self_check(
    run: Rung2Inputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = fail_software_rung(monkeypatch)
    body = base.document()
    body["rungs"]["open_data"]["cluster"] = "swing"
    rules = base.registration(tmp_path, body=body)
    with pytest.raises(PreRegistrationError, match="swing"):
        run_rung2(replace(run, preregistration=rules))
    assert seen == []


def test_the_committed_document_passes_the_self_check() -> None:
    assert len(software_rung_digest(load_preregistration())) == 64
