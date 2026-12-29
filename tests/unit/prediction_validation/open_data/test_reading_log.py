"""A repeated reading of held-out outcomes is visible (epic #17175, #17184).

Review R3 finding 12: the rung could be rerun with exclusions chosen after the
outcomes were seen, and nothing recorded it. All data here is generated.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from src.shared.python.prediction_validation.errors import (
    ContractError,
    ScoringRefusedError,
)
from src.shared.python.prediction_validation.open_data.reading_log import (
    READING_LOG_NAME,
    Reading,
    exclusion_digest,
    record_reading,
)
from src.shared.python.prediction_validation.open_data.rung2 import run_rung2
from src.shared.python.prediction_validation.open_data.rung2_report import (
    render_rung2_markdown,
)
from tests.unit.prediction_validation.open_data import test_rung2 as base

pytestmark = [pytest.mark.unit, pytest.mark.usefixtures("recorded_software_rung")]


def _reading(**changes: Any) -> Reading:
    fields = {
        "manifest_digest": "a" * 64,
        "exclusion_digest": "b" * 64,
        "seal_digest": "c" * 64,
    }
    return Reading(**(fields | changes))


def _logged(directory: Path) -> list[dict[str, str]]:
    text = (directory / READING_LOG_NAME).read_text(encoding="utf-8")
    return json.loads(text)["readings"]


def test_the_same_reading_is_recorded_once(tmp_path: Path) -> None:
    assert record_reading(tmp_path, _reading()) == 0
    assert record_reading(tmp_path, _reading()) == 0
    assert len(_logged(tmp_path)) == 1


@pytest.mark.parametrize(
    "changed", ["manifest_digest", "exclusion_digest", "seal_digest"]
)
def test_another_list_seal_or_dataset_is_counted(tmp_path: Path, changed: str) -> None:
    record_reading(tmp_path, _reading())
    other = _reading(**{changed: "d" * 64})
    assert record_reading(tmp_path, other) == 1
    # Going back to the first does not make the second unseen.
    assert record_reading(tmp_path, _reading()) == 1
    assert len(_logged(tmp_path)) == 2


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", '{"readings": []}', '{"readings": [{"seal_digest": "x"}]}'],
)
def test_an_unreadable_log_is_refused_and_left_alone(
    tmp_path: Path, content: str
) -> None:
    path = tmp_path / READING_LOG_NAME
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ScoringRefusedError, match="reading log"):
        record_reading(tmp_path, _reading())
    assert path.read_text(encoding="utf-8") == content


def test_exclusion_digest_ignores_order_and_separates_rules() -> None:
    first = exclusion_digest({"capture_not_admitted": ["b", "a"]})
    assert first == exclusion_digest(
        {"capture_not_admitted": frozenset({"a", "b"}), "unregistered_shot": []}
    )
    assert first != exclusion_digest({"unregistered_shot": ["a", "b"]})
    assert first != exclusion_digest({"capture_not_admitted": ["a"]})
    assert exclusion_digest({}) != first


def _run(tmp_path: Path, data: base.Data, **changes: Any) -> Any:
    rules = base.registration(tmp_path)
    return base.inputs(tmp_path, data, rules, **changes)


def test_a_rerun_with_new_exclusions_is_marked_exploratory(tmp_path: Path) -> None:
    data = base.synthetic(slope=1.0)
    run = _run(tmp_path, data)
    first = run_rung2(run)
    again = run_rung2(run)
    for result in (first, again):
        assert not result.exploratory
        assert result.earlier_other_readings == 0
    assert first.exclusion_digest == exclusion_digest(run.declared_exclusions)
    assert "No earlier reading under another" in render_rung2_markdown(first)
    drop = run.split.held_out_ids[:5]
    features = {
        swing: values
        for swing, values in run.load_held_out_features().items()
        if swing not in drop
    }
    rerun = run_rung2(
        replace(
            run,
            declared_exclusions={"capture_not_admitted": drop},
            load_held_out_features=lambda: features,
        )
    )
    assert rerun.exploratory
    assert rerun.earlier_other_readings == 1
    assert rerun.exclusion_digest != first.exclusion_digest
    text = render_rung2_markdown(rerun)
    assert "**Exploratory reading.**" in text
    assert f"`{rerun.exclusion_digest}`" in text
    assert "supports no claim" in text
    assert all(not item.supports_claim for item in rerun.baseline_benchmark or ())


def test_a_reading_is_logged_even_if_the_outcomes_are_then_refused(
    tmp_path: Path,
) -> None:
    run = _run(tmp_path, base.synthetic(slope=1.0))

    def peek(_: object) -> Any:
        raise ContractError("the caller saw the outcomes and stopped")

    with pytest.raises(ContractError, match="stopped"):
        run_rung2(replace(run, load_held_out=peek))
    assert len(_logged(run.run_directory)) == 1


def test_a_run_that_reads_nothing_logs_nothing(tmp_path: Path) -> None:
    data = base.synthetic(slope=1.0)
    rules = base.registration(tmp_path, signed=False)
    run = base.inputs(tmp_path, data, rules, **base.UNREAD)
    result = run_rung2(run)
    assert not (run.run_directory / READING_LOG_NAME).exists()
    assert not result.exploratory
    assert result.exclusion_digest == exclusion_digest({})
    assert "no held-out outcome was read" in render_rung2_markdown(result)
    with pytest.raises(ContractError, match="was not read"):
        replace(result, earlier_other_readings=1)


def test_a_corrupt_log_stops_the_run_before_any_outcome_is_read(
    tmp_path: Path,
) -> None:
    run = _run(tmp_path, base.synthetic(slope=1.0), load_held_out=base.never)
    (run.run_directory / READING_LOG_NAME).write_text("{", encoding="utf-8")
    with pytest.raises(ScoringRefusedError, match="reading log"):
        run_rung2(run)


def test_a_run_directory_that_does_not_exist_is_refused(tmp_path: Path) -> None:
    run = _run(tmp_path, base.synthetic(slope=1.0))
    for directory in (tmp_path / "absent", None):
        with pytest.raises(ContractError, match="run_directory"):
            replace(run, run_directory=directory)
