"""Results must stay bound to the registered contract through settlement (#17332)."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import Any

import pytest
from src.shared.python.tool_contract import ToolRunRecord, ToolRunner

from .test_runners import _TOOL, _registry

pytestmark = pytest.mark.unit


def _run(value: Any) -> ToolRunRecord:
    registry = _registry()
    registry.register(
        _TOOL, lambda: ToolRunner("study", ("study",), lambda *_: {"study": value})
    )
    return registry.run(_TOOL, {"seed": 5})


def test_result_kinds_are_bound_at_registration() -> None:
    registry = _registry()
    declared: Any = ["study"]
    registry.register(
        _TOOL, lambda: ToolRunner("study", declared, lambda *_: {"other": 1})
    )
    declared[0] = "other"
    record = registry.run(_TOOL, {})
    assert record.status == "failed" and record.results is None
    assert record.result_kinds == ("study",)
    assert "study" in str(record.reason)


def _nested() -> list[Any]:
    nested: list[Any] = []
    for _ in range(2000):
        nested = [nested]
    return nested


def _cycle() -> list[Any]:
    values: list[Any] = []
    values.append(values)
    return values


@pytest.mark.parametrize(
    "bad",
    [
        _nested(),
        _cycle(),
        {1: "one"},
        (1, 2),
        [float("nan")],
        [float("inf")],
        10**5000,
        chr(0xD800),
    ],
    ids=["deep", "cycle", "key", "tuple", "nan", "inf", "overflow", "unicode"],
)
def test_unservable_results_fail_before_publication(bad: Any) -> None:
    record = _run(bad)
    assert record.status == "failed" and record.results is None
    assert "study" in str(record.reason)
    with pytest.raises(ValueError, match="JSON"):
        replace(_run(0), results={"study": bad})


def test_runner_mapping_read_failure_is_terminal() -> None:
    class Results(Mapping[str, Any]):
        def __iter__(self) -> Iterator[str]:
            yield "study"

        def __len__(self) -> int:
            return 1

        def __getitem__(self, key: str) -> Any:
            raise RuntimeError("study unavailable")

    registry = _registry()
    registry.register(
        _TOOL, lambda: ToolRunner("study", ("study",), lambda *_: Results())
    )
    record = registry.run(_TOOL, {})
    assert record.status == "failed" and record.results is None
    assert "study unavailable" in str(record.reason)


def test_nested_json_snapshot_preserves_numbers_and_shared_inputs() -> None:
    item = [True, 1, 1.25, None, "α"]
    record = _run([item, item])
    item.clear()
    assert record.status == "completed"
    assert record.results == {"study": [[True, 1, 1.25, None, "α"]] * 2}


@pytest.mark.parametrize("bad", [_nested(), _cycle()], ids=["deep", "cycle"])
def test_unrepresentable_inputs_never_reach_the_runner(bad: Any) -> None:
    registry = _registry()
    registry.register(
        _TOOL,
        lambda: ToolRunner(
            "study", ("study",), lambda *_: pytest.fail("invalid inputs were admitted")
        ),
    )
    with pytest.raises(ValueError, match="JSON"):
        registry.run(_TOOL, {"seed": bad})


@pytest.mark.parametrize(
    "identifier,kinds", [(None, ("study",)), ("ok", None), ("ok", [True])]
)
def test_invalid_declarations_fail_as_value_errors(identifier: Any, kinds: Any) -> None:
    with pytest.raises(ValueError):
        ToolRunner(identifier, kinds, lambda *_: {"study": 1})
