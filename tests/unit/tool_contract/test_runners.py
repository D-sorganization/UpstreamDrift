"""Contracted tool runs, headless (Issue #17332 / Epic #17252)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace

import pytest

from src.shared.python.core.error_utils import ModelLoadError, SimulationError
from src.shared.python.tool_contract import (
    DuplicateToolRunnerError,
    ResultHint,
    ToolContract,
    ToolContractRegistry,
    ToolRunRecord,
    ToolRunner,
    ToolRunnerKindsError,
    ToolRunnerRegistry,
    ToolRunnerRegistrationError,
    UiHints,
    UnknownToolContractError,
    UnknownToolRunnerError,
    input_digest,
)

pytestmark = pytest.mark.unit

_TOOL = "perturbation_analysis"
_OTHER = "swing_report_package"
_JSON = {"media_type": "application/json", "viewer": "download"}


def _contract(
    tool_id: str = _TOOL, kinds: tuple[str, ...] = ("study",)
) -> ToolContract:
    return ToolContract(
        schema_version=1,
        tool_id=tool_id,
        title=f"Title of {tool_id}",
        input_schema={"type": "object", "properties": {"seed": {"type": "integer"}}},
        ui_hints=UiHints(),
        results=tuple(
            ResultHint.model_validate({"kind": kind, "title": kind, **_JSON})
            for kind in kinds
        ),
    )


def _study(inputs: Mapping[str, object], contract: ToolContract) -> dict[str, object]:
    assert contract.tool_id == _TOOL, "a runner is handed its own contract"
    return {"study": {"seed": inputs["seed"]}}


def _runner(
    kinds: tuple[str, ...] = ("study",),
    produce: Callable[..., Mapping[str, object]] = _study,
) -> ToolRunner:
    return ToolRunner(runner_id="stub", result_kinds=kinds, invoke=produce)


def _registry(*contracts: ToolContract) -> ToolRunnerRegistry:
    return ToolRunnerRegistry(ToolContractRegistry(contracts or (_contract(),)))


@pytest.fixture
def settled() -> ToolRunRecord:
    """The record of a run that produced exactly what its contract declares."""
    runners = _registry()
    runners.register(_TOOL, lambda: _runner())
    return runners.run(_TOOL, {"seed": 1})


def test_registering_a_runner_for_an_unknown_contract_is_refused() -> None:
    runners = _registry()
    with pytest.raises(UnknownToolContractError, match=repr(_OTHER)):
        runners.register(_OTHER, lambda: _runner())
    assert runners.tools() == ()


def test_a_second_runner_is_refused_and_the_first_is_kept() -> None:
    runners = _registry()
    first = runners.register(_TOOL, lambda: _runner())
    with pytest.raises(DuplicateToolRunnerError, match=_TOOL):
        runners.register(_TOOL, lambda: _runner(produce=lambda inputs, contract: {}))
    assert runners.get(_TOOL) is first


@pytest.mark.parametrize(
    ("kinds", "differing"),
    [
        (("ghost",), ("ghost", "study")),
        ((), ("study",)),
        (("study", "extra"), ("extra",)),
    ],
)
def test_a_runner_declaring_other_kinds_than_its_contract_is_refused(
    kinds: tuple[str, ...], differing: tuple[str, ...]
) -> None:
    runners = _registry()
    with pytest.raises(ToolRunnerKindsError) as raised:
        runners.register(_TOOL, lambda: _runner(kinds=kinds))
    assert all(repr(kind) in str(raised.value) for kind in differing)
    assert runners.tools() == ()


def test_a_runner_that_cannot_be_built_is_refused_with_its_cause() -> None:
    def broken() -> ToolRunner:
        raise ImportError("no engine in this runtime")

    runners = _registry()
    with pytest.raises(ToolRunnerRegistrationError, match="no engine") as raised:
        runners.register(_TOOL, broken)
    assert isinstance(raised.value.__cause__, ImportError)
    assert runners.tools() == ()


def test_a_runner_that_orders_the_kinds_otherwise_is_refused() -> None:
    runners = _registry(_contract(kinds=("study", "report")))
    with pytest.raises(ToolRunnerKindsError, match=r"\['report', 'study'\]"):
        runners.register(_TOOL, lambda: _runner(("report", "study"), lambda i, c: {}))
    assert runners.tools() == ()


def test_a_valid_run_returns_a_typed_record_naming_its_contract(
    settled: ToolRunRecord,
) -> None:
    assert settled.status == "completed" and settled.reason is None
    assert settled.results == {"study": {"seed": 1}}
    assert settled.result_kinds == tuple(settled.results) == ("study",)
    assert (settled.tool_id, settled.runner_id, settled.inputs) == (
        _TOOL,
        "stub",
        {"seed": 1},
    )
    assert settled.input_digest == input_digest(_contract(), {"seed": 1})
    assert settled.created_at <= settled.started_at <= settled.finished_at


def test_running_a_contract_without_a_runner_is_refused_before_any_work() -> None:
    runners = _registry(_contract(), _contract(_OTHER, ()))
    with pytest.raises(UnknownToolRunnerError, match=repr(_OTHER)):
        runners.run(_OTHER, {})


@pytest.mark.parametrize(
    ("kinds", "produce", "offence"),
    [
        (("study", "report"), lambda inputs, contract: {"study": {}}, "report"),
        (("study",), lambda inputs, contract: {"study": 1, "ghost": 2}, "ghost"),
        (("study",), lambda inputs, contract: ["study"], "mapping"),
        (("study",), lambda inputs, contract: {"study": float("nan")}, "study"),
        (("study",), lambda inputs, contract: {"study": float("inf")}, "study"),
        (("study",), lambda inputs, contract: {"study": object()}, "study"),
    ],
)
def test_a_result_that_is_not_the_declared_mapping_is_a_failed_run(
    kinds: tuple[str, ...], produce: Callable[..., Mapping[str, object]], offence: str
) -> None:
    runners = _registry(_contract(kinds=kinds))
    runners.register(_TOOL, lambda: _runner(kinds, produce))
    record = runners.run(_TOOL, {})
    assert record.status == "failed" and record.results is None
    assert offence in str(record.reason)


def test_a_raising_runner_fails_the_run_and_keeps_its_reason() -> None:
    def boom(
        inputs: Mapping[str, object], contract: ToolContract
    ) -> Mapping[str, object]:
        raise RuntimeError("solver diverged")

    runners = _registry()
    runners.register(_TOOL, lambda: _runner(produce=boom))
    record = runners.run(_TOOL, {"seed": 1})
    assert record.status == "failed" and record.results is None
    assert "RuntimeError: solver diverged" in str(record.reason)
    assert record.finished_at >= record.started_at


class _EngineBoom(Exception):
    """A plain-``Exception`` runner failure outside the builtin families."""


@pytest.mark.parametrize(
    "blowup",
    [
        SimulationError("solver diverged"),
        ModelLoadError("swing.xml", "missing file"),
        AttributeError("'stub' object has no attribute 'engine'"),
        _EngineBoom("engine exploded"),
    ],
    ids=["SimulationError", "ModelLoadError", "AttributeError", "plain-Exception"],
)
def test_a_runner_raising_outside_the_builtin_families_still_fails_the_run(
    blowup: Exception,
) -> None:
    def boom(
        inputs: Mapping[str, object], contract: ToolContract
    ) -> Mapping[str, object]:
        raise blowup

    runners = _registry()
    runners.register(_TOOL, lambda: _runner(produce=boom))
    record = runners.run(_TOOL, {"seed": 1})
    assert record.status == "failed" and record.results is None
    assert f"{type(blowup).__name__}: {blowup}" in str(record.reason)


def test_a_run_shares_no_state_with_the_caller_or_the_runner() -> None:
    produced, inputs = {"study": {"seed": [1]}}, {"seed": [1]}

    def stealing(
        given: Mapping[str, object], contract: ToolContract
    ) -> dict[str, object]:
        given["seed"], given["extra"] = [9], 1
        return produced

    runners = _registry()
    runners.register(_TOOL, lambda: _runner(produce=stealing))
    record = runners.run(_TOOL, inputs)
    produced["study"]["seed"] = [7]
    inputs["seed"].append(8)
    assert record.inputs == {"seed": [1]}
    assert record.results == {"study": {"seed": [1]}}


@pytest.mark.parametrize(
    ("changes", "offence"),
    [
        ({"status": "running"}, "running"),
        ({"status": "completed", "results": None}, "results"),
        ({"status": "completed", "reason": "late"}, "reason"),
        ({"status": "failed", "results": {"study": 1}, "reason": "x"}, "results"),
        ({"status": "failed", "results": None, "reason": "   "}, "reason"),
        ({"status": "completed", "results": {"ghost": 1}}, "ghost"),
        ({"results": {"study": float("nan")}}, "JSON"),
        ({"results": {"study": object()}}, "JSON"),
        ({"results": ("study",)}, "mapping"),
    ],
)
def test_a_forged_record_is_refused(
    settled: ToolRunRecord, changes: dict[str, object], offence: str
) -> None:
    with pytest.raises(ValueError, match=offence):
        replace(settled, **changes)


def test_parts_of_the_wrong_shape_are_refused() -> None:
    with pytest.raises(TypeError, match="ToolContractRegistry"):
        ToolRunnerRegistry({_TOOL: _contract()})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="runner"):
        ToolRunner(runner_id="  ", result_kinds=("study",), invoke=_study)
    with pytest.raises(ValueError, match="unique"):
        ToolRunner(runner_id="stub", result_kinds=("study", " "), invoke=_study)
    runners = _registry()
    runners.register(_TOOL, lambda: _runner())
    with pytest.raises(TypeError, match="mapping"):
        runners.run(_TOOL, ["seed", 1])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="JSON"):
        runners.run(_TOOL, {"seed": float("nan")})
