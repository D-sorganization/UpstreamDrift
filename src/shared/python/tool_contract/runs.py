"""Running a contracted tool (Issue #17332 / Epic #17252); headless."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from typing import Any

from pydantic import JsonValue

from .contract import ToolContract
from .registry import ToolContractRegistry

# From validated inputs to results keyed by the contract's result kinds.
ToolRunner = Callable[[Mapping[str, JsonValue]], Mapping[str, Any]]


class NoToolRunnerError(LookupError):
    """The tool has a contract, but nothing here can run it."""


class InvalidToolResultError(ValueError):
    """What a runner returned breaks the tool's contract."""


class ToolRunnerRegistry:
    """One runner per tool; a tool without a contract is an unknown one."""

    def __init__(self, contracts: ToolContractRegistry) -> None:
        self._contracts = contracts
        self._runners: dict[str, ToolRunner] = {}

    def register(self, tool_id: str, runner: ToolRunner) -> None:
        """Add a runner, or raise ``ValueError`` if it is a second or not callable."""
        self._contracts.get(tool_id)
        if tool_id in self._runners or not callable(runner):
            raise ValueError(f"tool {tool_id!r} needs one callable runner")
        self._runners[tool_id] = runner

    def get(self, tool_id: str) -> ToolRunner:
        """Return the runner, or raise ``NoToolRunnerError`` if there is none."""
        self._contracts.get(tool_id)
        if tool_id not in self._runners:
            raise NoToolRunnerError(f"tool {tool_id!r} has no runner")
        return self._runners[tool_id]


def run_tool(
    contract: ToolContract, runner: ToolRunner, inputs: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Call ``runner`` once with validated ``inputs``; return its results as new data.

    What it raises propagates. ``InvalidToolResultError``: it did not return a
    filled mapping from declared result kinds to strict JSON values.
    """
    returned = runner(inputs)
    broken = f"tool {contract.tool_id!r}: results"
    if not isinstance(returned, Mapping) or not returned:
        raise InvalidToolResultError(f"{broken} must fill a mapping: {returned!r:.60}")
    declared = {hint.kind for hint in contract.results}
    if unknown := [kind for kind in returned if kind not in declared]:
        raise InvalidToolResultError(f"{broken} of undeclared kinds {unknown}")
    results: dict[str, JsonValue] = {}
    for kind, value in returned.items():
        try:
            results[kind] = json.loads(json.dumps(value, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise InvalidToolResultError(f"{broken} {kind!r} not JSON: {exc}") from exc
    return results
