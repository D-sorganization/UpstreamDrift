"""Run a contracted tool without FastAPI or Qt (Issue #17332 / Epic #17252).

A runner turns the inputs ``validate_inputs`` accepted into one result per result
kind its contract declares. Registration fails closed: only a contracted tool
gets a runner, only one per tool, and only one declaring exactly its contract's
kinds in that order. A run always rests terminal: a result that misses a kind,
adds one, holds a non-finite number, or never came back is a *failed* record.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, get_args

from pydantic import JsonValue

from .contract import ToolContract
from .inputs import _is_json, input_digest
from .registry import ToolContractRegistry

ToolRunStatus = Literal["completed", "failed"]
_STATUSES = get_args(ToolRunStatus)

_RUNNER_ERRORS: tuple[type[Exception], ...] = (
    ValueError,
    TypeError,
    RuntimeError,
    ImportError,
    ArithmeticError,
    LookupError,
    OSError,
)
"""What a runner may raise that counts as a failed run, not a defect here."""


class UnknownToolRunnerError(LookupError):
    """No runner is registered for the contracted tool."""


class DuplicateToolRunnerError(ValueError):
    """The tool already has a runner; the registered one is kept."""


class ToolRunnerKindsError(ValueError):
    """A runner declares result kinds other than its contract's."""


class ToolRunnerRegistrationError(RuntimeError):
    """The runner could not be built, so the tool is left without one."""


@dataclass(frozen=True)
class ToolRunner:
    """One tool's execution: its name, the kinds it returns, and the callable."""

    runner_id: str
    result_kinds: tuple[str, ...]
    invoke: Callable[[Mapping[str, JsonValue], ToolContract], Mapping[str, JsonValue]]

    def __post_init__(self) -> None:
        if not self.runner_id.strip() or not callable(self.invoke):
            raise ValueError(
                f"runner {self.runner_id!r} needs a non-blank id and a callable invoke"
            )
        kinds = tuple(self.result_kinds)
        if len(set(kinds)) != len(kinds) or "" in [str(kind).strip() for kind in kinds]:
            raise ValueError(
                f"result kinds must be non-blank and unique: {list(kinds)}"
            )


@dataclass(frozen=True)
class ToolRunRecord:
    """The whole history of one run, in its contract's terms."""

    tool_id: str
    runner_id: str
    inputs: Mapping[str, JsonValue]
    input_digest: str
    result_kinds: tuple[str, ...]
    status: ToolRunStatus
    results: Mapping[str, JsonValue] | None
    reason: str | None
    created_at: datetime
    started_at: datetime
    finished_at: datetime

    def __post_init__(self) -> None:
        if self.status not in _STATUSES:
            raise ValueError(f"a run must rest {_STATUSES}, not {self.status!r}")
        if self.status == "failed":
            if self.results is not None or not (self.reason or "").strip():
                raise ValueError(
                    "a failed run carries a non-blank reason and no results"
                )
            return
        if self.results is None:
            raise ValueError("a completed run must carry results for every kind")
        if self.reason is not None:
            raise ValueError("a completed run carries no reason, only its results")
        if tuple(self.results) != tuple(self.result_kinds):
            odd = sorted(map(repr, set(self.results) ^ set(self.result_kinds)))
            raise ValueError(
                f"a completed run holds {list(self.result_kinds)}, not {odd}"
            )


def _mismatch(runner: ToolRunner, produced: Mapping[str, JsonValue]) -> str | None:
    """Return why ``produced`` is not a complete typed mapping, or ``None``."""
    given, declared = set(produced), set(runner.result_kinds)
    if missing := sorted(declared - given):
        return f"runner {runner.runner_id!r} returned no {missing}"
    if extra := sorted(map(repr, given - declared)):
        return f"runner {runner.runner_id!r} returned undeclared kinds {extra}"
    if odd := sorted(map(repr, (k for k, v in produced.items() if not _is_json(v)))):
        return f"runner {runner.runner_id!r} returned non-JSON results {odd}"
    return None


class ToolRunnerRegistry:
    """One runner per contracted tool; ``contracts`` bounds which tools exist."""

    def __init__(self, contracts: ToolContractRegistry) -> None:
        """Raise ``TypeError`` unless ``contracts`` is a contract registry."""
        if not isinstance(contracts, ToolContractRegistry):
            raise TypeError(
                f"contracts must be a ToolContractRegistry, not {type(contracts).__name__}"
            )
        self._contracts = contracts
        self._runners: dict[str, tuple[ToolRunner, ToolContract]] = {}

    def register(self, tool_id: str, build: Callable[[], ToolRunner]) -> ToolRunner:
        """Give ``tool_id`` the runner ``build`` returns, and return that runner.

        The runner is built here rather than passed in so a tool whose runner
        needs a heavy engine import does not cost one at module import.

        Raises:
            UnknownToolContractError: ``tool_id`` has no contract.
            DuplicateToolRunnerError: it already has a runner, which is kept.
            ToolRunnerRegistrationError: ``build`` raised; it is the cause.
            ToolRunnerKindsError: the runner declares other kinds, or the same
                ones in another order, than the contract. The last two leave it
                with no runner.
        """
        contract = self._contracts.get(tool_id)
        if tool_id in self._runners:
            raise DuplicateToolRunnerError(f"tool {tool_id!r} already has a runner")
        try:
            runner = build()
        except _RUNNER_ERRORS as exc:
            raise ToolRunnerRegistrationError(
                f"tool {tool_id!r}: its runner could not be built: {exc}"
            ) from exc
        declared = tuple(runner.result_kinds)
        expected = tuple(result.kind for result in contract.results)
        if declared != expected:
            odd = sorted(map(repr, set(declared) ^ set(expected)))
            raise ToolRunnerKindsError(
                f"tool {tool_id!r}: the runner declares {list(declared)} and the "
                f"contract {list(expected)}, so {odd} differ"
            )
        self._runners[tool_id] = (runner, contract)
        return runner

    def get(self, tool_id: str) -> ToolRunner:
        """Return the runner of ``tool_id``; ``UnknownToolRunnerError`` if none."""
        return self._resolve(tool_id)[0]

    def tools(self) -> tuple[str, ...]:
        """Return every tool id that has a runner, sorted."""
        return tuple(sorted(self._runners))

    def run(
        self,
        tool_id: str,
        inputs: Mapping[str, JsonValue],
        *,
        created_at: datetime | None = None,
    ) -> ToolRunRecord:
        """Run ``tool_id`` on ``inputs`` and return the record of the attempt.

        Pre: ``inputs`` are the ones ``validate_inputs`` returned for the
        contract of ``tool_id``; they are not checked against it again. Post:
        the record rests terminal — ``completed`` with one value per declared
        kind, or ``failed`` naming why — no exception a runner is allowed to
        raise escapes, and the record shares no data with ``inputs``, the
        runner's argument or the value it returned.

        Raises:
            UnknownToolRunnerError: the tool has no runner.
            TypeError: ``inputs`` is not a mapping.
            ValueError: ``inputs`` are not strict JSON, so no record names them.
        """
        runner, contract = self._resolve(tool_id)
        if not isinstance(inputs, Mapping):
            raise TypeError(f"inputs must be a mapping, not {type(inputs).__name__}")
        created = created_at or datetime.now(UTC)
        digest = input_digest(contract, inputs)
        started = datetime.now(UTC)
        given = copy.deepcopy(dict(inputs))
        reason, results = _attempt(runner, copy.deepcopy(given), contract)
        return ToolRunRecord(
            tool_id=tool_id,
            runner_id=runner.runner_id,
            inputs=given,
            input_digest=digest,
            result_kinds=tuple(runner.result_kinds),
            status="failed" if reason else "completed",
            results=results,
            reason=reason,
            created_at=created,
            started_at=started,
            finished_at=datetime.now(UTC),
        )

    def _resolve(self, tool_id: str) -> tuple[ToolRunner, ToolContract]:
        found = self._runners.get(tool_id)
        if found is None:
            raise UnknownToolRunnerError(f"no runner registered for tool {tool_id!r}")
        return found


def _attempt(
    runner: ToolRunner,
    inputs: dict[str, JsonValue],
    contract: ToolContract,
) -> tuple[str | None, dict[str, JsonValue] | None]:
    """Return the reason and the results of one runner call; never both."""
    try:
        produced = runner.invoke(inputs, contract)
    except _RUNNER_ERRORS as exc:
        return f"{type(exc).__name__}: {exc}", None
    if not isinstance(produced, Mapping):
        named = type(produced).__name__
        return f"runner {runner.runner_id!r} returned {named}, not a mapping", None
    if reason := _mismatch(runner, produced):
        return reason, None
    return None, {kind: copy.deepcopy(produced[kind]) for kind in runner.result_kinds}
