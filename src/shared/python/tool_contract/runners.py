"""Run a contracted tool without FastAPI or Qt (Issue #17332 / Epic #17252).

A runner turns validated inputs into one result per declared kind. Registration
fails closed (one per contracted tool, exactly its contract's kinds, in order).
Every run rests terminal: a bad or missing result or a raise is *failed*.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal, get_args

from pydantic import JsonValue, TypeAdapter

from .contract import ToolContract
from .inputs import _is_json, input_digest
from .registry import ToolContractRegistry

ToolRunStatus = Literal["completed", "failed"]
_STATUSES = get_args(ToolRunStatus)
_JSON_OBJECT = TypeAdapter(dict[str, JsonValue])


def _snapshot(values: Mapping[str, JsonValue], label: str) -> dict[str, JsonValue]:
    """Copy through the same JSON field type used by the HTTP response model."""
    try:
        data = _JSON_OBJECT.validate_python(dict(values), strict=True)
        if not _is_json(data):
            raise ValueError("non-finite or unencodable number")
        # JSON escaping alone can hide invalid Unicode from the UTF-8 response.
        _JSON_OBJECT.dump_json(data)
        return data
    except (ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"{label} must be strict JSON") from exc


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
        if (
            not isinstance(self.runner_id, str)
            or not self.runner_id.strip()
            or not callable(self.invoke)
        ):
            raise ValueError(
                f"runner {self.runner_id!r} needs a non-blank id and a callable invoke"
            )
        try:
            kinds = tuple(self.result_kinds)
        except TypeError as exc:
            raise ValueError("Expected a sequence of result kinds") from exc
        if (
            isinstance(self.result_kinds, (str, bytes))
            or any(
                not isinstance(kind, str) or isinstance(kind, bool) for kind in kinds
            )
            or len(set(kinds)) != len(kinds)
            or "" in [kind.strip() for kind in kinds]
        ):
            raise ValueError(
                f"result kinds must be non-blank and unique: {list(kinds)}"
            )
        object.__setattr__(self, "result_kinds", kinds)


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
        if not isinstance(self.results, Mapping):
            raise ValueError("a completed run results must be a mapping of kinds")
        if tuple(self.results) != tuple(self.result_kinds):
            odd = sorted(map(repr, set(self.results) ^ set(self.result_kinds)))
            raise ValueError(
                f"a completed run holds {list(self.result_kinds)}, not {odd}"
            )
        snapshot = _snapshot(self.results, f"results for {self.result_kinds}")
        object.__setattr__(self, "results", snapshot)


def _mismatch(runner: ToolRunner, produced: Mapping[str, JsonValue]) -> str | None:
    given, declared = set(produced), set(runner.result_kinds)
    if missing := sorted(declared - given):
        return f"runner {runner.runner_id!r} returned no {missing}"
    if extra := sorted(map(repr, given - declared)):
        return f"runner {runner.runner_id!r} returned undeclared kinds {extra}"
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
        """Build and register ``tool_id``'s runner (deferred import).

        Raises: ``UnknownToolContractError``, ``DuplicateToolRunnerError``
        (first kept), ``ToolRunnerRegistrationError`` (cause chained), or
        ``ToolRunnerKindsError``; failures leave no runner registered.
        """
        contract = self._contracts.get(tool_id)
        if tool_id in self._runners:
            raise DuplicateToolRunnerError(f"tool {tool_id!r} already has a runner")
        try:
            runner = build()
        except Exception as exc:
            raise ToolRunnerRegistrationError(
                f"tool {tool_id!r}: its runner could not be built: {exc}"
            ) from exc
        if not isinstance(runner, ToolRunner):
            raise ToolRunnerRegistrationError(
                f"tool {tool_id!r}: build returned {type(runner).__name__}, not a runner"
            )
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
        """Run ``tool_id`` on validated ``inputs``; always a terminal record.

        Raises: ``UnknownToolRunnerError``, ``TypeError`` (non-mapping
        inputs), ``ValueError`` (non-strict-JSON inputs).
        """
        runner, contract = self._resolve(tool_id)
        if not isinstance(inputs, Mapping):
            raise TypeError(f"inputs must be a mapping, not {type(inputs).__name__}")
        created = created_at or datetime.now(UTC)
        given = _snapshot(inputs, "runner inputs")
        digest = input_digest(contract, given)
        started = datetime.now(UTC)

        def settle(
            results: dict[str, JsonValue] | None, reason: str | None
        ) -> ToolRunRecord:
            return ToolRunRecord(
                tool_id=tool_id,
                runner_id=runner.runner_id,
                inputs=given,
                input_digest=digest,
                result_kinds=runner.result_kinds,
                status="failed" if reason else "completed",
                results=results,
                reason=reason,
                created_at=created,
                started_at=started,
                finished_at=datetime.now(UTC),
            )

        # A lazy result can fail while being read, after invoke has returned.
        try:
            produced = runner.invoke(copy.deepcopy(given), contract)
            if not isinstance(produced, Mapping):
                named = type(produced).__name__
                return settle(
                    None, f"runner {runner.runner_id!r} returned {named}, not a mapping"
                )
            values = dict(produced)
            if reason := _mismatch(runner, values):
                return settle(None, reason)
            return settle({k: values[k] for k in runner.result_kinds}, None)
        except Exception as exc:
            return settle(None, f"{type(exc).__name__}: {exc}")

    def _resolve(self, tool_id: str) -> tuple[ToolRunner, ToolContract]:
        found = self._runners.get(tool_id)
        if found is None:
            raise UnknownToolRunnerError(f"no runner registered for tool {tool_id!r}")
        return found
