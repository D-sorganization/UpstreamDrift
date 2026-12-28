"""Canonical-core tool adapter for Sidekick's agentic action layer.

Issue #6811 / CC-38 constrains tool-calling Sidekick actions to canonical
operations only: configure, validate, run, compare, and interpret. This module
does not import engine implementations. Hosts provide a
:class:`CanonicalActionPort` that already speaks the canonical API, and this
adapter exposes only the fixed action ids below through
:class:`~sidekick.agent.action_service.SidekickActionService`.

Safety properties:

* fixed allowlist; callers cannot supply an arbitrary method name or module path;
* ``canonical.run`` requires ``_confirmed=True`` at the handler boundary;
* dry-runs are handled by ``SidekickActionService`` before reaching the port;
* every non-dry invocation flows through the existing audit/policy service.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

from .action_service import ActionDescriptor, ActionResult

__all__ = [
    "CANONICAL_ACTION_IDS",
    "CanonicalActionPort",
    "CanonicalOperationResult",
    "CanonicalToolAdapter",
]

CanonicalActionId = Literal[
    "canonical.configure",
    "canonical.validate",
    "canonical.run",
    "canonical.compare",
    "canonical.interpret",
]

CANONICAL_ACTION_IDS: frozenset[str] = frozenset(
    {
        "canonical.configure",
        "canonical.validate",
        "canonical.run",
        "canonical.compare",
        "canonical.interpret",
    }
)
_CONFIRMED_KEY = "_confirmed"


@dataclass(frozen=True, slots=True)
class CanonicalOperationResult:
    """Port-level result that maps directly to ``ActionResult``.

    ``provenance`` is required for mutating/run operations and optional for
    read-only configure/validate/compare/interpret calls.
    """

    ok: bool
    value: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ok and self.error is not None:
            raise ValueError("ok=True forbids error")
        if not self.ok and not self.error:
            raise ValueError("ok=False requires error")


@runtime_checkable
class CanonicalActionPort(Protocol):
    """Host-provided canonical API boundary.

    Implementations may resolve session-local artifacts, call canonical-core
    validators, or submit canonical run requests. They must not expose raw
    engine methods to this adapter.
    """

    def configure(self, request: Mapping[str, Any]) -> CanonicalOperationResult:
        """Normalize a canonical setup request without running it."""
        ...

    def validate(self, request: Mapping[str, Any]) -> CanonicalOperationResult:
        """Validate canonical artifacts and unit/conformance contracts."""
        ...

    def run(self, request: Mapping[str, Any]) -> CanonicalOperationResult:
        """Execute an already-validated canonical run request."""
        ...

    def compare(self, request: Mapping[str, Any]) -> CanonicalOperationResult:
        """Compare canonical run outputs or validation reports."""
        ...

    def interpret(self, request: Mapping[str, Any]) -> CanonicalOperationResult:
        """Interpret canonical run outputs for the user."""
        ...


class CanonicalToolAdapter:
    """Sidekick action handler for allowlisted canonical-core operations."""

    namespace = "canonical"

    def __init__(self, *, port: CanonicalActionPort) -> None:
        if not isinstance(port, CanonicalActionPort):
            raise TypeError(
                f"port must satisfy CanonicalActionPort, got {type(port).__name__}"
            )
        self._port = port
        self._dispatch = {
            "canonical.configure": self._configure,
            "canonical.validate": self._validate,
            "canonical.run": self._run,
            "canonical.compare": self._compare,
            "canonical.interpret": self._interpret,
        }

    def describe(self) -> Sequence[ActionDescriptor]:
        """Return the fixed canonical-operation action allowlist."""
        return _DESCRIPTORS

    def invoke(self, action_id: str, params: Mapping[str, Any]) -> ActionResult:
        """Dispatch one allowlisted canonical action."""
        handler = self._dispatch.get(action_id)
        if handler is None:
            return ActionResult(ok=False, error=f"canonical action denied: {action_id}")
        return handler(params)

    def _configure(self, params: Mapping[str, Any]) -> ActionResult:
        return _to_action_result(self._port.configure(_strip_control_params(params)))

    def _validate(self, params: Mapping[str, Any]) -> ActionResult:
        return _to_action_result(self._port.validate(_strip_control_params(params)))

    def _run(self, params: Mapping[str, Any]) -> ActionResult:
        if not bool(params.get(_CONFIRMED_KEY)):
            return ActionResult(
                ok=False,
                error="canonical.run requires _confirmed=True after user approval",
                metadata={"requires_confirmation": True},
            )
        return _to_action_result(self._port.run(_strip_control_params(params)))

    def _compare(self, params: Mapping[str, Any]) -> ActionResult:
        return _to_action_result(self._port.compare(_strip_control_params(params)))

    def _interpret(self, params: Mapping[str, Any]) -> ActionResult:
        return _to_action_result(self._port.interpret(_strip_control_params(params)))


def _to_action_result(result: CanonicalOperationResult) -> ActionResult:
    metadata: dict[str, Any] = {}
    if result.provenance:
        metadata["provenance"] = dict(result.provenance)
    if result.ok:
        return ActionResult(ok=True, value=dict(result.value), metadata=metadata)
    return ActionResult(ok=False, error=result.error)


def _strip_control_params(params: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in params.items() if key != _CONFIRMED_KEY}


def _object_schema(
    properties: Mapping[str, Any], required: Sequence[str]
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": dict(properties),
        "required": list(required),
    }


_DESCRIPTORS: tuple[ActionDescriptor, ...] = (
    ActionDescriptor(
        action_id="canonical.configure",
        summary=(
            "Prepare a canonical simulation setup without touching raw engine APIs."
        ),
        params_schema=_object_schema(
            {
                "request": {"type": "object"},
                "session_id": {"type": "string"},
            },
            ["request"],
        ),
        side_effects="read",
        reversible=False,
    ),
    ActionDescriptor(
        action_id="canonical.validate",
        summary="Validate canonical artifacts, units, and conformance contracts.",
        params_schema=_object_schema(
            {
                "artifact_type": {"type": "string"},
                "payload": {"type": "object"},
                "engine": {"type": "string"},
            },
            ["artifact_type", "payload"],
        ),
        side_effects="read",
        reversible=False,
    ),
    ActionDescriptor(
        action_id="canonical.run",
        summary="Run a confirmed canonical simulation request with provenance.",
        params_schema=_object_schema(
            {
                "request": {"type": "object"},
                "_confirmed": {"type": "boolean"},
            },
            ["request"],
        ),
        side_effects="destructive",
        reversible=False,
    ),
    ActionDescriptor(
        action_id="canonical.compare",
        summary="Compare canonical run outputs or validation reports.",
        params_schema=_object_schema(
            {
                "left": {"type": "object"},
                "right": {"type": "object"},
                "metric": {"type": "string"},
            },
            ["left", "right"],
        ),
        side_effects="read",
        reversible=False,
    ),
    ActionDescriptor(
        action_id="canonical.interpret",
        summary="Interpret canonical simulation outputs without engine access.",
        params_schema=_object_schema(
            {
                "result": {"type": "object"},
                "question": {"type": "string"},
            },
            ["result"],
        ),
        side_effects="read",
        reversible=False,
    ),
)
