"""Audited action-dispatch service for the Sidekick agent layer.

Epic #5967 / sub-issue #5971 (S2).

This module owns the single dispatch path that every agentic action flows
through. Adapters (subtab, host, feature-catalog) implement one Protocol
(:class:`SidekickActionHandler`); the planner sees only the facade
(:class:`SidekickActionService`).

Why one service, not many: per-adapter dispatchers would each grow their
own validation, error mapping, audit, and dry-run logic — Law-of-Demeter
violations and the kind of fork-then-diverge maintenance burden that the
2026-05-21 review (#5907) flagged repeatedly.

Design contracts:

* **DbC.** Descriptors validate themselves; the service refuses duplicate
  ``action_id``s at registration time (invariant: ``list_actions()``
  contains no duplicates).
* **LOD.** Planner code calls ``service.invoke(action_id, params)`` and
  never reaches into a handler. Audit sinks see a ``RecordedCall`` value;
  they cannot see the handler instance.
* **DRY.** JSON-Schema validation is a single private helper, reused by
  every action. The dry-run flag is owned here, never duplicated in
  adapters.
* **Headless-safe.** Zero PyQt6 imports.
* **Error handling.** Per ADR-0016: handler-raised exceptions are caught
  via :func:`~core.process_safety.narrow_catch` and translated into
  :class:`ActionResult` (no bare ``except Exception``).
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from src.shared.python.contracts import StateError

from .action_contracts import (
    ActionDescriptor,
    ActionDispatcher,
    ActionResult,
    AuditSink,
    RecordedCall,
    SideEffect,
    SidekickActionHandler,
)

logger = logging.getLogger(__name__)

UTC = timezone.utc  # noqa: UP017

__all__ = [
    "ActionDescriptor",
    "ActionDispatcher",
    "ActionResult",
    "AuditSink",
    "RecordedCall",
    "SideEffect",
    "SidekickActionHandler",
    "SidekickActionService",
    "StateError",
]


def _noop_audit_sink(call: RecordedCall) -> None:  # pragma: no cover - trivial
    return None


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class SidekickActionService:
    """Registry + dispatcher + audit choke-point.

    The service does four things and no more:

    1. Register handlers, refusing duplicate ``action_id``s.
    2. Validate ``params`` against each action's JSON Schema.
    3. Dispatch to the owning handler (or short-circuit on ``dry_run``).
    4. Hand a :class:`RecordedCall` to the audit sink, on success or
       failure.

    Anything more complex (undo, access policy, planner integration) lives
    in dedicated modules and composes with this service.
    """

    def __init__(
        self,
        *,
        audit_sink: AuditSink | None = None,
        dispatcher: ActionDispatcher | None = None,
        policy: object | None = None,
    ) -> None:
        # ``policy`` is typed as ``object`` to avoid a circular import with
        # :mod:`sidekick.agent.access_policy`. Anything with a ``decide``
        # method returning a "PolicyDecision" works. ``None`` disables
        # policy checking — the service dispatches freely.
        self._handlers: dict[str, SidekickActionHandler] = {}
        self._descriptors: dict[str, ActionDescriptor] = {}
        self._audit_sink: AuditSink = audit_sink or _noop_audit_sink
        self.set_dispatcher(dispatcher)
        self._policy = policy
        # Token → (action_id, undo-action-id, undo-params) for undo dispatch.
        self._undo_table: dict[str, tuple[str, Mapping[str, Any]]] = {}
        # Set of tokens already consumed (so a second undo on the same
        # token is a clear error rather than a silent re-do).
        self._consumed_tokens: set[str] = set()

    # ---- Registration ----------------------------------------------------

    def register(self, handler: object) -> None:
        """Register every action published by ``handler``.

        Precondition: ``handler`` satisfies :class:`SidekickActionHandler`.
        Postcondition: every descriptor's ``action_id`` is reachable via
        :meth:`invoke`.

        Raises:
            TypeError: If ``handler`` does not satisfy the Protocol.
            ValueError: If any ``action_id`` collides with one already
                registered.
        """
        if not isinstance(handler, SidekickActionHandler):
            message = (
                "handler must satisfy SidekickActionHandler, got "
                f"{type(handler).__name__}"
            )
            raise TypeError(message)
        typed_handler = handler
        new_descs = list(typed_handler.describe())
        # Reject duplicates atomically — fail before mutating state.
        for desc in new_descs:
            if desc.action_id in self._descriptors:
                raise ValueError(
                    f"duplicate action_id {desc.action_id!r}; already registered"
                )
        for desc in new_descs:
            self._descriptors[desc.action_id] = desc
            self._handlers[desc.action_id] = typed_handler

    # ---- Discovery -------------------------------------------------------

    def list_actions(self) -> tuple[ActionDescriptor, ...]:
        """Return every registered descriptor sorted by ``action_id``."""
        return tuple(self._descriptors[k] for k in sorted(self._descriptors))

    def set_dispatcher(self, dispatcher: ActionDispatcher | None) -> None:
        """Install or clear the action dispatch boundary.

        GUI hosts pass the same zero-argument thunk shape used by the
        shared AI tool registry. In Qt surfaces this is a main-thread
        dispatcher; in tests it can be a fake that records invocation.
        """
        if dispatcher is not None and not callable(dispatcher):
            raise TypeError("dispatcher must be callable or None")
        self._dispatcher = dispatcher

    def set_main_thread_dispatcher(self, dispatcher: ActionDispatcher | None) -> None:
        """Compatibility alias for GUI hosts wiring main-thread marshalling."""
        self.set_dispatcher(dispatcher)

    # ---- Dispatch --------------------------------------------------------

    def invoke(
        self,
        action_id: str,
        params: Mapping[str, Any],
        *,
        dry_run: bool = False,
    ) -> ActionResult:
        """Validate and dispatch one action.

        Args:
            action_id: Must be a registered descriptor's id.
            params: Mapping validated against the descriptor's
                ``params_schema``.
            dry_run: If ``True``, skip the handler entirely and return a
                synthetic success result whose ``metadata['dry_run']`` is
                the supplied params. Audit is still recorded.

        Returns:
            An :class:`ActionResult`. Errors at any layer (unknown id,
            schema failure, handler exception) are returned as
            ``ok=False`` results — this method never raises on user input.
        """
        descriptor = self._descriptors.get(action_id)
        if descriptor is None:
            result = ActionResult(ok=False, error=f"unknown action_id: {action_id!r}")
            self._record(action_id, params, None, result, dry_run)
            return result

        schema_error = _validate_against_schema(params, descriptor.params_schema)
        if schema_error is not None:
            result = ActionResult(
                ok=False, error=f"params validation failed: {schema_error}"
            )
            self._record(action_id, params, descriptor, result, dry_run)
            return result

        # Policy check between schema validation and dispatch. We never
        # reach the handler on a denial — and the audit log captures
        # the attempt with its reason so security incidents are visible.
        if self._policy is not None and not dry_run:
            decision = self._policy.decide(descriptor, params)  # type: ignore[attr-defined]
            if not decision.allowed:
                metadata: dict[str, Any] = {}
                if getattr(decision, "requires_confirmation", False) is True:
                    metadata["requires_confirmation"] = True
                result = ActionResult(
                    ok=False,
                    error=f"forbidden by policy: {decision.reason}",
                    metadata=metadata,
                )
                self._record(action_id, params, descriptor, result, dry_run)
                return result

        if dry_run:
            result = ActionResult(
                ok=True,
                value=None,
                metadata={"dry_run": dict(params), "would_call": action_id},
            )
            self._record(action_id, params, descriptor, result, dry_run)
            return result

        result = self._dispatch(action_id, params)
        # Promote any handler-issued undo request into a service-owned
        # token. The handler may suggest a token string for diagnostics
        # but the canonical one comes from us — that way the undo table
        # is centralised and the chip UI never sees handler-internal
        # ids.
        result = self._maybe_register_undo(action_id, descriptor, result)
        self._record(action_id, params, descriptor, result, dry_run)
        return result

    # ---- Undo ------------------------------------------------------------

    def undo(self, token: str) -> ActionResult:
        """Reverse a previously-issued reversible action.

        Args:
            token: Non-empty token returned in an earlier
                :class:`ActionResult.undo_token`.

        Returns:
            The :class:`ActionResult` of dispatching the inverse action.

        Raises:
            ValueError: If ``token`` is empty.
        """
        if not token:
            raise ValueError("token must be a non-empty string")
        if token in self._consumed_tokens:
            return ActionResult(
                ok=False, error=f"undo token already consumed: {token!r}"
            )
        entry = self._undo_table.get(token)
        if entry is None:
            return ActionResult(ok=False, error=f"unknown undo token: {token!r}")
        undo_action_id, undo_params = entry
        # Mark consumed first so a handler that itself fires the same
        # action does not loop.
        self._consumed_tokens.add(token)
        return self.invoke(undo_action_id, undo_params)

    def _maybe_register_undo(
        self,
        action_id: str,
        descriptor: ActionDescriptor,
        result: ActionResult,
    ) -> ActionResult:
        """Replace any handler-suggested undo_token with a service-owned
        one, and stash the inverse-action payload in the undo table.

        The handler signals an undo opportunity by including
        ``metadata["_undo"]`` with shape
        ``{"action_id": <id>, "params": {...}}``. We extract it, store
        it under a fresh token, strip the private key from the user-
        visible metadata, and stitch the new token into the result.
        """
        if not descriptor.reversible:
            return result
        if not result.ok:
            return result
        undo_request = result.metadata.get("_undo")
        if not isinstance(undo_request, Mapping):
            return result
        inverse_id = undo_request.get("action_id")
        inverse_params = undo_request.get("params", {})
        if not isinstance(inverse_id, str) or not isinstance(inverse_params, Mapping):
            return result
        token = f"undo-{uuid.uuid4().hex}"
        self._undo_table[token] = (inverse_id, dict(inverse_params))
        cleaned_metadata = {k: v for k, v in result.metadata.items() if k != "_undo"}
        return ActionResult(
            ok=True,
            value=result.value,
            error=None,
            undo_token=token,
            metadata=cleaned_metadata,
        )

    # ---- Internals -------------------------------------------------------

    def _safe_invoke(self, action_id: str, params: Mapping[str, Any]) -> ActionResult:
        """Call the handler, translating known exceptions to error results.

        Per ADR-0016 we catch only the narrow set of exceptions a
        well-behaved handler can plausibly raise. Anything else
        (:class:`KeyboardInterrupt`, :class:`SystemExit`, ...) propagates.

        We use an explicit try/except chain rather than
        :func:`~src.shared.python.core.process_safety.narrow_catch` because
        we need the exception value to produce the user-facing error
        string — ``narrow_catch`` is a suppress-and-log helper, the wrong
        tool for translate-and-return.
        """
        handler = self._handlers[action_id]
        try:
            outcome: object = handler.invoke(action_id, params)
        except StateError as exc:
            logger.warning("action %s raised StateError: %s", action_id, exc)
            return ActionResult(ok=False, error=f"state error: {exc}")
        except ValueError as exc:
            logger.warning("action %s raised ValueError: %s", action_id, exc)
            return ActionResult(ok=False, error=f"value error: {exc}")
        except (RuntimeError, LookupError) as exc:
            logger.warning(
                "action %s raised %s: %s", action_id, type(exc).__name__, exc
            )
            return ActionResult(ok=False, error=f"{type(exc).__name__}: {exc}")
        if not isinstance(outcome, ActionResult):
            return ActionResult(
                ok=False,
                error=(
                    f"handler for {action_id!r} returned "
                    f"{type(outcome).__name__}, expected ActionResult"
                ),
            )
        return outcome

    def _dispatch(self, action_id: str, params: Mapping[str, Any]) -> ActionResult:
        if self._dispatcher is None:
            return self._safe_invoke(action_id, params)
        try:
            return self._dispatcher(lambda: self._safe_invoke(action_id, params))
        except (RuntimeError, ValueError, OSError, LookupError) as exc:
            logger.warning(
                "action %s dispatcher raised %s: %s",
                action_id,
                type(exc).__name__,
                exc,
            )
            return ActionResult(
                ok=False,
                error=f"dispatcher {type(exc).__name__}: {exc}",
            )

    def _record(
        self,
        action_id: str,
        params: Mapping[str, Any],
        descriptor: ActionDescriptor | None,
        result: ActionResult,
        dry_run: bool,
    ) -> None:
        """Hand a RecordedCall to the audit sink. Sink failures are logged
        but never propagated — auditing is observability, not gating."""
        call = RecordedCall(
            timestamp=datetime.now(UTC),
            action_id=action_id,
            params=dict(params),
            descriptor=descriptor,
            result=result,
            dry_run=dry_run,
        )
        try:
            self._audit_sink(call)
        except (
            OSError,
            TypeError,
            ValueError,
            AttributeError,
            RuntimeError,
            LookupError,
        ):
            # Audit sinks must never break dispatch. Anything outside this
            # narrow set (KeyboardInterrupt, SystemExit, MemoryError, ...)
            # is a real bug and should propagate.
            logger.exception("audit sink failed for action %s", action_id)


# ---------------------------------------------------------------------------
# Minimal JSON-Schema validator
# ---------------------------------------------------------------------------


def _validate_against_schema(params: object, schema: Mapping[str, Any]) -> str | None:
    """Return ``None`` on success or a human-readable error string.

    A full draft-7 validator is out of scope; we cover the subset that
    every adapter in this epic uses:

    * ``type: object`` with optional ``properties`` and ``required``
    * per-property primitive types: ``string``, ``integer``, ``number``,
      ``boolean``, ``object``, ``array``

    Adding a third-party JSON Schema library is deliberately deferred —
    when an adapter genuinely needs richer keywords we'll lift this into
    a shared helper and pin a library version once across the fleet.
    """
    if not isinstance(params, Mapping):
        return f"params must be a Mapping, got {type(params).__name__}"
    if schema.get("type") != "object":
        return None  # nothing we can validate; accept

    properties = schema.get("properties", {}) or {}
    required = schema.get("required", []) or []

    for key in required:
        if key not in params:
            return f"missing required property: {key!r}"

    for key, value in params.items():
        prop_schema = properties.get(key)
        if prop_schema is None:
            continue  # additional properties allowed
        prop_type = prop_schema.get("type")
        if prop_type is None:
            continue
        if not _type_matches(value, prop_type):
            return (
                f"property {key!r} expected type {prop_type!r}, "
                f"got {type(value).__name__}"
            )
    return None


_TYPE_MAP: Mapping[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (Mapping,),
    "array": (list, tuple),
    "null": (type(None),),
}


def _type_matches(value: Any, type_name: str) -> bool:
    """Return ``True`` if ``value`` satisfies the JSON Schema primitive
    ``type_name``. ``bool`` is rejected for numeric types because
    Python's ``bool`` is a subclass of ``int`` and conflating the two
    causes silent action-misrouting in our experience."""
    if type_name == "integer" and isinstance(value, bool):
        return False
    if type_name == "number" and isinstance(value, bool):
        return False
    expected = _TYPE_MAP.get(type_name)
    if expected is None:
        return True
    return isinstance(value, expected)
