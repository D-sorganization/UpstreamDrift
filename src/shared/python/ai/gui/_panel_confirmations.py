"""User-side confirmation ledger for provider-requested actions (#17529).

``PanelStreamWorker`` executes the tool calls a provider streams back, but a
confirmation-gated Sidekick action must never run on the model's word alone:
``AIAssistantPanel._execute_provider_tool_call`` strips any ``_confirmed`` flag
the provider sends, so a gated call currently dies as a plain error string and
the user never gets to decide.

This module owns that decision as a small, headless-testable ledger. When the
panel screens a gated call it registers the canonical
:class:`ActionChipModel` (``LOCKED``) and emits a token, which the chat surface
renders as a confirmation chip. ``confirm`` re-dispatches the action with the
confirmation flag supplied from the user side through ``ActionChipModel.with_confirmation``.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from src.shared.python.ai.types import ToolResult
from src.shared.python.logging_pkg.logging_config import get_logger
from src.shared.python.sidekick.agent.action_service import (
    _validate_against_schema,  # noqa: SLF001 - the service's one schema helper
)
from src.shared.python.sidekick.agent.chat_surface import (
    ActionChipModel,
    ActionChipState,
    build_chip,
)
from src.shared.python.sidekick.agent.planner import PlannedStep

if TYPE_CHECKING:
    from src.shared.python.sidekick.agent.action_contracts import ActionResult

logger = get_logger(__name__)

# The descriptor flag that makes an action require a user decision. Mirrors
# ``host_adapter``'s mapping of ``requires_confirmation`` onto ``destructive``.
_DESTRUCTIVE = "destructive"

# Upper bound on parked chips: a provider repeatedly requesting gated
# actions must not grow the ledger (and its tokens) without limit.
MAX_PENDING_CONFIRMATIONS = 32

_CONFIRMED_KEY = "_confirmed"

__all__ = ["MAX_PENDING_CONFIRMATIONS", "ActionConfirmationLedger"]


class ActionConfirmationLedger:
    """Pending confirmation-gated actions, keyed by an opaque token.

    The ledger never runs anything itself: it is constructed with the panel's
    dispatch callable and hands it the action the user approved, so the
    service's own policy verdict and audit record stay in charge.
    """

    def __init__(self, dispatch: Callable[[str, dict[str, Any]], ActionResult]) -> None:
        if dispatch is None or not callable(dispatch):
            raise TypeError("dispatch must be callable")
        self._dispatch = dispatch
        self._pending: dict[str, ActionChipModel] = {}

    # --- inspection ----------------------------------------------------
    def pending_tokens(self) -> tuple[str, ...]:
        """Return the tokens currently awaiting a user decision."""
        return tuple(self._pending)

    def clear(self) -> None:
        """Forget every pending chip, e.g. when the service is detached."""
        self._pending.clear()

    # --- provider path -------------------------------------------------
    def is_unconfirmed_refusal(
        self,
        action_id: str,
        params: Mapping[str, Any],
        service: Any,
        result: Any,
    ) -> bool:
        """Return True when ``result`` refused the call solely because the
        user has not confirmed it yet.

        The canonical structured signal lives in Tools
        (``result.metadata["requires_confirmation"]``); mirrored child
        copies in this repo must not be edited to add it, so until a pin
        carries it this UD-side classifier reconstructs the same verdict
        from the service's own pieces: the descriptor must be destructive,
        the params must pass the service's schema helper, and the service's
        policy (when it carries one) must deny the unconfirmed call while
        allowing the confirmed one. Without a policy the refusal came from
        a handler, and only the pinned handlers' exact confirmation
        refusals qualify -- every other handler error stays a real error.
        """
        if getattr(result, "ok", True):
            return False
        metadata = getattr(result, "metadata", None) or {}
        if metadata.get("requires_confirmation") is True:
            return True
        descriptor = self._descriptor(action_id, service)
        if (
            descriptor is None
            or getattr(descriptor, "side_effects", None) != _DESTRUCTIVE
        ):
            return False
        if _validate_against_schema(dict(params), descriptor.params_schema) is not None:
            return False
        policy = getattr(service, "_policy", None)
        decide = getattr(policy, "decide", None)
        if callable(decide):
            confirmed = decide(descriptor, {**params, _CONFIRMED_KEY: True})
            unconfirmed = decide(descriptor, dict(params))
            return bool(getattr(confirmed, "allowed", False)) and not bool(
                getattr(unconfirmed, "allowed", True)
            )
        error = getattr(result, "error", None) or ""
        return error.startswith(f"{action_id!r} requires confirmation") or error == (
            "canonical.run requires _confirmed=True after user approval"
        )

    def gate(
        self,
        action_id: str,
        params: Mapping[str, Any],
        service: Any,
    ) -> tuple[str, ActionChipModel] | None:
        """Register a gated action and return its ``(token, chip)``.

        Returns ``None`` when the action is not confirmation-gated, which is
        the signal for the caller to dispatch it straight away.
        """
        descriptor = self._descriptor(action_id, service)
        if (
            descriptor is None
            or getattr(descriptor, "side_effects", None) != _DESTRUCTIVE
        ):
            return None
        chip = build_chip(
            step=PlannedStep(action_id=action_id, params=dict(params)),
            service=service,
        )
        if chip.state is not ActionChipState.LOCKED:
            return None
        if len(self._pending) >= MAX_PENDING_CONFIRMATIONS:
            logger.warning(
                "action %s not parked: %s confirmations already pending",
                action_id,
                MAX_PENDING_CONFIRMATIONS,
            )
            return None
        token = uuid.uuid4().hex
        self._pending[token] = chip
        logger.info("action %s parked for user confirmation", action_id)
        return token, chip

    def refusal(self, tool_call_id: str, action_id: str) -> ToolResult:
        """Tell the provider the action is parked, honestly and retryably."""
        return ToolResult(
            tool_call_id=tool_call_id,
            success=False,
            error=(
                f"{action_id} is awaiting user confirmation; "
                "it has not run and must not be assumed to have run."
            ),
        )

    # --- user path -----------------------------------------------------
    def confirm(self, token: str) -> ActionResult:
        """Run the pending action with the user's confirmation flag.

        The entry is consumed before dispatch, so a failing action cannot be
        replayed by confirming the same token twice.

        Raises:
            ValueError: If ``token`` is not a non-empty string.
            KeyError: If no action is pending under ``token``.
        """
        chip = self._take(token)
        confirmed = chip.with_confirmation()
        return self._dispatch(confirmed.action_id, dict(confirmed.params))

    def decline(self, token: str) -> None:
        """Drop a pending chip without running anything.

        Raises:
            ValueError: If ``token`` is not a non-empty string.
            KeyError: If no action is pending under ``token``.
        """
        self._take(token)

    # --- internals -----------------------------------------------------
    @staticmethod
    def _descriptor(action_id: str, service: Any) -> Any:
        return next(
            (
                descriptor
                for descriptor in service.list_actions()
                if getattr(descriptor, "action_id", None) == action_id
            ),
            None,
        )

    def _take(self, token: str) -> ActionChipModel:
        if isinstance(token, bool) or not isinstance(token, str) or not token:
            raise ValueError("token must be a non-empty string")
        try:
            return self._pending.pop(token)
        except KeyError:
            raise KeyError(f"no pending action confirmation for {token!r}") from None
