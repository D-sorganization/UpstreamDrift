"""Version 1 transport contract; runtime execution/policy belongs to 6522b."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from shared.python.sidekick.agent.chat_surface import ActionChipState, redact_secrets

WIRE_VERSION = 1
MAX_WIRE_CALLS = 64
MAX_WIRE_SESSIONS = 128


def _redact(value: Any) -> Any:
    """Mask credentials through the shared token-based helper (one policy)."""
    if isinstance(value, Mapping):
        return redact_secrets(value)
    if isinstance(value, tuple):
        return tuple(_redact(item) for item in value)
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


@dataclass
class TurnWire:
    """Owner-bound reconnect state; decisions are consumed once before callbacks."""

    session_id: str
    turn_id: str = ""
    active: bool = False
    calls: dict[str, dict[str, Any]] = field(default_factory=dict)
    decisions: dict[str, dict[str, Any]] = field(default_factory=dict)
    finished: set[str] = field(default_factory=set)
    streaming: bool = False
    delivering: set[str] = field(default_factory=set)

    def snapshot(self) -> dict[str, Any]:
        """Return an isolated, redacted replay projection."""
        return {
            "version": WIRE_VERSION,
            "turn_id": self.turn_id,
            "pending_calls": deepcopy(list(self.calls.values())),
        }

    def begin(self) -> None:
        """Start a turn only after every previous call has a result."""
        if self.active or self.calls:
            raise ValueError("Turn awaiting tool result or approval")
        self.turn_id = str(uuid4())
        self.active = True
        self.decisions.clear()
        self.finished.clear()

    def settle(self, call_id: str) -> dict[str, Any] | None:
        """End a call that can no longer get a result; return its error frame.

        Approvals still awaiting a decision, and decisions whose callback is
        in flight, are kept.
        """
        call = self.calls.get(call_id)
        if (
            call is None
            or call_id in self.delivering
            or (call["type"] == "approval" and call_id not in self.decisions)
        ):
            return None
        del self.calls[call_id]
        self.finished.add(call_id)
        return {
            **deepcopy(call),
            "type": "tool_result",
            "state": ActionChipState.ERROR.value,
            "result": {"error": "Call ended without a result"},
        }

    def end_stream(self) -> list[dict[str, Any]]:
        """Settle every orphaned call once the turn's stream is over."""
        self.streaming = False
        return [frame for key in list(self.calls) if (frame := self.settle(key))]

    def finish(self) -> bool:
        """Close the turn once; true only when the caller must send complete."""
        if not self.active or self.streaming or self.calls:
            return False
        self.active = False
        return True

    def identity(self, frame: dict[str, Any]) -> dict[str, Any]:
        """Reject stale or incompatible envelopes before accepting payloads."""
        identity = {
            "version": WIRE_VERSION,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
        }
        if (
            type(frame.get("version", WIRE_VERSION)) is not int
            or not self.turn_id
            or any(frame.get(key, value) != value for key, value in identity.items())
        ):
            raise ValueError("Stale turn or unsupported wire version")
        if not isinstance(frame.get("call_id"), str) or not frame["call_id"].strip():
            raise ValueError("call_id is required")
        return identity

    def ingest(self, frame: dict[str, Any]) -> dict[str, Any]:
        """Validate and redact a tool/approval frame before storing or sending."""
        if not isinstance(frame, Mapping) or not isinstance(frame.get("type"), str):
            raise ValueError("Frame type is required")
        result = {**_redact(frame), **self.identity(frame)}
        call_id, kind = result["call_id"], result["type"]
        if call_id in self.finished:
            raise ValueError("Completed call id cannot be reused")
        if kind == "tool_result":
            if "result" not in result:
                raise ValueError("Tool result payload is required")
            if call_id not in self.calls or (
                self.calls[call_id]["type"] == "approval"
                and call_id not in self.decisions
            ):
                raise ValueError("Result without an authorized call")
            state = ActionChipState(result["state"])
            if state not in (ActionChipState.COMPLETED, ActionChipState.ERROR):
                raise ValueError("Result must be terminal")
            del self.calls[call_id]
            self.finished.add(call_id)
            return result
        expected = (
            ActionChipState.LOCKED if kind == "approval" else ActionChipState.RUNNING
        )
        if (
            kind not in ("approval", "tool_call")
            or result.get("state") != expected.value
        ):
            raise ValueError("Invalid tool frame state")
        if not isinstance(result.get("tool"), str) or not isinstance(
            result.get("arguments"), dict
        ):
            raise ValueError("Tool and arguments are required")
        if (
            call_id in self.decisions
            or len(self.calls) + len(self.finished) >= MAX_WIRE_CALLS
        ):
            raise ValueError("Reused approval or wire storage limit")
        previous = self.calls.get(call_id)
        if previous and previous["type"] == "approval" and kind != "approval":
            raise ValueError("Pending approval cannot be downgraded")
        if previous and any(
            previous[key] != result[key] for key in ("tool", "arguments")
        ):
            raise ValueError("Call identity changed")
        self.calls[call_id] = result
        return deepcopy(result)

    def decide(self, message: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        """Consume a decision once; duplicates return the same acknowledgement."""
        identity = self.identity(message)
        if (
            any(key not in message for key in identity)
            or type(message.get("approved")) is not bool
        ):
            raise ValueError(
                "Approval requires version/session/turn and a boolean decision"
            )
        call_id = message["call_id"]
        approved = message["approved"]
        if call_id in self.decisions:
            acknowledgement = self.decisions[call_id]
            if acknowledgement["approved"] != approved:
                raise ValueError("Conflicting approval decision")
            return False, deepcopy(acknowledgement)
        if call_id not in self.calls or self.calls[call_id]["type"] != "approval":
            raise ValueError("Unknown approval")
        self.calls[call_id]["state"] = (
            ActionChipState.READY.value if approved else ActionChipState.ERROR.value
        )
        self.calls[call_id]["approved"] = approved
        acknowledgement = {**deepcopy(self.calls[call_id]), "approved": approved}
        self.decisions[call_id] = acknowledgement
        return True, deepcopy(acknowledgement)


class WireStore:
    """Host-owned in-memory store, shared across authenticated reconnects.

    Hosts must authenticate on every connection and retain this store for the
    session lifetime. Restart persistence and runtime execution are out of scope.
    """

    def __init__(self) -> None:
        self.sessions: dict[str, tuple[str, TurnWire]] = {}

    def bind(self, session_id: str, principal: object) -> TurnWire:
        """Refuse cross-owner replay and fail closed when storage is full."""
        if not isinstance(principal, str) or not principal.strip():
            raise ValueError("Approval wire requires an authenticated principal")
        if session_id not in self.sessions:
            if len(self.sessions) >= MAX_WIRE_SESSIONS:
                raise ValueError("Wire session storage full")
            self.sessions[session_id] = (principal, TurnWire(session_id))
        owner, turn = self.sessions[session_id]
        if owner != principal:
            raise ValueError("Session unavailable")
        return turn
