"""Agent API v1 request validation and structured error envelope (Refs #15019).

Every ``ud-sim-mcp`` v1 exchange goes through this module:

- :func:`validate_v1_request` admits a request envelope (exact keys, version,
  slugs, numeric hygiene) or raises :class:`McpContractError`.
- :func:`admit_tool` / :func:`admit_engine` fail closed on unknown tools and
  engines instead of falling back to a stub or default engine.
- :func:`build_v1_success_envelope` / :func:`build_v1_error_envelope` produce
  frozen, mutually exclusive envelopes whose ``payload_sha256`` is the SHA-256
  of the canonical JSON body (``sort_keys``, compact separators,
  ``allow_nan=False``, ``-0.0`` normalized to ``0.0``).

Booleans are rejected in numeric slots *before* any coercion and every float
must be finite. Error metadata may not carry tracebacks, control characters or
local host paths.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from src.shared.python.engine_core.engine_registry import EngineType

AGENT_API_VERSION: Final[str] = "v1"

_REQUEST_KEYS: Final = frozenset({"api_version", "request_id", "tool_name", "params"})
_REQUEST_ID_RE: Final = re.compile(r"^[a-zA-Z0-9._:-]{1,128}$")
_TOOL_NAME_RE: Final = re.compile(r"^[a-z0-9_.-]{1,128}$")
_LEAK_RE: Final = re.compile(
    r"Traceback \(most recent call last\)|[\x00-\x08\x0b-\x1f\x7f]"
    r"|/Users/|/home/|[A-Za-z]:\\",
)
_SUPPORTED_ENGINES: Final = frozenset(member.value for member in EngineType)


class ErrorCode(StrEnum):
    """Canonical Agent API v1 error codes."""

    UNSUPPORTED_API_VERSION = "UNSUPPORTED_API_VERSION"
    INVALID_REQUEST = "INVALID_REQUEST"
    NUMERIC_HYGIENE_VIOLATION = "NUMERIC_HYGIENE_VIOLATION"
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    UNSUPPORTED_ENGINE = "UNSUPPORTED_ENGINE"
    ENGINE_UNAVAILABLE = "ENGINE_UNAVAILABLE"
    EXECUTION_TIMEOUT = "EXECUTION_TIMEOUT"
    EXECUTION_FAILED = "EXECUTION_FAILED"


_NON_RETRYABLE: Final = frozenset(
    {
        ErrorCode.UNSUPPORTED_API_VERSION,
        ErrorCode.INVALID_REQUEST,
        ErrorCode.NUMERIC_HYGIENE_VIOLATION,
        ErrorCode.UNKNOWN_TOOL,
        ErrorCode.UNSUPPORTED_ENGINE,
    }
)


class McpContractError(ValueError):
    """A v1 contract violation carrying a canonical code and dotted field path."""

    def __init__(self, code: ErrorCode, message: str, field_path: str = "") -> None:
        super().__init__(f"{code.value} at {field_path or '<root>'}: {message}")
        self.code = code
        self.message = message
        self.field_path = field_path


@dataclass(frozen=True, slots=True)
class AgentApiV1Request:
    """An admitted v1 request; ``params`` is canonical and read-only."""

    api_version: str
    request_id: str
    tool_name: str
    params: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class AgentApiV1Error:
    """Structured error payload; ``retryable`` follows :func:`is_retryable`."""

    code: ErrorCode
    message: str
    field_path: str
    retryable: bool
    details: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class AgentApiV1Envelope:
    """Response envelope: exactly one of ``result`` / ``error`` is set."""

    api_version: str
    request_id: str
    tool_name: str
    ok: bool
    result: Mapping[str, Any] | None
    error: AgentApiV1Error | None
    payload_sha256: str


def is_retryable(code: ErrorCode) -> bool:
    """Return the deterministic retry classification for ``code``."""
    return code not in _NON_RETRYABLE


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _canonicalize_json_tree(value: Any, path: str) -> Any:
    """Return a canonical, read-only JSON tree or raise on hygiene violations.

    Bool is checked before number so ``True`` never coerces to ``1``.
    """
    if isinstance(value, (bool, np.bool_)):
        raise McpContractError(
            ErrorCode.NUMERIC_HYGIENE_VIOLATION, "boolean in numeric slot", path
        )
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            raise McpContractError(
                ErrorCode.NUMERIC_HYGIENE_VIOLATION, "non-finite number", path
            )
        return number + 0.0  # -0.0 + 0.0 == +0.0
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise McpContractError(
                    ErrorCode.INVALID_REQUEST, "object keys must be strings", path
                )
            out[key] = _canonicalize_json_tree(item, _join(path, key))
        return MappingProxyType(out)
    if isinstance(value, Sequence):
        return tuple(
            _canonicalize_json_tree(item, f"{path}[{i}]")
            for i, item in enumerate(value)
        )
    raise McpContractError(
        ErrorCode.INVALID_REQUEST, f"unsupported type {type(value).__name__}", path
    )


def _require_slug(raw: Mapping[str, Any], key: str, pattern: re.Pattern[str]) -> str:
    value = raw[key]
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise McpContractError(
            ErrorCode.INVALID_REQUEST, f"must match {pattern.pattern}", key
        )
    return value


def validate_v1_request(raw: Mapping[str, Any]) -> AgentApiV1Request:
    """Admit a raw v1 request envelope.

    Preconditions: ``raw`` is a mapping with exactly the four v1 keys,
    ``api_version == "v1"``, slug-valid ids and a mapping ``params``.
    Postcondition: returned ``params`` is canonical (finite, no bools, no -0.0).
    """
    if not isinstance(raw, Mapping):
        raise McpContractError(ErrorCode.INVALID_REQUEST, "request must be an object")
    extra = sorted(str(key) for key in raw if key not in _REQUEST_KEYS)
    if extra:
        raise McpContractError(
            ErrorCode.INVALID_REQUEST, "unknown top-level field", ",".join(extra)
        )
    missing = sorted(_REQUEST_KEYS.difference(raw))
    if missing:
        raise McpContractError(
            ErrorCode.INVALID_REQUEST, "missing field", ",".join(missing)
        )
    if raw["api_version"] != AGENT_API_VERSION:
        raise McpContractError(
            ErrorCode.UNSUPPORTED_API_VERSION,
            f"expected {AGENT_API_VERSION!r}",
            "api_version",
        )
    request_id = _require_slug(raw, "request_id", _REQUEST_ID_RE)
    tool_name = _require_slug(raw, "tool_name", _TOOL_NAME_RE)
    if not isinstance(raw["params"], Mapping):
        raise McpContractError(
            ErrorCode.INVALID_REQUEST, "params must be an object", "params"
        )
    params = _canonicalize_json_tree(raw["params"], "params")
    return AgentApiV1Request(AGENT_API_VERSION, request_id, tool_name, params)


def admit_tool(tool_name: str, known_tools: frozenset[str]) -> str:
    """Return ``tool_name`` if registered; otherwise fail closed (UNKNOWN_TOOL)."""
    if tool_name not in known_tools:
        raise McpContractError(
            ErrorCode.UNKNOWN_TOOL, f"tool {tool_name!r} is not registered", "tool_name"
        )
    return tool_name


def admit_engine(engine_type: str) -> str:
    """Return ``engine_type`` if in EngineType; never fall back to a default."""
    if engine_type not in _SUPPORTED_ENGINES:
        raise McpContractError(
            ErrorCode.UNSUPPORTED_ENGINE,
            f"engine {engine_type!r} is not registered in EngineType",
            "params.engine_type",
        )
    return engine_type


def _check_no_leak(value: Any, path: str) -> None:
    """Reject tracebacks, control characters and host paths in error metadata."""
    if isinstance(value, str) and _LEAK_RE.search(value):
        raise McpContractError(
            ErrorCode.INVALID_REQUEST, "error metadata must be sanitized", path
        )
    if isinstance(value, Mapping):
        for key, item in value.items():
            _check_no_leak(item, _join(path, str(key)))
    elif isinstance(value, tuple):
        for i, item in enumerate(value):
            _check_no_leak(item, f"{path}[{i}]")


def _to_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _to_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_to_json(item) for item in value]
    return value


def _canonical_dumps(body: Mapping[str, Any]) -> str:
    return json.dumps(
        _to_json(body), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _body(env: AgentApiV1Envelope) -> dict[str, Any]:
    error = env.error
    return {
        "api_version": env.api_version,
        "request_id": env.request_id,
        "tool_name": env.tool_name,
        "ok": env.ok,
        "result": env.result,
        "error": None
        if error is None
        else {
            "code": error.code.value,
            "message": error.message,
            "field_path": error.field_path,
            "retryable": error.retryable,
            "details": error.details,
        },
    }


def _seal(
    request_id: str,
    tool_name: str,
    result: Mapping[str, Any] | None,
    error: AgentApiV1Error | None,
) -> AgentApiV1Envelope:
    """Build an envelope and stamp its digest (enforces mutual exclusion)."""
    if (result is None) == (error is None):
        raise McpContractError(
            ErrorCode.INVALID_REQUEST, "exactly one of result/error is required"
        )
    draft = AgentApiV1Envelope(
        AGENT_API_VERSION, request_id, tool_name, error is None, result, error, ""
    )
    digest = hashlib.sha256(_canonical_dumps(_body(draft)).encode("utf-8"))
    return AgentApiV1Envelope(
        AGENT_API_VERSION,
        request_id,
        tool_name,
        draft.ok,
        result,
        error,
        digest.hexdigest(),
    )


def build_v1_success_envelope(
    *, request_id: str, tool_name: str, result: Mapping[str, Any]
) -> AgentApiV1Envelope:
    """Build an ``ok=True`` envelope; ``result`` must be a finite JSON object."""
    if not isinstance(result, Mapping):
        raise McpContractError(
            ErrorCode.INVALID_REQUEST, "result must be an object", "result"
        )
    canonical = _canonicalize_json_tree(result, "result")
    return _seal(request_id, tool_name, canonical, None)


def build_v1_error_envelope(
    *,
    request_id: str,
    code: ErrorCode,
    message: str,
    field_path: str = "",
    details: Mapping[str, Any] | None = None,
    tool_name: str = "",
) -> AgentApiV1Envelope:
    """Build an ``ok=False`` envelope with sanitized, canonical metadata."""
    if not isinstance(code, ErrorCode):
        raise TypeError(f"code must be ErrorCode, got {type(code).__name__}")
    _check_no_leak(message, "error.message")
    canonical_details = _canonicalize_json_tree(details or {}, "error.details")
    _check_no_leak(canonical_details, "error.details")
    error = AgentApiV1Error(
        code, message, field_path, is_retryable(code), canonical_details
    )
    return _seal(request_id, tool_name, None, error)


def serialize_v1_envelope_json(env: AgentApiV1Envelope) -> str:
    """Serialize ``env`` to canonical JSON including its ``payload_sha256``."""
    body = _body(env)
    body["payload_sha256"] = env.payload_sha256
    return _canonical_dumps(body)
