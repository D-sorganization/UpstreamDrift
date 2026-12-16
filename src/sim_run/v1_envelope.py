"""Agent API v1 request validation and structured error envelope (Refs #15019).

Requests are admitted fail-closed (exact keys, version, slugs, bool-before-number
and finite-float hygiene); envelopes are frozen, mutually exclusive and stamped
with the SHA-256 of their canonical JSON body (``-0.0`` -> ``0.0``, no NaN).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final, NoReturn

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
_Json = Mapping[str, Any]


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


_RETRYABLE: Final = frozenset(
    map(ErrorCode, ("ENGINE_UNAVAILABLE", "EXECUTION_TIMEOUT", "EXECUTION_FAILED"))
)


class McpContractError(ValueError):
    """A v1 contract violation carrying a canonical code and dotted field path."""

    def __init__(self, code: ErrorCode, message: str, field_path: str = "") -> None:
        super().__init__(f"{code.value} at {field_path or '<root>'}: {message}")
        self.code, self.message, self.field_path = code, message, field_path


def _fail(code: ErrorCode, message: str, field_path: str = "") -> NoReturn:
    raise McpContractError(code, message, field_path)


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
    """Deterministic retry class: request/admission errors are never retryable."""
    return code in _RETRYABLE


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


def _canonicalize_json_tree(value: Any, path: str) -> Any:
    """Return a canonical read-only JSON tree; bool is checked before number."""
    if isinstance(value, (bool, np.bool_)):
        _fail(ErrorCode.NUMERIC_HYGIENE_VIOLATION, "boolean in numeric slot", path)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(float(value)):
            _fail(ErrorCode.NUMERIC_HYGIENE_VIOLATION, "non-finite number", path)
        return float(value) + 0.0  # -0.0 + 0.0 == +0.0
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            _fail(ErrorCode.INVALID_REQUEST, "object keys must be strings", path)
        return MappingProxyType(
            {k: _canonicalize_json_tree(v, _join(path, k)) for k, v in value.items()}
        )
    if isinstance(value, Sequence):
        return tuple(
            _canonicalize_json_tree(v, f"{path}[{i}]") for i, v in enumerate(value)
        )
    _fail(ErrorCode.INVALID_REQUEST, f"unsupported type {type(value).__name__}", path)


def _require_slug(raw: Mapping[str, Any], key: str, pattern: re.Pattern[str]) -> str:
    value = raw[key]
    if not isinstance(value, str) or not pattern.fullmatch(value):
        _fail(ErrorCode.INVALID_REQUEST, f"must match {pattern.pattern}", key)
    return value


def validate_v1_request(raw: Mapping[str, Any]) -> AgentApiV1Request:
    """Admit a v1 request (exact keys, slugs); postcondition: params canonical."""
    if not isinstance(raw, Mapping):
        _fail(ErrorCode.INVALID_REQUEST, "request must be an object")
    extra = sorted(str(key) for key in raw if key not in _REQUEST_KEYS)
    if extra:
        _fail(ErrorCode.INVALID_REQUEST, "unknown top-level field", ",".join(extra))
    missing = sorted(_REQUEST_KEYS.difference(raw))
    if missing:
        _fail(ErrorCode.INVALID_REQUEST, "missing field", ",".join(missing))
    if raw["api_version"] != AGENT_API_VERSION:
        _fail(ErrorCode.UNSUPPORTED_API_VERSION, "expected 'v1'", "api_version")
    request_id = _require_slug(raw, "request_id", _REQUEST_ID_RE)
    tool_name = _require_slug(raw, "tool_name", _TOOL_NAME_RE)
    if not isinstance(raw["params"], Mapping):
        _fail(ErrorCode.INVALID_REQUEST, "params must be an object", "params")
    params = _canonicalize_json_tree(raw["params"], "params")
    return AgentApiV1Request(AGENT_API_VERSION, request_id, tool_name, params)


def admit_tool(tool_name: str, known_tools: frozenset[str]) -> str:
    """Return ``tool_name`` if registered; otherwise fail closed (UNKNOWN_TOOL)."""
    if tool_name not in known_tools:
        _fail(ErrorCode.UNKNOWN_TOOL, f"tool {tool_name!r} not registered", "tool_name")
    return tool_name


def admit_engine(engine_type: str) -> str:
    """Return ``engine_type`` if in EngineType; never fall back to a default."""
    if engine_type not in _SUPPORTED_ENGINES:
        msg = f"engine {engine_type!r} not in EngineType"
        _fail(ErrorCode.UNSUPPORTED_ENGINE, msg, "params.engine_type")
    return engine_type


def _check_no_leak(value: Any, path: str) -> None:
    """Reject tracebacks, control characters and host paths in error metadata."""
    if isinstance(value, str) and _LEAK_RE.search(value):
        _fail(ErrorCode.INVALID_REQUEST, "error metadata must be sanitized", path)
    if isinstance(value, Mapping):
        for key, item in value.items():
            _check_no_leak(item, _join(path, str(key)))
    elif isinstance(value, tuple):
        for i, item in enumerate(value):
            _check_no_leak(item, f"{path}[{i}]")


def _canonical_dumps(body: Mapping[str, Any]) -> str:
    """RFC 8259 canonical form; read-only mappings serialize via ``default``."""
    return json.dumps(
        body, sort_keys=True, separators=(",", ":"), allow_nan=False, default=dict
    )


def _fields(obj: Any) -> dict[str, Any]:
    return {f.name: getattr(obj, f.name) for f in fields(obj)}


def _body(env: AgentApiV1Envelope) -> dict[str, Any]:
    """Hashed body: every envelope field except ``payload_sha256``."""
    body = _fields(env)
    body.pop("payload_sha256")
    body["error"] = None if env.error is None else _fields(env.error)
    return body


def _seal(
    request_id: str, tool_name: str, result: _Json | None, error: AgentApiV1Error | None
) -> AgentApiV1Envelope:
    """Build an envelope and stamp its digest (postcondition: ok XOR error)."""
    if (result is None) == (error is None):
        _fail(ErrorCode.INVALID_REQUEST, "exactly one of result/error is required")
    values = (AGENT_API_VERSION, request_id, tool_name, error is None, result, error)
    body = _canonical_dumps(_body(AgentApiV1Envelope(*values, "")))
    return AgentApiV1Envelope(*values, hashlib.sha256(body.encode()).hexdigest())


def build_v1_success_envelope(
    *, request_id: str, tool_name: str, result: Mapping[str, Any]
) -> AgentApiV1Envelope:
    """Build an ``ok=True`` envelope; ``result`` must be a finite JSON object."""
    if not isinstance(result, Mapping):
        _fail(ErrorCode.INVALID_REQUEST, "result must be an object", "result")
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
    return _canonical_dumps({**_body(env), "payload_sha256": env.payload_sha256})
