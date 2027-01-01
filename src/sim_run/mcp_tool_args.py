"""Shared argument validation and result envelope for stdio MCP tool modules.

Both the putting-core tools (:mod:`.putting_core_tools`) and the ball-flight
spin-view tool (:mod:`.ball_flight_tools`) validate numeric MCP arguments the
same way and wrap payloads in the same content envelope. This module is the
single home for that logic so the two tool families stay in lockstep (DRY).
"""

from __future__ import annotations

import json
import math
from typing import Any


def mcp_text_envelope(payload: dict[str, Any]) -> dict[str, Any]:
    """Return the MCP tool-result content envelope shared by every handler."""
    return {"content": [{"type": "text", "text": json.dumps(payload)}]}


def require_number(
    arguments: dict[str, Any],
    key: str,
    default: float | None = None,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    """Validate one numeric MCP argument; raises ValueError if invalid."""
    raw = arguments.get(key, default)
    if raw is None:
        raise ValueError(f"Parameter '{key}' is required")
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        raise ValueError(f"Parameter '{key}' must be a number")
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Parameter '{key}' must be finite")
    if minimum is not None and value < minimum:
        raise ValueError(f"Parameter '{key}' must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ValueError(f"Parameter '{key}' must be <= {maximum}")
    return value


def optional_number(
    arguments: dict[str, Any],
    key: str,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    """Validate a numeric MCP argument that may be omitted or null."""
    if arguments.get(key) is None:
        return None
    return require_number(arguments, key, minimum=minimum, maximum=maximum)
