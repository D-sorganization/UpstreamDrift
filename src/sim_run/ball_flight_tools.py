"""Ball-flight spin-view MCP tool for ``SimulationMcpServer`` (#18320, #18328).

Thin adapter over :func:`src.shared.python.physics.ball_flight_spin_view.spin_view`,
the same headless core used by the REST route, the ``ud-sim`` CLI, the PyQt
Shot Tracer and the React ball-flight screen. Every handler is a pure
computation, so Private Mode's ``check_execution_allowed`` never applies; only
``check_auth`` does, as for the read-only tools.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from typing import Any

from src.shared.python.physics.ball_flight_spin_view import (
    SPIN_SLOWDOWN_FACTOR,
    STATIC_IMPACT_POS,
    spin_view,
)

AuthCheck = Callable[[Any], None]
ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]


def _envelope(payload: dict[str, Any]) -> dict[str, Any]:
    """The MCP tool-result content envelope shared by every handler."""
    return {"content": [{"type": "text", "text": json.dumps(payload)}]}


def _number(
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


def _optional_number(
    arguments: dict[str, Any], key: str, minimum: float, maximum: float
) -> float | None:
    if arguments.get(key) is None:
        return None
    return _number(arguments, key, minimum=minimum, maximum=maximum)


def ball_flight_tool_specs() -> list[dict[str, Any]]:
    """Input schema for the ball-flight spin-view tool (merged into tools/list)."""
    return [
        {
            "name": "ball_flight_spin_view",
            "description": (
                "Headless ball-flight spin-axis readout, projected ball frame "
                "and illustrative impact frame (shared core; #18320)."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "auth_token": {"type": "string"},
                    "spin_rate_rpm": {"type": "number"},
                    "spin_axis_tilt_deg": {"type": "number"},
                    "drawn_lateral_deviation_m": {"type": "number"},
                    "spin_angle_rad": {"type": "number"},
                    "cycle_pos": {"type": "number"},
                    "slowdown_factor": {"type": "number"},
                },
                "required": ["spin_rate_rpm", "spin_axis_tilt_deg"],
            },
        }
    ]


def ball_flight_tool_handlers(check_auth: AuthCheck) -> dict[str, ToolHandler]:
    """Return the ball-flight MCP tool handlers keyed by tool name."""

    def handle_spin_view(arguments: dict[str, Any]) -> dict[str, Any]:
        check_auth(arguments.get("auth_token"))
        payload = spin_view(
            _number(arguments, "spin_rate_rpm", minimum=0.0, maximum=15000.0),
            _number(arguments, "spin_axis_tilt_deg", minimum=-90.0, maximum=90.0),
            _optional_number(arguments, "drawn_lateral_deviation_m", -1e6, 1e6),
            spin_angle_rad=_number(arguments, "spin_angle_rad", 0.0),
            cycle_pos=_number(arguments, "cycle_pos", STATIC_IMPACT_POS),
            slowdown_factor=_number(
                arguments, "slowdown_factor", SPIN_SLOWDOWN_FACTOR, minimum=1e-9
            ),
        )
        return _envelope(payload)

    return {"ball_flight_spin_view": handle_spin_view}
