"""Ball-flight spin-view MCP tool for ``SimulationMcpServer`` (#18320, #18328).

Thin adapter over :func:`src.shared.python.physics.ball_flight_spin_view.spin_view`,
the same headless core used by the REST route, the ``ud-sim`` CLI, the PyQt
Shot Tracer and the React ball-flight screen. Every handler is a pure
computation, so Private Mode's ``check_execution_allowed`` never applies; only
``check_auth`` does, as for the read-only tools.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.shared.python.physics.ball_flight_spin_view import (
    SPIN_SLOWDOWN_FACTOR,
    STATIC_IMPACT_POS,
    spin_view,
)

from .mcp_tool_args import mcp_text_envelope, optional_number, require_number

AuthCheck = Callable[[Any], None]
ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]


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
            require_number(arguments, "spin_rate_rpm", minimum=0.0, maximum=15000.0),
            require_number(
                arguments, "spin_axis_tilt_deg", minimum=-90.0, maximum=90.0
            ),
            optional_number(arguments, "drawn_lateral_deviation_m", -1e6, 1e6),
            spin_angle_rad=require_number(arguments, "spin_angle_rad", 0.0),
            cycle_pos=require_number(arguments, "cycle_pos", STATIC_IMPACT_POS),
            slowdown_factor=require_number(
                arguments, "slowdown_factor", SPIN_SLOWDOWN_FACTOR, minimum=1e-9
            ),
        )
        return mcp_text_envelope(payload)

    return {"ball_flight_spin_view": handle_spin_view}
