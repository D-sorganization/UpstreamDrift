"""The ``render_momentum`` MCP tool (#18496, #18508)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from src.tools.momentum_visuals.controls import MomentumControls, run
from src.tools.momentum_visuals.tool_contract import momentum_visuals_contract

TOOL_NAME = "render_momentum"


def momentum_tool_specs() -> list[dict[str, Any]]:
    """Return the tool spec; its inputs are the tool contract's."""
    schema = dict(momentum_visuals_contract().input_schema)
    properties = schema["properties"]
    assert isinstance(properties, dict)
    schema["properties"] = {**properties, "auth_token": {"type": "string"}}
    return [
        {
            "name": TOOL_NAME,
            "description": "Render momentum views for one swing or a two-swing "
            "comparison from local files (synthetic data when none are given)",
            "inputSchema": schema,
        }
    ]


def momentum_tool_handlers(
    check_auth: Callable[[str | None], None],
    check_execution_allowed: Callable[[], None],
) -> dict[str, Any]:
    """Return the handler; rendering is refused like any other submission."""

    def render_momentum(arguments: dict[str, Any]) -> dict[str, Any]:
        check_auth(arguments.get("auth_token"))
        check_execution_allowed()
        values = {k: v for k, v in arguments.items() if k != "auth_token"}
        try:
            result = run(MomentumControls.model_validate(values))
        except RuntimeError as exc:
            return {"isError": True, "content": [{"type": "text", "text": str(exc)}]}
        return {"content": [{"type": "text", "text": json.dumps(result)}]}

    return {TOOL_NAME: render_momentum}
