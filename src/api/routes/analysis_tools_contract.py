"""Headless tool contract for the Analysis Tools tile (Epic #17252).

Defines no top-level ``router`` so ``route_registry.py`` skips this module.
"""

from __future__ import annotations

from src.api.routes.analysis_tools import ContractionEstimateRequest
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "analysis_tools_api"
TITLE = "Analysis Tools"

_GROUPS: tuple[tuple[str, str], ...] = (("contraction", "Contraction Estimate"),)
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("decay_rate", "number", "contraction", "1/s", "Target decay rate (> 0)."),
    ("dimension", "number", "contraction", None, "State space dimension (> 0)."),
    ("horizon", "number", "contraction", "s", "Integration horizon (> 0)."),
    ("n_steps", "number", "contraction", None, "Integration steps (>= 2)."),
    ("n_trials", "number", "contraction", None, "Perturbation trials (> 0)."),
    (
        "perturbation_scale",
        "number",
        "contraction",
        None,
        "Initial perturbation magnitude (> 0).",
    ),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    (
        "contraction_estimate",
        "application/json",
        "download",
        "Contraction-Rate Estimate",
    ),
)


def analysis_tools_contract() -> ToolContract:
    """Return the version-1 contract of the ``analysis_tools_api`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=build_strict_input_schema(ContractionEstimateRequest),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
