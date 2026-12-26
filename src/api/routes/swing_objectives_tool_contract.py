"""Headless tool contract for the Swing Objective Lab tile (Epic #17252).

Defines no top-level ``router`` so ``route_registry.py`` skips this module.
"""

from __future__ import annotations

from src.api.routes.swing_objectives import SwingObjectiveCompareRequest
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "swing_objective_lab"
TITLE = "Swing Objective Lab"

_GROUPS: tuple[tuple[str, str], ...] = (
    ("golfer", "Golfer & Club"),
    ("optimization", "Optimization"),
)
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("preset_name", "text", "golfer", None, "Optional preset key or name."),
    ("arm_mass_kg", "number", "golfer", "kg", "Lumped arm mass (> 0)."),
    ("shaft_mass_kg", "number", "golfer", "kg", "Optional equivalent shaft mass."),
    (
        "clubhead_mass_kg",
        "number",
        "golfer",
        "kg",
        "Optional equivalent clubhead mass.",
    ),
    ("arm_length_m", "number", "golfer", "m", "Arm length hub-to-hands (> 0)."),
    ("club_length_m", "number", "golfer", "m", "Club length hands-to-head (> 0)."),
    ("top_arm_angle_rad", "number", "golfer", "rad", "Arm angle at top of backswing."),
    (
        "top_wrist_cock_rad",
        "number",
        "golfer",
        "rad",
        "Wrist cock angle at top of backswing.",
    ),
    ("duration_s", "number", "optimization", "s", "Downswing duration in (0.05, 1.5]."),
    ("hub_torque_nm", "number", "optimization", "N*m", "Max hub torque in (1, 2000]."),
    (
        "wrist_torque_nm",
        "number",
        "optimization",
        "N*m",
        "Max wrist torque in (0.1, 500].",
    ),
    ("node_count", "number", "optimization", None, "Collocation nodes in [5, 101]."),
    (
        "objective_keys",
        "select",
        "optimization",
        None,
        "Optional subset of objective keys to compare (minimum 2).",
    ),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("comparison", "application/json", "download", "Swing Objective Comparison"),
)


def swing_objective_lab_contract() -> ToolContract:
    """Return the version-1 contract of the ``swing_objective_lab`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=build_strict_input_schema(SwingObjectiveCompareRequest),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
