"""Headless tool contract for the Shot Pattern Analysis tile (Epic #17252).

Describes ``AnalysisConfig`` as JSON Schema with UI hints and result viewers
without importing PyQt6 so the contract can be served over HTTP and rendered
by the schema-driven React/Tauri client.
"""

from __future__ import annotations

from typing import Any

from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)
from src.tools.shot_pattern_analysis.core import AnalysisConfig

TOOL_ID = "shot_pattern_analysis"
TITLE = "Shot Pattern Analysis"
_DELIVERY_MODES = ("fixed_loft", "shaft_rotation")

_GROUPS: tuple[tuple[str, str], ...] = (
    ("setup", "Setup"),
    ("club", "Club Delivery"),
    ("simulation", "Simulation"),
)
# (input, control, group, unit, help), in page order.
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("club_id", "text", "setup", None, "Club identifier or preset label."),
    ("n_shots", "number", "setup", None, "Monte Carlo shots per pattern (>= 2)."),
    ("seed", "number", "setup", None, "Non-negative deterministic RNG seed."),
    (
        "target_radius_m",
        "number",
        "setup",
        "m",
        "Target circle radius for strokes-gained.",
    ),
    ("club_speed_mps", "number", "club", "m/s", "Clubhead speed at impact."),
    ("loft_deg", "number", "club", "deg", "Static club loft in (0, 45) degrees."),
    (
        "attack_angle_deg",
        "number",
        "club",
        "deg",
        "Angle of attack (|angle| < 30 deg).",
    ),
    ("clubhead_mass_kg", "number", "club", "kg", "Effective clubhead mass (> 0)."),
    ("delivery_mode", "select", "club", None, "Loft-delivery coupling model."),
    ("lie_deg", "number", "club", "deg", "Dynamic lie angle."),
    ("shaft_lean_deg", "number", "club", "deg", "Forward shaft lean at impact."),
    ("face_sd_deg", "number", "simulation", "deg", "Face-angle standard deviation."),
    ("curve_scale", "number", "simulation", None, "Lateral curvature scale factor."),
    ("dt_s", "number", "simulation", "s", "Flight integrator step size."),
    ("max_time_s", "number", "simulation", "s", "Maximum simulated flight duration."),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("dispersion", "application/json", "dispersion_chart", "Shot Dispersion Chart"),
    ("summary", "application/json", "download", "Comparison Summary JSON"),
)


def _with_analysis_bounds(schema: dict[str, Any]) -> dict[str, Any]:
    """Include the bounds that TypeAdapter cannot infer from AnalysisConfig.__post_init__."""
    fields = schema["properties"]
    fields["n_shots"]["minimum"] = 2
    fields["seed"]["minimum"] = 0
    fields["loft_deg"].update(exclusiveMinimum=0, exclusiveMaximum=45)
    fields["attack_angle_deg"].update(exclusiveMinimum=-30, exclusiveMaximum=30)
    fields["clubhead_mass_kg"]["exclusiveMinimum"] = 0
    return schema


def shot_pattern_contract() -> ToolContract:
    """Return the version-1 contract of the ``shot_pattern_analysis`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=_with_analysis_bounds(
            build_strict_input_schema(
                AnalysisConfig,
                defaults=AnalysisConfig(),
                enums={"delivery_mode": _DELIVERY_MODES},
            ),
        ),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )
