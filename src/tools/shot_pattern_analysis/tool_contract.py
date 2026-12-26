"""Headless tool contract for the Shot Pattern Analysis tile (Epic #17252).

Describes ``AnalysisConfig`` as JSON Schema with UI hints and result viewers
without importing PyQt6 so the contract can be served over HTTP and rendered
by the schema-driven React/Tauri client.
"""

from __future__ import annotations

from typing import Any

from pydantic import TypeAdapter

from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints
from src.tools.shot_pattern_analysis.core import AnalysisConfig

TOOL_ID = "shot_pattern_analysis"
TITLE = "Shot Pattern Analysis"
_DELIVERY_MODES = ("fixed_loft", "shaft_rotation")

_GROUPS = (
    ("setup", "Setup"),
    ("club", "Club Delivery"),
    ("simulation", "Simulation"),
)
# (input, control, group, unit, help), in page order.
_FIELDS: tuple[tuple[str, str, str, str | None, str], ...] = (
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
_RESULTS = (
    ResultHint(
        kind="dispersion",
        media_type="application/json",
        viewer="dispersion_chart",
        title="Shot Dispersion Chart",
    ),
    ResultHint(
        kind="summary",
        media_type="application/json",
        viewer="download",
        title="Comparison Summary JSON",
    ),
)


def _ui_hints() -> UiHints:
    """Return UI groups and ordered field hints for ``AnalysisConfig``."""
    groups = [{"id": gid, "title": title} for gid, title in _GROUPS]
    fields: dict[str, dict[str, Any]] = {}
    orders: dict[str, int] = {}
    for name, control, group, unit, text in _FIELDS:
        order = orders.get(group, 0)
        orders[group] = order + 1
        hint: dict[str, Any] = {
            "control": control,
            "group": group,
            "order": order,
            "help": text,
        }
        if unit is not None:
            hint["unit"] = unit
        fields[name] = hint
    return UiHints.model_validate({"groups": groups, "fields": fields})


def _input_schema() -> dict[str, Any]:
    """Return strict JSON Schema for ``AnalysisConfig`` with explicit defaults."""
    schema = TypeAdapter(AnalysisConfig).json_schema()
    schema["additionalProperties"] = False
    properties = schema["properties"]
    defaults = AnalysisConfig()
    for name, prop in properties.items():
        prop["title"] = name.replace("_", " ").title()
        prop["default"] = getattr(defaults, name)
    properties["delivery_mode"]["enum"] = list(_DELIVERY_MODES)
    return schema


def shot_pattern_contract() -> ToolContract:
    """Return the version-1 contract of the ``shot_pattern_analysis`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TITLE,
        input_schema=_input_schema(),
        ui_hints=_ui_hints(),
        results=_RESULTS,
    )
