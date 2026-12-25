"""Headless versioned tool contract for the BunkerShot3D workbench (Refs #17252).

Defines ``bunker_shot_contract()`` without importing PyQt6 or the heavy
``bunkershot3d`` physics packages at module import time. All numeric bounds are
read directly from :data:`src.tools.bunker_shot_gui.input_ranges.INPUT_RANGES`,
the single source of truth shared with the desktop workbench and v1 API routes.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints
from src.tools.bunker_shot_gui.input_ranges import INPUT_RANGES

TOOL_ID = "bunkershot3d"
TOOL_TITLE = "BunkerShot3D Designer Workbench"

DEFAULT_DESIGN_NAME = "Baseline 58M"
GrindPreset = Literal[
    "acushnet_example_1",
    "acushnet_example_2",
    "acushnet_example_3",
    "sm9_54_f",
    "sm9_58_m",
    "tour_shaved_heel_lob",
]
SandPreset = Literal["firm", "fluffy", "wet", "plugged"]
Handedness = Literal["right", "left"]
ObjectiveUse = Literal["exploratory", "predictive"]
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]

DEFAULT_GRIND_PRESET: GrindPreset = "sm9_58_m"
DEFAULT_SAND_PRESET: SandPreset = "firm"


def _bounded(key: str, *, default: float | None = None) -> Any:
    """Return a Pydantic ``Field`` bounded by ``INPUT_RANGES[key]``."""
    low, high = INPUT_RANGES[key]
    return Field(default=default, ge=low, le=high)


class BunkerShotToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for the BunkerShot3D tool contract.

    Optional sole and sand overrides default to ``None`` to preserve the
    selected preset's geometry and penetrometer firmness. Delivery defaults
    match the greenside splash-shot baseline in ``SwingSetup``.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    handedness: Handedness = "right"
    design_name: str = Field(default=DEFAULT_DESIGN_NAME, min_length=1, max_length=64)
    grind_preset: GrindPreset = DEFAULT_GRIND_PRESET
    loft_deg: float | None = _bounded("loft_deg")
    marketed_bounce_deg: float | None = _bounded("marketed_bounce_deg")
    sole_width_mm: float | None = _bounded("sole_width_mm")
    entry_height_mm: float | None = _bounded("entry_height_mm")
    leading_edge_radius_mm: float | None = _bounded("leading_edge_radius_mm")
    camber_area_mm2: float | None = _bounded("camber_area_mm2")
    heel_relief_fraction: float | None = _bounded("heel_relief_fraction")
    toe_relief_fraction: float | None = _bounded("toe_relief_fraction")
    sand_preset: SandPreset = DEFAULT_SAND_PRESET
    firmness_kg_per_cm2: float | None = _bounded("firmness_kg_per_cm2")
    clubhead_speed_mps: float = _bounded("clubhead_speed_mps", default=25.0)
    attack_angle_deg: float = _bounded("attack_angle_deg", default=-6.0)
    face_open_deg: float = _bounded("face_open_deg", default=10.0)
    shaft_lean_deg: float = _bounded("shaft_lean_deg", default=0.0)
    entry_distance_behind_ball_m: float = _bounded(
        "entry_distance_behind_ball_m", default=0.080
    )
    ball_depth_m: float = _bounded("ball_depth_m", default=0.005)
    dynamic_terms_active: bool = True
    objective_use: ObjectiveUse = "exploratory"
    target_carry_m: float | None = _bounded("target_carry_m")
    carry_tolerance_fraction: float | None = _bounded("carry_tolerance_fraction")


_GROUPS = (
    ("design", "Sole Design (W2)"),
    ("sand", "Sand Condition (W3)"),
    ("delivery", "Delivery"),
    ("objective", "Playability Objective"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, str, str, str | None, str], ...] = (
    ("handedness", "select", "design", None, "Player handedness."),
    ("design_name", "text", "design", None, "Label used in A/B comparisons."),
    ("grind_preset", "select", "design", None, "Base named grind preset."),
    ("loft_deg", "number", "design", "deg", "Optional static loft override."),
    (
        "marketed_bounce_deg",
        "number",
        "design",
        "deg",
        "Optional marketed bounce override.",
    ),
    ("sole_width_mm", "number", "design", "mm", "Optional sole width (d1) override."),
    (
        "entry_height_mm",
        "number",
        "design",
        "mm",
        "Optional entry drop (d3) override.",
    ),
    (
        "leading_edge_radius_mm",
        "number",
        "design",
        "mm",
        "Optional leading-edge radius override.",
    ),
    ("camber_area_mm2", "number", "design", "mm2", "Optional camber area override."),
    (
        "heel_relief_fraction",
        "slider",
        "design",
        None,
        "Optional heel relief share of sole width.",
    ),
    (
        "toe_relief_fraction",
        "slider",
        "design",
        None,
        "Optional toe relief share of sole width.",
    ),
    ("sand_preset", "select", "sand", None, "Named USGA playing condition."),
    (
        "firmness_kg_per_cm2",
        "slider",
        "sand",
        "kg/cm2",
        "Optional penetrometer firmness override.",
    ),
    ("clubhead_speed_mps", "number", "delivery", "m/s", "Clubhead speed at impact."),
    (
        "attack_angle_deg",
        "number",
        "delivery",
        "deg",
        "Descending blow angle (negative downward).",
    ),
    ("face_open_deg", "number", "delivery", "deg", "Face angle rotated open."),
    ("shaft_lean_deg", "number", "delivery", "deg", "Forward shaft lean."),
    (
        "entry_distance_behind_ball_m",
        "number",
        "delivery",
        "m",
        "Distance behind the ball where the sole enters.",
    ),
    (
        "ball_depth_m",
        "number",
        "delivery",
        "m",
        "Ball center depth below sand surface.",
    ),
    (
        "dynamic_terms_active",
        "toggle",
        "delivery",
        None,
        "Apply DRFT inertial term (off triggers quasi-static refusal above Fr ~ 1).",
    ),
    (
        "objective_use",
        "select",
        "objective",
        None,
        "Intended objective standing (shipped model is exploratory only).",
    ),
    ("target_carry_m", "number", "objective", "m", "Optional carry target."),
    (
        "carry_tolerance_fraction",
        "number",
        "objective",
        None,
        "Optional fractional tolerance around target carry.",
    ),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    (
        "evaluation",
        "application/json",
        "report_preview",
        "Evaluation Record and Validity Verdict",
    ),
    (
        "sole_load_scene",
        "application/json",
        "kinematics_3d",
        "Sole Load Field and 3D Shot Scene",
    ),
    (
        "report_package",
        "application/json",
        "download",
        "Digest-Covered Comparison Record",
    ),
)


def _ui_hints() -> UiHints:
    """Build ordered UI hints for the BunkerShot3D input groups and fields."""
    fields: dict[str, dict[str, Any]] = {}
    group_orders: dict[str, int] = {}
    for name, control, group, unit, help_text in _FIELDS:
        order = group_orders.get(group, 0)
        group_orders[group] = order + 1
        entry: dict[str, Any] = {
            "control": control,
            "group": group,
            "order": order,
            "help": help_text,
        }
        if unit is not None:
            entry["unit"] = unit
        fields[name] = entry
    groups = [{"id": gid, "title": title} for gid, title in _GROUPS]
    return UiHints.model_validate({"groups": groups, "fields": fields})


def bunker_shot_contract() -> ToolContract:
    """Return the versioned headless contract for the ``bunkershot3d`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=BunkerShotToolInputs.model_json_schema(),
        ui_hints=_ui_hints(),
        results=tuple(
            ResultHint(kind=kind, media_type=media, viewer=viewer, title=title)
            for kind, media, viewer, title in _RESULTS
        ),
    )


__all__ = [
    "BunkerShotToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "bunker_shot_contract",
]
