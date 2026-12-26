"""Headless versioned tool contract for the Putting Green Simulator (Refs #17252).

Defines ``putting_green_contract()`` without importing PyQt6 or ``src.api``.
Preset enums and typical putter constants are read directly from
``src.shared.python.putting_dynamics``, keeping the contract in lockstep with
the shared physics core.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.putting_dynamics.green_spec import GREEN_PRESETS
from src.shared.python.putting_dynamics.putter_presets import BALANCE_PRESETS
from src.shared.python.putting_dynamics.types import (
    TYPICAL_HEAD_MASS_KG,
    TYPICAL_HEAD_MOI_KG_M2,
    TYPICAL_LOFT_DEG,
)
from src.shared.python.tool_contract import (
    FieldHint,
    GroupHint,
    ResultHint,
    ToolContract,
    UiHints,
)

TOOL_ID = "putting_green"
TOOL_TITLE = "Putting Green Simulator"
ControlKind = Literal["number", "slider", "select", "toggle", "text", "file", "vector3"]


class PuttingGreenToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for the 3-D putting green simulator."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    putter_speed_mps: float = Field(default=1.8, gt=0.0, le=10.0)
    loft_deg: float = Field(default=TYPICAL_LOFT_DEG, ge=-6.0, le=10.0)
    head_mass_kg: float = Field(default=TYPICAL_HEAD_MASS_KG, ge=0.1, le=1.0)
    head_moi_kg_m2: float = Field(default=TYPICAL_HEAD_MOI_KG_M2, ge=1e-5, le=1e-2)
    coefficient_of_restitution: float = Field(default=0.78, gt=0.0, lt=1.0)
    hosel_toe_m: float = Field(default=0.0, ge=-0.08, le=0.08)
    hosel_forward_m: float = Field(default=0.0, ge=-0.05, le=0.05)
    balance_type: str | None = None
    impact_toe_m: float = Field(default=0.0, ge=-0.08, le=0.08)
    green_preset: str | None = None
    stimp_rating: float = Field(default=10.0, ge=6.0, le=15.0)
    grade_percent: float = Field(default=0.0, ge=0.0, le=10.0)
    downhill_aspect_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    grain_strength: float = Field(default=0.0, ge=0.0, lt=0.9)
    grain_direction_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    rolling_velocity_coefficient: float = Field(default=0.0, ge=0.0, le=1.0)
    bump_height_m: float = Field(default=0.0, ge=0.0, le=0.01)
    friction_variation: float = Field(default=0.0, ge=0.0, le=0.9)
    random_seed: int = Field(default=8345, ge=0, le=2**31 - 1)
    hole_x_m: float = Field(default=3.0, ge=-9.0, le=9.0)
    hole_y_m: float = Field(default=0.0, ge=-9.0, le=9.0)
    aim_heading_deg: float = Field(default=0.0, ge=-180.0, le=180.0)


_GROUPS = (
    ("putter", "Putter & Impact"),
    ("green", "Green Surface"),
    ("shot", "Target & Seed"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("balance_type", "select", "putter", None, "Optional named putter balance preset."),
    ("putter_speed_mps", "number", "putter", "m/s", "Putter head speed at impact."),
    ("loft_deg", "number", "putter", "deg", "Dynamic loft at impact."),
    ("head_mass_kg", "number", "putter", "kg", "Putter head mass."),
    ("head_moi_kg_m2", "number", "putter", "kg*m2", "Putter head moment of inertia."),
    (
        "coefficient_of_restitution",
        "slider",
        "putter",
        None,
        "Face coefficient of restitution.",
    ),
    ("hosel_toe_m", "number", "putter", "m", "Hosel offset along toe axis."),
    ("hosel_forward_m", "number", "putter", "m", "Hosel offset forward."),
    ("impact_toe_m", "number", "putter", "m", "Strike offset (toe +, heel -)."),
    ("green_preset", "select", "green", None, "Optional named green contour preset."),
    ("stimp_rating", "slider", "green", "ft", "Green speed Stimpmeter rating."),
    ("grade_percent", "number", "green", "%", "Overall green slope grade."),
    ("downhill_aspect_deg", "number", "green", "deg", "Direction slope falls toward."),
    ("grain_strength", "slider", "green", None, "Surface grain resistance strength."),
    ("grain_direction_deg", "number", "green", "deg", "Grain direction angle."),
    (
        "rolling_velocity_coefficient",
        "slider",
        "green",
        None,
        "Rolling velocity friction coupling coefficient.",
    ),
    ("bump_height_m", "number", "green", "m", "Micro-undulation bump amplitude."),
    ("friction_variation", "slider", "green", None, "Spatial friction variation."),
    ("hole_x_m", "number", "shot", "m", "Cup x coordinate from start."),
    ("hole_y_m", "number", "shot", "m", "Cup y coordinate from start."),
    ("aim_heading_deg", "number", "shot", "deg", "Strike heading from +x, CCW."),
    ("random_seed", "number", "shot", None, "Deterministic PRNG seed."),
)

_RESULTS: tuple[ResultHint, ...] = (
    ResultHint(
        kind="trajectory_3d",
        media_type="application/json",
        viewer="kinematics_3d",
        title="3-D Ball Trajectory",
    ),
    ResultHint(
        kind="aim_solution",
        media_type="application/json",
        viewer="report_preview",
        title="Aim and Pace Solution",
    ),
    ResultHint(
        kind="putt_record",
        media_type="application/json",
        viewer="download",
        title="Simulation Record",
    ),
)


def _inject_nullable_enum(prop: dict[str, Any], values: list[str]) -> None:
    """Attach ``enum`` constraints to the string branch of a nullable field."""
    any_of = prop.get("anyOf")
    if isinstance(any_of, list):
        for branch in any_of:
            if isinstance(branch, dict) and branch.get("type") == "string":
                branch["enum"] = values
                return
    prop["enum"] = values


def _input_schema() -> dict[str, Any]:
    """Build the JSON Schema with live preset enums from ``putting_dynamics``."""
    schema = PuttingGreenToolInputs.model_json_schema()
    properties = schema["properties"]
    _inject_nullable_enum(properties["green_preset"], sorted(GREEN_PRESETS))
    _inject_nullable_enum(properties["balance_type"], sorted(BALANCE_PRESETS))
    return schema


def _ui_hints() -> UiHints:
    """Build ordered UI hints for the Putting Green input groups and fields."""
    fields = {
        name: FieldHint(
            control=ctrl,
            group=grp,
            order=sum(1 for _, _, g, _, _ in _FIELDS[:idx] if g == grp),
            unit=unit,
            help=help_text,
        )
        for idx, (name, ctrl, grp, unit, help_text) in enumerate(_FIELDS)
    }
    return UiHints(
        groups=tuple(GroupHint(id=gid, title=title) for gid, title in _GROUPS),
        fields=fields,
    )


def putting_green_contract() -> ToolContract:
    """Return the versioned headless contract for the ``putting_green`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=_ui_hints(),
        results=_RESULTS,
    )


__all__ = [
    "PuttingGreenToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "putting_green_contract",
]
