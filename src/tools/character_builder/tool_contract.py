"""Headless tool contract for the Character Builder tile (Epic #17252).

Describes the anthropometric parameter inputs of ``SpecCharacterParameters``
plus optional preset selection as strict JSON Schema with UI hints and result
viewers. Imports only ``club_models`` and ``presets.loader`` so the contract
and API route registry load without ``PyQt6``, ``cv2``, or ``src.api``.

Scope fence: declarative JSON Schema only — no mesh, hand, clubhead, or
Capture Rig edits.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.humanoid_character_builder.presets.loader import (
    list_character_presets,
)
from src.shared.python.motion_matching.club_models import CLUBS
from src.shared.python.tool_contract import (
    FieldHint,
    GroupHint,
    ResultHint,
    ToolContract,
    UiHints,
)

TOOL_ID = "character_builder"
TOOL_TITLE = "Character Builder"

ClubName = Literal["driver", "iron7"]
ControlName = Literal["number", "slider", "select", "toggle", "text", "file", "vector3"]
ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]


class CharacterBuilderToolInputs(BaseModel):
    """Flat, strictly validated inputs for the ``character_builder`` contract."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    preset_id: str | None = None
    stature_m: float = Field(default=1.75, ge=1.20, le=2.30)
    mass_kg: float = Field(default=75.0, ge=30.0, le=200.0)
    trunk_scale: float = Field(default=1.0, ge=0.7, le=1.4)
    arm_scale: float = Field(default=1.0, ge=0.7, le=1.4)
    shoulder_scale: float = Field(default=1.0, ge=0.7, le=1.4)
    club: ClubName = "driver"
    grip_roll_deg: float = Field(default=0.0, ge=-180.0, le=180.0)


_GROUPS: tuple[tuple[str, str], ...] = (
    ("preset", "Preset"),
    ("anthropometry", "Anthropometry"),
    ("club", "Club & Grip"),
)
# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, ControlName, str, str | None, str], ...] = (
    (
        "preset_id",
        "select",
        "preset",
        None,
        "Optional shipped character preset id applied before overrides.",
    ),
    ("stature_m", "number", "anthropometry", "m", "Standing stature [1.20, 2.30] m."),
    ("mass_kg", "number", "anthropometry", "kg", "Body mass [30.0, 200.0] kg."),
    (
        "trunk_scale",
        "slider",
        "anthropometry",
        None,
        "Trunk proportion scale factor [0.7, 1.4].",
    ),
    (
        "arm_scale",
        "slider",
        "anthropometry",
        None,
        "Arm proportion scale factor [0.7, 1.4].",
    ),
    (
        "shoulder_scale",
        "slider",
        "anthropometry",
        None,
        "Shoulder width scale factor [0.7, 1.4].",
    ),
    ("club", "select", "club", None, "Club model compiled into the character spec."),
    (
        "grip_roll_deg",
        "number",
        "club",
        "deg",
        "Grip roll offset angle [-180.0, 180.0] deg.",
    ),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("character_preview", "application/json", "kinematics_3d", "Character 3D Preview"),
    ("character_spec", "application/json", "download", "Full-Body Spec JSON"),
)


def _input_schema() -> dict[str, Any]:
    """Return strict JSON Schema with live club and preset enumerations."""
    schema = CharacterBuilderToolInputs.model_json_schema()
    schema["additionalProperties"] = False
    properties = schema["properties"]
    for name, prop in properties.items():
        prop["title"] = name.replace("_", " ").title()
    properties["club"]["enum"] = sorted(CLUBS)
    presets = list_character_presets()
    for branch in properties["preset_id"].get("anyOf", []):
        if branch.get("type") == "string":
            branch["enum"] = presets
    return schema


def _build_hints() -> UiHints:
    """Build typed ``UiHints`` with per-group page ordering."""
    grouped = {gid: [f for f in _FIELDS if f[2] == gid] for gid, _ in _GROUPS}
    hints = {
        name: FieldHint(control=ctrl, group=grp, order=idx, unit=unit, help=text)
        for gid, items in grouped.items()
        for idx, (name, ctrl, grp, unit, text) in enumerate(items)
    }
    return UiHints(
        groups=tuple(GroupHint(id=gid, title=title) for gid, title in _GROUPS),
        fields=hints,
    )


def character_builder_contract() -> ToolContract:
    """Return the version-1 contract of the ``character_builder`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=_build_hints(),
        results=tuple(
            ResultHint(kind=kind, media_type=media, viewer=viewer, title=title)
            for kind, media, viewer, title in _RESULTS
        ),
    )


__all__ = [
    "TOOL_ID",
    "TOOL_TITLE",
    "CharacterBuilderToolInputs",
    "ClubName",
    "ControlName",
    "ResultViewer",
    "character_builder_contract",
]
