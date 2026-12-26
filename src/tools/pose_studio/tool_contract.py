"""Headless tool contract for the Pose Studio tile (Epic #17252).

Describes the engine-agnostic pose editing, joint-region filtering, and
engine-native save/load inputs as strict JSON Schema with UI hints and result
viewers, without importing PyQt6 or ``src.api``, so the contract can be served
over HTTP and rendered by the schema-driven React/Tauri client.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter

from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints
from src.tools.pose_studio.core import JOINT_REGION_LAYOUT, SUPPORTED_ENGINES
from src.tools.pose_studio.pose_files import ENGINE_FORMATS

TOOL_ID = "pose_studio"
TOOL_TITLE = "Pose Studio"

ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]
EngineName = Literal["drake", "mujoco", "pinocchio", "opensim", "simscape"]
JointRegion = Literal["all", "Pelvis", "Spine", "Shoulders", "Elbows", "Wrists"]
AngleUnit = Literal["deg", "rad"]

DEFAULT_ENGINE: EngineName = "mujoco"
DEFAULT_EXPORT_ENGINE: EngineName = "mujoco"
DEFAULT_JOINT_REGION: JointRegion = "all"
DEFAULT_ANGLE_UNIT: AngleUnit = "deg"
JOINT_REGION_OPTIONS: tuple[str, ...] = ("all", *JOINT_REGION_LAYOUT.keys())

_EXPECTED_ENGINES: tuple[str, ...] = (
    "drake",
    "mujoco",
    "pinocchio",
    "opensim",
    "simscape",
)
_EXPECTED_REGIONS: tuple[str, ...] = (
    "all",
    "Pelvis",
    "Spine",
    "Shoulders",
    "Elbows",
    "Wrists",
)

_GROUPS: tuple[tuple[str, str], ...] = (
    ("source", "Input Pose"),
    ("editor", "Joint Editing"),
    ("export", "Engine Export"),
)
# (input, control, group, unit, help), in page order.
_FIELDS: tuple[tuple[str, str, str, str | None, str], ...] = (
    (
        "engine",
        "select",
        "source",
        None,
        "Source physics engine whose pose representation is loaded.",
    ),
    (
        "pose_path",
        "file",
        "source",
        None,
        "Optional path to an engine-native initial-state pose file.",
    ),
    (
        "active_region",
        "select",
        "editor",
        None,
        "Body-region filter for the canonical joint accordion.",
    ),
    (
        "mirror_left_right",
        "toggle",
        "editor",
        None,
        "Mirror left and right limb joint angles across the sagittal plane.",
    ),
    (
        "angle_units",
        "select",
        "editor",
        None,
        "Display unit for manipulated joint angles ('deg' or 'rad').",
    ),
    (
        "export_engine",
        "select",
        "export",
        None,
        "Target engine format for retargeted pose export.",
    ),
    (
        "output_stem",
        "text",
        "export",
        None,
        "Default filename stem used when exporting the pose file.",
    ),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("pose_preview", "application/json", "kinematics_3d", "Pose 3D Preview"),
    ("pose_summary", "application/json", "report_preview", "Pose Summary"),
    ("pose_export", "application/octet-stream", "download", "Engine-Native Pose File"),
)


class PoseStudioToolInputs(BaseModel):
    """Flat, validated inputs for the headless ``pose_studio`` contract."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    engine: EngineName = DEFAULT_ENGINE
    pose_path: str = ""
    active_region: JointRegion = DEFAULT_JOINT_REGION
    mirror_left_right: bool = False
    angle_units: AngleUnit = DEFAULT_ANGLE_UNIT
    export_engine: EngineName = DEFAULT_EXPORT_ENGINE
    output_stem: str = "pose"


def _ui_hints() -> UiHints:
    """Return UI groups and ordered field hints for ``PoseStudioToolInputs``."""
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
    """Return strict JSON Schema for ``PoseStudioToolInputs`` with defaults."""
    schema = TypeAdapter(PoseStudioToolInputs).json_schema()
    schema["additionalProperties"] = False
    properties = schema["properties"]
    defaults = PoseStudioToolInputs()
    for name, prop in properties.items():
        prop["title"] = name.replace("_", " ").title()
        prop["default"] = getattr(defaults, name)
    if SUPPORTED_ENGINES != _EXPECTED_ENGINES:
        raise ValueError(
            f"pose_studio.SUPPORTED_ENGINES drifted: {SUPPORTED_ENGINES!r}"
        )
    if set(ENGINE_FORMATS) != set(SUPPORTED_ENGINES):
        raise ValueError(
            f"pose_files.ENGINE_FORMATS drifted from SUPPORTED_ENGINES: "
            f"{sorted(ENGINE_FORMATS)!r}"
        )
    if JOINT_REGION_OPTIONS != _EXPECTED_REGIONS:
        raise ValueError(
            f"pose_studio.JOINT_REGION_LAYOUT drifted: {JOINT_REGION_OPTIONS!r}"
        )
    properties["engine"]["enum"] = list(SUPPORTED_ENGINES)
    properties["export_engine"]["enum"] = list(SUPPORTED_ENGINES)
    properties["active_region"]["enum"] = list(JOINT_REGION_OPTIONS)
    return schema


def _result_hints() -> tuple[ResultHint, ...]:
    """Return the ordered result viewer hints for ``pose_studio``."""
    return tuple(
        ResultHint(kind=kind, media_type=media_type, viewer=viewer, title=title)
        for kind, media_type, viewer, title in _RESULTS
    )


def pose_studio_contract() -> ToolContract:
    """Return the version-1 contract of the ``pose_studio`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=_ui_hints(),
        results=_result_hints(),
    )


__all__ = [
    "DEFAULT_ANGLE_UNIT",
    "DEFAULT_ENGINE",
    "DEFAULT_EXPORT_ENGINE",
    "DEFAULT_JOINT_REGION",
    "JOINT_REGION_OPTIONS",
    "TOOL_ID",
    "TOOL_TITLE",
    "AngleUnit",
    "EngineName",
    "JointRegion",
    "PoseStudioToolInputs",
    "ResultViewer",
    "pose_studio_contract",
]
