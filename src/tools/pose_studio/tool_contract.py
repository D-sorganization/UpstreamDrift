"""Headless tool contract for the Pose Studio tile (Epic #17252).

Describes loading a pose, editing its canonical joint angles and exporting it for
one engine as strict JSON Schema with UI hints and result viewers, without
importing PyQt6 or ``src.api``, so the contract can be served over HTTP and
rendered by the schema-driven React/Tauri client.

Every canonical joint angle is one optional input, grouped by body region like
the desktop accordion. Pinocchio poses can be loaded but not exported, because a
run result is JSON and that engine's file is a binary ``.npz`` archive.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, create_model

from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)
from src.tools.pose_studio.core import JOINT_REGION_LAYOUT, SUPPORTED_ENGINES
from src.tools.pose_studio.pose_files import ENGINE_FORMATS

TOOL_ID = "pose_studio"
TOOL_TITLE = "Pose Studio"

EngineName = Literal["drake", "mujoco", "pinocchio", "opensim", "simscape"]
ExportEngine = Literal["drake", "mujoco", "opensim", "simscape"]

DEFAULT_ENGINE: EngineName = "mujoco"
DEFAULT_EXPORT_ENGINE: ExportEngine = "mujoco"
# (body region, canonical joint field), in accordion order.
JOINT_FIELDS: tuple[tuple[str, str], ...] = tuple(
    (region, name) for region, names in JOINT_REGION_LAYOUT.items() for name in names
)
EXPORT_ENGINES: tuple[str, ...] = tuple(
    name for name in SUPPORTED_ENGINES if ENGINE_FORMATS[name].suffix != ".npz"
)

_EXPECTED_ENGINES: tuple[str, ...] = (
    "drake",
    "mujoco",
    "pinocchio",
    "opensim",
    "simscape",
)
_GROUPS: tuple[tuple[str, str], ...] = (
    ("source", "Input Pose"),
    *((region.lower(), region) for region in JOINT_REGION_LAYOUT),
    ("export", "Engine Export"),
)
# (input, control, group, unit, help), in page order.
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    (
        "engine",
        "select",
        "source",
        None,
        "Engine whose format the pose file is in.",
    ),
    (
        "pose_path",
        "file",
        "source",
        None,
        "Optional engine-native pose file; without one the zero pose is edited.",
    ),
    *(
        (
            name,
            "number",
            region.lower(),
            "deg",
            "Leave empty to keep the angle of the loaded pose.",
        )
        for region, name in JOINT_FIELDS
    ),
    (
        "export_engine",
        "select",
        "export",
        None,
        "Engine that the edited pose is written for.",
    ),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("pose_preview", "application/json", "kinematics_3d", "Pose 3D Preview"),
    ("pose_summary", "application/json", "report_preview", "Pose Summary"),
    ("pose_export", "text/plain", "download", "Engine-Native Pose File"),
)


class _PoseFileInputs(BaseModel):
    """Inputs of the ``pose_studio`` contract other than the joint angles."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    engine: EngineName = DEFAULT_ENGINE
    pose_path: str = ""
    export_engine: ExportEngine = DEFAULT_EXPORT_ENGINE


_ANGLES: dict[str, Any] = {name: (float | None, None) for _, name in JOINT_FIELDS}
#: Flat, validated inputs, with one optional angle in degrees per joint field.
PoseStudioToolInputs = create_model(
    "PoseStudioToolInputs", __base__=_PoseFileInputs, **_ANGLES
)


def pose_studio_contract() -> ToolContract:
    """Return the version-1 contract of the ``pose_studio`` launcher tile."""
    if SUPPORTED_ENGINES != _EXPECTED_ENGINES:
        raise ValueError(
            f"pose_studio.SUPPORTED_ENGINES drifted: {SUPPORTED_ENGINES!r}"
        )
    if set(ENGINE_FORMATS) != set(SUPPORTED_ENGINES):
        raise ValueError(
            f"pose_files.ENGINE_FORMATS drifted from SUPPORTED_ENGINES: "
            f"{sorted(ENGINE_FORMATS)!r}"
        )
    schema = build_strict_input_schema(
        PoseStudioToolInputs,
        defaults=PoseStudioToolInputs(),
        enums={"engine": SUPPORTED_ENGINES, "export_engine": EXPORT_ENGINES},
    )
    for _, name in JOINT_FIELDS:
        schema["properties"][name]["title"] = name
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=schema,
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "DEFAULT_ENGINE",
    "DEFAULT_EXPORT_ENGINE",
    "EXPORT_ENGINES",
    "JOINT_FIELDS",
    "TOOL_ID",
    "TOOL_TITLE",
    "EngineName",
    "ExportEngine",
    "PoseStudioToolInputs",
    "pose_studio_contract",
]
