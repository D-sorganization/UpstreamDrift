"""Headless versioned tool contract for the Motion Pipeline tile (Refs #17252).

Defines ``motion_pipeline_contract()`` without importing PyQt6 or OpenCV at
module import time. Accepted source formats are read directly from
``src.shared.python.motion_pipeline.sources.registry.registered_adapters()``,
and server filesystem paths (``matching_model_urdf``) are intentionally omitted.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.motion_pipeline.orchestrator import (
    AdapterOverride,
    PipelineConfig,
)
from src.shared.python.motion_pipeline.sources.registry import registered_adapters
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_ui_hints,
)

TOOL_ID = "motion_pipeline"
TOOL_TITLE = "Motion Pipeline"

IKBackendName = Literal["geometric", "mujoco", "drake", "pinocchio", "opensim"]
MatchingBackendName = Literal["mujoco", "drake", "pinocchio", "opensim", "pink"]
OutputFormatName = Literal["json", "trc", "csv"]


def source_format_options() -> tuple[str, ...]:
    """Return sorted source format identifiers accepted by ``MotionPipeline``."""
    registered = {cls.format_name.lower() for cls in registered_adapters()}
    return tuple(sorted(registered | {"auto", "passthrough"}))


class MotionPipelineToolInputs(BaseModel):
    """Flat, JSON-Schema-ready configuration for ``MotionPipeline``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    source_format: str = Field(default="auto", min_length=1)
    ik_backend: IKBackendName = "geometric"
    matching_backend: MatchingBackendName = "mujoco"
    output_format: OutputFormatName = "json"
    position_weight: float = Field(default=1.0, ge=0.0, le=100.0)
    orientation_weight: float = Field(default=1.0, ge=0.0, le=100.0)
    velocity_weight: float = Field(default=0.1, ge=0.0, le=100.0)
    strict_hooks: bool = False


_GROUPS: tuple[tuple[str, str], ...] = (
    ("pipeline", "Pipeline Stages"),
    ("weights", "Cost Weights"),
)

_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("source_format", "select", "pipeline", None, "Input mocap format or auto."),
    ("ik_backend", "select", "pipeline", None, "Inverse kinematics backend."),
    ("matching_backend", "select", "pipeline", None, "Motion matching engine backend."),
    ("output_format", "select", "pipeline", None, "Serialized pipeline output format."),
    ("strict_hooks", "toggle", "pipeline", None, "Fail closed on stage hook errors."),
    (
        "position_weight",
        "number",
        "weights",
        None,
        "Marker/joint position cost weight.",
    ),
    ("orientation_weight", "number", "weights", None, "Orientation cost weight."),
    ("velocity_weight", "number", "weights", None, "Velocity smoothness cost weight."),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("trajectory_3d", "application/json", "kinematics_3d", "Matched 3-D Trajectory"),
    ("audit_log", "application/json", "report_preview", "Stage Audit Log"),
    ("pipeline_result", "application/json", "download", "Pipeline Result JSON"),
)


def _input_schema() -> dict[str, Any]:
    """Build strict JSON Schema with live source-format enum from the registry."""
    schema = MotionPipelineToolInputs.model_json_schema()
    schema["properties"]["source_format"]["enum"] = list(source_format_options())
    return schema


def build_pipeline_config(
    values: Mapping[str, Any] | MotionPipelineToolInputs,
) -> PipelineConfig:
    """Validate flat tool inputs and build a real ``PipelineConfig``."""
    parsed = (
        values
        if isinstance(values, MotionPipelineToolInputs)
        else MotionPipelineToolInputs.model_validate(values)
    )
    valid_formats = source_format_options()
    fmt = parsed.source_format.lower()
    if fmt not in valid_formats:
        raise ValueError(
            f"Unknown source_format {parsed.source_format!r}; expected one of {valid_formats}"
        )
    return PipelineConfig(
        adapter=AdapterOverride(format=fmt),
        ik_backend=parsed.ik_backend,
        matching_backend=parsed.matching_backend,
        matching_model_urdf=None,
        cost_weights={
            "position": parsed.position_weight,
            "orientation": parsed.orientation_weight,
            "velocity": parsed.velocity_weight,
        },
        output_format=parsed.output_format,
        strict_hooks=parsed.strict_hooks,
    )


def motion_pipeline_contract() -> ToolContract:
    """Return the version-1 headless contract for the ``motion_pipeline`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "MotionPipelineToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "build_pipeline_config",
    "motion_pipeline_contract",
    "source_format_options",
]
