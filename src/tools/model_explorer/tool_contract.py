"""Headless tool contract for the Model Explorer tile (Epic #17252).

Describes the inputs for choosing a model and exporting it for one engine as
strict JSON Schema with UI hints and result viewers, without importing PyQt6 or
``src.api``, so the contract can be served over HTTP and rendered by the
schema-driven React/Tauri client.

Only choices the tool honours are inputs: ``model_source.model_as_urdf`` always
detects the format and always converts to URDF, and ``ModelLibrary`` always tries
bundled assets first and always reads the attachment manifest.

``target_engine`` is restricted to the three engines supported by
:meth:`src.tools.model_explorer.segment_manager.SegmentManager.export_for_engine`
(``mujoco``, ``drake``, ``pinocchio``).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)
from src.tools.model_explorer.model_library import ModelLibrary

TOOL_ID = "model_explorer"
TOOL_TITLE = "Model Explorer"

ModelId = Literal[
    "mujoco_humanoid",
    "human_with_meshes_local",
    "human_with_spinal_cord_local",
    "human_with_meshes",
]
TargetEngine = Literal["mujoco", "drake", "pinocchio"]

DEFAULT_MODEL_ID: ModelId = "mujoco_humanoid"
DEFAULT_TARGET_ENGINE: TargetEngine = "mujoco"

MODEL_ID_OPTIONS: tuple[str, ...] = tuple(ModelLibrary.HUMAN_MODELS.keys())
TARGET_ENGINE_OPTIONS: tuple[str, ...] = ("mujoco", "drake", "pinocchio")

_EXPECTED_MODEL_IDS: tuple[str, ...] = (
    "mujoco_humanoid",
    "human_with_meshes_local",
    "human_with_spinal_cord_local",
    "human_with_meshes",
)

_GROUPS: tuple[tuple[str, str], ...] = (
    ("source", "Model Source"),
    ("export", "Engine Export"),
)
# (input, control, group, unit, help), in page order.
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    (
        "model_id",
        "select",
        "source",
        None,
        "Built-in human model catalog entry from ModelLibrary.",
    ),
    (
        "model_path",
        "file",
        "source",
        None,
        "Optional URDF, MJCF or OpenSim .osim file, used instead of the catalog model.",
    ),
    (
        "target_engine",
        "select",
        "export",
        None,
        "Engine that the exported model is written for.",
    ),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("model_preview", "application/json", "kinematics_3d", "Model 3D Preview"),
    ("model_summary", "application/json", "report_preview", "Model Summary"),
    ("model_urdf", "application/xml", "download", "Resolved URDF XML"),
    ("engine_export", "application/xml", "download", "Model for Target Engine"),
)


class ModelExplorerToolInputs(BaseModel):
    """Flat, validated inputs for the headless ``model_explorer`` contract."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    model_id: ModelId = DEFAULT_MODEL_ID
    model_path: str = ""
    target_engine: TargetEngine = DEFAULT_TARGET_ENGINE


def model_explorer_contract() -> ToolContract:
    """Return the version-1 contract of the ``model_explorer`` launcher tile."""
    actual_ids = tuple(ModelLibrary.HUMAN_MODELS.keys())
    if actual_ids != _EXPECTED_MODEL_IDS:
        raise ValueError(f"ModelLibrary.HUMAN_MODELS drifted: {actual_ids!r}")
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=build_strict_input_schema(
            ModelExplorerToolInputs,
            defaults=ModelExplorerToolInputs(),
            enums={
                "model_id": MODEL_ID_OPTIONS,
                "target_engine": TARGET_ENGINE_OPTIONS,
            },
        ),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_TARGET_ENGINE",
    "MODEL_ID_OPTIONS",
    "TARGET_ENGINE_OPTIONS",
    "TOOL_ID",
    "TOOL_TITLE",
    "ModelExplorerToolInputs",
    "ModelId",
    "TargetEngine",
    "model_explorer_contract",
]
