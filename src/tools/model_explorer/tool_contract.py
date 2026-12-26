"""Headless tool contract for the Model Explorer tile (Epic #17252).

Describes the inputs for selecting, converting, and inspecting URDF, MJCF, or
OpenSim ``.osim`` models as strict JSON Schema with UI hints and result viewers,
without importing PyQt6 or ``src.api``, so the contract can be served over HTTP
and rendered by the schema-driven React/Tauri client.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter

from src.shared.python.tool_contract import ResultHint, ToolContract, UiHints
from src.tools.model_explorer.model_library import ModelLibrary

TOOL_ID = "model_explorer"
TOOL_TITLE = "Model Explorer"

ResultViewer = Literal[
    "dispersion_chart", "kinematics_3d", "report_preview", "download"
]
ModelId = Literal[
    "mujoco_humanoid",
    "human_with_meshes_local",
    "human_with_spinal_cord_local",
    "human_with_meshes",
]
ModelFormat = Literal["auto", "urdf", "mjcf", "osim"]
TargetEngine = Literal["mujoco", "drake", "pinocchio", "opensim", "simscape"]

DEFAULT_MODEL_ID: ModelId = "mujoco_humanoid"
DEFAULT_MODEL_FORMAT: ModelFormat = "auto"
DEFAULT_TARGET_ENGINE: TargetEngine = "mujoco"

MODEL_ID_OPTIONS: tuple[str, ...] = tuple(ModelLibrary.HUMAN_MODELS.keys())
MODEL_FORMAT_OPTIONS: tuple[str, ...] = ("auto", "urdf", "mjcf", "osim")
TARGET_ENGINE_OPTIONS: tuple[str, ...] = (
    "mujoco",
    "drake",
    "pinocchio",
    "opensim",
    "simscape",
)

_EXPECTED_MODEL_IDS: tuple[str, ...] = (
    "mujoco_humanoid",
    "human_with_meshes_local",
    "human_with_spinal_cord_local",
    "human_with_meshes",
)

_GROUPS: tuple[tuple[str, str], ...] = (
    ("source", "Model Source"),
    ("conversion", "URDF Conversion"),
    ("display", "Target Engine"),
)
# (input, control, group, unit, help), in page order.
_FIELDS: tuple[tuple[str, str, str, str | None, str], ...] = (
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
        "Optional path to a custom URDF, MJCF, or OpenSim .osim file.",
    ),
    (
        "input_format",
        "select",
        "source",
        None,
        "Source format override ('auto' detects from extension and XML root).",
    ),
    (
        "convert_to_urdf",
        "toggle",
        "conversion",
        None,
        "Convert MJCF or .osim inputs into URDF text before previewing.",
    ),
    (
        "include_attachment_manifest",
        "toggle",
        "conversion",
        None,
        "Enrich model metadata with declared attachment points when present.",
    ),
    (
        "target_engine",
        "select",
        "display",
        None,
        "Target simulation engine for opening or exporting the explored model.",
    ),
    (
        "prefer_bundled",
        "toggle",
        "display",
        None,
        "Prefer bundled local assets over remote downloads for reproducibility.",
    ),
)
_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("model_preview", "application/json", "kinematics_3d", "Model 3D Preview"),
    ("model_summary", "application/json", "report_preview", "Model Summary"),
    ("model_urdf", "application/xml", "download", "Resolved URDF XML"),
)


class ModelExplorerToolInputs(BaseModel):
    """Flat, validated inputs for the headless ``model_explorer`` contract."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    model_id: ModelId = DEFAULT_MODEL_ID
    model_path: str = ""
    input_format: ModelFormat = DEFAULT_MODEL_FORMAT
    convert_to_urdf: bool = True
    include_attachment_manifest: bool = True
    target_engine: TargetEngine = DEFAULT_TARGET_ENGINE
    prefer_bundled: bool = True


def _ui_hints() -> UiHints:
    """Return UI groups and ordered field hints for ``ModelExplorerToolInputs``."""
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
    """Return strict JSON Schema for ``ModelExplorerToolInputs`` with defaults."""
    schema = TypeAdapter(ModelExplorerToolInputs).json_schema()
    schema["additionalProperties"] = False
    properties = schema["properties"]
    defaults = ModelExplorerToolInputs()
    for name, prop in properties.items():
        prop["title"] = name.replace("_", " ").title()
        prop["default"] = getattr(defaults, name)
    actual_ids = tuple(ModelLibrary.HUMAN_MODELS.keys())
    if actual_ids != _EXPECTED_MODEL_IDS:
        raise ValueError(f"ModelLibrary.HUMAN_MODELS drifted: {actual_ids!r}")
    properties["model_id"]["enum"] = list(MODEL_ID_OPTIONS)
    properties["input_format"]["enum"] = list(MODEL_FORMAT_OPTIONS)
    properties["target_engine"]["enum"] = list(TARGET_ENGINE_OPTIONS)
    return schema


def _result_hints() -> tuple[ResultHint, ...]:
    """Return the ordered result viewer hints for ``model_explorer``."""
    return tuple(
        ResultHint(kind=kind, media_type=media_type, viewer=viewer, title=title)
        for kind, media_type, viewer, title in _RESULTS
    )


def model_explorer_contract() -> ToolContract:
    """Return the version-1 contract of the ``model_explorer`` launcher tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=_ui_hints(),
        results=_result_hints(),
    )


__all__ = [
    "DEFAULT_MODEL_FORMAT",
    "DEFAULT_MODEL_ID",
    "DEFAULT_TARGET_ENGINE",
    "MODEL_FORMAT_OPTIONS",
    "MODEL_ID_OPTIONS",
    "TARGET_ENGINE_OPTIONS",
    "TOOL_ID",
    "TOOL_TITLE",
    "ModelExplorerToolInputs",
    "ModelFormat",
    "ModelId",
    "ResultViewer",
    "TargetEngine",
    "model_explorer_contract",
]
