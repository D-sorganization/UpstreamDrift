"""Headless tool contract for Momentum Visuals (#18496, #18508, epic #17252)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from pydantic import JsonValue

from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

from .controls import (
    ALL_VIEWS,
    EVENTS,
    LAYOUTS,
    MomentumControls,
    run,
)

SCHEMA_VERSION: Literal[1] = 1
TOOL_ID = "momentum_visuals"
TITLE = "Momentum Visuals"
RESULT_KIND = "render_manifest"

_SECTIONS: tuple[tuple[str, str], ...] = (
    ("views", "Views"),
    ("inputs", "Swing Files"),
    ("output", "Output"),
)
_CONTROLS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("mode", "select", "views", None, "One swing, or a two-swing comparison."),
    ("views", "select", "views", None, "Representations to draw; none means all."),
    ("layouts", "select", "views", None, "Comparison only: side by side or overlaid."),
    ("events", "select", "views", None, "Comparison only: swing events to draw."),
    ("clips", "select", "views", None, "Views to also write as MP4."),
    ("pose", "text", "inputs", None, "One swing: local dynamics archive (.npz)."),
    ("payload", "text", "inputs", None, "One swing: local momentum payload (.json)."),
    ("split_payload", "text", "inputs", None, "One swing: below/above preset (.json)."),
    ("comparison", "text", "inputs", None, "Comparison: local payload (.json)."),
    ("subject_pose", "text", "inputs", None, "Comparison: subject archive (.npz)."),
    ("reference_pose", "text", "inputs", None, "Comparison: reference archive (.npz)."),
    ("scale", "number", "output", None, "Comparison only: still size, up to 1."),
    ("output_name", "text", "output", None, "Folder name under the output root."),
)
_OUTPUTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    (RESULT_KIND, "application/json", "report_preview", "Rendered Files"),
)
_LIST_OPTIONS = {
    "views": ALL_VIEWS,
    "clips": ALL_VIEWS,
    "layouts": LAYOUTS,
    "events": EVENTS,
}


def momentum_visuals_contract() -> ToolContract:
    """Return the version-1 contract of the ``momentum_visuals`` tile."""
    schema = build_strict_input_schema(
        MomentumControls,
        defaults=MomentumControls(),
        enums={"mode": ("single", "compare")},
    )
    for name, options in _LIST_OPTIONS.items():
        schema["properties"][name]["items"]["enum"] = list(options)
    return ToolContract(
        tool_id=TOOL_ID,
        schema_version=SCHEMA_VERSION,
        title=TITLE,
        ui_hints=build_ui_hints(_SECTIONS, _CONTROLS),
        input_schema=schema,
        results=build_result_hints(_OUTPUTS),
    )


def invoke(
    inputs: Mapping[str, JsonValue], _contract: ToolContract
) -> Mapping[str, JsonValue]:
    """Tool runner: render the validated inputs."""
    return {RESULT_KIND: dict(run(MomentumControls.model_validate(dict(inputs))))}
