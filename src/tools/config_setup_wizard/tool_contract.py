"""Headless tool contract for the Setup Wizard tile (Epic #17252)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.core.physics_constants import GRAVITY_M_S2
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

SCHEMA_VERSION: Literal[1] = 1
TOOL_ID = "config_setup_wizard"
TITLE = "Setup Wizard"
_DEFAULT_GRAVITY: tuple[float, float, float] = (0.0, 0.0, -float(GRAVITY_M_S2))
_CALIBRATION_STATUS_ENUM: tuple[str, ...] = ("incomplete", "complete")

_WIZARD_SECTIONS: tuple[tuple[str, str], ...] = (
    ("units_frames", "Units and Frames"),
    ("model", "Canonical Model"),
    ("calibration", "Calibration"),
)
_WIZARD_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("convention", "select", "units_frames", None, "State convention identifier."),
    ("units", "select", "units_frames", None, "Unit system declaration."),
    ("world_frame", "select", "units_frames", None, "Canonical world frame."),
    ("gravity", "vector3", "units_frames", "m/s^2", "Gravity 3-vector in world frame."),
    ("model_canonical_id", "text", "model", None, "Canonical model identifier."),
    (
        "model_joint_names",
        "text",
        "model",
        None,
        "Comma-separated list of named joints (at least one non-blank name).",
    ),
    (
        "model_nq",
        "number",
        "model",
        None,
        "Position coordinate count (> 0; canonical-v2 requires nq == nv + 1).",
    ),
    (
        "model_nv",
        "number",
        "model",
        None,
        "Velocity coordinate count (> 0; canonical-v2 requires nq == nv + 1).",
    ),
    (
        "calibration_status",
        "select",
        "calibration",
        None,
        (
            "Calibration state ('complete' passes CC-21; 'incomplete' fails "
            "unless calibration_validated is true)."
        ),
    ),
    (
        "calibration_validated",
        "toggle",
        "calibration",
        None,
        "Whether calibration has been validated (defaults to false).",
    ),
    (
        "calibration_subject_id",
        "text",
        "calibration",
        None,
        "Calibrated subject identifier.",
    ),
)
_WIZARD_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    (
        "validation_report",
        "application/json",
        "report_preview",
        "Setup Validation Report",
    ),
)


class ConfigSetupWizardContractInputs(BaseModel):
    """Input model aligned with ``validate_canonical_setup_config`` rules."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    convention: str = Field(
        default="canonical-v2",
        description="Canonical state convention.",
    )
    units: str = Field(
        default="SI",
        description="Declared unit system.",
    )
    world_frame: str = Field(
        default="world_Zup",
        description="World coordinate frame.",
    )
    gravity: list[float] = Field(
        default_factory=lambda: list(_DEFAULT_GRAVITY),
        min_length=3,
        max_length=3,
        json_schema_extra={"default": list(_DEFAULT_GRAVITY)},
        description="World-frame gravity vector [m/s^2].",
    )
    model_canonical_id: str = Field(
        ...,
        pattern=r"\S",
        description="Non-blank canonical model id.",
    )
    model_joint_names: str = Field(
        ...,
        pattern=r"[^,\s]",
        description="Comma-separated joint names (at least one non-blank name).",
    )
    model_nq: int = Field(
        ...,
        ge=1,
        description=(
            "Positive integer position dimension nq "
            "(canonical-v2 requires nq == nv + 1)."
        ),
    )
    model_nv: int = Field(
        ...,
        ge=1,
        description=(
            "Positive integer velocity dimension nv "
            "(canonical-v2 requires nq == nv + 1)."
        ),
    )
    calibration_status: str = Field(
        default="incomplete",
        description=(
            "Calibration completion status ('complete' passes CC-21; "
            "'incomplete' fails unless calibration_validated is true)."
        ),
    )
    calibration_validated: bool = Field(
        default=False,
        description="Explicit calibration validation flag (defaults to false).",
    )
    calibration_subject_id: str = Field(
        ...,
        pattern=r"\S",
        description="Non-blank calibrated subject identifier.",
    )


def build_setup_config(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Map validated flat contract inputs to the nested setup-wizard config."""
    if not isinstance(inputs, Mapping):
        raise TypeError(f"inputs must be a mapping (got {type(inputs).__name__})")
    joints = [
        name.strip()
        for name in str(inputs["model_joint_names"]).split(",")
        if name.strip()
    ]
    return {
        "convention": inputs["convention"],
        "units": inputs["units"],
        "world_frame": inputs["world_frame"],
        "gravity": list(inputs["gravity"]),
        "model": {
            "canonical_id": inputs["model_canonical_id"],
            "joint_names": joints,
            "nq": inputs["model_nq"],
            "nv": inputs["model_nv"],
        },
        "calibration": {
            "status": inputs["calibration_status"],
            "validated": inputs["calibration_validated"],
            "subject_id": inputs["calibration_subject_id"],
        },
    }


def config_setup_wizard_contract() -> ToolContract:
    """Return the version-1 contract of the ``config_setup_wizard`` tile."""
    enums = {
        "convention": ("canonical-v2",),
        "units": ("SI",),
        "world_frame": ("world_Zup",),
        "calibration_status": _CALIBRATION_STATUS_ENUM,
    }
    schema = build_strict_input_schema(
        ConfigSetupWizardContractInputs,
        enums=enums,
    )
    return ToolContract(
        title=TITLE,
        schema_version=SCHEMA_VERSION,
        tool_id=TOOL_ID,
        input_schema=schema,
        ui_hints=build_ui_hints(_WIZARD_SECTIONS, _WIZARD_FIELDS),
        results=build_result_hints(_WIZARD_RESULTS),
    )


__all__ = [
    "ConfigSetupWizardContractInputs",
    "SCHEMA_VERSION",
    "TITLE",
    "TOOL_ID",
    "build_setup_config",
    "config_setup_wizard_contract",
]
