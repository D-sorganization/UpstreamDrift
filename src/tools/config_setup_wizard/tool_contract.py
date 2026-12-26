"""Headless tool contract for the Setup Wizard tile (Epic #17252)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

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
        "Comma-separated list of named joints.",
    ),
    ("model_nq", "number", "model", None, "Position coordinate count (> 0)."),
    ("model_nv", "number", "model", None, "Velocity coordinate count (> 0)."),
    ("calibration_status", "select", "calibration", None, "Calibration state."),
    (
        "calibration_validated",
        "toggle",
        "calibration",
        None,
        "Whether calibration has been validated.",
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
        default_factory=lambda: [0.0, 0.0, -float(GRAVITY_M_S2)],
        min_length=3,
        max_length=3,
        description="World-frame gravity vector [m/s^2].",
    )
    model_canonical_id: str = Field(
        default="golfer_canonical_v2",
        pattern=r"\S",
        description="Non-blank canonical model id.",
    )
    model_joint_names: str = Field(
        default="pelvis_tx,pelvis_ty,pelvis_tz",
        pattern=r"\S",
        description="Comma-separated joint names.",
    )
    model_nq: int = Field(
        default=37,
        ge=1,
        description="Positive integer position dimension nq.",
    )
    model_nv: int = Field(
        default=36,
        ge=1,
        description="Positive integer velocity dimension nv.",
    )
    calibration_status: str = Field(
        default="complete",
        description="Calibration completion status.",
    )
    calibration_validated: bool = Field(
        default=True,
        description="Explicit calibration validation flag.",
    )
    calibration_subject_id: str = Field(
        default="subject_001",
        pattern=r"\S",
        description="Non-blank calibrated subject identifier.",
    )


def config_setup_wizard_contract() -> ToolContract:
    """Return the version-1 contract of the ``config_setup_wizard`` tile."""
    enums = {
        "convention": ("canonical-v2",),
        "units": ("SI",),
        "world_frame": ("world_Zup",),
        "calibration_status": ("complete", "pending"),
    }
    schema = build_strict_input_schema(
        ConfigSetupWizardContractInputs,
        defaults=ConfigSetupWizardContractInputs(),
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
