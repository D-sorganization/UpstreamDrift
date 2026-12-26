"""Headless versioned tool contract for Simulation Backends (Refs #17252).

Defines ``simulation_backends_contract()`` without importing PyQt6, ``cv2``, or
``src.api``. Model defaults come straight from
:meth:`src.shared.python.simulation_backends.GolfModelParams.default` and the
backend enum comes from :func:`src.shared.python.simulation_backends.available_backends`.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.simulation_backends import GolfModelParams, available_backends
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_strict_input_schema,
    build_ui_hints,
)

TOOL_ID = "simulation_backends"
TOOL_TITLE = "Simulation Backends"

_DEFAULTS = GolfModelParams.default()
_BACKENDS: tuple[str, ...] = tuple(sorted(available_backends()))
_DEFAULT_BACKEND = "ode" if "ode" in _BACKENDS else _BACKENDS[0]

# Rollout limits and defaults, read by the desktop window too so they agree.
MIN_HORIZON_STEPS = 10
MAX_HORIZON_STEPS = 5000
DEFAULT_HORIZON_STEPS = 300
MIN_TIMESTEP_S = 0.0001
MAX_TIMESTEP_S = 0.1
DEFAULT_TIMESTEP_S = 0.005


class SimulationBackendsToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs mirroring ``GolfModelParams`` and rollout."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    backend: str = _DEFAULT_BACKEND
    arm_length_m: float = Field(default=_DEFAULTS.upper.length_m, gt=0.0)
    arm_mass_kg: float = Field(default=_DEFAULTS.upper.mass_kg, gt=0.0)
    arm_com_ratio: float = Field(
        default=_DEFAULTS.upper.center_of_mass_ratio, gt=0.0, le=1.0
    )
    shaft_length_m: float = Field(default=_DEFAULTS.lower.length_m, gt=0.0)
    shaft_mass_kg: float = Field(default=_DEFAULTS.lower.shaft_mass_kg, gt=0.0)
    clubhead_mass_kg: float = Field(default=_DEFAULTS.lower.clubhead_mass_kg, gt=0.0)
    shaft_com_ratio: float = Field(
        default=_DEFAULTS.lower.shaft_com_ratio, gt=0.0, le=1.0
    )
    plane_inclination_deg: float = Field(
        default=_DEFAULTS.plane_inclination_deg, ge=-90.0, le=90.0
    )
    damping_shoulder: float = Field(default=_DEFAULTS.damping_shoulder, ge=0.0)
    damping_wrist: float = Field(default=_DEFAULTS.damping_wrist, ge=0.0)
    gravity_m_s2: float = Field(default=_DEFAULTS.gravity_m_s2, gt=0.0)
    gravity_enabled: bool = _DEFAULTS.gravity_enabled
    constrained_to_plane: bool = _DEFAULTS.constrained_to_plane
    timestep_s: float = Field(
        default=DEFAULT_TIMESTEP_S, ge=MIN_TIMESTEP_S, le=MAX_TIMESTEP_S
    )
    horizon_steps: int = Field(
        default=DEFAULT_HORIZON_STEPS,
        ge=MIN_HORIZON_STEPS,
        le=MAX_HORIZON_STEPS,
        strict=True,
    )


_GROUPS: tuple[tuple[str, str], ...] = (
    ("backend", "Backend & Rollout"),
    ("upper", "Upper Segment (Arms)"),
    ("lower", "Lower Segment (Club)"),
    ("environment", "Swing Plane & Damping"),
)

# (field, control, group, unit, help) in page order.
_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("backend", "select", "backend", None, "Physics backend identifier."),
    ("timestep_s", "number", "backend", "s", "Integration time step."),
    ("horizon_steps", "number", "backend", "steps", "Number of rollout steps."),
    ("arm_length_m", "number", "upper", "m", "Shoulder-to-wrist length."),
    ("arm_mass_kg", "number", "upper", "kg", "Upper segment mass."),
    (
        "arm_com_ratio",
        "slider",
        "upper",
        None,
        "Upper segment COM fraction in (0, 1].",
    ),
    ("shaft_length_m", "number", "lower", "m", "Grip-to-clubhead length."),
    ("shaft_mass_kg", "number", "lower", "kg", "Distributed shaft and grip mass."),
    ("clubhead_mass_kg", "number", "lower", "kg", "Distal clubhead point mass."),
    (
        "shaft_com_ratio",
        "slider",
        "lower",
        None,
        "Shaft COM fraction in (0, 1].",
    ),
    (
        "plane_inclination_deg",
        "slider",
        "environment",
        "deg",
        "Swing-plane tilt from vertical [-90, 90].",
    ),
    (
        "damping_shoulder",
        "number",
        "environment",
        "N*m*s/rad",
        "Viscous damping at the shoulder joint.",
    ),
    (
        "damping_wrist",
        "number",
        "environment",
        "N*m*s/rad",
        "Viscous damping at the wrist joint.",
    ),
    ("gravity_m_s2", "number", "environment", "m/s2", "Gravitational acceleration."),
    ("gravity_enabled", "toggle", "environment", None, "Enable gravitational force."),
    (
        "constrained_to_plane",
        "toggle",
        "environment",
        None,
        "Project gravity onto the swing plane.",
    ),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    ("rollout_traces", "application/json", "kinematics_3d", "Rollout Trajectories"),
    (
        "cross_validation_report",
        "application/json",
        "report_preview",
        "Backend Cross-Validation Report",
    ),
    ("trace_hdf5", "application/x-hdf5", "download", "HDF5 Trace Export"),
)


def _input_schema() -> dict[str, Any]:
    """Build strict JSON Schema with live backend enum from ``available_backends``."""
    return build_strict_input_schema(
        SimulationBackendsToolInputs,
        defaults=SimulationBackendsToolInputs(),
        enums={"backend": _BACKENDS},
    )


def simulation_backends_contract() -> ToolContract:
    """Return the versioned headless contract for ``simulation_backends``."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=_input_schema(),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "DEFAULT_HORIZON_STEPS",
    "DEFAULT_TIMESTEP_S",
    "MAX_HORIZON_STEPS",
    "MAX_TIMESTEP_S",
    "MIN_HORIZON_STEPS",
    "MIN_TIMESTEP_S",
    "TOOL_ID",
    "TOOL_TITLE",
    "SimulationBackendsToolInputs",
    "simulation_backends_contract",
]
