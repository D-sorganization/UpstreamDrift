"""Headless versioned tool contract for the Swing Optimizer tile (Refs #17252).

Defines ``swing_optimizer_contract()`` without importing PyQt6, OpenCV, or
heavy optimization backends at module import time. Defaults come from
``_swing_models``. Only inputs that change the optimization are offered: the
objectives that ``compute_objective`` scores, the constraints that
``build_constraints`` adds, and the solvers that can honor them. The joint
limits bound every solve, so they are not a choice.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.shared.python.optimization._swing_models import (
    ClubModel,
    GolferModel,
    OptimizationConfig,
    OptimizationConstraint,
    OptimizationObjective,
)
from src.shared.python.tool_contract import (
    ControlKind,
    ResultViewer,
    ToolContract,
    build_result_hints,
    build_ui_hints,
)

TOOL_ID = "swing_optimizer"
TOOL_TITLE = "Swing Optimizer"

SolverName = Literal[
    "SLSQP",
    "trust-constr",
    "casadi-multiple-shooting",
    "crocoddyl",
    "bioptim",
]

ObjectiveName = Literal["clubhead_velocity", "energy_efficiency", "injury_risk"]
ConstraintName = Literal["torque_limits", "kinematic_chain"]

_CONFIG = OptimizationConfig()


class SwingOptimizerToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for multi-objective swing optimization."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    # Golfer anthropometry & strength
    height: float = Field(default=1.75, ge=0.5, le=2.5)
    mass: float = Field(default=75.0, ge=20.0, le=250.0)
    arm_length: float = Field(default=0.60, ge=0.2, le=1.2)
    trunk_length: float = Field(default=0.50, ge=0.2, le=1.0)
    flexibility_factor: float = Field(default=1.0, ge=0.2, le=2.0)

    # Club specification
    total_length: float = Field(default=1.15, ge=0.5, le=1.5)
    shaft_length: float = Field(default=1.05, ge=0.4, le=1.4)
    head_mass: float = Field(default=0.20, ge=0.05, le=0.6)
    shaft_mass: float = Field(default=0.07, ge=0.02, le=0.3)
    grip_mass: float = Field(default=0.05, ge=0.01, le=0.2)
    loft_angle: float = Field(default=10.5, ge=0.0, le=70.0)

    # Problem & solver configuration
    # Lists need a literal default: a default_factory is left out of the schema,
    # and the web page then submits an empty selection.
    objectives: list[ObjectiveName] = Field(
        default=["clubhead_velocity", "injury_risk"],
        min_length=1,
        json_schema_extra={"uniqueItems": True},
    )
    constraints: list[ConstraintName] = Field(
        default=["torque_limits"],
        json_schema_extra={"uniqueItems": True},
    )
    n_nodes: int = Field(default=50, ge=2, le=500, strict=True)
    swing_duration: float = Field(default=1.2, ge=0.1, le=5.0)
    backswing_fraction: float = Field(default=0.4, ge=0.05, le=0.95)
    max_iterations: int = Field(default=500, ge=1, le=5000, strict=True)
    tolerance: float = Field(default=1e-6, gt=0.0, le=1e-1)
    solver: SolverName = "SLSQP"


_GROUPS: tuple[tuple[str, str], ...] = (
    ("golfer", "Golfer Model"),
    ("club", "Club Model"),
    ("solver", "Optimization & Solver"),
)

_FIELDS: tuple[tuple[str, ControlKind, str, str | None, str], ...] = (
    ("height", "number", "golfer", "m", "Standing golfer height."),
    ("mass", "number", "golfer", "kg", "Total golfer body mass."),
    ("arm_length", "number", "golfer", "m", "Effective arm segment length."),
    ("trunk_length", "number", "golfer", "m", "Effective trunk segment length."),
    ("flexibility_factor", "slider", "golfer", None, "Joint ROM scaling factor."),
    ("total_length", "number", "club", "m", "Total club length."),
    ("shaft_length", "number", "club", "m", "Shaft length excluding head/grip."),
    ("head_mass", "number", "club", "kg", "Clubhead mass."),
    ("shaft_mass", "number", "club", "kg", "Shaft mass."),
    ("grip_mass", "number", "club", "kg", "Grip mass."),
    ("loft_angle", "number", "club", "deg", "Static clubface loft angle."),
    ("objectives", "select", "solver", None, "Active optimization objectives."),
    ("constraints", "select", "solver", None, "Constraints besides joint limits."),
    ("n_nodes", "number", "solver", None, "Collocation node count (>= 2)."),
    ("swing_duration", "number", "solver", "s", "Total swing duration."),
    ("backswing_fraction", "slider", "solver", None, "Fraction spent in backswing."),
    ("max_iterations", "number", "solver", None, "Maximum optimizer iterations."),
    ("tolerance", "number", "solver", None, "Convergence tolerance."),
    ("solver", "select", "solver", None, "Optimization backend or SciPy method."),
)

_RESULTS: tuple[tuple[str, str, ResultViewer, str], ...] = (
    (
        "trajectory_3d",
        "application/json",
        "kinematics_3d",
        "Optimized Swing Trajectory",
    ),
    ("metrics", "application/json", "report_preview", "Performance & Injury Metrics"),
    ("solution_bundle", "application/json", "download", "Optimization Result JSON"),
)


def build_optimizer_models(
    values: Mapping[str, Any] | SwingOptimizerToolInputs,
) -> tuple[GolferModel, ClubModel, OptimizationConfig]:
    """Validate flat tool inputs and build real optimizer domain dataclasses."""
    parsed = (
        values
        if isinstance(values, SwingOptimizerToolInputs)
        else SwingOptimizerToolInputs.model_validate(values)
    )
    golfer = GolferModel(
        height=parsed.height,
        mass=parsed.mass,
        arm_length=parsed.arm_length,
        trunk_length=parsed.trunk_length,
        flexibility_factor=parsed.flexibility_factor,
    )
    club = ClubModel(
        total_length=parsed.total_length,
        shaft_length=parsed.shaft_length,
        head_mass=parsed.head_mass,
        shaft_mass=parsed.shaft_mass,
        grip_mass=parsed.grip_mass,
        loft_angle=parsed.loft_angle,
    )
    chosen = [OptimizationObjective(name) for name in parsed.objectives]
    objectives = {name: _CONFIG.objectives.get(name, 1.0) for name in chosen}
    constraints = [
        OptimizationConstraint.JOINT_LIMITS,
        *(OptimizationConstraint(name) for name in parsed.constraints),
    ]
    config = OptimizationConfig(
        objectives=objectives,
        constraints=constraints,
        n_nodes=parsed.n_nodes,
        swing_duration=parsed.swing_duration,
        backswing_fraction=parsed.backswing_fraction,
        max_iterations=parsed.max_iterations,
        tolerance=parsed.tolerance,
        solver=parsed.solver,
    )
    return golfer, club, config


def swing_optimizer_contract() -> ToolContract:
    """Return the version-1 headless contract for the ``swing_optimizer`` tile."""
    return ToolContract(
        schema_version=1,
        tool_id=TOOL_ID,
        title=TOOL_TITLE,
        input_schema=SwingOptimizerToolInputs.model_json_schema(),
        ui_hints=build_ui_hints(_GROUPS, _FIELDS),
        results=build_result_hints(_RESULTS),
    )


__all__ = [
    "SwingOptimizerToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "build_optimizer_models",
    "swing_optimizer_contract",
]
