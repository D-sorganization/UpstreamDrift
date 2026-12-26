"""Headless versioned tool contract for the Swing Optimizer tile (Refs #17252).

Defines ``swing_optimizer_contract()`` without importing PyQt6, OpenCV, or
heavy optimization backends at module import time. Bounds and enum options
track ``src.shared.python.optimization._swing_models`` and the registered
solver names in ``swing_optimizer``.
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

ShaftFlex = Literal["ladies", "senior", "regular", "stiff", "x-stiff"]
KickPoint = Literal["low", "mid", "high"]
SolverName = Literal[
    "SLSQP",
    "L-BFGS-B",
    "trust-constr",
    "scipy",
    "casadi-multiple-shooting",
    "crocoddyl",
    "bioptim",
]

ObjectiveName = Literal[
    "clubhead_velocity",
    "ball_distance",
    "accuracy",
    "energy_efficiency",
    "injury_risk",
    "consistency",
]
ConstraintName = Literal[
    "joint_limits",
    "torque_limits",
    "velocity_limits",
    "contact_constraints",
    "kinematic_chain",
]


def _default_objectives() -> list[ObjectiveName]:
    return ["clubhead_velocity", "injury_risk"]


def _default_constraints() -> list[ConstraintName]:
    return ["joint_limits", "torque_limits"]


OBJECTIVE_OPTIONS: tuple[str, ...] = tuple(o.value for o in OptimizationObjective)
CONSTRAINT_OPTIONS: tuple[str, ...] = tuple(c.value for c in OptimizationConstraint)


class SwingOptimizerToolInputs(BaseModel):
    """Flat, JSON-Schema-ready inputs for multi-objective swing optimization."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    # Golfer anthropometry & strength
    height: float = Field(default=1.75, gt=0.5, le=2.5)
    mass: float = Field(default=75.0, gt=20.0, le=250.0)
    arm_length: float = Field(default=0.60, gt=0.2, le=1.2)
    trunk_length: float = Field(default=0.50, gt=0.2, le=1.0)
    flexibility_factor: float = Field(default=1.0, ge=0.2, le=2.0)

    # Club specification
    total_length: float = Field(default=1.15, gt=0.5, le=1.5)
    shaft_length: float = Field(default=1.05, gt=0.4, le=1.4)
    head_mass: float = Field(default=0.20, gt=0.05, le=0.6)
    shaft_mass: float = Field(default=0.07, gt=0.02, le=0.3)
    grip_mass: float = Field(default=0.05, gt=0.01, le=0.2)
    shaft_flex: ShaftFlex = "regular"
    kick_point: KickPoint = "mid"
    loft_angle: float = Field(default=10.5, ge=0.0, le=70.0)
    face_angle: float = Field(default=0.0, ge=-15.0, le=15.0)
    lie_angle: float = Field(default=56.0, ge=40.0, le=80.0)

    # Problem & solver configuration
    objectives: list[ObjectiveName] = Field(
        default_factory=_default_objectives,
        min_length=1,
    )
    constraints: list[ConstraintName] = Field(
        default_factory=_default_constraints,
    )
    n_nodes: int = Field(default=50, ge=2, le=500, strict=True)
    swing_duration: float = Field(default=1.2, gt=0.1, le=5.0)
    backswing_fraction: float = Field(default=0.4, gt=0.05, lt=0.95)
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
    ("shaft_flex", "select", "club", None, "Nominal shaft flex class."),
    ("kick_point", "select", "club", None, "Shaft bend/kick point profile."),
    ("loft_angle", "number", "club", "deg", "Static clubface loft angle."),
    ("face_angle", "number", "club", "deg", "Static clubface angle."),
    ("lie_angle", "number", "club", "deg", "Static club lie angle."),
    ("objectives", "select", "solver", None, "Active optimization objectives."),
    ("constraints", "select", "solver", None, "Enforced problem constraints."),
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
        shaft_flex=parsed.shaft_flex,
        kick_point=parsed.kick_point,
        loft_angle=parsed.loft_angle,
        face_angle=parsed.face_angle,
        lie_angle=parsed.lie_angle,
    )
    default_weights = {
        OptimizationObjective.CLUBHEAD_VELOCITY: 1.0,
        OptimizationObjective.INJURY_RISK: 0.3,
    }
    objectives = {
        OptimizationObjective(name): default_weights.get(
            OptimizationObjective(name), 1.0
        )
        for name in parsed.objectives
    }
    constraints = [OptimizationConstraint(name) for name in parsed.constraints]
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
    "CONSTRAINT_OPTIONS",
    "OBJECTIVE_OPTIONS",
    "SwingOptimizerToolInputs",
    "TOOL_ID",
    "TOOL_TITLE",
    "build_optimizer_models",
    "swing_optimizer_contract",
]
