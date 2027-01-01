"""Pelvis target-line motion and model-derived balance evidence (#17884)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from src.shared.python.biomechanics.grf_cop_physics import compute_cop_and_free_moment
from src.shared.python.biomechanics.simulation_output import compute_golfer_cog_m
from src.shared.python.loop_nullspace.balance_swing_intervention import (
    BalanceMarginSpec,
    evaluate_cop_support_margin,
)

from .operator_phase import TARGET_LINE, Array, SwingPhases, finite_array, unit_axis
from .swing_family import AchievedParams


def apply_lateral_shift(
    phases: SwingPhases,
    pelvis_m: ArrayLike,
    *,
    lateral_shift_scale: float,
    target_line: ArrayLike = TARGET_LINE,
) -> Array:
    """Scale only the address-relative pelvis excursion along the target line."""
    p = finite_array(pelvis_m, (phases.phase.size, 3))
    scale = float(finite_array(lateral_shift_scale, ()))
    axis = unit_axis(target_line)
    if scale <= 0 or axis[2] != 0:
        raise ValueError("Expected a positive scale and a horizontal target line")
    result = p.copy()
    if scale != 1:
        active = slice(1, phases.impact)
        travel = (p[active] - p[0]) @ axis
        change = (scale - 1) * phases.window()[active] * travel
        result[active] += change[:, None] * axis
        if not np.isfinite(result).all():
            raise ValueError("Lateral shift produced a non-finite pose")
    return result


@dataclass(frozen=True, slots=True)
class FootContact:
    """World-axis foot wrenches about a moving sole origin over horizontal ground.

    Supply one counterclockwise convex support polygon per frame, in world
    XY directions relative to that frame's origin. Forces act on the body.
    """

    origin_m: Array
    force_n: Array
    moment_nm: Array
    support_xy_m: Array
    friction: float


@dataclass(frozen=True, slots=True)
class ShiftEvidence:
    """Model FK and required ground wrench about the whole-body CoM."""

    masses_kg: Array
    segment_com_m: Array
    left: FootContact
    right: FootContact
    required_force_n: Array
    required_moment_nm: Array


@dataclass(frozen=True, slots=True)
class BalanceReport:
    com_m: Array
    force_residual_n: Array
    moment_residual_nm: Array
    metrics: AchievedParams


def _foot(
    foot: FootContact, com: Array, threshold: float, ground_z: float
) -> tuple[Array, Array, float | None, float | None]:
    origin = finite_array(foot.origin_m, com.shape)
    force = finite_array(foot.force_n, com.shape)
    moment = finite_array(foot.moment_nm, com.shape)
    mu = float(finite_array(foot.friction, ()))
    normal = force[:, 2]
    if mu < 0 or np.any(normal < 0):
        raise ValueError("Friction and normal load must be nonnegative")
    friction = mu * normal - np.hypot(force[:, 0], force[:, 1])
    hulls = np.asarray(foot.support_xy_m)
    if hulls.ndim != 3 or hulls.shape[1] < 3:
        raise ValueError("Expected one foot support polygon per frame")
    hulls = finite_array(hulls, (len(com), hulls.shape[1], 2))
    loaded = normal >= threshold
    # Unloaded samples carry no margin, but shear outside the cone is a violation.
    rated = friction[loaded | (friction < 0)]
    margins = []
    if loaded.any():
        # Transport to the ground point below the sole origin: CoP is then local.
        lift = np.zeros_like(force)
        lift[:, 2] = origin[:, 2] - ground_z
        grounded = moment + np.cross(lift, force)
        cop, _ = compute_cop_and_free_moment(
            np.column_stack((force[loaded], grounded[loaded]))
        )
        spec = BalanceMarginSpec(0.0, threshold, False)
        loads = zip(normal[loaded], hulls[loaded], strict=True)
        for index, (load, hull) in enumerate(loads):
            margin = evaluate_cop_support_margin(cop[index, :2], load, hull, spec)
            margins.append(margin.signed_margin_m)
    return (
        force,
        moment + np.cross(origin - com, force),
        float(rated.min()) if rated.size else None,
        min(margins, default=None),
    )


def evaluate_balance(
    phases: SwingPhases,
    pelvis_m: ArrayLike,
    *,
    evaluate: Callable[[Array], ShiftEvidence],
    min_loaded_n: float,
    z_ground_m: float = 0.0,
) -> BalanceReport:
    """Recompute FK on shifted poses and compare actual and required wrenches.

    The model callback supplies synchronized, post-projection segment centers,
    individual contact loads and the net ground demand from inverse dynamics.
    No contact is inferred from a kinematic CoM projection.

    ``z_ground_m`` is the finite world height of the ground plane on which each
    CoP is solved. A margin is ``None`` when no sample can support it.
    """
    threshold = float(finite_array(min_loaded_n, ()))
    if threshold <= 0:
        raise ValueError("CoP needs a positive normal-load threshold")
    ground_z = float(finite_array(z_ground_m, ()))
    n = phases.phase.size
    evidence = evaluate(finite_array(pelvis_m, (n, 3)).copy())
    count = np.size(evidence.masses_kg)
    masses = finite_array(evidence.masses_kg, (count,))
    if count == 0 or np.any(masses <= 0):
        raise ValueError("Expected positive body segment masses")
    segments = finite_array(evidence.segment_com_m, (n, count, 3))
    weights = masses.tolist()
    com = finite_array(
        [compute_golfer_cog_m(weights, row.tolist()) for row in segments], (n, 3)
    )
    left, lm, lf, lc = _foot(evidence.left, com, threshold, ground_z)
    right, rm, rf, rc = _foot(evidence.right, com, threshold, ground_z)
    force = left + right - finite_array(evidence.required_force_n, com.shape)
    moment = lm + rm - finite_array(evidence.required_moment_nm, com.shape)
    return BalanceReport(
        com,
        force,
        moment,
        AchievedParams(
            min_friction_margin_n=min(
                (f for f in (lf, rf) if f is not None), default=None
            ),
            min_left_cop_margin_m=lc,
            min_right_cop_margin_m=rc,
            max_force_residual_n=float(np.linalg.norm(force, axis=1).max()),
            max_moment_residual_nm=float(np.linalg.norm(moment, axis=1).max()),
        ),
    )
