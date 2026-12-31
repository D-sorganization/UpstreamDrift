"""Bridge simulator wrench histories to ``loop_nullspace`` allocation (#18080).

Only the net club wrench is identifiable without grip sensors, so the split is a
representative, not a measurement: ``x = x_p + N z`` with ``x_p`` half the net
wrench per hand, ``N = [I; -I]`` at the club origin.  ``z_up_rh``, SI units.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

WRENCH_CONSERVATION_TOL = 1e-6  # relative to max(1, peak |net wrench|)
EXTREMA_TOL = 1e-6  # relative to max(1, |bound|)


class LoopNullspaceAdapterError(ValueError):
    """Typed refusal; ``code`` is machine-readable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class AdapterValidationError(LoopNullspaceAdapterError):
    """A request value is malformed."""


class ExtremaContractError(LoopNullspaceAdapterError):
    """The required component extrema are absent or inconsistent."""


class AllocationInvariantError(LoopNullspaceAdapterError):
    """A claimed-feasible solve breaks closure or the extrema."""


class SolverUnavailable(RuntimeError):
    """Clarabel is missing; there is deliberately no least-squares fallback."""

    code = "SOLVER_UNAVAILABLE"


def _array(value: Any, name: str) -> np.ndarray:
    """Read-only float64 copy; refuses bool, non-numeric and non-finite data."""
    raw = np.asarray(value)
    if raw.dtype == np.bool_:
        raise AdapterValidationError("BOOL_NOT_ALLOWED", name)
    try:
        arr = np.array(
            raw.astype(float, casting="same_kind") if raw.dtype.kind != "O" else raw,
            dtype=np.float64,
        )
    except OverflowError as exc:
        raise AdapterValidationError("NON_FINITE_VALUE", name) from exc
    except (TypeError, ValueError) as exc:
        raise AdapterValidationError("WRONG_TYPE", name) from exc
    if not np.all(np.isfinite(arr)):
        raise AdapterValidationError("NON_FINITE_VALUE", name)
    arr.setflags(write=False)
    return arr


def _scalar(value: Any, name: str, *, positive: bool = False) -> float:
    arr = _array(value, name)
    if arr.ndim != 0:
        raise AdapterValidationError("WRONG_TYPE", f"{name} must be a scalar")
    out = float(arr)
    if out < 0.0 or (positive and out == 0.0):
        raise AdapterValidationError("OUT_OF_RANGE", f"{name}={out}")
    return out


def _require_shape(arr: np.ndarray, name: str, *shapes: tuple[int, ...]) -> None:
    if arr.shape not in shapes:
        raise AdapterValidationError(
            "SHAPE_MISMATCH", f"{name} has shape {arr.shape}, expected {shapes}"
        )


@dataclass(frozen=True, slots=True)
class ComponentExtrema:
    """Bounds ordered ``[lead Fx..Tz, trail Fx..Tz]``, ``(12,)`` or ``(T, 12)``."""

    min_bounds: np.ndarray
    max_bounds: np.ndarray
    component_names: tuple[str, ...]

    def __post_init__(self) -> None:
        low = _array(self.min_bounds, "min_bounds")
        high = _array(self.max_bounds, "max_bounds")
        names = tuple(self.component_names)
        if not low.size or not high.size or len(names) != 12 or not all(names):
            raise ExtremaContractError("MISSING_COMPONENT_EXTREMA", "empty extrema")
        if low.shape != high.shape or low.ndim > 2 or low.shape[-1:] != (12,):
            raise ExtremaContractError("EXTREMA_SHAPE", f"{low.shape}, {high.shape}")
        if np.any(low > high):
            raise ExtremaContractError("INVERTED_EXTREMA_BOUNDS", "min > max")
        object.__setattr__(self, "min_bounds", low)
        object.__setattr__(self, "max_bounds", high)
        object.__setattr__(self, "component_names", names)


@dataclass(frozen=True, slots=True)
class TrajectoryAllocationRequest:
    """One simulated trajectory to split between the hands."""

    timestamps_s: np.ndarray
    net_club_wrenches: np.ndarray
    component_extrema: ComponentExtrema
    capacity_weights: np.ndarray
    smoothness_weight: float
    friction_mu: float
    grip_couple_max_nm: float
    grip_normals: np.ndarray | None = None
    frame_id: str = "z_up_rh"
    units: str = "SI"

    def __post_init__(self) -> None:
        if not isinstance(self.component_extrema, ComponentExtrema):
            raise ExtremaContractError("MISSING_COMPONENT_EXTREMA", "required")
        if (self.frame_id, self.units) != ("z_up_rh", "SI"):
            raise AdapterValidationError("INVALID_FRAME_OR_UNITS", "z_up_rh, SI only")
        times = _array(self.timestamps_s, "timestamps_s")
        net = _array(self.net_club_wrenches, "net_club_wrenches")
        if times.ndim != 1 or times.size < 2 or np.any(np.diff(times) <= 0.0):
            raise AdapterValidationError("SHAPE_MISMATCH", "timestamps_s must increase")
        _require_shape(net, "net_club_wrenches", (times.size, 6))
        weights = _array(self.capacity_weights, "capacity_weights")
        _require_shape(weights, "capacity_weights", (12,))
        if np.any(weights <= 0.0):
            raise AdapterValidationError("OUT_OF_RANGE", "capacity_weights must be > 0")
        _require_shape(
            self.component_extrema.min_bounds, "extrema", (12,), (times.size, 12)
        )
        if self.grip_normals is not None:
            normals = _array(self.grip_normals, "grip_normals")
            _require_shape(normals, "grip_normals", (2, 3))
            if not np.allclose(np.linalg.norm(normals, axis=1), 1.0, rtol=1e-9):
                raise AdapterValidationError("OUT_OF_RANGE", "grip_normals not unit")
            object.__setattr__(self, "grip_normals", normals)
        object.__setattr__(self, "timestamps_s", times)
        object.__setattr__(self, "net_club_wrenches", net)
        object.__setattr__(self, "capacity_weights", weights)
        for name in ("smoothness_weight", "friction_mu", "grip_couple_max_nm"):
            value = _scalar(getattr(self, name), name, positive=name == "friction_mu")
            object.__setattr__(self, name, value)


@dataclass(frozen=True, slots=True)
class TrajectoryAllocationResult:
    """Split history; infeasible solves carry empty ``(0, 6)`` wrenches."""

    timestamps_s: np.ndarray
    lead_hand_wrenches: np.ndarray
    trail_hand_wrenches: np.ndarray
    component_extrema: ComponentExtrema
    max_conservation_residual: float
    tau_dot_l2_sq: float
    feasible: bool
    solver_status: str
    diagnostics: Mapping[str, object] = field(default_factory=dict)


def build_allocation_request_from_simulator(
    sim_output: Mapping[str, Any],
    *,
    component_extrema: ComponentExtrema,
    **settings: Any,
) -> TrajectoryAllocationRequest:
    """Package ``timestamps_s`` and ``net_club_wrenches`` of a simulator output."""
    return TrajectoryAllocationRequest(
        sim_output["timestamps_s"],
        sim_output["net_club_wrenches"],
        component_extrema=component_extrema,
        **settings,
    )


def _frame_set(
    request: TrajectoryAllocationRequest, k: int, low: np.ndarray, high: np.ndarray
) -> Any:
    """The declared family of one frame: extrema rows, friction and couple cones."""
    from src.shared.python.loop_nullspace import decomposition as dec_mod
    from src.shared.python.loop_nullspace.feasible_rows import ConeBlock, FeasibleRow
    from src.shared.python.loop_nullspace.feasible_set import FeasibleSet

    normals = request.grip_normals
    if normals is None:
        raise AdapterValidationError("MISSING_GRIP_NORMALS", "friction cone needs them")
    basis = np.vstack([np.eye(6), -np.eye(6)])
    x_p = np.tile(0.5 * request.net_club_wrenches[k], 2)
    rows = [
        FeasibleRow(
            sign * basis[i],
            float(sign * (bound[i] - x_p[i])),
            f"{name}:{sign}",
            "H-TORQUE-CAPACITY",
            "torque",
        )
        for i, name in enumerate(request.component_extrema.component_names)
        for sign, bound in ((1.0, high), (-1.0, low))
    ]
    cones = []
    identity = np.eye(12)
    for hand, normal in enumerate(normals):
        force = identity[6 * hand : 6 * hand + 3]
        axial = normal @ force
        friction = np.vstack(
            [request.friction_mu * axial, force - np.outer(normal, axial)]
        )
        couple = np.vstack([np.zeros(12), identity[6 * hand + 3 : 6 * hand + 6]])
        limit = np.array([request.grip_couple_max_nm, 0.0, 0.0, 0.0])
        for mat, offset, label, hyp in (
            (friction, np.zeros(4), "friction", "H-FRICTION-CONE"),
            (couple, limit, "couple", "H-GRIP-PRELOAD"),
        ):
            cones.append(
                ConeBlock(-mat @ basis, mat @ x_p + offset, f"hand{hand}:{label}", hyp)
            )
    counts = dec_mod.DimensionAccounting(
        **dict.fromkeys(dec_mod.DimensionAccounting.__dataclass_fields__, 0)
        | {"n": 12, "n_a": 12, "dim_x": 12, "rank_A": 6, "nullity": 6}
    )
    decomposition = dec_mod.Decomposition(
        x_p=x_p,
        N=basis,
        counts=counts,
        singular_values_scaled=np.ones(6),
        condition_number=1.0,
        equality_residual=0.0,
        metric_label="C-METRIC-CAPACITY",
        scales=dec_mod.CharacteristicScales(),
    )
    family = FeasibleSet.from_rows(6, rows, cones)
    return replace(family, decomposition=decomposition)


def _solve_with_loop_nullspace(
    request: TrajectoryAllocationRequest,
) -> dict[str, Any]:
    if importlib.util.find_spec("clarabel") is None:
        raise SolverUnavailable("clarabel is not installed (extra 'loop-nullspace')")
    from src.shared.python.loop_nullspace import allocation as alloc

    shape = (request.timestamps_s.size, 12)
    low = np.broadcast_to(request.component_extrema.min_bounds, shape)
    high = np.broadcast_to(request.component_extrema.max_bounds, shape)
    frames = [_frame_set(request, k, low[k], high[k]) for k in range(shape[0])]
    objective = alloc.ObjectiveSpec(
        request.timestamps_s,
        request.capacity_weights,
        rate_weight=request.smoothness_weight,
    )
    solved = alloc.allocate_trajectory(frames, objective)
    wrenches = np.zeros((0, 12)) if solved.torque is None else solved.torque
    return {
        "lead_hand_wrenches": wrenches[:, :6],
        "trail_hand_wrenches": wrenches[:, 6:],
        "feasible": solved.torque is not None,
        "solver_status": solved.status.name,
        "diagnostics": {k: getattr(solved, k) for k in ("reason", "iterations")},
    }


def _verify(
    request: TrajectoryAllocationRequest, lead: np.ndarray, trail: np.ndarray
) -> float:
    """Recompute closure and extrema from the arrays; never trust the solver."""
    net = request.net_club_wrenches
    _require_shape(lead, "lead_hand_wrenches", net.shape)
    _require_shape(trail, "trail_hand_wrenches", net.shape)
    residual = float(np.max(np.abs(lead + trail - net)))
    if residual > WRENCH_CONSERVATION_TOL * max(1.0, float(np.max(np.abs(net)))):
        raise AllocationInvariantError("WRENCH_CONSERVATION_VIOLATION", f"{residual}")
    both = np.hstack([lead, trail])
    low = request.component_extrema.min_bounds
    high = request.component_extrema.max_bounds
    if np.any(both < low - EXTREMA_TOL * np.maximum(1.0, np.abs(low))) or np.any(
        both > high + EXTREMA_TOL * np.maximum(1.0, np.abs(high))
    ):
        raise AllocationInvariantError("EXTREMA_VIOLATION", "split leaves its bounds")
    return residual


def allocate_motion_trajectory(
    request: TrajectoryAllocationRequest,
    *,
    allocate_fn: Callable[[TrajectoryAllocationRequest], Mapping[str, Any]]
    | None = None,
) -> TrajectoryAllocationResult:
    """Split the net wrench history and re-verify any feasible verdict."""
    raw = (allocate_fn or _solve_with_loop_nullspace)(request)
    feasible = raw["feasible"]
    if not isinstance(feasible, (bool, np.bool_)):
        raise AdapterValidationError("WRONG_TYPE", "feasible must be bool")
    lead = _array(raw["lead_hand_wrenches"], "lead_hand_wrenches")
    trail = _array(raw["trail_hand_wrenches"], "trail_hand_wrenches")
    residual = rate = float("inf")
    if feasible:
        residual = _verify(request, lead, trail)
        step = np.diff(np.hstack([lead, trail]), axis=0)
        rate = float(np.sum((step / np.diff(request.timestamps_s)[:, None]) ** 2))
    return TrajectoryAllocationResult(
        timestamps_s=request.timestamps_s,
        lead_hand_wrenches=lead,
        trail_hand_wrenches=trail,
        component_extrema=request.component_extrema,
        max_conservation_residual=residual,
        tau_dot_l2_sq=rate,
        feasible=bool(feasible),
        solver_status=str(raw["solver_status"]),
        diagnostics=dict(raw.get("diagnostics", {})),
    )
