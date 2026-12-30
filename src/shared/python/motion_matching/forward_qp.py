"""Opt-in receding-horizon torque retuning with measured state checks (#17924)."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog

from src.shared.python.loop_nullspace.qp_core import QPConstraints, solve_qp
from src.shared.python.loop_nullspace.solvers import SolveStatus

Array = NDArray[np.float64]


@dataclass(frozen=True)
class QPStep:
    """One local forward prediction q_next = drift + response @ active_nm.

    The caller refreshes the prediction and signed strength bounds from
    measured state before every step. Columns follow names throughout.
    """

    names: tuple[str, ...]
    phase: str
    drift: Array
    response: Array
    task: Array
    target: Array
    rom: Array
    torque: Array

    def validate(self) -> None:
        n = len(self.names)
        if (
            not n
            or len(set(self.names)) != n
            or any(not name.strip() for name in self.names)
            or not self.phase.strip()
        ):
            raise ValueError("expected unique joints and a phase")
        m = self.target.size
        if not m or any(
            a.dtype.kind not in "iuf" or a.shape != shape or not np.isfinite(a).all()
            for a, shape in (
                (self.drift, (n,)),
                (self.response, (n, n)),
                (self.task, (m, n)),
                (self.target, (m,)),
                (self.rom, (n, 2)),
                (self.torque, (n, 2)),
            )
        ):
            raise ValueError("expected finite aligned prediction, task and bounds")
        if any(np.any(b[:, 0] > b[:, 1]) for b in (self.rom, self.torque)):
            raise ValueError("reversed hard limits")

    def box(self) -> list[tuple[float, float]]:
        return [(float(lo), float(hi)) for lo, hi in self.torque]

    def infeasible(self, index: int) -> ValueError:
        return ValueError(
            f"infeasible at joint {self.names[index]}, phase {self.phase}"
        )

    def check(self, values: Array, limits: Array) -> None:
        if values.shape != self.drift.shape or not np.isfinite(values).all():
            raise ValueError("missing or nonfinite rollout data")
        bad = np.flatnonzero((values < limits[:, 0]) | (values > limits[:, 1]))
        if bad.size:
            raise self.infeasible(int(bad[0]))


@dataclass(frozen=True)
class QPRollout:
    """One row per completed forward step, with copied post-step states."""

    active_nm: Array
    measured: Array


def _diagnose(step: QPStep, lo: Array, hi: Array) -> None:
    """Identify the first infeasible prefix of ROM rows under all torque caps."""
    for end in range(1, len(step.names) + 1):
        matrix = step.response[:end]
        result = linprog(
            np.zeros(len(step.names)),
            A_ub=np.vstack((matrix, -matrix)),
            b_ub=np.r_[hi[:end], -lo[:end]],
            bounds=step.box(),
        )
        if result.status == 2:
            raise step.infeasible(end - 1)
        if not result.success:
            raise RuntimeError("ROM feasibility could not be established")


def _solve(step: QPStep, previous: Array, penalty: float) -> Array:
    # Eliminate the unrestricted tracking residual analytically.
    a = step.task @ step.response
    b = step.target - step.task @ step.drift
    h = a.T @ a + penalty * np.eye(len(previous))
    g = a.T @ b + penalty * previous
    scale = max(float(np.abs(h).max()), float(np.abs(g).max()))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("invalid QP scale")
    h, g = h / scale, g / scale
    lo, hi = step.rom.T - step.drift

    # Convex QP: minimise 0.5 u^T h u - g^T u as P=h, c=-g through the
    # shared conic core (NSX-24), with ROM rows as a two-sided row set.
    result = solve_qp(
        h,
        -g,
        QPConstraints(
            A_ub=np.vstack((step.response, -step.response)),
            b_ub=np.r_[hi, -lo],
            lo=step.torque[:, 0],
            hi=step.torque[:, 1],
        ),
    )
    if result.status is not SolveStatus.OPTIMAL or result.x is None:
        _diagnose(step, lo, hi)
        raise RuntimeError(f"QP failed at {step.phase}: {result.status.value}")
    u = np.asarray(result.x, dtype=float)
    step.check(u, step.torque)
    step.check(step.drift + step.response @ u, step.rom)
    return u


def _snapshot(values: Array) -> Array:
    """Copy real simulator data before the next step can mutate its buffer."""
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf":
        raise ValueError("expected real numeric joint data")
    return raw.astype(float, copy=True)


def retune_rollout(
    steps: Iterable[QPStep],
    *,
    initial_nm: Array,
    dt_s: float,
    rate_weight: float,
    advance: Callable[[Array], Array],
) -> QPRollout:
    """Solve each step and advance a private forward simulator exactly once.

    Supply a lazy sequence from the simulator. Advance takes active joint
    moments and returns measured hinge positions. Discard the simulator if
    any exception occurs. Partial results are never returned.
    """
    if not np.isfinite([dt_s, rate_weight]).all() or dt_s <= 0 or rate_weight <= 0:
        raise ValueError("positive finite timestep and torque-rate cost required")
    penalty = rate_weight / dt_s / dt_s
    if not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("unrepresentable rate penalty")
    previous = _snapshot(initial_nm)
    names = None
    controls = []
    measured = []
    for step in steps:
        step.validate()
        if names is None:
            names = step.names
        if (
            step.names != names
            or previous.shape != step.drift.shape
            or not np.isfinite(previous).all()
        ):
            raise ValueError("joint order or initial effort mismatch")
        previous = _solve(step, previous, penalty)
        actual = _snapshot(advance(previous.copy()))
        step.check(actual, step.rom)
        controls.append(previous)
        measured.append(actual)
    if not controls:
        raise ValueError("expected a nonempty forward trajectory")
    return QPRollout(np.stack(controls), np.stack(measured))
