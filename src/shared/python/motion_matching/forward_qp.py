"""Opt-in receding-horizon torque retuning with measured state checks (#17924)."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog

from src.shared.python.loop_nullspace.qp_core import QPConstraints, solve_qp
from src.shared.python.loop_nullspace.solvers import SolveStatus

Array = NDArray[np.float64]
_PRIMAL_RTOL = 1e-8
_MAX_CONDITION = 1e12


class ForwardQPContractError(ValueError):
    """Prediction or simulator data violate the forward-step contract."""


class ForwardQPTypeError(ForwardQPContractError, TypeError):
    """An input would require unsafe coercion."""


class ForwardQPSolverError(RuntimeError):
    """The solver could not certify a result."""


def _positive(value: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ForwardQPTypeError("expected a real timestep or rate weight")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ForwardQPContractError("scalar outside float64 range") from exc
    if not np.isfinite(number) or number <= 0:
        raise ForwardQPContractError(
            "positive finite timestep and torque-rate cost required"
        )
    return number


def _numeric(a: Array) -> None:
    if not isinstance(a, np.ndarray) or a.dtype.kind not in "iuf":
        raise ForwardQPTypeError("expected a real numeric ndarray")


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
        """Check joint order, dimensions, finite inputs, ordered and supported limits."""
        if (
            not isinstance(self.names, tuple)
            or not all(isinstance(n, str) for n in self.names)
            or not isinstance(self.phase, str)
        ):
            raise ForwardQPTypeError("expected joint names and phase strings")
        n = len(self.names)
        if (
            not n
            or len(set(self.names)) != n
            or any(not name.strip() for name in self.names)
            or not self.phase.strip()
        ):
            raise ForwardQPContractError("expected unique joints and a phase")
        target = self.target
        _numeric(target)
        if target.ndim != 1 or not target.size or not np.isfinite(target).all():
            raise ForwardQPContractError("expected a nonempty finite target vector")
        for a, shape in (
            (self.drift, (n,)),
            (self.response, (n, n)),
            (self.task, (target.size, n)),
            (self.rom, (n, 2)),
            (self.torque, (n, 2)),
        ):
            _numeric(a)
            if a.shape != shape or not np.isfinite(a).all():
                raise ForwardQPContractError("expected aligned finite QP data")
        if any(np.any(b[:, 0] > b[:, 1]) for b in (self.rom, self.torque)):
            raise ForwardQPContractError("reversed hard limits")
        # The relative post-check tolerance is zero at [0, 0] (#18113).
        locked = np.flatnonzero((self.rom == 0).all(axis=1))
        if locked.size:
            raise ForwardQPContractError(
                f"unsupported ROM [0, 0] at joint {self.names[int(locked[0])]}, "
                f"phase {self.phase}"
            )

    def box(self) -> list[tuple[float, float]]:
        """Return signed torque bounds in joint order for the feasibility LP."""
        return [(float(lo), float(hi)) for lo, hi in self.torque]

    def infeasible(self, index: int) -> ValueError:
        """Build the joint and phase diagnostic for a failed constraint."""
        return ForwardQPContractError(
            f"infeasible at joint {self.names[index]}, phase {self.phase}"
        )

    def require_sample(self, values: Array) -> None:
        """Reject samples that are not one finite real number per joint."""
        _numeric(values)
        if values.shape != self.drift.shape or not np.isfinite(values).all():
            raise ForwardQPContractError("missing or nonfinite rollout data")

    def check(self, values: Array, limits: Array) -> None:
        """Reject invalid samples or excursions beyond the relative tolerance."""
        self.require_sample(values)
        _numeric(limits)
        if limits.shape != (len(self.names), 2) or not np.isfinite(limits).all():
            raise ForwardQPContractError("missing or nonfinite rollout data")
        # Convert first: abs() of a signed-integer minimum wraps to a negative.
        limits = limits.astype(float, copy=False)
        tol = _PRIMAL_RTOL * np.max(np.abs(limits), axis=1)
        bad = np.flatnonzero(
            (values < limits[:, 0] - tol) | (values > limits[:, 1] + tol)
        )
        if bad.size:
            raise self.infeasible(int(bad[0]))


@dataclass(frozen=True)
class QPRollout:
    """One row per completed forward step, with copied post-step states."""

    active_nm: Array
    measured: Array


def _frozen_rows(rows: list[Array]) -> Array:
    """Back completed samples with immutable bytes so writes cannot be re-enabled."""
    data = np.stack(rows, dtype=np.float64)
    return np.frombuffer(data.tobytes(), dtype=np.float64).reshape(data.shape)


def _diagnose(step: QPStep, lo: Array, hi: Array) -> None:
    """Identify the first infeasible prefix of ROM rows under all torque caps."""
    for end in range(1, len(step.names) + 1):
        matrix = step.response[:end].astype(float, copy=False)
        result = linprog(
            np.zeros(len(step.names)),
            A_ub=np.vstack((matrix, -matrix)),
            b_ub=np.r_[hi[:end], -lo[:end]],
            bounds=step.box(),
            method="highs-ds",
        )
        if result.status == 2:
            raise step.infeasible(end - 1)
        if not result.success:
            raise ForwardQPSolverError("ROM feasibility could not be established")


def _solve(step: QPStep, previous: Array, penalty: float) -> Array:
    task = step.task.astype(float, copy=False)
    # Convert before any negation: unsigned integers would wrap.
    response = step.response.astype(float, copy=False)
    a = task @ response
    b = step.target - task @ step.drift
    h = a.T @ a + penalty * np.eye(len(previous))
    g = a.T @ b + penalty * previous
    scale = max(float(np.abs(h).max()), float(np.abs(g).max()))
    if not np.isfinite(scale) or scale <= 0:
        raise ForwardQPContractError("invalid QP scale")
    if (
        not np.isfinite(g).all()
        or penalty / scale < np.finfo(float).eps
        or any(np.linalg.cond(matrix) > _MAX_CONDITION for matrix in (h, response))
    ):
        raise ForwardQPContractError("ill-conditioned objective or response")
    h, g = h / scale, g / scale
    lo, hi = step.rom.T.astype(float, copy=False) - step.drift

    result = solve_qp(
        h,
        -g,
        QPConstraints(
            A_ub=np.vstack((response, -response)),
            b_ub=np.r_[hi, -lo],
            lo=step.torque[:, 0],
            hi=step.torque[:, 1],
        ),
    )
    if result.status is not SolveStatus.OPTIMAL or result.x is None:
        _diagnose(step, lo, hi)
        raise ForwardQPSolverError(f"QP failed at {step.phase}: {result.status.value}")
    solved = np.asarray(result.x, dtype=float)
    # Validate before substituting locks, which would hide a bad or missing entry.
    step.require_sample(solved)
    # The solver meets a locked torque (lo == hi) only to roundoff. Return the
    # bound itself; the ROM check below then runs on the effort actually applied.
    cap_lo, cap_hi = step.torque.T.astype(float, copy=False)
    u = np.where(cap_lo == cap_hi, cap_lo, solved)
    step.check(u, step.torque)
    step.check(step.drift + response @ u, step.rom)
    return u


def _snapshot(values: Array) -> Array:
    """Copy real simulator data before the next step can mutate its buffer."""
    _numeric(values)
    return values.astype(float, copy=True)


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
    if not callable(advance):
        raise ForwardQPTypeError("expected a callable simulator")
    try:
        iterator = iter(steps)
    except TypeError as exc:
        raise ForwardQPTypeError("expected iterable steps") from exc
    dt_s, rate_weight = _positive(dt_s), _positive(rate_weight)
    penalty = rate_weight / dt_s / dt_s
    if not np.isfinite(penalty) or penalty <= 0:
        raise ForwardQPContractError("unrepresentable rate penalty")
    previous = _snapshot(initial_nm)
    names = None
    controls = []
    measured = []
    for step in iterator:
        if not isinstance(step, QPStep):
            raise ForwardQPTypeError("expected QPStep")
        step.validate()
        if names is None:
            names = step.names
        if (
            step.names != names
            or previous.shape != step.drift.shape
            or not np.isfinite(previous).all()
        ):
            raise ForwardQPContractError("joint order or initial effort mismatch")
        previous = _solve(step, previous, penalty)
        actual = _snapshot(advance(previous.copy()))
        step.check(actual, step.rom)
        controls.append(previous)
        measured.append(actual)
    if not controls:
        raise ForwardQPContractError("expected a nonempty forward trajectory")
    return QPRollout(_frozen_rows(controls), _frozen_rows(measured))
