"""Bounded WP4 rollouts on the named flexible golfer (#17956)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import process_time

import numpy as np
from numpy.typing import NDArray

from src.shared.python.grip_contact import BushingParameters
from src.shared.python.motion_matching.full_body_forward_dynamics import (
    ROOT_COORDINATES,
)

from .escalation_ladder import (
    _CPU_LIMITS_S,
    _DEFAULT_GATES,
    RUNG_ORDER,
    LadderReceipt,
    LadderValidationError,
    PassGates,
    RungOutcome,
    _nonnegative,
    evaluate_pass_gates,
    score_ladder,
    torque_metrics,
)
from .flex_contact import DT, FlexContact
from .flex_control import FlexControl
from .flex_plant import NamedFlexPlant

Array = NDArray[np.float64]
_WINDOW = 40  # 10 ms


@dataclass(frozen=True)
class BudgetFailure:
    """Completed evidence only. A truncated rollout cannot pass any gate."""

    rung_history: tuple[RungOutcome, ...]
    timed_out_rung: str
    elapsed_cpu_s: float
    final_status: str = "FAIL"
    winning_rung: None = None


@dataclass
class _Trace:
    error: Array
    drift: Array
    contact: Array
    ff: Array
    fb: Array

    def measure(self, rung: int, span: slice = slice(None)) -> RungOutcome:
        return RungOutcome(
            RUNG_ORDER[rung],
            float(np.sqrt(np.mean(self.error[span] ** 2))),
            float(np.max(self.drift[span])),
            float(np.max(self.contact[span])),
            0.0,  # every step rejects any commanded root effort
            0.0,  # timed across the entire rung by the caller
            *torque_metrics(self.ff[span], self.fb[span]),
        )


def _targets(
    names: tuple[str, ...], reference: dict[str, Array], impact_index: int
) -> tuple[Array, Array, Array]:
    if not isinstance(reference, dict) or set(reference) != set(names):
        raise LadderValidationError("Expected one trace for every named joint")
    for name in names:
        values = reference[name]
        if (
            not isinstance(values, np.ndarray)
            or values.ndim != 1
            or values.dtype.kind not in "iuf"
            or not 3 <= len(values) <= 40001
            or values.shape != reference[names[0]].shape
        ):
            raise LadderValidationError(
                "Expected aligned numeric traces of 3 to 40001 frames"
            )
    if type(impact_index) is not int or not 0 <= impact_index < len(
        reference[names[0]]
    ):
        raise LadderValidationError("Expected an impact frame within the trajectory")
    with np.errstate(over="ignore", invalid="ignore"):
        q = np.column_stack([reference[n] for n in names]).astype(float)
        v = np.gradient(q, DT, axis=0, edge_order=2)
        a = np.gradient(v, DT, axis=0, edge_order=2)
    if not all(np.isfinite(x).all() for x in (q, v, a)):
        raise LadderValidationError(
            "Expected finite positions, velocities and accelerations"
        )
    return q, v, a


def _loss(out: RungOutcome, gates: PassGates) -> float:
    """Prefer a passing candidate, then minimize the largest normalized error."""
    ratios = (
        out.tracking_rms_rad / max(1e-12, gates.max_tracking_rms_rad),
        out.contact_residual_n / max(1e-12, gates.max_contact_residual_n),
        out.energy_drift_j / max(1e-12, gates.max_energy_drift_j),
        out.feedback_ratio / max(1e-12, gates.max_feedback_ratio[2]),
    )
    return max(ratios) if out.tau_ff_rms_nm else np.inf


def run_native_ladder(
    model_bytes: bytes,
    reference: dict[str, Array],
    *,
    impact_index: int,
    limit_nm: float,
    bushing: BushingParameters,
    gates: PassGates = _DEFAULT_GATES,
) -> LadderReceipt | BudgetFailure:
    """Track named SI positions at 4 kHz, escalating only after a measured failure."""
    import mujoco as mj

    limit_nm = _nonnegative(limit_nm)
    if (
        not isinstance(model_bytes, bytes)
        or not isinstance(gates, PassGates)
        or not isinstance(bushing, BushingParameters)
        or not limit_nm
    ):
        raise LadderValidationError(
            "Expected gates, grip parameters and a positive torque cap"
        )
    try:
        p = FlexControl(model_bytes, limit_nm=limit_nm)
    except (ValueError, RecursionError, KeyError, TypeError, OverflowError) as exc:
        raise LadderValidationError("Invalid native model") from exc
    plant = NamedFlexPlant(p)
    contact = FlexContact(p, bushing)
    m, d = p.model, p.data
    names = p.native_coordinate_order
    q, v, a = _targets(names, reference, impact_index)
    n = len(q) - 1
    root = [names.index(j) for j in ROOT_COORDINATES]
    idle = [names.index(j) for j in names if j not in plant.controls]
    angles = m.jnt_dofadr[m.jnt_type == mj.mjtJoint.mjJNT_HINGE]
    m.opt.enableflags |= int(mj.mjtEnableBit.mjENBL_ENERGY)

    def named(row: Array) -> dict[str, float]:
        return dict(zip(names, row, strict=True))

    def energy() -> float:
        mj.mj_energyPos(m, d)
        mj.mj_energyVel(m, d)
        return float(d.energy.sum())

    def replay(rung: int, offsets: Array) -> _Trace:
        mj.mj_resetData(m, d)
        plant.set_state(named(q[0]), named(v[0]))
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        expected = energy()
        trace = _Trace(
            np.empty((n, len(angles))),
            np.empty(n),
            np.empty(n),
            np.empty((n, m.nu)),
            np.empty((n, m.nu)),
        )
        for k in range(n):
            if process_time() >= deadline:
                raise TimeoutError
            target = p.prepare(named(q[k]), named(v[k]), named(a[k]))
            p.drive((k - impact_index) * DT, feedback=rung > 0)
            correction = offsets[k // _WINDOW]
            d.ctrl[:] += correction
            step = contact.step()
            if (
                np.any(d.qfrc_actuator[idle])
                or np.any(d.qfrc_applied)
                or np.any(d.xfrc_applied[m.dof_bodyid[root]])
            ):
                raise LadderValidationError(
                    "Unexpected root, passive or external assistance"
                )
            expected += step.work_j
            trace.error[k] = d.qpos[angles] - q[k + 1, angles]
            trace.drift[k] = abs(energy() - expected)
            trace.contact[k] = abs(step.normal_force_n - target.normal_force_n)
            trace.ff[k] = np.clip(
                target.feedforward_nm + correction, -limit_nm, limit_nm
            )
            trace.fb[k] = d.actuator_force - trace.ff[k]
        return trace

    zeros = np.zeros(((n + _WINDOW - 1) // _WINDOW, m.nu))

    def refine(pd: _Trace) -> RungOutcome:
        failing = [
            i
            for i in range(len(zeros))
            if not evaluate_pass_gates(
                pd.measure(1, slice(i * _WINDOW, (i + 1) * _WINDOW)), gates
            )
        ]
        mean = zeros[failing]
        sigma = np.full_like(mean, limit_nm * 0.05)
        rng = np.random.default_rng(17956)
        best = replay(2, zeros).measure(2)
        for _ in range(2):
            population = rng.normal(mean, sigma, size=(4, *mean.shape))
            scores = []
            for candidate in population:
                delta = zeros.copy()
                delta[failing] = candidate
                result = replay(2, delta).measure(2)
                if evaluate_pass_gates(result, gates):
                    return result
                scores.append(_loss(result, gates))
                if not evaluate_pass_gates(best, gates) and scores[-1] < _loss(
                    best, gates
                ):
                    best = result
            elite = population[np.argsort(scores)[:2]]
            mean, sigma = elite.mean(axis=0), elite.std(axis=0)
        return best

    history: list[RungOutcome] = []
    for rung in range(3):
        start = process_time()
        deadline = start + _CPU_LIMITS_S[rung]
        try:
            if rung < 2:
                trace = replay(rung, zeros)
                outcome = trace.measure(rung)
            else:
                outcome = refine(trace)
        except TimeoutError:
            return BudgetFailure(
                tuple(history), RUNG_ORDER[rung], process_time() - start
            )
        elapsed = process_time() - start
        if elapsed > _CPU_LIMITS_S[rung]:
            return BudgetFailure(tuple(history), RUNG_ORDER[rung], elapsed)
        history.append(replace(outcome, elapsed_cpu_s=elapsed))
        if evaluate_pass_gates(history[-1], gates):
            break
    return score_ladder(tuple(history), gates)
