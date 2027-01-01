"""Independent open-loop RK4 replay verifier for Stage 1 anchors (#14918).

Replays an :class:`AdmittedAnchor` strictly from x(t0) = (q0, v0) under the
feedforward tau(t), lambda(t) with zero feedback gains and zero state resets,
runs the rollout twice to prove bitwise repeatability, then gates the
trajectory defect against the preserved replay bounds. Feedback leakage,
mid-rollout resets, non-repeatable dynamics, or defect-bound breaches fail
closed with :class:`ReplayVerificationError` -- never a silent gate downgrade.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from src.shared.python.contracts import ContractViolationError, ensure

from .anchor_contract import AdmittedAnchor, _as_float64, _pre

DEFAULT_EPS_Q = 2.5e-3  # rad or m: RK4-vs-anchor position defect ceiling
DEFAULT_EPS_V = 2.5e-2  # rad/s or m/s: RK4-vs-anchor velocity defect ceiling
DEFAULT_EPS_Q_TERMINAL = 1.5e-3  # terminal-phase (t >= 0.85 t_end) ceiling
TERMINAL_FRACTION = 0.85

DynamicsRhs = Callable[
    [float, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]


class ReplayVerificationError(ValueError):
    """Open-loop replay isolation, determinism, or defect bound violated."""


_ERR = ReplayVerificationError


@dataclass(frozen=True, slots=True)
class ReplayReport:
    """Evidence record of one deterministic open-loop RK4 replay."""

    q_replay: np.ndarray
    v_replay: np.ndarray
    max_q_defect: float
    max_v_defect: float
    terminal_q_defect: float
    qualified: bool


def _feedforward(arr: np.ndarray, k: int, frac: float) -> np.ndarray:
    return arr[k] + (arr[k + 1] - arr[k]) * frac


def _terminal_phase_mask(t: np.ndarray) -> np.ndarray:
    """Terminal window: the last (1 - TERMINAL_FRACTION) of the [t0, t_end] span."""
    t0, t_end = float(t[0]), float(t[-1])
    return t >= t0 + TERMINAL_FRACTION * (t_end - t0)


def _rk4_step(
    t: np.ndarray,
    tau: np.ndarray,
    lam: np.ndarray,
    dynamics: DynamicsRhs,
    k: int,
    q0: np.ndarray,
    v0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    t0 = float(t[k])
    h = float(t[k + 1] - t[k])

    def deriv(
        t_val: float, qs: np.ndarray, vs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        frac = (t_val - t0) / h
        qd, vd = dynamics(
            t_val, qs, vs, _feedforward(tau, k, frac), _feedforward(lam, k, frac)
        )
        qd = _as_float64("qdot", qd)
        vd = _as_float64("vdot", vd)
        _pre(
            qd.shape == qs.shape and vd.shape == vs.shape,
            "dynamics returned inconsistent derivative shapes",
            _ERR,
        )
        return qd, vd

    k1q, k1v = deriv(t0, q0, v0)
    k2q, k2v = deriv(t0 + 0.5 * h, q0 + 0.5 * h * k1q, v0 + 0.5 * h * k1v)
    k3q, k3v = deriv(t0 + 0.5 * h, q0 + 0.5 * h * k2q, v0 + 0.5 * h * k2v)
    k4q, k4v = deriv(t0 + h, q0 + h * k3q, v0 + h * k3v)
    sixth = h / 6.0
    return (
        q0 + sixth * (k1q + 2.0 * k2q + 2.0 * k3q + k4q),
        v0 + sixth * (k1v + 2.0 * k2v + 2.0 * k3v + k4v),
    )


def _rollout(
    anchor: AdmittedAnchor, dynamics: DynamicsRhs
) -> tuple[np.ndarray, np.ndarray]:
    """One open-loop RK4 rollout from x(t0); returns (q_replay, v_replay)."""
    t = anchor.t_s
    q_replay = np.array(anchor.q, dtype=np.float64, copy=True)
    v_replay = np.array(anchor.v, dtype=np.float64, copy=True)
    for k in range(len(t) - 1):
        q_replay[k + 1], v_replay[k + 1] = _rk4_step(
            t, anchor.tau, anchor.lam, dynamics, k, q_replay[k], v_replay[k]
        )
    return q_replay, v_replay


def verify_independent_open_loop_replay(
    anchor: AdmittedAnchor,
    dynamics: DynamicsRhs,
    *,
    kp_gains: Any = None,
    kd_gains: Any = None,
    state_reset_count: int = 0,
    eps_q: float = DEFAULT_EPS_Q,
    eps_v: float = DEFAULT_EPS_V,
    eps_q_terminal: float = DEFAULT_EPS_Q_TERMINAL,
) -> ReplayReport:
    """RK4-replay the anchor open-loop and verify isolation plus defect bounds."""
    for name, gains in (("kp_gains", kp_gains), ("kd_gains", kd_gains)):
        if gains is not None:
            _pre(
                bool(np.all(_as_float64(name, gains) == 0.0)),
                f"{name}: feedback leakage into open-loop replay",
                _ERR,
            )
    _pre(
        isinstance(state_reset_count, int)
        and not isinstance(state_reset_count, (bool, np.bool_))
        and state_reset_count == 0,
        "open-loop replay forbids mid-rollout state resets",
        _ERR,
    )
    t, q, v = anchor.t_s, anchor.q, anchor.v
    q_replay, v_replay = _rollout(anchor, dynamics)
    q_again, v_again = _rollout(anchor, dynamics)
    _pre(
        bool(np.array_equal(q_replay, q_again) and np.array_equal(v_replay, v_again)),
        "open-loop replay is not bitwise repeatable across identical runs",
        _ERR,
    )
    max_q_defect = float(np.max(np.abs(q_replay - q)))
    max_v_defect = float(np.max(np.abs(v_replay - v)))
    terminal = _terminal_phase_mask(t)
    terminal_q_defect = float(np.max(np.abs(q_replay[terminal] - q[terminal])))
    for ok, msg in (
        (
            max_q_defect <= eps_q,
            f"replay position defect {max_q_defect:g} exceeds {eps_q:g}",
        ),
        (
            max_v_defect <= eps_v,
            f"replay velocity defect {max_v_defect:g} exceeds {eps_v:g}",
        ),
        (
            terminal_q_defect <= eps_q_terminal,
            f"terminal-phase defect {terminal_q_defect:g} exceeds {eps_q_terminal:g}",
        ),
    ):
        _pre(bool(ok), msg, _ERR)
    try:
        ensure(
            bool(np.all(np.isfinite(q_replay)) and np.all(np.isfinite(v_replay))),
            "replay produced non-finite state",
        )
    except ContractViolationError as exc:
        raise ReplayVerificationError(str(exc)) from exc
    return ReplayReport(
        q_replay=q_replay,
        v_replay=v_replay,
        max_q_defect=max_q_defect,
        max_v_defect=max_v_defect,
        terminal_q_defect=terminal_q_defect,
        qualified=True,
    )
