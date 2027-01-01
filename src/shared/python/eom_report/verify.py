"""Verification harness and mutation gate for the double-pendulum EOM report (#18302, E1).

The harness fails on a changed mass (cross-formalism mismatch), a flipped
Coriolis sign and a workless error (power balance, velocity homogeneity and
energy rate). Numeric checks run on seeded synthetic parameters and states.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import sympy as sp

from src.shared.python.core.constants import GRAVITY_M_S2

from .tree import EquationSet, PendulumSymbols, canonical

_SEED, _SAMPLES, _TOL = 18302, 8, 1e-9
MASS_TYPO_FACTOR = sp.Rational(11, 10)
WORKLESS_ERROR_COEFF = sp.Rational(1, 2)


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class VerificationReport:
    checks: tuple[Check, ...]

    @property
    def passed(self) -> bool:
        """True when every check passed."""
        return all(check.passed for check in self.checks)

    def failed(self) -> tuple[str, ...]:
        """Names of the checks that failed."""
        return tuple(check.name for check in self.checks if not check.passed)


@dataclass(frozen=True)
class MutationOutcome:
    name: str
    rejected: bool
    failed_checks: tuple[str, ...]


def _symbolic_check(name: str, expressions: Sequence[sp.Expr]) -> Check:
    residuals = [canonical(expr) for expr in expressions]
    if all(residual == 0 for residual in residuals):
        return Check(name, True, "symbolic residual = 0")
    return Check(name, False, f"nonzero symbolic residual: {residuals}")


def _samples(symbols: PendulumSymbols) -> list[dict[sp.Symbol, float]]:
    rng = np.random.default_rng(_SEED)
    out: list[dict[sp.Symbol, float]] = []
    for _ in range(_SAMPLES):
        l1, l2 = (float(v) for v in rng.uniform(0.2, 0.8, 2))
        out.append(
            {
                symbols.q1: float(rng.uniform(-np.pi, np.pi)),
                symbols.q2: float(rng.uniform(-np.pi, np.pi)),
                symbols.qd1: float(rng.uniform(-5, 5)),
                symbols.qd2: float(rng.uniform(-5, 5)),
                symbols.qdd1: float(rng.uniform(-10, 10)),
                symbols.qdd2: float(rng.uniform(-10, 10)),
                symbols.tau1: float(rng.uniform(-10, 10)),
                symbols.tau2: float(rng.uniform(-10, 10)),
                symbols.m1: float(rng.uniform(0.5, 5)),
                symbols.m2: float(rng.uniform(0.5, 3)),
                symbols.l1: l1,
                symbols.l2: l2,
                symbols.lc1: l1 * float(rng.uniform(0.25, 0.75)),
                symbols.lc2: l2 * float(rng.uniform(0.25, 0.75)),
                symbols.i1: float(rng.uniform(0.005, 0.05)),
                symbols.i2: float(rng.uniform(0.005, 0.05)),
                symbols.g: GRAVITY_M_S2,
            }
        )
    return out


def _numeric_checks(eqs: EquationSet) -> list[Check]:
    s, lag = eqs.tree.symbols, eqs.lagrange
    mass, coriolis = lag.mass_matrix, lag.coriolis

    def func(expr: sp.Expr) -> Callable[..., Any]:
        return sp.lambdify(s.arg_order, expr, "numpy")

    matrix_fn, coriolis_fn = func(mass), func(coriolis)
    mass_rate = [func(sp.diff(mass, s.q[k])) for k in range(2)]
    kinetic_q = [func(sp.diff(lag.kinetic, s.q[i])) for i in range(2)]
    momentum = [func(sp.diff(lag.kinetic, s.qd[i])) for i in range(2)]
    potential_q = [func(sp.diff(lag.potential, s.q[i])) for i in range(2)]
    zero_residual = [
        func(lag.residual[i].subs({s.qdd1: 0, s.qdd2: 0, s.tau1: 0, s.tau2: 0}))
        for i in range(2)
    ]
    worst = {
        "sym": 0.0,
        "power": 0.0,
        "power_scale": 1.0,
        "hom": 0.0,
        "hom_scale": 1.0,
        "energy": 0.0,
        "energy_scale": 1.0,
    }
    smallest = float("inf")
    alpha = 2.5
    for point in _samples(s):
        args = [point[symbol] for symbol in s.arg_order]
        m_value = np.asarray(matrix_fn(*args), dtype=float)
        c_value = np.asarray(coriolis_fn(*args), dtype=float).ravel()
        qd = np.array([point[s.qd1], point[s.qd2]])
        worst["sym"] = max(worst["sym"], float(np.max(np.abs(m_value - m_value.T))))
        smallest = min(smallest, float(np.min(np.linalg.eigvalsh(m_value))))
        mdot = qd[0] * np.asarray(mass_rate[0](*args), dtype=float) + qd[
            1
        ] * np.asarray(mass_rate[1](*args), dtype=float)
        power, half_mdot = float(qd @ c_value), float(0.5 * qd @ mdot @ qd)
        worst["power"] = max(worst["power"], abs(power - half_mdot))
        worst["power_scale"] = max(worst["power_scale"], abs(power), abs(half_mdot))
        scaled = list(args)
        for symbol in (s.qd1, s.qd2):
            scaled[s.arg_order.index(symbol)] *= alpha
        c_scaled = np.asarray(coriolis_fn(*scaled), dtype=float).ravel()
        worst["hom"] = max(
            worst["hom"], float(np.max(np.abs(c_scaled - alpha**2 * c_value)))
        )
        worst["hom_scale"] = max(worst["hom_scale"], float(np.max(np.abs(c_scaled))))
        acceleration = -np.linalg.solve(
            m_value, np.array([float(zero_residual[i](*args)) for i in range(2)])
        )
        terms = [
            float(kinetic_q[i](*args)) * qd[i]
            + float(momentum[i](*args)) * acceleration[i]
            + float(potential_q[i](*args)) * qd[i]
            for i in range(2)
        ]
        worst["energy"] = max(worst["energy"], abs(sum(terms)))
        worst["energy_scale"] = max(
            worst["energy_scale"], sum(abs(term) for term in terms)
        )

    def relative(name: str, residual: float, scale: float) -> Check:
        return Check(
            name,
            residual <= _TOL * scale,
            f"max |residual| = {residual:.3e}, scale = {scale:.3e}",
        )

    return [
        Check(
            "mass_matrix_symmetric_positive_definite",
            worst["sym"] <= _TOL and smallest > 0.0,
            f"symmetry error = {worst['sym']:.3e}, smallest eigenvalue = {smallest:.3e}",
        ),
        relative("coriolis_power_balance", worst["power"], worst["power_scale"]),
        relative("coriolis_homogeneity", worst["hom"], worst["hom_scale"]),
        relative("energy_conservation_rate", worst["energy"], worst["energy_scale"]),
    ]


def verify_equations(eqs: EquationSet) -> VerificationReport:
    """Run every symbolic and numeric check on the supplied equation set."""
    s, lag, ne, kane = eqs.tree.symbols, eqs.lagrange, eqs.newton_euler, eqs.kane
    motion_bias = lag.mass_matrix * s.qdd + lag.coriolis + lag.gravity
    checks = [
        _symbolic_check(
            "lagrange_euler_identity",
            [lag.euler_lagrange[i] - lag.residual[i] for i in range(2)],
        ),
        _symbolic_check(
            "newton_euler_matches_lagrange",
            [ne.joint_torque[i] - motion_bias[i] for i in range(2)],
        ),
        _symbolic_check(
            "kane_matches_lagrange",
            [kane.residual[i] + lag.residual[i] for i in range(2)],
        ),
        *_numeric_checks(eqs),
    ]
    return VerificationReport(tuple(checks))


def _expanded(vector: sp.Matrix) -> sp.Matrix:
    return sp.Matrix([sp.expand(entry) for entry in vector])


def _with_velocity_term(eqs: EquationSet, extra: sp.Matrix) -> EquationSet:
    """Re-derive all three branches from M qdd + (C + extra) + G = tau, consistently."""
    s, lag = eqs.tree.symbols, eqs.lagrange
    bias = _expanded(lag.mass_matrix * s.qdd + lag.coriolis + extra + lag.gravity)
    residual = _expanded(bias - s.tau)
    lagrange = replace(lag, coriolis=_expanded(lag.coriolis + extra), residual=residual)
    newton_euler = replace(eqs.newton_euler, joint_torque=bias, residual=residual)
    kane = replace(eqs.kane, residual=_expanded(-residual))
    return replace(eqs, lagrange=lagrange, newton_euler=newton_euler, kane=kane)


def with_mass_typo(eqs: EquationSet) -> EquationSet:
    """Mutation: changed mass on link 2 inside the Newton-Euler branch only."""
    s, ne = eqs.tree.symbols, eqs.newton_euler
    torque = _expanded(ne.joint_torque.subs(s.m2, MASS_TYPO_FACTOR * s.m2))
    newton_euler = replace(
        ne,
        elbow_force=_expanded(ne.elbow_force.subs(s.m2, MASS_TYPO_FACTOR * s.m2)),
        joint_torque=torque,
        residual=_expanded(torque - s.tau),
    )
    return replace(eqs, newton_euler=newton_euler)


def with_flipped_coriolis(eqs: EquationSet) -> EquationSet:
    """Mutation: Coriolis sign flipped consistently in every branch."""
    return _with_velocity_term(eqs, -2 * eqs.lagrange.coriolis)


def with_workless_error(eqs: EquationSet) -> EquationSet:
    """Mutation: hidden damping, a velocity term that does work, added to C."""
    s = eqs.tree.symbols
    return _with_velocity_term(
        eqs, sp.Matrix([WORKLESS_ERROR_COEFF * s.qd1, WORKLESS_ERROR_COEFF * s.qd2])
    )


def mutation_gate(eqs: EquationSet) -> tuple[MutationOutcome, ...]:
    """Run each known-bad mutation through the harness; each must be rejected."""
    mutations: tuple[tuple[str, Callable[[EquationSet], EquationSet]], ...] = (
        ("changed mass in the Newton-Euler branch", with_mass_typo),
        ("flipped Coriolis sign", with_flipped_coriolis),
        ("workless error in the velocity vector", with_workless_error),
    )
    outcomes = []
    for name, mutate in mutations:
        report = verify_equations(mutate(eqs))
        outcomes.append(MutationOutcome(name, not report.passed, report.failed()))
    return tuple(outcomes)
