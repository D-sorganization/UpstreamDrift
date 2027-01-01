"""Verification harness and mutation gate for the double-pendulum EOM report (#18302, E1).

The harness fails on a changed mass (cross-formalism mismatch), a flipped
Coriolis sign, a genuinely workless velocity error (zero power) and added
damping (a velocity term that does work). Velocity mutations are applied
consistently to every branch, so cross-formalism agreement stays silent: the
physical invariants reject the sign flip and damping, and the Christoffel
vector recomputed from the mass matrix rejects every velocity-term mutation,
including the zero-power error the invariants cannot see. Numeric checks run
on seeded synthetic parameters and states, with every residual scaled by the
matrix norm or the term sizes at the same sample.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import sympy as sp

from src.shared.python.core.constants import GRAVITY_M_S2

from .tree import EquationSet, PendulumSymbols, canonical

_SEED, _SAMPLES, _TOL = 18302, 8, 1e-9
_HALF = sp.Rational(1, 2)
MASS_TYPO_FACTOR = sp.Rational(11, 10)
WORKLESS_ERROR_COEFF = sp.Rational(1, 2)
DAMPING_COEFF = sp.Rational(1, 2)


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


@dataclass
class _RelativeWorst:
    """Largest residual-to-scale ratio seen so far, with the raw pair."""

    ratio: float = 0.0
    residual: float = 0.0
    scale: float = 0.0
    seen: bool = False

    def record(self, residual: float, scale: float) -> None:
        """Keep this sample when its relative residual is the largest so far."""
        if scale > 0.0:
            relative = residual / scale
        else:
            relative = 0.0 if residual == 0.0 else math.inf
        if not self.seen or relative > self.ratio:
            self.ratio, self.residual, self.scale, self.seen = (
                relative,
                residual,
                scale,
                True,
            )

    @property
    def passed(self) -> bool:
        """True when the worst relative residual is within tolerance."""
        return self.ratio <= _TOL

    @property
    def detail(self) -> str:
        """Human-readable worst relative residual and its scale."""
        return (
            f"max relative residual = {self.ratio:.3e} "
            f"(residual = {self.residual:.3e}, scale = {self.scale:.3e})"
        )


def _symbolic_check(name: str, expressions: Sequence[sp.Expr]) -> Check:
    residuals = [canonical(expr) for expr in expressions]
    if all(residual == 0 for residual in residuals):
        return Check(name, True, "symbolic residual = 0")
    return Check(name, False, f"nonzero symbolic residual: {residuals}")


def _christoffel_coriolis_from_mass(
    mass: sp.Matrix, symbols: PendulumSymbols
) -> sp.Matrix:
    """Coriolis vector rebuilt from the mass matrix alone via Christoffel symbols.

    Independent of the stored Coriolis vector, so a velocity term added to it
    consistently across every branch is still rejected.
    """
    q, qd = symbols.q, symbols.qd

    def christoffel(i: int, j: int, k: int) -> sp.Expr:
        return _HALF * (
            sp.diff(mass[i, j], q[k])
            + sp.diff(mass[i, k], q[j])
            - sp.diff(mass[j, k], q[i])
        )

    return sp.Matrix(
        [
            canonical(
                sum(
                    christoffel(i, j, k) * qd[j] * qd[k]
                    for j in range(2)
                    for k in range(2)
                )
            )
            for i in range(2)
        ]
    )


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
    symmetry, power = _RelativeWorst(), _RelativeWorst()
    homogeneity, energy = _RelativeWorst(), _RelativeWorst()
    smallest = float("inf")
    alpha = 2.5
    for point in _samples(s):
        args = [point[symbol] for symbol in s.arg_order]
        m_value = np.asarray(matrix_fn(*args), dtype=float)
        c_value = np.asarray(coriolis_fn(*args), dtype=float).ravel()
        qd = np.array([point[s.qd1], point[s.qd2]])
        m_norm = float(np.max(np.abs(m_value)))
        symmetry.record(float(np.max(np.abs(m_value - m_value.T))), m_norm)
        smallest = min(smallest, float(np.min(np.linalg.eigvalsh(m_value))))
        mdot = qd[0] * np.asarray(mass_rate[0](*args), dtype=float) + qd[
            1
        ] * np.asarray(mass_rate[1](*args), dtype=float)
        power_value, half_mdot = float(qd @ c_value), float(0.5 * qd @ mdot @ qd)
        power.record(
            abs(power_value - half_mdot), max(abs(power_value), abs(half_mdot))
        )
        scaled = list(args)
        for symbol in (s.qd1, s.qd2):
            scaled[s.arg_order.index(symbol)] *= alpha
        c_scaled = np.asarray(coriolis_fn(*scaled), dtype=float).ravel()
        homogeneity.record(
            float(np.max(np.abs(c_scaled - alpha**2 * c_value))),
            max(
                float(np.max(np.abs(c_scaled))),
                alpha**2 * float(np.max(np.abs(c_value))),
            ),
        )
        acceleration = -np.linalg.solve(
            m_value, np.array([float(zero_residual[i](*args)) for i in range(2)])
        )
        terms = [
            float(kinetic_q[i](*args)) * qd[i]
            + float(momentum[i](*args)) * acceleration[i]
            + float(potential_q[i](*args)) * qd[i]
            for i in range(2)
        ]
        energy.record(abs(sum(terms)), sum(abs(term) for term in terms))

    return [
        Check(
            "mass_matrix_symmetric_positive_definite",
            symmetry.passed and smallest > 0.0,
            f"max relative symmetry error = {symmetry.ratio:.3e} "
            f"(residual = {symmetry.residual:.3e}, matrix norm = {symmetry.scale:.3e}), "
            f"smallest eigenvalue = {smallest:.3e}",
        ),
        Check("coriolis_power_balance", power.passed, power.detail),
        Check("coriolis_homogeneity", homogeneity.passed, homogeneity.detail),
        Check("energy_conservation_rate", energy.passed, energy.detail),
    ]


def verify_equations(eqs: EquationSet) -> VerificationReport:
    """Run every symbolic and numeric check on the supplied equation set."""
    s, lag, ne, kane = eqs.tree.symbols, eqs.lagrange, eqs.newton_euler, eqs.kane
    motion_bias = lag.mass_matrix * s.qdd + lag.coriolis + lag.gravity
    christoffel = _christoffel_coriolis_from_mass(lag.mass_matrix, s)
    checks = [
        _symbolic_check(
            "lagrange_euler_identity",
            [lag.euler_lagrange[i] - lag.residual[i] for i in range(2)],
        ),
        _symbolic_check(
            "coriolis_matches_christoffel_from_mass_matrix",
            [lag.coriolis[i] - christoffel[i] for i in range(2)],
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
    lagrange = replace(
        lag,
        coriolis=_expanded(lag.coriolis + extra),
        residual=residual,
        euler_lagrange=_expanded(lag.euler_lagrange + extra),
    )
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
    """Mutation: quadratic velocity error with zero power, added consistently to C."""
    s = eqs.tree.symbols
    extra = sp.Matrix(
        [
            WORKLESS_ERROR_COEFF * s.qd1 * s.qd2,
            -WORKLESS_ERROR_COEFF * s.qd1**2,
        ]
    )
    return _with_velocity_term(eqs, extra)


def with_added_damping(eqs: EquationSet) -> EquationSet:
    """Mutation: hidden damping, a velocity term that does work, added to C."""
    s = eqs.tree.symbols
    return _with_velocity_term(
        eqs, sp.Matrix([DAMPING_COEFF * s.qd1, DAMPING_COEFF * s.qd2])
    )


def mutation_gate(eqs: EquationSet) -> tuple[MutationOutcome, ...]:
    """Run each known-bad mutation through the harness; each must be rejected."""
    mutations: tuple[tuple[str, Callable[[EquationSet], EquationSet]], ...] = (
        ("changed mass in the Newton-Euler branch", with_mass_typo),
        ("flipped Coriolis sign", with_flipped_coriolis),
        ("workless error in the velocity vector", with_workless_error),
        ("added damping in the velocity vector", with_added_damping),
    )
    outcomes = []
    for name, mutate in mutations:
        report = verify_equations(mutate(eqs))
        outcomes.append(MutationOutcome(name, not report.passed, report.failed()))
    return tuple(outcomes)
