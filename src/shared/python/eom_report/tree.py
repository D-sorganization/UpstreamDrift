"""One SymPy expression tree for the planar double pendulum and three EOM formalisms.

Issue #18302 (E1). Two rigid links in the vertical plane, fixed hub, revolute
joints, relative angles q1 (upper link from the downward vertical) and q2 (lower
link relative to the upper link), positive counterclockwise, y up, gravity along
-y. Lagrange, Newton-Euler and Kane all derive from this one position tree.
Textbook lumped-parameter model: no flexible shaft, contact or muscle actuation;
parameters are symbols, not golfer data.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import sympy as sp

_HALF = sp.Rational(1, 2)
_ZERO = sp.Integer(0)


def canonical(expr: sp.Expr) -> sp.Expr:
    """Expanded trigonometric normal form used for every comparison."""
    return sp.trigsimp(sp.expand_trig(sp.expand(expr)))


def _cross(a: sp.Matrix, b: sp.Matrix) -> sp.Expr:
    return a[0] * b[1] - a[1] * b[0]


class PendulumSymbols:
    """Symbols of the model in the fixed argument order shared by every evaluation."""

    def __init__(self) -> None:
        self.q1, self.q2 = sp.symbols("q1 q2", real=True)
        self.qd1, self.qd2 = sp.symbols("qd1 qd2", real=True)
        self.qdd1, self.qdd2 = sp.symbols("qdd1 qdd2", real=True)
        self.tau1, self.tau2 = sp.symbols("tau1 tau2", real=True)
        (
            self.m1,
            self.m2,
            self.l1,
            self.l2,
            self.lc1,
            self.lc2,
            self.i1,
            self.i2,
            self.g,
        ) = sp.symbols("m1 m2 l1 l2 lc1 lc2 I1 I2 g", positive=True)

    @property
    def q(self) -> sp.Matrix:
        """Relative joint angles as a 2-vector [q1, q2]."""
        return sp.Matrix([self.q1, self.q2])

    @property
    def qd(self) -> sp.Matrix:
        """Joint angular rates as a 2-vector [qd1, qd2]."""
        return sp.Matrix([self.qd1, self.qd2])

    @property
    def qdd(self) -> sp.Matrix:
        """Joint angular accelerations as a 2-vector [qdd1, qdd2]."""
        return sp.Matrix([self.qdd1, self.qdd2])

    @property
    def tau(self) -> sp.Matrix:
        """Applied joint torques as a 2-vector [tau1, tau2]."""
        return sp.Matrix([self.tau1, self.tau2])

    @property
    def arg_order(self) -> tuple[sp.Symbol, ...]:
        """Fixed argument order shared by every lambdified evaluation."""
        return (
            self.q1,
            self.q2,
            self.qd1,
            self.qd2,
            self.qdd1,
            self.qdd2,
            self.tau1,
            self.tau2,
            self.m1,
            self.m2,
            self.l1,
            self.l2,
            self.lc1,
            self.lc2,
            self.i1,
            self.i2,
            self.g,
        )

    @property
    def by_name(self) -> dict[str, sp.Symbol]:
        """Mapping from printed symbol name to symbol, used to reparse equations."""
        return {symbol.name: symbol for symbol in self.arg_order}


SYMBOLS = PendulumSymbols()


@dataclass(frozen=True)
class DoublePendulumTree:
    """The single position tree; every derived quantity differentiates it."""

    symbols: PendulumSymbols
    origins: tuple[sp.Matrix, sp.Matrix]
    coms: tuple[sp.Matrix, sp.Matrix]
    angles: tuple[sp.Expr, sp.Expr]

    def _dt(self, expr: sp.Expr) -> sp.Expr:
        s = self.symbols
        return sum(sp.diff(expr, s.q[j]) * s.qd[j] for j in range(2))

    def _dt2(self, expr: sp.Expr) -> sp.Expr:
        s = self.symbols
        return sum(sp.diff(expr, s.q[j]) * s.qdd[j] for j in range(2)) + sum(
            sp.diff(expr, s.q[i], s.q[j]) * s.qd[i] * s.qd[j]
            for i in range(2)
            for j in range(2)
        )

    def velocity(self, index: int) -> sp.Matrix:
        """Velocity of link ``index`` centre of mass from the position tree."""
        return sp.Matrix([self._dt(c) for c in self.coms[index]])

    def acceleration(self, index: int) -> sp.Matrix:
        """Acceleration of link ``index`` centre of mass from the position tree."""
        return sp.Matrix([self._dt2(c) for c in self.coms[index]])

    def jacobian(self, index: int) -> sp.Matrix:
        """Partial velocities of link ``index`` centre of mass (columns by q rate)."""
        s = self.symbols
        return sp.Matrix(2, 2, lambda a, r: sp.diff(self.coms[index][a], s.q[r]))

    def angular_velocity(self, index: int) -> sp.Expr:
        """Angular velocity of link ``index``."""
        return self._dt(self.angles[index])

    def angular_acceleration(self, index: int) -> sp.Expr:
        """Angular acceleration of link ``index``."""
        return self._dt2(self.angles[index])

    def partial_angular(self, index: int) -> tuple[sp.Expr, sp.Expr]:
        """Partial angular velocities of link ``index`` with respect to q1 and q2."""
        s = self.symbols
        return (sp.diff(self.angles[index], s.q1), sp.diff(self.angles[index], s.q2))


def build_tree(symbols: PendulumSymbols = SYMBOLS) -> DoublePendulumTree:
    """Build the position tree from the joint geometry."""
    s = symbols
    hub = sp.Matrix([_ZERO, _ZERO])
    elbow = sp.Matrix([s.l1 * sp.sin(s.q1), -s.l1 * sp.cos(s.q1)])
    offset = sp.Matrix([s.lc2 * sp.sin(s.q1 + s.q2), -s.lc2 * sp.cos(s.q1 + s.q2)])
    upper_com = sp.Matrix([s.lc1 * sp.sin(s.q1), -s.lc1 * sp.cos(s.q1)])
    return DoublePendulumTree(
        s, (hub, elbow), (upper_com, elbow + offset), (s.q1, s.q1 + s.q2)
    )


@dataclass(frozen=True)
class LagrangeForm:
    kinetic: sp.Expr
    potential: sp.Expr
    mass_matrix: sp.Matrix
    coriolis: sp.Matrix
    gravity: sp.Matrix
    residual: sp.Matrix
    euler_lagrange: sp.Matrix


@dataclass(frozen=True)
class NewtonEulerForm:
    elbow_force: sp.Matrix
    joint_torque: sp.Matrix
    residual: sp.Matrix


@dataclass(frozen=True)
class KaneForm:
    active: sp.Matrix
    inertia: sp.Matrix
    residual: sp.Matrix


@dataclass(frozen=True)
class EquationSet:
    """All three formalism results and the single printed-and-evaluated table."""

    tree: DoublePendulumTree
    lagrange: LagrangeForm
    newton_euler: NewtonEulerForm
    kane: KaneForm

    def evaluated(self) -> dict[str, sp.Expr]:
        """Name -> the exact expression printed in the report and lambdified by its algorithm."""
        tree, lag, ne, kane = self.tree, self.lagrange, self.newton_euler, self.kane
        entries: list[tuple[str, sp.Expr]] = []
        for index, tag in enumerate(("1", "2")):
            com, vel = tree.coms[index], tree.velocity(index)
            entries += [(f"r_c{tag}_x", com[0]), (f"r_c{tag}_y", com[1])]
            entries += [(f"v_c{tag}_x", vel[0]), (f"v_c{tag}_y", vel[1])]
        entries += [
            ("T", lag.kinetic),
            ("V", lag.potential),
            ("M11", lag.mass_matrix[0, 0]),
            ("M12", lag.mass_matrix[0, 1]),
            ("M22", lag.mass_matrix[1, 1]),
            ("C1", lag.coriolis[0]),
            ("C2", lag.coriolis[1]),
            ("G1", lag.gravity[0]),
            ("G2", lag.gravity[1]),
            ("E_L1", lag.residual[0]),
            ("E_L2", lag.residual[1]),
            ("F_e_x", ne.elbow_force[0]),
            ("F_e_y", ne.elbow_force[1]),
            ("tau_NE1", ne.joint_torque[0]),
            ("tau_NE2", ne.joint_torque[1]),
            ("F1", kane.active[0]),
            ("F2", kane.active[1]),
            ("Fstar1", kane.inertia[0]),
            ("Fstar2", kane.inertia[1]),
            ("K1", kane.residual[0]),
            ("K2", kane.residual[1]),
        ]
        return dict(entries)


def lagrange_form(tree: DoublePendulumTree) -> LagrangeForm:
    """Euler-Lagrange derivation from the tree energies."""
    s = tree.symbols
    kinetic = potential = _ZERO
    for index, (mass, inertia) in enumerate(
        zip((s.m1, s.m2), (s.i1, s.i2), strict=True)
    ):
        velocity = tree.velocity(index)
        omega = tree.angular_velocity(index)
        kinetic += _HALF * mass * velocity.dot(velocity) + _HALF * inertia * omega**2
        potential += mass * s.g * tree.coms[index][1]
    kinetic, potential = canonical(kinetic), canonical(potential)
    mass_matrix = sp.Matrix(
        2, 2, lambda i, j: canonical(sp.diff(kinetic, s.qd[i], s.qd[j]))
    )
    gravity = sp.Matrix([canonical(sp.diff(potential, s.q[i])) for i in range(2)])

    def christoffel(i: int, j: int, k: int) -> sp.Expr:
        return _HALF * (
            sp.diff(mass_matrix[i, j], s.q[k])
            + sp.diff(mass_matrix[i, k], s.q[j])
            - sp.diff(mass_matrix[j, k], s.q[i])
        )

    coriolis = sp.Matrix(
        [
            canonical(
                sum(
                    christoffel(i, j, k) * s.qd[j] * s.qd[k]
                    for j in range(2)
                    for k in range(2)
                )
            )
            for i in range(2)
        ]
    )
    residual = sp.Matrix(
        [canonical(e) for e in mass_matrix * s.qdd + coriolis + gravity - s.tau]
    )
    lagrangian = kinetic - potential

    def total_time_derivative(expr: sp.Expr) -> sp.Expr:
        return sum(
            sp.diff(expr, s.q[j]) * s.qd[j] + sp.diff(expr, s.qd[j]) * s.qdd[j]
            for j in range(2)
        )

    euler_lagrange = sp.Matrix(
        [
            canonical(
                total_time_derivative(sp.diff(lagrangian, s.qd[i]))
                - sp.diff(lagrangian, s.q[i])
                - s.tau[i]
            )
            for i in range(2)
        ]
    )
    return LagrangeForm(
        kinetic, potential, mass_matrix, coriolis, gravity, residual, euler_lagrange
    )


def newton_euler_form(tree: DoublePendulumTree) -> NewtonEulerForm:
    """Distal-to-proximal Newton-Euler force and moment balance on the tree."""
    s = tree.symbols
    gravity = sp.Matrix([_ZERO, -s.g])
    accel_upper, accel_lower = tree.acceleration(0), tree.acceleration(1)
    alpha_upper, alpha_lower = (
        tree.angular_acceleration(0),
        tree.angular_acceleration(1),
    )
    elbow_force = sp.Matrix([canonical(e) for e in s.m2 * (accel_lower - gravity)])
    tau2 = canonical(
        s.i2 * alpha_lower + _cross(tree.coms[1] - tree.origins[1], elbow_force)
    )
    tau1 = canonical(
        s.i1 * alpha_upper
        + tau2
        + _cross(tree.coms[0] - tree.origins[0], s.m1 * (accel_upper - gravity))
        + _cross(tree.origins[1] - tree.origins[0], elbow_force)
    )
    torque = sp.Matrix([tau1, tau2])
    return NewtonEulerForm(
        elbow_force, torque, sp.Matrix([canonical(e) for e in torque - s.tau])
    )


def kane_form(tree: DoublePendulumTree) -> KaneForm:
    """Kane's equations with generalised speeds equal to the joint rates."""
    s = tree.symbols
    gravity = sp.Matrix([_ZERO, -s.g])
    active, inertia = sp.zeros(2, 1), sp.zeros(2, 1)
    for index, (mass, mo_inertia) in enumerate(
        zip((s.m1, s.m2), (s.i1, s.i2), strict=True)
    ):
        jacobian, weights = tree.jacobian(index), tree.partial_angular(index)
        accel, alpha = tree.acceleration(index), tree.angular_acceleration(index)
        for r in range(2):
            partial_velocity = jacobian[:, r]
            active[r] += partial_velocity.dot(mass * gravity)
            inertia[r] += partial_velocity.dot(-mass * accel) + weights[r] * (
                -mo_inertia * alpha
            )
    active = sp.Matrix([canonical(e) for e in active + s.tau])
    inertia = sp.Matrix([canonical(e) for e in inertia])
    return KaneForm(
        active,
        inertia,
        sp.Matrix([canonical(active[i] + inertia[i]) for i in range(2)]),
    )


@cache
def build_equations(symbols: PendulumSymbols = SYMBOLS) -> EquationSet:
    """Build the tree and all three formalism results from it (cached, frozen result)."""
    tree = build_tree(symbols)
    return EquationSet(
        tree, lagrange_form(tree), newton_euler_form(tree), kane_form(tree)
    )
