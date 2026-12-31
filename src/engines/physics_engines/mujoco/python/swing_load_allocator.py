"""Constrained inverse dynamics for solved flexible variations (#17876)."""

import numpy as np
from numpy.typing import NDArray

from src.shared.python.biomechanics.grip_extraction import (
    bare_club_closing_wrench,
    holding_hand_wrench,
)
from src.shared.python.loop_nullspace.qp_core import (
    QPConstraints,
    friction_cone_rows,
    solve_qp,
)
from src.shared.python.motion_matching.multi_engine_torque_allocator import (
    MujocoForceAdapter,
)
from src.shared.python.motion_matching.pipeline.weld_projection import WELD_TOL
from src.shared.python.swing_comparison.variation import (
    AllocatedLoads,
)

Array = NDArray[np.float64]


class InfeasibleFrame(ValueError):
    """A well-shaped solved frame cannot support a physical allocation."""


class SwingLoadAllocator(MujocoForceAdapter):
    """Allocate a dual-grip driver chain over six named foot contacts."""

    def __init__(self, spec_bytes: bytes) -> None:
        super().__init__(spec_bytes)
        engine = self._model
        expected = {
            f"{site}_{side}" for site in ("heel", "forefoot", "toe") for side in "lr"
        }
        self._mu = engine.contact_parameters.static_friction
        if (
            tuple(engine.ground_plane.normal) != (0, 0, 1)
            or engine._support_planes
            or set(self.contact_names) != expected
            or any(
                engine.model.body(engine._spheres[name]["body_id"]).name
                != f"calcn_{name[-1]}"
                for name in expected
            )
            or not 0 < self._mu < np.inf
        ):
            raise ValueError("Expected horizontal foot contacts with positive friction")

    def _hands(
        self, acc: Array, multiplier: Array, point: Array
    ) -> tuple[Array, Array]:
        """World wrenches on the bare club about the club-side weld site."""
        engine = self._model
        model, data = engine.model, engine.data
        side = engine.closing_hand_side
        closing = bare_club_closing_wrench(
            closing_force_n=-multiplier[:3],
            closing_torque_nm=-multiplier[3:],
            closing_point_m=point,
            closing_hand_club=engine._club_newton_euler(acc, part=side),
        )
        holding = np.array(
            holding_hand_wrench(
                closing_force_n=closing[0],
                closing_torque_nm=closing[1],
                closing_point_m=point,
                holding_point_m=point,
                **engine._club_newton_euler(acc),
            )
        )
        # The bare base excludes the articulated links. Count each link once,
        # even when it has several bend and torsion coordinates.
        for body in np.unique(model.dof_bodyid[self._shaft]):
            jac = np.zeros((6, self.nv))
            dot = np.zeros_like(jac)
            com = data.xipos[body]
            self._mj.mj_jacBodyCom(model, data, jac[:3], jac[3:], body)
            self._mj.mj_jacDot(model, data, dot[:3], dot[3:], com, body)
            rot = data.ximat[body].reshape(3, 3)
            rate = jac @ acc + dot @ data.qvel
            holding += holding_hand_wrench(
                closing_force_n=np.zeros(3),
                closing_torque_nm=np.zeros(3),
                closing_point_m=point,
                holding_point_m=point,
                mass_kg=model.body_mass[body],
                com_m=com,
                gravity_m_s2=model.opt.gravity,
                com_acceleration_m_s2=rate[:3],
                angular_velocity_rad_s=jac[3:] @ data.qvel,
                angular_acceleration_rad_s2=rate[3:],
                inertia_world_kg_m2=rot @ np.diag(model.body_inertia[body]) @ rot.T,
            )
        pair = np.asarray(closing, dtype=np.float64).ravel(), holding.ravel()
        return pair if side == "L" else pair[::-1]

    def _solve(self, rhs: Array, weld: Array, feet: list[tuple[str, Array]]) -> Array:
        """Balance every row without residual root forces or shaft actuators."""
        n = len(self.actuated_indices)
        blocks = [np.eye(self.nv)[:, self.actuated_indices], weld.T]
        blocks.extend(jac.T for _, jac in feet)
        matrix = np.column_stack(blocks)
        size = matrix.shape[1]
        cones = [
            friction_cone_rows(size, (i, i + 1, i + 2), np.eye(3), self._mu)[0]
            for i in range(n + 6, size, 3)
        ]
        weights = np.ones(size)
        weights[n:] = 1e-4
        result = solve_qp(
            np.diag(weights),
            np.zeros(size),
            QPConstraints(A_eq=matrix, b_eq=rhs, cones=cones),
        )
        x = result.x
        if x is None or not np.linalg.norm(matrix @ x - rhs, np.inf) <= 1e-6:
            raise InfeasibleFrame("force balance")
        forces = x[n + 6 :].reshape(-1, 3)
        if np.any(
            np.linalg.norm(forces[:, :2], axis=1) > self._mu * forces[:, 2] + 1e-6
        ):
            raise InfeasibleFrame("contact friction")
        return x

    def frame(self, q: Array, v: Array, a: Array) -> AllocatedLoads:
        engine = self._model
        model, data = engine.model, engine.data
        contacts = engine.contact_sphere_points(
            dict(zip(self.coordinate_order, q, strict=True))
        )
        rhs = self.compute_inverse_dynamics(q, v, a)
        weld, drift = engine.evaluate_weld_closure()
        hand, club = engine._closure
        errors = (
            data.site_xpos[hand] - data.site_xpos[club],
            data.site_xmat[hand] - data.site_xmat[club],
            weld @ v,
            weld @ a + drift,
        )
        if not all(np.linalg.norm(e) <= WELD_TOL for e in errors):
            raise InfeasibleFrame("grip closure")
        feet: list[tuple[str, Array]] = []
        for name, (point, depth) in contacts.items():
            if depth < 0:
                continue
            jac = np.zeros((3, self.nv))
            self._mj.mj_jac(
                model, data, jac, None, point, engine._spheres[name]["body_id"]
            )
            feet.append((name[-1], jac))
        x = self._solve(rhs, weld, feet)
        n = len(self.actuated_indices)
        point = data.site_xpos[club]
        left, right = self._hands(a, x[n : n + 6], point)
        ground: dict[str, Array] = {"l": np.zeros(3), "r": np.zeros(3)}
        for (side, _), force in zip(feet, x[n + 6 :].reshape(-1, 3), strict=True):
            ground[side] += force
        return AllocatedLoads(
            joint_torques_nm=tuple(x[:n]),
            validity="model_dependent",
            sharing_model="minimum_effort_coulomb_v1",
            grip_point_m=tuple(point),
            left_wrench=tuple(left),
            right_wrench=tuple(right),
            left_grf_n=tuple(ground["l"]),
            right_grf_n=tuple(ground["r"]),
        )
