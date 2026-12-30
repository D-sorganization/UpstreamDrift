"""Constrained inverse dynamics for solved flexible variations (#17876)."""

import json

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
from src.shared.python.motion_matching.club_shaft_chain import passive_coordinates
from src.shared.python.motion_matching.multi_engine_torque_allocator import (
    MujocoForceAdapter,
)
from src.shared.python.motion_matching.pipeline.weld_projection import WELD_TOL
from src.shared.python.swing_comparison.variation import (
    AllocatedLoads,
    SwingVariationBundle,
    ValidityStatus,
)

Array = NDArray[np.float64]


class _Infeasible(ValueError):
    """A well-shaped solved frame cannot support a physical allocation."""


class _LoadModel(MujocoForceAdapter):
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
        pair = np.ravel(closing), holding.ravel()
        return pair if side == "L" else pair[::-1]

    def _solve(self, rhs: Array, weld: Array, feet: list[tuple[str, Array]]) -> Array:
        """Balance every row without residual root forces or shaft actuators."""
        n = len(self.actuated_indices)
        blocks = [np.eye(self.nv)[:, self.actuated_indices], weld.T]
        blocks.extend(jac.T for _, jac in feet)
        matrix = np.column_stack(blocks)
        size = matrix.shape[1]
        mu = self._model.contact_parameters.static_friction
        cones = [
            friction_cone_rows(size, (i, i + 1, i + 2), np.eye(3), mu)[0]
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
            raise _Infeasible("force balance")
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
            raise _Infeasible("grip closure")
        feet = []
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


def with_inverse_dynamics(
    bundle: SwingVariationBundle, spec_bytes: bytes, rates: Array, accelerations: Array
) -> SwingVariationBundle:
    """Attach loads using solver derivatives in native DOF order, one row per sample."""
    bundle = SwingVariationBundle.model_validate(bundle.model_dump())
    spec = json.loads(spec_bytes)
    shaft = passive_coordinates(spec)
    if not shaft or not bundle.samples or bundle.samples[0].shaft_q is None:
        raise ValueError("Expected a solved flexible trajectory")
    model = _LoadModel(spec_bytes)
    body = [name for name in spec["coordinate_order"] if name not in shaft]
    normal = model._model.ground_plane.normal
    if (
        tuple(normal) != (0, 0, 1)
        or model._model._support_planes
        or not all(name.endswith(("_l", "_r")) for name in model.contact_names)
        or model._model.contact_parameters.static_friction <= 0
    ):
        raise ValueError("Expected horizontal foot contacts with positive friction")
    if not all(
        x.shape == (len(bundle.samples), model.nv) and np.isfinite(x).all()
        for x in (rates, accelerations)
    ):
        raise ValueError("Expected finite solver derivatives in native order")
    result = bundle.model_dump()
    for i, sample in enumerate(bundle.samples):
        pose = dict(zip(body, sample.body_q, strict=True))
        pose.update(zip(shaft, sample.shaft_q or (), strict=True))
        q = np.array([pose[name] for name in model.coordinate_order])
        try:
            loads = model.frame(q, rates[i], accelerations[i])
        except _Infeasible as exc:
            result.update(
                validity=ValidityStatus.SOLVER_FAILED,
                samples=(),
                failure_reason=f"frame {i}: {exc}",
                achieved_chs_mph=None,
                top_index=None,
                impact_index=None,
            )
            return SwingVariationBundle.model_validate(result)
        result["samples"][i]["loads"] = loads
    result["validity"] = ValidityStatus.MODEL_DEPENDENT
    return SwingVariationBundle.model_validate(result)
