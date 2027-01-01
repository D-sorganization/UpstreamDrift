"""MuJoCo adapter for motion layers: body tree, poses and clearances (#18140)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mujoco
import numpy as np

from src.shared.python.motion_layers import BodyTree, Constraint, CutError

_SCALAR_JOINTS = (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)


class MujocoRig:
    """A compiled model posed by named scalar joint coordinates."""

    def __init__(self, model: Any, coordinate_order: Sequence[str]) -> None:
        joints = [model.joint(name) for name in coordinate_order]
        if any(model.jnt_type[j.id] not in _SCALAR_JOINTS for j in joints):
            raise ValueError("coordinates must be hinge or slide joints")
        self.coordinate_order = tuple(coordinate_order)
        self.model, self.data = model, mujoco.MjData(model)
        self._addresses = [int(j.qposadr[0]) for j in joints]
        self._grip = self._grip_sites()

    @classmethod
    def from_xml(cls, xml: str, coordinate_order: Sequence[str]) -> MujocoRig:
        """Compile MJCF text into a rig."""
        return cls(mujoco.MjModel.from_xml_string(xml), coordinate_order)

    def _grip_sites(self) -> tuple[str, str] | None:
        m = self.model
        fallback = None
        for i in range(m.neq):
            weld = m.eq_type[i] == mujoco.mjtEq.mjEQ_WELD
            sites = None
            if weld and m.eq_objtype[i] == mujoco.mjtObj.mjOBJ_SITE:
                sites = m.site(m.eq_obj1id[i]).name, m.site(m.eq_obj2id[i]).name
            if m.equality(i).name == "native_grip":
                return sites
            fallback = fallback or sites
        return fallback

    def _constraint(self, i: int) -> Constraint:
        m, name = self.model, self.model.equality(i).name or f"equality_{i}"
        kind = mujoco.mjtEq(m.eq_type[i]).name.removeprefix("mjEQ_").lower()
        ends = [int(m.eq_obj1id[i]), int(m.eq_obj2id[i])]
        if kind == "joint":  # a missing second joint fixes the first one
            owners = [int(m.jnt_bodyid[e if e >= 0 else ends[0]]) for e in ends]
        elif kind in ("connect", "weld"):
            on_sites = m.eq_objtype[i] == mujoco.mjtObj.mjOBJ_SITE
            owners = [int(m.site_bodyid[e]) if on_sites else e for e in ends]
        else:
            raise CutError(f"cannot place {kind} constraint {name!r} in a layer")
        return Constraint(name, kind, (m.body(owners[0]).name, m.body(owners[1]).name))

    def tree(self) -> BodyTree:
        """Bodies, joints, equalities and explicit contact pairs of the model."""
        m = self.model
        names = [m.body(i).name for i in range(m.nbody)]
        contacts = tuple(
            Constraint(
                m.pair(i).name or f"pair_{i}",
                "contact",
                (
                    names[m.geom_bodyid[m.pair_geom1[i]]],
                    names[m.geom_bodyid[m.pair_geom2[i]]],
                ),
            )
            for i in range(m.npair)
        )
        return BodyTree(
            {n: names[m.body_parentid[i]] if i else None for i, n in enumerate(names)},
            {m.joint(j).name: names[m.jnt_bodyid[j]] for j in range(m.njnt)},
            tuple(self._constraint(i) for i in range(m.neq)) + contacts,
        )

    def pose(self, q: np.ndarray) -> None:
        """Place the model at coordinates ``q``: kinematics only, no forces."""
        self.data.qpos[self._addresses] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def body_poses(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """World pose (4x4) of every body at ``q``."""
        self.pose(q)
        poses = np.tile(np.eye(4), (self.model.nbody, 1, 1))
        poses[:, :3, :3] = self.data.xmat.reshape(-1, 3, 3)
        poses[:, :3, 3] = self.data.xpos
        return {self.model.body(i).name: pose for i, pose in enumerate(poses)}

    def grip_residual_m(self, q: np.ndarray) -> float:
        """Gap between the two hand sites that the grip weld should close."""
        if self._grip is None:
            raise ValueError("the model has no site weld for the grip")
        self.pose(q)
        # mj_kinematics already updated site positions. Never run dynamics on a replay.
        a, b = self._grip
        return float(np.linalg.norm(self.data.site(a).xpos - self.data.site(b).xpos))

    def mesh_points(self, geom: str) -> np.ndarray:
        """World vertices of a mesh geom at the current pose."""
        m, g = self.model, self.model.geom(geom).id
        mesh = m.geom_dataid[g]
        if mesh < 0:
            raise ValueError(f"geom {geom!r} is not a mesh")
        start = m.mesh_vertadr[mesh]
        points = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
        return points @ self.data.geom_xmat[g].reshape(3, 3).T + self.data.geom_xpos[g]
