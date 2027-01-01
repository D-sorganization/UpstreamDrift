"""MuJoCo readings for the engine-neutral inertia view parity gate (#18146).

The comparison lives in ``body_part_viz/inertia_parity.py``. This adapter reads
``mjModel.body_mass``, ``body_ipos``, ``body_iquat`` and ``body_inertia``. A
segment is one MuJoCo weld group (a jointed body and the jointless bodies fixed
to it), in the frame of its jointed body.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from src.engines.physics_engines.mujoco.python.inertia_view_export import (
    MujocoBodyPoses,
)
from src.shared.python.biomechanics.club_inertia_partition import (
    RigidInertia,
    combine_inertias,
)
from src.shared.python.body_part_viz.inertia_parity import (
    COM_TOLERANCE_M,
    INERTIA_TOLERANCE_KG_M2,
    MASS_TOLERANCE_KG,
    MATRIX_TOLERANCE,
    DrawnMatrices,
    EngineSegment,
    MatrixParity,
    SegmentParity,
    ViewParity,
    check_inertia_parity,
    markdown_table,
)
from src.shared.python.engine_core.mujoco_compat import full_mass_matrix

__all__ = [
    "COM_TOLERANCE_M",
    "INERTIA_TOLERANCE_KG_M2",
    "MASS_TOLERANCE_KG",
    "MATRIX_TOLERANCE",
    "DrawnMatrices",
    "MatrixParity",
    "MujocoInertiaEngine",
    "SegmentParity",
    "ViewParity",
    "check_inertia_view",
    "markdown_table",
]


def _frame(position: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = np.asarray(rotation).reshape(3, 3)
    result[:3, 3] = position
    return result


def _turn(wxyz: np.ndarray) -> np.ndarray:
    return np.asarray(Rotation.from_quat(np.roll(wxyz, -1)).as_matrix())


def _compiled_body(model: Any, body: int) -> RigidInertia:
    """The body's compiled inertial, in the frame of its weld-group root."""
    axes = _turn(model.body_iquat[body])
    own = RigidInertia(
        float(model.body_mass[body]),
        tuple(model.body_ipos[body]),
        axes @ np.diag(model.body_inertia[body]) @ axes.T,
    )
    placement, walk = np.eye(4), body
    while walk != model.body_weldid[body]:
        step = _frame(model.body_pos[walk], _turn(model.body_quat[walk]))
        placement, walk = step @ placement, int(model.body_parentid[walk])
    return own.expressed_in(placement)


class MujocoInertiaEngine:
    """:class:`InertiaEngine` readings of the compiled full-body MuJoCo model."""

    name = "MuJoCo"

    def __init__(
        self, spec_bytes: bytes, perturb: Callable[[Any], None] | None = None
    ) -> None:
        self._poses = MujocoBodyPoses(spec_bytes)
        self.model, self.data = self._poses.model, self._poses.data
        if perturb is not None:
            perturb(self.model)
        self.version = mujoco.__version__
        joints = [int(joint) for joint in self.model.dof_jntid]
        self.dof_names = tuple(self.model.joint(joint).name for joint in joints)
        # The full-body exporter uses scalar slide and hinge coordinates.
        slide = mujoco.mjtJoint.mjJNT_SLIDE
        self.linear_dofs = tuple(
            bool(self.model.jnt_type[joint] == slide) for joint in joints
        )

    @property
    def armature(self) -> np.ndarray:
        """Compiled DOF armature."""
        return self.model.dof_armature

    def segments(self) -> Mapping[str, EngineSegment]:
        """Weld groups in body order, combined from the compiled inertials."""
        groups: dict[int, list[int]] = {}
        for body in range(self.model.nbody):
            groups.setdefault(int(self.model.body_weldid[body]), []).append(body)
        return {
            self.model.body(root).name: EngineSegment(
                tuple(self.model.body(body).name for body in bodies),
                combine_inertias([_compiled_body(self.model, body) for body in bodies]),
            )
            for root, bodies in groups.items()
        }

    def segment_of(self, body: str) -> str:
        """Weld-group root of a specification body."""
        root = int(self.model.body_weldid[self.model.body(body).id])
        return self.model.body(root).name

    def body_poses(self, configuration: np.ndarray) -> Mapping[str, np.ndarray]:
        """Specification body frames from the compiled kinematics."""
        return self._poses(configuration)

    def set_pose(self, configuration: np.ndarray) -> None:
        """Kinematics alone does not refresh Jacobians or joint-space inertia."""
        self._poses(configuration)
        mujoco.mj_fwdPosition(self.model, self.data)

    def segment_frame(self, segment: str) -> np.ndarray:
        """World pose of the weld-group root."""
        body = self.model.body(segment).id
        return _frame(self.data.xpos[body], self.data.xmat[body])

    def jacobians(
        self, segment: str, point_world_m: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """MuJoCo point Jacobians of the weld-group root."""
        linear = np.empty((3, self.model.nv))
        angular = np.empty_like(linear)
        body = self.model.body(segment).id
        mujoco.mj_jac(self.model, self.data, linear, angular, point_world_m, body)
        return linear, angular

    def mass_matrix(self) -> np.ndarray:
        """Dense ``mjData.qM``."""
        return full_mass_matrix(mujoco, self.model, self.data)


def check_inertia_view(
    spec_bytes: bytes,
    drawn_matrices: DrawnMatrices,
    *,
    samples: int = 3,
    seed: int = 0,
    perturb: Callable[[Any], None] | None = None,
) -> ViewParity:
    """Parity of the drawn view against the compiled MuJoCo model.

    ``perturb`` alters the compiled model, to show that the gate can fail. See
    :func:`check_inertia_parity` for the other arguments and errors.
    """
    if samples < 1:
        raise ValueError("samples must be at least 1")
    engine = MujocoInertiaEngine(spec_bytes, perturb)
    return check_inertia_parity(
        spec_bytes, engine, drawn_matrices, samples=samples, seed=seed
    )
