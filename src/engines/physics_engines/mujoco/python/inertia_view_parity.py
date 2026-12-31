"""Compare what the inertia view draws with what the compiled model integrates (#18146).

The drawn side is rebuilt from each ellipsoid's transform and the exported mass.
The engine side is read from ``mjModel.body_mass``, ``body_ipos``, ``body_iquat``
and ``body_inertia``. A segment is one MuJoCo weld group (a jointed body and the
jointless bodies fixed to it), compared in the frame of its jointed body.
Armature is joint-space inertia: it is listed apart and never added to a body.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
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
from src.shared.python.body_part_viz.inertia_export import (
    InertiaView,
    build_inertia_view,
)
from src.shared.python.engine_core.mujoco_compat import full_mass_matrix

MATRIX_TOLERANCE = 1e-9  # absolute, in each entry's SI units
MASS_TOLERANCE_KG = 1e-9
COM_TOLERANCE_M = 1e-9
INERTIA_TOLERANCE_KG_M2 = 1e-9  # largest element of the tensor difference
_SYNTHETIC_RANGE = 0.5  # rad or m, either side of zero

#: One drawn unit-sphere transform per solid at one sample; ``None`` if not drawn.
DrawnMatrices = Callable[[InertiaView, int], Sequence[np.ndarray | None]]
_EMPTY = RigidInertia(0.0, (0.0, 0.0, 0.0), np.zeros((3, 3)))


@dataclass(frozen=True)
class SegmentParity:
    """One segment: the largest drawn-minus-compiled error over all samples."""

    segment: str
    engine_bodies: tuple[str, ...]
    drawn_mass_kg: float
    engine_mass_kg: float
    com_error_m: float
    inertia_error_kg_m2: float
    undrawn_solids: tuple[str, ...]

    @property
    def mass_error_kg(self) -> float:
        """Absolute drawn-minus-compiled mass difference in kg."""
        return abs(self.drawn_mass_kg - self.engine_mass_kg)

    @property
    def passed(self) -> bool:
        """True if every solid is drawn and all errors are within tolerance."""
        return bool(
            not self.undrawn_solids
            and self.mass_error_kg <= MASS_TOLERANCE_KG
            and self.com_error_m <= COM_TOLERANCE_M
            and self.inertia_error_kg_m2 <= INERTIA_TOLERANCE_KG_M2
        )


@dataclass(frozen=True)
class MatrixParity:
    """Largest entrywise error across poses, with zero-based pose and DOF indices."""

    max_error: float
    sample: int
    entry: tuple[int, int]
    units: str
    samples: int

    @property
    def passed(self) -> bool:
        """Require every matrix entry to agree at every sampled pose."""
        return self.max_error <= MATRIX_TOLERANCE


@dataclass(frozen=True)
class ViewParity:
    """Parity of one specification; armature is keyed by joint name."""

    spec_sha256: str
    segments: tuple[SegmentParity, ...]
    armature_kg_m2: dict[str, float]
    matrix: MatrixParity

    @property
    def passed(self) -> bool:
        """True if every segment and the generalized mass matrix pass."""
        return self.matrix.passed and all(row.passed for row in self.segments)

    @property
    def drawn_mass_kg(self) -> float:
        """Total mass of the drawn segments in kg."""
        return sum(row.drawn_mass_kg for row in self.segments)

    @property
    def engine_mass_kg(self) -> float:
        """Total mass of the compiled segments in kg."""
        return sum(row.engine_mass_kg for row in self.segments)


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


def _drawn_solid(mass_kg: float, matrix: np.ndarray) -> RigidInertia:
    """Uniform ellipsoid: ``I = m/5 (tr(S) E - S)`` with ``S = M M^T``."""
    second = matrix[:3, :3] @ matrix[:3, :3].T
    tensor = mass_kg / 5 * (np.trace(second) * np.eye(3) - second)
    return RigidInertia(mass_kg, tuple(matrix[:3, 3]), tensor)


def _drawn_segments(
    view: InertiaView,
    matrices: Sequence[np.ndarray | None],
    model: Any,
    data: Any,
) -> tuple[dict[int, RigidInertia], dict[int, list[str]]]:
    """Drawn solids combined per weld group, and the solids left undrawn."""
    solids: dict[int, list[RigidInertia]] = {}
    undrawn: dict[int, list[str]] = {}
    for record, matrix in zip(view.document["solids"], matrices, strict=True):
        root = int(model.body_weldid[model.body(record["body"]).id])
        if matrix is None:
            undrawn.setdefault(root, []).append(record["solid"])
            continue
        to_root = np.linalg.inv(_frame(data.xpos[root], data.xmat[root]))
        placed = _drawn_solid(record["mass_kg"], to_root @ matrix)
        solids.setdefault(root, []).append(placed)
    return {root: combine_inertias(x) for root, x in solids.items()}, undrawn


def _matrix_parity(
    model: Any, data: Any, drawn: dict[int, RigidInertia], sample: int, samples: int
) -> MatrixParity:
    """Project drawn kinetic energy into the engine's velocity coordinates."""
    rebuilt = np.diag(model.dof_armature)
    linear = np.empty((3, model.nv))
    angular = np.empty_like(linear)
    for root, local in drawn.items():
        world = local.expressed_in(_frame(data.xpos[root], data.xmat[root]))
        # Evaluate at the drawn COM, never the compiled body's inertial site.
        mujoco.mj_jac(model, data, linear, angular, np.asarray(world.com_m), root)
        rebuilt += world.mass_kg * (linear.T @ linear)
        rebuilt += angular.T @ world.inertia_com_kg_m2 @ angular

    error = np.abs(rebuilt - full_mass_matrix(mujoco, model, data))
    error[~np.isfinite(error)] = np.inf
    i, j = np.unravel_index(error.argmax(), error.shape)
    # The full-body exporter uses scalar slide and hinge coordinates.
    slides = sum(
        int(model.jnt_type[model.dof_jntid[k]] == mujoco.mjtJoint.mjJNT_SLIDE)
        for k in (i, j)
    )
    units = ("kg·m²", "kg·m", "kg")[slides]
    return MatrixParity(float(error[i, j]), sample, (int(i), int(j)), units, samples)


def check_inertia_view(
    spec_bytes: bytes,
    drawn_matrices: DrawnMatrices,
    *,
    samples: int = 3,
    seed: int = 0,
    perturb: Callable[[Any], None] | None = None,
) -> ViewParity:
    """Parity of the drawn view against the compiled model at synthetic poses.

    Args:
        spec_bytes: Specification the model is compiled from.
        drawn_matrices: The renderer's transform of every solid at a sample.
        samples: Number of random poses; errors are the largest over them.
        seed: Seed of the poses.
        perturb: Alters the compiled model, to show that the gate can fail.

    Raises:
        ValueError: If ``samples`` is below one or the specification is invalid.
    """
    if samples < 1:
        raise ValueError("samples must be at least 1")
    poses = MujocoBodyPoses(spec_bytes)
    model, data = poses.model, poses.data
    if perturb is not None:
        perturb(model)
    q = np.random.default_rng(seed).uniform(
        -_SYNTHETIC_RANGE, _SYNTHETIC_RANGE, (samples, model.nq)
    )
    view = build_inertia_view(spec_bytes, q, poses)
    groups: dict[int, list[int]] = {}
    for body in range(model.nbody):
        groups.setdefault(int(model.body_weldid[body]), []).append(body)
    compiled = {
        root: combine_inertias([_compiled_body(model, body) for body in bodies])
        for root, bodies in groups.items()
    }
    com_error = dict.fromkeys(groups, 0.0)
    inertia_error = dict.fromkeys(groups, 0.0)
    drawn_mass = dict.fromkeys(groups, 0.0)
    undrawn: dict[int, list[str]] = {}
    comparisons = []
    for sample, row in enumerate(q):
        poses(row)
        # Kinematics alone does not refresh the Jacobians or joint-space inertia.
        mujoco.mj_fwdPosition(model, data)
        drawn, missed = _drawn_segments(view, drawn_matrices(view, sample), model, data)
        comparisons.append(_matrix_parity(model, data, drawn, sample, samples))
        undrawn.update(missed)
        for root, engine in compiled.items():
            seen = drawn.get(root, _EMPTY)
            drawn_mass[root] = seen.mass_kg
            com_error[root] = max(
                com_error[root],
                float(np.linalg.norm(np.subtract(seen.com_m, engine.com_m))),
            )
            difference = seen.inertia_com_kg_m2 - engine.inertia_com_kg_m2
            inertia_error[root] = max(
                inertia_error[root], float(np.abs(difference).max())
            )
    segments = tuple(
        SegmentParity(
            model.body(root).name,
            tuple(model.body(body).name for body in groups[root]),
            drawn_mass[root],
            engine.mass_kg,
            com_error[root],
            inertia_error[root],
            tuple(undrawn.get(root, ())),
        )
        for root, engine in compiled.items()
        if engine.mass_kg > 0 or drawn_mass[root] > 0 or root in undrawn
    )
    armature = {
        model.joint(int(model.dof_jntid[dof])).name: float(model.dof_armature[dof])
        for dof in np.flatnonzero(model.dof_armature)
    }
    worst = max(comparisons, key=lambda item: item.max_error)
    return ViewParity(hashlib.sha256(spec_bytes).hexdigest(), segments, armature, worst)


def markdown_table(result: ViewParity) -> str:
    """Per-segment pass table, then total mass and armature."""
    lines = [
        f"Spec SHA-256 `{result.spec_sha256[:16]}`, MuJoCo {mujoco.__version__}",
        "",
        "| Segment | Drawn Mass (kg) | Compiled Mass (kg) | COM Error (mm) "
        "| Tensor Error (kg·m²) | Result |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in result.segments:
        note = "pass" if row.passed else "**FAIL**"
        if row.undrawn_solids:
            note += f" ({len(row.undrawn_solids)} solid not drawn)"
        lines.append(
            f"| {row.segment.rsplit('/', 1)[-1]} | {row.drawn_mass_kg:.6f} "
            f"| {row.engine_mass_kg:.6f} | {row.com_error_m * 1000:.3g} "
            f"| {row.inertia_error_kg_m2:.3g} | {note} |"
        )
    armature = ", ".join(f"{k} {v:g}" for k, v in result.armature_kg_m2.items())
    matrix = result.matrix
    verdict = "pass" if matrix.passed else "**FAIL**"
    lines += [
        "",
        f"Total mass: drawn {result.drawn_mass_kg:.6f} kg, compiled "
        f"{result.engine_mass_kg:.6f} kg.",
        f"Armature (joint-space, not body inertia): {armature or 'none'}.",
        f"Generalized Mass Matrix: {verdict} over {matrix.samples} poses. "
        f"Maximum absolute error {matrix.max_error:.6g} {matrix.units} at "
        f"sample {matrix.sample}, entry {matrix.entry} (zero-based). "
        f"Tolerance {MATRIX_TOLERANCE:g} in each entry's SI units.",
    ]
    return "\n".join(lines)
