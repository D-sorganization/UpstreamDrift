"""Compare what the inertia view draws with what an engine integrates (#18146).

The drawn side is rebuilt from each ellipsoid's transform and the exported mass.
The engine side comes from an :class:`InertiaEngine`, which reports the mass,
centre of mass and tensor of each compiled segment, point Jacobians and its mass
matrix. A segment is whatever the engine integrates as one rigid body, compared
in that body's frame. Armature is joint-space inertia: it is listed apart and
never added to a body.

This module imports no physics engine. One adapter per engine supplies the
readings; MuJoCo's is ``mujoco/python/inertia_view_parity.py``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.shared.python.biomechanics.club_inertia_partition import (
    RigidInertia,
    combine_inertias,
)
from src.shared.python.body_part_viz.inertia_export import (
    InertiaView,
    build_inertia_view,
)

MATRIX_TOLERANCE = 1e-9  # absolute, in each entry's SI units
MASS_TOLERANCE_KG = 1e-9
COM_TOLERANCE_M = 1e-9
INERTIA_TOLERANCE_KG_M2 = 1e-9  # largest element of the tensor difference
_SYNTHETIC_RANGE = 0.5  # rad or m, either side of zero

#: One drawn unit-sphere transform per solid at one sample; ``None`` if not drawn.
DrawnMatrices = Callable[[InertiaView, int], Sequence[np.ndarray | None]]
_EMPTY = RigidInertia(0.0, (0.0, 0.0, 0.0), np.zeros((3, 3)))


@dataclass(frozen=True)
class EngineSegment:
    """One compiled rigid body: the names it merges and its own-frame inertia."""

    bodies: tuple[str, ...]
    inertia: RigidInertia


class InertiaEngine(Protocol):
    """Readings one physics engine supplies to the comparison.

    ``dof_names``, ``linear_dofs`` and ``armature`` follow the engine's velocity
    order, as do the Jacobian columns and the mass matrix.
    """

    @property
    def name(self) -> str:
        """Engine name used in the report."""

    @property
    def version(self) -> str:
        """Engine version used in the report."""

    @property
    def dof_names(self) -> Sequence[str]:
        """Name of the coordinate behind each velocity."""

    @property
    def linear_dofs(self) -> Sequence[bool]:
        """True where a velocity is translational (m/s), not angular (rad/s)."""

    @property
    def armature(self) -> np.ndarray:
        """Joint-space inertia added to the diagonal of the mass matrix."""

    def segments(self) -> Mapping[str, EngineSegment]:
        """Every compiled segment by name, including massless ones."""

    def segment_of(self, body: str) -> str:
        """Segment that carries a specification body."""

    def body_poses(self, configuration: np.ndarray) -> Mapping[str, np.ndarray]:
        """4x4 world pose of every specification body, in coordinate order."""

    def set_pose(self, configuration: np.ndarray) -> None:
        """Move to a pose and refresh Jacobians and the mass matrix."""

    def segment_frame(self, segment: str) -> np.ndarray:
        """4x4 world pose of a segment's frame at the current pose."""

    def jacobians(
        self, segment: str, point_world_m: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """``(3, dofs)`` world linear and angular Jacobians at a world point."""

    def mass_matrix(self) -> np.ndarray:
        """Dense unconstrained mass matrix at the current pose."""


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
    """Parity of one specification; armature is keyed by coordinate name."""

    spec_sha256: str
    engine: str
    engine_version: str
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


def _drawn_solid(mass_kg: float, matrix: np.ndarray) -> RigidInertia:
    """Uniform ellipsoid: ``I = m/5 (tr(S) E - S)`` with ``S = M M^T``."""
    second = matrix[:3, :3] @ matrix[:3, :3].T
    tensor = mass_kg / 5 * (np.trace(second) * np.eye(3) - second)
    return RigidInertia(mass_kg, tuple(matrix[:3, 3]), tensor)


def _drawn_segments(
    view: InertiaView,
    matrices: Sequence[np.ndarray | None],
    engine: InertiaEngine,
    known: Mapping[str, EngineSegment],
) -> tuple[dict[str, RigidInertia], dict[str, list[str]]]:
    """Drawn solids combined per segment, and the solids left undrawn."""
    solids: dict[str, list[RigidInertia]] = {}
    undrawn: dict[str, list[str]] = {}
    for record, matrix in zip(view.document["solids"], matrices, strict=True):
        segment = engine.segment_of(record["body"])
        if segment not in known:
            raise ValueError(f"{record['body']} is in no listed segment: {segment}")
        if matrix is None:
            undrawn.setdefault(segment, []).append(record["solid"])
            continue
        to_segment = np.linalg.inv(engine.segment_frame(segment))
        placed = _drawn_solid(record["mass_kg"], to_segment @ matrix)
        solids.setdefault(segment, []).append(placed)
    return {name: combine_inertias(x) for name, x in solids.items()}, undrawn


def _matrix_parity(
    engine: InertiaEngine,
    drawn: Mapping[str, RigidInertia],
    sample: int,
    samples: int,
) -> MatrixParity:
    """Project drawn kinetic energy into the engine's velocity coordinates."""
    rebuilt = np.diag(engine.armature)
    for segment, local in drawn.items():
        world = local.expressed_in(engine.segment_frame(segment))
        # Evaluate at the drawn COM, never the compiled body's inertial site.
        linear, angular = engine.jacobians(segment, np.asarray(world.com_m))
        rebuilt += world.mass_kg * (linear.T @ linear)
        rebuilt += angular.T @ world.inertia_com_kg_m2 @ angular

    integrated = np.asarray(engine.mass_matrix())
    if integrated.shape != rebuilt.shape:
        raise ValueError(f"mass matrix is {integrated.shape}, expected {rebuilt.shape}")
    error = np.abs(rebuilt - integrated)
    error[~np.isfinite(error)] = np.inf
    i, j = np.unravel_index(error.argmax(), error.shape)
    linear_count = int(engine.linear_dofs[i]) + int(engine.linear_dofs[j])
    units = ("kg·m²", "kg·m", "kg")[linear_count]
    return MatrixParity(float(error[i, j]), sample, (int(i), int(j)), units, samples)


def check_inertia_parity(
    spec_bytes: bytes,
    engine: InertiaEngine,
    drawn_matrices: DrawnMatrices,
    *,
    samples: int = 3,
    seed: int = 0,
) -> ViewParity:
    """Parity of the drawn view against one engine at synthetic poses.

    Args:
        spec_bytes: Specification the engine's model is compiled from.
        engine: Readings of the compiled model.
        drawn_matrices: The renderer's transform of every solid at a sample.
        samples: Number of random poses; errors are the largest over them.
        seed: Seed of the poses.

    Raises:
        ValueError: If ``samples`` is below one, the specification is invalid, a
            body is in no listed segment or the mass matrix has the wrong shape.
    """
    if samples < 1:
        raise ValueError("samples must be at least 1")
    coordinates = len(json.loads(spec_bytes)["coordinate_order"])
    q = np.random.default_rng(seed).uniform(
        -_SYNTHETIC_RANGE, _SYNTHETIC_RANGE, (samples, coordinates)
    )
    view = build_inertia_view(spec_bytes, q, engine.body_poses)
    compiled = engine.segments()
    com_error = dict.fromkeys(compiled, 0.0)
    inertia_error = dict.fromkeys(compiled, 0.0)
    drawn_mass = dict.fromkeys(compiled, 0.0)
    undrawn: dict[str, list[str]] = {}
    comparisons = []
    for sample, row in enumerate(q):
        engine.set_pose(np.asarray(row))
        drawn, missed = _drawn_segments(
            view, drawn_matrices(view, sample), engine, compiled
        )
        comparisons.append(_matrix_parity(engine, drawn, sample, samples))
        undrawn.update(missed)
        for name, segment in compiled.items():
            seen = drawn.get(name, _EMPTY)
            expected = segment.inertia
            drawn_mass[name] = seen.mass_kg
            com_error[name] = max(
                com_error[name],
                float(np.linalg.norm(np.subtract(seen.com_m, expected.com_m))),
            )
            difference = seen.inertia_com_kg_m2 - expected.inertia_com_kg_m2
            inertia_error[name] = max(
                inertia_error[name], float(np.abs(difference).max())
            )
    segments = tuple(
        SegmentParity(
            name,
            segment.bodies,
            drawn_mass[name],
            segment.inertia.mass_kg,
            com_error[name],
            inertia_error[name],
            tuple(undrawn.get(name, ())),
        )
        for name, segment in compiled.items()
        if segment.inertia.mass_kg > 0 or drawn_mass[name] > 0 or name in undrawn
    )
    armature = {
        engine.dof_names[dof]: float(engine.armature[dof])
        for dof in np.flatnonzero(engine.armature)
    }
    return ViewParity(
        hashlib.sha256(spec_bytes).hexdigest(),
        engine.name,
        engine.version,
        segments,
        armature,
        max(comparisons, key=lambda item: item.max_error),
    )


def markdown_table(result: ViewParity) -> str:
    """Per-segment pass table, then total mass and armature."""
    lines = [
        f"Spec SHA-256 `{result.spec_sha256[:16]}`, "
        f"{result.engine} {result.engine_version}",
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
