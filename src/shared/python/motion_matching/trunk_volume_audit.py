"""Trunk and shoulder-girdle volume and overlap audit (#15279).

Companion to :mod:`trunk_mass_audit`. It reports the volume of each trunk and
girdle body, the overlap of every pair and the volume of their union, so space
that belongs to more than one body is a number instead of a guess.

Geometry is the analytic primitives the spec declares: the ``visual_hints``
ellipsoids for the trunk and the hub-to-shoulder capsules for the clavicles.
Each is stored in its own body frame, so all are placed in the world at the zero
pose before they are compared. No visual mesh is integrated (guardrail #15259)
and no mass is derived from a volume. Reference: design manual chapter
``70-trunk-girdle-volume``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from itertools import combinations
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .full_body_v2 import neutral_body_poses
from .trunk_mass_audit import (
    ANATOMICAL_SOLIDS,
    _finite_real,
    _validate_solid_owners,
    anatomical_solid_key,
)
from .visual_skeleton import Capsule, Shape, VisualSkeleton, derive_visual_skeleton

Array = NDArray[np.float64]

#: Setting: edge of the cubic quadrature cells.
DEFAULT_GRID_SPACING_M = 0.004
#: Setting: largest gridded-against-analytic volume error of any single body.
MAX_QUADRATURE_RELATIVE_ERROR = 0.01
#: Setting: largest number of cells, which bounds total quadrature work.
MAX_GRID_CELLS = 20_000_000
#: Setting: bound temporary point and membership arrays independently of spacing.
MAX_BATCH_CELLS = 65_536


@dataclass(frozen=True)
class _Primitive:
    """A solid in the world frame: volume, bounding box and membership test."""

    volume_m3: float
    lower_m: Array
    upper_m: Array
    contains: Callable[[Array], NDArray[np.bool_]]


@dataclass(frozen=True)
class TrunkGirdleVolumeAudit:
    """Volumes and overlaps of the trunk and girdle bodies at the zero pose."""

    volume_m3: Mapping[str, float]
    overlap_m3: Mapping[tuple[str, str], float]
    union_volume_m3: float
    quadrature_relative_error: float
    grid_spacing_m: float

    @property
    def repeated_volume_m3(self) -> float:
        """Summed body volume minus the union: space counted more than once."""
        return float(sum(self.volume_m3.values())) - self.union_volume_m3

    def overlap_between(self, first: str, second: str) -> float:
        """Overlap of two bodies in either order; ``KeyError`` when unknown."""
        if (first, second) in self.overlap_m3:
            return self.overlap_m3[first, second]
        return self.overlap_m3[second, first]

    def report(self) -> str:
        """Plain-text audit: body volumes, overlapping pairs and the union."""
        return "\n".join(
            [
                "Trunk and shoulder-girdle volume audit (zero pose, "
                f"{self.grid_spacing_m:g} m grid)",
                *(f"  {k}: {v:.6f} m3" for k, v in self.volume_m3.items()),
                "  overlaps:",
                *(
                    f"    {a} & {b}: {v:.6f} m3"
                    for (a, b), v in self.overlap_m3.items()
                    if v > 0.0
                ),
                f"  union: {self.union_volume_m3:.6f} m3",
                f"  counted more than once: {self.repeated_volume_m3:.6f} m3",
                f"  largest grid error: {self.quadrature_relative_error:.3%}",
            ]
        )


def _ellipsoid(shape: Shape, pose: Array) -> _Primitive:
    if shape.kind != "ellipsoid":
        raise ValueError(f"{shape.label} must be an ellipsoid, got {shape.kind!r}")
    rotation, half = pose[:3, :3], np.asarray(shape.half_size_m)
    center = rotation @ np.asarray(shape.center_m) + pose[:3, 3]
    reach = np.linalg.norm(rotation * half, axis=1)

    def contains(points: Array) -> NDArray[np.bool_]:
        local = (points - center) @ rotation / half
        return np.einsum("ij,ij->i", local, local) <= 1.0

    volume = 4.0 / 3.0 * math.pi * float(np.prod(half))
    return _Primitive(volume, center - reach, center + reach, contains)


def _capsule(capsule: Capsule, pose: Array) -> _Primitive:
    start, end = (
        pose[:3, :3] @ np.asarray(p) + pose[:3, 3]
        for p in (capsule.start_m, capsule.end_m)
    )
    axis, radius, length = end - start, capsule.radius_m, capsule.length_m()

    def contains(points: Array) -> NDArray[np.bool_]:
        along = np.clip((points - start) @ axis / length**2, 0.0, 1.0)
        gap = points - start - along[:, None] * axis
        return np.einsum("ij,ij->i", gap, gap) <= radius**2

    return _Primitive(
        math.pi * radius**2 * (length + 4.0 / 3.0 * radius),
        np.minimum(start, end) - radius,
        np.maximum(start, end) + radius,
        contains,
    )


def _primitive(
    solid: str, body: str, skeleton: VisualSkeleton, pose: Array
) -> _Primitive:
    """The declared geometry of one solid: its ellipsoid, or its link capsule."""
    if solid.endswith("/clavicle"):
        capsules = [c for c in skeleton.capsules if c.body == body]
        if len(capsules) == 1:
            return _capsule(capsules[0], pose)
    else:
        shapes = [s for s in skeleton.shapes if s.label == solid]
        if len(shapes) == 1:
            return _ellipsoid(shapes[0], pose)
    raise ValueError(f"solid {solid!r} needs exactly one declared primitive")


def _primitives(document: Mapping[str, Any]) -> dict[str, _Primitive]:
    """World primitives keyed by ``<body leaf>/<solid leaf>``."""
    _validate_solid_owners(document)
    skeleton, poses = derive_visual_skeleton(document), neutral_body_poses(document)
    found: dict[str, _Primitive] = {}
    counts = dict.fromkeys(ANATOMICAL_SOLIDS, 0)
    for body in document["bodies"]:
        for solid in body.get("solids", ()):
            name = solid["name"]
            leaf = name.rsplit("/", 1)[-1]
            if leaf not in counts:
                continue
            counts[leaf] += 1
            key = anatomical_solid_key(body.get("name"), name)
            found[key] = _primitive(name, body["name"], skeleton, poses[body["name"]])
    if counts != dict(ANATOMICAL_SOLIDS) or len(found) != sum(counts.values()):
        raise ValueError(
            f"trunk/girdle solids: found {counts}, expected {dict(ANATOMICAL_SOLIDS)}"
        )
    return found


def _cell_batches(
    primitives: Mapping[str, _Primitive], spacing: float
) -> Iterator[Array]:
    """Yield the original ij-indexed midpoint grid in bounded, contiguous batches."""
    lower = np.min([p.lower_m for p in primitives.values()], axis=0)
    upper = np.max([p.upper_m for p in primitives.values()], axis=0)
    counts = np.ceil((upper - lower) / spacing)
    if float(np.prod(counts)) > MAX_GRID_CELLS:
        raise ValueError(
            f"grid_spacing_m={spacing!r} needs more than {MAX_GRID_CELLS} cells"
        )
    shape = tuple(int(n) for n in counts)
    total = math.prod(shape)
    for start in range(0, total, MAX_BATCH_CELLS):
        indices = np.arange(start, min(start + MAX_BATCH_CELLS, total))
        offsets = np.column_stack(np.unravel_index(indices, shape))
        yield lower + spacing * (offsets + 0.5)


def audit_trunk_girdle_volume(
    document: Mapping[str, Any], *, grid_spacing_m: float = DEFAULT_GRID_SPACING_M
) -> TrunkGirdleVolumeAudit:
    """Audit the trunk and girdle volumes of a composed full-body spec.

    Preconditions: ``document`` is a full-body spec with the solids in
    ``ANATOMICAL_SOLIDS`` on their declared frames, an ellipsoid hint for each
    trunk solid and one link
    capsule per clavicle; ``grid_spacing_m`` is finite, positive and fine enough
    for ``MAX_QUADRATURE_RELATIVE_ERROR``. Raises ``TypeError``/``ValueError``
    naming what is wrong.

    Postcondition: body volumes are analytic; overlaps and union are midpoint
    sums on one shared grid, whose worst single-body error is reported.
    """
    if not isinstance(document, Mapping):
        raise TypeError(f"document must be a mapping, got {type(document).__name__}")
    spacing = _finite_real(grid_spacing_m, "grid_spacing_m")
    if spacing <= 0.0:
        raise ValueError(f"grid_spacing_m must be > 0, got {spacing!r}")
    primitives = _primitives(document)
    counts = dict.fromkeys(primitives, 0)
    overlaps = dict.fromkeys(combinations(primitives, 2), 0)
    union = 0
    for points in _cell_batches(primitives, spacing):
        inside = {name: p.contains(points) for name, p in primitives.items()}
        for name, mask in inside.items():
            counts[name] += int(np.count_nonzero(mask))
        for a, b in overlaps:
            overlaps[a, b] += int(np.count_nonzero(inside[a] & inside[b]))
        union += int(np.count_nonzero(np.any(list(inside.values()), axis=0)))

    cell = spacing**3
    error = max(
        abs(counts[name] * cell / p.volume_m3 - 1.0) for name, p in primitives.items()
    )
    if error > MAX_QUADRATURE_RELATIVE_ERROR:
        raise ValueError(
            f"grid_spacing_m={spacing!r} is too coarse: volume error {error:.3%} "
            f"exceeds {MAX_QUADRATURE_RELATIVE_ERROR:.3%}"
        )
    return TrunkGirdleVolumeAudit(
        volume_m3=MappingProxyType({n: p.volume_m3 for n, p in primitives.items()}),
        overlap_m3=MappingProxyType({pair: n * cell for pair, n in overlaps.items()}),
        union_volume_m3=union * cell,
        quadrature_relative_error=error,
        grid_spacing_m=spacing,
    )


__all__ = [
    "DEFAULT_GRID_SPACING_M",
    "MAX_GRID_CELLS",
    "MAX_QUADRATURE_RELATIVE_ERROR",
    "TrunkGirdleVolumeAudit",
    "audit_trunk_girdle_volume",
]
