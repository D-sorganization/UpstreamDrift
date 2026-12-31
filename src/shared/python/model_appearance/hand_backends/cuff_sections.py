"""Cuff rings cut from the real skinned hand, for the wrist gate (#15329).

:mod:`wrist_blend_gate` judges paired forearm and hand rings but does not say
where they come from. Here they are cut from a hand mesh: level sections of the
**rest** skin either side of the wrist, sampled at shared azimuths and carried
to the posed skin by the triangle edges they lie on. A pair of points is thus
the same two places on the skin at every bend, and each longitudinal edge is
compared with its own rest length. Nothing here moves a vertex or judges a
measure; where to cut comes from ``cuff_sections_15329`` in
``scripts/config/hand_visual_quality.json``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.model_appearance.hand_backends.skinning import (
    SkinnedHandAsset,
    bone_transforms,
    pose_vertices,
    rotation_about_axis,
    vertex_normals,
)
from src.shared.python.model_appearance.hand_backends.wrist_blend_gate import (
    CuffStepMetric,
    measure_cuff_surface_step,
)

Array = NDArray[np.float64]
_EXTENSION_AXIS = np.array([1.0, 0.0, 0.0])  # radial, as the hand's wrist bend
_MIN_POINTS = 4


@dataclass(frozen=True)
class CuffSectionSettings:
    """Where the wrist is cut: distal stations from the wrist joint, in metres,
    in ascending order, and how many points each section is sampled at."""

    stations_m: tuple[float, ...]
    points: int

    def __post_init__(self) -> None:
        if isinstance(self.points, bool) or not isinstance(self.points, int):
            raise TypeError("points must be an integer")
        if self.points < _MIN_POINTS:
            raise ValueError(f"points must be at least {_MIN_POINTS}")
        stations = self.stations_m
        if len(stations) < 2 or not all(math.isfinite(s) for s in stations):
            raise ValueError("stations_m must be two or more finite stations")
        if any(b <= a for a, b in pairwise(stations)):
            raise ValueError("stations_m must ascend")
        if not stations[0] < 0.0 < stations[-1]:
            raise ValueError("stations_m must lie on both sides of the wrist")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> CuffSectionSettings:
        """Read ``cuff_sections_15329``. Raises ``KeyError``/``ValueError``."""
        return cls(tuple(float(s) for s in raw["stations_m"]), raw["points"])


@dataclass(frozen=True)
class _Section:
    """Points on one level section, each a blend of four skin vertices."""

    vertex_ids: NDArray[np.int64]  # (points, 4)
    weights: Array  # (points, 4), rows sum to 1

    def of(self, values: Array) -> Array:
        """Per-vertex ``values`` carried to the section's points."""
        return np.einsum("pk,pkj->pj", self.weights, values[self.vertex_ids])


def _cut(asset: SkinnedHandAsset, level: float, points: int) -> _Section:
    """The section of the rest skin at distal height ``level``.

    Precondition: the section goes once round the wrist (``ValueError`` if the
    skin does not reach ``level``). Point ``i`` of every section lies at the
    same azimuth about its section's middle, so points of two sections pair up.
    """
    rest, faces = asset.rest_vertices, asset.faces
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    height = rest[:, 1] - level
    edges = edges[(height[edges[:, 0]] < 0.0) != (height[edges[:, 1]] < 0.0)]
    if len(edges) < _MIN_POINTS:
        raise ValueError(f"the skin has no section at {level:.4g} m")
    near, far = height[edges[:, 0]], height[edges[:, 1]]
    share = near / (near - far)
    on_edge = np.column_stack([1.0 - share, share])
    crossing = np.einsum("ek,ekj->ej", on_edge, rest[edges])
    centre = (crossing.min(axis=0) + crossing.max(axis=0)) / 2.0
    azimuth = np.arctan2(crossing[:, 2] - centre[2], crossing[:, 0] - centre[0])
    order = np.argsort(azimuth)
    azimuth, edges, on_edge = azimuth[order], edges[order], on_edge[order]
    wanted = np.linspace(-np.pi, np.pi, points, endpoint=False)
    after = np.searchsorted(azimuth, wanted) % len(azimuth)
    before = after - 1  # -1 wraps to the last crossing
    span = np.mod(azimuth[after] - azimuth[before], 2.0 * np.pi)
    if (span <= 0.0).any() or (span >= np.pi).any():
        raise ValueError(f"the section at {level:.4g} m does not go round the wrist")
    toward = (np.mod(wanted - azimuth[before], 2.0 * np.pi) / span)[:, None]
    return _Section(
        np.hstack([edges[before], edges[after]]),
        np.hstack([on_edge[before] * (1.0 - toward), on_edge[after] * toward]),
    )


def measure_cuff_sections(
    asset: SkinnedHandAsset,
    posed_vertices: Array,
    settings: CuffSectionSettings,
    *,
    wrist_bend_deg: float,
) -> CuffStepMetric:
    """The worst cuff measures of ``posed_vertices`` over neighbouring sections.

    Precondition: ``posed_vertices`` is a pose of ``asset``'s own vertices, in
    any rigid frame. Postcondition: each measure is the worst over all pairs of
    neighbouring stations, so the metric bounds every one of them.
    """
    posed = np.asarray(posed_vertices, dtype=np.float64)
    if posed.shape != asset.rest_vertices.shape or not np.isfinite(posed).all():
        raise ValueError("posed_vertices must be a finite pose of the asset")
    normals = vertex_normals(posed, asset.faces)
    wrist = float(asset.bone_heads[asset.bone_index("wrist"), 1])
    cuts = [_cut(asset, wrist + s, settings.points) for s in settings.stations_m]
    found = [
        measure_cuff_surface_step(
            proximal_ring_m=near.of(posed),
            distal_ring_m=far.of(posed),
            proximal_normals=near.of(normals),
            distal_normals=far.of(normals),
            rest_edge_length_m=np.linalg.norm(
                far.of(asset.rest_vertices) - near.of(asset.rest_vertices), axis=1
            ),
            wrist_bend_deg=wrist_bend_deg,
        )
        for near, far in pairwise(cuts)
    ]
    return CuffStepMetric(
        wrist_bend_deg=float(wrist_bend_deg),
        max_radial_step_m=max(m.max_radial_step_m for m in found),
        max_dihedral_step_deg=max(m.max_dihedral_step_deg for m in found),
        min_edge_stretch=min(m.min_edge_stretch for m in found),
        max_edge_stretch=max(m.max_edge_stretch for m in found),
    )


def sweep_wrist_extension(
    asset: SkinnedHandAsset, settings: CuffSectionSettings, bends_deg: Sequence[float]
) -> tuple[CuffStepMetric, ...]:
    """The cuff of ``asset`` with its wrist extended by each of ``bends_deg``.

    Only the wrist bends: the forearm turns and the hand keeps its attitude, as
    the drawn hand's wrist does. Postcondition: one metric per bend, in order.
    """
    out = []
    for bend in bends_deg:
        turn = rotation_about_axis(_EXTENSION_AXIS, math.radians(bend))
        pose = bone_transforms(asset, {"forearm": turn, "wrist": turn.T})
        posed = pose_vertices(asset, pose)
        out.append(measure_cuff_sections(asset, posed, settings, wrist_bend_deg=bend))
    return tuple(out)


__all__ = ["CuffSectionSettings", "measure_cuff_sections", "sweep_wrist_extension"]
