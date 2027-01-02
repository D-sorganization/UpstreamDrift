"""The skinned golfer, posed per captured row, as ready-made meshes.

Reads an already posed mesh archive (``V`` skin vertices per sampled frame,
``X``/``R`` rigid part origins and rotations, ``us`` captured row of each sample)
and its static description (faces and materials). It computes no physics.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
from numpy.typing import NDArray

from .pose import PoseTrack, group_of


@dataclass(frozen=True)
class Surface:
    """One posed piece of the golfer."""

    name: str
    data: Any  # pyvista PolyData
    colour: tuple[float, float, float]


def _cells(faces: NDArray[np.int64]) -> NDArray[np.int64]:
    return np.column_stack([np.full(len(faces), 3), faces]).ravel()


def _segment_distance(points: NDArray, ends: NDArray) -> NDArray:
    start, axis = ends[0], ends[1] - ends[0]
    length = float(axis @ axis)
    t = np.clip((points - start) @ axis / length, 0, 1) if length else 0.0
    return np.linalg.norm(points - start - np.outer(t, axis), axis=1)


@dataclass(frozen=True)
class Golfer:
    """Posed skin and rigid parts of one swing."""

    rows: NDArray[np.float64]  # captured row of each sample, increasing, unique
    skin: NDArray[np.float32]  # (samples, vertices, 3)
    origins: NDArray[np.float32]  # (samples, rigid, 3)
    rotations: NDArray[np.float32]  # (samples, rigid, 9)
    skins: tuple[tuple[str, slice, NDArray, tuple], ...]
    rigid: tuple[tuple[str, NDArray, NDArray, tuple], ...]

    @classmethod
    def load(cls, mesh: Path, static: Path) -> Golfer:
        """Load the posed archive and its static description."""
        info = json.loads(Path(static).read_text(encoding="utf-8"))
        colours: Mapping[str, Any] = info["mats"]

        def colour(name: str) -> tuple[float, float, float]:
            r, g, b = colours[name]["rgba"][:3]
            return (r, g, b)

        skins = tuple(
            (
                s["name"],
                slice(s["va"], s["va"] + s["vn"]),
                np.asarray(s["faces"], int),
                colour(s["mat"]),
            )
            for s in info["skins"]
        )
        rigid = tuple(
            (
                g["name"],
                np.asarray(g["verts"], float),
                np.asarray(g["faces"], int),
                colour(g["mat"]),
            )
            for g in info["geoms"]
        )
        with np.load(mesh, allow_pickle=False) as data:
            rows, skin = data["us"], data["V"]
            origins, rotations = data["X"], data["R"]
        if len(rows) != len(skin) or len(rows) < 2:
            raise ValueError("mesh samples must match their captured rows")
        # A clip may revisit rows (a replay at the end): keep one sample of each.
        rows, first = np.unique(rows, return_index=True)
        skin, origins, rotations = skin[first], origins[first], rotations[first]
        if origins.shape[1] != len(rigid):
            raise ValueError("mesh and static description disagree on rigid parts")
        return cls(rows, skin, origins, rotations, skins, rigid)

    def _at(self, row: float) -> tuple[int, int, float]:
        high = int(np.clip(np.searchsorted(self.rows, row), 1, len(self.rows) - 1))
        low = high - 1
        span = self.rows[high] - self.rows[low]
        return low, high, float(np.clip((row - self.rows[low]) / span, 0, 1))

    def surfaces(self, row: float) -> list[Surface]:
        """Every piece posed at captured ``row``, in the course frame."""
        low, high, w = self._at(row)
        vertices = (1 - w) * self.skin[low] + w * self.skin[high]
        out = [
            Surface(name, pv.PolyData(vertices[part], _cells(faces)), colour)
            for name, part, faces, colour in self.skins
        ]
        near = high if w > 0.5 else low
        for index, (name, local, faces, colour) in enumerate(self.rigid):
            turn = self.rotations[near, index].reshape(3, 3)
            placed = local @ turn.T + self.origins[near, index]
            out.append(Surface(name, pv.PolyData(placed, _cells(faces)), colour))
        return out

    def split(
        self, row: float, pose: PoseTrack, groups: frozenset[str]
    ) -> tuple[list[Surface], list[Surface]]:
        """Pieces in the named body groups, and the rest.

        A face belongs to the group of the pose segment nearest its first vertex.
        """
        names = list(pose.segments)
        at = int(np.clip(round(row), 0, len(pose.time_s) - 1))
        inside = np.array([group_of(n.split("#")[0]) in groups for n in names])
        shown: list[Surface] = []
        rest: list[Surface] = []
        for surface in self.surfaces(row):
            points = np.asarray(surface.data.points, float)
            distances = [_segment_distance(points, pose.segments[n][at]) for n in names]
            keep = inside[np.argmin(distances, axis=0)]
            faces = surface.data.faces.reshape(-1, 4)[:, 1:]
            mine = keep[faces[:, 0]]
            for target, chosen in ((shown, faces[mine]), (rest, faces[~mine])):
                if len(chosen):
                    data = pv.PolyData(points, _cells(chosen))
                    target.append(Surface(surface.name, data, surface.colour))
        return shown, rest
