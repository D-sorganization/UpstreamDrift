"""One-way replay of posed club_chain_meshes as a single Blender skin (#18278)."""

from __future__ import annotations

from typing import Any
import re

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
# Float32 course-space export roundoff, in metres. No physical fit tolerance.
_EPS = 2e-6
_SIDES = 24


def _unit(v: Array) -> Array:
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.isfinite(length).all() or np.any(length < 1e-9):
        raise ValueError("invalid shaft length or curvature")
    return v / length


def _check(a: Array, b: Array, label: str) -> None:
    if not np.all(np.linalg.norm(a - b, axis=-1) <= _EPS):
        raise ValueError(f"shaft {label} mismatch")


def _tube(nodes: Array, radii: Array, radial: Array) -> Array:
    """Sweep shared rings normal to angle bisectors, transporting the first spoke."""
    spans = np.diff(nodes, axis=1)
    directions = _unit(spans)
    bisectors = _unit(directions[:, :-1] + directions[:, 1:])
    tangent = np.concatenate((directions[:, :1], bisectors, directions[:, -1:]), axis=1)
    # Ring projections may not consume the entire intervening span.
    reach = radii * np.linalg.norm(
        np.cross(tangent, np.concatenate((directions[:, :1], directions), axis=1)),
        axis=-1,
    )
    if np.any(reach[:, :-1] + reach[:, 1:] >= np.linalg.norm(spans, axis=-1)):
        raise ValueError("shaft curvature folds the tube")
    spokes = [_unit(radial)]
    for i in range(1, tangent.shape[1]):
        # Householder reflection in the bisector plane transports a normal
        # by the minimal rotation between consecutive tangents.
        axis = _unit(tangent[:, i - 1] + tangent[:, i])
        prev = spokes[-1]
        spokes.append(prev - 2 * axis * np.sum(axis * prev, axis=-1, keepdims=True))
    u = np.stack(spokes, axis=1)
    v = np.cross(tangent, u)
    phi = (np.arange(_SIDES) * 2 * np.pi / _SIDES)[:, None]
    ring = u[:, :, None] * np.cos(phi) + v[:, :, None] * np.sin(phi)
    return nodes[:, :, None] + radii[:, None, None] * ring


def _faces(stations: int) -> list[list[int]]:
    faces: list[list[int]] = []
    for j in range((stations - 1) * _SIDES):
        k = j + 1 if (j + 1) % _SIDES else j + 1 - _SIDES
        faces.extend(([j, k, k + _SIDES], [j, k + _SIDES, j + _SIDES]))
    return faces


def deform(scene: dict[str, Any], poses: dict[str, Any]) -> bool:
    """Replace chain geoms and their X/R columns together, preserving all samples."""
    geoms = scene["geoms"]
    links = sorted(
        (int(match[1]), i)
        for i, g in enumerate(geoms)
        if (match := re.search(r"_shaft_link(\d+)$", g["name"]))
    )
    if not links:
        return False
    if [n for n, _ in links] != list(range(len(links))):
        raise ValueError("incomplete shaft link sequence")
    (root,) = [i for i, g in enumerate(geoms) if g["name"].endswith("_shaft")]
    (head,) = [
        i
        for i, g in enumerate(geoms)
        if re.fullmatch(r"visual_vmesh_\d+_head", g["name"])
    ]
    indices = [root, *(i for _, i in links)]
    x = np.asarray(poses["X"], dtype=float)
    r = np.asarray(poses["R"], dtype=float).reshape(len(x), len(geoms), 3, 3)
    # tapered_tube exports equal-sized rings then both centre vertices, tip first.
    pieces = np.asarray([geoms[i]["verts"] for i in indices], dtype=float)
    ends = pieces[:, -2:]
    rings = pieces[:, :-2].reshape(len(indices), 2, -1, 3)
    _check(rings.mean(axis=2), ends, "cap")
    radius = np.linalg.norm(rings[:, :, 0] - ends, axis=-1)
    if not np.all(radius > 0) or not np.isfinite(radius).all():
        raise ValueError("invalid shaft radius")
    caps = ends @ r[:, indices].swapaxes(-1, -2) + x[:, indices, None]
    _check(caps[:, :-1, 0], caps[:, 1:, 1], "joint")
    nodes = np.concatenate((caps[:, :1, 1], caps[:, :, 0]), axis=1)
    # Both standard and blended hosels include their top centre in the head mesh.
    # Bind once in the independent head frame and check every subsequent pose.
    verts = np.asarray(geoms[head]["verts"], dtype=float)
    local = (nodes[0, -1] - x[0, head]) @ r[0, head]
    seat = verts[np.argmin(np.linalg.norm(verts - local, axis=1))]
    _check(nodes[:, -1], x[:, head] + r[:, head] @ seat, "hosel")
    tip_span = nodes[:, -1] - nodes[:, -2]
    _check(tip_span, r[:, head] @ (tip_span[0] @ r[0, head]), "hosel axis")
    radial = r[:, root] @ (rings[0, 1, 0] - ends[0, 1])
    tube = _tube(nodes, np.r_[radius[0, 1], radius[:, 0]], radial)
    old = poses["V"]
    tube = tube.astype(old.dtype)
    _check(tube.astype(float).mean(axis=2), nodes, "mesh-to-solver")
    keep = [i for i in range(len(geoms)) if i not in indices]
    scene["skins"].append(
        {
            "name": "shaft_tube",
            "mat": geoms[root]["mat"],
            "va": old.shape[1],
            "vn": nodes.shape[1] * _SIDES,
            "faces": _faces(nodes.shape[1]),
        }
    )
    scene["geoms"] = [geoms[i] for i in keep]
    poses["V"] = np.concatenate((old, tube.reshape(len(x), -1, 3)), axis=1)
    for key in ("X", "R"):
        poses[key] = poses[key][:, keep]
    return True
