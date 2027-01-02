"""Opt-in iron-head inertia tensor from the drawn head mesh (#18135).

The stored iron head tensor has its smallest moment about the shaft. This module
replaces it, on request, with the tensor of the drawn head body (hosel
excluded) at uniform density, in the club-body frame. It is a geometry-derived
estimate, not a measurement, and applies to solid irons only (a hollow wood is
not a uniform solid). Mass, centre of mass and placement are not changed.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np

from src.shared.python.body_part_viz.inertia_geometry import finite_real_array
from src.shared.python.model_appearance.club_assembly import (
    ClubAssembly,
    assembly_from_spec,
)
from src.shared.python.model_appearance.club_head_mesh import (
    face_roll_rotation,
    head_to_club_rotation,
    load_club_head,
)

_HEAD_SOLID = "Clubhead"


def _head_solid(spec: Mapping[str, Any]) -> dict[str, Any]:
    """The single ``Clubhead`` solid of ``spec``, else ``ValueError``."""
    found: list[dict[str, Any]] = [
        solid
        for body in spec.get("bodies", ())
        for solid in body.get("solids", ())
        if str(solid.get("name", "")).rsplit("/", 1)[-1] == _HEAD_SOLID
    ]
    if len(found) != 1:
        raise ValueError(
            f"spec needs exactly one {_HEAD_SOLID} solid, got {len(found)}"
        )
    placement = finite_real_array(found[0].get("placement"), "placement")
    if placement.shape != (4, 4) or not np.allclose(placement[:3, :3], np.eye(3)):
        raise ValueError(f"{_HEAD_SOLID} solid axes must be the club-body axes")
    return found[0]


def _mesh_tensor(club: ClubAssembly, mass_kg: float) -> np.ndarray:
    """Head-body inertia about its centroid, rotated into the club-body frame."""
    from bunkershot3d.geometry.mass_properties import compute_mass_properties
    from bunkershot3d.geometry.mesh import TriangleMesh

    head = load_club_head(club.head_alias)
    mesh = TriangleMesh(head.head_mesh.vertices, head.head_mesh.faces)
    tensor = compute_mass_properties(mesh, mass_kg=mass_kg).inertia_kg_m2
    rotation = face_roll_rotation(club.face_roll_deg) @ head_to_club_rotation(head)
    if club.handedness == "left":
        rotation = np.diag([-1.0, 1.0, 1.0]) @ rotation
    rotated = rotation @ tensor @ rotation.T
    return np.asarray(0.5 * (rotated + rotated.T), dtype=float)


def with_mesh_head_inertia(spec: Mapping[str, Any]) -> dict[str, Any]:
    """A deep copy of ``spec`` whose iron head tensor follows the head shape.

    Preconditions, raising ``ValueError``: ``spec`` is a mapping describing an
    iron club with one ``Clubhead`` solid on the club-body axes and a positive,
    finite mass whose tensor is representable in floating point. Postconditions:
    only that solid's ``inertia_com_kg_m2`` differs and it is finite and
    positive definite; the input is untouched.
    """
    if not isinstance(spec, Mapping):
        raise ValueError("spec must be a mapping")
    result = copy.deepcopy(dict(spec))
    solid = _head_solid(result)
    club = assembly_from_spec(result)
    if club is None or not club.head_alias.startswith("iron"):
        raise ValueError("mesh head inertia applies to iron clubs only")
    mass = finite_real_array(solid.get("mass_kg"), "mass_kg")
    if mass.shape != () or mass <= 0:
        raise ValueError("mass_kg must be one positive number")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        tensor = _mesh_tensor(club, float(mass))
    # Below the smallest normal float the moments underflow and lose precision.
    if not (
        np.isfinite(tensor).all()
        and np.linalg.eigvalsh(tensor)[0] >= np.finfo(float).tiny
    ):
        raise ValueError(f"mass_kg={float(mass)!r} gives no representable tensor")
    solid["inertia_com_kg_m2"] = tensor.tolist()
    return result
