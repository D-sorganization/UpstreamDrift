"""Neutral-stance foot inertia estimates for the three-link spec (#18149).

The whole-foot row is the constraint. Link mass shares and the two end
centres come from the source spec. End radii are explicit generic priors.
See docs/development/full_body_models/FOOT_INERTIA.md for conventions.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, cast

import numpy as np

from src.shared.python.anthropometrics.estimators.from_inertia_calc import (
    inertia_from_ellipsoid,
    inertia_from_gyration_radii,
)
from src.shared.python.biomechanics.club_inertia_partition import (
    RigidInertia,
    combine_inertias,
)
from src.shared.python.body_part_viz.inertia_geometry import (
    finite_real_array,
    inertia_ellipsoid,
)
from src.shared.python.body_segment_parameters.de_leva_1996 import match_row

_CLOSURE_ATOL = 1e-12


def _positive(value: Any, name: str) -> float:
    number = finite_real_array(value, name)
    if number.shape != () or number <= 0:
        raise ValueError(f"{name} must be one positive number")
    return float(number)


def _target(spec: Mapping[str, Any]) -> tuple[RigidInertia, float]:
    """Whole foot in calcaneus axes (forward, dorsal, right), origin at heel."""
    row = spec["anthropometry"]["segments"]["foot"]
    length = _positive(row["length_m"], "length_m")
    fraction = _positive(row["mass_fraction"], "mass_fraction")
    cm = _positive(row["com_fraction"], "com_fraction")
    radii = finite_real_array(row["radii"], "radii")
    if radii.shape != (3,) or not any(
        match_row(sex, fraction, cm, radii.tolist()) == "foot_heel_ttip"
        for sex in ("male", "female")
    ):
        raise ValueError("foot requires a complete heel-to-toe Table 4 row")
    mass = _positive(spec["subject"]["mass_kg"], "mass_kg") * fraction
    sagittal, transverse, longitudinal = radii.tolist()
    tensor = inertia_from_gyration_radii(
        mass, length, (longitudinal, sagittal, transverse)
    )
    return RigidInertia(mass, (cm * length, 0.1 * length, 0.0), tensor), length


def _offset(spec: Mapping[str, Any], parent: str, child: str) -> np.ndarray:
    """Child origin in parent axes at zero joint angle for aligned foot links."""
    joints = [
        j for j in spec["joints"] if j["child"] == child and j["parent"] == parent
    ]
    if len(joints) != 1:
        raise ValueError(f"expected one joint from {parent} to {child}")
    base = finite_real_array(joints[0]["parent_to_base"], "parent_to_base")
    follower = finite_real_array(joints[0]["child_to_follower"], "child_to_follower")
    for frame in (base, follower):
        if (
            frame.shape != (4, 4)
            or not np.array_equal(frame[3], [0, 0, 0, 1])
            or not np.allclose(
                frame[:3, :3].T @ frame[:3, :3], np.eye(3), atol=1e-10, rtol=0
            )
            or np.linalg.det(frame[:3, :3]) < 0
        ):
            raise ValueError(f"{child} requires rigid joint frames")
    if not np.array_equal(base[:3, :3], follower[:3, :3]):
        raise ValueError(f"{child} requires aligned neutral axes")
    return base[:3, 3] - follower[:3, 3]


def _solid(spec: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    """Reject ambiguous or displaced solids before interpreting body coordinates."""
    bodies = [body for body in spec["bodies"] if body["name"] == name]
    if len(bodies) != 1 or len(bodies[0]["solids"]) != 1:
        raise ValueError(f"expected one body and solid for {name}")
    solid: Mapping[str, Any] = bodies[0]["solids"][0]
    if not np.array_equal(finite_real_array(solid["placement"], name), np.eye(4)):
        raise ValueError(f"{name} requires identity solid placement")
    return solid


def _check_part(name: str, part: RigidInertia, length: float, limit: float) -> None:
    """Require strictly realizable moments and bounded radii of gyration."""
    shape = inertia_ellipsoid(part.mass_kg, part.inertia_com_kg_m2)
    if np.min(shape.squared_semi_axes_m2) <= 0:
        raise ValueError(f"{name} has no solid inertia solution")
    ratios = np.sqrt(shape.principal_moments_kg_m2 / part.mass_kg) / length
    if not 0.02 < ratios.min() <= ratios.max() < limit:
        raise ValueError(f"{name} has implausible gyration radii")


def _allocate(
    whole: RigidInertia, length: float, masses: np.ndarray, points: np.ndarray
) -> list[RigidInertia]:
    """Assign end tensors and solve for the central tensor in the common frame."""
    # First include all parallel-axis terms with a point mass at the heel COM.
    radius = 0.09 * length
    tensors = [
        inertia_from_ellipsoid(float(masses[0]), radius, radius, radius),
        np.zeros((3, 3)),
        inertia_from_ellipsoid(
            float(masses[2]), 0.12 * length, 0.055 * length, 0.16 * length
        ),
    ]
    placed = [
        RigidInertia(float(mass), tuple(point), tensor)
        for mass, point, tensor in zip(masses, points, tensors, strict=True)
    ]
    residual = whole.inertia_com_kg_m2 - combine_inertias(placed).inertia_com_kg_m2
    placed[1] = RigidInertia(float(masses[1]), tuple(points[1]), residual)
    total = combine_inertias(placed)
    for actual, expected in (
        (total.mass_kg, whole.mass_kg),
        (total.com_m, whole.com_m),
        (total.inertia_com_kg_m2, whole.inertia_com_kg_m2),
    ):
        if not np.allclose(actual, expected, rtol=0, atol=_CLOSURE_ATOL):
            raise ValueError("split does not recover the whole foot")
    return placed


def foot_inertias(spec: Mapping[str, Any], side: str) -> dict[str, RigidInertia]:
    """Return three replacement mass properties in their own body frames.

    Requires a heel-origin, aligned neutral foot and a complete subject foot
    row. Raises ValueError if the prescribed end bodies leave an impossible
    middle body. Does not mutate the input or change contact geometry.
    """
    if side not in ("l", "r"):
        raise ValueError("side must be l or r")
    whole, length = _target(spec)
    talus, heel, toes = (f"{part}_{side}" for part in ("talus", "calcn", "toes"))
    names = (talus, heel, toes)
    solids = [_solid(spec, name) for name in names]
    shares = np.array([_positive(s["mass_kg"], "mass_kg") for s in solids])
    masses = whole.mass_kg * (shares / shares.sum())
    centres = [finite_real_array(s["com_m"], "com_m") for s in solids]
    if any(c.shape != (3,) for c in centres):
        raise ValueError("com_m must be a 3-vector")
    offsets = (-_offset(spec, talus, heel), np.zeros(3), _offset(spec, heel, toes))
    points = np.array(centres) + offsets
    points[1] = (
        whole.mass_kg * np.asarray(whole.com_m)
        - masses[0] * points[0]
        - masses[2] * points[2]
    ) / masses[1]

    placed = _allocate(whole, length, masses, points)
    result = {}
    for name, part, offset, limit in zip(
        names, placed, offsets, (0.10, 0.35, 0.20), strict=True
    ):
        _check_part(name, part, length, limit)
        local = np.asarray(part.com_m) - offset
        result[name] = RigidInertia(part.mass_kg, tuple(local), part.inertia_com_kg_m2)
    return result


def with_foot_inertias(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of ``spec`` with the partitioned foot mass properties.

    Opt-in; the values are an unvalidated generic estimate, not a measurement.
    Preconditions, raising ``ValueError``: ``foot_inertias`` accepts both sides
    and each foot solid already stores an inertia tensor. Postconditions: only
    ``mass_kg``, ``com_m`` and ``inertia_com_kg_m2`` of the six foot solids
    differ, as plain JSON types; the input is untouched.
    """
    if not isinstance(spec, Mapping):
        raise ValueError("spec must be a Mapping")
    result = copy.deepcopy(dict(spec))
    try:
        parts = {**foot_inertias(spec, "r"), **foot_inertias(spec, "l")}
    except (KeyError, TypeError) as error:
        raise ValueError(f"spec is missing foot data: {error}") from error
    for name, part in parts.items():
        solid = cast("dict[str, Any]", _solid(result, name))
        if "inertia_com_kg_m2" not in solid:
            raise ValueError(f"{name} solid has no inertia_com_kg_m2 to replace")
        solid["mass_kg"] = float(part.mass_kg)
        solid["com_m"] = np.asarray(part.com_m, dtype=float).tolist()
        solid["inertia_com_kg_m2"] = part.inertia_com_kg_m2.tolist()
    return result
