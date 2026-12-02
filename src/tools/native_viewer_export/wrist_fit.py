"""Measure how the drawn forearms meet the drawn skinned hands (panel th_c1d77e90703a).

From the meshes MuJoCo draws at the pose in ``data`` (world space): forearm
end-ring centre to the hand's cuff-rim centre, the angle between their planes,
elbow-to-end-ring over the model's elbow-to-wrist length (1.0: no "rubber
arm"), and model wrist joint to the posed hand's own wrist. The posed hand is
recovered by a Kabsch fit of its rest vertices onto the drawn ones.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.core.handedness import lead_side, subject_handedness, trail_side
from src.shared.python.model_appearance.club_assembly import assembly_from_spec
from src.shared.python.model_appearance.hand_spec import spec_grip_pose
from src.shared.python.model_appearance.skinned_club_hands import (
    forearm_cuff_m,
    forearm_reach_m,
    skinned_hand_meshes,
)

Array = NDArray[np.float64]

#: End ring: forearm vertices this far below the farthest (cap apex excluded);
#: cuff rim: hand vertices this close to the cuff plane.
_RING_DEPTH_M, _RING_APEX_M, _RIM_TOL_M = 2.5e-3, 0.5e-3, 0.3e-3


@dataclass(frozen=True)
class WristFitLimits:
    """Pass limits of the four wrist checks (all positive and finite)."""

    end_to_cuff_m: float
    tilt_deg: float
    length_tolerance: float
    joint_gap_m: float

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be positive and finite, got {value}")


@dataclass(frozen=True)
class WristFit:
    """The four measurements of one wrist at one pose (metres, degrees)."""

    end_to_cuff_m: float
    tilt_deg: float
    forearm_length_ratio: float
    joint_gap_m: float

    def failures(self, limits: WristFitLimits) -> list[str]:
        """Names of the failed checks; a non-finite value fails every check."""
        values = [self.end_to_cuff_m, self.tilt_deg, self.forearm_length_ratio - 1.0]
        values.append(self.joint_gap_m)
        finite = all(math.isfinite(v) for v in values)
        bounds = [limits.end_to_cuff_m, limits.tilt_deg, limits.length_tolerance]
        bounds.append(limits.joint_gap_m)
        names = ("end_to_cuff", "tilt", "forearm_length", "joint_gap")
        checks = zip(names, values, bounds, strict=True)
        return [n for n, v, b in checks if not (finite and abs(v) <= b)]


@dataclass(frozen=True)
class HandRest:
    """One skinned hand at rest in the club frame: mesh, wrist, reach, cuff rim."""

    vertices: Array
    wrist_m: Array
    along: Array
    rim: NDArray[np.int64]


def hand_rests(spec: Mapping[str, Any]) -> dict[str, HandRest]:
    """The ``lead``/``trail`` hands the exporter draws for ``spec`` (wrist ball
    on, no forearm skin), posed from its grip; ``ValueError`` without a club."""
    club = assembly_from_spec(spec)
    if club is None:
        raise ValueError("spec has no club to hold")
    grip = spec_grip_pose(spec)
    drawn = skinned_hand_meshes(club, with_ball=True, grip=grip)
    bare = skinned_hand_meshes(club, with_ball=False, grip=grip)
    out = {}
    for side, (wrist, along) in forearm_reach_m(club, grip).items():
        vertices = np.asarray(drawn[f"{side}_hand"].vertices, dtype=float)
        hand = vertices[: len(bare[f"{side}_hand"].vertices)]
        cuff = np.abs((hand - wrist) @ along - forearm_cuff_m()) < _RIM_TOL_M
        out[side] = HandRest(
            vertices, np.asarray(wrist), np.asarray(along), np.flatnonzero(cuff)
        )
    return out


def rigid_fit(rest: Array, posed: Array) -> tuple[Array, Array]:
    """Rotation and translation with ``posed ~= rest @ R.T + t`` (Kabsch)."""
    if rest.shape != posed.shape or rest.ndim != 2 or rest.shape[1] != 3:
        raise ValueError(f"vertex sets differ: {rest.shape} vs {posed.shape}")
    a, b = rest.mean(axis=0), posed.mean(axis=0)
    u, _, vt = np.linalg.svd((rest - a).T @ (posed - b))
    rotation = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return rotation, b - rotation @ a


def _plane(points: Array) -> tuple[Array, Array]:
    """Centroid and unit normal of the best-fit plane of ``points`` (>= 3)."""
    if len(points) < 3:
        raise ValueError(f"a plane needs three points, got {len(points)}")
    centre = points.mean(axis=0)
    return centre, np.linalg.svd(points - centre)[2][2]


def fit_wrist(
    rest: HandRest, drawn_hand: Array, forearm: Array, elbow: Array, wrist: Array
) -> WristFit:
    """Measure one wrist from world-space drawn meshes and joint centres."""
    rotation, shift = rigid_fit(rest.vertices, drawn_hand)
    cuff, cuff_normal = _plane(rest.vertices[rest.rim] @ rotation.T + shift)
    reach = (forearm - elbow) @ ((wrist - elbow) / np.linalg.norm(wrist - elbow))
    top = reach.max()
    ring, ring_normal = _plane(
        forearm[(reach > top - _RING_DEPTH_M) & (reach < top - _RING_APEX_M)]
    )
    cosine = min(1.0, abs(float(ring_normal @ cuff_normal)))
    length = np.linalg.norm(ring - elbow) / np.linalg.norm(wrist - elbow)
    gap = np.linalg.norm(wrist - (rotation @ rest.wrist_m + shift))
    tilt = math.degrees(math.acos(cosine))
    return WristFit(float(np.linalg.norm(ring - cuff)), tilt, float(length), float(gap))


def _drawn(model: Any, data: Any, geom: int) -> Array:
    mesh = int(model.geom_dataid[geom])
    first, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    local = np.asarray(model.mesh_vert[first : first + count], dtype=float)
    return local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def _geom(model: Any, suffix: str, body: int | None = None) -> int:
    for geom in range(model.ngeom):
        on_body = body is None or int(model.geom_bodyid[geom]) == body
        if on_body and model.geom(geom).name.endswith(suffix):
            return geom
    raise ValueError(f"no drawn mesh ending {suffix!r} (body {body})")


def measure_wrists(
    model: Any, data: Any, spec_bytes: bytes, rests: Mapping[str, HandRest]
) -> dict[str, WristFit]:
    """``lead``/``trail`` fits of the drawn wrists after ``mj_forward``; raises
    ``ValueError`` for a missing forearm or hand mesh or wrist joint."""
    hand = subject_handedness(json.loads(spec_bytes))
    out = {}
    for side, prefix in (("lead", lead_side(hand)), ("trail", trail_side(hand))):
        joint = int(model.joint(f"{prefix}WInputX").id)
        forearm = int(model.body_parentid[model.jnt_bodyid[joint]])
        out[side] = fit_wrist(
            rests[side],
            _drawn(model, data, _geom(model, f"_{side}_hand")),
            _drawn(model, data, _geom(model, "_skin0", forearm)),
            np.array(data.xanchor[model.joint(f"{prefix}EInput").id]),
            np.array(data.xanchor[joint]),
        )
    return out


def failed_cases(
    cases: Mapping[tuple[str, ...], WristFit | None],
    expected: int,
    limits: WristFitLimits,
) -> list[str]:
    """Every failure across ``cases``, failing closed: an unmeasured (``None``)
    case, a count other than ``expected`` or a non-finite value is a failure."""
    out = [f"expected {expected} cases, measured {len(cases)}"] * (
        len(cases) != expected
    )
    for key, fit in sorted(cases.items()):
        label = "/".join(key)
        if fit is None:
            out.append(f"{label}: not measured")
        else:
            out += [f"{label}: {name} ({fit})" for name in fit.failures(limits)]
    return out
