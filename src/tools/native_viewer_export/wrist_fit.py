"""Measure how the drawn forearms meet the drawn skinned hands (panel th_c1d77e90703a).

Each skinned hand is a rigid mesh on the club body; each forearm is a rigid
loft mesh on its forearm body. A wrist looks connected only when the forearm's
end ring sits on the hand's wrist cuff. This module measures, in world space,
from the meshes MuJoCo draws at the pose in ``data`` (after ``mj_forward``):

* ``end_to_cuff_m``: forearm end-ring centre to the hand's cuff-rim centre;
* ``tilt_deg``: angle between the end ring's plane and the cuff's plane;
* ``forearm_length_ratio``: elbow-to-end-ring over the model's elbow-to-wrist
  length (1.0 is no "rubber arm" stretch);
* ``joint_gap_m``: model wrist joint centre to the posed hand's own wrist.

The posed hand's frame is recovered by a rigid (Kabsch) fit of its rest
vertices onto the drawn ones, so the measurement reads the rendered geometry,
not the exporter's intent. A missing or non-finite value is a failure.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from src.shared.python.core.handedness import (
    lead_side,
    subject_handedness,
    trail_side,
)
from src.shared.python.model_appearance.club_assembly import assembly_from_spec
from src.shared.python.model_appearance.hand_spec import spec_grip_pose
from src.shared.python.model_appearance.skinned_club_hands import (
    forearm_cuff_m,
    forearm_reach_m,
    skinned_hand_meshes,
)

Array = NDArray[np.float64]

#: End ring: forearm vertices this far below the farthest one (the cap apex is
#: excluded by ``_RING_APEX_M``).
_RING_DEPTH_M, _RING_APEX_M = 2.5e-3, 0.5e-3
#: Cuff rim: hand vertices this close to the cuff plane.
_RIM_TOL_M = 0.3e-3


@dataclass(frozen=True)
class WristFitLimits:
    """Pass limits of the four wrist checks (all must be positive and finite)."""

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
        """Names of the failed checks; a non-finite value fails its check."""
        checks = {
            "end_to_cuff": self.end_to_cuff_m <= limits.end_to_cuff_m,
            "tilt": self.tilt_deg <= limits.tilt_deg,
            "forearm_length": abs(self.forearm_length_ratio - 1.0)
            <= limits.length_tolerance,
            "joint_gap": self.joint_gap_m <= limits.joint_gap_m,
        }
        finite = all(math.isfinite(v) for v in vars(self).values())
        return [name for name, ok in checks.items() if not (ok and finite)]


@dataclass(frozen=True)
class HandRest:
    """One skinned hand at rest in the club frame: its mesh, wrist and cuff rim."""

    vertices: Array
    wrist_m: Array
    along: Array
    rim: NDArray[np.int64]


def hand_rests(spec: Mapping[str, Any]) -> dict[str, HandRest]:
    """Rest hands (``lead``/``trail``) the exporter draws for ``spec``.

    The meshes are the drawn ones (wrist ball on, no forearm skin), posed from
    the spec's grip. Raises ``ValueError`` for a spec without a club.
    """
    club = assembly_from_spec(spec)
    if club is None:
        raise ValueError("spec has no club to hold")
    grip = spec_grip_pose(spec)
    drawn = skinned_hand_meshes(club, with_ball=True, grip=grip)
    bare = skinned_hand_meshes(club, with_ball=False, grip=grip)
    cuff = forearm_cuff_m()
    out = {}
    for side, (wrist, along) in forearm_reach_m(club, grip).items():
        vertices = np.asarray(drawn[f"{side}_hand"].vertices, dtype=float)
        hand = vertices[: len(bare[f"{side}_hand"].vertices)]
        rim = np.flatnonzero(np.abs((hand - wrist) @ along - cuff) < _RIM_TOL_M)
        out[side] = HandRest(vertices, np.asarray(wrist), np.asarray(along), rim)
    return out


def rigid_fit(rest: Array, posed: Array) -> tuple[Array, Array]:
    """Rotation and translation with ``posed ~= rest @ R.T + t`` (Kabsch)."""
    if rest.shape != posed.shape or rest.ndim != 2 or rest.shape[1] != 3:
        raise ValueError(f"vertex sets differ: {rest.shape} vs {posed.shape}")
    a, b = rest.mean(axis=0), posed.mean(axis=0)
    u, _, vt = np.linalg.svd((rest - a).T @ (posed - b))
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    rotation = vt.T @ flip @ u.T
    return rotation, b - rotation @ a


def _plane(points: Array) -> tuple[Array, Array]:
    """Centroid and unit normal of the best-fit plane of ``points`` (>= 3)."""
    if len(points) < 3:
        raise ValueError(f"a plane needs three points, got {len(points)}")
    centre = points.mean(axis=0)
    return centre, np.linalg.svd(points - centre)[2][2]


def end_ring(forearm: Array, elbow: Array, wrist: Array) -> tuple[Array, Array]:
    """Centre and normal of the forearm mesh's distal end ring (world)."""
    axis = (wrist - elbow) / np.linalg.norm(wrist - elbow)
    reach = (forearm - elbow) @ axis
    top = reach.max()
    ring = forearm[(reach > top - _RING_DEPTH_M) & (reach < top - _RING_APEX_M)]
    return _plane(ring)


def fit_wrist(
    rest: HandRest,
    drawn_hand: Array,
    forearm: Array,
    elbow: Array,
    wrist: Array,
) -> WristFit:
    """Measure one wrist from world-space drawn meshes and joint centres."""
    rotation, shift = rigid_fit(rest.vertices, drawn_hand)
    cuff, cuff_normal = _plane(rest.vertices[rest.rim] @ rotation.T + shift)
    ring, ring_normal = end_ring(forearm, elbow, wrist)
    cosine = min(1.0, abs(float(ring_normal @ cuff_normal)))
    return WristFit(
        end_to_cuff_m=float(np.linalg.norm(ring - cuff)),
        tilt_deg=math.degrees(math.acos(cosine)),
        forearm_length_ratio=float(
            np.linalg.norm(ring - elbow) / np.linalg.norm(wrist - elbow)
        ),
        joint_gap_m=float(np.linalg.norm(wrist - (rotation @ rest.wrist_m + shift))),
    )


def _world_vertices(model: Any, data: Any, geom: int) -> Array:
    mesh = int(model.geom_dataid[geom])
    first, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
    local = np.asarray(model.mesh_vert[first : first + count], dtype=float)
    return local @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]


def _forearm_geom(model: Any, wrist_joint: int) -> int:
    """The loft skin mesh on the body the wrist joint hangs from."""
    forearm = int(model.body_parentid[model.jnt_bodyid[wrist_joint]])
    for geom in range(model.ngeom):
        if int(model.geom_bodyid[geom]) == forearm and model.geom(geom).name.endswith(
            "_skin0"
        ):
            return geom
    raise ValueError(f"no forearm skin mesh on body {model.body(forearm).name!r}")


def _hand_geom(model: Any, side: str) -> int:
    for geom in range(model.ngeom):
        if model.geom(geom).name.endswith(f"_{side}_hand"):
            return geom
    raise ValueError(f"no drawn {side} hand mesh")


def measure_wrists(
    model: Any, data: Any, spec_bytes: bytes, rests: Mapping[str, HandRest]
) -> dict[str, WristFit]:
    """``lead``/``trail`` fits of the drawn wrists at the pose in ``data``.

    Precondition: ``mj_forward`` has run. ``spec_bytes`` is the spec the model
    was exported from (it names the lead side). Raises ``ValueError`` when a
    forearm mesh, hand mesh or wrist joint is missing.
    """
    handedness = subject_handedness(json.loads(spec_bytes))
    lead, trail = lead_side(handedness), trail_side(handedness)
    out = {}
    for side, prefix in (("lead", lead), ("trail", trail)):
        wrist_joint = int(model.joint(f"{prefix}WInputX").id)
        elbow = np.array(data.xanchor[model.joint(f"{prefix}EInput").id])
        wrist = np.array(data.xanchor[wrist_joint])
        out[side] = fit_wrist(
            rests[side],
            _world_vertices(model, data, _hand_geom(model, side)),
            _world_vertices(model, data, _forearm_geom(model, wrist_joint)),
            elbow,
            wrist,
        )
    return out


def failed_cases(
    cases: Mapping[tuple[str, ...], WristFit | None],
    expected: int,
    limits: WristFitLimits,
) -> list[str]:
    """Every failure across ``cases``; fails closed on a short or empty case.

    A case that is ``None`` (not measured), a count other than ``expected`` or
    a non-finite measurement is reported as a failure, never skipped.
    """
    out = []
    if len(cases) != expected:
        out.append(f"expected {expected} cases, measured {len(cases)}")
    for key, fit in sorted(cases.items()):
        label = "/".join(key)
        if fit is None:
            out.append(f"{label}: not measured")
            continue
        out += [f"{label}: {name} ({fit})" for name in fit.failures(limits)]
    return out
