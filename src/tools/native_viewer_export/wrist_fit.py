"""Measure how the drawn forearms meet the drawn skinned hands (panel th_c1d77e90703a).

From the meshes MuJoCo draws at the pose in ``data`` (world space): forearm
end-ring centre to the hand's cuff-rim centre, the angle between their planes,
elbow-to-end-ring over the model's elbow-to-wrist length (1.0: no "rubber
arm"), and model wrist joint to the posed hand's own wrist. The posed hand is
recovered by a Kabsch fit of its rest vertices onto the drawn ones.

On the canonical skinned body (``skinned_cc0``, #16082) the forearm is the
body skin: it ends on the ring of skin vertices whole on the hand's body. The
hand drawn under it is sleeved, so its cuff is its section at the seam, where
that ring lies. Both centres are area centroids (:func:`section_centre`).
The ring is rigid with the hand, so the forearm reaches the posed hand's own
wrist.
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
from src.shared.python.model_appearance.body_skin_export import body_skin_enabled
from src.shared.python.model_appearance.club_assembly import assembly_from_spec
from src.shared.python.model_appearance.hand_spec import spec_grip_pose
from src.shared.python.model_appearance.skinned_club_hands import (
    forearm_cuff_m,
    forearm_reach_m,
    skinned_hand_meshes,
    wrist_sleeve,
)

Array = NDArray[np.float64]

#: End ring: forearm vertices this far below the farthest (cap apex excluded);
#: cuff rim: hand vertices this close to the cuff plane.
_RING_DEPTH_M, _RING_APEX_M, _RIM_TOL_M = 2.5e-3, 0.5e-3, 0.3e-3
#: The skinned body's surface layer (``body_skin_layer``).
_BODY_SKIN = "body_skin_skin"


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
    """One skinned hand at rest in the club frame: mesh, wrist, reach, and the
    cuff (rest points where the forearm meets the hand)."""

    vertices: Array
    wrist_m: Array
    along: Array
    cuff: Array


def plane_section(
    vertices: Array, faces: NDArray[np.int64], point: Array, normal: Array
) -> Array:
    """The points where the edges of a mesh cross the plane through ``point``."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    height = (vertices - point) @ normal
    cut = edges[height[edges[:, 0]] * height[edges[:, 1]] < 0.0]
    a, b = vertices[cut[:, 0]], vertices[cut[:, 1]]
    t = height[cut[:, 0]] / (height[cut[:, 0]] - height[cut[:, 1]])
    return np.asarray(a + t[:, None] * (b - a))


def hand_rests(spec: Mapping[str, Any]) -> dict[str, HandRest]:
    """The ``lead``/``trail`` hands the exporter draws for ``spec``, posed from
    its grip; ``ValueError`` without a club. With the skinned body the hands
    are sleeved and the cuff is their section at the seam. Otherwise they
    carry the wrist ball and the cuff is the rim of their cut."""
    club = assembly_from_spec(spec)
    if club is None:
        raise ValueError("spec has no club to hold")
    grip, under_skin = spec_grip_pose(spec), body_skin_enabled(spec)
    drawn = skinned_hand_meshes(
        club, with_ball=not under_skin, sleeve=under_skin, grip=grip
    )
    bare = skinned_hand_meshes(club, with_ball=False, grip=grip)
    out = {}
    for side, (wrist, along) in forearm_reach_m(club, grip).items():
        mesh = drawn[f"{side}_hand"]
        vertices = np.asarray(mesh.vertices, dtype=float)
        if under_skin:
            seam = wrist + wrist_sleeve().seam_m * along
            cuff = plane_section(vertices, np.asarray(mesh.faces), seam, along)
        else:
            hand = vertices[: len(bare[f"{side}_hand"].vertices)]
            height = (hand - wrist) @ along - forearm_cuff_m()
            cuff = hand[np.abs(height) < _RIM_TOL_M]
        out[side] = HandRest(vertices, np.asarray(wrist), np.asarray(along), cuff)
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


def section_centre(points: Array, normal: Array) -> Array:
    """Area centroid of the closed section the ``points`` (>= 3) trace round
    their mean, in the plane normal to ``normal``. Unlike their mean, it does
    not move toward where the rim is sampled more densely."""
    if len(points) < 3:
        raise ValueError(f"a section needs three points, got {len(points)}")
    mean = points.mean(axis=0)
    axes = np.linalg.svd(np.eye(3) - np.outer(normal, normal))[0][:, :2]
    x, y = ((points - mean) @ axes).T
    order = np.argsort(np.arctan2(y, x))
    x, y = x[order], y[order]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y2 - x2 * y
    offset = np.array([((x + x2) * cross).sum(), ((y + y2) * cross).sum()])
    return np.asarray(mean + axes @ offset / (3.0 * cross.sum()))


def _measure(
    ring: tuple[Array, Array],
    cuff: tuple[Array, Array],
    end: Array,
    joints: tuple[Array, Array, Array],
) -> WristFit:
    """The four measurements from the forearm's end ring and the hand's cuff
    (centre, unit normal), the forearm's far ``end``, and the elbow, model
    wrist and posed hand wrist."""
    elbow, wrist, hand_wrist = joints
    cosine = min(1.0, abs(float(ring[1] @ cuff[1])))
    return WristFit(
        float(np.linalg.norm(ring[0] - cuff[0])),
        math.degrees(math.acos(cosine)),
        float(np.linalg.norm(end - elbow) / np.linalg.norm(wrist - elbow)),
        float(np.linalg.norm(wrist - hand_wrist)),
    )


def fit_wrist(
    rest: HandRest, drawn_hand: Array, forearm: Array, elbow: Array, wrist: Array
) -> WristFit:
    """Measure one wrist from world-space drawn meshes and joint centres."""
    rotation, shift = rigid_fit(rest.vertices, drawn_hand)
    cuff = _plane(rest.cuff @ rotation.T + shift)
    reach = (forearm - elbow) @ ((wrist - elbow) / np.linalg.norm(wrist - elbow))
    top = reach.max()
    ring = _plane(forearm[(reach > top - _RING_DEPTH_M) & (reach < top - _RING_APEX_M)])
    hand_wrist = rotation @ rest.wrist_m + shift
    return _measure(ring, cuff, ring[0], (elbow, wrist, hand_wrist))


def fit_skinned_wrist(
    rest: HandRest, drawn_hand: Array, ring: Array, elbow: Array, wrist: Array
) -> WristFit:
    """Measure one wrist of the skinned body. ``ring`` is the forearm skin's
    end ring (world) and ``rest.cuff`` the sleeved hand's section at the seam;
    both centres are :func:`section_centre`. The ring is rigid with the hand,
    so the forearm reaches the posed hand's wrist."""
    rotation, shift = rigid_fit(rest.vertices, drawn_hand)
    points = rest.cuff @ rotation.T + shift
    cuff_normal, ring_normal = _plane(points)[1], _plane(ring)[1]
    cuff = (section_centre(points, cuff_normal), cuff_normal)
    end = (section_centre(ring, ring_normal), ring_normal)
    hand_wrist = rotation @ rest.wrist_m + shift
    return _measure(end, cuff, hand_wrist, (elbow, wrist, hand_wrist))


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


def _skin_end_rings(model: Any, data: Any) -> dict[int, Array] | None:
    """Per body id, the world vertices of the body skin that are whole on it
    (on a hand's body: the forearm's end ring); ``None`` without the skin."""
    skins = [k for k in range(model.nskin) if model.skin(k).name == _BODY_SKIN]
    if not skins:
        return None
    # Imported here: the skin layer pulls in the MJCF exporter.
    from src.engines.physics_engines.mujoco.python.body_skin_layer import (
        posed_skin_layers,
    )

    posed = posed_skin_layers(model, data)[_BODY_SKIN][0]
    first, rings = int(model.skin_boneadr[skins[0]]), {}
    for bone in range(first, first + int(model.skin_bonenum[skins[0]])):
        start = int(model.skin_bonevertadr[bone])
        span = slice(start, start + int(model.skin_bonevertnum[bone]))
        whole = model.skin_bonevertweight[span] == 1.0
        rings[int(model.skin_bonebodyid[bone])] = posed[
            model.skin_bonevertid[span][whole]
        ]
    return rings


def measure_wrists(
    model: Any, data: Any, spec_bytes: bytes, rests: Mapping[str, HandRest]
) -> dict[str, WristFit]:
    """``lead``/``trail`` fits of the drawn wrists after ``mj_forward``, on the
    body skin when the model has one. Raises ``ValueError`` for a missing
    forearm mesh, end ring, hand mesh or wrist joint."""
    hand = subject_handedness(json.loads(spec_bytes))
    rings = _skin_end_rings(model, data)
    out = {}
    for side, prefix in (("lead", lead_side(hand)), ("trail", trail_side(hand))):
        joint = int(model.joint(f"{prefix}WInputX").id)
        body = int(model.jnt_bodyid[joint])
        drawn = _drawn(model, data, _geom(model, f"_{side}_hand"))
        elbow = np.array(data.xanchor[model.joint(f"{prefix}EInput").id])
        wrist = np.array(data.xanchor[joint])
        if rings is None:
            forearm = int(model.body_parentid[body])
            skin = _drawn(model, data, _geom(model, "_skin0", forearm))
            out[side] = fit_wrist(rests[side], drawn, skin, elbow, wrist)
        elif len(rings.get(body, ())) < 3:
            raise ValueError(f"no forearm end ring on the {side} hand's body")
        else:
            ring = rings[body]
            out[side] = fit_skinned_wrist(rests[side], drawn, ring, elbow, wrist)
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
