"""Contact wrenches from MuJoCo's own contact solution (GCV-2, #11708).

One extraction serves the MuJoCo and MyoSuite force sources (MyoSuite is
MuJoCo), so the contact-frame to world conversion, the contact torque of
``condim >= 4`` contacts and the ground-partner test live in one place.

The support-plane height comes from the model, not from a default: the shared
GCV-1 core resolves a wrench onto ``z = ground_height_m``, so analysing a foot
on a mat, a block or a lowered lie against a plane at world zero displaces the
centre of pressure by ``dh * F_xy / F_z``, outside the foot (#15776 WP-2).
"""

from __future__ import annotations

import mujoco
import numpy as np

from src.shared.python.biomechanics.ground_reaction_wrenches import (
    ground_reaction_overlay,
)
from src.shared.python.force_overlay.contracts import OverlayWrench, WrenchKind

__all__ = [
    "contact_wrenches",
    "ground_reaction_wrenches",
    "ground_support_height_m",
    "resolve_ground_height_m",
]

_WORLD_BODY = 0
#: A support plane must be level with the world XY plane to be one height.
_LEVEL_NORMAL_ATOL = 1e-9
#: Every supporting plane has to agree on that single height.
_SAME_HEIGHT_ATOL_M = 1e-6
#: Plane height when a scene has no plane to take it from (the GCV-1 default).
_DEFAULT_GROUND_HEIGHT_M = 0.0


def _vec3(seq) -> tuple[float, float, float]:
    return (float(seq[0]), float(seq[1]), float(seq[2]))


def _support_geom_id(model: mujoco.MjModel, con) -> int | None:
    """The world-body geom of a body-on-support pair; ``None`` for any other.

    Neither a contact between two non-world bodies (foot on club) nor one
    between two world-body geoms (floor against a rack) is ground reaction.
    """
    first = int(con.geom1)
    second = int(con.geom2)
    body1 = int(model.geom_bodyid[first])
    body2 = int(model.geom_bodyid[second])
    if body1 == _WORLD_BODY and body2 != _WORLD_BODY:
        return first
    if body2 == _WORLD_BODY and body1 != _WORLD_BODY:
        return second
    return None


def ground_support_height_m(model: mujoco.MjModel, data: mujoco.MjData) -> float | None:
    """World height of the plane MuJoCo's ground contacts were solved against.

    Reads the supporting plane geoms (``geom_xpos`` is a point on the plane),
    not the contact points, which sit at the penetration midpoint and are low
    by the penetration depth.

    Returns ``None`` -- "there is no single support height to claim" -- when no
    ground contact is present, a supporting geom is not a level plane (a slope
    or a lie has no one height), or the scene rests on planes at different
    heights.  The caller then keeps its own height; inventing one here would be
    a guess about the physics.
    """
    height: float | None = None
    for i in range(data.ncon):
        con = data.contact[i]
        if con.geom1 < 0 or con.geom2 < 0:
            continue
        geom = _support_geom_id(model, con)
        if geom is None:
            continue
        if int(model.geom_type[geom]) != int(mujoco.mjtGeom.mjGEOM_PLANE):
            return None
        normal = np.asarray(data.geom_xmat[geom], dtype=float).reshape(3, 3)[:, 2]
        if not np.allclose(normal, (0.0, 0.0, 1.0), atol=_LEVEL_NORMAL_ATOL):
            return None
        plane_m = float(data.geom_xpos[geom][2])
        if height is None:
            height = plane_m
        elif abs(plane_m - height) > _SAME_HEIGHT_ATOL_M:
            return None
    return height


def resolve_ground_height_m(
    model: mujoco.MjModel, data: mujoco.MjData, requested: float | None = None
) -> float:
    """The support height to analyse against: ``requested``, else the model's.

    An explicit ``requested`` value always wins, so a caller that knows better
    than the scene (a force plate registered elsewhere) is never overridden.
    """
    if requested is not None:
        return requested
    derived = ground_support_height_m(model, data)
    return _DEFAULT_GROUND_HEIGHT_M if derived is None else derived


def _body_name(model: mujoco.MjModel, body_id: int) -> str:
    return (
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or f"body_{body_id}"
    )


def contact_wrenches(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    engine: str,
    ground_only: bool = False,
) -> list[OverlayWrench]:
    """One world-frame ``CONTACT`` wrench per contact side on a non-world body.

    The force on ``geom2``'s body is ``frame.T @ f`` (MuJoCo convention) and
    the reaction on ``geom1``'s body its negative; the contact torque (friction
    spin and rolling) is included for ``condim >= 4`` and otherwise
    unavailable (``None``).  With ``ground_only`` only body-on-support contacts
    are returned -- one side on the world body, the other not -- so ground
    reaction excludes both foot-on-club and world-geom-on-world-geom pairs.

    Preconditions: ``data`` belongs to ``model`` and its contact list is current
    (after ``mj_forward``).
    """
    wrenches: list[OverlayWrench] = []
    c_force = np.zeros(6, dtype=np.float64)
    for i in range(data.ncon):
        con = data.contact[i]
        if con.geom1 < 0 or con.geom2 < 0:
            continue
        mujoco.mj_contactForce(model, data, i, c_force)
        frame = con.frame.reshape(3, 3)
        f_world = frame.T @ c_force[:3]
        t_world = frame.T @ c_force[3:6] if con.dim >= 4 else None
        point = _vec3(con.pos)
        b1 = int(model.geom_bodyid[con.geom1])
        b2 = int(model.geom_bodyid[con.geom2])
        on_ground = _support_geom_id(model, con) is not None
        # (body, sign): geom1's body feels -f, geom2's body +f.
        for body, sign in ((b1, -1.0), (b2, 1.0)):
            if body == _WORLD_BODY or (ground_only and not on_ground):
                continue
            name = _body_name(model, body)
            wrenches.append(
                OverlayWrench(
                    kind=WrenchKind.CONTACT,
                    label=f"contact:{name}:{i}",
                    body=name,
                    point_m=point,
                    force_n=_vec3(sign * f_world),
                    torque_nm=None if t_world is None else _vec3(sign * t_world),
                    source=engine,
                )
            )
    return wrenches


def ground_reaction_wrenches(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    *,
    engine: str,
    ground_height_m: float | None = None,
) -> tuple[OverlayWrench, ...]:
    """GRF breakdown overlay of the foot-on-ground contacts (GCV-1 labels).

    The centre of mass is ``data.subtree_com[0]`` (current after ``mj_forward``).
    ``ground_height_m`` defaults to the height of the supporting plane in the
    model; pass a value to analyse against a plane the scene does not carry.
    Empty when no foot is loaded (unavailable, never zero).
    """
    ground = contact_wrenches(model, data, engine=engine, ground_only=True)
    return ground_reaction_overlay(
        ground,
        data.subtree_com[_WORLD_BODY],
        source=f"{engine}:mj_contactForce",
        ground_height_m=resolve_ground_height_m(model, data, ground_height_m),
    )
