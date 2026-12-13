"""MuJoCo and MyoSuite ClubheadSeries adapter (GCV-16).

Forward kinematics of the club body plus ``mj_jac`` at the body origin give the
origin velocity and body angular velocity; the shared kernel transports them
to the face centre, so no visual-only site is required.  MyoSuite simulations
wrap a MuJoCo model, so :func:`clubhead_series_from_myosuite` delegates here.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..clubhead_series import ClubheadSeries
from .club_face import (
    empty_pose_twist,
    NATIVE_CLUB_FACE,
    ClubFaceSpec,
    check_trajectory,
    rigid_body_series,
)


def clubhead_series_from_mujoco(
    model: Any,
    times_s: object,
    qpos: object,
    qvel: object,
    body_name: str,
    spec: ClubFaceSpec = NATIVE_CLUB_FACE,
) -> ClubheadSeries:
    """Build a ClubheadSeries from a MuJoCo rollout of ``(qpos, qvel)``.

    Raises ``ValueError`` for unknown bodies or mis-sized trajectories.
    """
    import mujoco

    t, q, v = check_trajectory(times_s, qpos, qvel, "qpos")
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body < 0:
        raise ValueError(f"MuJoCo model has no body named {body_name!r}")
    if q.shape[1] != model.nq or v.shape[1] != model.nv:
        raise ValueError(
            f"trajectory widths ({q.shape[1]}, {v.shape[1]}) != model "
            f"(nq={model.nq}, nv={model.nv})"
        )
    data = mujoco.MjData(model)
    n = t.shape[0]
    pos, rot, lin, ang = empty_pose_twist(n)
    jacp, jacr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    for i in range(n):
        data.qpos[:] = q[i]
        data.qvel[:] = v[i]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        point = data.xpos[body].copy()
        mujoco.mj_jac(model, data, jacp, jacr, point, body)
        pos[i], rot[i] = point, data.xmat[body].reshape(3, 3)
        lin[i], ang[i] = jacp @ v[i], jacr @ v[i]
    return rigid_body_series(t, pos, rot, lin, ang, spec)


def clubhead_site_and_body(model: Any, site_name: str) -> tuple[int, str]:
    """Site id and owning body name of a named MuJoCo site.

    Raises ``ValueError`` when the site does not exist or its body is unnamed.
    """
    import mujoco

    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site < 0:
        raise ValueError(f"MuJoCo model has no site named {site_name!r}")
    body = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, int(model.site_bodyid[site])
    )
    if body is None:
        raise ValueError(f"site {site_name!r} belongs to an unnamed body")
    return site, body


def reference_face_degrees_from_mujoco(
    spec_bytes: bytes, time_s: NDArray[np.float64], q: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Horizontal clubface angle of a spec-ordered reference, rendered in MuJoCo.

    Preconditions: ``time_s`` is a finite strictly increasing clock and ``q``
    holds finite float rows of ``(len(time_s), len(coordinate_order))`` in the
    spec's coordinate order (the same-input reference guards enforce this
    before delegating here, #14727).

    Raises ``ValueError`` for a spec with no Clubhead frame or an unobservable
    face.
    """
    import mujoco

    from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
        export_full_body_mjcf,
    )
    from src.shared.python.model_appearance.club_face import horizontal_face_angle_deg

    from .club_face import club_face_spec_from_spec

    document = json.loads(spec_bytes)
    xml, meta = export_full_body_mjcf(spec_bytes)
    if "Clubhead" not in meta["frame_sites"]:
        raise ValueError("the spec has no Clubhead frame to measure")
    model = mujoco.MjModel.from_xml_string(xml)
    joints = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        for name in meta["coordinate_order"]
    ]
    qpos = np.tile(model.qpos0, (time_s.size, 1))
    qvel = np.zeros((time_s.size, model.nv))
    qpos[:, model.jnt_qposadr[joints]] = q
    qvel[:, model.jnt_dofadr[joints]] = np.gradient(q, time_s, axis=0)
    _, body = clubhead_site_and_body(model, meta["frame_sites"]["Clubhead"])
    series = clubhead_series_from_mujoco(
        model, time_s, qpos, qvel, body, club_face_spec_from_spec(document)
    )
    if series.face_normal is None:
        raise ValueError(
            f"the club face is unobservable: {series.face_unobservable_reason}"
        )
    return np.array(
        [horizontal_face_angle_deg(n) for n in series.face_normal], dtype=np.float64
    )


def clubhead_series_from_myosuite(
    sim: Any,
    times_s: object,
    qpos: object,
    qvel: object,
    body_name: str,
    spec: ClubFaceSpec = NATIVE_CLUB_FACE,
) -> ClubheadSeries:
    """MyoSuite wrapper: its ``sim.model`` is a MuJoCo model."""
    model = getattr(sim, "model", None)
    if model is None:
        raise ValueError("MyoSuite sim must expose a .model attribute")
    inner = getattr(model, "_model", model)
    return clubhead_series_from_mujoco(inner, times_s, qpos, qvel, body_name, spec)
