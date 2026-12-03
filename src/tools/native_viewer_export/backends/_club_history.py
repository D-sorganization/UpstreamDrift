"""Append the club-history displays to a MuJoCo-family render scene (#16082 D1).

Draws, for one video position: the zero-gap clubhead trace ribbon, the
stroboscopic frozen shafts (fading over their hold window), the FSP and ISP
plane discs, and the synced mocap reference — every part skipped when its
staged input is absent. Geoms are appended to the render scene only (never to
a model), and the scene's ``maxgeom`` budget is honoured: drawing stops at the
budget and reports how much was dropped rather than corrupting the scene.

``mjv_initGeom`` takes the 3x3 rotation as its local axes in column-major
order; MuJoCo cylinder size is ``(radius, half-height)``, so a segment lies
along its local z and a flat disc is a short fat cylinder.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.tools.native_viewer_export.club_history import ClubHistorySettings

__all__ = ["append_club_history"]

_HELPERS = np.eye(3)


def _segment_matrix(direction: Any) -> Any:
    import mujoco

    axis = np.asarray(direction, dtype=float)
    length = float(np.linalg.norm(axis))
    if length <= 0.0:
        return None
    z = axis / length
    helper = _HELPERS[int(np.argmin(np.abs(z)))]
    x = np.cross(z, helper)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack((x, y, z)).ravel(), length


def _append_capsule(scene: Any, a: Any, b: Any, radius_m: float, rgba: Any) -> bool:
    import mujoco

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    built = _segment_matrix(b - a)
    if built is None or scene.ngeom >= scene.maxgeom:
        return False
    mat, length = built
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        np.array([radius_m, 0.5 * length, 0.0]),
        0.5 * (a + b),
        mat,
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1
    return True


def _append_disc(
    scene: Any, centre: Any, normal: Any, radius_m: float, thickness_m: float, rgba: Any
) -> bool:
    import mujoco

    built = _segment_matrix(np.asarray(normal, dtype=float))
    if built is None or scene.ngeom >= scene.maxgeom:
        return False
    mat, _ = built
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        np.array([radius_m, 0.5 * thickness_m, 0.0]),
        np.asarray(centre, dtype=float),
        mat,
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1
    return True


def _append_sphere(scene: Any, centre: Any, radius_m: float, rgba: Any) -> bool:
    import mujoco

    if scene.ngeom >= scene.maxgeom:
        return False
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom],
        int(mujoco.mjtGeom.mjGEOM_SPHERE),
        np.array([radius_m, 0.0, 0.0]),
        np.asarray(centre, dtype=float),
        np.eye(3).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scene.ngeom += 1
    return True


def append_club_history(scene: Any, position: int, arrays: Any, payload: Any) -> int:
    """Draw the history displays of ``position``; return the geoms added.

    ``arrays`` is the staged series (``WorkerJob.load_history()``), ``payload``
    its settings document. Precondition: ``position`` indexes the series
    (``ValueError`` otherwise). Parts absent from the arrays draw nothing.
    """
    head = np.asarray(arrays["head"], dtype=float)
    times = np.asarray(arrays["times"], dtype=float)
    n = head.shape[0]
    if not 0 <= position < n:
        raise ValueError(f"position {position} outside the {n}-frame history")
    added = 0
    club_doc = payload.get("club")
    grip = np.asarray(arrays["grip"], dtype=float)
    if club_doc is not None:
        settings = ClubHistorySettings.from_dict(dict(club_doc))
        first = max(1, position - settings.ribbon_max_segments + 1)
        for i in range(first, position + 1):
            if not _append_capsule(
                scene,
                head[i - 1],
                head[i],
                settings.ribbon_radius_m,
                settings.ribbon_rgba,
            ):
                return added
            added += 1
        if settings.strobe_enabled and "strobe" in arrays:
            strobe = np.asarray(arrays["strobe"], dtype=int)
            hold = settings.strobe_hold_s
            t_pos = float(times[position])
            for c in strobe:
                c = int(c)
                if c > position:
                    break
                age = t_pos - float(times[c])
                if age > hold:
                    continue
                alpha = settings.strobe_rgba[3] * max(0.0, 1.0 - age / hold)
                rgba = (*settings.strobe_rgba[:3], alpha)
                if not _append_capsule(
                    scene, grip[c], head[c], settings.strobe_radius_m, rgba
                ):
                    return added
                added += 1
    planes = payload.get("planes")
    if planes:
        if float(np.asarray(arrays.get("fsp_valid", [0.0]))[0]) > 0.0:
            if not _append_disc(
                scene,
                arrays["fsp_centre"],
                arrays["fsp_normal"],
                planes["fsp_radius_m"],
                planes["thickness_m"],
                planes["fsp_rgba"],
            ):
                return added
            added += 1
        isp_valid = arrays.get("isp_valid")
        if isp_valid is not None and bool(float(np.asarray(isp_valid)[position]) > 0.0):
            if not _append_disc(
                scene,
                arrays["isp_centre"][position],
                arrays["isp_normal"][position],
                planes["isp_radius_m"],
                planes["thickness_m"],
                planes["isp_rgba"],
            ):
                return added
            added += 1
    mocap = payload.get("mocap")
    if mocap and arrays.get("mocap_head") is not None:
        m_head = np.asarray(arrays["mocap_head"], dtype=float)
        m_grip = np.asarray(arrays["mocap_grip"], dtype=float)
        if not _append_capsule(
            scene,
            m_grip[position],
            m_head[position],
            mocap["shaft_radius_m"],
            mocap["rgba"],
        ):
            return added
        added += 1
        if not _append_sphere(
            scene, m_head[position], mocap["head_radius_m"], mocap["rgba"]
        ):
            return added
        added += 1
    return added
