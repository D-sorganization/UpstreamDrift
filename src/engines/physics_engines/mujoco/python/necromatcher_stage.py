"""Visual-only broadcast tee-box stage & camera rig for NecroMatcher (#16432)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET  # nosec B405 # nosemgrep: python.lang.security.use-defused-xml.use-defused-xml - build only
from collections.abc import Mapping, Sequence
from typing import Any

import defusedxml.ElementTree as DET
import numpy as np
from scipy.spatial.transform import Rotation

from src.engines.physics_engines.mujoco.python import body_skin_layer, scene_lighting
from src.shared.python.model_appearance import ball_tee
from src.shared.python.model_appearance.ball import BALL_RADIUS_M

_MATS = {"nm_turf": ".19 .38 .15 1", "nm_stripe": ".23 .43 .18 1"}
_MATS |= {"nm_collar": ".12 .28 .10 1", "nm_ball": ".97 .97 .95 1"}
_STRIP_G = {"visual_floor", "visual_ball", "necromatcher_ball"}
_STRIP_L = {"visual_key", "visual_fill", "visual_rim"}


def _f(v: Sequence[float] | np.ndarray) -> str:
    return " ".join(f"{float(x):.6g}" for x in np.asarray(v).ravel())


def _nxy(vec: Sequence[float], label: str) -> np.ndarray:
    a = np.asarray(vec, float)
    if a.shape != (2,) or not np.isfinite(a).all() or np.linalg.norm(a) < 1e-9:
        raise ValueError(f"{label} must be a finite nonzero 2-vector")
    return a / float(np.linalg.norm(a))


def _vg(w: ET.Element, name: str, kind: str, sz: str, pos: str, **kw: str) -> None:
    d = {"name": name, "type": kind, "size": sz, "pos": pos, "group": "1"}
    ET.SubElement(w, "geom", d | kw, contype="0", conaffinity="0")


def _sub(root: ET.Element, tag: str) -> ET.Element:
    found = root.find(tag)
    return found if found is not None else ET.SubElement(root, tag)


def inject_tee_box_stage(
    xml_str: str,
    *,
    ball_pos_m: Sequence[float],
    tee_height_m: float = 0.042,
    target_dir_xy: Sequence[float] = (0.0, 1.0),
    era_theme: str = "tour",
) -> str:
    """Inject visual-only mowed tee-box turf, horizon, lights, ball & tee."""
    bp = np.asarray(ball_pos_m, float)
    if bp.shape != (3,) or not np.isfinite(bp).all():
        raise ValueError("ball_pos_m must be a finite 3-vector")
    if not math.isfinite(tee_height_m) or tee_height_m < 0.0:
        raise ValueError("tee_height_m must be finite and non-negative")
    fwd = _nxy(target_dir_xy, "target_dir_xy")
    r, c = np.array([fwd[1], -fwd[0]]), bp.copy()
    x, y, z, qw = Rotation.from_euler("z", math.atan2(fwd[1], fwd[0])).as_quat()
    yq = _f((qw, x, y, z))
    c[2] = tee_height_m + BALL_RADIUS_M if c[2] < BALL_RADIUS_M else c[2]
    root = DET.fromstring(xml_str)
    a, v, w = _sub(root, "asset"), _sub(root, "visual"), _sub(root, "worldbody")
    for p, tg, ns in ((a, "texture", {"skybox"}), (a, "material", _MATS)):
        for el in [e for e in p.findall(tg) if e.get("name") in ns]:
            p.remove(el)
    for el in [e for e in w.findall("light") if e.get("name") in _STRIP_L]:
        w.remove(el)
    for tg in ("headlight", "quality", "map", "global", "rgba"):
        for el in list(v.findall(tg)):
            v.remove(el)
    for g in list(w.findall("geom")):
        n = g.get("name", "")
        ok = g.get("contype") == "0" or g.get("class") == "visual"
        if ok and (n in _STRIP_G or n.startswith(("nm_s_", "nm_tee_"))):
            w.remove(g)
    sk = {"name": "skybox", "type": "skybox", "builtin": "gradient"}
    sk |= {"width": "512", "height": "3072", "rgb1": ".28 .5 .79", "rgb2": ".86 .9 .93"}
    ET.SubElement(a, "texture", sk)
    for n, rgba in _MATS.items():
        sp, sh = (".45", ".6") if n == "nm_ball" else (".03", ".08")
        ET.SubElement(a, "material", name=n, rgba=rgba, specular=sp, shininess=sh)
    ET.SubElement(v, "global", offwidth="960", offheight="960")
    lit = scene_lighting.load_scene_lighting()
    scene_lighting.add_render_quality(v, lit, "studio")
    for mp in list(v.findall("map")):
        mp.set("znear", "0.001")
    ET.SubElement(v, "rgba", haze=".80 .86 .91 1")
    scene_lighting.add_lights(w, np.array([0.0, 0.0, 1.0]), lit.studio)
    _vg(w, "nm_s_turf", "plane", "60 60 .05", "0 0 2e-4", material="nm_turf")
    xy0 = c[:2]
    for i, lat in enumerate(range(-18, 19, 2)):
        ps = _f((*(xy0 + 14.0 * fwd + (lat * 1.4) * r), 6e-4))
        _vg(w, f"nm_s_st{i}", "box", "28 .68 3e-4", ps, quat=yq, material="nm_stripe")
    for s, off, sz in (
        ("l", -2.2 * r, "2.1 .14 5e-4"),
        ("r", 2.2 * r, "2.1 .14 5e-4"),
        ("b", -2.1 * fwd, ".14 2.34 5e-4"),
        ("f", 2.1 * fwd, ".14 2.34 5e-4"),
    ):
        cp = _f((*(xy0 + off), 9e-4))
        _vg(w, f"nm_s_c{s}", "box", sz, cp, quat=yq, material="nm_collar")
    if era_theme.lower().startswith("classic"):
        md: tuple[tuple[str, str, float, dict[str, str]], ...] = (
            ("box", ".065 .04 .032", 0.032, {"quat": yq, "rgba": ".32 .19 .1 1"}),
            ("sphere", ".022", 0.072, {"rgba": ".78 .62 .24 1"}),
        )
    else:
        md = (
            ("cylinder", ".058 .018", 0.018, {"rgba": ".93 .94 .96 1"}),
            ("cylinder", ".04 .021", 0.021, {"rgba": ".1 .18 .34 1"}),
        )
    for s, sgn in (("l", -1.0), ("r", 1.0)):
        xy = xy0 - 0.35 * fwd + (sgn * 0.95) * r
        for j, (k, sz, z0, kw) in enumerate(md):
            _vg(w, f"nm_s_m{s}{j}", k, sz, _f((*xy, z0)), **kw)
    for i in range(44):
        ang = math.radians(-175.0 + i * 350.0 / 43.0)
        d, ht = 34.0 + 7.0 * ((i * 29) % 5) / 4.0, 1.6 + 1.4 * ((i * 17) % 4) / 3.0
        rad = 3.2 + 2.0 * ((i * 13) % 3) / 2.0
        pos = _f((*(xy0 + d * (math.cos(ang) * fwd + math.sin(ang) * r)), 0.55 * ht))
        rgb = ".20 .31 .21 1" if i % 2 else ".25 .36 .24 1"
        _vg(w, f"nm_s_t{i}", "ellipsoid", _f((rad, 1.15 * rad, ht)), pos, rgba=rgb)
    bsz = f"{BALL_RADIUS_M:.6f}"
    _vg(w, "necromatcher_ball", "sphere", bsz, _f(c), material="nm_ball")
    tee = ball_tee.tee_for_ball(
        c.tolist(), BALL_RADIUS_M, ball_tee.default_ball_tee_settings()
    )
    if tee is not None:
        tparts = [("nm_tee_cup", tee.cup)]
        if tee.shaft is not None:
            tparts.insert(0, ("nm_tee_shaft", tee.shaft))
        for gn, tp in tparts:
            sz = f"{tp.radius_m:.6f} {0.5 * tp.length_m:.6f}"
            _vg(w, gn, "cylinder", sz, _f(tp.centre_m), rgba=_f(tee.rgba))
    return ET.tostring(root, encoding="unicode")


def compute_stage_cameras(
    model: Any,
    data: Any,
    address_qpos: np.ndarray,
    ball_pos_m: Sequence[float],
    target_dir_xy: Sequence[float] = (0.0, 1.0),
) -> dict[str, dict[str, Any]]:
    """Compute Face-On, DTL, head 3/4, profile, and attire close-up cameras."""
    import mujoco

    _ = data
    d = mujoco.MjData(model)
    d.qpos[:] = address_qpos
    mujoco.mj_forward(model, d)

    def _find(hints: tuple[str, ...], fb: np.ndarray) -> np.ndarray:
        for h in hints:
            for i in range(1, model.nbody):
                if h in model.body(i).name.lower():
                    return np.asarray(d.xpos[i], float).copy()
        return fb

    def _cam(look: Any, dxy: Any, el: float, dist: float) -> dict[str, Any]:
        u = _nxy(dxy, "cam_dir")
        az = math.degrees(math.atan2(-u[1], -u[0]))
        return {"azimuth": az, "elevation": el, "distance": dist, "lookat": look.tolist()}  # fmt: skip

    t, bp = _nxy(target_dir_xy, "target_dir_xy"), np.asarray(ball_pos_m, float)
    fb = np.asarray(d.xpos[1], float) if model.nbody > 1 else np.array([0.0, 0.0, 0.95])
    pel = _find(("lowertorso", "pelvis", "hip"), fb)
    thx = _find(("uppertorso", "thorax", "torso"), pel + [0.0, 0.0, 0.35])
    hd = _find(("/head", "head"), thx + [0.0, 0.0, 0.35])
    raw = bp[:2] - pel[:2] - float(np.dot(bp[:2] - pel[:2], t)) * t
    fr = _nxy(raw if np.linalg.norm(raw) >= 1e-4 else [t[1], -t[0]], "front")
    ht = max(1.6, float(hd[2]) + 0.14)
    lk = np.array([*(0.5 * (pel[:2] + bp[:2])), 0.57 * ht])
    dist = max(3.45, ht / (0.62 * 2.0 * math.tan(math.radians(22.5))))
    at = 0.78 * thx + 0.22 * np.array([bp[0], bp[1], thx[2] - 0.12])
    hc = hd + [0.0, 0.0, 0.06]
    return {
        "face_on": _cam(lk, fr, -5, dist),
        "dtl": _cam(lk, -t + 0.18 * fr, -4, dist * 1.08),
        "head_threequarter": _cam(hc, fr + 0.65 * t, -4, 0.72),
        "head_profile": _cam(hc, t, -2, 0.72),
        "attire_closeup": _cam(at, fr + 0.35 * t, -6, 1.55),
    }


def render_stage_view(model: Any, data: Any, renderer: Any, cfg: Mapping[str, Any]) -> np.ndarray:  # fmt: skip
    """Render one RGB uint8 frame with smoothed body skin normals."""
    import mujoco

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation = float(cfg["azimuth"]), float(cfg["elevation"])
    cam.distance, cam.lookat[:] = float(cfg["distance"]), np.asarray(cfg["lookat"], float)  # fmt: skip
    renderer.update_scene(data, camera=cam)
    body_skin_layer.polish_skin_normals(model, renderer.scene)
    return np.asarray(renderer.render(), np.uint8).copy()
