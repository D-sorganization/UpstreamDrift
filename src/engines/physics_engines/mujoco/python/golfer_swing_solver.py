"""Biomechanics-driven MuJoCo swing solver for Necromatcher golfer profiles.

Signs (RH, HipInputZ=0 -> +X, target +Y, up +Z): HipInputZ/TorsoInput < 0 turn right;
ScapInputX < 0 relax; LSInputY > 0 lower arms; hip_adduction < 0 widen; ankle_l < 0 lift.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import ceil
from typing import Any, NamedTuple

import mujoco
import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

from src.engines.physics_engines.mujoco.python import body_skin_layer
from src.engines.physics_engines.mujoco.python import legend_swing_replay as mj_lsr
from src.shared.python.model_appearance.ball import (
    BALL_RADIUS_M,
    ball_position_at_address,
)
from src.shared.python.motion_matching import club_face_target as cft
from src.shared.python.motion_matching import golfer_swing_schema as gss
from src.shared.python.motion_matching import legend_swing_replay as lsr

_PELV = "solid_reference:GolfSwing3D_Kinetic/Hips and Torso Inputs/LowerTorso"
_TORS = "solid_reference:GolfSwing3D_Kinetic/Hips and Torso Inputs/UpperTorsoBase"
_LA = "solid_reference:GolfSwing3D_Kinetic/LUpperArm"
_RA = "solid_reference:GolfSwing3D_Kinetic/RUpperArm"
_ARM = ("LSInputX", "LSInputY", "LSInputZ", "LEInput", "LWInputX", "LWInputY", "RSInputX", "RSInputY", "REInput")  # fmt: skip
_LEGS = {s: tuple(f"{n}_{s}" for n in ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle", "subtalar_angle")) for s in ("l", "r")}  # fmt: skip

_LEAD_ARM = ("LScapInputX", "LScapInputY", "LSInputX", "LSInputY", "LSInputZ", "LEInput", "LFInput", "LWInputX", "LWInputY")  # fmt: skip
_CONTACT_SAMPLE_S = 0.001  # face-path sampling between frames for the ball sweep
_NORMAL_WEIGHT_M = 0.3  # lever arm that weighs a face-normal error against metres
_RATE_STEP_S = 0.0005  # central-difference step for the face velocity at impact
_BEND_WINDOW = 0.32  # Gaussian width of the lead-arm bend, in downswing durations


class _Face(NamedTuple):
    """The rendered club face, carried by the model's ``Clubhead`` frame site."""

    site: int
    centre: np.ndarray
    axis: np.ndarray

    def pose(self, d: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        """World face centre and unit normal for the kinematics in ``d``."""
        rot = d.site_xmat[self.site].reshape(3, 3)
        return d.site_xpos[self.site] + rot @ self.centre, rot @ self.axis


def _club_face(m: mujoco.MjModel, spec: Mapping[str, Any]) -> _Face:
    index = [f["name"] for f in spec["frames"]].index(cft.FACE_FRAME)
    return _Face(m.site(f"native_frame_{index}").id, cft.face_centre_in_frame(spec), cft.face_axis_in_frame(spec))  # fmt: skip


def _reach_ball(m: mujoco.MjModel, d: mujoco.MjData, face: _Face, arm: list[int], centre: np.ndarray, normal: np.ndarray) -> None:  # fmt: skip
    """Move the lead arm so the face centre and normal match the given pose.

    Best effort: the caller verifies contact on the finished trajectory.
    """
    qa, dof, jp, jr = m.jnt_qposadr[arm], m.jnt_dofadr[arm], np.zeros((3, m.nv)), np.zeros((3, m.nv))  # fmt: skip
    for _ in range(40):
        c, n = face.pose(d)
        err = np.concatenate([centre - c, _NORMAL_WEIGHT_M * (normal - n)])
        if float(np.linalg.norm(err)) < 1e-6:
            break
        mujoco.mj_jac(m, d, jp, jr, c, int(m.site_bodyid[face.site]))
        jac = np.vstack([jp, _NORMAL_WEIGHT_M * np.cross(jr.T, n).T])[:, dof]
        d.qpos[qa] += np.clip(lsr.damped_least_squares_step(jac, err, 0.03), -0.15, 0.15)  # fmt: skip
        mj_lsr._forward_kinematics(m, d)


def _lead_rate(m: mujoco.MjModel, d: mujoco.MjData, face: _Face, arm: list[int], shortfall: np.ndarray) -> np.ndarray:  # fmt: skip
    """Smallest lead-arm joint rates that add ``shortfall`` to the face velocity."""
    jac = np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, jac, None, face.pose(d)[0], int(m.site_bodyid[face.site]))
    return np.linalg.pinv(jac[:, m.jnt_dofadr[arm]]) @ shortfall


def _measure_contact(m: mujoco.MjModel, d: mujoco.MjData, face: _Face, qpos: np.ndarray, *, dt: float, start: int, ball: np.ndarray) -> lsr.BallContact:  # fmt: skip
    """Sweep the face from frame ``start`` on, between frames too, for the ball."""
    n = max(1, ceil(dt / _CONTACT_SAMPLE_S))
    frames = np.arange(start * n, (len(qpos) - 1) * n + 1) / n
    poses = []
    for f in frames:
        i = min(int(f), len(qpos) - 2)
        d.qpos[:] = qpos[i] + (f - i) * (qpos[i + 1] - qpos[i])
        mj_lsr._forward_kinematics(m, d)
        poses.append(face.pose(d))
    centres, normals = (np.array(x) for x in zip(*poses, strict=True))
    return lsr.locate_ball_contact(frames * dt, centres, normals, ball_m=ball, dt=dt)


def _ik_sites(m: mujoco.MjModel, d: mujoco.MjData, jd: list[int], tgt: list[tuple[int, np.ndarray, tuple[int, ...]]], damp: float = 0.08, iters: int = 16) -> None:  # fmt: skip
    qa, dof, jp, jr = m.jnt_qposadr[jd], m.jnt_dofadr[jd], np.zeros((3, m.nv)), np.zeros((3, m.nv))  # fmt: skip
    for _ in range(iters):
        mj_lsr._forward_kinematics(m, d)
        er, jc = [], []
        for sid, p, ax in tgt:
            mujoco.mj_jacSite(m, d, jp, jr, sid)
            er.append((p - d.site_xpos[sid])[list(ax)])
            jc.append(jp[list(ax)][:, dof])
        e = np.concatenate(er)
        if float(np.linalg.norm(e)) < 0.002:
            break
        d.qpos[qa] += np.clip(lsr.damped_least_squares_step(np.vstack(jc), e, damp), -0.15, 0.15)  # fmt: skip
    mj_lsr._forward_kinematics(m, d)


def _fit_arm_pitch(m: mujoco.MjModel, d: mujoco.MjData, q0: np.ndarray, arm_y: tuple[int, int], face: _Face, tgt_z: float) -> float:  # fmt: skip
    lo, hi = -0.35, 0.35
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        d.qpos[:] = q0
        d.qpos[list(arm_y)] += mid
        mj_lsr._forward_kinematics(m, d)
        lo, hi = (mid, hi) if float(face.pose(d)[0][2]) > tgt_z else (lo, mid)
    return 0.5 * (lo + hi)


def _grounded_qpos(nq: int, adr: np.ndarray, row: np.ndarray, zq: int, z0: float) -> np.ndarray:  # fmt: skip
    q = np.zeros(nq)
    q[adr] = row
    q[zq] -= z0
    return q


def _mjerk(u: np.ndarray) -> np.ndarray:
    return u**3 * (10.0 - 15.0 * u + 6.0 * u**2)


def _yaw(d: mujoco.MjData, bid: int) -> float:
    m = d.xmat[bid].reshape(3, 3)
    return float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))


def _base_pose(p: gss.GolferSwingProfileV1, add: float) -> dict[str, float]:
    k, r, sc, st = -float(np.radians(p.address_knee_flex_deg)), np.radians, p.scapula_relax_offset_rad, p.address_spine_tilt_deg  # fmt: skip
    hf = float(r(p.address_knee_flex_deg * 0.7 + st * 0.45))
    return {"HipInputY": float(r(0.45 * st)), "SpineInputY": float(r(0.55 * st)), "LScapInputX": sc, "RScapInputX": sc, "hip_flexion_l": hf, "hip_flexion_r": hf, "hip_adduction_l": add, "hip_adduction_r": add, "hip_rotation_l": -float(r(0.75 * p.stance_open_deg)), "hip_rotation_r": -float(r(0.25 * p.stance_open_deg)), "knee_angle_l": k, "knee_angle_r": k, "ankle_angle_l": -0.45 * k, "ankle_angle_r": -0.45 * k}  # fmt: skip


def _calib_add(m: mujoco.MjModel, d: mujoco.MjData, jnt: Mapping[str, int], p: gss.GolferSwingProfileV1) -> float:  # fmt: skip
    hl, hr, ql, qr = m.site("contact_site_heel_l").id, m.site("contact_site_heel_r").id, m.jnt_qposadr[jnt["hip_adduction_l"]], m.jnt_qposadr[jnt["hip_adduction_r"]]  # fmt: skip
    d.qpos[:] = 0.0
    for k, v in _base_pose(p, 0.0).items():
        d.qpos[m.jnt_qposadr[jnt[k]]] = v
    mj_lsr._forward_kinematics(m, d)
    wt = p.stance_width_shoulder_ratio * float(np.linalg.norm(d.xpos[m.body(_LA).id] - d.xpos[m.body(_RA).id]))  # fmt: skip
    a0, a1, d.qpos[ql], d.qpos[qr] = -0.10, -0.22, -0.10, -0.10
    mj_lsr._forward_kinematics(m, d)
    w0 = float(np.linalg.norm(d.site_xpos[hl] - d.site_xpos[hr]))
    for _ in range(4):
        d.qpos[ql] = d.qpos[qr] = a1
        mj_lsr._forward_kinematics(m, d)
        w1 = float(np.linalg.norm(d.site_xpos[hl] - d.site_xpos[hr]))
        if abs(wt - w1) < 0.002 or abs(w1 - w0) < 1e-6:
            break
        a0, w0, a1 = a1, w1, float(np.clip(a1 + (wt - w1) * (a1 - a0) / (w1 - w0), -0.5, -0.02))  # fmt: skip
    return a1


def _through_impact(knots: tuple[np.ndarray, ...], nd: int, nf: int) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """C1 rows from the top through impact to the finish, and the slope at impact.

    ``knots`` are the top, early-downswing, impact and finish poses. Rows start
    one frame after the top, so row ``nd - 1`` is exactly the impact pose; the
    slope is per frame. Monotone (PCHIP) slopes, at rest at both ends.
    """
    t, poses = np.array([0.0, nd // 2, nd, nd + nf]), np.vstack(knots)
    slopes = PchipInterpolator(t, poses).derivative()(t)
    slopes[[0, -1]] = 0.0
    return CubicHermiteSpline(t, poses, slopes)(np.arange(1, nd + nf + 1)), slopes[2]


def _build_rows(p: gss.GolferSwingProfileV1, add: float, names: list[str]) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Joint rows of the whole swing and their per-frame slope at impact."""
    r, base = np.radians, _base_pose(p, add)
    kn, ext, pl, pt, tt = base["knee_angle_l"], float(r(p.arm_extension_bias * 8)), float(r(p.shaft_plane_offset_deg)), -float(r(p.pelvis_turn_top_deg)), -float(r(p.thorax_turn_top_deg - p.pelvis_turn_top_deg))  # fmt: skip
    ht, hf, wf, lag, hl, fl = p.hand_height_top_offset_m * 1.4, p.finish_hand_height_offset_m * 1.4, -float(r(p.lead_wrist_flexion_top_deg)), float(r(p.downswing_lag_deg)), float(np.clip(p.lead_heel_lift_top_m * 4.8, 0.0, 0.65)), float(r(p.trail_elbow_flare_top_deg))  # fmt: skip
    rr, sk, sl, dt = p.release_rate, -p.transition_squat_m * 4.5, p.pelvis_slide_impact_m, p.dt_s  # fmt: skip
    arms: list[list[float]] = [[6, 68, 4, -10, -30, -12, 8, 68, -14], [-32, 34, 18, -12, 10, 0, 4, 38, -35], [-56, 4, 32, -10, 42, 0, -8, 12, -86], [-36, 26, 14, -12, 44, 0, 4, 30, -76], [-8, 68, -6 * rr, -8, -26, -10, 4, 68, -14], [48, -6, -38 * rr, -82, 32, 8, 36, 6, -52]]  # fmt: skip
    bias: list[list[float]] = [[0, 0, 0, ext, 0, 0, 0, 0, 0], [0.3 * pl, -0.4 * ht, 0, ext, 0, 0, 0, 0, 0], [pl, -ht, 0, ext, 0, 0, -fl, -ht, 0], [0.6 * pl, -0.3 * ht, 0, ext, 0, 0, 0, 0, 0], [0, 0, 0, ext, 0, 0, 0, 0, 0], [-0.3 * pl, -hf, 0, 0, 0, -hf, 0, -hf, 0]]  # fmt: skip
    mods = [{}, {"HipInputZ": 0.35 * pt, "TorsoInput": 0.45 * tt, "LWInputY": 0.4 * wf}, {"HipInputZ": pt, "TorsoInput": tt, "SpineInputX": -r(6), "LWInputY": wf, "ankle_angle_l": -0.45 * kn - hl, "knee_angle_l": kn - 0.35 * hl}, {"TranslationInputY": 0.35 * sl, "HipInputZ": r(8), "TorsoInput": 0.65 * tt, "SpineInputX": r(6), "knee_angle_l": kn + sk, "knee_angle_r": kn + sk, "LWInputX": r(44) + lag, "LWInputY": wf}, {"TranslationInputY": 0.25 * sl, "HipInputZ": r(22), "TorsoInput": r(2), "SpineInputX": r(6), "knee_angle_l": -r(8), "ankle_angle_l": r(4)}, {"TranslationInputY": 0.85 * sl, "HipInputZ": r(p.finish_pelvis_turn_deg), "TorsoInput": r(24), "SpineInputY": -r(p.finish_spine_extension_deg), "SpineInputX": r(6), "knee_angle_l": -r(6), "ankle_angle_l": r(3), "ankle_angle_r": -r(22)}]  # fmt: skip
    v0, v1, v2, v3, v4, v5 = [np.array([float(({**base, **dict(zip(_ARM, r(a) + b, strict=True)), **m}).get(n, 0.0)) for n in names]) for a, b, m in zip(arms, bias, mods, strict=True)]  # fmt: skip
    nb, nd, nf = max(20, round(p.backswing_duration_s / dt)), max(12, round(p.downswing_duration_s / dt)), max(20, round(p.follow_through_duration_s / dt))  # fmt: skip
    strike, slope = _through_impact((v2, v3, v4, v5), nd, nf)
    return np.vstack([np.tile(v0, (max(2, round(p.address_hold_s / dt)), 1)), v0 + np.outer(_mjerk(np.linspace(0, 1, nb // 2)), v1 - v0), v1 + np.outer(_mjerk(np.linspace(0, 1, nb - nb // 2)), v2 - v1), np.tile(v2, (max(2, round(p.transition_pause_s / dt)), 1)), strike, np.tile(v5, (max(3, round(0.06 / dt)), 1))]), slope  # fmt: skip


def solve_golfer_swing(profile: gss.GolferSwingProfileV1, *, model_xml: str, spec: Mapping[str, Any], club_spec: Any | None = None) -> lsr.LegendSwingReplay:  # fmt: skip
    """Solve a distinct, grounded, closed-grip MuJoCo swing from ``profile``.

    The ball sits against the address face at ``tee_height_m``; the downswing
    is bent through it. ``clubhead_xyz`` is the face-centre path. Raises
    ``BallMissError`` when the finished trajectory does not strike the ball.
    """
    _ = club_spec
    d = mujoco.MjData(m := mujoco.MjModel.from_xml_string(model_xml))
    jnt = {m.joint(j).name: j for j in range(m.njnt)}
    names = [n for n in spec["coordinate_order"] if n in jnt]
    adr = np.array([int(m.jnt_qposadr[jnt[n]]) for n in names], dtype=int)
    rows, slope = _build_rows(profile, _calib_add(m, d, jnt, profile), names)
    feet, arm = [m.site(s).id for s in lsr.FOOT_SITES], [jnt[n] for n in lsr.TRAIL_ARM if n in jnt]  # fmt: skip
    hl, hr, tl, tr = (m.site(f"contact_site_{s}").id for s in ("heel_l", "heel_r", "toe_l", "toe_r"))  # fmt: skip
    face, zq = _club_face(m, spec), int(m.jnt_qposadr[jnt["TranslationInputZ"]])
    lead = [jnt[n] for n in _LEAD_ARM]
    jl, jr = ([jnt[n] for n in _LEGS[s] if n in jnt] for s in ("l", "r"))
    d.qpos[:], d.qpos[adr] = 0.0, rows[0]
    mj_lsr._forward_kinematics(m, d)
    z0 = float(d.site_xpos[feet, 2].min())
    d.qpos[zq] -= z0
    mj_lsr._forward_kinematics(m, d)
    pl0, pr0, tl0, tr0 = (d.site_xpos[x].copy() for x in (hl, hr, tl, tr))
    pl0[2], pr0[2], tl0[2], tr0[2] = 0.0, 0.0, 0.023, 0.023
    nb_i, nd_i, i_ah = max(20, round(profile.backswing_duration_s / profile.dt_s)), max(12, round(profile.downswing_duration_s / profile.dt_s)), max(2, round(profile.address_hold_s / profile.dt_s))  # fmt: skip
    i_top, i_imp = i_ah + nb_i, i_ah + nb_i + max(2, round(profile.transition_pause_s / profile.dt_s)) + nd_i - 1  # fmt: skip
    ly, ry, arm_q = int(m.jnt_qposadr[jnt["LSInputY"]]), int(m.jnt_qposadr[jnt["RSInputY"]]), m.jnt_qposadr[arm]  # fmt: skip
    dy_a = _fit_arm_pitch(m, d, _grounded_qpos(m.nq, adr, rows[0], zq, z0), (ly, ry), face, profile.tee_height_m)  # fmt: skip
    prev_arm: np.ndarray | None = None
    qpos: list[np.ndarray] = []
    club: list[np.ndarray] = []
    gap: list[float] = []
    foot: list[float] = []

    def pose_body(fi: int, row: np.ndarray, bend: np.ndarray) -> None:
        """Pose everything but the trail arm; ``bend`` is added to the lead arm."""
        d.qpos[:], d.qpos[adr] = 0.0, row
        d.qpos[zq] -= z0
        wa = float(np.clip(1.0 - max(0.0, fi - i_ah) / max(nb_i * 0.5, 1.0), 0.0, 1.0)) if fi <= i_top else 0.0  # fmt: skip
        d.qpos[[ly, ry]] += wa * dy_a
        d.qpos[m.jnt_qposadr[lead]] += bend
        d.qpos[ry] += bend[_LEAD_ARM.index("LSInputY")]
        lh, rh = (profile.lead_heel_lift_top_m * float(np.clip((fi - i_ah) / max(nb_i, 1), 0.0, 1.0)) ** 2, 0.0) if fi <= i_top else ((profile.lead_heel_lift_top_m * (1.0 - float(np.clip((fi - i_top) / max(i_imp - i_top, 1), 0.0, 1.0))), 0.0) if fi <= i_imp else (0.0, 0.085 * float(np.clip((fi - i_imp) / max(len(rows) - 1 - i_imp, 1), 0.0, 1.0))))  # fmt: skip
        _ik_sites(m, d, jl, [(hl, np.array([pl0[0], pl0[1], lh]), (2,) if lh > 0.005 else (0, 1, 2)), (tl, np.array([tl0[0], tl0[1], 0.023]), (0, 1, 2))])  # fmt: skip
        _ik_sites(m, d, jr, [(hr, np.array([pr0[0], pr0[1], rh]), (2,) if rh > 0.005 else (0, 1, 2)), (tr, np.array([tr0[0], tr0[1], 0.023]), (0, 1, 2))])  # fmt: skip
        d.qpos[zq] -= float(d.site_xpos[feet, 2].min())
        mj_lsr._forward_kinematics(m, d)

    def face_at(fi: int, row: np.ndarray, bend: np.ndarray) -> np.ndarray:
        pose_body(fi, row, bend)
        return face.pose(d)[0]

    straight, lead_q = np.zeros(len(lead)), m.jnt_qposadr[lead]
    pose_body(0, rows[0], straight)
    face_c, face_n = face.pose(d)
    ball = ball_position_at_address(face_c, face_n, ground_height_m=profile.tee_height_m - BALL_RADIUS_M)  # fmt: skip
    pose_body(i_imp, rows[i_imp], straight)
    unbent = d.qpos[lead_q].copy()
    _reach_ball(m, d, face, lead, ball - BALL_RADIUS_M * face_n, face_n)
    reach = d.qpos[lead_q] - unbent
    # Constant acceleration from rest at the top: twice the mean downswing speed.
    drop = np.array([face_at(k, rows[k], straight) for k in range(i_imp - nd_i, i_imp + 1)])  # fmt: skip
    speed = 2.0 * float(np.linalg.norm(np.diff(drop, axis=0), axis=1).sum()) / (nd_i * profile.dt_s)  # fmt: skip
    step = _RATE_STEP_S / profile.dt_s * slope
    before, after = (face_at(i_imp, rows[i_imp] + s * step, reach) for s in (-1, 1))
    pose_body(i_imp, rows[i_imp], reach)
    rate = _lead_rate(m, d, face, lead, speed * face_n - (after - before) / (2.0 * _RATE_STEP_S))  # fmt: skip
    for fi, row in enumerate(rows):
        lag = (fi - i_imp) / (nd_i * _BEND_WINDOW)
        near = float(np.exp(-(lag**2))) if fi >= i_ah + nb_i else 0.0
        pose_body(fi, row, near * (reach + (fi - i_imp) * profile.dt_s * rate))
        g = mj_lsr._close_grip(m, d, arm)
        if g > 2.0 and prev_arm is not None:
            d.qpos[arm_q] = prev_arm
            mj_lsr._forward_kinematics(m, d)
            g = mj_lsr._close_grip(m, d, arm)
        prev_arm = d.qpos[arm_q].copy()
        gap.append(g)
        qpos.append(d.qpos.copy())
        club.append(face.pose(d)[0])
        foot.append(float(d.site_xpos[feet, 2].min()))
    qa, ca = np.array(qpos), np.array(club)
    contact = _measure_contact(m, d, face, qa, dt=profile.dt_s, start=i_top, ball=ball)
    keys, spd = lsr.detect_swing_keyframes(ca, profile.dt_s, impact=contact.frame), np.linalg.norm(np.gradient(ca, profile.dt_s, axis=0), axis=1)  # fmt: skip
    d.qpos[:] = qa[keys["address"]]
    mj_lsr._forward_kinematics(m, d)
    stance_r = float(np.linalg.norm(d.site_xpos[hl] - d.site_xpos[hr]) / max(float(np.linalg.norm(d.xpos[m.body(_LA).id] - d.xpos[m.body(_RA).id])), 1e-6))  # fmt: skip
    d.qpos[:] = qa[keys["top"]]
    mj_lsr._forward_kinematics(m, d)
    pt, tt, heel_mm = _yaw(d, m.body(_PELV).id), _yaw(d, m.body(_TORS).id), 1000.0 * float(d.site_xpos[hl, 2])  # fmt: skip
    tbs, tds = (keys["top"] - keys["address"]) * profile.dt_s, max((keys["impact"] - keys["top"]) * profile.dt_s, 1e-6)  # fmt: skip
    return lsr.LegendSwingReplay(
        golfer=profile.golfer_slug, model_xml=model_xml, qpos=qa, clubhead_xyz=ca, keyframes=keys, closure_mm={k: gap[i] for k, i in keys.items()}, min_foot_z_m={k: foot[i] for k, i in keys.items()}, max_closure_mm_all_frames=float(max(gap)), stature_scale=float(spec["subject"]["stature_m"]) / lsr.SOURCE_STATURE_M, trajectory_sha256=gss.trajectory_sha256(qa), dt_s=profile.dt_s, ball_position_m=(float(ball[0]), float(ball[1]), float(ball[2])), contact=contact,
        biomechanics={"stance_width_shoulder_ratio": stance_r, "tempo_ratio": tbs / tds, "x_factor_deg": abs(tt - pt), "pelvis_turn_top_deg": abs(pt), "thorax_turn_top_deg": abs(tt), "lead_heel_lift_top_mm": heel_mm, "transition_squat_mm": 1000.0 * profile.transition_squat_m, "clubhead_speed_mps": float(spd.max()), "impact_clubhead_speed_mps": float(spd[keys["impact"]]), "impact_closing_speed_mps": contact.closing_speed_mps, "max_grip_gap_mm": float(max(gap)), "min_foot_z_m": float(min(foot)), "evidence_tier": profile.evidence_tier, "timing_uncertainty_ms": profile.timing_uncertainty_ms, "backswing_duration_s": tbs, "downswing_duration_s": tds, "total_duration_s": (len(qa) - 1) * profile.dt_s},
    )  # fmt: skip


def verify_appearance_physics_invariance(plain_xml: str, dressed_xml: str, qpos: np.ndarray) -> dict[str, Any]:  # fmt: skip
    """Verify visual appearance adds zero physics divergence or rollout drift."""
    mp, md = (mujoco.MjModel.from_xml_string(x) for x in (plain_xml, dressed_xml))
    dp, dd = mujoco.MjData(mp), mujoco.MjData(md)
    dp.qpos[:] = dd.qpos[:] = qpos
    mujoco.mj_step(mp, dp)
    mujoco.mj_step(md, dd)
    dq, dv = float(np.max(np.abs(dp.qpos - dd.qpos))), float(np.max(np.abs(dp.qvel - dd.qvel)))  # fmt: skip
    dig_p, dig_d = (body_skin_layer.seeded_rollout_digest(x) for x in (mp, md))
    return {"passed": dq <= 1e-9 and dv <= 1e-9 and dig_p == dig_d, "max_dqpos": dq, "max_dqvel": dv, "plain_digest": dig_p, "dressed_digest": dig_d}  # fmt: skip
