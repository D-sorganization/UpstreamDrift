"""Biomechanics-driven MuJoCo swing solver for Necromatcher golfer profiles.

Signs (RH, HipInputZ=0 -> +X, target +Y, up +Z): HipInputZ/TorsoInput < 0 turn right;
ScapInputX < 0 relax; LSInputY > 0 lower arms; hip_adduction < 0 widen; ankle_l < 0 lift.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import mujoco
import numpy as np

from src.engines.physics_engines.mujoco.python import body_skin_layer
from src.engines.physics_engines.mujoco.python import legend_swing_replay as mj_lsr
from src.shared.python.motion_matching import golfer_swing_schema as gss
from src.shared.python.motion_matching import legend_swing_replay as lsr

_PELV = "solid_reference:GolfSwing3D_Kinetic/Hips and Torso Inputs/LowerTorso"
_TORS = "solid_reference:GolfSwing3D_Kinetic/Hips and Torso Inputs/UpperTorsoBase"
_LA = "solid_reference:GolfSwing3D_Kinetic/LUpperArm"
_RA = "solid_reference:GolfSwing3D_Kinetic/RUpperArm"
_ARM = ("LSInputX", "LSInputY", "LSInputZ", "LEInput", "LWInputX", "LWInputY", "RSInputX", "RSInputY", "REInput")  # fmt: skip
_LEGS = {s: tuple(f"{n}_{s}" for n in ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle", "subtalar_angle")) for s in ("l", "r")}  # fmt: skip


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


def _fit_arm_pitch(m: mujoco.MjModel, d: mujoco.MjData, q0: np.ndarray, arm_y: tuple[int, int], head: int, tgt_z: float) -> float:  # fmt: skip
    lo, hi = -0.35, 0.35
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        d.qpos[:] = q0
        d.qpos[list(arm_y)] += mid
        mj_lsr._forward_kinematics(m, d)
        lo, hi = (mid, hi) if float(d.xpos[head, 2]) > tgt_z else (lo, mid)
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


def _build_rows(p: gss.GolferSwingProfileV1, add: float, names: list[str]) -> np.ndarray:  # fmt: skip
    r, base = np.radians, _base_pose(p, add)
    kn, ext, pl, pt, tt = base["knee_angle_l"], float(r(p.arm_extension_bias * 8)), float(r(p.shaft_plane_offset_deg)), -float(r(p.pelvis_turn_top_deg)), -float(r(p.thorax_turn_top_deg - p.pelvis_turn_top_deg))  # fmt: skip
    ht, hf, wf, lag, hl, fl = p.hand_height_top_offset_m * 1.4, p.finish_hand_height_offset_m * 1.4, -float(r(p.lead_wrist_flexion_top_deg)), float(r(p.downswing_lag_deg)), float(np.clip(p.lead_heel_lift_top_m * 4.8, 0.0, 0.65)), float(r(p.trail_elbow_flare_top_deg))  # fmt: skip
    rr, sk, sl, dt = p.release_rate, -p.transition_squat_m * 4.5, p.pelvis_slide_impact_m, p.dt_s  # fmt: skip
    arms: list[list[float]] = [[6, 68, 4, -10, -30, -12, 8, 68, -14], [-32, 34, 18, -12, 10, 0, 4, 38, -35], [-56, 4, 32, -10, 42, 0, -8, 12, -86], [-36, 26, 14, -12, 44, 0, 4, 30, -76], [-8, 68, -6 * rr, -8, -26, -10, 4, 68, -14], [48, -6, -38 * rr, -82, 32, 8, 36, 6, -52]]  # fmt: skip
    bias: list[list[float]] = [[0, 0, 0, ext, 0, 0, 0, 0, 0], [0.3 * pl, -0.4 * ht, 0, ext, 0, 0, 0, 0, 0], [pl, -ht, 0, ext, 0, 0, -fl, -ht, 0], [0.6 * pl, -0.3 * ht, 0, ext, 0, 0, 0, 0, 0], [0, 0, 0, ext, 0, 0, 0, 0, 0], [-0.3 * pl, -hf, 0, 0, 0, -hf, 0, -hf, 0]]  # fmt: skip
    mods = [{}, {"HipInputZ": 0.35 * pt, "TorsoInput": 0.45 * tt, "LWInputY": 0.4 * wf}, {"HipInputZ": pt, "TorsoInput": tt, "SpineInputX": -r(6), "LWInputY": wf, "ankle_angle_l": -0.45 * kn - hl, "knee_angle_l": kn - 0.35 * hl}, {"TranslationInputY": 0.35 * sl, "HipInputZ": r(8), "TorsoInput": 0.65 * tt, "SpineInputX": r(6), "knee_angle_l": kn + sk, "knee_angle_r": kn + sk, "LWInputX": r(44) + lag, "LWInputY": wf}, {"TranslationInputY": 0.25 * sl, "HipInputZ": r(22), "TorsoInput": r(2), "SpineInputX": r(6), "knee_angle_l": -r(8), "ankle_angle_l": r(4)}, {"TranslationInputY": 0.85 * sl, "HipInputZ": r(p.finish_pelvis_turn_deg), "TorsoInput": r(24), "SpineInputY": -r(p.finish_spine_extension_deg), "SpineInputX": r(6), "knee_angle_l": -r(6), "ankle_angle_l": r(3), "ankle_angle_r": -r(22)}]  # fmt: skip
    v0, v1, v2, v3, v4, v5 = [np.array([float(({**base, **dict(zip(_ARM, r(a) + b, strict=True)), **m}).get(n, 0.0)) for n in names]) for a, b, m in zip(arms, bias, mods, strict=True)]  # fmt: skip
    nb, nd, nf = max(20, round(p.backswing_duration_s / dt)), max(12, round(p.downswing_duration_s / dt)), max(20, round(p.follow_through_duration_s / dt))  # fmt: skip
    return np.vstack([np.tile(v0, (max(2, round(p.address_hold_s / dt)), 1)), v0 + np.outer(_mjerk(np.linspace(0, 1, nb // 2)), v1 - v0), v1 + np.outer(_mjerk(np.linspace(0, 1, nb - nb // 2)), v2 - v1), np.tile(v2, (max(2, round(p.transition_pause_s / dt)), 1)), v2 + np.outer(np.linspace(0, 1, nd // 2) ** 1.5, v3 - v2), v3 + np.outer(np.linspace(0, 1, nd - nd // 2) ** 1.4, v4 - v3), v4 + np.outer(1.0 - (1.0 - np.linspace(0, 1, nf)) ** 2.2, v5 - v4), np.tile(v5, (max(3, round(0.06 / dt)), 1))])  # fmt: skip


def solve_golfer_swing(profile: gss.GolferSwingProfileV1, *, model_xml: str, spec: Mapping[str, Any], club_spec: Any | None = None) -> lsr.LegendSwingReplay:  # fmt: skip
    """Solve a distinct, grounded, closed-grip MuJoCo swing from ``profile``."""
    _ = club_spec
    d = mujoco.MjData(m := mujoco.MjModel.from_xml_string(model_xml))
    jnt = {m.joint(j).name: j for j in range(m.njnt)}
    names = [n for n in spec["coordinate_order"] if n in jnt]
    adr = np.array([int(m.jnt_qposadr[jnt[n]]) for n in names], dtype=int)
    rows = _build_rows(profile, _calib_add(m, d, jnt, profile), names)
    feet, arm = [m.site(s).id for s in lsr.FOOT_SITES], [jnt[n] for n in lsr.TRAIL_ARM if n in jnt]  # fmt: skip
    hl, hr, tl, tr = (m.site(f"contact_site_{s}").id for s in ("heel_l", "heel_r", "toe_l", "toe_r"))  # fmt: skip
    head, zq = m.body(lsr.CLUBHEAD_BODY).id, int(m.jnt_qposadr[jnt["TranslationInputZ"]])  # fmt: skip
    jl, jr = ([jnt[n] for n in _LEGS[s] if n in jnt] for s in ("l", "r"))
    d.qpos[:], d.qpos[adr] = 0.0, rows[0]
    mj_lsr._forward_kinematics(m, d)
    z0 = float(d.site_xpos[feet, 2].min())
    d.qpos[zq] -= z0
    mj_lsr._forward_kinematics(m, d)
    pl0, pr0, tl0, tr0 = (d.site_xpos[x].copy() for x in (hl, hr, tl, tr))
    pl0[2], pr0[2], tl0[2], tr0[2] = 0.0, 0.0, 0.023, 0.023
    nb_i, nd_i, i_ah = max(20, round(profile.backswing_duration_s / profile.dt_s)), max(12, round(profile.downswing_duration_s / profile.dt_s)), max(2, round(profile.address_hold_s / profile.dt_s))  # fmt: skip
    i_top, i_imp = i_ah + nb_i, i_ah + nb_i + max(2, round(profile.transition_pause_s / profile.dt_s)) + nd_i  # fmt: skip
    ly, ry, arm_q = int(m.jnt_qposadr[jnt["LSInputY"]]), int(m.jnt_qposadr[jnt["RSInputY"]]), m.jnt_qposadr[arm]  # fmt: skip
    q_addr, q_imp = (_grounded_qpos(m.nq, adr, rows[k], zq, z0) for k in (0, min(i_imp, len(rows) - 1)))  # fmt: skip
    dy_a = _fit_arm_pitch(m, d, q_addr, (ly, ry), head, profile.tee_height_m + 0.040)
    dy_i = _fit_arm_pitch(m, d, q_imp, (ly, ry), head, profile.tee_height_m + 0.038)
    prev_arm: np.ndarray | None = None
    qpos: list[np.ndarray] = []
    club: list[np.ndarray] = []
    gap: list[float] = []
    foot: list[float] = []
    for fi, row in enumerate(rows):
        d.qpos[:], d.qpos[adr] = 0.0, row
        d.qpos[zq] -= z0
        wa = float(np.clip(1.0 - max(0.0, fi - i_ah) / max(nb_i * 0.5, 1.0), 0.0, 1.0)) if fi <= i_top else 0.0  # fmt: skip
        dp = wa * dy_a + (1.0 - wa) * float(np.exp(-(((fi - i_imp) / max(nd_i * 0.32, 8.0)) ** 2))) * dy_i  # fmt: skip
        d.qpos[ly], d.qpos[ry] = d.qpos[ly] + dp, d.qpos[ry] + dp
        lh, rh = (profile.lead_heel_lift_top_m * float(np.clip((fi - i_ah) / max(nb_i, 1), 0.0, 1.0)) ** 2, 0.0) if fi <= i_top else ((profile.lead_heel_lift_top_m * (1.0 - float(np.clip((fi - i_top) / max(i_imp - i_top, 1), 0.0, 1.0))), 0.0) if fi <= i_imp else (0.0, 0.085 * float(np.clip((fi - i_imp) / max(len(rows) - 1 - i_imp, 1), 0.0, 1.0))))  # fmt: skip
        _ik_sites(m, d, jl, [(hl, np.array([pl0[0], pl0[1], lh]), (2,) if lh > 0.005 else (0, 1, 2)), (tl, np.array([tl0[0], tl0[1], 0.023]), (0, 1, 2))])  # fmt: skip
        _ik_sites(m, d, jr, [(hr, np.array([pr0[0], pr0[1], rh]), (2,) if rh > 0.005 else (0, 1, 2)), (tr, np.array([tr0[0], tr0[1], 0.023]), (0, 1, 2))])  # fmt: skip
        d.qpos[zq] -= float(d.site_xpos[feet, 2].min())
        mj_lsr._forward_kinematics(m, d)
        g = mj_lsr._close_grip(m, d, arm)
        if g > 2.0 and prev_arm is not None:
            d.qpos[arm_q] = prev_arm
            mj_lsr._forward_kinematics(m, d)
            g = mj_lsr._close_grip(m, d, arm)
        prev_arm = d.qpos[arm_q].copy()
        gap.append(g)
        qpos.append(d.qpos.copy())
        club.append(d.xpos[head].copy())
        foot.append(float(d.site_xpos[feet, 2].min()))
    qa, ca = np.array(qpos), np.array(club)
    keys, spd = lsr.detect_swing_keyframes(ca, profile.dt_s), np.linalg.norm(np.gradient(ca, profile.dt_s, axis=0), axis=1)  # fmt: skip
    d.qpos[:] = qa[keys["address"]]
    mj_lsr._forward_kinematics(m, d)
    stance_r = float(np.linalg.norm(d.site_xpos[hl] - d.site_xpos[hr]) / max(float(np.linalg.norm(d.xpos[m.body(_LA).id] - d.xpos[m.body(_RA).id])), 1e-6))  # fmt: skip
    d.qpos[:] = qa[keys["top"]]
    mj_lsr._forward_kinematics(m, d)
    pt, tt, heel_mm = _yaw(d, m.body(_PELV).id), _yaw(d, m.body(_TORS).id), 1000.0 * float(d.site_xpos[hl, 2])  # fmt: skip
    tbs, tds, ch0 = (keys["top"] - keys["address"]) * profile.dt_s, max((keys["impact"] - keys["top"]) * profile.dt_s, 1e-6), ca[keys["address"]]  # fmt: skip
    return lsr.LegendSwingReplay(
        golfer=profile.golfer_slug, model_xml=model_xml, qpos=qa, clubhead_xyz=ca, keyframes=keys, closure_mm={k: gap[i] for k, i in keys.items()}, min_foot_z_m={k: foot[i] for k, i in keys.items()}, max_closure_mm_all_frames=float(max(gap)), stature_scale=float(spec["subject"]["stature_m"]) / lsr.SOURCE_STATURE_M, trajectory_sha256=gss.trajectory_sha256(qa), dt_s=profile.dt_s, ball_position_m=(float(ch0[0]), float(ch0[1]), float(profile.tee_height_m)),
        biomechanics={"stance_width_shoulder_ratio": stance_r, "tempo_ratio": tbs / tds, "x_factor_deg": abs(tt - pt), "pelvis_turn_top_deg": abs(pt), "thorax_turn_top_deg": abs(tt), "lead_heel_lift_top_mm": heel_mm, "transition_squat_mm": 1000.0 * profile.transition_squat_m, "clubhead_speed_mps": float(spd.max()), "max_grip_gap_mm": float(max(gap)), "min_foot_z_m": float(min(foot)), "evidence_tier": profile.evidence_tier, "timing_uncertainty_ms": profile.timing_uncertainty_ms, "backswing_duration_s": tbs, "downswing_duration_s": tds, "total_duration_s": (len(qa) - 1) * profile.dt_s},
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
