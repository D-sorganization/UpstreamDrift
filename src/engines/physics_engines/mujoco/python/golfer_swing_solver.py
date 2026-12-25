"""Biomechanics-driven MuJoCo swing solver for Necromatcher golfer profiles.

Verified signs (RH, HipInputZ=0 -> faces +X, target +Y, up +Z): HipInputZ and
TorsoInput < 0 turn right (backswing); {L,R}ScapInputX < 0 relax shoulders;
LSInputY > 0 lowers arms; hip_adduction < 0 widens stance; hip_rotation < 0 flares
open; ankle_angle_l < 0 lifts lead heel; knee_angle < 0 flexes.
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


def _mjerk(u: np.ndarray) -> np.ndarray:
    return u**3 * (10.0 - 15.0 * u + 6.0 * u**2)


def _yaw(d: mujoco.MjData, bid: int) -> float:
    m = d.xmat[bid].reshape(3, 3)
    return float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))


def _base_pose(p: gss.GolferSwingProfileV1, add: float) -> dict[str, float]:
    k, r = -float(np.radians(p.address_knee_flex_deg)), np.radians
    hf = float(r(p.address_knee_flex_deg * 0.7 + p.address_spine_tilt_deg * 0.45))
    sc, st = p.scapula_relax_offset_rad, p.address_spine_tilt_deg
    return {
        "HipInputY": float(r(0.45 * st)), "SpineInputY": float(r(0.55 * st)),
        "LScapInputX": sc, "RScapInputX": sc, "hip_flexion_l": hf, "hip_flexion_r": hf,
        "hip_adduction_l": add, "hip_adduction_r": add,
        "hip_rotation_l": -float(r(0.75 * p.stance_open_deg)),
        "hip_rotation_r": -float(r(0.25 * p.stance_open_deg)),
        "knee_angle_l": k, "knee_angle_r": k, "ankle_angle_l": -0.45 * k, "ankle_angle_r": -0.45 * k,
    }  # fmt: skip


def _calib_add(m: mujoco.MjModel, d: mujoco.MjData, jnt: Mapping[str, int], p: gss.GolferSwingProfileV1) -> float:  # fmt: skip
    hl, hr = m.site("contact_site_heel_l").id, m.site("contact_site_heel_r").id
    ql, qr = m.jnt_qposadr[jnt["hip_adduction_l"]], m.jnt_qposadr[jnt["hip_adduction_r"]]  # fmt: skip
    d.qpos[:] = 0.0
    for k, v in _base_pose(p, 0.0).items():
        d.qpos[m.jnt_qposadr[jnt[k]]] = v
    mj_lsr._forward_kinematics(m, d)
    wt = p.stance_width_shoulder_ratio * float(np.linalg.norm(d.xpos[m.body(_LA).id] - d.xpos[m.body(_RA).id]))  # fmt: skip
    a0, a1 = -0.10, -0.22
    d.qpos[ql] = d.qpos[qr] = a0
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
    kn, ext, pl = base["knee_angle_l"], float(r(p.arm_extension_bias * 8)), float(r(p.shaft_plane_offset_deg))  # fmt: skip
    pt, tt = -float(r(p.pelvis_turn_top_deg)), -float(r(p.thorax_turn_top_deg - p.pelvis_turn_top_deg))  # fmt: skip
    ht, hf = p.hand_height_top_offset_m * 1.4, p.finish_hand_height_offset_m * 1.4
    wf, lag = -float(r(p.lead_wrist_flexion_top_deg)), float(r(p.downswing_lag_deg))
    hl, fl = float(np.clip(p.lead_heel_lift_top_m * 4.8, 0.0, 0.65)), float(r(p.trail_elbow_flare_top_deg))  # fmt: skip
    rr, sk, sl = p.release_rate, -p.transition_squat_m * 4.5, p.pelvis_slide_impact_m
    arms: list[list[float]] = [[-8, 66, 4, -10, -26, -12, 8, 66, -14], [-32, 34, 18, -12, 10, 0, 4, 38, -35], [-56, 4, 32, -10, 42, 0, -8, 12, -86], [-36, 26, 14, -12, 44, 0, 4, 30, -76], [-4, 66, -12 * rr, -6, -26, -10, 10, 64, -14], [48, -6, -38 * rr, -82, 32, 8, 36, 6, -52]]  # fmt: skip
    bias: list[list[float]] = [[0, 0, 0, ext, 0, 0, 0, 0, 0], [0.3 * pl, -0.4 * ht, 0, ext, 0, 0, 0, 0, 0], [pl, -ht, 0, ext, 0, 0, -fl, -ht, 0], [0.6 * pl, -0.3 * ht, 0, ext, 0, 0, 0, 0, 0], [0, 0, 0, ext, 0, 0, 0, 0, 0], [-0.3 * pl, -hf, 0, 0, 0, -hf, 0, -hf, 0]]  # fmt: skip
    mods = [{}, {"HipInputZ": 0.35 * pt, "TorsoInput": 0.45 * tt, "LWInputY": 0.4 * wf}, {"HipInputZ": pt, "TorsoInput": tt, "SpineInputX": -r(6), "LWInputY": wf, "ankle_angle_l": -0.45 * kn - hl, "knee_angle_l": kn - 0.35 * hl}, {"TranslationInputY": 0.45 * sl, "HipInputZ": r(8), "TorsoInput": 0.65 * tt, "SpineInputX": r(8), "knee_angle_l": kn + sk, "knee_angle_r": kn + sk, "LWInputX": r(44) + lag, "LWInputY": wf}, {"TranslationInputY": sl, "HipInputZ": r(32), "TorsoInput": r(4), "SpineInputX": r(12), "knee_angle_l": -r(8), "ankle_angle_l": r(4)}, {"TranslationInputY": 1.15 * sl, "HipInputZ": r(p.finish_pelvis_turn_deg), "TorsoInput": r(24), "SpineInputY": -r(p.finish_spine_extension_deg), "SpineInputX": r(6), "knee_angle_l": -r(6), "ankle_angle_l": r(3), "ankle_angle_r": -r(22)}]  # fmt: skip
    v0, v1, v2, v3, v4, v5 = [np.array([float(({**base, **dict(zip(_ARM, r(a) + b, strict=True)), **m}).get(n, 0.0)) for n in names]) for a, b, m in zip(arms, bias, mods, strict=True)]  # fmt: skip
    dt = p.dt_s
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
    head, zq = m.body(lsr.CLUBHEAD_BODY).id, int(m.jnt_qposadr[jnt["TranslationInputZ"]])  # fmt: skip
    qpos, club, gap, foot = [], [], [], []
    for row in rows:
        d.qpos[:] = 0.0
        d.qpos[adr] = row
        mj_lsr._forward_kinematics(m, d)
        d.qpos[zq] -= float(d.site_xpos[feet, 2].min())
        mj_lsr._forward_kinematics(m, d)
        gap.append(mj_lsr._close_grip(m, d, arm))
        qpos.append(d.qpos.copy())
        club.append(d.xpos[head].copy())
        foot.append(float(d.site_xpos[feet, 2].min()))
    qa, ca = np.array(qpos), np.array(club)
    keys = lsr.detect_swing_keyframes(ca, profile.dt_s)
    spd = np.linalg.norm(np.gradient(ca, profile.dt_s, axis=0), axis=1)
    d.qpos[:] = qa[keys["address"]]
    mj_lsr._forward_kinematics(m, d)
    hl, hr, tl = (m.site(f"contact_site_{s}").id for s in ("heel_l", "heel_r", "toe_l"))  # fmt: skip
    sw = max(float(np.linalg.norm(d.xpos[m.body(_LA).id] - d.xpos[m.body(_RA).id])), 1e-6)  # fmt: skip
    stance_r = float(np.linalg.norm(d.site_xpos[hl] - d.site_xpos[hr]) / sw)
    d.qpos[:] = qa[keys["top"]]
    mj_lsr._forward_kinematics(m, d)
    pt, tt = _yaw(d, m.body(_PELV).id), _yaw(d, m.body(_TORS).id)
    heel_mm = 1000.0 * float(d.site_xpos[hl, 2] - d.site_xpos[tl, 2])
    tbs, tds = (keys["top"] - keys["address"]) * profile.dt_s, max((keys["impact"] - keys["top"]) * profile.dt_s, 1e-6)  # fmt: skip
    ch0 = ca[keys["address"]]
    return lsr.LegendSwingReplay(
        golfer=profile.golfer_slug, model_xml=model_xml, qpos=qa, clubhead_xyz=ca,
        keyframes=keys, closure_mm={k: gap[i] for k, i in keys.items()},
        min_foot_z_m={k: foot[i] for k, i in keys.items()},
        max_closure_mm_all_frames=float(max(gap)),
        stature_scale=float(spec["subject"]["stature_m"]) / 1.78,
        trajectory_sha256=gss.trajectory_sha256(qa), dt_s=profile.dt_s,
        ball_position_m=(float(ch0[0]), float(ch0[1]), float(profile.tee_height_m)),
        biomechanics={
            "stance_width_shoulder_ratio": stance_r, "tempo_ratio": tbs / tds,
            "x_factor_deg": abs(tt - pt), "pelvis_turn_top_deg": abs(pt),
            "thorax_turn_top_deg": abs(tt), "lead_heel_lift_top_mm": heel_mm,
            "transition_squat_mm": 1000.0 * profile.transition_squat_m,
            "clubhead_speed_mps": float(spd.max()), "max_grip_gap_mm": float(max(gap)),
            "min_foot_z_m": float(min(foot)), "evidence_tier": profile.evidence_tier,
            "timing_uncertainty_ms": profile.timing_uncertainty_ms,
            "backswing_duration_s": tbs, "downswing_duration_s": tds,
            "total_duration_s": (len(qa) - 1) * profile.dt_s,
        },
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
