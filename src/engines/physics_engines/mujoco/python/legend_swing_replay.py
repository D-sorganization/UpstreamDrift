"""MuJoCo side of ``src.shared.python.motion_matching.legend_swing_replay``."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import mujoco
import numpy as np

from src.shared.python.motion_matching import legend_swing_replay as lsr


def _forward_kinematics(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Positions plus the com/cdof terms ``mj_jacSite`` reads."""
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)


def _close_grip(model: mujoco.MjModel, data: mujoco.MjData, arm: list[int]) -> float:
    """Re-close the trail hand on the club (position + orientation); return mm."""
    a, b = (model.site(s).id for s in lsr.CLOSURE_SITES)
    qadr, dofs = model.jnt_qposadr[arm], model.jnt_dofadr[arm]
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    qa, qb, qe, rot = np.zeros(4), np.zeros(4), np.zeros(4), np.zeros(3)
    for _ in range(12):
        mujoco.mju_mat2Quat(qa, data.site_xmat[a])
        mujoco.mju_mat2Quat(qb, data.site_xmat[b])
        mujoco.mju_negQuat(qe, qa)
        mujoco.mju_mulQuat(qe, qb, qe)
        mujoco.mju_quat2Vel(rot, qe, 1.0)
        err = np.concatenate([data.site_xpos[b] - data.site_xpos[a], rot])
        mujoco.mj_jacSite(model, data, jp, jr, a)
        jac = np.vstack([jp, jr])[:, dofs]
        data.qpos[qadr] += lsr.damped_least_squares_step(jac, err, damping=0.05)
        _forward_kinematics(model, data)
    return 1000.0 * float(np.linalg.norm(data.site_xpos[b] - data.site_xpos[a]))


def replay_legend_swing(golfer: str, repo: Path = lsr.REPO) -> lsr.LegendSwingReplay:
    """Retarget the measured swing onto ``golfer`` and measure every frame."""
    if golfer not in (known := lsr.LEGEND_MODELS):
        raise ValueError(f"unknown legend {golfer!r}; known: {sorted(known)}")
    archive, entry = known[golfer]
    with zipfile.ZipFile(repo / archive) as z:
        xml = z.read(entry + "model.xml").decode("utf-8")
        review = json.loads(z.read(entry + "review_pose.json"))
        subject = json.loads(z.read(entry + "model.json"))["subject"]
    spec = json.loads((repo / lsr.SOURCE_SPEC).read_text("utf-8"))
    order = tuple(spec["coordinate_order"])
    data = mujoco.MjData(model := mujoco.MjModel.from_xml_string(xml))
    jnt = {model.joint(j).name: j for j in range(model.njnt)}
    adr = lsr.coordinate_addresses(
        {n: int(model.jnt_qposadr[j]) for n, j in jnt.items()}, order
    )
    base = dict(zip(review["coordinate_order"], review["q"], strict=True))
    scale = float(subject["stature_m"]) / float(spec["subject"]["stature_m"])
    rows = lsr.retarget_rows(
        np.load(repo / lsr.SOURCE_SWING)["q"],
        order,
        base_translation={n: base[n] for n in order if n.startswith("Translation")},
        scale=scale,
    )
    feet = [model.site(s).id for s in lsr.FOOT_SITES]
    data.qpos[:] = 0.0
    data.qpos[adr] = rows[0]
    _forward_kinematics(model, data)
    # Ground the address: lowest foot contact site on z = 0 (world z is up).
    rows[:, order.index("TranslationInputZ")] -= data.site_xpos[feet, 2].min()
    arm = [jnt[n] for n in lsr.TRAIL_ARM]
    head = model.body(lsr.CLUBHEAD_BODY).id
    qpos, club, gap, foot = [], [], [], []
    for row in rows:
        data.qpos[:] = 0.0
        data.qpos[adr] = row
        _forward_kinematics(model, data)
        gap.append(_close_grip(model, data, arm))
        qpos.append(data.qpos.copy())
        club.append(data.xpos[head].copy())
        foot.append(float(data.site_xpos[feet, 2].min()))
    keys = lsr.detect_swing_keyframes(clubhead := np.array(club), lsr.SOURCE_DT_S)
    return lsr.LegendSwingReplay(
        golfer=golfer,
        model_xml=xml,
        qpos=np.array(qpos),
        clubhead_xyz=clubhead,
        keyframes=keys,
        closure_mm={k: gap[i] for k, i in keys.items()},
        min_foot_z_m={k: foot[i] for k, i in keys.items()},
        max_closure_mm_all_frames=float(max(gap)),
        stature_scale=scale,
    )
