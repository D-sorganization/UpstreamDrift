"""MuJoCo side of ``src.shared.python.motion_matching.legend_swing_replay``."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from src.shared.python.motion_matching import legend_swing_replay as lsr

if TYPE_CHECKING:
    from src.shared.python.motion_matching.golfer_swing_schema import (
        GolferSwingProfileV1,
    )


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
    for _ in range(16):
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


def replay_legend_swing(
    golfer: str,
    repo: Path = lsr.REPO,
    *,
    config_dir: Path | None = None,
    model_xml: str | None = None,
    spec: dict[str, object] | None = None,
) -> lsr.LegendSwingReplay:
    """Solve ``golfer``'s fitted swing profile; fail closed if unfitted."""
    from src.shared.python.motion_matching import golfer_swing_schema as gss

    profile = gss.load_golfer_swing_profile(
        golfer,
        config_dir=config_dir
        if config_dir is not None
        else repo / "src/config/necromatcher_swings",
    )
    return replay_swing_profile(profile, repo, model_xml=model_xml, spec=spec)


def replay_swing_profile(
    profile: GolferSwingProfileV1,
    repo: Path = lsr.REPO,
    *,
    model_xml: str | None = None,
    spec: dict[str, object] | None = None,
) -> lsr.LegendSwingReplay:
    """Solve an already validated ``profile`` on its own golfer's model.

    No profile file is read, so the swing matches the snapshot the caller holds.
    """
    from src.engines.physics_engines.mujoco.python import golfer_swing_solver as gss_mj

    golfer = profile.golfer_slug
    if model_xml is None or spec is None:
        if golfer not in lsr.LEGEND_MODELS:
            from src.engines.physics_engines.mujoco.python.full_body_mjcf import (
                export_full_body_mjcf,
            )
            from src.shared.python.model_appearance import player_models

            spec = player_models.build_player_spec(golfer, profile.club_id)
            model_xml, _ = export_full_body_mjcf(
                json.dumps(spec).encode("utf-8"), visual=False
            )
        else:
            archive, entry = lsr.LEGEND_MODELS[golfer]
            with zipfile.ZipFile(repo / archive) as z:
                model_xml = z.read(entry + "model.xml").decode("utf-8")
                subject = json.loads(z.read(entry + "model.json"))["subject"]
            source = json.loads((repo / lsr.SOURCE_SPEC).read_text("utf-8"))
            spec = {**source, "subject": subject}  # the legend's own stature
    return gss_mj.solve_golfer_swing(profile, model_xml=model_xml, spec=spec)
