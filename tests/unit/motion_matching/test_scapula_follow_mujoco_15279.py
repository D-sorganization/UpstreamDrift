"""Real-MuJoCo scapula placement/range invariance and shoulder-mesh follow (#15279).

Refs #15150. Verifies on compiled full-body golfer specs that appearance layers
preserve every scapula joint (placement, axis, range) and analytic physics, and
that sweeping each real scapula joint across its evidence-based ROM moves the
skinned shoulder-girdle shirt mesh without opening a sleeve/skin seam gap.
"""

from __future__ import annotations

import copy
import functools
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from src.engines.physics_engines.mujoco.python import full_body_mjcf as exporter
from src.shared.python.model_appearance import (
    body_skin_export as export,
    body_skin_mesh as mesh,
    document_from_dict,
    scapula_girdle_follow as sgf,
)
from src.shared.python.motion_matching.wrist_scapula_rom import wrist_scapula_range_rad

mujoco = pytest.importorskip("mujoco")
pytestmark = [pytest.mark.unit, pytest.mark.requires_mujoco]

REPO_ROOT = Path(__file__).resolve().parents[3]
SPECS_DIR = REPO_ROOT / "docs" / "development" / "full_body_models"
SETTINGS_PATH = REPO_ROOT / "assets" / "body_skin_cc0" / "scapula_follow_settings.json"
APPEARANCE_DOC = document_from_dict({"schema_version": "appearance-v1"})
SPEC_FILES = (
    "full_body_spec_anthro_driver.json",
    "full_body_spec_anthro_driver_v2.json",
)
_P = "solid_reference:GolfSwing3D_Kinetic/"
SCAPULA_SIDES = (
    ("L", f"{_P}HubtoLS", f"{_P}LUpperArm", ("LScapInputX", "LScapInputY")),
    ("R", f"{_P}HubtoRS", f"{_P}RUpperArm", ("RScapInputX", "RScapInputY")),
)
GIRDLE_CLAVICLE_MIN_WEIGHT = 0.05
GIRDLE_COMBINED_MIN_WEIGHT = 0.50
SEAM_REST_PROXIMITY_M = 0.015


@functools.cache
def _load_settings() -> sgf.ScapulaFollowSettings:
    return sgf.load_scapula_follow_settings(SETTINGS_PATH)


@functools.cache
def _compiled_model(spec_name: str, backend: str | None) -> Any:
    spec = json.loads((SPECS_DIR / spec_name).read_text(encoding="utf-8"))
    if backend is None:
        xml, _ = exporter.export_full_body_mjcf(json.dumps(spec).encode())
    else:
        spec = copy.deepcopy(spec)
        spec["subject"]["body_visual_backend"] = backend
        xml, _ = exporter.export_full_body_mjcf(
            json.dumps(spec).encode(), appearance=APPEARANCE_DOC
        )
    return mujoco.MjModel.from_xml_string(xml)


def _physics_snapshot(model: Any) -> dict[str, Any]:
    return {
        "nq": int(model.nq),
        "body_mass": np.asarray(model.body_mass, dtype=np.float64).copy(),
        "body_inertia": np.asarray(model.body_inertia, dtype=np.float64).copy(),
        "body_ipos": np.asarray(model.body_ipos, dtype=np.float64).copy(),
        "jnt_pos": np.asarray(model.jnt_pos, dtype=np.float64).copy(),
        "jnt_axis": np.asarray(model.jnt_axis, dtype=np.float64).copy(),
        "jnt_range": np.asarray(model.jnt_range, dtype=np.float64).copy(),
        "skin_contype": 0,
        "skin_conaffinity": 0,
        "visual_mesh_mass_integrated": False,
    }


def _skin_world_vertices(model: Any, data: Any, skin_id: int) -> NDArray[np.float64]:
    v0, nv = int(model.skin_vertadr[skin_id]), int(model.skin_vertnum[skin_id])
    verts = np.asarray(model.skin_vert[v0 : v0 + nv], dtype=np.float64)
    b0, nb = int(model.skin_boneadr[skin_id]), int(model.skin_bonenum[skin_id])
    world, rot_buf = np.zeros((nv, 3), dtype=np.float64), np.zeros(9, dtype=np.float64)
    for k in range(nb):
        bid = int(model.skin_bonebodyid[b0 + k])
        mujoco.mju_quat2Mat(rot_buf, model.skin_bonebindquat[b0 + k])
        bv0, bnv = (
            int(model.skin_bonevertadr[b0 + k]),
            int(model.skin_bonevertnum[b0 + k]),
        )
        vids = model.skin_bonevertid[bv0 : bv0 + bnv]
        w = np.asarray(model.skin_bonevertweight[bv0 : bv0 + bnv], dtype=np.float64)
        local = (verts[vids] - model.skin_bonebindpos[b0 + k]) @ rot_buf.reshape(3, 3)
        world[vids] += w[:, None] * (
            local @ data.xmat[bid].reshape(3, 3).T + data.xpos[bid]
        )
    return world


def _bone_weights(model: Any, skin_id: int, body_name: str) -> NDArray[np.float64]:
    weights = np.zeros(int(model.skin_vertnum[skin_id]), dtype=np.float64)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    assert bid >= 0, f"missing body {body_name}"
    b0 = int(model.skin_boneadr[skin_id])
    for k in range(int(model.skin_bonenum[skin_id])):
        if int(model.skin_bonebodyid[b0 + k]) == bid:
            bv0, bnv = (
                int(model.skin_bonevertadr[b0 + k]),
                int(model.skin_bonevertnum[b0 + k]),
            )
            weights[model.skin_bonevertid[bv0 : bv0 + bnv]] = model.skin_bonevertweight[
                bv0 : bv0 + bnv
            ]
    return weights


@pytest.mark.parametrize("spec_name", SPEC_FILES)
@pytest.mark.parametrize("backend", [export.LOFT_BACKEND, export.SKINNED_BACKEND])
def test_appearance_leaves_scapula_joints_and_physics_unchanged(
    spec_name: str, backend: str
) -> None:
    """Loft and skinned_cc0 preserve scapula joint placement, axis, range and mass."""
    plain, candidate = (
        _compiled_model(spec_name, None),
        _compiled_model(spec_name, backend),
    )
    settings = replace(_load_settings(), expected_nq=int(plain.nq))
    base_snap, cand_snap = _physics_snapshot(plain), _physics_snapshot(candidate)
    sgf.verify_analytic_only_mass_guardrail(base_snap, cand_snap, settings)
    assert np.array_equal(plain.jnt_limited, candidate.jnt_limited)

    for _, _, _, jnames in SCAPULA_SIDES:
        for jname in jnames:
            jp = mujoco.mj_name2id(plain, mujoco.mjtObj.mjOBJ_JOINT, jname)
            jc = mujoco.mj_name2id(candidate, mujoco.mjtObj.mjOBJ_JOINT, jname)
            assert jp == jc >= 0 and plain.jnt_type[jp] == candidate.jnt_type[jc]
            for attr in ("jnt_pos", "jnt_axis", "jnt_range"):
                assert np.allclose(
                    getattr(plain, attr)[jp],
                    getattr(candidate, attr)[jc],
                    atol=settings.physics_atol,
                )

    tampered = copy.deepcopy(cand_snap)
    first_scap = mujoco.mj_name2id(plain, mujoco.mjtObj.mjOBJ_JOINT, "LScapInputX")
    tampered["jnt_pos"][first_scap, 0] += 1e-3
    with pytest.raises(ValueError, match="jnt_pos"):
        sgf.verify_analytic_only_mass_guardrail(base_snap, tampered, settings)


@pytest.mark.parametrize("spec_name", SPEC_FILES)
def test_moving_real_scapula_joints_moves_shoulder_mesh_without_gap(
    spec_name: str,
) -> None:
    """Sweeping each real scapula joint moves the shoulder shirt mesh with zero seam gap."""
    settings = _load_settings()
    model = _compiled_model(spec_name, export.SKINNED_BACKEND)
    shirt_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SKIN, "body_skin_shirt")
    skin_sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SKIN, "body_skin_skin")
    assert shirt_sid >= 0 and skin_sid >= 0

    data0 = mujoco.MjData(model)
    mujoco.mj_forward(model, data0)
    v0_shirt = _skin_world_vertices(model, data0, shirt_sid)
    v0_skin = _skin_world_vertices(model, data0, skin_sid)

    f0, nf = int(model.skin_faceadr[shirt_sid]), int(model.skin_facenum[shirt_sid])
    faces = np.asarray(model.skin_face[f0 : f0 + nf], dtype=np.int64).reshape(-1, 3)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert int(np.count_nonzero(counts > 2)) == 0

    be_verts = np.unique(
        np.asarray(list(mesh.boundary_edges(faces)), dtype=np.int64).ravel()
    )
    rest_dist = cKDTree(v0_skin).query(v0_shirt[be_verts])[0]
    seam_verts = be_verts[rest_dist < SEAM_REST_PROXIMITY_M]
    seam_bind_dist = rest_dist[rest_dist < SEAM_REST_PROXIMITY_M]
    assert len(seam_verts) > 0

    for side, hub_body, arm_body, jnames in SCAPULA_SIDES:
        w_hub = _bone_weights(model, shirt_sid, hub_body)
        w_arm = _bone_weights(model, shirt_sid, arm_body)
        girdle_ids = np.where(
            (w_hub > GIRDLE_CLAVICLE_MIN_WEIGHT)
            & ((w_hub + w_arm) >= GIRDLE_COMBINED_MIN_WEIGHT)
        )[0]
        assert len(girdle_ids) > 0, f"no shoulder-girdle shirt vertices on side {side}"
        arm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, arm_body)

        for jname in jnames:
            lo, hi = wrist_scapula_range_rad(jname)
            qadr = int(
                model.jnt_qposadr[
                    mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
                ]
            )
            measurable = 0
            for alpha in settings.sweep_alphas:
                data = mujoco.MjData(model)
                data.qpos[qadr] = lo + alpha * (hi - lo)
                mujoco.mj_forward(model, data)
                v1_shirt = _skin_world_vertices(model, data, shirt_sid)
                v1_skin = _skin_world_vertices(model, data, skin_sid)
                disp_vec = np.asarray(
                    data.xpos[arm_id] - data0.xpos[arm_id], dtype=np.float64
                )
                disp = float(np.linalg.norm(disp_vec))
                if disp > settings.min_scapula_disp_m:
                    measurable += 1
                    shift = v1_shirt[girdle_ids].mean(axis=0) - v0_shirt[
                        girdle_ids
                    ].mean(axis=0)
                    assert (
                        float(shift @ disp_vec) / (disp**2)
                        >= settings.min_scapula_follow_ratio
                    )
                seam_dist = cKDTree(v1_skin).query(v1_shirt[seam_verts])[0]
                assert (
                    float(np.maximum(seam_dist - seam_bind_dist, 0.0).max())
                    <= settings.max_seam_gap_m
                )
            assert measurable > 0, f"{jname} sweep had no measurable scapula motion"
