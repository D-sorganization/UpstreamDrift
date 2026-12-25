"""Real-MuJoCo scapula placement/range invariance and shoulder-mesh follow (#15279).

Refs #15150. Verifies on the compiled full-body golfer models that:
1. Adding the loft or skinned_cc0 appearance layer leaves every scapula joint
   (LScapInputX/Y, RScapInputX/Y) and all analytic mass/inertia/joint arrays
   unchanged, certified through ``verify_analytic_only_mass_guardrail``.
2. Sweeping each real scapula joint across its evidence-based ROM
   (``wrist_scapula_range_rad``) moves the skinned shoulder-girdle shirt mesh
   with the clavicle/upper-arm body without opening a gap at the sleeve/skin
   seam or introducing non-manifold edges.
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
from src.shared.python.model_appearance import body_skin_export as export
from src.shared.python.model_appearance import body_skin_mesh as mesh
from src.shared.python.model_appearance import document_from_dict
from src.shared.python.model_appearance import scapula_girdle_follow as sgf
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
SCAPULA_SIDES = (
    (
        "L",
        "solid_reference:GolfSwing3D_Kinetic/HubtoLS",
        "solid_reference:GolfSwing3D_Kinetic/LUpperArm",
        ("LScapInputX", "LScapInputY"),
    ),
    (
        "R",
        "solid_reference:GolfSwing3D_Kinetic/HubtoRS",
        "solid_reference:GolfSwing3D_Kinetic/RUpperArm",
        ("RScapInputX", "RScapInputY"),
    ),
)
#: Setting: minimum clavicle + upper-arm weight for a shirt vertex in the girdle band.
GIRDLE_CLAVICLE_MIN_WEIGHT = 0.05
GIRDLE_COMBINED_MIN_WEIGHT = 0.50
#: Setting: rest-pose distance below which a shirt boundary vertex meets the skin mesh.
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
    v0 = int(model.skin_vertadr[skin_id])
    nv = int(model.skin_vertnum[skin_id])
    verts = np.asarray(model.skin_vert[v0 : v0 + nv], dtype=np.float64)
    b0 = int(model.skin_boneadr[skin_id])
    nb = int(model.skin_bonenum[skin_id])
    world = np.zeros((nv, 3), dtype=np.float64)
    rot_buf = np.zeros(9, dtype=np.float64)
    for k in range(nb):
        bid = int(model.skin_bonebodyid[b0 + k])
        bind_pos = np.asarray(model.skin_bonebindpos[b0 + k], dtype=np.float64)
        bind_quat = np.asarray(model.skin_bonebindquat[b0 + k], dtype=np.float64)
        mujoco.mju_quat2Mat(rot_buf, bind_quat)
        r_bind = rot_buf.reshape(3, 3)
        r_cur = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
        p_cur = np.asarray(data.xpos[bid], dtype=np.float64)
        bv0 = int(model.skin_bonevertadr[b0 + k])
        bnv = int(model.skin_bonevertnum[b0 + k])
        vids = model.skin_bonevertid[bv0 : bv0 + bnv]
        weights = np.asarray(
            model.skin_bonevertweight[bv0 : bv0 + bnv], dtype=np.float64
        )
        local = (verts[vids] - bind_pos) @ r_bind
        world[vids] += weights[:, None] * (local @ r_cur.T + p_cur)
    return world


def _bone_weight_vector(
    model: Any, skin_id: int, body_name: str
) -> NDArray[np.float64]:
    nv = int(model.skin_vertnum[skin_id])
    weights = np.zeros(nv, dtype=np.float64)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    assert bid >= 0, f"missing body {body_name}"
    b0 = int(model.skin_boneadr[skin_id])
    for k in range(int(model.skin_bonenum[skin_id])):
        if int(model.skin_bonebodyid[b0 + k]) == bid:
            bv0 = int(model.skin_bonevertadr[b0 + k])
            bnv = int(model.skin_bonevertnum[b0 + k])
            vids = model.skin_bonevertid[bv0 : bv0 + bnv]
            weights[vids] = model.skin_bonevertweight[bv0 : bv0 + bnv]
    return weights


@pytest.mark.parametrize("spec_name", SPEC_FILES)
@pytest.mark.parametrize("backend", [export.LOFT_BACKEND, export.SKINNED_BACKEND])
def test_appearance_leaves_scapula_joints_and_physics_unchanged(
    spec_name: str, backend: str
) -> None:
    """Loft and skinned_cc0 preserve scapula joint placement, axis, range and mass."""
    plain = _compiled_model(spec_name, None)
    candidate = _compiled_model(spec_name, backend)
    settings = replace(_load_settings(), expected_nq=int(plain.nq))

    base_snap = _physics_snapshot(plain)
    cand_snap = _physics_snapshot(candidate)
    sgf.verify_analytic_only_mass_guardrail(base_snap, cand_snap, settings)

    assert np.array_equal(plain.jnt_limited, candidate.jnt_limited)
    for _, _, _, jnames in SCAPULA_SIDES:
        for jname in jnames:
            jp = mujoco.mj_name2id(plain, mujoco.mjtObj.mjOBJ_JOINT, jname)
            jc = mujoco.mj_name2id(candidate, mujoco.mjtObj.mjOBJ_JOINT, jname)
            assert jp == jc >= 0
            assert plain.jnt_type[jp] == candidate.jnt_type[jc]
            assert np.allclose(
                plain.jnt_pos[jp], candidate.jnt_pos[jc], atol=settings.physics_atol
            )
            assert np.allclose(
                plain.jnt_axis[jp], candidate.jnt_axis[jc], atol=settings.physics_atol
            )
            assert np.allclose(
                plain.jnt_range[jp], candidate.jnt_range[jc], atol=settings.physics_atol
            )

    # Negative control: shifting one scapula joint position must trip the guardrail.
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

    f0 = int(model.skin_faceadr[shirt_sid])
    nf = int(model.skin_facenum[shirt_sid])
    faces_shirt = np.asarray(model.skin_face[f0 : f0 + nf], dtype=np.int64).reshape(
        -1, 3
    )
    edges = np.vstack(
        [faces_shirt[:, [0, 1]], faces_shirt[:, [1, 2]], faces_shirt[:, [2, 0]]]
    )
    _, edge_counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    assert int(np.count_nonzero(edge_counts > 2)) == 0

    be_verts = np.unique(
        np.asarray(list(mesh.boundary_edges(faces_shirt)), dtype=np.int64).ravel()
    )
    rest_seam_dist = cKDTree(v0_skin).query(v0_shirt[be_verts])[0]
    seam_mask = rest_seam_dist < SEAM_REST_PROXIMITY_M
    seam_verts = be_verts[seam_mask]
    seam_bind_dist = rest_seam_dist[seam_mask]
    assert len(seam_verts) > 0

    for side, hub_body, arm_body, jnames in SCAPULA_SIDES:
        w_hub = _bone_weight_vector(model, shirt_sid, hub_body)
        w_arm = _bone_weight_vector(model, shirt_sid, arm_body)
        girdle_ids = np.where(
            (w_hub > GIRDLE_CLAVICLE_MIN_WEIGHT)
            & ((w_hub + w_arm) >= GIRDLE_COMBINED_MIN_WEIGHT)
        )[0]
        assert len(girdle_ids) > 0, f"no shoulder-girdle shirt vertices on side {side}"
        arm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, arm_body)

        for jname in jnames:
            lo, hi = wrist_scapula_range_rad(jname)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            qadr = int(model.jnt_qposadr[jid])
            measurable_poses = 0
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
                    measurable_poses += 1
                    shift = v1_shirt[girdle_ids].mean(axis=0) - v0_shirt[
                        girdle_ids
                    ].mean(axis=0)
                    follow = float(shift @ disp_vec) / (disp**2)
                    assert follow >= settings.min_scapula_follow_ratio, (
                        f"{spec_name} {jname} alpha={alpha}: follow {follow:.3f} < "
                        f"{settings.min_scapula_follow_ratio}"
                    )
                seam_dist = cKDTree(v1_skin).query(v1_shirt[seam_verts])[0]
                seam_gap = float(np.maximum(seam_dist - seam_bind_dist, 0.0).max())
                assert seam_gap <= settings.max_seam_gap_m, (
                    f"{spec_name} {jname} alpha={alpha}: seam gap {seam_gap:.4g} m > "
                    f"{settings.max_seam_gap_m}"
                )
            assert measurable_poses > 0, (
                f"{jname} sweep had no measurable scapula motion"
            )
