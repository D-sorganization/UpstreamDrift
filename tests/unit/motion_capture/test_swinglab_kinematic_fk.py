"""Unit and MuJoCo-parity tests for SwingLab WP1 kinematic manifest & JS FK (#17966)."""

from __future__ import annotations

import copy
import importlib
import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.engines.physics_engines.mujoco.python import full_body_mjcf as mjcf
from src.shared.python.motion_matching import full_body_v2_geometry as fb_v2
from src.shared.python.motion_matching.execution import golfer_reference_specs as grs

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]

_ROOT = Path(__file__).resolve().parents[3]
_MANIFEST_PY = _ROOT / "src/motion_capture/swinglab/kinematic_manifest.py"
_FK_JS = _ROOT / "src/motion_capture/swinglab/fk.mjs"
_NODE = shutil.which("node")
_PARITY_TOL_M = 1e-4  # 0.1 mm acceptance gate (Issue #17966)
_REQUIRED_COORDS = (
    {f"TranslationInput{a}" for a in "XYZ"}
    | {f"HipInput{a}" for a in "XYZ"}
    | {
        f"{r}_{d}"
        for r in ("lumbar", "thoracic")
        for d in ("flexion", "lateral_bending", "axial_rotation")
    }
    | {f"{s}ScapInput{a}" for s in "LR" for a in "XY"}
    | {f"{s}SInput{a}" for s in "LR" for a in "XYZ"}
    | {f"{s}{j}Input" for s in "LR" for j in "EF"}
    | {f"{s}WInput{a}" for s in "LR" for a in "XY"}
    | {f"hip_{d}_{s}" for s in "rl" for d in ("flexion", "adduction", "rotation")}
    | {f"{j}_angle_{s}" for s in "rl" for j in ("knee", "ankle")}
    | {f"shaft_bend_{a}_{i}" for a in "xz" for i in range(4)}
)
_BACKSWING_JSON = (
    '{"TranslationInputX":0.12,"TranslationInputY":-0.08,"TranslationInputZ":0.92,'
    '"HipInputZ":-0.73,"lumbar_flexion":0.31,"lumbar_axial_rotation":-0.24,'
    '"thoracic_flexion":0.21,"thoracic_axial_rotation":-0.7,"LSInputX":0.96,'
    '"LSInputZ":-0.52,"REInput":-1.48,"RFInput":0.61,"LWInputX":0.49,'
    '"LWInputY":-0.31,"hip_flexion_r":-0.38,"knee_angle_r":0.44,"ankle_angle_r":-0.17,'
    '"shaft_bend_x_0":0.07,"shaft_bend_z_1":-0.095,"shaft_bend_x_2":0.056,'
    '"shaft_bend_z_3":-0.049}'
)


def _load_km() -> Any:
    assert _MANIFEST_PY.is_file(), f"Missing kinematic manifest module: {_MANIFEST_PY}"
    return importlib.import_module("src.motion_capture.swinglab.kinematic_manifest")


def _run_fk_js(js_body: str, payload: dict[str, Any]) -> Any:
    assert _NODE is not None and _FK_JS.is_file()
    uri = json.dumps(_FK_JS.resolve().as_uri())
    src = f"import * as fk from {uri};\nconst payload = {json.dumps(payload)};\n"
    src += f"process.stdout.write(JSON.stringify((() => {{\n{js_body}\n}})()));\n"
    kw: dict[str, Any] = {"capture_output": True, "text": True, "encoding": "utf-8"}
    proc = subprocess.run([_NODE, "--input-type=module", "-e", src], timeout=20, **kw)
    assert proc.returncode == 0, f"Node FK runner failed: {proc.stderr.strip()}"
    return json.loads(proc.stdout)


def test_default_manifest_covers_full_body_skinned_flex_v2_and_hash_contract() -> None:
    """Hashed, versioned manifest from full_body_skinned_flex_v2 covers all chains."""
    km = _load_km()
    m = km.build_default_kinematic_manifest("driver")
    assert m["schema_version"] == "swinglab-kinematic-manifest-v1"
    assert m["model_version"] == "full_body_skinned_flex_v2" and m["club"] == "driver"
    assert len(m["manifest_hash"]) == 64
    h2 = km.build_default_kinematic_manifest("driver")["manifest_hash"]
    assert m["manifest_hash"] == h2
    km.verify_kinematic_manifest(m)
    assert _REQUIRED_COORDS.issubset(m["coordinate_order"])
    assert m["nq"] == len(m["coordinate_order"]) == len(m["joints"])
    hjc = m["hjc_offsets_m"]
    assert set(hjc) == {"right", "left"} and math.dist(hjc["right"], hjc["left"]) > 0.1
    assert hjc["left"][1] == pytest.approx(-hjc["right"][1], abs=1e-9)
    sites = {s["name"] for s in m["sites"]}
    assert {"Grip", "Clubhead", "native_closure_a", "native_closure_b"} <= sites


def test_js_fk_matches_mujoco_under_0_1mm_across_test_poses() -> None:
    """Browser JS FK matches compiled MuJoCo mj_kinematics to < 0.1 mm on all poses."""
    mj = pytest.importorskip("mujoco")
    km = _load_km()
    v2 = fb_v2.derive_landmark_v2_spec(
        grs.reference_spec("driver"), provenance="full_body_skinned_flex_v2"
    )
    manifest = km.build_kinematic_manifest(v2, club="driver")
    xml, meta = mjcf.export_full_body_mjcf(json.dumps(v2).encode("utf-8"))
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)

    coords: list[str] = manifest["coordinate_order"]
    nq, idx = manifest["nq"], {n: i for i, n in enumerate(coords)}
    assert model.nq == nq
    addr = np.zeros(nq)
    for k, deg in v2.get("address_seed_deg", {}).items():
        if k in idx:
            addr[idx[k]] = math.radians(float(deg))
    addr[idx["TranslationInputZ"]] = 0.92
    back = addr.copy()
    for k, val in json.loads(_BACKSWING_JSON).items():
        back[idx[k]] = float(val)

    rng = np.random.default_rng(17966)
    poses = [np.zeros(nq), addr, back] + [
        np.concatenate([rng.uniform(-0.5, 0.5, 3), rng.uniform(-0.45, 0.45, nq - 3)])
        for _ in range(4)
    ]
    js_out = _run_fk_js(
        """
        const ws = fk.createFkWorkspace(payload.manifest), buf = ws.bodyPos.buffer;
        const results = payload.poses.map((q) => {
          const out = fk.computeForwardKinematics(payload.manifest, q, ws);
          return { reused: out === ws && out.bodyPos.buffer === buf,
            bodyPos: Array.from(out.bodyPos), bodyMat: Array.from(out.bodyMat),
            sitePos: Array.from(out.sitePos), siteMat: Array.from(out.siteMat) };
        });
        const named = Object.fromEntries(payload.manifest.coordinate_order.map((c, i) => [c, payload.poses[2][i]]));
        return { results, namedSitePos: Array.from(fk.computeForwardKinematics(payload.manifest, named, ws).sitePos) };
        """,
        {"manifest": manifest, "poses": [p.tolist() for p in poses]},
    )

    fmap = meta["frame_sites"]
    jnt, bdy, ste = mj.mjtObj.mjOBJ_JOINT, mj.mjtObj.mjOBJ_BODY, mj.mjtObj.mjOBJ_SITE
    q_adrs = [int(model.jnt_qposadr[mj.mj_name2id(model, jnt, c)]) for c in coords]
    b_ids = [mj.mj_name2id(model, bdy, b["name"]) for b in manifest["bodies"]]
    s_ids = [
        mj.mj_name2id(model, ste, fmap.get(s["name"], s["name"]))
        for s in manifest["sites"]
    ]
    max_b = max_s = max_r = 0.0
    for q, res in zip(poses, js_out["results"], strict=True):
        assert res["reused"] is True
        data.qpos[q_adrs] = q
        mj.mj_kinematics(model, data)
        bp = np.asarray(res["bodyPos"], float).reshape(-1, 3)
        bm = np.asarray(res["bodyMat"], float).reshape(-1, 9)
        sp = np.asarray(res["sitePos"], float).reshape(-1, 3)
        sm = np.asarray(res["siteMat"], float).reshape(-1, 9)
        max_b = max(max_b, float(np.max(np.linalg.norm(bp - data.xpos[b_ids], axis=1))))
        max_s = max(
            max_s, float(np.max(np.linalg.norm(sp - data.site_xpos[s_ids], axis=1)))
        )
        r_b = float(np.max(np.abs(bm - data.xmat[b_ids])))
        r_s = float(np.max(np.abs(sm - data.site_xmat[s_ids])))
        max_r = max(max_r, r_b, r_s)

    assert max_b < _PARITY_TOL_M and max_s < _PARITY_TOL_M and max_r < 1e-6
    assert np.allclose(
        js_out["namedSitePos"], js_out["results"][2]["sitePos"], atol=1e-12
    )


def test_manifest_and_js_fk_fail_closed_on_contract_violations() -> None:
    """Both Python manifest builder/verifier and JS FK reject invalid inputs."""
    km = _load_km()
    m = km.build_default_kinematic_manifest("driver")
    with pytest.raises(ValueError):
        km.build_default_kinematic_manifest("unknown_club")
    with pytest.raises(ValueError):
        km.build_kinematic_manifest(grs.reference_spec("driver"))
    tampered = copy.deepcopy(m)
    tampered["bodies"][1]["pos"][0] += 0.01
    with pytest.raises(ValueError, match="hash"):
        km.verify_kinematic_manifest(tampered)

    checks = _run_fk_js(
        """
        const throws = (fn) => { try { fn(); return false; } catch { return true; } };
        const m = payload.manifest, qNaN = new Array(m.nq).fill(0); qNaN[0] = Number.NaN;
        return {
          badSchema: throws(() => fk.validateManifest({ ...m, schema_version: 'wrong-v0' })),
          badHash: throws(() => fk.validateManifest(m, { expectedHash: '0'.repeat(64) })),
          shortQ: throws(() => fk.computeForwardKinematics(m, new Array(m.nq - 1).fill(0))),
          nanQ: throws(() => fk.computeForwardKinematics(m, qNaN)),
          unknownCoord: throws(() => fk.computeForwardKinematics(m, { no_such_joint: 0.1 })),
        };
        """,
        {"manifest": m},
    )
    assert all(checks.values()), f"Expected all JS guards to throw: {checks}"
