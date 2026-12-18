"""Failing-first offline TDD & DbC suite (#16719). Refs #16719."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.shared.python.model_appearance import face_match_staging_orchestrator as m

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
MOD_PATH = Path(m.__file__)
CFG_PATH = REPO_ROOT / "src/config/face_match_staging_orchestrator_16719.json"


def _fixture(
    tmp_path: Path,
) -> tuple[
    m.StagingOrchestratorSettings,
    m.PhotoQcVerdict,
    m.CanonicalBasisFitInput,
    m.PhysicsInvarianceSnapshot,
    m.StagedTextureRef,
]:
    a = np.array
    vb = a([[0, 0, 0], [0.1, 0.02, 0.12], [0.1, -0.02, 0.12], [0.11, 0, 0.09]])
    faces = a([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.int64)
    uvs = a([[0.5, 0.05], [0.35, 0.65], [0.65, 0.65], [0.5, 0.45]])
    w = a([[0.5, 0.5], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    basis = np.zeros((12, 2))
    basis[3, 0], basis[6, 0], basis[9, 1] = 0.010, 0.010, 0.008
    td = a([[0, 0, 0], [0.005, 0, 0], [0.005, 0, 0], [0.004, 0, 0]])
    fit = m.CanonicalBasisFitInput(
        "z_up_rh",
        "SI_meters",
        vb,
        faces,
        uvs,
        w,
        a([0.0, 1.0, 1.0, 0.8]),
        basis,
        vb + td,
    )
    iner = a([[0.12, 0.10, 0.08], [0.35, 0.30, 0.22], [0.03, 0.03, 0.02]])
    z2 = a([0, 0], dtype=np.int64)
    phys = m.PhysicsInvarianceSnapshot(
        52, a([11.2, 24.8, 6.4]), iner, a([[-0.5, 0.5], [-0.4, 0.4]]), z2, z2
    )
    raw = b"clean-room-cc0-linear-albedo"
    (tmp_path / "albedo_lin.bin").write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    tex = m.StagedTextureRef(
        "albedo_lin.bin", sha, len(raw), "linear", "canonical_cc0", "CC0-1.0"
    )
    s = m.load_staging_orchestrator_settings(CFG_PATH)
    return s, m.PhotoQcVerdict(True, 0.52, 0.018, None), fit, phys, tex


def test_staged_fit_and_neutral_fallback(tmp_path: Path) -> None:
    """AC-02, AC-03, AC-04: Masked fit, neutral fallback, nq==52, and manifest."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    res = m.run_staged_face_match("golfer_alpha", tmp_path, qc, fit, phys, phys, tex, s)
    assert not res.used_fallback and res.publication_tier == "staging_only"
    assert np.allclose(res.v_fit_m[0], fit.v_base_m[0], atol=0.0)
    assert np.isclose(res.v_fit_m[1, 0], 0.105, atol=1e-4)
    man = json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))
    assert man["schema_version"] == "necromatcher-face-staging/1"
    assert man["appearance_only"] is True and man["nq"] == 52
    bad_qc = m.PhotoQcVerdict(False, 0.21, 0.09, "low_sface")
    fb = m.run_staged_face_match(
        "golfer_alpha", tmp_path, bad_qc, fit, phys, phys, tex, s
    )
    assert fb.used_fallback is True and fb.fallback_reason == "low_sface"
    assert np.array_equal(fb.v_fit_m, fit.v_base_m)
    assert np.array_equal(fb.morph_weights, np.zeros(2, dtype=np.float64))


def test_rejects_bool_nan_luminance_physics_and_repo(tmp_path: Path) -> None:
    """AC-01, AC-03, AC-04: Bool/NaN, luminance, nq!=52, or repo path fail."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    nan_v = fit.v_base_m.copy()
    nan_v[1, 0] = np.nan
    b_in = replace(fit, v_base_m=fit.v_base_m.astype(bool))
    n_in = replace(fit, v_base_m=nan_v)
    lum = replace(tex, normal_source="luminance_derived")
    c53 = replace(phys, nq=53)
    err = m.FaceStagingContractError
    for exc, pat, out, f_i, cand, t in (
        (TypeError, "bool", tmp_path, b_in, phys, tex),
        (err, "finite", tmp_path, n_in, phys, tex),
        (err, "normal_source", tmp_path, fit, phys, lum),
        (err, "nq|52", tmp_path, fit, c53, tex),
        (err, "staging", REPO_ROOT / "assets/staged", fit, phys, tex),
        (err, "staging", tmp_path / ".." / "staging_out", fit, phys, tex),
    ):
        with pytest.raises(exc, match=pat):
            m.run_staged_face_match("golfer_alpha", out, qc, f_i, phys, cand, t, s)


def test_ast_hygiene_zero_gpl_imports_and_standing_holds() -> None:
    """AC-05, AC-06: No bare assert/print/GPL imports; zero diff on holds."""
    tree = ast.parse(MOD_PATH.read_text(encoding="utf-8"))
    bad = {"bpy", "bmesh", "mathutils", "mpfb", "makehuman"}
    bad |= {"PyQt6", "mica", "deca", "bfm", "arcface"}
    for n in ast.walk(tree):
        assert not isinstance(n, ast.Assert)
        assert not (isinstance(n, ast.Call) and getattr(n.func, "id", "") == "print")
        if isinstance(n, ast.Import):
            assert all(a.name.split(".")[0] not in bad for a in n.names)
        if isinstance(n, ast.ImportFrom) and n.module:
            assert n.module.split(".")[0] not in bad
    pats = ("**/driver-head-460cc.*", "**/*capsuled-hand*", "**/*capsuled_hand*")
    holds = sorted(
        {
            p.relative_to(REPO_ROOT).as_posix()
            for pat in pats
            for p in REPO_ROOT.glob(pat)
            if p.is_file() and ".git" not in p.parts
        }
    )
    if holds:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--", *holds],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert out.strip() == ""


def test_settings_loader_validates_every_field(tmp_path: Path) -> None:
    """Config values are validated and bad ones raise the DbC error, not TypeError."""
    base = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    err = m.FaceStagingContractError
    good = m.load_staging_orchestrator_settings(CFG_PATH)
    assert good.expected_nq == 52 and good.max_vertex_delta_m == 0.025
    assert isinstance(good.allowed_spdx_licenses, tuple)
    bad_cases = (
        ("max_vertex_delta_m", -1.0),
        ("physics_parity_atol", float("inf")),
        ("max_morph_weight", float("inf")),
        ("ridge_lambda", -5.0),
        ("max_vertex_delta_m", "0.025"),
        ("expected_nq", 52.0),
        ("allowed_spdx_licenses", []),
        ("allowed_normal_sources", "canonical_cc0"),
    )
    for key, bad in bad_cases:
        cfg = tmp_path / f"cfg_{key}_{abs(hash(str(bad))) % 1000}.json"
        cfg.write_text(json.dumps({**base, key: bad}), encoding="utf-8")
        with pytest.raises(err, match=key):
            m.load_staging_orchestrator_settings(cfg)
    extra = tmp_path / "cfg_extra.json"
    extra.write_text(json.dumps({**base, "mystery": 1}), encoding="utf-8")
    with pytest.raises(err, match="mystery"):
        m.load_staging_orchestrator_settings(extra)
    missing = tmp_path / "cfg_missing.json"
    dropped = {k: v for k, v in base.items() if k != "ridge_lambda"}
    missing.write_text(json.dumps(dropped), encoding="utf-8")
    with pytest.raises(err, match="ridge_lambda"):
        m.load_staging_orchestrator_settings(missing)


def test_rejects_object_dtype_bool_and_mesh_topology(tmp_path: Path) -> None:
    """AC-01: object arrays of bools and out-of-range or ragged faces are rejected."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    err = m.FaceStagingContractError
    obj_bool = replace(fit, v_base_m=np.array([[True, 0, 0]] * 4, dtype=object))
    with pytest.raises(TypeError, match="bool"):
        m.run_staged_face_match(
            "golfer_alpha", tmp_path, qc, obj_bool, phys, phys, tex, s
        )
    for faces in (
        np.array([[0, 1, 99]], dtype=np.int64),
        np.array([[0, 1, -1]], dtype=np.int64),
        np.array([[0, 1]], dtype=np.int64),
    ):
        with pytest.raises(err, match="faces"):
            m.run_staged_face_match(
                "golfer_alpha",
                tmp_path,
                qc,
                replace(fit, faces=faces),
                phys,
                phys,
                tex,
                s,
            )


def test_photo_qc_gate_fails_closed(tmp_path: Path) -> None:
    """AC-02: non-bool verdicts and non-finite scores never reach the identity fit."""
    s, _, fit, phys, tex = _fixture(tmp_path)
    err = m.FaceStagingContractError
    not_bool: Any = "False"
    truthy_int: Any = 1
    for verdict in (
        m.PhotoQcVerdict(not_bool, 0.52, 0.018),
        m.PhotoQcVerdict(truthy_int, 0.52, 0.018),
    ):
        with pytest.raises(TypeError, match="passed"):
            m.run_staged_face_match(
                "golfer_alpha", tmp_path, verdict, fit, phys, phys, tex, s
            )
    for verdict in (
        m.PhotoQcVerdict(True, float("nan"), 0.018),
        m.PhotoQcVerdict(True, 0.52, float("inf")),
    ):
        with pytest.raises(err, match="finite"):
            m.run_staged_face_match(
                "golfer_alpha", tmp_path, verdict, fit, phys, phys, tex, s
            )


def test_parity_compares_validated_arrays_and_rejects_nul_path(tmp_path: Path) -> None:
    """AC-03/AC-04: list inputs compare cleanly; a NUL path is a contract error."""
    s, qc, fit, phys, tex = _fixture(tmp_path)
    err = m.FaceStagingContractError
    as_list = replace(phys, body_mass_kg=[11.2, 24.8, 6.4])
    res = m.run_staged_face_match(
        "golfer_alpha", tmp_path, qc, fit, as_list, phys, tex, s
    )
    assert res.used_fallback is False
    drift = replace(phys, body_mass_kg=[11.2, 24.8, 6.5])
    with pytest.raises(err, match="body_mass_kg"):
        m.run_staged_face_match("golfer_alpha", tmp_path, qc, fit, drift, phys, tex, s)
    nul = replace(tex, rel_posix_path="albedo\x00lin.bin")
    with pytest.raises(err, match="NUL"):
        m.run_staged_face_match("golfer_alpha", tmp_path, qc, fit, phys, phys, nul, s)
