"""Failing-first offline TDD & DbC suite for UpstreamDrift#16719 staging orchestrator.

Refs #16719
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.model_appearance.face_match_staging_orchestrator import (
    CanonicalBasisFitInput,
    FaceStagingContractError,
    PhotoQcVerdict,
    PhysicsInvarianceSnapshot,
    StagedTextureRef,
    load_staging_orchestrator_settings,
    run_staged_face_match,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
MOD_PATH = (
    REPO_ROOT / "src/shared/python/model_appearance/face_match_staging_orchestrator.py"
)
CFG_PATH = REPO_ROOT / "src/config/face_match_staging_orchestrator_16719.json"
_DRIVER_HEAD = re.compile(r"(^|/)driver-head-460cc\.[^/]+$")


def _fixture_inputs(
    tmp_path: Path,
) -> tuple[
    PhotoQcVerdict, CanonicalBasisFitInput, PhysicsInvarianceSnapshot, StagedTextureRef
]:
    v_base = np.array(
        [[0.0, 0.0, 0.0], [0.10, 0.02, 0.12], [0.10, -0.02, 0.12], [0.11, 0.0, 0.09]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=np.int64)
    uvs = np.array(
        [[0.5, 0.05], [0.35, 0.65], [0.65, 0.65], [0.5, 0.45]], dtype=np.float64
    )
    weights = np.array(
        [[0.5, 0.5], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float64
    )
    # idx 0 is the locked neck ring (mask authority exactly zero)
    falloff_mask = np.array([0.0, 1.0, 1.0, 0.8], dtype=np.float64)
    basis = np.zeros((12, 2), dtype=np.float64)
    basis[3, 0] = 0.010  # vertex 1 +X
    basis[6, 0] = 0.010  # vertex 2 +X
    basis[9, 1] = 0.008  # vertex 3 +X
    target_delta = np.array(
        [[0.0, 0.0, 0.0], [0.005, 0.0, 0.0], [0.005, 0.0, 0.0], [0.004, 0.0, 0.0]],
        dtype=np.float64,
    )
    fit_in = CanonicalBasisFitInput(
        axes="z_up_rh",
        units="SI_meters",
        v_base_m=v_base,
        faces=faces,
        uvs=uvs,
        skin_weights=weights,
        falloff_mask=falloff_mask,
        shape_basis_m=basis,
        observed_vertex_targets_m=v_base + target_delta,
    )
    phys = PhysicsInvarianceSnapshot(
        nq=52,
        body_mass_kg=np.array([11.2, 24.8, 6.4], dtype=np.float64),
        body_inertia_kgm2=np.array(
            [[0.12, 0.10, 0.08], [0.35, 0.30, 0.22], [0.03, 0.03, 0.02]],
            dtype=np.float64,
        ),
        jnt_range_rad=np.array([[-0.5, 0.5], [-0.4, 0.4]], dtype=np.float64),
        visual_geom_contype=np.array([0, 0], dtype=np.int64),
        visual_geom_conaffinity=np.array([0, 0], dtype=np.int64),
    )
    tex_file = tmp_path / "albedo_lin.bin"
    payload = b"clean-room-cc0-linear-albedo"
    tex_file.write_bytes(payload)
    tex_ref = StagedTextureRef(
        rel_posix_path="albedo_lin.bin",
        sha256=hashlib.sha256(payload).hexdigest(),
        byte_size=len(payload),
        color_space="linear",
        normal_source="canonical_cc0",
        license_spdx="CC0-1.0",
    )
    qc = PhotoQcVerdict(
        passed=True, sface_cosine=0.52, landmark_rms_norm=0.018, reason=None
    )
    return qc, fit_in, phys, tex_ref


def test_staged_orchestrator_fits_masked_deltas_and_seals_manifest(
    tmp_path: Path,
) -> None:
    """AC-02, AC-03, AC-04: masked fit keeps the neck ring, nq==52 parity, manifest."""
    settings = load_staging_orchestrator_settings(CFG_PATH)
    qc, fit_in, phys, tex_ref = _fixture_inputs(tmp_path)

    res = run_staged_face_match(
        golfer_slug="golfer_alpha",
        staging_dir=tmp_path,
        photo_qc=qc,
        fit_input=fit_in,
        baseline_physics=phys,
        candidate_physics=phys,
        texture_ref=tex_ref,
        settings=settings,
    )
    assert res.used_fallback is False
    assert res.publication_tier == "staging_only"
    assert np.allclose(res.v_fit_m[0], fit_in.v_base_m[0], atol=0.0)
    assert np.isclose(res.v_fit_m[1, 0], 0.105, atol=1e-4)
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "necromatcher-face-staging/1"
    assert manifest["appearance_only"] is True and manifest["nq"] == 52


def test_failed_photo_qc_triggers_exact_zero_delta_neutral_fallback(
    tmp_path: Path,
) -> None:
    """AC-02: a failed photo_qc emits the deterministic zero-delta canonical CC0 mesh."""
    settings = load_staging_orchestrator_settings(CFG_PATH)
    _, fit_in, phys, tex_ref = _fixture_inputs(tmp_path)
    bad_qc = PhotoQcVerdict(
        passed=False, sface_cosine=0.21, landmark_rms_norm=0.09, reason="low_sface"
    )

    res = run_staged_face_match(
        golfer_slug="golfer_alpha",
        staging_dir=tmp_path,
        photo_qc=bad_qc,
        fit_input=fit_in,
        baseline_physics=phys,
        candidate_physics=phys,
        texture_ref=tex_ref,
        settings=settings,
    )
    assert res.used_fallback is True and res.fallback_reason == "low_sface"
    assert np.array_equal(res.v_fit_m, fit_in.v_base_m)
    assert np.array_equal(res.morph_weights, np.zeros(2, dtype=np.float64))


def test_rejects_bool_nan_luminance_normals_physics_drift_and_repo_writes(
    tmp_path: Path,
) -> None:
    """AC-01, AC-03, AC-04: bool/NaN, luminance normals, nq!=52, repo path fail closed."""
    settings = load_staging_orchestrator_settings(CFG_PATH)
    qc, fit_in, phys, tex_ref = _fixture_inputs(tmp_path)

    with pytest.raises(TypeError, match="bool"):
        bad_bool = CanonicalBasisFitInput(
            **{**fit_in.__dict__, "v_base_m": fit_in.v_base_m.astype(bool)}
        )
        run_staged_face_match(
            "golfer_alpha", tmp_path, qc, bad_bool, phys, phys, tex_ref, settings
        )

    nan_v = fit_in.v_base_m.copy()
    nan_v[1, 0] = np.nan
    with pytest.raises(FaceStagingContractError, match="finite"):
        bad_nan = CanonicalBasisFitInput(**{**fit_in.__dict__, "v_base_m": nan_v})
        run_staged_face_match(
            "golfer_alpha", tmp_path, qc, bad_nan, phys, phys, tex_ref, settings
        )

    lum_tex = StagedTextureRef(
        **{**tex_ref.__dict__, "normal_source": "luminance_derived"}
    )
    with pytest.raises(FaceStagingContractError, match="normal_source"):
        run_staged_face_match(
            "golfer_alpha", tmp_path, qc, fit_in, phys, phys, lum_tex, settings
        )

    drifted_phys = PhysicsInvarianceSnapshot(**{**phys.__dict__, "nq": 53})
    with pytest.raises(FaceStagingContractError, match="nq|52"):
        run_staged_face_match(
            "golfer_alpha", tmp_path, qc, fit_in, phys, drifted_phys, tex_ref, settings
        )

    with pytest.raises(FaceStagingContractError, match="staging"):
        run_staged_face_match(
            "golfer_alpha",
            REPO_ROOT / "assets/staged",
            qc,
            fit_in,
            phys,
            phys,
            tex_ref,
            settings,
        )


def test_ast_hygiene_zero_gpl_imports_and_standing_holds() -> None:
    """AC-05, AC-06: no bare assert/print/GPL imports in src; zero diff on holds."""
    tree = ast.parse(MOD_PATH.read_text(encoding="utf-8"))
    forbidden = {
        "bpy",
        "bmesh",
        "mathutils",
        "mpfb",
        "makehuman",
        "PyQt6",
        "mica",
        "deca",
        "bfm",
        "arcface",
    }
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), "Bare assert forbidden under python -O"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print", "print() forbidden in src/"
        if isinstance(node, ast.Import):
            assert all(
                alias.name.split(".")[0] not in forbidden for alias in node.names
            )
        if isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden

    listing = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=True,
    )
    tracked = [item for item in listing.stdout.decode("utf-8").split("\0") if item]
    holds = sorted(
        item
        for item in tracked
        if _DRIVER_HEAD.search(item)
        or "capsuled-hand" in item
        or "capsuled_hand" in item
    )
    if holds:
        proc = subprocess.run(
            ["git", "status", "--porcelain", "--", *holds],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.stdout.strip() == ""
