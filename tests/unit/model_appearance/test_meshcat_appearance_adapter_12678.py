"""Failing-first TDD & DbC tests for Slice R9a MeshCat adapter (Refs #12678, #12688)."""

from __future__ import annotations

import ast
import copy
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.model_appearance.meshcat_appearance_adapter import (
    MeshCatAppearanceContractError,
    audit_viewer_no_local_constants,
    build_meshcat_scene_descriptor,
    srgb_to_linear_rgb,
    srgb_to_meshcat_hex,
    verify_drake_pinocchio_parity,
)

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
ADAPTER_PATH = (
    REPO_ROOT / "src" / "shared" / "python" / "model_appearance" / "meshcat_appearance_adapter.py"
)


def _shared_spec() -> dict:
    return {
        "schema_version": "model-appearance/1",
        "capture_id": "capture-A",
        "axes": "z_up_rh",
        "units": "SI_meters",
        "appearance_only": True,
        "nq": 52,
        "inertial_sha256": "a" * 64,
        "colors_srgb": {
            "skin": np.array([0.80, 0.62, 0.50], dtype=np.float64),
            "shirt": np.array([0.10, 0.16, 0.34], dtype=np.float64),  # torso navy
            "trousers": np.array([0.76, 0.72, 0.62], dtype=np.float64),  # khaki pants
            "shoes": np.array([0.15, 0.15, 0.16], dtype=np.float64),
            "hair": np.array([0.22, 0.15, 0.10], dtype=np.float64),
            "headwear": np.array([0.92, 0.92, 0.90], dtype=np.float64),
        },
        "segments_m": {
            "torso": {"semi_axes_m": np.array([0.115, 0.1725, 0.245], dtype=np.float64)},
            "pelvis": {"semi_axes_m": np.array([0.110, 0.155, 0.115], dtype=np.float64)},
            "thigh_left": {"semi_axes_m": np.array([0.072, 0.075, 0.210], dtype=np.float64)},
            "thigh_right": {"semi_axes_m": np.array([0.072, 0.075, 0.210], dtype=np.float64)},
            "head": {"semi_axes_m": np.array([0.098, 0.079, 0.118], dtype=np.float64)},
        },
        "cc0_slots": {
            "head": {
                "mesh_relpath": "assets/head_cc0/head_base.obj",
                "license_spdx": "CC0-1.0",
                "origin_m": np.array([0.0, 0.0, 0.0], dtype=np.float64),
                "sha256": "b" * 64,
            },
            "hair": {
                "mesh_relpath": "assets/head_cc0/hair_short.obj",
                "license_spdx": "CC0-1.0",
                "origin_m": np.array([0.0, 0.0, 0.0004], dtype=np.float64),
                "sha256": "c" * 64,
            },
        },
    }


def test_torso_ml_gt_ap_pelvis_pants_and_drake_pinocchio_parity() -> None:
    spec = _shared_spec()
    drake = build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")
    pin = build_meshcat_scene_descriptor(spec, viewer="pinocchio_meshcat")
    verify_drake_pinocchio_parity(drake, pin, atol=1e-12)

    torso = drake.segments["torso"]
    assert torso.semi_axes_m.dtype == np.float64
    assert torso.semi_axes_m[1] / torso.semi_axes_m[0] == pytest.approx(1.5, abs=1e-12)
    assert np.linalg.norm(torso.rot_matrix.T @ torso.rot_matrix - np.eye(3), ord=np.inf) <= 1e-12
    assert abs(float(np.linalg.det(torso.rot_matrix)) - 1.0) <= 1e-12

    # Pelvis uses trousers khaki (0xC2B89E), NOT torso shirt navy (0x1A2957)
    assert srgb_to_meshcat_hex(spec["colors_srgb"]["trousers"]) == 0xC2B89E
    assert srgb_to_meshcat_hex(spec["colors_srgb"]["shirt"]) == 0x1A2957
    assert drake.segments["pelvis"].color_hex == 0xC2B89E
    assert drake.segments["pelvis"].material_token == "trousers"
    assert drake.segments["torso"].color_hex == 0x1A2957

    expected_lin_r = ((0.76 + 0.055) / 1.055) ** 2.4
    assert drake.segments["pelvis"].linear_rgb[0] == pytest.approx(expected_lin_r, abs=1e-9)

    assert drake.cc0_slots["head"].mesh_relpath == "assets/head_cc0/head_base.obj"
    assert drake.cc0_slots["hair"].color_hex == srgb_to_meshcat_hex(spec["colors_srgb"]["hair"])
    assert drake.inertial_sha256 == "a" * 64


@pytest.mark.parametrize(
    ("mutator", "exc_type"),
    [
        (lambda s: s.update({"capture_id": "real_person_name"}), MeshCatAppearanceContractError),
        (lambda s: s["colors_srgb"].update({"trousers": [True, 0.5, 0.5]}), TypeError),
        (
            lambda s: s["colors_srgb"].update({"trousers": np.array([np.nan, 0.5, 0.5])}),
            MeshCatAppearanceContractError,
        ),
        (
            lambda s: s["segments_m"]["torso"].update(
                {"semi_axes_m": np.array([0.17, 0.12, 0.24])}
            ),
            MeshCatAppearanceContractError,
        ),
        (
            lambda s: s["segments_m"]["torso"].update(
                {"semi_axes_m": np.array([0.14, 0.14, 0.24])}
            ),
            MeshCatAppearanceContractError,
        ),
        (lambda s: s["cc0_slots"]["head"].update({"mesh_relpath": "../secret.obj"}),
         MeshCatAppearanceContractError),
        (lambda s: s["cc0_slots"]["hair"].update({"license_spdx": "GPL-3.0"}),
         MeshCatAppearanceContractError),
        (
            lambda s: s["cc0_slots"]["head"].update({"origin_m": np.array([0.0, 0.0, 0.02])}),
            MeshCatAppearanceContractError,
        ),
    ],
)
def test_dbc_pre_coercion_and_geometry_guards_fail_closed(
    mutator, exc_type: type[Exception]
) -> None:
    spec = copy.deepcopy(_shared_spec())
    mutator(spec)
    with pytest.raises(exc_type):
        build_meshcat_scene_descriptor(spec, viewer="drake_meshcat")


def test_static_viewer_guard_and_src_hygiene() -> None:
    clean_viewer = "desc = build_meshcat_scene_descriptor(spec, viewer='drake_meshcat')\n"
    audit_viewer_no_local_constants(clean_viewer)
    with pytest.raises(MeshCatAppearanceContractError):
        audit_viewer_no_local_constants("PELVIS_COLOR = 0x1A2957\n")
    with pytest.raises(MeshCatAppearanceContractError):
        audit_viewer_no_local_constants("TORSO_RADII = (0.14, 0.14, 0.25)\n")

    tree = ast.parse(ADAPTER_PATH.read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []
    prints = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"
    ]
    assert prints == []
