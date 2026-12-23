from __future__ import annotations

import ast
import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from src.shared.python.model_appearance.simscape_evidence_bundle_verifier import (
    FOOT_SYMMETRY_ATOL_M,
    MODEL_NQ,
    REQUIRED_MATERIALS,
    REQUIRED_SEGMENTS,
    BundleVerificationSettings,
    SimscapeEvidenceBundleError,
    compute_rotated_support_extents_m,
    verify_simscape_evidence_bundle,
)

pytestmark = pytest.mark.unit


def _write_minimal_png(
    path: Path, width: int = 800, height: int = 600, text: bytes = b""
) -> str:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    extra = _chunk(b"tEXt", b"Source\x00" + text) if text else b""
    raw = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + extra + _chunk(b"IEND", b"")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _make_preset(skin_r: float, thorax_ml: float) -> dict[str, object]:
    eye = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    materials = {k: [0.2, 0.3, 0.4, 1.0] for k in REQUIRED_MATERIALS}
    materials["skin"] = [skin_r, 0.38, 0.25, 1.0]
    segments: dict[str, object] = {}
    for seg in REQUIRED_SEGMENTS:
        axes = [0.045, 0.045, 0.140]
        if seg == "thorax":
            axes = [0.115, thorax_ml, 0.240]
        elif seg == "pelvis":
            axes = [0.102, 0.152, 0.110]
        elif seg in {"foot_l", "foot_r"}:
            axes = [0.138, 0.050, 0.034]
        segments[seg] = {"semi_axes_m": axes, "rot_matrix": eye}
    dynamics_bodies = {
        seg: {
            "mass_kg": 2.5,
            "com_m": [0.0, 0.0, 0.05],
            "moi_kgm2": [[0.012, 0.0, 0.0], [0.0, 0.015, 0.0], [0.0, 0.0, 0.008]],
        }
        for seg in REQUIRED_SEGMENTS
    }
    return {
        "schema_version": "simscape-appearance/1",
        "coordinate_frame": "z_up_rh",
        "units": "SI_meters",
        "materials": materials,
        "segments": segments,
        "dynamics": {"nq": 52, "bodies": dynamics_bodies},
    }


def _seed_bundle(tmp_path: Path) -> Path:
    ss_sha = _write_minimal_png(
        tmp_path / "simscape_capture_a.png", 800, 600, b"simscape"
    )
    mj_sha = _write_minimal_png(tmp_path / "mujoco_capture_a.png", 800, 600, b"mujoco")
    (tmp_path / "deferred_catalog.json").write_text(
        json.dumps({"items": [{"id": "R9C-01"}, {"id": "R9C-02"}]}), encoding="utf-8"
    )
    (tmp_path / "r2025b_receipt.json").write_text(
        json.dumps(
            {
                "matlab_release": "R2025b",
                "matlab_version": "25.2.0.2998904",
                "suite_name": "test_gs3dx_appearance",
                "capture_id": "capture-A",
                "tests_total": 6,
                "tests_failed": 0,
                "tests_incomplete": 0,
                "catalog_resolutions": {
                    "R9C-01": "VERIFIED_R2025B",
                    "R9C-02": "VERIFIED_R2025B",
                },
                "simscape_render_png": "simscape_capture_a.png",
                "simscape_render_sha256": ss_sha,
                "mujoco_render_png": "mujoco_capture_a.png",
                "mujoco_render_sha256": mj_sha,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "preset_a.json").write_text(
        json.dumps(_make_preset(0.67, 0.168)), encoding="utf-8"
    )
    (tmp_path / "preset_b.json").write_text(
        json.dumps(_make_preset(0.28, 0.182)), encoding="utf-8"
    )
    return tmp_path


def test_valid_r2025b_bundle_passes_and_computes_extents(tmp_path: Path) -> None:
    bundle = _seed_bundle(tmp_path)
    report = verify_simscape_evidence_bundle(bundle, BundleVerificationSettings())
    assert report.verified_catalog_count == 2
    assert report.viewport_px == (800, 600)
    assert report.max_inertia_delta == pytest.approx(0.0, abs=1e-12)
    ext = compute_rotated_support_extents_m(np.array([0.115, 0.168, 0.240]), np.eye(3))
    np.testing.assert_allclose(ext, np.array([0.115, 0.168, 0.240]), atol=1e-12)


@pytest.mark.parametrize(
    "bad_release,bad_ver",
    [("R2026a", "26.1.0"), ("R2025b", "26.1.0"), ("R2025a", "25.1.0")],
)
def test_rejects_non_r2025b_release_tags(
    tmp_path: Path, bad_release: str, bad_ver: str
) -> None:
    bundle = _seed_bundle(tmp_path)
    rec = json.loads((bundle / "r2025b_receipt.json").read_text(encoding="utf-8"))
    rec["matlab_release"], rec["matlab_version"] = bad_release, bad_ver
    (bundle / "r2025b_receipt.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(SimscapeEvidenceBundleError, match="R2025b"):
        verify_simscape_evidence_bundle(bundle, BundleVerificationSettings())


def test_rejects_missing_token_zero_hardcoded_defaults(tmp_path: Path) -> None:
    bundle = _seed_bundle(tmp_path)
    p_a = json.loads((bundle / "preset_a.json").read_text(encoding="utf-8"))
    del p_a["materials"]["shoes"]
    (bundle / "preset_a.json").write_text(json.dumps(p_a), encoding="utf-8")
    with pytest.raises(SimscapeEvidenceBundleError, match="shoes"):
        verify_simscape_evidence_bundle(bundle, BundleVerificationSettings())


def test_rejects_yaw_swapped_thorax_violating_ml_gt_ap(tmp_path: Path) -> None:
    bundle = _seed_bundle(tmp_path)
    p_a = json.loads((bundle / "preset_a.json").read_text(encoding="utf-8"))
    p_a["segments"]["thorax"]["rot_matrix"] = [
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    (bundle / "preset_a.json").write_text(json.dumps(p_a), encoding="utf-8")
    with pytest.raises(SimscapeEvidenceBundleError, match="ML > AP"):
        verify_simscape_evidence_bundle(bundle, BundleVerificationSettings())


def test_rejects_preset_mass_or_inertia_drift(tmp_path: Path) -> None:
    bundle = _seed_bundle(tmp_path)
    p_b = json.loads((bundle / "preset_b.json").read_text(encoding="utf-8"))
    p_b["dynamics"]["bodies"]["thorax"]["moi_kgm2"][0][0] += 1e-6
    (bundle / "preset_b.json").write_text(json.dumps(p_b), encoding="utf-8")
    with pytest.raises(SimscapeEvidenceBundleError, match="inertia"):
        verify_simscape_evidence_bundle(bundle, BundleVerificationSettings())


def test_module_is_python_o_safe_without_bare_asserts() -> None:
    import src.shared.python.model_appearance.simscape_evidence_bundle_verifier as mod

    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    assert [n for n in ast.walk(tree) if isinstance(n, ast.Assert)] == []


@pytest.mark.parametrize(
    ("field", "bad_value", "exc"),
    [
        ("inertia_atol", float("inf"), SimscapeEvidenceBundleError),
        ("inertia_atol", 0.0, SimscapeEvidenceBundleError),
        ("inertia_atol", float("nan"), SimscapeEvidenceBundleError),
        ("inertia_atol", "1e-12", TypeError),
        ("inertia_atol", True, TypeError),
        ("so3_atol", -1.0e-12, SimscapeEvidenceBundleError),
        ("so3_atol", None, TypeError),
        ("min_preset_visual_diff", -1.0, SimscapeEvidenceBundleError),
        ("min_preset_visual_diff", 0.0, SimscapeEvidenceBundleError),
        ("min_preset_visual_diff", False, TypeError),
        ("min_trunk_ml_ap_ratio", 0.5, SimscapeEvidenceBundleError),
        ("min_trunk_ml_ap_ratio", float("inf"), SimscapeEvidenceBundleError),
        ("min_trunk_ml_ap_ratio", "1.15", TypeError),
        ("min_viewport_width_px", -1, SimscapeEvidenceBundleError),
        ("min_viewport_height_px", 0, SimscapeEvidenceBundleError),
        ("min_viewport_height_px", 480.0, TypeError),
        ("min_viewport_width_px", False, TypeError),
    ],
)
def test_settings_reject_unsafe_thresholds(
    field: str, bad_value: object, exc: type[Exception]
) -> None:
    with pytest.raises(exc):
        BundleVerificationSettings(**cast(dict[str, Any], {field: bad_value}))


def test_verifier_rejects_non_settings_object(tmp_path: Path) -> None:
    bundle = _seed_bundle(tmp_path)
    with pytest.raises(TypeError, match="BundleVerificationSettings"):
        verify_simscape_evidence_bundle(bundle, cast(Any, "x"))


def test_rejects_nul_byte_in_render_path(tmp_path: Path) -> None:
    bundle = _seed_bundle(tmp_path)
    rec = json.loads((bundle / "r2025b_receipt.json").read_text(encoding="utf-8"))
    rec["simscape_render_png"] = "a\x00.png"
    (bundle / "r2025b_receipt.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(SimscapeEvidenceBundleError, match="Bad path"):
        verify_simscape_evidence_bundle(bundle, BundleVerificationSettings())


@pytest.mark.parametrize("mutation", ["foreign", "missing"])
def test_rejects_unpinned_schema_version(tmp_path: Path, mutation: str) -> None:
    bundle = _seed_bundle(tmp_path)
    preset = json.loads((bundle / "preset_a.json").read_text(encoding="utf-8"))
    if mutation == "missing":
        del preset["schema_version"]
    else:
        preset["schema_version"] = "bogus/9"
    (bundle / "preset_a.json").write_text(json.dumps(preset), encoding="utf-8")
    with pytest.raises(SimscapeEvidenceBundleError, match="schema_version"):
        verify_simscape_evidence_bundle(bundle, BundleVerificationSettings())


def test_rejects_duplicate_catalog_ids(tmp_path: Path) -> None:
    bundle = _seed_bundle(tmp_path)
    (bundle / "deferred_catalog.json").write_text(
        json.dumps({"items": [{"id": "R9C-01"}, {"id": "R9C-01"}]}), encoding="utf-8"
    )
    with pytest.raises(SimscapeEvidenceBundleError, match="[Dd]uplicate"):
        verify_simscape_evidence_bundle(bundle, BundleVerificationSettings())


def test_rejects_nq_not_equal_to_model_constant(tmp_path: Path) -> None:
    bundle = _seed_bundle(tmp_path)
    preset = json.loads((bundle / "preset_a.json").read_text(encoding="utf-8"))
    preset["dynamics"]["nq"] = MODEL_NQ + 1
    (bundle / "preset_a.json").write_text(json.dumps(preset), encoding="utf-8")
    with pytest.raises(SimscapeEvidenceBundleError, match="nq"):
        verify_simscape_evidence_bundle(bundle, BundleVerificationSettings())


def test_rejects_foot_asymmetry_beyond_named_constant(tmp_path: Path) -> None:
    bundle = _seed_bundle(tmp_path)
    preset = json.loads((bundle / "preset_a.json").read_text(encoding="utf-8"))
    preset["segments"]["foot_r"]["semi_axes_m"] = [0.138, 0.050 + 1.0e-8, 0.034]
    (bundle / "preset_a.json").write_text(json.dumps(preset), encoding="utf-8")
    with pytest.raises(SimscapeEvidenceBundleError, match="Foot asym"):
        verify_simscape_evidence_bundle(bundle, BundleVerificationSettings())
    assert FOOT_SYMMETRY_ATOL_M <= 1.0e-8


@pytest.mark.parametrize(
    ("field", "widened"),
    [
        ("so3_atol", 10.0),
        ("so3_atol", 1.0e-11),
        ("inertia_atol", 100.0),
        ("inertia_atol", 1.0e-11),
        ("min_trunk_ml_ap_ratio", 1.10),
        ("min_preset_visual_diff", 1.0e-4),
        ("min_viewport_width_px", 639),
        ("min_viewport_height_px", 479),
    ],
)
def test_settings_reject_thresholds_wider_than_canonical(
    field: str, widened: float
) -> None:
    with pytest.raises(SimscapeEvidenceBundleError, match=field):
        BundleVerificationSettings(**cast(dict[str, Any], {field: widened}))


@pytest.mark.parametrize(
    ("field", "tightened"),
    [
        ("so3_atol", 1.0e-13),
        ("inertia_atol", 1.0e-13),
        ("min_trunk_ml_ap_ratio", 1.20),
        ("min_preset_visual_diff", 1.0e-2),
        ("min_viewport_width_px", 1280),
        ("min_viewport_height_px", 720),
    ],
)
def test_settings_accept_tighter_thresholds(field: str, tightened: float) -> None:
    settings = BundleVerificationSettings(**cast(dict[str, Any], {field: tightened}))
    assert getattr(settings, field) == tightened


def test_large_finite_inertia_atol_cannot_hide_cross_preset_drift(
    tmp_path: Path,
) -> None:
    bundle = _seed_bundle(tmp_path)
    preset_b = json.loads((bundle / "preset_b.json").read_text(encoding="utf-8"))
    preset_b["dynamics"]["bodies"]["head"]["mass_kg"] = 99.0
    (bundle / "preset_b.json").write_text(json.dumps(preset_b), encoding="utf-8")
    with pytest.raises(SimscapeEvidenceBundleError):
        verify_simscape_evidence_bundle(
            bundle, BundleVerificationSettings(inertia_atol=100.0)
        )


@pytest.mark.parametrize(
    "field",
    ["min_trunk_ml_ap_ratio", "so3_atol", "inertia_atol", "min_preset_visual_diff"],
)
def test_settings_reject_huge_integers_with_the_contract_error(field: str) -> None:
    with pytest.raises(SimscapeEvidenceBundleError):
        BundleVerificationSettings(**{field: 10**400})


@pytest.mark.parametrize(
    "mutation",
    ["mass_kg", "semi_axes_m", "rgba", "moi_overflow"],
)
def test_preset_json_huge_integers_raise_contract_error(
    tmp_path: Path, mutation: str
) -> None:
    bundle = _seed_bundle(tmp_path)
    preset_a = json.loads((bundle / "preset_a.json").read_text(encoding="utf-8"))
    if mutation == "mass_kg":
        preset_a["dynamics"]["bodies"]["thorax"]["mass_kg"] = 10**400
    elif mutation == "semi_axes_m":
        preset_a["segments"]["thorax"]["semi_axes_m"] = [10**400, 0.168, 0.240]
    elif mutation == "rgba":
        preset_a["materials"]["skin"][0] = 10**400
    else:
        # Mutate both presets so cross-preset drift cannot mask the per-preset gate.
        preset_b = json.loads((bundle / "preset_b.json").read_text(encoding="utf-8"))
        for preset in (preset_a, preset_b):
            preset["dynamics"]["bodies"]["thorax"]["moi_kgm2"][0][0] = 1e308
        (bundle / "preset_b.json").write_text(json.dumps(preset_b), encoding="utf-8")
    (bundle / "preset_a.json").write_text(json.dumps(preset_a), encoding="utf-8")
    with pytest.raises(SimscapeEvidenceBundleError):
        verify_simscape_evidence_bundle(bundle, BundleVerificationSettings())


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        ("r2025b_receipt.json", "[" * 200000 + "]" * 200000),
        ("preset_a.json", '{"a":' * 100000 + "1" + "}" * 100000),
    ],
    ids=["receipt_array", "preset_object"],
)
def test_deeply_nested_json_raises_contract_error(
    tmp_path: Path, name: str, payload: str
) -> None:
    bundle = _seed_bundle(tmp_path)
    (bundle / name).write_text(payload, encoding="utf-8")
    with pytest.raises(SimscapeEvidenceBundleError, match="Bad JSON"):
        verify_simscape_evidence_bundle(bundle, BundleVerificationSettings())


@pytest.mark.parametrize("case", ["same_path", "same_digest_other_path", "upper_sha"])
def test_rejects_one_png_reused_for_both_renders(tmp_path: Path, case: str) -> None:
    bundle = _seed_bundle(tmp_path)
    rec = json.loads((bundle / "r2025b_receipt.json").read_text(encoding="utf-8"))
    if case == "same_path":
        rec["mujoco_render_png"] = rec["simscape_render_png"]
        rec["mujoco_render_sha256"] = rec["simscape_render_sha256"]
    else:
        raw = (bundle / rec["simscape_render_png"]).read_bytes()
        (bundle / "copy.png").write_bytes(raw)
        rec["mujoco_render_png"] = "copy.png"
        sha = rec["simscape_render_sha256"]
        rec["mujoco_render_sha256"] = sha.upper() if case == "upper_sha" else sha
    (bundle / "r2025b_receipt.json").write_text(json.dumps(rec), encoding="utf-8")
    with pytest.raises(SimscapeEvidenceBundleError, match="same PNG|identical"):
        verify_simscape_evidence_bundle(bundle, BundleVerificationSettings())
