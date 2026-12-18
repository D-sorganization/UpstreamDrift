from __future__ import annotations

import ast
import hashlib
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest

from src.shared.python.model_appearance.simscape_evidence_bundle_verifier import (
    REQUIRED_MATERIALS,
    REQUIRED_SEGMENTS,
    BundleVerificationSettings,
    SimscapeEvidenceBundleError,
    compute_rotated_support_extents_m,
    verify_simscape_evidence_bundle,
)

pytestmark = pytest.mark.unit


def _write_minimal_png(path: Path, width: int = 800, height: int = 600) -> str:
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    raw = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IEND", b"")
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
    ss_sha = _write_minimal_png(tmp_path / "simscape_capture_a.png", 800, 600)
    mj_sha = _write_minimal_png(tmp_path / "mujoco_capture_a.png", 800, 600)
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
