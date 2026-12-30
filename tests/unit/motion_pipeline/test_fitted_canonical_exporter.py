"""Failing-first TDD & DbC suite for WP3 Tier-2 FITTED_CANONICAL IK sidecar exporter (#17968)."""

from pathlib import Path
from typing import Any

import pytest

from src.shared.python.motion_pipeline.ik import fitted_canonical_exporter as ik

MANIFEST_HASH = "a1b2c3d4" * 8
MANIFEST_JOINTS = ("pelvis_yaw", "thorax_pitch", "lead_elbow_flex")
CAL_ID = "wp2_cal_rig_2026_01"


def _valid_payload() -> dict[str, Any]:
    return {
        "format_id": ik.FORMAT_ID,
        "schema_version": ik.SCHEMA_VERSION,
        "manifest_hash": MANIFEST_HASH,
        "calibration_id": CAL_ID,
        "calibration_summary": {"rms_error_mm": 0.42, "camera_count": 6},
        "solver_settings": {
            "soft_tissue_weights": {"pelvis": 1.0, "thorax": 0.85, "forearm": 0.6},
            "damping": 0.01,
        },
        "frame_rate_hz": 120.0,
        "timestamps_s": [0.0, 0.0083333, 0.0166667],
        "joint_names": list(MANIFEST_JOINTS),
        "q_rad": [[0.1000004, -0.25, 0.5] for _ in range(3)],
        "unweighted_residuals_mm": [1.25, 1.40, 1.10],
        "observability_masks": ["fitted", "interpolated", "masked"],
    }


pytestmark = pytest.mark.unit
EXPECTED: dict[str, Any] = {
    "expected_manifest_hash": MANIFEST_HASH,
    "manifest_joint_names": MANIFEST_JOINTS,
    "expected_calibration_id": CAL_ID,
}


def test_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "swing.json"
    payload = _valid_payload()
    assert ik.export_fitted_canonical_sidecar(payload, path, **EXPECTED) == path
    loaded = ik.load_fitted_canonical_sidecar(path, **EXPECTED)
    assert loaded == ik.validate_sidecar_payload(payload, **EXPECTED)
    assert loaded.observability_masks == ("fitted", "interpolated", "masked")
    assert loaded.q_rad[0] == (0.1, -0.25, 0.5)
    assert loaded.unweighted_residuals_mm == (1.25, 1.4, 1.1)
    assert loaded.timestamps_s == (0.0, 0.008333, 0.016667)
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(OSError):
        ik.export_fitted_canonical_sidecar(payload, tmp_path, **EXPECTED)
    assert list(tmp_path.parent.glob(".fitted_canonical_*.tmp")) == []


@pytest.mark.parametrize(
    "digest", ["f" * 64, ik.EMPTY_SHA256, "abc", MANIFEST_HASH.upper(), "", None]
)
def test_hash(digest: str | None) -> None:
    payload = _valid_payload()
    if digest is None:
        del payload["manifest_hash"]
    else:
        payload["manifest_hash"] = digest
    with pytest.raises(ik.ManifestHashMismatchError):
        ik.validate_sidecar_payload(payload, **EXPECTED)


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("schema_version", 1.0, ik.SchemaVersionError),
        ("schema_version", "2.0", ik.SchemaVersionError),
        ("format_id", "RAW", ik.SchemaVersionError),
        ("calibration_id", "other", ik.SidecarExportError),
        ("frame_rate_hz", True, ik.SidecarExportError),
        ("frame_rate_hz", float("nan"), ik.SidecarExportError),
        ("frame_rate_hz", -0.0, ik.SidecarExportError),
        ("timestamps_s", [0.0, 1.0, 10**400], ik.SidecarExportError),
        ("timestamps_s", [0.0, 1.0, 1.0000001], ik.SidecarExportError),
        ("unweighted_residuals_mm", [0.0, 1.0, -1e-9], ik.SidecarExportError),
        ("unweighted_residuals_mm", [1.0], ik.TrajectoryShapeError),
        *(
            ("observability_masks", [v] * 3, ik.SidecarExportError)
            for v in ("FITTED", "extrapolated", "", True)
        ),
        ("observability_masks", [], ik.TrajectoryShapeError),
        ("joint_names", MANIFEST_JOINTS[::-1], ik.TrajectoryShapeError),
        ("joint_names", ["x"] * 3, ik.TrajectoryShapeError),
        ("joint_names", ["x", "y", "z"], ik.TrajectoryShapeError),
        ("q_rad", [[0.0]] * 3, ik.TrajectoryShapeError),
        ("q_rad", [[False] * 3] * 3, ik.SidecarExportError),
        ("q_rad", [[float("inf")] * 3] * 3, ik.SidecarExportError),
        (
            "solver_settings",
            {"soft_tissue_weights": {"hip": -1e-9}},
            ik.SidecarExportError,
        ),
        ("calibration_summary", {"x": [True]}, ik.SidecarExportError),
    ],
)
def test_invalid(key: str, value: Any, error: type[Exception]) -> None:
    with pytest.raises(error):
        ik.validate_sidecar_payload({**_valid_payload(), key: value}, **EXPECTED)


def test_nested() -> None:
    payload = _valid_payload()
    settings = payload["solver_settings"]
    settings["self"] = settings
    with pytest.raises(ik.CyclicSidecarError):
        ik.validate_sidecar_payload(payload, **EXPECTED)
    del settings["self"]
    for _ in range(20):
        settings = settings.setdefault("next", {})
    with pytest.raises(ik.CyclicSidecarError):
        ik.validate_sidecar_payload(payload, **EXPECTED)


def test_snapshot_and_canonical_bytes() -> None:
    payload = _valid_payload()
    payload["q_rad"][0] = [-0.0, -1e-9, 0.5]
    payload["solver_settings"]["damping"] = -1e-9
    dto = ik.validate_sidecar_payload(payload, **EXPECTED)
    other = dict(reversed(_valid_payload().items()))
    other["q_rad"][0] = [0.0, 0.0, 0.5]
    other["solver_settings"] = dict(reversed(other["solver_settings"].items()))
    other["solver_settings"]["damping"] = 0.0
    payload["solver_settings"]["soft_tissue_weights"].clear()
    encoded = ik.serialize_fitted_canonical(dto)
    normalized = ik.validate_sidecar_payload(other, **EXPECTED)
    assert encoded == ik.serialize_fitted_canonical(normalized)
    assert b"-0.0" not in encoded
