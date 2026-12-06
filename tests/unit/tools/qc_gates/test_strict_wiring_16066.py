"""Unit tests for Stage B3 PR 2 strict exporter wiring & telemetry sidecar (#16066)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.tools.qc_gates.strict_wiring import (
    FrameTelemetryRecord,
    StrictWiringConfig,
    StrictWiringError,
    verify_strict_wiring,
    write_telemetry_sidecar,
)

pytestmark = [pytest.mark.unit, pytest.mark.headless_safe]


def _modern_spec() -> dict[str, Any]:
    return {
        "spec_revision": {"version": 1, "configuration": "skinned_hand_wrists"},
        "subject": {
            "hand_visual_backend": "skinned_human",
            "body_visual_backend": "skinned_cc0",
        },
    }


def _fake_pinocchio_ok() -> object:
    return type("FakePin", (), {"rnea": staticmethod(lambda *a, **kw: None)})()


def _fake_pinocchio_missing() -> object:
    raise RuntimeError("Real pinocchio with callable 'rnea' is required.")


def test_strict_wiring_passes_with_modern_config_and_pinocchio() -> None:
    cfg = StrictWiringConfig(strict_wiring=True)
    report = verify_strict_wiring(
        cfg,
        spec=_modern_spec(),
        hand_load_objective="min_cancellation",
        isp_scene={"schema_version": "isp_scene.v1"},
        isp_3d_overlay=True,
        rnea_checker=_fake_pinocchio_ok,
    )
    assert report.strict_wiring is True
    assert report.hand_backend == "skinned_human"
    assert report.spec_revision_configuration == "skinned_hand_wrists"
    assert report.hand_load_objective == "min_cancellation"
    assert report.isp_scene_enabled is True
    assert report.isp_3d_overlay_enabled is True
    assert report.pinocchio_rnea_available is True
    assert report.fallback_warnings == ()


def test_strict_wiring_rejects_capsule_fallback() -> None:
    cfg = StrictWiringConfig(strict_wiring=True)
    legacy_spec = {
        "spec_revision": {"version": 1, "configuration": "skinned_hand_wrists"},
        "subject": {"hand_visual_backend": "capsule"},
    }
    with pytest.raises(StrictWiringError, match="capsule"):
        verify_strict_wiring(
            cfg,
            spec=legacy_spec,
            rnea_checker=_fake_pinocchio_ok,
        )


def test_strict_wiring_rejects_missing_skinned_hand_wrists_revision() -> None:
    cfg = StrictWiringConfig(strict_wiring=True)
    unrevised_spec = {
        "subject": {"hand_visual_backend": "skinned_human"},
    }
    with pytest.raises(StrictWiringError, match="skinned_hand_wrists"):
        verify_strict_wiring(
            cfg,
            spec=unrevised_spec,
            rnea_checker=_fake_pinocchio_ok,
        )


def test_strict_wiring_rejects_norm_share_fallback() -> None:
    cfg = StrictWiringConfig(strict_wiring=True)
    with pytest.raises(StrictWiringError, match="min_cancellation"):
        verify_strict_wiring(
            cfg,
            spec=_modern_spec(),
            hand_load_objective="norm_share",
            rnea_checker=_fake_pinocchio_ok,
        )


def test_strict_wiring_rejects_disabled_isp_scene_or_overlay() -> None:
    cfg = StrictWiringConfig(strict_wiring=True)
    with pytest.raises(StrictWiringError, match="isp_scene"):
        verify_strict_wiring(
            cfg,
            spec=_modern_spec(),
            hand_load_objective="min_cancellation",
            isp_scene=False,
            isp_3d_overlay=True,
            rnea_checker=_fake_pinocchio_ok,
        )
    with pytest.raises(StrictWiringError, match="isp_3d_overlay"):
        verify_strict_wiring(
            cfg,
            spec=_modern_spec(),
            hand_load_objective="min_cancellation",
            isp_scene=True,
            isp_3d_overlay=False,
            rnea_checker=_fake_pinocchio_ok,
        )


def test_strict_wiring_rejects_missing_pinocchio_rnea() -> None:
    cfg = StrictWiringConfig(strict_wiring=True)
    with pytest.raises(StrictWiringError, match="pinocchio"):
        verify_strict_wiring(
            cfg,
            spec=_modern_spec(),
            hand_load_objective="min_cancellation",
            isp_scene={"schema_version": "isp_scene.v1"},
            isp_3d_overlay=True,
            rnea_checker=_fake_pinocchio_missing,
        )


def test_non_strict_wiring_records_warnings_instead_of_raising() -> None:
    cfg = StrictWiringConfig(strict_wiring=False)
    legacy_spec = {"subject": {"hand_visual_backend": "capsule"}}
    report = verify_strict_wiring(
        cfg,
        spec=legacy_spec,
        hand_load_objective="norm_share",
        isp_scene=False,
        isp_3d_overlay=False,
        rnea_checker=_fake_pinocchio_missing,
    )
    assert report.strict_wiring is False
    assert report.hand_backend == "capsule"
    assert report.hand_load_objective == "norm_share"
    assert report.isp_scene_enabled is False
    assert report.isp_3d_overlay_enabled is False
    assert report.pinocchio_rnea_available is False
    assert len(report.fallback_warnings) >= 4


def test_frame_telemetry_record_validation_and_sidecar_write(tmp_path: Path) -> None:
    cfg = StrictWiringConfig(strict_wiring=True)
    report = verify_strict_wiring(
        cfg,
        spec=_modern_spec(),
        hand_load_objective="min_cancellation",
        isp_scene={"schema_version": "isp_scene.v1"},
        isp_3d_overlay=True,
        rnea_checker=_fake_pinocchio_ok,
    )
    flags = cfg.to_flags()
    records = [
        FrameTelemetryRecord(
            frame_index=0,
            t_s=0.0,
            pos_error_m=0.0012,
            ori_error_rad=0.0045,
            isp_valid=True,
            strict_wiring_flags=flags,
        ),
        FrameTelemetryRecord(
            frame_index=1,
            t_s=0.01,
            pos_error_m=0.0018,
            ori_error_rad=0.0061,
            isp_valid=False,
            strict_wiring_flags=flags,
        ),
    ]
    out_file = tmp_path / "nested" / "telemetry_sidecar.json"
    written = write_telemetry_sidecar(out_file, records, wiring_report=report)
    assert written == out_file
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "qc_telemetry.v1"
    assert payload["frame_count"] == 2
    assert payload["strict_wiring"]["hand_backend"] == "skinned_human"
    assert payload["frames"][0]["frame_index"] == 0
    assert payload["frames"][0]["t_s"] == pytest.approx(0.0)
    assert payload["frames"][0]["pos_error_m"] == pytest.approx(0.0012)
    assert payload["frames"][0]["ori_error_rad"] == pytest.approx(0.0045)
    assert payload["frames"][0]["isp_valid"] is True
    assert payload["frames"][0]["strict_wiring_flags"]["strict_wiring"] is True
    assert payload["frames"][1]["isp_valid"] is False


def test_frame_telemetry_record_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="frame_index"):
        FrameTelemetryRecord(
            frame_index=-1,
            t_s=0.0,
            pos_error_m=0.0,
            ori_error_rad=0.0,
            isp_valid=True,
            strict_wiring_flags={"strict_wiring": True},
        )
    with pytest.raises(ValueError, match="pos_error_m"):
        FrameTelemetryRecord(
            frame_index=0,
            t_s=0.0,
            pos_error_m=-0.1,
            ori_error_rad=0.0,
            isp_valid=True,
            strict_wiring_flags={"strict_wiring": True},
        )
