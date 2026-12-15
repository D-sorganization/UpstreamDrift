"""Tests for scripts/check_swing_provenance.py (issue #12642).

Fixture numbers are the marker RMS values (mm) from the 2026-10-15 re-fit of
the four 2026-10-11 matched swings recorded on issue #12642.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.check_swing_provenance import (
    RegenerationStatus,
    assess_provenance,
    classify_regeneration,
    main,
)

_SHA = "a" * 64

# address / IK / FD whole / FD address->impact / FD after impact (mm)
_HZN_DRIVER_RECORDED = {
    "address": 9.4,
    "ik": 27.7,
    "fd": 73.6,
    "fd_pre": 38.0,
    "fd_post": 127.2,
}
_HZN_DRIVER_REFIT = {
    "address": 8.0,
    "ik": 28.9,
    "fd": 62.9,
    "fd_pre": 37.1,
    "fd_post": 104.6,
}
_DRAKE_RECORDED = {
    "address": 11.0,
    "ik": 30.3,
    "fd": 86.4,
    "fd_pre": 42.7,
    "fd_post": 150.7,
}
_DRAKE_REFIT = {
    "address": 11.0,
    "ik": 30.3,
    "fd": 86.3,
    "fd_pre": 42.7,
    "fd_post": 150.7,
}


def _record(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "swing_id": "capture-A-driver-drake-own-fit",
        "commit": "ceffab6c07",
        "command": "fit --engine drake",
        "inputs_sha256": _SHA,
        "artifacts": [{"path": "render.mp4", "sha256": _SHA}],
        "regeneration_check": {
            "recorded_metrics_mm": _DRAKE_RECORDED,
            "regenerated_metrics_mm": _DRAKE_REFIT,
        },
    }
    record.update(overrides)
    return record


@pytest.mark.unit
class TestClassifyRegeneration:
    def test_metrics_within_tenth_mm_are_reproduced(self) -> None:
        status = classify_regeneration(_DRAKE_RECORDED, _DRAKE_REFIT)
        assert status is RegenerationStatus.REPRODUCED

    def test_hip_zero_twist_driver_is_not_reproduced(self) -> None:
        status = classify_regeneration(_HZN_DRIVER_RECORDED, _HZN_DRIVER_REFIT)
        assert status is RegenerationStatus.NOT_REPRODUCED

    def test_missing_regenerated_metrics_means_inputs_lost(self) -> None:
        status = classify_regeneration(_DRAKE_RECORDED, None)
        assert status is RegenerationStatus.INPUTS_LOST

    def test_metric_key_mismatch_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="metric keys"):
            classify_regeneration({"fd": 1.0}, {"ik": 1.0})

    def test_negative_tolerance_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="tolerance"):
            classify_regeneration(_DRAKE_RECORDED, _DRAKE_REFIT, tolerance_mm=-0.1)


@pytest.mark.unit
class TestAssessProvenance:
    def test_reproduced_swing_is_complete_and_recoverable(self) -> None:
        result = assess_provenance(_record())
        assert result.completeness == 1.0
        assert result.missing == ()
        assert result.status is RegenerationStatus.REPRODUCED
        assert result.unrecoverable is False

    def test_not_reproduced_swing_is_complete_but_flagged(self) -> None:
        record = _record(
            swing_id="capture-A-driver-hip-zero-twist",
            regeneration_check={
                "recorded_metrics_mm": _HZN_DRIVER_RECORDED,
                "regenerated_metrics_mm": _HZN_DRIVER_REFIT,
            },
        )
        result = assess_provenance(record)
        assert result.completeness == 1.0
        assert result.status is RegenerationStatus.NOT_REPRODUCED
        assert result.unrecoverable is True

    def test_missing_inputs_hash_fails_closed(self) -> None:
        record = _record()
        del record["inputs_sha256"]
        result = assess_provenance(record)
        assert result.completeness < 1.0
        assert "inputs_sha256" in result.missing
        assert result.unrecoverable is True

    def test_malformed_artifact_hash_fails_closed(self) -> None:
        record = _record(artifacts=[{"path": "render.mp4", "sha256": "abc"}])
        result = assess_provenance(record)
        assert "artifacts[0].sha256" in result.missing

    def test_non_mapping_record_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="mapping"):
            assess_provenance(["not", "a", "record"])  # type: ignore[arg-type]


@pytest.mark.unit
class TestMain:
    def _write(self, path: Path, record: dict[str, Any]) -> Path:
        path.write_text(json.dumps(record), encoding="utf-8")
        return path

    def test_exits_zero_for_complete_records(self, tmp_path: Path) -> None:
        path = self._write(tmp_path / "provenance.json", _record())
        assert main([str(path)]) == 0

    def test_exits_one_for_incomplete_record(self, tmp_path: Path) -> None:
        record = _record()
        del record["commit"]
        path = self._write(tmp_path / "provenance.json", record)
        assert main([str(path)]) == 1
