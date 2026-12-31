"""A labeled partial or no-sidecar export stays labeled for every consumer.

Synthetic only: hand-built export blocks and a manifest, no sidecar process, no
capture and no dataset. A partial wrist take may carry all wrist records and
still be partial, so the label - not the wrist count - is what every consumer
must read.
"""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import pytest

from src.motion_capture.rig.session import CaptureOutcome, SessionManifest
from src.motion_capture.rig.wrist_imu.session_run import (
    WRIST_IMU_EXPORT_SCHEMA,
    WristImuExportBlock,
    cameras_only_block,
)
from src.motion_capture.rig.wrist_imu.settings import (
    WRIST_ROLES,
    load_wrist_imu_settings,
)
from src.motion_capture.rig.wrist_imu.summary import VERDICT_TEXT, StopSummary

pytestmark = pytest.mark.unit

SETTINGS = load_wrist_imu_settings()
SESSION = str(uuid4())
SWING = str(uuid4())


def _manifest() -> SessionManifest:
    return SessionManifest(
        plan_name="synthetic-plan",
        started_utc="2026-01-01T00:00:00Z",
        duration_s=1.0,
        cameras=(),
        outcome=CaptureOutcome.SUPPORTED,
    )


def _partial() -> dict[str, object]:
    """Every wrist present, yet the take is partial: the IMU stream was lost."""
    return WristImuExportBlock(
        verdict="partial_imu",
        expected=SETTINGS.expected_wrists,
        present=SETTINGS.expected_wrists,
        reasons=("event_stream_lost",),
        timing={
            "quality": "unanchored",
            "anchors": 0,
            "offsets_s": [],
            "clock_domain": "host_monotonic_arrival",
        },
        session_id=SESSION,
        swing_ids=(SWING,),
    ).to_dict()


def _no_sidecar() -> dict[str, object]:
    return cameras_only_block(SETTINGS, [SETTINGS.expected_wrists[1]])


def test_a_labeled_partial_reads_partial_at_every_consumer(tmp_path: Path) -> None:
    """The verdict survives the summary, the JSON document and the manifest file."""
    document = _partial()
    assert document["verdict"] == "partial_imu"
    assert document["schema"] == WRIST_IMU_EXPORT_SCHEMA
    json.dumps(document)  # plain JSON-ready, no frozen mapping leaked

    summary = StopSummary.from_session(_manifest(), document)
    assert summary.verdict == "partial_imu"
    rendered = summary.render(SETTINGS.summary_max_lines)
    assert "partial" in rendered.lower()
    assert VERDICT_TEXT["complete"] not in rendered

    manifest = _manifest().model_copy(update={"imu": document})
    path = manifest.save(tmp_path / "session_manifest.json")
    reloaded = SessionManifest.model_validate_json(path.read_text(encoding="utf-8"))
    assert reloaded.imu["verdict"] == "partial_imu"
    assert reloaded.imu["reasons"] == ["event_stream_lost"]
    assert '"verdict": "complete"' not in path.read_text(encoding="utf-8")


def test_a_no_sidecar_export_reads_cameras_only() -> None:
    """The cameras-only state says so and carries no rig-owned ids."""
    document = _no_sidecar()
    assert document["verdict"] == "cameras_only"
    assert document["session_id"] is None
    assert document["swing_ids"] == []
    wrists = document["wrists"]
    assert isinstance(wrists, dict)
    assert wrists["missing"] == [SETTINGS.expected_wrists[1]]
    assert wrists["present"] == [SETTINGS.expected_wrists[0]]

    summary = StopSummary.from_session(_manifest(), document)
    assert summary.verdict == "cameras_only"
    rendered = summary.render(SETTINGS.summary_max_lines)
    assert "cameras only" in rendered.lower()
    assert "cameras only (no wrist sync)" in rendered
    assert VERDICT_TEXT["complete"] not in rendered


def test_the_export_names_only_the_neutral_roles() -> None:
    """Pairing evidence uses the configured role vocabulary, nothing else."""
    document = _partial()
    wrists = document["wrists"]
    assert isinstance(wrists, dict)
    for key in ("expected", "present", "missing"):
        assert set(wrists[key]) <= set(WRIST_ROLES)
    timing = document["timing"]
    assert isinstance(timing, dict)
    assert set(timing) <= {
        "quality",
        "anchors",
        "offsets_s",
        "clock_domain",
    }


def test_a_partial_record_with_quality_only_still_renders() -> None:
    """The minimum degraded shape is a quality word; nothing else is claimed."""
    block = WristImuExportBlock(
        verdict="partial_imu",
        expected=SETTINGS.expected_wrists,
        present=SETTINGS.expected_wrists,
        reasons=("event_stream_lost",),
        timing={"quality": "unanchored"},
    )
    summary = StopSummary.from_session(_manifest(), block.to_dict())
    assert summary.verdict == "partial_imu"
    assert summary.sync_quality == "unanchored"
    assert "partial" in summary.render(SETTINGS.summary_max_lines).lower()


def test_an_unknown_verdict_is_refused_by_the_consumer() -> None:
    document = dict(_partial(), verdict="complete-ish")
    with pytest.raises(ValueError, match="verdict"):
        StopSummary.from_session(_manifest(), document)
