"""The sidecar wire is a closed document contract (#16852).

Responses and events are the app's internal record, not the scrubbed export.
They are validated against the protocol identity and an exact field set: an
unexpected field fails closed, and the raw value only ever reaches the local
diagnostics sink.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from src.motion_capture.rig.wrist_imu.client import (
    SIDECAR_PROTOCOL_SCHEMA,
    SidecarError,
    event_document,
    protocol_document,
)
from src.motion_capture.rig.wrist_imu.session_run import (
    LocalDiagnostics,
    missing_wrists,
)
from src.motion_capture.rig.wrist_imu.settings import load_wrist_imu_settings

pytestmark = pytest.mark.unit

BASE = load_wrist_imu_settings()
PRIVATE = "Dr Jane Example"


def _health(*sensors: dict[str, Any]) -> dict[str, Any]:
    return {"schema": SIDECAR_PROTOCOL_SCHEMA, "sensors": list(sensors)}


def test_a_response_without_the_protocol_schema_is_refused() -> None:
    with pytest.raises(SidecarError):
        protocol_document({"sensors": []}, "health report")


def test_a_response_with_an_unknown_protocol_schema_is_refused() -> None:
    with pytest.raises(SidecarError) as raised:
        protocol_document({"schema": PRIVATE, "sensors": []}, "health report")
    assert PRIVATE not in str(raised.value)


def test_a_health_sensor_with_an_unexpected_field_is_refused(
    tmp_path: Path,
) -> None:
    local = LocalDiagnostics(tmp_path / "local.log")
    health = _health(
        {"alias": BASE.expected_wrists[0], "light": "green", "private": PRIVATE},
        {"alias": BASE.expected_wrists[1], "light": "green"},
    )
    with pytest.raises(SidecarError) as raised:
        missing_wrists(health, BASE, local=local)
    assert PRIVATE not in str(raised.value)
    assert local.path is not None
    assert PRIVATE in local.path.read_text(encoding="utf-8")


def test_a_tap_event_with_an_unexpected_field_is_refused() -> None:
    event = {
        "schema": SIDECAR_PROTOCOL_SCHEMA,
        "type": "tap",
        "alias": "wrist_lead",
        "rx_host_ns": 1,
        "private": PRIVATE,
    }
    with pytest.raises(SidecarError) as raised:
        event_document(event)
    assert PRIVATE not in str(raised.value)


def test_a_tick_record_with_an_unexpected_field_is_refused() -> None:
    event = {
        "schema": SIDECAR_PROTOCOL_SCHEMA,
        "type": "tick",
        "records": [
            {
                "session_id": None,
                "swing_id": None,
                "alias": "wrist_lead",
                "private": PRIVATE,
            }
        ],
    }
    with pytest.raises(SidecarError) as raised:
        event_document(event)
    assert PRIVATE not in str(raised.value)


def test_an_unknown_event_type_is_refused() -> None:
    with pytest.raises(SidecarError):
        event_document({"schema": SIDECAR_PROTOCOL_SCHEMA, "type": PRIVATE})


def test_the_contracted_event_documents_are_accepted() -> None:
    tap = event_document(
        {
            "schema": SIDECAR_PROTOCOL_SCHEMA,
            "type": "tap",
            "alias": "wrist_lead",
            "rx_host_ns": 7,
        }
    )
    assert tap["alias"] == "wrist_lead"
    tick = event_document(
        {
            "schema": SIDECAR_PROTOCOL_SCHEMA,
            "type": "tick",
            "records": [
                {
                    "session_id": "s",
                    "swing_id": "w",
                    "alias": "wrist_trail",
                }
            ],
        }
    )
    assert tick["type"] == "tick"
