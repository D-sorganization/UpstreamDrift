"""The saved IMU block is a scrubbed export with a closed field set (#16852).

An export is not the sidecar's internal record. It carries only export-safe
wrist roles, reason codes and rig-owned ids; free-text operator labels and the
app's transport names stay local. An unexpected field is refused, never
dropped silently, and a private identifier in a free-text settings field never
reaches an outward document or message.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.motion_capture.rig.wrist_imu import client
from src.motion_capture.rig.wrist_imu.session_run import (
    WRIST_IMU_EXPORT_SCHEMA,
    WristImuExportBlock,
)
from src.motion_capture.rig.wrist_imu.settings import (
    WRIST_ROLES,
    load_wrist_imu_settings,
)

from .test_settings_16853 import _raw, _write

pytestmark = pytest.mark.unit

BASE = load_wrist_imu_settings()
PRIVATE = "Dr Jane Example"


def test_expected_wrists_refuses_a_private_identifier_without_echoing_it(
    tmp_path: Path,
) -> None:
    """A person's name is not a wrist role; the refusal must not repeat it."""
    raw = _raw()
    raw["expected_wrists"] = [PRIVATE, WRIST_ROLES[1]]
    with pytest.raises(ValueError, match="expected_wrists") as raised:
        load_wrist_imu_settings(_write(tmp_path, raw))
    message = str(raised.value)
    assert PRIVATE not in message
    assert WRIST_ROLES[0] in message  # names the closed vocabulary


def test_constructed_settings_refuse_an_unknown_role() -> None:
    """The dataclass boundary holds even when the loader is bypassed."""
    with pytest.raises(ValueError, match="expected_wrists") as raised:
        replace(BASE, expected_wrists=(PRIVATE, WRIST_ROLES[1]))
    assert PRIVATE not in str(raised.value)


def test_constructed_settings_refuse_an_alias_for_an_unknown_role() -> None:
    with pytest.raises(ValueError, match="wrist_aliases"):
        replace(BASE, wrist_aliases=((PRIVATE, "pod_one"),))


def test_export_block_refuses_an_unexpected_field() -> None:
    """The export type has no open ``**fields`` door."""
    with pytest.raises(TypeError):
        WristImuExportBlock(  # type: ignore[call-arg]
            verdict="complete",
            reasons=(),
            expected=WRIST_ROLES,
            private_name=PRIVATE,
        )


def test_export_block_refuses_a_present_role_outside_expected() -> None:
    with pytest.raises(ValueError, match="present"):
        WristImuExportBlock(
            verdict="complete",
            reasons=(),
            expected=(WRIST_ROLES[0],),
            present=(WRIST_ROLES[1],),
        )


def test_export_block_refuses_an_unexpected_reason_code() -> None:
    with pytest.raises(ValueError, match="reason") as raised:
        WristImuExportBlock(
            verdict="partial_imu",
            reasons=(PRIVATE,),
            expected=WRIST_ROLES,
        )
    assert PRIVATE not in str(raised.value)


def test_export_block_refuses_an_unexpected_timing_field() -> None:
    with pytest.raises(ValueError, match="timing") as raised:
        WristImuExportBlock(
            verdict="complete",
            reasons=(),
            expected=WRIST_ROLES,
            timing={"quality": "unanchored", PRIVATE: 1},
        )
    assert PRIVATE not in str(raised.value)


def test_export_document_carries_only_allowlisted_fields() -> None:
    block = WristImuExportBlock(
        verdict="complete",
        reasons=(),
        expected=WRIST_ROLES,
        present=WRIST_ROLES,
    )
    document = block.to_dict()
    assert set(document) == {
        "schema",
        "issue_ref",
        "wrists",
        "verdict",
        "reasons",
        "session_id",
        "swing_ids",
        "timing",
    }
    assert set(document["wrists"]) == {"expected", "present", "missing"}
    assert document["schema"] == WRIST_IMU_EXPORT_SCHEMA


def test_a_scrubbed_export_is_not_the_sidecar_protocol_record() -> None:
    """Different documents, different schema ids: no shared type name."""
    document = WristImuExportBlock(
        verdict="complete", reasons=(), expected=WRIST_ROLES
    ).to_dict()
    text = json.dumps(document)
    assert WRIST_IMU_EXPORT_SCHEMA in text
    assert client.SIDECAR_PROTOCOL_SCHEMA not in text
    assert "api_schema" not in document
