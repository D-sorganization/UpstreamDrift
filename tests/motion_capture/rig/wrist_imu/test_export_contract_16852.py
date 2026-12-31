"""The saved IMU block is a scrubbed export with a closed field set (#16852).

An export is not the sidecar's internal record. It carries only export-safe
wrist roles, reason codes and rig-owned ids; free-text operator labels and the
app's transport names stay local. An unexpected field is refused, never
dropped silently, and a private identifier in a free-text settings field never
reaches an outward document or message.

What an incomplete or hand-built input is allowed to *prove* is the contract
these tests pin: timing offsets must name the roles the take expects, the
arrival clock may never claim an exposure, and a directly constructed block
cannot declare a take complete without the evidence for it.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest

from src.motion_capture.rig.wrist_imu import client
from src.motion_capture.rig.wrist_imu.session_run import (
    WRIST_IMU_EXPORT_SCHEMA,
    Console,
    ImuRun,
    WristImuExportBlock,
)
from src.motion_capture.rig.wrist_imu.settings import (
    WRIST_ROLES,
    load_wrist_imu_settings,
)
from src.motion_capture.rig.wrist_imu.timing import CLOCK_DOMAIN

from .test_settings_16853 import _raw, _write

pytestmark = pytest.mark.unit

BASE = load_wrist_imu_settings()
LEAD, TRAIL = WRIST_ROLES
PRIVATE = "Dr Jane Example"
TIMING_FIELDS = {
    "quality",
    "anchors",
    "offsets_s",
    "drift_s_per_s",
    "offset_uncertainty_s",
    "drift_uncertainty_s_per_s",
    "anchor_span_s",
    "clock_domain",
    "arrival_is_exposure",
    "rejected_taps",
    "malformed_tap_events",
}


def _timing(**overrides: Any) -> dict[str, Any]:
    """One complete timing record for both expected roles (the producer's shape)."""
    record: dict[str, Any] = {
        "quality": "anchored_2tap",
        "anchors": 2,
        "offsets_s": [{LEAD: 0.0, TRAIL: 0.0002}, {LEAD: 0.0, TRAIL: 0.0003}],
        "drift_s_per_s": {LEAD: 0.0, TRAIL: 1e-9},
        "offset_uncertainty_s": 0.0001,
        "drift_uncertainty_s_per_s": 1e-9,
        "anchor_span_s": 1.0,
        "clock_domain": CLOCK_DOMAIN,
        "arrival_is_exposure": False,
        "rejected_taps": 0,
        "malformed_tap_events": 0,
    }
    record.update(overrides)
    return record


def _complete(**overrides: Any) -> WristImuExportBlock:
    """A complete block with every piece of evidence the verdict claims."""
    kwargs: dict[str, Any] = {
        "verdict": "complete",
        "reasons": (),
        "expected": WRIST_ROLES,
        "present": WRIST_ROLES,
        "timing": _timing(),
        "session_id": str(uuid4()),
        "swing_ids": (str(uuid4()),),
    }
    kwargs.update(overrides)
    return WristImuExportBlock(**kwargs)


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


def test_export_block_freezes_a_mutable_timing_mapping() -> None:
    """A caller's dict cannot mutate the saved evidence after construction."""
    timing = _timing()
    block = _complete(timing=timing)
    timing["quality"] = "unanchored"
    timing["anchors"] = 99
    timing["offsets_s"][0][LEAD] = 5.0
    timing["drift_s_per_s"][LEAD] = 5.0
    document = block.to_dict()
    assert document["timing"]["quality"] == "anchored_2tap"
    assert document["timing"]["anchors"] == 2
    assert document["timing"]["offsets_s"][0][LEAD] == 0.0
    assert document["timing"]["drift_s_per_s"][LEAD] == 0.0
    with pytest.raises(TypeError):
        block.timing["anchors"] = 2  # type: ignore[index]


def test_export_document_is_a_fresh_copy_each_time() -> None:
    """Editing the returned document never reaches back into the block."""
    block = _complete()
    document = block.to_dict()
    document["timing"]["offsets_s"][0][LEAD] = 1.0
    assert block.to_dict()["timing"]["offsets_s"][0][LEAD] == 0.0


@pytest.mark.parametrize(
    "timing",
    [
        _timing(quality=3),
        _timing(anchors="two"),
        _timing(anchors=True),
        _timing(offsets_s=[{LEAD: "zero", TRAIL: 0.0}]),
        _timing(offsets_s="wrist_lead"),
        _timing(drift_s_per_s={LEAD: float("nan"), TRAIL: 0.0}),
        _timing(arrival_is_exposure="no"),
        _timing(rejected_taps=-1),
        _timing(clock_domain="wall_clock"),
    ],
)
def test_export_block_refuses_untyped_timing_values(timing: dict[str, Any]) -> None:
    """A string where a number belongs, or a bool where an int belongs, fails."""
    with pytest.raises((TypeError, ValueError), match="timing"):
        WristImuExportBlock(
            verdict="complete", reasons=(), expected=WRIST_ROLES, timing=timing
        )


def test_export_block_requires_canonical_rig_owned_ids() -> None:
    swing = str(uuid4())
    block = _complete(swing_ids=[swing])  # type: ignore[arg-type]
    assert block.swing_ids == (swing,)
    assert isinstance(block.swing_ids, tuple)
    with pytest.raises(TypeError, match="session_id"):
        _complete(session_id=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="swing_ids"):
        _complete(swing_ids=("not-a-uuid",))
    with pytest.raises(TypeError, match="swing_ids"):
        _complete(swing_ids=(uuid4(),))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "timing",
    [
        _timing(quality="unanchored", anchors=1),
        _timing(quality="unanchored", offsets_s=[{LEAD: 0.0, TRAIL: 0.0}]),
        _timing(quality="anchored_1tap_offset_only", anchors=2),
        _timing(quality="anchored_2tap", anchors=1),
        _timing(quality="anchored_2tap", drift_s_per_s=None),
        _timing(quality="anchored_2tap", anchor_span_s=None),
    ],
)
def test_export_block_refuses_inconsistent_timing_record(
    timing: dict[str, Any],
) -> None:
    """Quality, anchor count and derived measurements describe one record."""
    with pytest.raises(ValueError, match="timing"):
        _complete(timing=timing)


def test_complete_recording_can_have_unanchored_timing() -> None:
    """Recording completion and timing quality are independent dimensions."""
    record = _timing(
        quality="unanchored",
        anchors=0,
        offsets_s=[],
        drift_s_per_s=None,
        offset_uncertainty_s=None,
        drift_uncertainty_s_per_s=None,
        anchor_span_s=None,
    )
    block = _complete(timing=record)
    assert block.verdict == "complete"
    assert block.timing["quality"] == "unanchored"


def test_export_block_freezes_sequence_fields() -> None:
    reasons = ["event_stream_lost"]
    block = WristImuExportBlock(
        verdict="partial_imu",
        reasons=reasons,  # type: ignore[arg-type]
        expected=list(WRIST_ROLES),  # type: ignore[arg-type]
        timing={"quality": "unanchored"},
    )
    reasons.append("sidecar_stop_failed")
    assert block.reasons == ("event_stream_lost",)
    assert block.expected == WRIST_ROLES
    assert isinstance(block.expected, tuple)


def test_a_partial_export_cannot_be_labeled_complete() -> None:
    """The verdict and its reason codes agree, so partial never reads complete."""
    with pytest.raises(ValueError, match="verdict"):
        WristImuExportBlock(
            verdict="complete",
            reasons=("event_stream_lost",),
            expected=WRIST_ROLES,
        )
    with pytest.raises(ValueError, match="verdict"):
        WristImuExportBlock(verdict="partial_imu", reasons=(), expected=WRIST_ROLES)


def test_export_document_carries_only_allowlisted_fields() -> None:
    document = _complete().to_dict()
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
    assert set(document["timing"]) == TIMING_FIELDS
    assert document["schema"] == WRIST_IMU_EXPORT_SCHEMA


def test_a_scrubbed_export_is_not_the_sidecar_protocol_record() -> None:
    """Different documents, different schema ids: no shared type name."""
    document = _complete().to_dict()
    text = json.dumps(document)
    assert WRIST_IMU_EXPORT_SCHEMA in text
    assert client.SIDECAR_PROTOCOL_SCHEMA not in text
    assert "api_schema" not in document


def test_timing_offsets_must_name_every_expected_role() -> None:
    """A gap in the role coverage is missing evidence, not a smaller take.

    Both wrists are expected, so an offset map that times one of them cannot be
    exported as though the take had anchored both.
    """
    with pytest.raises(ValueError, match="timing") as raised:
        _complete(
            timing=_timing(offsets_s=[{LEAD: 0.0}], drift_s_per_s={LEAD: 0.0}),
            present=(LEAD, TRAIL),
        )
    assert TRAIL in str(raised.value)


def test_drift_offsets_must_name_every_expected_role() -> None:
    """The drift map is checked on its own: a full tap map does not cover it."""
    with pytest.raises(ValueError, match="timing"):
        _complete(timing=_timing(drift_s_per_s={LEAD: 0.0}))


def test_timing_offsets_refuse_a_role_the_take_does_not_expect() -> None:
    """Only the roles this take expects may appear in its timing evidence."""
    with pytest.raises(ValueError, match="timing"):
        _complete(
            expected=(LEAD,),
            present=(LEAD,),
            timing=_timing(
                offsets_s=[{LEAD: 0.0, TRAIL: 0.0}],
                drift_s_per_s={LEAD: 0.0, TRAIL: 0.0},
            ),
        )


def test_an_exposure_claim_on_the_arrival_clock_is_refused() -> None:
    """ADR-0041: the host clock emits False, so True can only be hand-built.

    Accepting it would let a caller declare an exposure the clock never
    measured, so the refusal is typed and names the field.
    """
    with pytest.raises(ValueError, match="arrival_is_exposure") as raised:
        _complete(timing=_timing(arrival_is_exposure=True))
    assert "exposure" in str(raised.value)
    assert (
        _complete(timing=_timing(arrival_is_exposure=False)).timing[
            "arrival_is_exposure"
        ]
        is False
    )


def test_a_direct_block_cannot_mark_an_incomplete_take_complete() -> None:
    """The DTO is a boundary, not a factory: the complete flag needs evidence.

    Constructed directly (not through ``ImuRun.block``) a block could otherwise
    call a take complete that never evidenced a wrist, never started a session,
    never marked a swing or never measured a tap.
    """
    with pytest.raises(ValueError, match="complete"):
        _complete(present=(LEAD,))
    with pytest.raises(ValueError, match="session"):
        _complete(session_id=None)
    with pytest.raises(ValueError, match="swing"):
        _complete(swing_ids=())
    with pytest.raises(ValueError, match="timing"):
        _complete(timing={})
    with pytest.raises(ValueError, match="timing"):
        _complete(
            timing={key: value for key, value in _timing().items() if key != "anchors"}
        )
    assert _complete().verdict == "complete"


def test_a_degraded_take_keeps_its_own_evidence_optional() -> None:
    """Only the complete flag is bound to evidence; a partial take stays labelable."""
    block = WristImuExportBlock(
        verdict="partial_imu",
        reasons=("event_stream_lost",),
        expected=WRIST_ROLES,
        present=(LEAD,),
        timing={"quality": "unanchored"},
    )
    assert block.missing == (TRAIL,)


@pytest.mark.parametrize(
    "verdict,reasons",
    [
        ("partial_imu", ("event_stream_lost",)),
        ("cameras_only", ("wrist_missing_at_launch",)),
    ],
    ids=("partial", "cameras-only"),
)
def test_a_quality_less_timing_record_is_refused_for_every_verdict(
    verdict: str, reasons: tuple[str, ...]
) -> None:
    """The stop screen reads ``timing.quality``, so the block must always carry it.

    ``StopSummary.from_session`` (``summary.py``) renders ``imu["timing"]["quality"]``
    for any verdict. A degraded block that omits the timing record, or carries an
    empty one, would therefore export a document the rig's own consumer raises
    ``KeyError`` on — a typed refusal at construction is the only honest gate.
    """
    with pytest.raises(ValueError, match="timing"):
        WristImuExportBlock(
            verdict=verdict,
            reasons=reasons,
            expected=WRIST_ROLES,
            present=WRIST_ROLES,
            timing={},
        )
    with pytest.raises(ValueError, match="timing"):
        WristImuExportBlock(
            verdict=verdict,
            reasons=reasons,
            expected=WRIST_ROLES,
            present=WRIST_ROLES,
        )


@pytest.mark.parametrize(
    "timing",
    [
        {"offsets_s": [{LEAD: 0.0, TRAIL: 0.0}]},
        {"quality": "anchored_1tap_offset_only"},
        {"quality": "anchored_2tap"},
    ],
    ids=("missing-quality", "one-tap-without-evidence", "two-tap-without-evidence"),
)
def test_partial_timing_claims_require_quality_and_its_evidence(
    timing: dict[str, Any],
) -> None:
    """Partial records may omit timing, but cannot publish incomplete claims."""
    with pytest.raises(ValueError, match="timing"):
        WristImuExportBlock(
            verdict="partial_imu",
            reasons=("event_stream_lost",),
            expected=WRIST_ROLES,
            present=WRIST_ROLES,
            timing=timing,
        )


class _StreamWithoutRecords:
    """A sidecar that answers every command and never delivers a wrist record."""

    def start(self, session_id: UUID) -> None:
        """Accept the session."""

    def stop(self, session_id: UUID) -> None:
        """Accept the stop."""

    def mark_swing(self, session_id: UUID, swing_id: UUID) -> None:
        """Accept the mark."""

    def follow(
        self,
        on_event: Callable[[Mapping[str, Any]], None],
        on_lost: Callable[[str], None],
        on_detail: Callable[[str], None] | None = None,
    ) -> _Follower:
        """Never deliver an event."""
        return _Follower()


class _Follower:
    """The stream handle :class:`ImuRun` stops at the end of the take."""

    def stop(self) -> None:
        """Accept the stop."""


def test_a_take_without_a_record_for_every_wrist_is_not_complete() -> None:
    """The producer degrades honestly instead of refusing at export time.

    Nothing was lost on the wire, yet no wrist streamed, so calling the take
    complete would be exactly the claim residual 3 refuses. The capture path
    labels it partial with a reason code rather than raising after recording.
    """
    run = ImuRun(
        _StreamWithoutRecords(),  # type: ignore[arg-type]
        BASE,
        Console(say=lambda text: None, ask=lambda text: "n"),
    )
    run.mark_swing()
    run.finish()
    document = run.block()
    assert document["verdict"] == "partial_imu"
    assert document["reasons"] == ["wrist_records_incomplete"]
    assert document["wrists"]["missing"] == [LEAD, TRAIL]
