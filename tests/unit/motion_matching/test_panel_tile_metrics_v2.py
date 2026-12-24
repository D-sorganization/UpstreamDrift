"""Unit tests for panel tile metrics schema v2 (#16968)."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from src.shared.python.motion_matching.panel_tile_metrics import (
    MAX_CLOCK_SKEW_S,
    PanelPayloadError,
    load_panel_batch,
    load_panel_payload,
)

pytestmark = [pytest.mark.unit]

NOW = "2026-12-21T02:00:00Z"


def good_v2(**over: object) -> dict:
    p: dict = {
        "schema_version": 2,
        "generated_at_utc": NOW,
        "tiles": [
            {"id": "t1", "generated_at_utc": "2026-12-21T01:59:00Z", "metric": 1.0},
            {"id": "t2", "generated_at_utc": "2026-12-21T01:59:30Z", "metric": 2.0},
        ],
    }
    p.update(over)
    return p


def test_max_clock_skew_constant():
    assert MAX_CLOCK_SKEW_S == 300


def test_v2_at_skew_bound_passes():
    result = load_panel_payload(
        good_v2(generated_at_utc="2026-12-21T02:05:00Z"), now=NOW
    )
    assert result.schema_version == 2
    assert len(result.tiles) == 2


def test_v2_future_beyond_skew_rejected():
    with pytest.raises(PanelPayloadError, match="generated_at_utc"):
        load_panel_payload(good_v2(generated_at_utc="2026-12-21T02:05:01Z"), now=NOW)


def test_v2_non_monotonic_rejected():
    p = good_v2()
    p["tiles"][1]["generated_at_utc"] = "2026-12-21T01:58:00Z"
    with pytest.raises(PanelPayloadError, match=r"non-monotonic|tiles\[1\]"):
        load_panel_payload(p, now=NOW)


def test_v2_missing_tile_metric_rejected():
    p = good_v2()
    del p["tiles"][0]["metric"]
    with pytest.raises(PanelPayloadError, match="metric"):
        load_panel_payload(p, now=NOW)


def test_v2_missing_tile_timestamp_rejected():
    p = good_v2()
    del p["tiles"][0]["generated_at_utc"]
    with pytest.raises(PanelPayloadError):
        load_panel_payload(p, now=NOW)


@pytest.mark.parametrize("bad", [True, 1, 1.5, None, ["2026-12-21T02:00:00Z"]])
def test_generated_at_wrong_type_rejected(bad: object):
    with pytest.raises(PanelPayloadError):
        load_panel_payload(good_v2(generated_at_utc=bad), now=NOW)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_tile_metric_non_finite_rejected(bad: float):
    p = good_v2()
    p["tiles"][0]["metric"] = bad
    with pytest.raises(PanelPayloadError):
        load_panel_payload(p, now=NOW)


@pytest.mark.parametrize("huge", [10**400, -(10**400)])
def test_v2_huge_int_metric_rejected_as_typed_error(huge: int):
    p = good_v2()
    p["tiles"][0]["metric"] = huge
    with pytest.raises(PanelPayloadError):
        load_panel_payload(p, now=NOW)


def test_v1_huge_int_metric_rejected_as_typed_error():
    p = good_v2(schema_version=1)
    p["tiles"][0]["metric"] = 10**400
    with pytest.raises(PanelPayloadError):
        load_panel_payload(p, now=NOW)


def test_bool_metric_not_accepted_as_int():
    p = good_v2()
    p["tiles"][0]["metric"] = True
    with pytest.raises(PanelPayloadError):
        load_panel_payload(p, now=NOW)


def test_string_metric_rejected():
    p = good_v2()
    p["tiles"][0]["metric"] = "1.0"
    with pytest.raises(PanelPayloadError):
        load_panel_payload(p, now=NOW)


def test_cyclic_tiles_rejected_not_recursion_error():
    p = good_v2()
    p["tiles"].append(p)
    with pytest.raises(PanelPayloadError):
        load_panel_payload(p, now=NOW)


def test_v1_payload_still_loads():
    p = good_v2()
    p["schema_version"] = 1
    for t in p["tiles"]:
        del t["metric"]
    result = load_panel_payload(p, now=NOW)
    assert result.schema_version == 1


def test_far_future_generated_at_rejected_by_skew_bound():
    with pytest.raises(PanelPayloadError):
        load_panel_payload(good_v2(generated_at_utc="9999-12-31T23:59:59Z"), now=NOW)


def test_underflow_utc_timestamp_rejected_as_typed_error():
    with pytest.raises(PanelPayloadError):
        load_panel_payload(
            good_v2(generated_at_utc="0001-01-01T00:00:00+14:00"), now=NOW
        )


def test_overflow_now_rejected_as_typed_error():
    with pytest.raises(PanelPayloadError):
        load_panel_payload(good_v2(), now="9999-12-31T23:59:59Z")


@pytest.mark.parametrize("bad", [True, 1.0, "2", None, 3])
def test_bad_schema_version_rejected(bad: object):
    with pytest.raises(PanelPayloadError):
        load_panel_payload(good_v2(schema_version=bad), now=NOW)


def test_result_is_immutable():
    result = load_panel_payload(good_v2(), now=NOW)
    with pytest.raises(FrozenInstanceError):
        result.schema_version = 1  # type: ignore[misc]


def test_batch_replay_rejected_when_unique_promised():
    with pytest.raises(PanelPayloadError, match="replay|duplicate"):
        load_panel_batch([good_v2(), good_v2()], now=NOW, require_unique=True)


def test_batch_replay_forged_second_record_recomputed():
    forged = good_v2()
    forged["tiles"][0]["metric"] = 999.0
    batch = load_panel_batch([good_v2(), forged], now=NOW, require_unique=True)
    assert len(batch) == 2


def test_batch_mixed_type_keys_rejected_as_typed_error():
    p = good_v2()
    p["extension"] = {1: "a", "b": 2}
    with pytest.raises(PanelPayloadError):
        load_panel_batch([p], now=NOW, require_unique=True)


def test_single_load_accepts_replayable_timestamp():
    load_panel_payload(good_v2(), now=NOW)
    load_panel_payload(good_v2(), now=NOW)


def test_naive_now_rejected():
    with pytest.raises(PanelPayloadError):
        load_panel_payload(good_v2(), now="2026-12-21T02:00:00")


def test_missing_tiles_rejected_v2():
    p = good_v2()
    del p["tiles"]
    with pytest.raises(PanelPayloadError):
        load_panel_payload(p, now=NOW)


def test_v2_empty_tiles_rejected() -> None:
    payload = {
        "schema_version": 2,
        "generated_at_utc": "2026-01-01T00:00:00Z",
        "tiles": [],
    }
    with pytest.raises(PanelPayloadError, match="at least one tile"):
        load_panel_payload(payload, now="2026-01-01T00:00:00Z")


def test_replay_detected_across_utc_spellings() -> None:
    def payload(stamp: str) -> dict[str, object]:
        return {
            "schema_version": 2,
            "generated_at_utc": stamp,
            "tiles": [{"id": "a", "metric": 1.0, "generated_at_utc": stamp}],
        }

    batch = [payload("2026-01-01T00:00:00Z"), payload("2026-01-01T00:00:00+00:00")]
    with pytest.raises(PanelPayloadError, match="replay"):
        load_panel_batch(batch, now="2026-01-01T00:00:00Z", require_unique=True)
