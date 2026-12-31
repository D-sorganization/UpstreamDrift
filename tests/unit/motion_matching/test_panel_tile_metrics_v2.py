"""Unit tests for panel tile metrics schema v2 (#16968)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import FrozenInstanceError, replace

import pytest

from src.shared.python.motion_matching.panel_tile_metrics import (
    MAX_CLOCK_SKEW_S,
    PanelPayload,
    PanelPayloadError,
    TileRecord,
    _panel_digest,
    load_panel_batch,
    load_panel_payload,
    verify_panel_seal,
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


SEALED_FIELDS = {
    "keyframe_labels": ["a", "b"],
    "keyframe_indices": [0, 3],
    "tile_pixel_stds": [1.5, 2],
    "adjacent_tile_l1_deltas": [0.25, 1],
}


@pytest.mark.parametrize("field", sorted(SEALED_FIELDS))
@pytest.mark.parametrize(
    "bad", [None, 7, "corrupt", [float("nan")], [float("inf")], [True], {"x": 1}]
)
def test_v2_tile_sealed_field_corrupt_rejected(field: str, bad: object) -> None:
    p = good_v2()
    p["tiles"][0][field] = bad
    with pytest.raises(PanelPayloadError):
        load_panel_payload(p, now=NOW)


@pytest.mark.parametrize("field", sorted(SEALED_FIELDS))
@pytest.mark.parametrize("bad", [None, 7, "corrupt", [float("nan")], [True]])
def test_v2_top_sealed_field_corrupt_rejected(field: str, bad: object) -> None:
    p = good_v2(**{field: bad})
    with pytest.raises(PanelPayloadError):
        load_panel_payload(p, now=NOW)


def test_v2_sealed_fields_preserved() -> None:
    p = good_v2(**SEALED_FIELDS)
    p["tiles"][0].update(SEALED_FIELDS)
    result = load_panel_payload(p, now=NOW)
    assert result.tile_pixel_stds == (1.5, 2.0)
    assert result.keyframe_labels == ("a", "b")
    assert result.tiles[0].adjacent_tile_l1_deltas == (0.25, 1.0)
    assert result.tiles[0].keyframe_indices == (0, 3)


def test_v2_generated_at_floor_rejected() -> None:
    with pytest.raises(PanelPayloadError, match="2000"):
        load_panel_payload(good_v2(generated_at_utc="0001-01-01T00:00:00Z"), now=NOW)
    with pytest.raises(PanelPayloadError, match="2000"):
        load_panel_payload(good_v2(generated_at_utc="1999-12-31T23:59:59Z"), now=NOW)


def test_v2_at_floor_passes() -> None:
    p = good_v2(generated_at_utc="2000-01-01T00:00:00Z")
    p["tiles"] = [
        {"id": "t1", "generated_at_utc": "2000-01-01T00:00:00Z", "metric": 1.0}
    ]
    result = load_panel_payload(p, now="2000-01-01T00:05:00Z")
    assert result.generated_at_utc == "2000-01-01T00:00:00Z"


def test_digest_stored_and_verifies() -> None:
    result = load_panel_payload(good_v2(), now=NOW)
    assert result.digest
    assert verify_panel_seal(result) is True
    tampered = replace(result.tiles[0], metric=999.0)
    forged = replace(result, tiles=(tampered, *result.tiles[1:]))
    assert verify_panel_seal(forged) is False


def test_replay_extra_ignored_key_is_duplicate() -> None:
    other = good_v2(junk=1)
    with pytest.raises(PanelPayloadError, match="replay"):
        load_panel_batch([good_v2(), other], now=NOW, require_unique=True)


def test_replay_int_float_metric_spelling_is_duplicate() -> None:
    other = good_v2()
    other["tiles"][0]["metric"] = 1
    with pytest.raises(PanelPayloadError, match="replay"):
        load_panel_batch([good_v2(), other], now=NOW, require_unique=True)


def test_v2_tile_future_beyond_skew_rejected() -> None:
    p = good_v2()
    p["tiles"][1]["generated_at_utc"] = "2026-12-21T02:05:01Z"
    with pytest.raises(PanelPayloadError, match=r"tiles\[1\]"):
        load_panel_payload(p, now=NOW)


def test_v2_tile_at_skew_bound_passes() -> None:
    p = good_v2()
    p["tiles"][1]["generated_at_utc"] = "2026-12-21T02:05:00Z"
    result = load_panel_payload(p, now=NOW)
    assert result.tiles[1].generated_at_utc == "2026-12-21T02:05:00Z"


@pytest.mark.parametrize("bad", ["", None, 7, True])
def test_v2_tile_bad_id_rejected(bad: object) -> None:
    p = good_v2()
    p["tiles"][0]["id"] = bad
    with pytest.raises(PanelPayloadError, match=r"tiles\[0\]\.id"):
        load_panel_payload(p, now=NOW)


def test_v2_tile_missing_id_rejected() -> None:
    p = good_v2()
    del p["tiles"][0]["id"]
    with pytest.raises(PanelPayloadError, match=r"tiles\[0\]\.id"):
        load_panel_payload(p, now=NOW)


def test_deeply_nested_payload_rejected() -> None:
    value: object = 1
    for _ in range(12):
        value = [value]
    with pytest.raises(PanelPayloadError, match="depth|cycle"):
        load_panel_payload(good_v2(junk=value), now=NOW)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("keyframe_indices", [-1]),
        ("tile_pixel_stds", [-1.0]),
        ("adjacent_tile_l1_deltas", [-0.1]),
    ],
)
def test_v2_sealed_negative_entries_rejected(field: str, bad: object) -> None:
    p = good_v2()
    p["tiles"][0][field] = bad
    with pytest.raises(PanelPayloadError):
        load_panel_payload(p, now=NOW)


def _redigested(forged: PanelPayload) -> PanelPayload:
    return replace(forged, digest=_panel_digest(forged))


@pytest.mark.parametrize(
    "make_forged",
    [
        lambda r: replace(r, tile_pixel_stds=(-1.0,)),
        lambda r: replace(r, keyframe_indices=(True,)),
        lambda r: replace(r, schema_version=3),
        lambda r: replace(
            r, tiles=(replace(r.tiles[0], metric=float("nan")), *r.tiles[1:])
        ),
        lambda r: replace(r, tiles=(replace(r.tiles[0], metric=10**400), *r.tiles[1:])),
    ],
)
def test_verify_rejects_redigested_out_of_contract_record(
    make_forged: Callable[[PanelPayload], PanelPayload],
) -> None:
    result = load_panel_payload(good_v2(**SEALED_FIELDS), now=NOW)
    forged = _redigested(make_forged(result))
    assert verify_panel_seal(forged) is False


@pytest.mark.parametrize(
    "make_forged",
    [
        lambda r: replace(r, tiles=(object(),)),  # type: ignore[arg-type]
        lambda r: replace(r, tiles=(TileRecord.__new__(TileRecord),)),
    ],
)
def test_verify_rejects_malformed_tiles_without_raising(
    make_forged: Callable[[PanelPayload], PanelPayload],
) -> None:
    # A forged record must fail closed (False), never raise out of the verifier.
    result = load_panel_payload(good_v2(), now=NOW)
    assert verify_panel_seal(make_forged(result)) is False


def test_verify_rejects_attributeless_panel_without_raising() -> None:
    assert verify_panel_seal(PanelPayload.__new__(PanelPayload)) is False


def test_verify_rejects_tile_whose_field_access_raises() -> None:
    # A forged tile whose attribute access raises an arbitrary exception
    # must fail closed (False), never raise out of the verifier.
    class ExplodingError(Exception):
        pass

    class ExplodingTile(TileRecord):
        @property
        def metric(self) -> float | None:  # type: ignore[override]
            raise ExplodingError("boom")

    forged_tile = TileRecord.__new__(ExplodingTile)
    forged_tile.__dict__.update(
        {
            "tile_id": "t1",
            "generated_at_utc": "2026-12-21T01:59:00Z",
            "keyframe_labels": None,
            "keyframe_indices": None,
            "tile_pixel_stds": None,
            "adjacent_tile_l1_deltas": None,
        }
    )
    result = load_panel_payload(good_v2(), now=NOW)
    forged = replace(result, tiles=(forged_tile,))
    assert verify_panel_seal(forged) is False


def test_verify_rejects_exploding_leaf_values_without_raising() -> None:
    # Leaf subclasses can also run forged code while being re-validated.
    class ExplodingError(Exception):
        pass

    class ExplodingStr(str):
        def strip(self, *_args: object) -> str:  # type: ignore[override]
            raise ExplodingError("boom")

    class ExplodingTuple(tuple):  # type: ignore[type-arg]
        def __iter__(self) -> Iterator[object]:
            raise ExplodingError("boom")

    result = load_panel_payload(good_v2(), now=NOW)
    stamp = ExplodingStr(result.generated_at_utc)
    assert verify_panel_seal(replace(result, generated_at_utc=stamp)) is False
    labels = ExplodingTuple(("a",))
    assert verify_panel_seal(replace(result, keyframe_labels=labels)) is False
    assert verify_panel_seal(replace(result, tiles=ExplodingTuple())) is False


def test_verify_never_runs_forged_field_access() -> None:
    # Forged subclasses are rejected by type, before any field is read.
    accessed: list[str] = []

    class SpyTile(TileRecord):
        def __getattribute__(self, name: str) -> object:
            accessed.append(name)
            return super().__getattribute__(name)

    result = load_panel_payload(good_v2(), now=NOW)
    forged = replace(result, tiles=(SpyTile("t1", NOW, 1.0),))
    accessed.clear()
    assert verify_panel_seal(forged) is False
    assert accessed == []


def test_string_subclass_values_load_as_plain_and_verify() -> None:
    class Label(str):
        pass

    payload = good_v2(keyframe_labels=[Label("address")])
    payload["generated_at_utc"] = Label(payload["generated_at_utc"])
    result = load_panel_payload(payload, now=NOW)
    assert result.keyframe_labels == ("address",)
    assert verify_panel_seal(result) is True


def test_v1_tile_without_id_round_trips_through_verifier() -> None:
    # v1 never required a tile id, so the loader's own record must verify.
    result = load_panel_payload({"schema_version": 1, "tiles": [{}]}, now=NOW)
    assert result.tiles[0].tile_id == ""
    assert verify_panel_seal(result) is True


@pytest.mark.parametrize("version", [1, 2])
def test_tile_id_with_self_returning_str_loads_as_plain(version: int) -> None:
    class SelfStr(str):
        def __str__(self) -> str:
            return self

    payload = good_v2(schema_version=version)
    payload["tiles"][0]["id"] = SelfStr("t1")
    result = load_panel_payload(payload, now=NOW)
    assert type(result.tiles[0].tile_id) is str
    assert verify_panel_seal(result) is True


@pytest.mark.parametrize(
    "make_forged",
    [
        lambda r: replace(r, tiles=()),
        lambda r: replace(r, tiles=(replace(r.tiles[0], metric=None), r.tiles[1])),
        lambda r: replace(r, tiles=(replace(r.tiles[0], tile_id=""), r.tiles[1])),
        lambda r: replace(r, tiles=(r.tiles[1], r.tiles[0])),
        lambda r: replace(r, schema_version=1, generated_at_utc=123),
    ],
    ids=["empty-tiles", "no-metric", "empty-id", "non-monotonic", "v1-int-stamp"],
)
def test_verify_enforces_loader_contract_on_redigested_record(
    make_forged: Callable[[PanelPayload], PanelPayload],
) -> None:
    result = load_panel_payload(good_v2(), now=NOW)
    assert verify_panel_seal(_redigested(make_forged(result))) is False


def test_loader_rejects_non_string_tile_id_as_typed_error() -> None:
    # A non-string v1 tile id must not run arbitrary __str__ code; the
    # loader refuses it with the typed error instead of leaking RuntimeError.
    class ExplodingStr:
        def __str__(self) -> str:
            raise RuntimeError("boom")

    with pytest.raises(PanelPayloadError):
        load_panel_payload(
            {"schema_version": 1, "tiles": [{"id": ExplodingStr()}]}, now=NOW
        )


def test_loader_bypasses_exploding_leaf_conversions() -> None:
    # Leaf subclasses whose conversion/comparison hooks raise must load as
    # plain built-ins (via the base-class conversions) or fail typed.
    class ExplodingFloat(float):
        def __float__(self) -> float:
            raise RuntimeError("boom")

    class ExplodingInt(int):
        def __int__(self) -> int:
            raise RuntimeError("boom")

    class ExplodingStrip(str):
        def strip(self, *_args: object) -> str:  # type: ignore[override]
            raise RuntimeError("boom")

    payload = good_v2(keyframe_indices=[ExplodingInt(3)])
    payload["tiles"][0]["metric"] = ExplodingFloat(1.0)
    payload["tiles"][0]["tile_pixel_stds"] = [ExplodingFloat(2.0)]
    payload["generated_at_utc"] = ExplodingStrip(payload["generated_at_utc"])
    result = load_panel_payload(payload, now=NOW)
    assert result.keyframe_indices == (3,)
    assert type(result.keyframe_indices[0]) is int
    assert result.tiles[0].metric == 1.0
    assert result.tiles[0].tile_pixel_stds == (2.0,)
    assert verify_panel_seal(result) is True
