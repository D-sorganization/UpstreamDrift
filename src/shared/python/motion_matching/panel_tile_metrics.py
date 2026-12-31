"""Panel tile-metrics payload loader, schema v2 (#16968).

Seals the v2 tile-metric fields and bounds ``generated_at_utc``.
Schema v1 payloads keep loading through the unchanged v1 path.
The r10 staging gate (draft predecessor) dropped ``tile_pixel_stds``
and ``adjacent_tile_l1_deltas`` from sealed panel records; this loader
is the standalone v2 validator that gate can import.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import datetime, timedelta, timezone
from typing import Any

MAX_CLOCK_SKEW_S = 300
_MAX_DEPTH = 8
_PLAIN_LEAF_TYPES = (str, int, float, bool)
MIN_GENERATED_AT_UTC = datetime(2000, 1, 1, tzinfo=timezone.utc)
SEALED_FIELDS = (
    "keyframe_labels",
    "keyframe_indices",
    "tile_pixel_stds",
    "adjacent_tile_l1_deltas",
)


class PanelPayloadError(ValueError):
    """Raised for every panel payload contract violation."""


@dataclass(frozen=True)
class TileRecord:
    tile_id: str
    generated_at_utc: str | None
    metric: float | None
    keyframe_labels: tuple[str, ...] | None = None
    keyframe_indices: tuple[int, ...] | None = None
    tile_pixel_stds: tuple[float, ...] | None = None
    adjacent_tile_l1_deltas: tuple[float, ...] | None = None


@dataclass(frozen=True)
class PanelPayload:
    schema_version: int
    generated_at_utc: str | None
    tiles: tuple[TileRecord, ...]
    keyframe_labels: tuple[str, ...] | None = None
    keyframe_indices: tuple[int, ...] | None = None
    tile_pixel_stds: tuple[float, ...] | None = None
    adjacent_tile_l1_deltas: tuple[float, ...] | None = None
    digest: str = ""


def _finite_float(value: int | float, *, where: str) -> float:
    """Return *value* as a float or raise the module's typed error.

    Ints beyond float range would raise OverflowError from float(), and
    NaN/inf fail isfinite; both are contract violations, not crashes.
    """
    try:
        # Base-class conversions bypass forged subclass __float__/__int__.
        if isinstance(value, float):
            number = float.__float__(value)
        else:
            number = float(int.__int__(value))
    except OverflowError as exc:
        raise PanelPayloadError(f"{where} is out of float range") from exc
    if not math.isfinite(number):
        raise PanelPayloadError(f"{where} must be finite")
    return number


def _parse_utc(value: Any, *, field: str) -> datetime:
    if isinstance(value, bool) or not isinstance(value, str):
        raise PanelPayloadError(f"{field} must be an ISO-8601 UTC string")
    text = str.strip(str.__str__(value))
    if text.endswith(("Z", "z")):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise PanelPayloadError(f"{field} is not a valid timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        raise PanelPayloadError(f"{field} must be timezone-aware UTC")
    try:
        return parsed.astimezone(timezone.utc)
    except OverflowError as exc:
        raise PanelPayloadError(
            f"{field} is not a representable UTC instant: {value!r}"
        ) from exc


def _coerce_now(now: Any) -> datetime:
    if isinstance(now, datetime):
        if now.tzinfo is None:
            raise PanelPayloadError("now must be timezone-aware UTC")
        try:
            return datetime.astimezone(now, timezone.utc)
        except OverflowError as exc:
            raise PanelPayloadError("now is not a representable UTC instant") from exc
    return _parse_utc(now, field="now")


def _check_acyclic(container: Any) -> None:
    seen: set[int] = set()

    def walk(node: Any, depth: int) -> None:
        if depth > _MAX_DEPTH:
            raise PanelPayloadError("payload exceeds max depth (possible cycle)")
        if isinstance(node, Mapping):
            if id(node) in seen:
                raise PanelPayloadError("payload contains a cycle")
            seen.add(id(node))
            for child in node.values():
                walk(child, depth + 1)
            seen.discard(id(node))
        elif isinstance(node, (list, tuple)):
            if id(node) in seen:
                raise PanelPayloadError("payload contains a cycle")
            seen.add(id(node))
            for child in node:
                walk(child, depth + 1)
            seen.discard(id(node))

    walk(container, 0)


def _sealed_value(record: Mapping[str, Any], field: str, *, where: str) -> Any:
    """Validate and preserve one sealed field when present (fail closed)."""
    if field not in record:
        return None
    value = record[field]
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, (list, tuple)):
        raise PanelPayloadError(f"{where}.{field} must be a sequence")
    if field == "keyframe_labels":
        labels: list[str] = []
        for item in value:
            if not isinstance(item, str):
                raise PanelPayloadError(
                    f"{where}.{field} entries must be non-empty strings"
                )
            plain_label = str.__str__(item)
            if not plain_label:
                raise PanelPayloadError(
                    f"{where}.{field} entries must be non-empty strings"
                )
            labels.append(plain_label)
        return tuple(labels)
    if field == "keyframe_indices":
        indices: list[int] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int):
                raise PanelPayloadError(
                    f"{where}.{field} entries must be non-negative ints"
                )
            plain_index = int.__int__(item)
            if plain_index < 0:
                raise PanelPayloadError(
                    f"{where}.{field} entries must be non-negative ints"
                )
            indices.append(plain_index)
        return tuple(indices)
    numbers: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise PanelPayloadError(f"{where}.{field} entries must be numbers")
        number = _finite_float(item, where=f"{where}.{field}")
        if number < 0:
            raise PanelPayloadError(f"{where}.{field} entries must be non-negative")
        numbers.append(number)
    return tuple(numbers)


def _sealed_fields(record: Mapping[str, Any], *, where: str) -> dict[str, Any]:
    return {field: _sealed_value(record, field, where=where) for field in SEALED_FIELDS}


def _check_floor(stamp: datetime, *, field: str) -> None:
    if stamp < MIN_GENERATED_AT_UTC:
        raise PanelPayloadError(
            f"{field} {stamp.isoformat()} is before the 2000-01-01 floor"
        )


def _validate_tile_metrics_v2(payload: Mapping[str, Any], *, now: datetime) -> None:
    try:
        bound = now + timedelta(seconds=MAX_CLOCK_SKEW_S)
    except OverflowError as exc:
        raise PanelPayloadError(
            f"now is too close to the datetime maximum for the "
            f"{MAX_CLOCK_SKEW_S}s skew bound"
        ) from exc
    _sealed_fields(payload, where="payload")
    top = _parse_utc(payload.get("generated_at_utc"), field="generated_at_utc")
    _check_floor(top, field="generated_at_utc")
    if top > bound:
        raise PanelPayloadError(
            f"generated_at_utc {top.isoformat()} exceeds now+{MAX_CLOCK_SKEW_S}s skew bound"
        )
    tiles = payload.get("tiles")
    if not isinstance(tiles, (list, tuple)):
        raise PanelPayloadError("tiles must be a sequence")
    if not tiles:
        raise PanelPayloadError("schema v2 requires at least one tile")
    previous: datetime | None = None
    for index, tile in enumerate(tiles):
        if isinstance(tile, bool) or not isinstance(tile, Mapping):
            raise PanelPayloadError(f"tiles[{index}] must be a mapping")
        tile_id = tile.get("id")
        if not isinstance(tile_id, str) or not str.__str__(tile_id):
            raise PanelPayloadError(f"tiles[{index}].id must be a non-empty string")
        if "metric" not in tile:
            raise PanelPayloadError(f"tiles[{index}].metric is required in schema v2")
        metric = tile["metric"]
        if isinstance(metric, bool) or not isinstance(metric, (int, float)):
            raise PanelPayloadError(f"tiles[{index}].metric must be a number")
        _finite_float(metric, where=f"tiles[{index}].metric")
        _sealed_fields(tile, where=f"tiles[{index}]")
        if "generated_at_utc" not in tile:
            raise PanelPayloadError(
                f"tiles[{index}].generated_at_utc is required in schema v2"
            )
        stamp = _parse_utc(
            tile["generated_at_utc"], field=f"tiles[{index}].generated_at_utc"
        )
        _check_floor(stamp, field=f"tiles[{index}].generated_at_utc")
        if stamp > bound:
            raise PanelPayloadError(
                f"tiles[{index}].generated_at_utc exceeds now+{MAX_CLOCK_SKEW_S}s skew bound"
            )
        if previous is not None and stamp < previous:
            raise PanelPayloadError(
                f"non-monotonic tile timestamps at tiles[{index}]: "
                f"{stamp.isoformat()} < {previous.isoformat()}"
            )
        previous = stamp


def _plain_stamp(value: Any) -> str | None:
    """Return *value* as a built-in str, or None when it is not a string."""
    return str.__str__(value) if isinstance(value, str) else None


def _plain_tile_id(tile: Mapping[str, Any], index: int) -> str:
    """Return the tile id as a built-in str ("" when a v1 tile has none).

    Non-string ids are refused rather than coerced through arbitrary
    ``__str__`` code, so forged objects cannot leak foreign exceptions.
    """
    raw = tile.get("id", "")
    if isinstance(raw, str):
        return str.__str__(raw)
    raise PanelPayloadError(f"tiles[{index}].id must be a string")


def _tile_record(tile: Mapping[str, Any], index: int) -> TileRecord:
    metric = tile.get("metric")
    metric_value = (
        None
        if isinstance(metric, bool) or not isinstance(metric, (int, float))
        else _finite_float(metric, where="tile metric")
    )
    sealed = _sealed_fields(tile, where="tile")
    return TileRecord(
        tile_id=_plain_tile_id(tile, index),
        generated_at_utc=_plain_stamp(tile.get("generated_at_utc")),
        metric=metric_value,
        keyframe_labels=sealed["keyframe_labels"],
        keyframe_indices=sealed["keyframe_indices"],
        tile_pixel_stds=sealed["tile_pixel_stds"],
        adjacent_tile_l1_deltas=sealed["adjacent_tile_l1_deltas"],
    )


def load_panel_payload(payload: Any, *, now: Any) -> PanelPayload:
    """Validate *payload* against its declared schema version.

    Pre: *payload* is a Mapping; *now* is aware UTC (str or datetime).
    Post: returns an immutable PanelPayload with schema preserved.
    """
    if isinstance(payload, bool) or not isinstance(payload, Mapping):
        raise PanelPayloadError("payload must be a mapping")
    _check_acyclic(payload)
    version_raw = payload.get("schema_version")
    if isinstance(version_raw, bool) or not isinstance(version_raw, int):
        raise PanelPayloadError("schema_version must be int 1 or 2")
    version = int.__int__(version_raw)
    if version not in (1, 2):
        raise PanelPayloadError("schema_version must be int 1 or 2")
    moment = _coerce_now(now)
    tiles_raw = payload.get("tiles", ())
    if not isinstance(tiles_raw, (list, tuple)):
        raise PanelPayloadError("tiles must be a sequence")
    tiles: list[TileRecord] = []
    for index, tile in enumerate(tiles_raw):
        if isinstance(tile, bool) or not isinstance(tile, Mapping):
            raise PanelPayloadError("each tile must be a mapping")
        tiles.append(_tile_record(tile, index))
    if version == 2:
        _validate_tile_metrics_v2(payload, now=moment)
    generated = payload.get("generated_at_utc")
    top_sealed = _sealed_fields(payload, where="payload")
    record = PanelPayload(
        schema_version=int(version),
        generated_at_utc=_plain_stamp(generated),
        tiles=tuple(tiles),
        keyframe_labels=top_sealed["keyframe_labels"],
        keyframe_indices=top_sealed["keyframe_indices"],
        tile_pixel_stds=top_sealed["tile_pixel_stds"],
        adjacent_tile_l1_deltas=top_sealed["adjacent_tile_l1_deltas"],
    )
    return PanelPayload(
        schema_version=record.schema_version,
        generated_at_utc=record.generated_at_utc,
        tiles=record.tiles,
        keyframe_labels=record.keyframe_labels,
        keyframe_indices=record.keyframe_indices,
        tile_pixel_stds=record.tile_pixel_stds,
        adjacent_tile_l1_deltas=record.adjacent_tile_l1_deltas,
        digest=_panel_digest(record),
    )


def _payload_digest(payload: Mapping[str, Any]) -> str:
    try:
        canonical = json.dumps(payload, sort_keys=True, default=str)
    except (TypeError, ValueError) as exc:
        raise PanelPayloadError(
            "payload is not canonically serialisable for digest"
        ) from exc
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _canonical_stamp(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        return _parse_utc(value, field="generated_at_utc").isoformat()
    except PanelPayloadError:
        return value  # schema v1 does not constrain the stamp


def _sealed_list(value: Any) -> list[Any] | None:
    return None if value is None else list(value)


def _panel_digest(panel: PanelPayload) -> str:
    """SHA-256 over the canonical validated record (the seal)."""
    canonical: dict[str, Any] = {
        "schema_version": panel.schema_version,
        "generated_at_utc": _canonical_stamp(panel.generated_at_utc),
        "keyframe_labels": _sealed_list(panel.keyframe_labels),
        "keyframe_indices": _sealed_list(panel.keyframe_indices),
        "tile_pixel_stds": _sealed_list(panel.tile_pixel_stds),
        "adjacent_tile_l1_deltas": _sealed_list(panel.adjacent_tile_l1_deltas),
        "tiles": [
            {
                "id": tile.tile_id,
                "generated_at_utc": _canonical_stamp(tile.generated_at_utc),
                "metric": tile.metric,
                "keyframe_labels": _sealed_list(tile.keyframe_labels),
                "keyframe_indices": _sealed_list(tile.keyframe_indices),
                "tile_pixel_stds": _sealed_list(tile.tile_pixel_stds),
                "adjacent_tile_l1_deltas": _sealed_list(tile.adjacent_tile_l1_deltas),
            }
            for tile in panel.tiles
        ],
    }
    return _payload_digest(canonical)


def _sealed_tuple_valid(value: Any, field: str) -> bool:
    if value is None:
        return True
    if not isinstance(value, tuple):
        return False
    try:
        _sealed_value({field: value}, field, where="panel")
    except PanelPayloadError:
        return False
    return True


def _is_plain(value: Any) -> bool:
    """True for exact built-in leaves, or an exact tuple of them.

    Subclasses are refused because their overridden methods could run
    forged code (and raise anything) while the record is re-validated.
    """
    if type(value) is tuple:
        return all(type(item) in _PLAIN_LEAF_TYPES for item in value)
    return value is None or type(value) in _PLAIN_LEAF_TYPES


def _is_plain_record(panel: Any) -> bool:
    """True when *panel* holds only exact record and built-in types."""
    if type(panel) is not PanelPayload or type(panel.tiles) is not tuple:
        return False
    if any(type(tile) is not TileRecord for tile in panel.tiles):
        return False
    own = [getattr(panel, f.name) for f in fields(PanelPayload) if f.name != "tiles"]
    nested = [getattr(tile, f.name) for tile in panel.tiles for f in fields(TileRecord)]
    return all(_is_plain(value) for value in (*own, *nested))


def _v2_rules_hold(panel: PanelPayload) -> bool:
    """Re-check the rules only schema v2 adds, except the clock-skew bound.

    The skew bound needs the load-time ``now``, which the record does not hold.
    """
    if not panel.tiles:
        return False
    if any(not tile.tile_id or tile.metric is None for tile in panel.tiles):
        return False
    field = "generated_at_utc"
    try:
        _check_floor(_parse_utc(panel.generated_at_utc, field=field), field=field)
        stamps = [
            _parse_utc(tile.generated_at_utc, field=field) for tile in panel.tiles
        ]
        for stamp in stamps:
            _check_floor(stamp, field=field)
    except PanelPayloadError:
        return False
    return stamps == sorted(stamps)


def _panel_fields_valid(panel: PanelPayload) -> bool:
    """Re-check the loader contract on *panel*'s fields (fail closed).

    Pre: *panel* passed ``_is_plain_record``.
    """
    version = panel.schema_version
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version not in (1, 2)
    ):
        return False
    if not isinstance(panel.digest, str) or not panel.digest:
        return False
    holders: list[Any] = [panel, *panel.tiles]
    for holder in holders:
        if not all(
            _sealed_tuple_valid(getattr(holder, field), field)
            for field in SEALED_FIELDS
        ):
            return False
    for tile in panel.tiles:
        if not isinstance(tile.tile_id, str):
            return False
        metric = tile.metric
        if metric is not None:
            if isinstance(metric, bool) or not isinstance(metric, (int, float)):
                return False
            try:
                _finite_float(metric, where="tile metric")
            except PanelPayloadError:
                return False
    for holder in holders:
        stamp = holder.generated_at_utc
        if stamp is not None and not isinstance(stamp, str):
            return False
    return version == 1 or _v2_rules_hold(panel)


def verify_panel_seal(panel: PanelPayload) -> bool:
    """Recompute the seal from *panel*'s validated fields and compare.

    Fail closed: a forged or malformed record (wrong tile types, missing
    attributes, unrepresentable values) returns False instead of raising.
    Only exact built-in types are read, so forged subclasses never execute.
    """
    try:
        if not _is_plain_record(panel) or not _panel_fields_valid(panel):
            return False
        return _panel_digest(panel) == panel.digest
    except (AttributeError, OverflowError, TypeError, ValueError):
        return False


def load_panel_batch(
    payloads: Sequence[Any], *, now: Any, require_unique: bool = False
) -> tuple[PanelPayload, ...]:
    """Load a batch; when *require_unique*, replayed payloads are rejected.

    Replay means the same recomputed payload digest, with timestamps
    compared as UTC instants, seen twice in one batch. Single-payload load never rejects
    a replayed-but-valid timestamp (no cross-process replay store).
    """
    if isinstance(payloads, (str, Mapping)) or not isinstance(payloads, Sequence):
        raise PanelPayloadError("payloads must be a sequence")
    loaded: list[PanelPayload] = []
    seen: set[str] = set()
    for payload in payloads:
        result = load_panel_payload(payload, now=now)
        if require_unique:
            _payload_digest(payload)  # non-canonical payloads fail closed
            key = result.digest
            if key in seen:
                raise PanelPayloadError(
                    "duplicate/replay payload in batch: generated_at_utc+digest"
                )
            seen.add(key)
        loaded.append(result)
    return tuple(loaded)
