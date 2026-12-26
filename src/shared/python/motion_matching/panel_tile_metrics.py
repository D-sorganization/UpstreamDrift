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
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

MAX_CLOCK_SKEW_S = 300
_MAX_DEPTH = 8


class PanelPayloadError(ValueError):
    """Raised for every panel payload contract violation."""


@dataclass(frozen=True)
class TileRecord:
    tile_id: str
    generated_at_utc: str | None
    metric: float | None


@dataclass(frozen=True)
class PanelPayload:
    schema_version: int
    generated_at_utc: str | None
    tiles: tuple[TileRecord, ...]


def _finite_float(value: int | float, *, where: str) -> float:
    """Return *value* as a float or raise the module's typed error.

    Ints beyond float range would raise OverflowError from float(), and
    NaN/inf fail isfinite; both are contract violations, not crashes.
    """
    try:
        number = float(value)
    except OverflowError as exc:
        raise PanelPayloadError(f"{where} is out of float range") from exc
    if not math.isfinite(number):
        raise PanelPayloadError(f"{where} must be finite")
    return number


def _parse_utc(value: Any, *, field: str) -> datetime:
    if isinstance(value, bool) or not isinstance(value, str):
        raise PanelPayloadError(f"{field} must be an ISO-8601 UTC string")
    text = value.strip()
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
            return now.astimezone(timezone.utc)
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


def _validate_tile_metrics_v2(payload: Mapping[str, Any], *, now: datetime) -> None:
    try:
        bound = now + timedelta(seconds=MAX_CLOCK_SKEW_S)
    except OverflowError as exc:
        raise PanelPayloadError(
            f"now is too close to the datetime maximum for the "
            f"{MAX_CLOCK_SKEW_S}s skew bound"
        ) from exc
    top = _parse_utc(payload.get("generated_at_utc"), field="generated_at_utc")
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
        if not isinstance(tile_id, str) or not tile_id:
            raise PanelPayloadError(f"tiles[{index}].id must be a non-empty string")
        if "metric" not in tile:
            raise PanelPayloadError(f"tiles[{index}].metric is required in schema v2")
        metric = tile["metric"]
        if isinstance(metric, bool) or not isinstance(metric, (int, float)):
            raise PanelPayloadError(f"tiles[{index}].metric must be a number")
        _finite_float(metric, where=f"tiles[{index}].metric")
        if "generated_at_utc" not in tile:
            raise PanelPayloadError(
                f"tiles[{index}].generated_at_utc is required in schema v2"
            )
        stamp = _parse_utc(
            tile["generated_at_utc"], field=f"tiles[{index}].generated_at_utc"
        )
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


def _tile_record(tile: Mapping[str, Any]) -> TileRecord:
    metric = tile.get("metric")
    metric_value = (
        None
        if isinstance(metric, bool) or not isinstance(metric, (int, float))
        else _finite_float(metric, where="tile metric")
    )
    return TileRecord(
        tile_id=str(tile.get("id", "")),
        generated_at_utc=tile.get("generated_at_utc")
        if isinstance(tile.get("generated_at_utc"), str)
        else None,
        metric=metric_value,
    )


def load_panel_payload(payload: Any, *, now: Any) -> PanelPayload:
    """Validate *payload* against its declared schema version.

    Pre: *payload* is a Mapping; *now* is aware UTC (str or datetime).
    Post: returns an immutable PanelPayload with schema preserved.
    """
    if isinstance(payload, bool) or not isinstance(payload, Mapping):
        raise PanelPayloadError("payload must be a mapping")
    _check_acyclic(payload)
    version = payload.get("schema_version")
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version not in (1, 2)
    ):
        raise PanelPayloadError("schema_version must be int 1 or 2")
    moment = _coerce_now(now)
    tiles_raw = payload.get("tiles", ())
    if not isinstance(tiles_raw, (list, tuple)):
        raise PanelPayloadError("tiles must be a sequence")
    tiles: list[TileRecord] = []
    for tile in tiles_raw:
        if isinstance(tile, bool) or not isinstance(tile, Mapping):
            raise PanelPayloadError("each tile must be a mapping")
        tiles.append(_tile_record(tile))
    if version == 2:
        _validate_tile_metrics_v2(payload, now=moment)
    generated = payload.get("generated_at_utc")
    return PanelPayload(
        schema_version=version,
        generated_at_utc=generated if isinstance(generated, str) else None,
        tiles=tuple(tiles),
    )


def _payload_digest(payload: Mapping[str, Any]) -> str:
    try:
        canonical = json.dumps(payload, sort_keys=True, default=str)
    except (TypeError, ValueError) as exc:
        raise PanelPayloadError(
            "payload is not canonically serialisable for digest"
        ) from exc
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _with_utc_instant(record: Mapping[str, Any]) -> dict[Any, Any]:
    """Copy *record* with a parseable ``generated_at_utc`` spelled canonically."""
    normalized = dict(record)
    try:
        stamp = _parse_utc(record.get("generated_at_utc"), field="generated_at_utc")
    except PanelPayloadError:
        return normalized  # schema v1 does not constrain the stamp
    normalized["generated_at_utc"] = stamp.isoformat()
    return normalized


def _replay_key(payload: Mapping[str, Any]) -> str:
    """Digest *payload* so that respelling an instant does not hide a replay."""
    canonical = _with_utc_instant(payload)
    if "tiles" in canonical:
        canonical["tiles"] = [_with_utc_instant(tile) for tile in canonical["tiles"]]
    return _payload_digest(canonical)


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
            key = _replay_key(payload)
            if key in seen:
                raise PanelPayloadError(
                    "duplicate/replay payload in batch: generated_at_utc+digest"
                )
            seen.add(key)
        loaded.append(result)
    return tuple(loaded)
