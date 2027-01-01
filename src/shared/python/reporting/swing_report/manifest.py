"""Capture manifest v1 (#17823), independent of engine output permissions."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
import json
import math
from types import MappingProxyType
from typing import Any

from jsonschema import Draft202012Validator

from .validator import SCHEMA_PATH, SwingReportContractError, Violation

# Far deeper than any valid manifest.
_MAX_DEPTH = 32


@cache
def _validator() -> Draft202012Validator:
    path = SCHEMA_PATH.with_name("swing-report-manifest-v1.json")
    schema = json.loads(path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    return value


def _export(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _export(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return list(map(_export, value))
    return value


@dataclass(frozen=True, slots=True)
class SwingReportManifest:
    """Immutable snapshot of a validated capture. Times are in milliseconds."""

    schema_version: str
    handedness: str
    signs: Mapping[str, tuple[int, int]]
    clock: Mapping[str, Any]
    events: Mapping[str, Mapping[str, Any]]
    conventions: Mapping[str, Any]
    shaft: Mapping[str, Any]
    metrics: Mapping[str, Mapping[str, Any]]

    def __init__(self, /, **doc: Any) -> None:
        _check_json(doc)
        error = next(_validator().iter_errors(doc), None)
        if error:
            raise SwingReportContractError(
                [Violation("SCHEMA", error.json_path, error.message)]
            )
        _check_capture(doc)
        for key, value in doc.items():
            object.__setattr__(self, key, _freeze(value))

    def to_dict(self) -> dict[str, Any]:
        """Return an independent JSON document."""
        return {key: _export(getattr(self, key)) for key in self.__slots__}


def _require(condition: bool, path: str, message: str) -> None:
    if not condition:
        raise SwingReportContractError([Violation("MANIFEST", path, message)])


def _check_json(node: Any, path: str = "$", depth: int = 0) -> None:
    """Reject Python extensions to JSON before schema comparisons or arithmetic.

    Also bounds the nesting, so the recursive checks that follow cannot overflow.
    """
    _require(depth <= _MAX_DEPTH, "$", "nested too deeply")
    if type(node) is dict:
        for key, value in node.items():
            _require(type(key) is str, path, "expected a string key")
            _check_json(value, f"{path}/{key}", depth + 1)
    elif type(node) is list:
        for i, item in enumerate(node):
            _check_json(item, f"{path}/{i}", depth + 1)
    elif type(node) is not str:
        try:
            finite = type(node) in (int, float) and math.isfinite(node)
        except OverflowError:
            finite = False
        _require(finite, path, "expected a finite number")


def _check_channel(channel: dict[str, Any], path: str, events: Any) -> None:
    if "event" in channel:
        _require(channel["event"] in events, path, "unknown event")
    if "value" in channel:
        lo, hi = channel["bounds"]
        _require(lo <= channel["value"] <= hi, path, "estimate outside bounds")


def validate_metrics(metrics: Any, events: Any) -> None:
    """Check a metric table by the manifest's own rules, outside a manifest.

    ``events`` is the collection of event names a channel may refer to.

    Raises:
        SwingReportContractError: For the first channel that breaks a rule.
    """
    _check_json(metrics)
    table = _validator().evolve(schema={"$ref": "#/properties/metrics"})
    error = next(table.iter_errors(metrics), None)
    if error:
        raise SwingReportContractError(
            [Violation("SCHEMA", error.json_path, error.message)]
        )
    for name, channel in metrics.items():
        _check_channel(channel, f"metrics/{name}", events)


def _check_capture(doc: dict[str, Any]) -> None:
    events = doc["events"]
    _require(
        len({k.casefold() for k in events}) == len(events),
        "events",
        "ambiguous event names",
    )
    address, top, p6, impact = (
        events[key]["elapsed_ms"] for key in ("Address", "Top", "P6", "Impact")
    )
    _require(
        address < top < p6 < impact, "events", "expected Address < Top < P6 < Impact"
    )
    _require(
        doc["clock"]["impact_offset_ms"] == -impact,
        "clock",
        "Impact must align to zero",
    )
    plane = doc["conventions"]["plane"]
    start, end = plane["window_ms"]
    _require(
        0 <= start < end, "plane/window_ms", "expected an increasing capture window"
    )
    _require(
        math.isclose(math.hypot(*plane["normal"]), 1),
        "plane/normal",
        "expected a unit normal",
    )
    for section in ("metrics", "shaft"):
        for name, channel in doc[section].items():
            if not isinstance(channel, dict):
                continue
            _check_channel(channel, f"{section}/{name}", events)


def validate_manifest(doc: Any) -> SwingReportManifest:
    """Validate a JSON capture or raise SwingReportContractError before use."""
    _require(
        type(doc) is dict and all(type(k) is str for k in doc),
        "$",
        "expected a JSON object",
    )
    return SwingReportManifest(**doc)
