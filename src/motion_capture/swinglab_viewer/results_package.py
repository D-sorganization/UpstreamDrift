"""Versioned SwingLab kinetics results package schema and engine exporter (#18540).

One JSON file (``replay_json.py`` precedent); gaps are ``null``. Provenance
classes: recorded->Recorded, derived-exact->Calculated (stored filter, no
model), model-fit->Estimated (named body model). Torque, power, GRF and
ZTCF/ZVCF are always model-fit; ZTCF/ZVCF are ``non_additive``. Quality flags
and gap-fill status (with its legend) are a separate axis. Unknown major
schemas are refused. ``content_hash`` is SHA-256 of canonical JSON (sorted
keys, compact UTF-8) with every number as ``f64:`` plus its big-endian
IEEE-754 double in 16 lower-case hex digits.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import struct
from collections.abc import Mapping, Sequence
from typing import Any

SCHEMA_NAME = "swinglab-results"
SCHEMA_VERSION = "1.0.0"
SCHEMA = f"{SCHEMA_NAME}/{SCHEMA_VERSION}"
PROVENANCE_LABELS = {
    "recorded": "Recorded",
    "derived-exact": "Calculated",
    "model-fit": "Estimated",
}
QUALITY_FLAGS = ("PRIOR_DRIVEN", "CONSTRAINED", "UNOBSERVABLE")
STATUS_LEGEND = {0: "tracked", 1: "gap-filled", 2: "unfilled short gap", 3: "dropout"}
LEGEND_JSON = {str(code): label for code, label in STATUS_LEGEND.items()}
NON_ADDITIVE = frozenset({"ztcf_force", "ztcf_torque", "zvcf_force", "zvcf_torque"})
MODEL_FIT = NON_ADDITIVE | {"joint_torque", "joint_power", "ground_reaction_force"}
COUPLINGS = ("coupled", "free")
HEX64 = re.compile(r"[0-9a-f]{64}")
_SCHEMA_TEXT = re.compile(r"([a-z0-9-]+)/(\d+)\.(\d+)\.(\d+)")
_MAJOR = int(SCHEMA_VERSION.split(".", 1)[0])


class ResultsPackageError(ValueError):
    pass


class UnsupportedSchemaError(ResultsPackageError):
    pass


class MissingInputError(ResultsPackageError):
    pass


def _stated(value: object, what: str) -> str:
    if not isinstance(value, str) or value.strip().lower() in {"", "unknown"}:
        raise MissingInputError(f"Exporter cannot state the {what}")
    return value


def _hex64(value: object, what: str) -> str:
    if not isinstance(value, str) or HEX64.fullmatch(value) is None:
        raise MissingInputError(f"Exporter cannot state the {what}: need 64 hex digits")
    return value


def _numeric(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _norm_model(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ResultsPackageError("model must be an object or null")
    coupling, sha = value.get("coupling"), value.get("sha256")
    if coupling is not None and coupling not in COUPLINGS:
        raise ResultsPackageError(f"coupling must be one of {COUPLINGS} or null")
    out: dict[str, Any] = {"id": _stated(value.get("id"), "model id")}
    out["version"] = _stated(value.get("version"), "model version")
    out["coupling"] = coupling
    out["sha256"] = None if sha is None else _hex64(sha, "model hash")
    return out


def _norm_derivation(prov: str, deriv: object, name: str) -> dict[str, Any] | None:
    if prov != "derived-exact":
        if deriv is not None:
            raise ResultsPackageError(f"{name}: only derived-exact channels derive")
        return None
    if not isinstance(deriv, Mapping) or not isinstance(deriv.get("derivative"), bool):
        raise ResultsPackageError(f"{name}: derived-exact needs bool derivative")
    operation = _stated(deriv.get("operation"), f"operation of {name}")
    filt = deriv.get("filter")
    if not deriv["derivative"]:
        if filt is not None:
            raise ResultsPackageError(f"{name}: smoothing is Estimated")
        return {"operation": operation, "derivative": False, "filter": None}
    if not isinstance(filt, Mapping):
        raise MissingInputError(f"{name}: Exporter cannot state the filter")
    cutoff, order = filt.get("cutoff_hz"), filt.get("order")
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)):
        raise MissingInputError(f"{name}: Exporter cannot state cutoff and order")
    if not 0 < float(cutoff) < math.inf:
        raise MissingInputError(f"{name}: Exporter cannot state cutoff and order")
    if isinstance(order, bool) or not isinstance(order, int) or order < 1:
        raise MissingInputError(f"{name}: Exporter cannot state cutoff and order")
    stored: dict[str, Any] = {"type": _stated(filt.get("type"), "filter type")}
    stored["cutoff_hz"], stored["order"] = float(cutoff), order
    return {"operation": operation, "derivative": True, "filter": stored}


def _check_classification(
    quantity: str, provenance: object, non_additive: object, name: str
) -> str:
    if not isinstance(provenance, str) or provenance not in PROVENANCE_LABELS:
        raise ResultsPackageError(f"{name}: unknown provenance {provenance!r}")
    if quantity in MODEL_FIT and provenance != "model-fit":
        raise ResultsPackageError(f"{name}: {quantity} is Estimated; use model-fit")
    if not isinstance(non_additive, bool) or (
        quantity in NON_ADDITIVE and not non_additive
    ):
        raise ResultsPackageError(f"{name}: {quantity} needs non_additive=True")
    return provenance


def _norm_values(values: object, frames: int, name: str) -> list[float | None]:
    if not isinstance(values, (list, tuple)) or len(values) != frames:
        raise ResultsPackageError(f"{name}: values need {frames} frames")
    out: list[float | None] = []
    for value in values:
        if value is None:
            out.append(None)
        elif not _numeric(value) or math.isinf(float(value)):
            raise ResultsPackageError(f"{name}: values must be finite or null")
        else:
            out.append(None if math.isnan(float(value)) else float(value))
    return out


def _norm_status(status: object, frames: int, name: str) -> list[int] | None:
    if status is None:
        return None
    if not isinstance(status, (list, tuple)) or len(status) != frames:
        raise ResultsPackageError(f"{name}: bad source_status for {frames} frames")
    for code in status:
        if isinstance(code, bool) or not isinstance(code, int):
            raise ResultsPackageError(f"{name}: bad source_status for {frames} frames")
        if code not in STATUS_LEGEND:
            raise ResultsPackageError(f"{name}: bad source_status for {frames} frames")
    return list(status)


def _norm_channel(ch: Mapping[str, Any], frames: int, model: object) -> dict[str, Any]:
    name = _stated(ch.get("name"), "channel name")
    qty = _stated(ch.get("quantity"), f"quantity of {name}")
    desc = _stated(ch.get("definition"), f"definition of {name}")
    non_add = ch.get("non_additive", False)
    prov = _check_classification(qty, ch.get("provenance"), non_add, name)
    stated = _norm_model(ch.get("model"))
    if prov == "model-fit":
        stated = stated or _norm_model(model)
        if stated is None:
            raise MissingInputError(f"{name}: Exporter cannot state the model id")
    elif stated is not None:
        raise ResultsPackageError(f"{name}: only model-fit channels carry a model")
    unit = ch.get("unit")
    flags = list(ch.get("quality_flags") or ())
    bad_unit = unit is not None and (not isinstance(unit, str) or not unit.strip())
    if bad_unit or any(flag not in QUALITY_FLAGS for flag in flags):
        raise ResultsPackageError(f"{name}: bad unit or quality_flags {flags!r}")
    rec = {"name": name, "quantity": qty, "unit": unit, "definition": desc}
    rec.update(
        provenance=prov,
        quality_flags=flags,
        model=stated,
        derivation=_norm_derivation(prov, ch.get("derivation"), name),
        non_additive=non_add,
        source_status=_norm_status(ch.get("source_status"), frames, name),
        values=_norm_values(ch.get("values"), frames, name),
    )
    return rec


def _norm_body(doc: object, default_model: object = None) -> dict[str, Any]:
    """Validate a package body; the content hash is checked by the caller."""
    if not isinstance(doc, Mapping):
        raise ResultsPackageError("results package must be a JSON object")
    eng, clk = doc.get("engine"), doc.get("clock")
    if not isinstance(eng, Mapping) or not isinstance(clk, Mapping):
        raise ResultsPackageError("engine and clock must be objects")
    schema = doc.get("schema")
    match = _SCHEMA_TEXT.fullmatch(schema) if isinstance(schema, str) else None
    if match is None:
        raise ResultsPackageError(f"malformed results schema {schema!r}")
    if match.group(1) != SCHEMA_NAME or int(match.group(2)) != _MAJOR:
        raise UnsupportedSchemaError(f"unsupported schema {schema!r}")
    frames, rate = clk.get("frames"), clk.get("rate_hz")
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise ResultsPackageError("clock.frames must be a positive integer")
    if rate is not None and (not _numeric(rate) or not 0 < float(rate) < math.inf):
        raise ResultsPackageError("clock.rate_hz must be positive or null")
    if doc.get("status_legend") != LEGEND_JSON:
        raise ResultsPackageError("status_legend must match the shared legend")
    channels = doc.get("channels")
    if not isinstance(channels, list) or not channels:
        raise ResultsPackageError("channels must be a non-empty list")
    norm = [_norm_channel(ch, frames, default_model) for ch in channels]
    if len({ch["name"] for ch in norm}) != len(norm):
        raise ResultsPackageError("channel names must be unique")
    out: dict[str, Any] = {"schema": schema, "status_legend": LEGEND_JSON}
    out["engine"] = {"name": _stated(eng.get("name"), "engine name")}
    out["engine"]["version"] = _stated(eng.get("version"), "engine version")
    out["model"] = _norm_model(doc.get("model"))
    out["clock"] = {"frames": frames, "rate_hz": None if rate is None else float(rate)}
    inputs = doc.get("inputs")
    if not isinstance(inputs, list) or not inputs:
        raise MissingInputError("Exporter cannot state the input hash: no inputs")
    entries: list[dict[str, Any]] = []
    for raw in inputs:
        if not isinstance(raw, Mapping):
            raise ResultsPackageError("input records must be objects")
        entry = {"name": _stated(raw.get("name"), "input name")}
        entry["sha256"] = _hex64(raw.get("sha256"), "input hash")
        entries.append(entry)
    out["inputs"] = entries
    out["channels"] = norm
    return out


def _canonical(value: Any) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if _numeric(value):
        return "f64:" + struct.pack(">d", float(value)).hex()
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    raise ResultsPackageError(f"cannot hash {type(value).__name__}")


def compute_content_hash(package: Mapping[str, Any]) -> str:
    """SHA-256 of canonical JSON for the package without ``content_hash``."""
    body = {key: value for key, value in package.items() if key != "content_hash"}
    opts: dict[str, Any] = {
        "sort_keys": True,
        "separators": (",", ":"),
        "ensure_ascii": False,
    }
    canon = json.dumps(_canonical(body), allow_nan=False, **opts)
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def verify_content_hash(package: Mapping[str, Any]) -> bool:
    """True when ``content_hash`` matches; a mismatch never blocks parsing."""
    stored = package.get("content_hash")
    if not isinstance(stored, str) or HEX64.fullmatch(stored) is None:
        return False
    return hmac.compare_digest(stored, compute_content_hash(package))


def parse_results_package(text: str) -> dict[str, Any]:
    """Validate JSON text; refuse an unknown major schema. Hash is advisory."""

    def _reject(token: str) -> Any:
        raise ResultsPackageError(f"invalid JSON number {token}")

    try:
        doc = json.loads(text, parse_constant=_reject)
    except json.JSONDecodeError as error:
        raise ResultsPackageError(f"invalid JSON: {error}") from error
    body = _norm_body(doc)
    stored = doc.get("content_hash")
    if not isinstance(stored, str) or HEX64.fullmatch(stored) is None:
        raise ResultsPackageError("content_hash must be 64 lower-case hex digits")
    return {**body, "content_hash": stored}


def export_results_package(
    *,
    frames: int,
    rate_hz: float | None,
    channels: Sequence[Mapping[str, Any]],
    engine: Mapping[str, Any],
    inputs: Sequence[Mapping[str, Any]],
    model: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a validated package; missing inputs raise MissingInputError."""
    doc = {"schema": SCHEMA, "engine": engine, "model": model, "inputs": list(inputs)}
    doc.update(channels=list(channels), status_legend=LEGEND_JSON)
    doc["clock"] = {"frames": frames, "rate_hz": rate_hz}
    body = _norm_body(doc, default_model=model)
    body["content_hash"] = compute_content_hash(body)
    return body
