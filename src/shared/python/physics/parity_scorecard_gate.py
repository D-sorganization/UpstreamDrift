"""Parity scorecard gate (UD#15794 B5/B6): float64, right-handed Z-up, g=-g0 z.

Tolerance registry, CODEOWNERS protection, and a digest-stamped schema-v2 table.
"""

from __future__ import annotations

import datetime as _dt
import fnmatch
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.shared.python.core.physics_constants import GRAVITY_M_S2

SCORECARD_ENGINES = ("mujoco", "drake", "pinocchio", "opensim", "myosuite", "simscape")
FRAME_ID = "z_up_rh"
GRAVITY_Z_UP = (0.0, 0.0, -float(GRAVITY_M_S2))
GRAVITY_ATOL = 1.0e-12
_SI_BASE = ("1", "m", "rad", "s", "kg", "N", "N*m", "J", "W")
SI_UNIT_TAGS = frozenset(_SI_BASE + ("m/s", "rad/s", "m/s^2", "rad/s^2"))
PROTECTED_PATHS = (
    "src/config/parity_tolerances.yaml",
    "src/config/engine_capability_matrix.json",
)
_STATUSES = ("supported", "partial", "unsupported")
_BOUNDS = ("atol", "rtol", "baseline_atol", "baseline_rtol")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_OWNER = re.compile(r"@[A-Za-z0-9][\w.-]*(/[\w.-]+)?")


class ParityScorecardError(ValueError):
    """Base class for every scorecard-gate failure."""


class ToleranceRegistryContractError(ParityScorecardError):
    """The registry breaks its frame, gravity, unit or bound contract."""


class ToleranceWideningError(ParityScorecardError):
    """A tolerance exceeds its baseline ceiling without a complete waiver."""


class ExpiredToleranceWaiverError(ParityScorecardError):
    """A widening waiver has expired at the reference date."""


class MissingCodeownersProtectionError(ParityScorecardError):
    """A protected parity config file has no owning CODEOWNERS rule."""


class DanglingToleranceRefError(ParityScorecardError):
    """A supported or partial cell names no live tolerance key."""


class ScorecardSchemaError(ParityScorecardError):
    """The capability matrix or scorecard has the wrong shape or schema."""


class StaleScorecardDriftError(ParityScorecardError):
    """A committed scorecard differs from the one its inputs regenerate."""


@dataclass(frozen=True)
class ToleranceEntry:
    """One validated tolerance: SI unit tag and float64 bounds."""

    unit: str
    atol: float
    rtol: float
    baseline_atol: float
    baseline_rtol: float


def _real(name: str, value: object) -> float:
    """Return ``value`` as a finite float64; reject bool, NaN and inf first."""
    if isinstance(value, (bool, np.bool_)):
        raise ToleranceRegistryContractError(f"{name} must be real, not bool")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ToleranceRegistryContractError(f"{name} must be a real number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ToleranceRegistryContractError(f"{name} is outside float64") from exc
    if not math.isfinite(number):
        raise ToleranceRegistryContractError(f"{name} must be finite")
    return number


def _utc_date(name: str, value: object, error: type[ParityScorecardError]) -> _dt.date:
    if not isinstance(value, str) or _ISO_DATE.fullmatch(value) is None:
        raise error(f"{name} must be a YYYY-MM-DD UTC date")
    try:
        return _dt.date.fromisoformat(value)
    except ValueError as exc:
        raise error(f"{name} is not a calendar date: {value}") from exc


def _check_frame(registry: Mapping[str, Any]) -> None:
    if registry.get("frame_id") != FRAME_ID:
        raise ToleranceRegistryContractError(f"frame_id must be {FRAME_ID!r}")
    gravity = registry.get("gravity_m_s2")
    if not isinstance(gravity, (list, tuple)) or len(gravity) != 3:
        raise ToleranceRegistryContractError("gravity_m_s2 needs three components")
    for axis, want in enumerate(GRAVITY_Z_UP):
        if abs(_real(f"gravity_m_s2[{axis}]", gravity[axis]) - want) > GRAVITY_ATOL:
            raise ToleranceRegistryContractError(f"gravity must be {GRAVITY_Z_UP}")


def _check_waiver(key: str, waiver: object, reference: _dt.date) -> None:
    if not isinstance(waiver, Mapping):
        raise ToleranceWideningError(f"{key} exceeds its baseline without a waiver")
    issue = waiver.get("waiver_issue")
    if isinstance(issue, bool) or not isinstance(issue, int) or issue <= 0:
        raise ToleranceWideningError(f"{key} waiver needs a positive waiver_issue")
    owner = waiver.get("approved_by_codeowner")
    if not isinstance(owner, str) or _OWNER.fullmatch(owner) is None:
        raise ToleranceWideningError(f"{key} waiver needs approved_by_codeowner")
    expiry = waiver.get("expires_on_utc")
    expires = _utc_date(f"{key} expires_on_utc", expiry, ToleranceWideningError)
    if reference > expires:
        raise ExpiredToleranceWaiverError(f"{key} waiver expired on {expires}")


def _tolerance(key: str, raw: object, reference: _dt.date) -> ToleranceEntry:
    if not isinstance(raw, Mapping) or raw.get("unit") not in SI_UNIT_TAGS:
        raise ToleranceRegistryContractError(f"{key} needs an SI unit tag")
    b = {name: _real(f"{key}.{name}", raw.get(name)) for name in _BOUNDS}
    if not (b["atol"] > 0.0 and b["baseline_atol"] > 0.0):
        raise ToleranceRegistryContractError(f"{key} atol bounds must be > 0")
    if not (b["rtol"] >= 0.0 and b["baseline_rtol"] >= 0.0):
        raise ToleranceRegistryContractError(f"{key} rtol bounds must be >= 0")
    if b["atol"] > b["baseline_atol"] or b["rtol"] > b["baseline_rtol"]:
        _check_waiver(key, raw.get("waiver"), reference)
    return ToleranceEntry(unit=str(raw["unit"]), **b)


def validate_tolerance_registry(
    registry: Mapping[str, Any], *, reference_date_utc: str
) -> dict[str, ToleranceEntry]:
    """Return live entries; raise a ParityScorecardError subclass on breach."""
    if not isinstance(registry, Mapping):
        raise ToleranceRegistryContractError("registry must be a mapping")
    err = ToleranceRegistryContractError
    reference = _utc_date("reference_date_utc", reference_date_utc, err)
    _check_frame(registry)
    tolerances = registry.get("tolerances")
    if not isinstance(tolerances, Mapping) or not tolerances:
        raise ToleranceRegistryContractError("tolerances must be a non-empty mapping")
    return {str(k): _tolerance(str(k), v, reference) for k, v in tolerances.items()}


def _codeowners_matches(pattern: str, path: str) -> bool:
    """Match one CODEOWNERS pattern against a repository-relative path."""
    body = pattern.removeprefix("/")
    anchored = pattern.startswith("/") or "/" in body.rstrip("/")
    if body.endswith("/"):
        return path.startswith(body) if anchored else f"/{body}" in f"/{path}"
    if anchored:
        return fnmatch.fnmatchcase(path, body) or path.startswith(f"{body}/")
    return any(fnmatch.fnmatchcase(part, body) for part in path.split("/"))


def verify_codeowners_protection(
    codeowners_path: Path, protected_paths: Sequence[str] = PROTECTED_PATHS
) -> dict[str, tuple[str, ...]]:
    """Return each protected path's owners (last matching rule wins)."""
    rules: list[tuple[str, tuple[str, ...]]] = []
    for line in Path(codeowners_path).read_text(encoding="utf-8").splitlines():
        tokens = line.split("#", 1)[0].split()
        if tokens:
            owners = tuple(t for t in tokens[1:] if _OWNER.fullmatch(t))
            rules.append((tokens[0], owners))
    found: dict[str, tuple[str, ...]] = {}
    for path in protected_paths:
        hits = [owners for pat, owners in rules if _codeowners_matches(pat, path)]
        if not hits or not hits[-1]:
            raise MissingCodeownersProtectionError(f"no CODEOWNERS owner for {path}")
        found[path] = hits[-1]
    return found


def _status(where: str, cell: object, live: Mapping[str, Any]) -> str:
    if not isinstance(cell, Mapping) or cell.get("status") not in _STATUSES:
        raise ScorecardSchemaError(f"{where} needs a status in {_STATUSES}")
    status = str(cell["status"])
    if status != "unsupported" and cell.get("tolerance_key") not in live:
        raise DanglingToleranceRefError(f"{where} is {status} with no live key")
    return status


def build_parity_scorecard(
    matrix: Mapping[str, Any], live_tolerances: Mapping[str, ToleranceEntry]
) -> dict[str, Any]:
    """Build the scorecard; coverage = supported / total_capabilities."""
    if not isinstance(matrix, Mapping) or matrix.get("schema_version") != "2":
        raise ScorecardSchemaError('capability matrix schema_version must be "2"')
    capabilities = matrix.get("capabilities")
    if not isinstance(capabilities, Mapping) or not capabilities:
        raise ScorecardSchemaError("capabilities must be a non-empty mapping")
    cells: dict[str, dict[str, str]] = {}
    live = live_tolerances
    for name in sorted(capabilities):
        row = capabilities[name]
        if not isinstance(row, Mapping) or set(row) != set(SCORECARD_ENGINES):
            raise ScorecardSchemaError(f"{name} must list exactly {SCORECARD_ENGINES}")
        cells[str(name)] = {e: _status(f"{name}/{e}", row[e], live) for e in row}
    total = np.float64(len(cells))
    coverage = {}
    for e in SCORECARD_ENGINES:
        supported = np.float64(sum(r[e] == "supported" for r in cells.values()))
        coverage[e] = float(supported / total)
    card: dict[str, Any] = {"schema_version": "2", "cells": cells}
    return {**card, "engines": list(SCORECARD_ENGINES), "coverage": coverage}


def _normalized(value: Any) -> Any:
    if isinstance(value, float):
        return value + 0.0  # folds -0.0 into 0.0
    if isinstance(value, Mapping):
        return {str(k): _normalized(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalized(v) for v in value]
    return value


def scorecard_sha256(scorecard: Mapping[str, Any]) -> str:
    """SHA-256 of RFC 8259 JSON: sorted keys, no NaN/inf, -0.0 as 0.0."""
    try:
        text = json.dumps(_normalized(scorecard), sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ScorecardSchemaError(f"scorecard is not canonical JSON: {exc}") from exc
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render_scorecard_markdown(scorecard: Mapping[str, Any]) -> str:
    """Render a deterministic Markdown table headed by its SHA-256 comment."""
    digest = scorecard_sha256(scorecard)
    engines = list(scorecard["engines"])
    lines = [
        f"<!-- scorecard_sha256: {digest} -->",
        "| Capability | " + " | ".join(engines) + " |",
        "| --- |" + " --- |" * len(engines),
    ]
    for name in sorted(scorecard["cells"]):
        row = scorecard["cells"][name]
        lines.append(f"| {name} | " + " | ".join(row[e] for e in engines) + " |")
    cov = _normalized(scorecard["coverage"])
    lines.append("| coverage | " + " | ".join(f"{cov[e]:.6f}" for e in engines) + " |")
    return "\n".join(lines) + "\n"


def verify_scorecard_freshness(committed: str, scorecard: Mapping[str, Any]) -> None:
    """Raise StaleScorecardDriftError unless ``committed`` is byte-identical."""
    expected = render_scorecard_markdown(scorecard).encode("utf-8")
    if committed.encode("utf-8") != expected:
        raise StaleScorecardDriftError("committed scorecard differs from its inputs")
