"""Sealed intervention manifest for cold open-loop perturbation runs (#16159 slice 4).

Pins the anchor, model hash, zero-gain/zero-reset cold open-loop gate, torque
residual bound, impact-state allowlist (flight outputs are rejected), training-
eligibility gate, and a canonical SHA-256 JSON seal verified in constant time.
The residual tolerance and the allowlist live in
``src/config/perturbation_intervention_manifest.json``, each with its basis.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from .dataset_v1 import EVIDENCE_LEVELS, EvidenceLevel
from .trial_evidence import _require_digest, _require_stable_id

MANIFEST_SCHEMA_ID = "swing-perturbation-intervention-manifest/v1"
SETTINGS_PATH = (
    Path(__file__).resolve().parents[3]
    / "config"
    / "perturbation_intervention_manifest.json"
)
TRAINING_BLOCKED_LEVELS = frozenset({"synthetic", "native_sim"})
# Ceiling for the torque-residual tolerance: above it the cold open-loop gate
# cannot tell a replay from any run, so the loader rejects the setting.
TORQUE_RESIDUAL_TOL_MAX_NM = 1e-6
_COMMIT40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_ALLOWED_KEY_RE = re.compile(r"^[a-z][a-z0-9_]*$")
# A POSIX path is machine-local when it names a known root or has a second
# segment; a lone ``/s`` stays a unit. Home-relative forms, env-var paths, UNC
# paths, drive paths and file URLs are machine-local too.
_POSIX_ROOTS = (
    "Applications|Library|Network|System|Users|Volumes|bin|boot|cores|data|"
    "dev|etc|home|lib|lib64|media|mnt|nix|opt|private|proc|root|run|sbin|snap|"
    "srv|sys|tmp|usr|var|workspace"
)
_POSIX_PATH_END = r"[/\s.,;:)\]}'\"]|$"
_LOCAL_PATH_RE = re.compile(
    r"file://"
    rf"|(?<![\w./])/(?:(?:{_POSIX_ROOTS})(?:{_POSIX_PATH_END})|[A-Za-z0-9_][\w.-]*/)"
    r"|(?<!\w)~[A-Za-z_]*/"
    r"|(?i:\$HOME)\b"
    r"|\$\{?[A-Za-z_][A-Za-z0-9_]*\}?[\\/]"
    r"|%[A-Za-z_][A-Za-z0-9_]*%[\\/]"
    r"|(?i:\$env:)[A-Za-z_][A-Za-z0-9_]*[\\/]"
    r"|\\\\"
    r"|(?<![A-Za-z0-9])[A-Za-z]:[\\/]"
)


class ManifestSettingsError(ValueError):
    """Raised when the intervention-manifest settings file is missing or invalid."""


def _normalize_impact_key(key: str) -> str:
    """Normalize an impact-state key to its canonical snake_case form."""
    return _CAMEL_BOUNDARY.sub("_", key).lower()


def load_manifest_settings(
    path: Path | str | None = None,
) -> tuple[float, frozenset[str]]:
    """Read ``(torque residual tolerance in N*m, allowed impact-state keys)``."""
    if path is None:
        settings_path = SETTINGS_PATH
    elif isinstance(path, str):
        if not path.strip():
            raise ValueError("path must be a non-empty str or Path")
        settings_path = Path(path)
    elif isinstance(path, Path):
        settings_path = path
    else:
        raise TypeError(f"path must be a str or Path, got {path!r}")
    try:
        raw = json.loads(settings_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ManifestSettingsError(
            f"cannot read manifest settings {settings_path}: {exc}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise ManifestSettingsError(
            f"manifest settings {settings_path} is not valid JSON: {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise ManifestSettingsError(
            f"manifest settings {settings_path} must be a JSON object"
        )
    tol_entry = raw.get("torque_residual_tol_nm")
    keys_entry = raw.get("impact_state_allowed_keys")
    if not isinstance(tol_entry, dict) or "value" not in tol_entry:
        raise ManifestSettingsError(
            f"manifest settings {settings_path}: torque_residual_tol_nm must be "
            "an object with a 'value'"
        )
    if not isinstance(keys_entry, dict) or "keys" not in keys_entry:
        raise ManifestSettingsError(
            f"manifest settings {settings_path}: impact_state_allowed_keys must "
            "be an object with 'keys'"
        )
    tol = tol_entry["value"]
    keys = keys_entry["keys"]
    if isinstance(tol, bool) or not isinstance(tol, int | float):
        raise ManifestSettingsError(
            f"manifest settings {settings_path}: torque_residual_tol_nm must be "
            f"a real number, got {tol!r}"
        )
    try:
        tol_f = float(tol)
    except OverflowError as exc:
        raise ManifestSettingsError(
            f"manifest settings {settings_path}: torque_residual_tol_nm overflows "
            "float64"
        ) from exc
    if not (math.isfinite(tol_f) and 0.0 < tol_f <= TORQUE_RESIDUAL_TOL_MAX_NM):
        raise ManifestSettingsError(
            f"manifest settings {settings_path}: torque_residual_tol_nm must be "
            f"finite and in (0, {TORQUE_RESIDUAL_TOL_MAX_NM}], got {tol!r}"
        )
    if not (
        isinstance(keys, list)
        and keys
        and all(
            isinstance(k, str)
            and _ALLOWED_KEY_RE.fullmatch(k) is not None
            and _normalize_impact_key(k) == k
            for k in keys
        )
        and len(set(keys)) == len(keys)
    ):
        raise ManifestSettingsError(
            f"manifest settings {settings_path}: impact_state_allowed_keys must "
            "be unique canonical snake_case strings"
        )
    return tol_f, frozenset(keys)


TORQUE_RESIDUAL_TOL_NM, IMPACT_STATE_ALLOWED_KEYS = load_manifest_settings()


class InterventionManifestError(ValueError):
    """Raised when an intervention manifest violates its contract or seal."""


def _require_no_local_path(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise InterventionManifestError(f"{name} must be a str")
    if _LOCAL_PATH_RE.search(value):
        raise InterventionManifestError(f"{name} must not contain a machine-local path")
    return value


def _require_finite_float(value: object, name: str) -> float:
    """Coerce a finite real (rejecting bool, str, NaN, inf) and normalize -0.0."""
    if isinstance(value, (bool, np.bool_)):
        raise InterventionManifestError(f"{name} must not be a bool")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise InterventionManifestError(f"{name} must be a real number")
    try:
        num = float(value)
    except OverflowError as exc:
        raise InterventionManifestError(f"{name} overflows float64") from exc
    if not math.isfinite(num):
        raise InterventionManifestError(f"{name} must be finite")
    return 0.0 if num == 0.0 else num


def _require_int(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise InterventionManifestError(f"{name} must be an int")
    return int(value)


def _validate_impact_state(impact_state: object) -> tuple[tuple[str, float], ...]:
    if not isinstance(impact_state, Mapping) or not impact_state:
        raise InterventionManifestError("impact_state must be a non-empty mapping")
    items: list[tuple[str, float]] = []
    for raw_key, raw_val in impact_state.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise InterventionManifestError("impact_state keys must be non-empty str")
        if raw_key != raw_key.strip():
            raise InterventionManifestError(
                f"impact_state key {raw_key!r} has leading or trailing whitespace"
            )
        _require_no_local_path(raw_key, f"impact_state[{raw_key!r}]")
        key = _normalize_impact_key(raw_key)
        if key not in IMPACT_STATE_ALLOWED_KEYS:
            raise InterventionManifestError(
                f"impact_state rejects post-impact or non-allowlisted key {raw_key!r}"
            )
        val = _require_finite_float(raw_val, f"impact_state[{key}]")
        items.append((key, val))
    if len({k for k, _ in items}) != len(items):
        raise InterventionManifestError("impact_state keys collide after normalization")
    return tuple(sorted(items, key=lambda pair: pair[0]))


@dataclass(frozen=True)
class InterventionManifest:
    """Frozen, SHA-256-sealed cold open-loop perturbation manifest."""

    schema: str
    manifest_id: str
    anchor_id: str
    anchor_commit: str
    model_hash: str
    evidence_level: EvidenceLevel
    training_eligible: bool
    kp: float
    kd: float
    state_reset_count: int
    torque_residual_nm: float
    impact_state: tuple[tuple[str, float], ...]
    notes: str
    seal_sha256: str


def _validate_manifest(m: InterventionManifest) -> None:
    if m.schema != MANIFEST_SCHEMA_ID:
        raise InterventionManifestError(f"schema must be {MANIFEST_SCHEMA_ID!r}")
    for name, val in (("manifest_id", m.manifest_id), ("anchor_id", m.anchor_id)):
        _require_no_local_path(val, name)
        try:
            _require_stable_id(val, name)
        except ValueError as exc:
            raise InterventionManifestError(str(exc)) from exc
    _require_no_local_path(m.notes, "notes")
    if not isinstance(m.anchor_commit, str) or not _COMMIT40.fullmatch(m.anchor_commit):
        raise InterventionManifestError("anchor_commit must be a 40-char lowercase hex")
    try:
        _require_digest(m.model_hash, "model_hash")
    except ValueError as exc:
        raise InterventionManifestError(str(exc)) from exc
    if not isinstance(m.evidence_level, str) or m.evidence_level not in EVIDENCE_LEVELS:
        raise InterventionManifestError(
            f"evidence_level must be one of {sorted(EVIDENCE_LEVELS)}"
        )
    if type(m.training_eligible) is not bool:
        raise InterventionManifestError("training_eligible must be a bool")
    if m.training_eligible and m.evidence_level in TRAINING_BLOCKED_LEVELS:
        raise InterventionManifestError(
            f"training_eligible cannot be True for evidence_level={m.evidence_level!r}"
        )
    kp = _require_finite_float(m.kp, "kp")
    kd = _require_finite_float(m.kd, "kd")
    resets = _require_int(m.state_reset_count, "state_reset_count")
    if kp != 0.0 or kd != 0.0 or resets != 0:
        raise InterventionManifestError(
            "cold open-loop manifest requires kp=0, kd=0, state_reset_count=0"
        )
    res = _require_finite_float(m.torque_residual_nm, "torque_residual_nm")
    if res < 0.0 or res > TORQUE_RESIDUAL_TOL_NM:
        raise InterventionManifestError(
            f"torque_residual_nm must be in [0, {TORQUE_RESIDUAL_TOL_NM}]"
        )


def _payload_dict(manifest: InterventionManifest) -> dict[str, Any]:
    return {
        "anchor_commit": manifest.anchor_commit,
        "anchor_id": manifest.anchor_id,
        "evidence_level": manifest.evidence_level,
        "impact_state": {
            k: _require_finite_float(v, f"impact_state[{k}]")
            for k, v in manifest.impact_state
        },
        "kd": _require_finite_float(manifest.kd, "kd"),
        "kp": _require_finite_float(manifest.kp, "kp"),
        "manifest_id": manifest.manifest_id,
        "model_hash": manifest.model_hash,
        "notes": manifest.notes,
        "schema": manifest.schema,
        "state_reset_count": _require_int(
            manifest.state_reset_count, "state_reset_count"
        ),
        "torque_residual_nm": _require_finite_float(
            manifest.torque_residual_nm, "torque_residual_nm"
        ),
        "training_eligible": manifest.training_eligible,
    }


def canonical_manifest_json(manifest: InterventionManifest) -> str:
    """Serialize manifest fields to canonical sorted JSON (no NaN, no -0.0)."""
    return json.dumps(
        _payload_dict(manifest),
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )


@dataclass(frozen=True, slots=True)
class InterventionSpec:
    """Unvalidated inputs for :func:`build_intervention_manifest`.

    A plain value object so the builder keeps one parameter; every field is
    validated (bool/NaN/inf rejected, -0.0 normalized) when the manifest is built.
    """

    manifest_id: str
    anchor_id: str
    anchor_commit: str
    model_hash: str
    evidence_level: EvidenceLevel
    training_eligible: bool
    kp: float
    kd: float
    state_reset_count: int
    torque_residual_nm: float
    impact_state: Mapping[str, float]
    notes: str = ""


def build_intervention_manifest(spec: InterventionSpec) -> InterventionManifest:
    """Validate preconditions, normalize -0.0, and return a sealed manifest."""
    if not isinstance(spec, InterventionSpec):
        raise InterventionManifestError("spec must be an InterventionSpec")
    draft = InterventionManifest(
        schema=MANIFEST_SCHEMA_ID,
        manifest_id=spec.manifest_id,
        anchor_id=spec.anchor_id,
        anchor_commit=spec.anchor_commit,
        model_hash=spec.model_hash,
        evidence_level=spec.evidence_level,
        training_eligible=spec.training_eligible,
        kp=_require_finite_float(spec.kp, "kp"),
        kd=_require_finite_float(spec.kd, "kd"),
        state_reset_count=_require_int(spec.state_reset_count, "state_reset_count"),
        torque_residual_nm=_require_finite_float(
            spec.torque_residual_nm, "torque_residual_nm"
        ),
        impact_state=_validate_impact_state(spec.impact_state),
        notes=spec.notes,
        seal_sha256="",
    )
    _validate_manifest(draft)
    digest = hashlib.sha256(canonical_manifest_json(draft).encode("utf-8")).hexdigest()
    return replace(draft, seal_sha256=digest)


def verify_intervention_manifest(manifest: InterventionManifest) -> bool:
    """Re-validate contracts and verify ``seal_sha256`` in constant time."""
    if not isinstance(manifest, InterventionManifest):
        raise InterventionManifestError("manifest must be an InterventionManifest")
    if not isinstance(manifest.impact_state, tuple) or not all(
        isinstance(pair, tuple) and len(pair) == 2 and isinstance(pair[0], str)
        for pair in manifest.impact_state
    ):
        raise InterventionManifestError(
            "manifest.impact_state must be a tuple of (str key, value) pairs"
        )
    _validate_manifest(manifest)
    canonical_state = _validate_impact_state(dict(manifest.impact_state))
    if manifest.impact_state != canonical_state:
        raise InterventionManifestError(
            "manifest.impact_state is unsorted, duplicated, or non-canonical"
        )
    expected = hashlib.sha256(
        canonical_manifest_json(manifest).encode("utf-8")
    ).hexdigest()
    if (
        not isinstance(manifest.seal_sha256, str)
        or not _HEX64.fullmatch(manifest.seal_sha256)
        or not hmac.compare_digest(expected, manifest.seal_sha256)
    ):
        raise InterventionManifestError("manifest seal_sha256 mismatch")
    return True
