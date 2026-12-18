"""Track B Static Optimization reserve-demand screen (UD #15793, Slice A6-1).

Fail-closed screen over a precomputed 80-muscle Rajagopal Static Optimization result.
It never runs OpenSim and never mutates caller arrays. Before measuring anything it
requires the solution to be converged, activations to lie in [0, 1], and the moment
balance ``muscle + reserve == inverse dynamics`` to hold, so reserves cannot be
under-reported. Reserve demand uses the A6-2 Moco definitions (ratio = RMS(reserve) /
max(peak |ID|, floor), peak = max |reserve|), for the whole model and per coordinate.
Every limit is read from ``src/config/opensim_catchup/a6_static_opt_reserve_screen.json``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

SETTINGS_PATH = (
    Path(__file__).resolve().parents[3]
    / "config"
    / "opensim_catchup"
    / "a6_static_opt_reserve_screen.json"
)
SETTINGS_SCHEMA = "opensim-catchup-a6-so-reserve-screen/v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_POSITIVE_KEYS = (
    "reserve_ratio_max",
    "reserve_peak_nm_max",
    "peak_id_floor_nm",
    "activation_bound_tol",
    "moment_balance_rel_tol",
)
Array = NDArray[np.float64]


class ReserveScreenSettingsError(ValueError):
    """The screen's settings file is missing or invalid."""


class ReserveScreenContractError(ValueError):
    """The Static Optimization payload violates the screen's input contract."""


class ActivationBoundsError(ReserveScreenContractError):
    """An activation lies outside [0, 1] beyond round-off."""


class MomentBalanceError(ReserveScreenContractError):
    """Muscle moments plus reserves do not reproduce the inverse-dynamics moments."""


class ReserveDemandExceededError(ValueError):
    """The screen ran and found reserve demand above its limits."""


@dataclass(frozen=True)
class ReserveScreenSettings:
    """Validated screen limits plus the SHA-256 of the settings document."""

    track_id: str
    n_muscles: int
    reserve_ratio_max: float
    reserve_peak_nm_max: float
    peak_id_floor_nm: float
    activation_bound_tol: float
    moment_balance_rel_tol: float
    sha256: str


def _settings_value(raw: dict[str, Any], key: str, where: Path) -> object:
    entry = raw.get(key)
    if not isinstance(entry, dict) or "value" not in entry:
        raise ReserveScreenSettingsError(
            f"{where}: {key} must be an object with a 'value'"
        )
    basis = entry.get("basis")
    if not isinstance(basis, str) or not basis.strip():
        raise ReserveScreenSettingsError(
            f"{where}: {key} must state a non-empty 'basis'"
        )
    return entry["value"]


def load_screen_settings(path: Path | None = None) -> ReserveScreenSettings:
    """Load and validate the screen settings (default: the versioned config file)."""
    where = SETTINGS_PATH if path is None else path
    try:
        text = where.read_text(encoding="utf-8")
    except OSError as exc:
        raise ReserveScreenSettingsError(
            f"cannot read screen settings {where}: {exc}"
        ) from exc
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ReserveScreenSettingsError(f"{where} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("schema") != SETTINGS_SCHEMA:
        raise ReserveScreenSettingsError(f"{where}: schema must be {SETTINGS_SCHEMA!r}")
    track_id = raw.get("track_id")
    if not isinstance(track_id, str) or not track_id:
        raise ReserveScreenSettingsError(f"{where}: track_id must be a non-empty str")
    n_muscles = _settings_value(raw, "n_muscles", where)
    if isinstance(n_muscles, bool) or not isinstance(n_muscles, int) or n_muscles <= 0:
        raise ReserveScreenSettingsError(f"{where}: n_muscles must be a positive int")
    limits: dict[str, float] = {}
    for key in _POSITIVE_KEYS:
        value = _settings_value(raw, key, where)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ReserveScreenSettingsError(f"{where}: {key} must be a real number")
        if not (math.isfinite(value) and value > 0.0):
            raise ReserveScreenSettingsError(f"{where}: {key} must be finite and > 0")
        limits[key] = float(value)
    return ReserveScreenSettings(
        track_id=track_id,
        n_muscles=n_muscles,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        **limits,
    )


@dataclass(frozen=True)
class StaticOptReservePayloadV1:
    """Precomputed Track B Static Optimization result for one motion."""

    track_id: str
    model_sha256: str
    motion_sha256: str
    converged: bool
    coordinate_names: tuple[str, ...]
    muscle_names: tuple[str, ...]
    time_s: Array
    activations: Array
    id_moments_nm: Array
    muscle_moments_nm: Array
    reserve_torques_nm: Array


@dataclass(frozen=True)
class ReserveScreenReceiptV1:
    """Screen verdict: whole-model and per-coordinate reserve demand, content-hashed."""

    track_id: str
    model_sha256: str
    motion_sha256: str
    reserve_ratio: float
    reserve_peak_nm: float
    coordinates: MappingProxyType[str, MappingProxyType[str, float]]
    flagged_coordinates: tuple[str, ...]
    passed: bool
    settings_sha256: str
    receipt_sha256: str


def _f64(name: str, value: object, shape: tuple[int | None, ...]) -> Array:
    if not isinstance(value, np.ndarray):
        raise ReserveScreenContractError(f"{name} must be a numpy array")
    if value.dtype == np.bool_ or not (
        np.issubdtype(value.dtype, np.floating)
        or np.issubdtype(value.dtype, np.integer)
    ):
        raise ReserveScreenContractError(
            f"{name} must have a real numeric dtype, not {value.dtype}"
        )
    arr = np.array(value, dtype=np.float64, copy=True)
    if arr.ndim != len(shape) or any(
        want is not None and got != want
        for got, want in zip(arr.shape, shape, strict=True)
    ):
        raise ReserveScreenContractError(
            f"{name} must have shape {shape}, got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ReserveScreenContractError(f"{name} must be finite")
    return arr


def _names(name: str, value: object, count: int | None = None) -> tuple[str, ...]:
    if not isinstance(value, tuple) or not value:
        raise ReserveScreenContractError(f"{name} must be a non-empty tuple of str")
    names = tuple(v for v in value if isinstance(v, str) and v)
    if len(names) != len(value) or len(set(names)) != len(names):
        raise ReserveScreenContractError(f"{name} must hold unique non-empty str")
    if count is not None and len(names) != count:
        raise ReserveScreenContractError(
            f"Track B needs {count} muscle names, got {len(names)}"
        )
    return names


def _check_identity(p: StaticOptReservePayloadV1, s: ReserveScreenSettings) -> None:
    if p.track_id != s.track_id:
        raise ReserveScreenContractError(
            f"track_id must be {s.track_id!r}, got {p.track_id!r}"
        )
    for name in ("model_sha256", "motion_sha256"):
        value = getattr(p, name)
        if not isinstance(value, str) or not _SHA256.fullmatch(value):
            raise ReserveScreenContractError(f"{name} must be 64 lowercase hex chars")
    if type(p.converged) is not bool:
        raise ReserveScreenContractError("converged must be a bool")
    if not p.converged:
        raise ReserveScreenContractError(
            "Static Optimization did not converge; nothing to screen"
        )


def _load_arrays(
    p: StaticOptReservePayloadV1, s: ReserveScreenSettings
) -> dict[str, Array]:
    coords = _names("coordinate_names", p.coordinate_names)
    _names("muscle_names", p.muscle_names, s.n_muscles)
    time = _f64("time_s", p.time_s, (None,))
    if time.size < 2 or not np.all(np.diff(time) > 0.0):
        raise ReserveScreenContractError(
            "time_s must hold at least 2 strictly increasing samples"
        )
    n, c = time.size, len(coords)
    arrays = {"activations": _f64("activations", p.activations, (n, s.n_muscles))}
    for name in ("id_moments_nm", "muscle_moments_nm", "reserve_torques_nm"):
        arrays[name] = _f64(name, getattr(p, name), (n, c))
    return arrays


def _check_physics(a: dict[str, Array], s: ReserveScreenSettings) -> None:
    acts = a["activations"]
    tol = s.activation_bound_tol
    if float(acts.min()) < -tol or float(acts.max()) > 1.0 + tol:
        raise ActivationBoundsError(
            f"activation outside [0, 1]: min={float(acts.min())!r}, max={float(acts.max())!r}"
        )
    ids = a["id_moments_nm"]
    scale = max(float(np.max(np.abs(ids))), s.peak_id_floor_nm)
    residual = float(
        np.max(np.abs(a["muscle_moments_nm"] + a["reserve_torques_nm"] - ids))
    )
    if residual > s.moment_balance_rel_tol * scale:
        raise MomentBalanceError(
            f"moment balance violated: max |muscle + reserve - ID| = {residual!r} N*m "
            f"exceeds {s.moment_balance_rel_tol} x {scale!r} N*m"
        )


def _demand(reserve: Array, ids: Array, floor: float) -> dict[str, float]:
    rms = float(np.sqrt(np.mean(np.square(reserve))))
    peak_id = max(float(np.max(np.abs(ids))), floor)
    return {
        "reserve_ratio": rms / peak_id,
        "reserve_peak_nm": float(np.max(np.abs(reserve))),
    }


def _over(m: dict[str, float], s: ReserveScreenSettings) -> bool:
    return (
        m["reserve_ratio"] > s.reserve_ratio_max
        or m["reserve_peak_nm"] > s.reserve_peak_nm_max
    )


def _receipt_hash(body: dict[str, object]) -> str:
    def norm(v: object) -> object:  # -0.0 -> +0.0, tuples -> lists, sorted mappings
        if isinstance(v, float):
            return v + 0.0
        if isinstance(v, dict | MappingProxyType):
            return {k: norm(v[k]) for k in sorted(v)}
        if isinstance(v, tuple | list):
            return [norm(x) for x in v]
        return v

    text = json.dumps(
        norm(body), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def screen_static_opt_reserves(
    payload: StaticOptReservePayloadV1, settings: ReserveScreenSettings | None = None
) -> ReserveScreenReceiptV1:
    """Screen one Static Optimization result for reserve-actuator demand.

    Raises ``ReserveScreenContractError`` (or a subclass) for a malformed, unconverged,
    out-of-bounds or unbalanced payload. Over-limit demand is not an exception here: it
    is reported in the receipt (``passed`` / ``flagged_coordinates``); use
    :func:`require_screen_pass` to fail closed on it.
    """
    if not isinstance(payload, StaticOptReservePayloadV1):
        raise TypeError(
            f"payload must be a StaticOptReservePayloadV1, got {type(payload).__name__}"
        )
    s = load_screen_settings() if settings is None else settings
    if not isinstance(s, ReserveScreenSettings):
        raise TypeError(
            f"settings must be a ReserveScreenSettings, got {type(s).__name__}"
        )
    _check_identity(payload, s)
    a = _load_arrays(payload, s)
    _check_physics(a, s)
    whole = _demand(a["reserve_torques_nm"], a["id_moments_nm"], s.peak_id_floor_nm)
    per: dict[str, dict[str, float]] = {}
    for k, name in enumerate(payload.coordinate_names):
        per[name] = _demand(
            a["reserve_torques_nm"][:, k], a["id_moments_nm"][:, k], s.peak_id_floor_nm
        )
    flagged = tuple(name for name in payload.coordinate_names if _over(per[name], s))
    passed = not flagged and not _over(whole, s)
    body: dict[str, object] = {
        "track_id": payload.track_id,
        "model_sha256": payload.model_sha256,
        "motion_sha256": payload.motion_sha256,
        **whole,
        "coordinates": per,
        "flagged_coordinates": flagged,
        "passed": passed,
        "settings_sha256": s.sha256,
    }
    return ReserveScreenReceiptV1(
        track_id=payload.track_id,
        model_sha256=payload.model_sha256,
        motion_sha256=payload.motion_sha256,
        reserve_ratio=whole["reserve_ratio"],
        reserve_peak_nm=whole["reserve_peak_nm"],
        coordinates=MappingProxyType({k: MappingProxyType(v) for k, v in per.items()}),
        flagged_coordinates=flagged,
        passed=passed,
        settings_sha256=s.sha256,
        receipt_sha256=_receipt_hash(body),
    )


def require_screen_pass(receipt: ReserveScreenReceiptV1) -> None:
    """Raise ``ReserveDemandExceededError`` unless the screen passed."""
    if not isinstance(receipt, ReserveScreenReceiptV1):
        raise TypeError(
            f"receipt must be a ReserveScreenReceiptV1, got {type(receipt).__name__}"
        )
    if not receipt.passed:
        raise ReserveDemandExceededError(
            "reserve demand exceeds the A6-1 limits "
            f"(ratio={receipt.reserve_ratio!r}, peak={receipt.reserve_peak_nm!r} N*m); "
            f"flagged coordinates: {', '.join(receipt.flagged_coordinates) or 'whole model'}"
        )
