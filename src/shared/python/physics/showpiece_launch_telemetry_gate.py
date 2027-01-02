"""DbC gate for SHOW-C7 showpiece launch telemetry overlay export (Refs #14563).

Pure stdlib + numpy; no GUI or network. All validation uses explicit
guards (python -O safe) raising ShowpieceTelemetryError subclasses.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
from dataclasses import dataclass, replace
from typing import Final

import numpy as np

from src.shared.python.contracts import ContractViolationError

__all__ = [
    "EMPTY_SHA256",
    "MPH_TO_MPS",
    "YD_TO_M",
    "MIN_CLUB_SPEED_MPS",
    "MAX_CLUB_SPEED_MPS",
    "SCHEMA_VERSION",
    "ShowpieceLaunchInputV1",
    "ShowpieceOverlayReceiptV1",
    "ShowpieceSpeedBandError",
    "ShowpieceTargetTolerancesV1",
    "ShowpieceTelemetryError",
    "ToleranceWideningError",
    "ZtcfZvcfSeparationError",
    "build_showpiece_launch_telemetry",
    "verify_overlay_digest",
]

MPH_TO_MPS: Final[float] = 0.44704
YD_TO_M: Final[float] = 0.9144
MIN_CLUB_SPEED_MPS: Final[float] = 100.0 * MPH_TO_MPS
MAX_CLUB_SPEED_MPS: Final[float] = 125.0 * MPH_TO_MPS
EMPTY_SHA256: Final[str] = (
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
)
SCHEMA_VERSION: Final[str] = "ud.showpiece_launch_telemetry/1"
_FRAME_ID: Final[str] = "z_up_rh"
_UNITS: Final[str] = "SI"
_DECOMPOSITION_IDS: Final[tuple[str, str]] = ("ztcf/1", "zvcf/2")
_SPEED_BAND_TOL_MPS: Final[float] = 1e-9
_MAX_TOTAL_M: Final[float] = 420.0
_MAX_BALL_SPEED_MPS: Final[float] = 110.0
_CLOSURE_TOL_M: Final[float] = 1e-9
_DISPLAY_TOL: Final[float] = 1e-12


class ShowpieceTelemetryError(ContractViolationError, ValueError):
    """Base failure for showpiece telemetry contract violations."""

    def __init__(self, message: str, value: object | None = None) -> None:
        super().__init__("showpiece_launch_telemetry", message, value)


class ShowpieceSpeedBandError(ShowpieceTelemetryError):
    """Clubhead speed outside the 100-125 mph canonical band."""


class ZtcfZvcfSeparationError(ShowpieceTelemetryError):
    """ZTCF/ZVCF affine closure or zero-torque leakage failure."""


class ToleranceWideningError(ShowpieceTelemetryError):
    """A target tolerance ceiling widened above its canonical default."""


def _norm_zero(value: float) -> float:
    return 0.0 if value == 0.0 else float(value)


def _req_f64(name: str, value: object) -> float:
    """Pre-coercion hygiene: reject bool/NaN/Inf/wrong types before float()."""
    if isinstance(value, (bool, np.bool_)):
        raise ShowpieceTelemetryError(f"{name} must be a real number, not bool")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ShowpieceTelemetryError(f"{name} has wrong type: {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ShowpieceTelemetryError(f"{name} must be finite, got {result!r}")
    return _norm_zero(result)


def _req_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ShowpieceTelemetryError(f"{name} must be a non-empty string")
    return value


def _req_f64_vec(name: str, value: object) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise ShowpieceTelemetryError(f"{name} must be a numpy ndarray")
    if value.dtype.kind != "f":
        raise ShowpieceTelemetryError(
            f"{name} must have a float dtype, got {value.dtype}"
        )
    arr = np.array(value, dtype=np.float64, copy=True)
    if arr.ndim != 1 or arr.size < 1:
        raise ShowpieceTelemetryError(f"{name} must be 1D with size >= 1")
    if not bool(np.all(np.isfinite(arr))):
        raise ShowpieceTelemetryError(f"{name} must contain only finite values")
    return arr


def _canonical_json(payload: dict[str, object]) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _seal(payload: dict[str, object]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ShowpieceTargetTolerancesV1:
    """Non-widening face/path/AoA ceilings (degrees). Narrowing allowed."""

    max_abs_face_deg: float = 0.5
    max_abs_path_deg: float = 1.5
    max_abs_aoa_deg: float = 1.0

    def __post_init__(self) -> None:
        defaults = {
            "max_abs_face_deg": 0.5,
            "max_abs_path_deg": 1.5,
            "max_abs_aoa_deg": 1.0,
        }
        for field_name, default in defaults.items():
            value = _req_f64(field_name, getattr(self, field_name))
            if value > default:
                raise ToleranceWideningError(
                    f"{field_name}={value} widens canonical ceiling {default}"
                )
            if value <= 0.0:
                raise ShowpieceTelemetryError(f"{field_name} must be > 0")
            object.__setattr__(self, field_name, value)


@dataclass(frozen=True, slots=True)
class ShowpieceLaunchInputV1:
    """Raw launch telemetry input; validated in build_* (not construction)."""

    shot_id: str
    frame_id: str
    units: str
    club_speed_mps: float
    ball_speed_mps: float
    face_angle_deg: float
    club_path_deg: float
    attack_angle_deg: float
    carry_m: float
    roll_m: float
    total_m: float
    tau_norm_nm: float
    a_ztcf: np.ndarray
    a_zvcf: np.ndarray
    a_full: np.ndarray


@dataclass(frozen=True, slots=True)
class ShowpieceOverlayReceiptV1:
    """Sealed overlay receipt; sha256 over canonical payload (sans sha)."""

    schema_version: str
    shot_id: str
    frame_id: str
    units: str
    decomposition_ids: tuple[str, str]
    club_speed_mps: float
    club_speed_mph: float
    ball_speed_mps: float
    face_angle_deg: float
    club_path_deg: float
    attack_angle_deg: float
    carry_m: float
    roll_m: float
    total_m: float
    carry_yd: float
    total_yd: float
    overlay_sha256: str

    def _payload(self, *, include_sha: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": self.schema_version,
            "shot_id": self.shot_id,
            "frame_id": self.frame_id,
            "units": self.units,
            "decomposition_ids": list(self.decomposition_ids),
            "club_speed_mps": _norm_zero(float(self.club_speed_mps)),
            "club_speed_mph": _norm_zero(float(self.club_speed_mph)),
            "ball_speed_mps": _norm_zero(float(self.ball_speed_mps)),
            "face_angle_deg": _norm_zero(float(self.face_angle_deg)),
            "club_path_deg": _norm_zero(float(self.club_path_deg)),
            "attack_angle_deg": _norm_zero(float(self.attack_angle_deg)),
            "carry_m": _norm_zero(float(self.carry_m)),
            "roll_m": _norm_zero(float(self.roll_m)),
            "total_m": _norm_zero(float(self.total_m)),
            "carry_yd": _norm_zero(float(self.carry_yd)),
            "total_yd": _norm_zero(float(self.total_yd)),
        }
        if include_sha:
            payload["overlay_sha256"] = self.overlay_sha256
        return payload

    def to_canonical_json(self) -> str:
        """RFC 8259 sorted-key JSON, allow_nan=False, -0.0 normalized."""
        return _canonical_json(self._payload(include_sha=True))


def build_showpiece_launch_telemetry(
    inp: ShowpieceLaunchInputV1,
    tolerances: ShowpieceTargetTolerancesV1 | None = None,
) -> ShowpieceOverlayReceiptV1:
    """Validate input (PRE-01..03) and seal receipt (POST-01..02)."""
    if not isinstance(inp, ShowpieceLaunchInputV1):
        raise ShowpieceTelemetryError("inp must be ShowpieceLaunchInputV1")
    tol = tolerances if tolerances is not None else ShowpieceTargetTolerancesV1()
    if not isinstance(tol, ShowpieceTargetTolerancesV1):
        raise ShowpieceTelemetryError("tolerances must be ShowpieceTargetTolerancesV1")

    shot_id = _req_str("shot_id", inp.shot_id)
    frame_id = _req_str("frame_id", inp.frame_id)
    units = _req_str("units", inp.units)
    if frame_id != _FRAME_ID:
        raise ShowpieceTelemetryError(f"frame_id must be {_FRAME_ID!r}")
    if units != _UNITS:
        raise ShowpieceTelemetryError(f"units must be {_UNITS!r}")

    club = _req_f64("club_speed_mps", inp.club_speed_mps)
    ball = _req_f64("ball_speed_mps", inp.ball_speed_mps)
    face = _req_f64("face_angle_deg", inp.face_angle_deg)
    path = _req_f64("club_path_deg", inp.club_path_deg)
    aoa = _req_f64("attack_angle_deg", inp.attack_angle_deg)
    carry = _req_f64("carry_m", inp.carry_m)
    roll = _req_f64("roll_m", inp.roll_m)
    total = _req_f64("total_m", inp.total_m)
    tau = _req_f64("tau_norm_nm", inp.tau_norm_nm)

    if club < MIN_CLUB_SPEED_MPS - _SPEED_BAND_TOL_MPS or (
        club > MAX_CLUB_SPEED_MPS + _SPEED_BAND_TOL_MPS
    ):
        raise ShowpieceSpeedBandError(
            f"club_speed_mps={club} outside [100, 125] mph band in SI"
        )
    if not (0.0 < ball <= _MAX_BALL_SPEED_MPS):
        raise ShowpieceTelemetryError("ball_speed_mps must be in (0, 110]")
    if tau < 0.0:
        raise ShowpieceTelemetryError("tau_norm_nm must be >= 0")
    if abs(face) > tol.max_abs_face_deg:
        raise ShowpieceTelemetryError("face_angle_deg exceeds target ceiling")
    if abs(path) > tol.max_abs_path_deg:
        raise ShowpieceTelemetryError("club_path_deg exceeds target ceiling")
    if abs(aoa) > tol.max_abs_aoa_deg:
        raise ShowpieceTelemetryError("attack_angle_deg exceeds target ceiling")
    if not (0.0 < carry <= total <= _MAX_TOTAL_M):
        raise ShowpieceTelemetryError("carry/total must satisfy 0<carry<=total<=420")
    if roll < 0.0:
        raise ShowpieceTelemetryError("roll_m must be >= 0")
    if abs(total - (carry + roll)) > _CLOSURE_TOL_M:
        raise ShowpieceTelemetryError("total_m must equal carry_m + roll_m")

    a_ztcf = _req_f64_vec("a_ztcf", inp.a_ztcf)
    a_zvcf = _req_f64_vec("a_zvcf", inp.a_zvcf)
    a_full = _req_f64_vec("a_full", inp.a_full)
    if not (a_ztcf.shape == a_zvcf.shape == a_full.shape):
        raise ShowpieceTelemetryError("acceleration vectors must share shape (nv,)")
    full_inf = float(np.max(np.abs(a_full)))
    closure = float(np.max(np.abs((a_ztcf + a_zvcf) - a_full)))
    if closure > 1e-12 * max(1.0, full_inf):
        raise ZtcfZvcfSeparationError("a_ztcf + a_zvcf must equal a_full (affine)")
    if tau == 0.0 and float(np.max(np.abs(a_zvcf))) > 1e-15:
        raise ZtcfZvcfSeparationError("zero torque leaks active control into ZVCF")

    receipt = ShowpieceOverlayReceiptV1(
        schema_version=SCHEMA_VERSION,
        shot_id=shot_id,
        frame_id=frame_id,
        units=units,
        decomposition_ids=_DECOMPOSITION_IDS,
        club_speed_mps=club,
        club_speed_mph=_norm_zero(club / MPH_TO_MPS),
        ball_speed_mps=ball,
        face_angle_deg=face,
        club_path_deg=path,
        attack_angle_deg=aoa,
        carry_m=carry,
        roll_m=roll,
        total_m=total,
        carry_yd=_norm_zero(carry / YD_TO_M),
        total_yd=_norm_zero(total / YD_TO_M),
        overlay_sha256="",
    )
    sealed = replace(receipt, overlay_sha256=_seal(receipt._payload(include_sha=False)))
    if not verify_overlay_digest(sealed):
        raise ShowpieceTelemetryError("postcondition: sealed digest failed verify")
    return sealed


def verify_overlay_digest(receipt: ShowpieceOverlayReceiptV1) -> bool:
    """Recompute display fields and digest; constant-time compare. Forged -> False."""
    if not isinstance(receipt, ShowpieceOverlayReceiptV1):
        return False
    if not isinstance(receipt.overlay_sha256, str):
        return False
    if len(receipt.overlay_sha256) != 64 or receipt.overlay_sha256 == EMPTY_SHA256:
        return False
    try:
        club = _req_f64("club_speed_mps", receipt.club_speed_mps)
        carry = _req_f64("carry_m", receipt.carry_m)
        total = _req_f64("total_m", receipt.total_m)
        mph = _req_f64("club_speed_mph", receipt.club_speed_mph)
        carry_yd = _req_f64("carry_yd", receipt.carry_yd)
        total_yd = _req_f64("total_yd", receipt.total_yd)
        # Validate remaining scalars; rebuild payload with derived displays.
        for name in (
            "ball_speed_mps",
            "face_angle_deg",
            "club_path_deg",
            "attack_angle_deg",
            "roll_m",
        ):
            _req_f64(name, getattr(receipt, name))
        derived_mph = _norm_zero(club / MPH_TO_MPS)
        derived_carry_yd = _norm_zero(carry / YD_TO_M)
        derived_total_yd = _norm_zero(total / YD_TO_M)
        if abs(mph - derived_mph) > _DISPLAY_TOL:
            return False
        if abs(carry_yd - derived_carry_yd) > _DISPLAY_TOL:
            return False
        if abs(total_yd - derived_total_yd) > _DISPLAY_TOL:
            return False
        canonical_receipt = replace(
            receipt,
            club_speed_mph=derived_mph,
            carry_yd=derived_carry_yd,
            total_yd=derived_total_yd,
        )
        recomputed = _seal(canonical_receipt._payload(include_sha=False))
    except Exception:  # noqa: BLE001 - forged/malformed records fail closed
        return False
    return hmac.compare_digest(recomputed, receipt.overlay_sha256)
