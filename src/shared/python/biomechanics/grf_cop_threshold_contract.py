"""Zero-phase wrench filtering with threshold-masked CoP (#15776, SI, z_up_rh).

DbC validation uses explicit ``raise`` guards (safe under ``python -O``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfiltfilt


class GrfCopThresholdContractError(ValueError):
    """Base contract error for the threshold-masked CoP filter."""


class NumericHygieneContractError(GrfCopThresholdContractError):
    """Bool/complex/NaN/inf/wrong-type or wrong-frame input rejected."""


class NyquistBoundContractError(GrfCopThresholdContractError):
    """Out-of-range sampling, cutoff, order, force, or drift bound."""


class PadlenSpanContractError(GrfCopThresholdContractError):
    """Sample count does not exceed the SOS odd-reflection pad length."""


class ImpulseDriftContractError(GrfCopThresholdContractError):
    """Filtered linear impulse drift exceeds the spec bound."""


def _coerce_finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_, complex)):
        raise NumericHygieneContractError(f"{name} must be a real finite scalar")
    if isinstance(value, np.ndarray) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise NumericHygieneContractError(f"{name} must be a real finite scalar")
    result = float(value)
    if not math.isfinite(result):
        raise NumericHygieneContractError(f"{name} must be finite")
    return result


def _validate_spec_fields(spec: ZeroPhaseWrenchFilterSpec) -> tuple[float, float]:
    fs_hz = _coerce_finite_float(spec.fs_hz, "fs_hz")
    cutoff_hz = _coerce_finite_float(spec.cutoff_hz, "cutoff_hz")
    fz_min_n = _coerce_finite_float(spec.fz_min_n, "fz_min_n")
    plane_z = _coerce_finite_float(spec.support_plane_z_m, "support_plane_z_m")
    max_drift = _coerce_finite_float(
        spec.max_impulse_rel_drift, "max_impulse_rel_drift"
    )
    order_raw = spec.order
    if isinstance(order_raw, (bool, np.bool_)) or not isinstance(
        order_raw, (int, np.integer)
    ):
        raise NumericHygieneContractError("order must be a non-bool int")
    if isinstance(spec.origin_xyz_m, (str, bytes)):
        raise NumericHygieneContractError("origin_xyz_m must have length 3")
    try:
        origin_seq = tuple(spec.origin_xyz_m)
    except TypeError:
        raise NumericHygieneContractError("origin_xyz_m must have length 3") from None
    if len(origin_seq) != 3:
        raise NumericHygieneContractError("origin_xyz_m must have length 3")
    origin = tuple(_coerce_finite_float(v, "origin_xyz_m") for v in origin_seq)
    if spec.frame_id != "z_up_rh" or spec.units != "SI":
        raise NumericHygieneContractError("frame_id must be 'z_up_rh' and units 'SI'")
    order = int(order_raw)
    if not 1 <= order <= 8:
        raise NyquistBoundContractError("order must satisfy 1 <= order <= 8")
    if fs_hz <= 0.0 or cutoff_hz <= 0.0 or cutoff_hz >= 0.5 * fs_hz:
        raise NyquistBoundContractError("require 0 < cutoff_hz < fs_hz/2 and fs_hz > 0")
    design_cutoff = _design_cutoff_hz(cutoff_hz, order)
    if not design_cutoff < 0.5 * fs_hz:
        raise NyquistBoundContractError("design cutoff must be below Nyquist")
    if fz_min_n <= 0.0:
        raise NyquistBoundContractError("fz_min_n must be > 0")
    if not 0.0 < max_drift <= 0.10:
        raise NyquistBoundContractError("max_impulse_rel_drift must be in (0, 0.10]")
    object.__setattr__(spec, "fs_hz", fs_hz)
    object.__setattr__(spec, "cutoff_hz", cutoff_hz)
    object.__setattr__(spec, "fz_min_n", fz_min_n)
    object.__setattr__(spec, "support_plane_z_m", plane_z)
    object.__setattr__(spec, "max_impulse_rel_drift", max_drift)
    object.__setattr__(spec, "order", order)
    object.__setattr__(spec, "origin_xyz_m", origin)
    return fs_hz, design_cutoff


def _design_cutoff_hz(cutoff_hz: float, order: int) -> float:
    correction = (math.sqrt(2.0) - 1.0) ** (1.0 / (2.0 * order))
    return cutoff_hz / correction


@dataclass(frozen=True, slots=True)
class ZeroPhaseWrenchFilterSpec:
    """Filter/threshold contract; validated in ``__post_init__`` and on use."""

    fs_hz: float
    cutoff_hz: float
    order: int = 2
    fz_min_n: float = 20.0
    support_plane_z_m: float = 0.0
    origin_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_impulse_rel_drift: float = 0.01
    frame_id: str = "z_up_rh"
    units: str = "SI"

    def __post_init__(self) -> None:
        _validate_spec_fields(self)


@dataclass(frozen=True, slots=True)
class FilteredWrenchCopResult:
    filtered_wrench_6d: np.ndarray
    cop_xyz_m: np.ndarray
    valid_contact_mask: np.ndarray
    padlen: int
    design_cutoff_hz: float
    linear_impulse_rel_drift: float


def _validate_wrench(wrench_6d: object) -> np.ndarray:
    if not isinstance(wrench_6d, np.ndarray):
        raise NumericHygieneContractError("wrench_6d must be an ndarray")
    if wrench_6d.dtype == np.bool_ or wrench_6d.dtype.kind not in "fiu":
        raise NumericHygieneContractError("wrench_6d dtype must be real numeric")
    if wrench_6d.ndim != 2 or wrench_6d.shape[1] != 6:
        raise NumericHygieneContractError("wrench_6d must have shape (T, 6)")
    if not np.all(np.isfinite(wrench_6d)):
        raise NumericHygieneContractError("wrench_6d must be finite")
    return wrench_6d.astype(np.float64, copy=True)


def _padlen_for_sos(sos: np.ndarray) -> int:
    n_sec = int(sos.shape[0])
    zero_b = int(np.count_nonzero(sos[:, 2] == 0.0))
    zero_a = int(np.count_nonzero(sos[:, 5] == 0.0))
    return int(3 * (2 * n_sec + 1 - min(zero_b, zero_a)))


def _impulse_rel_drift(raw: np.ndarray, filt: np.ndarray, fs_hz: float) -> float:
    dt = 1.0 / fs_hz
    j_raw = 0.5 * np.sum(raw[:-1, :3] + raw[1:, :3], axis=0) * dt
    j_filt = 0.5 * np.sum(filt[:-1, :3] + filt[1:, :3], axis=0) * dt
    denom = max(float(np.linalg.norm(j_raw)), 1.0)
    return float(np.linalg.norm(j_filt - j_raw)) / denom


def _masked_cop(
    filt: np.ndarray, mask: np.ndarray, spec: ZeroPhaseWrenchFilterSpec
) -> np.ndarray:
    cop = np.full((filt.shape[0], 3), np.nan, dtype=np.float64)
    ox, oy, oz = spec.origin_xyz_m
    dz = spec.support_plane_z_m - oz
    fz = filt[:, 2]
    with np.errstate(divide="raise", invalid="raise"):
        cx_num = -filt[:, 4] + dz * filt[:, 0]
        cy_num = filt[:, 3] + dz * filt[:, 1]
        cx = np.divide(cx_num, fz, out=np.full(fz.shape, np.nan), where=mask)
        cy = np.divide(cy_num, fz, out=np.full(fz.shape, np.nan), where=mask)
    cop[mask, 0] = ox + cx[mask]
    cop[mask, 1] = oy + cy[mask]
    cop[mask, 2] = spec.support_plane_z_m
    return cop


def _freeze(arr: np.ndarray) -> np.ndarray:
    arr.setflags(write=False)
    return arr


def filter_wrench_and_mask_cop(
    wrench_6d: np.ndarray,
    spec: ZeroPhaseWrenchFilterSpec,
) -> FilteredWrenchCopResult:
    """Filter a (T, 6) wrench zero-phase; mask CoP where ``Fz <= fz_min_n``."""
    if not isinstance(spec, ZeroPhaseWrenchFilterSpec):
        raise NumericHygieneContractError("spec must be a ZeroPhaseWrenchFilterSpec")
    fs_hz, design_cutoff = _validate_spec_fields(spec)
    raw = _validate_wrench(wrench_6d)
    sos = butter(spec.order, design_cutoff / (0.5 * fs_hz), btype="low", output="sos")
    padlen = _padlen_for_sos(np.asarray(sos, dtype=np.float64))
    if raw.shape[0] <= padlen:
        raise PadlenSpanContractError(f"T must exceed padlen {padlen}")
    filt = np.asarray(
        sosfiltfilt(sos, raw, axis=0, padtype="odd", padlen=padlen), dtype=np.float64
    )
    if filt.shape != raw.shape or not np.all(np.isfinite(filt)):
        raise GrfCopThresholdContractError("filtered wrench must be finite (T, 6)")
    drift = _impulse_rel_drift(raw, filt, fs_hz)
    if not math.isfinite(drift) or drift > spec.max_impulse_rel_drift:
        raise ImpulseDriftContractError(f"impulse rel drift {drift} exceeds bound")
    mask = (raw[:, 2] > spec.fz_min_n) & (filt[:, 2] > spec.fz_min_n)
    cop = _masked_cop(filt, mask, spec)
    if np.any(mask) and not np.all(np.isfinite(cop[mask])):
        raise GrfCopThresholdContractError("CoP must be finite on loaded frames")
    if np.any(~mask) and not np.all(np.isnan(cop[~mask])):
        raise GrfCopThresholdContractError("CoP must be NaN on unloaded frames")
    return FilteredWrenchCopResult(
        filtered_wrench_6d=_freeze(np.array(filt, dtype=np.float64, copy=True)),
        cop_xyz_m=_freeze(cop),
        valid_contact_mask=_freeze(np.array(mask, dtype=bool, copy=True)),
        padlen=int(padlen),
        design_cutoff_hz=float(design_cutoff),
        linear_impulse_rel_drift=float(drift),
    )
