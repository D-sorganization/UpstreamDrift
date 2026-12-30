# fmt: off
# ruff: noqa: E701, E702, E301, E302, E305
"""GRF contact hysteresis, zero-phase Butterworth wrench filtering, and BoS validity (#15776 WP-3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
from typing import TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal
from scipy.spatial import ConvexHull, QhullError

from src.shared.python.biomechanics.cop_grf_replay_harness import (
    ContactPointRecord, compute_pressure_centroid, compute_wrench_cop, signed_distance_to_polygon_2d,
)
from src.shared.python.biomechanics.ground_reaction import center_of_pressure
from src.shared.python.biomechanics.grf_cop_physics import (
    GrfCopContractError, SinglePlateNyquistError, _as_f64, _as_scalar, _as_vec3, _check,
    compute_cop_and_free_moment,
)

__all__ = [
    "FilterProvenance", "FilteredGrfCopStream", "GrfHysteresisConfig", "HysteresisGateResult",
    "RawWrenchCopStream", "compute_raw_fz_hysteresis", "filter_wrench_per_stance", "process_grf_cop_stream",
    "stance_intervals", "zero_phase_filter_wrench_6d",
]

Array: TypeAlias = NDArray[np.float64]
Vec3: TypeAlias = tuple[float, float, float]
Point2D: TypeAlias = tuple[float, float]

_DUAL_PASS_MODE = "zero_phase_butterworth_2nd_dual_pass"
_PER_STANCE_MODE = _DUAL_PASS_MODE + "_per_stance"
_RAW_FALLBACK_MODE = "raw_fallback"
_COP_SPAN_TOL_M = 1e-9  # float round-off allowance when testing a CoP against the raw span


def _finite_nonneg(value: float, name: str) -> float:
    """Validate that ``value`` is a finite, non-negative real number (never bool/str)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise GrfCopContractError(f"{name} must be finite and >= 0, got {value!r}")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise GrfCopContractError(f"{name} must be finite and >= 0, got {value!r}")
    return result


def _validate_times(times_s: ArrayLike) -> Array:
    """Validate a 1D finite, strictly increasing timestamp array."""
    _check(times_s, "times_s")
    t = np.asarray(times_s, dtype=np.float64)
    if t.ndim != 1 or t.size == 0 or not np.all(np.isfinite(t)):
        raise GrfCopContractError("times_s must be non-empty finite 1D")
    if t.size > 1 and np.any(np.diff(t) <= 0.0):
        raise GrfCopContractError("times_s must be strictly increasing")
    return t


def _as_1d_finite(values: ArrayLike, n: int, name: str) -> Array:
    """Convert ``values`` to finite float64 array of length ``n``."""
    _check(values, name)
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != (n,) or not np.all(np.isfinite(arr)):
        raise GrfCopContractError(f"{name} must be finite with shape ({n},)")
    return arr


@dataclass(frozen=True)
class GrfHysteresisConfig:
    """Body-weight-scaled raw-Fz hysteresis gating and dwell configuration."""

    body_weight_n: float = 0.0
    engage_floor_n: float = 20.0
    release_floor_n: float = 10.0
    engage_bw_fraction: float = 0.03
    release_bw_fraction: float = 0.015
    dwell_s: float = 0.015
    engage_threshold_n: float | None = None
    release_threshold_n: float | None = None

    def __post_init__(self) -> None:
        """Validate hysteresis thresholds, fractions, and dwell duration."""
        for idx, val in enumerate((
            self.body_weight_n, self.engage_floor_n, self.release_floor_n,
            self.engage_bw_fraction, self.release_bw_fraction, self.dwell_s,
        )):
            _finite_nonneg(val, f"param_{idx}")
        if self.engage_threshold_n is not None:
            _finite_nonneg(self.engage_threshold_n, "engage_threshold_n")
        if self.release_threshold_n is not None:
            _finite_nonneg(self.release_threshold_n, "release_threshold_n")
        if self.release_n <= 0.0 or self.engage_n < self.release_n:
            raise GrfCopContractError("engage_n must be >= release_n > 0")

    def _threshold(self, explicit: float | None, floor: float, frac: float, name: str) -> float:
        """Resolve an effective threshold [N] from explicit override or BW scaling."""
        return _finite_nonneg(explicit, name) if explicit is not None else max(floor, frac * self.body_weight_n)

    @property
    def engage_n(self) -> float:
        """Effective engage threshold [N]: max(floor, fraction * body_weight_n)."""
        return self._threshold(self.engage_threshold_n, self.engage_floor_n, self.engage_bw_fraction, "engage_threshold_n")

    @property
    def release_n(self) -> float:
        """Effective release threshold [N]: max(floor, fraction * body_weight_n)."""
        return self._threshold(self.release_threshold_n, self.release_floor_n, self.release_bw_fraction, "release_threshold_n")


@dataclass(frozen=True)
class HysteresisGateResult:
    """Outputs of raw-Fz hysteresis gating across a time series."""

    in_contact: tuple[bool, ...]
    gate_alpha: tuple[float, ...]
    cop_segment_id: tuple[int, ...]
    contact_state: tuple[str, ...]
    engage_threshold_n: float
    release_threshold_n: float
    transitions: tuple[tuple[int, float, str], ...]


@dataclass(frozen=True)
class FilterProvenance:
    """Provenance record for dual-pass Butterworth wrench filtering or raw fallback."""

    mode: str
    applied: bool
    effective_cutoff_hz: float
    design_cutoff_hz: float
    filter_order: int
    passes: int
    sample_rate_hz: float
    n_samples: int
    fallback_reason: str = ""
    min_required_samples: int = 10

    @property
    def label(self) -> str:
        """Short provenance tag compatible with SimulationOutput.filter_provenance."""
        return "zero_phase_butterworth" if self.applied else "raw_fallback"

    @property
    def filter_applied(self) -> bool:
        """Spec alias for ``applied`` (#15776 TDD contract)."""
        return self.applied


@dataclass(frozen=True)
class FilteredGrfCopStream:
    """Full raw + zero-phase-filtered GRF/CoP stream with gating and BoS diagnostics."""

    times_s: tuple[float, ...]
    origin: Vec3
    ground_z: float
    raw_wrench_o: tuple[tuple[Vec3, Vec3], ...]
    filtered_wrench_o: tuple[tuple[Vec3, Vec3], ...]
    raw_cop_m: tuple[Vec3 | None, ...]
    filtered_cop_m: tuple[Vec3 | None, ...]
    pressure_centroid_m: tuple[Vec3 | None, ...]
    in_contact: tuple[bool, ...]
    gate_alpha: tuple[float, ...]
    cop_segment_id: tuple[int, ...]
    contact_state: tuple[str, ...]
    bos_valid: tuple[bool, ...]
    bos_margin_m: tuple[float, ...]
    filter_provenance: FilterProvenance
    config: GrfHysteresisConfig


@dataclass(frozen=True)
class RawWrenchCopStream:
    """Filtered/gated CoP stream derived directly from a raw 6D wrench time series."""

    times_s: tuple[float, ...]
    cop_xy: Array
    cop_xyz: Array
    cop_segment_id: NDArray[np.int64]
    free_moment_tz_nm: Array
    active: NDArray[np.bool_]
    gate_alpha: NDArray[np.float64]
    raw_wrench_6d: Array
    filtered_wrench_6d: Array
    filter_provenance: FilterProvenance
    config: GrfHysteresisConfig


def _gate_alpha(in_contact: bool, fz: float, rel: float, eng: float) -> float:
    """Compute continuous [0, 1] gate alpha from contact state and raw Fz."""
    if not in_contact or fz <= rel:
        return 0.0
    if fz >= eng or eng <= rel:
        return 1.0
    return (fz - rel) / (eng - rel)


def compute_raw_fz_hysteresis(
    times_s: ArrayLike,
    raw_fz_n: ArrayLike,
    config: GrfHysteresisConfig | None = None,
    *,
    initial_in_contact: bool | None = None,
    filtered_fz_n: ArrayLike | None = None,
) -> HysteresisGateResult:
    """Compute raw-Fz hysteresis state, gate alpha, and broken CoP segment IDs."""
    if initial_in_contact is not None and not isinstance(initial_in_contact, (bool, np.bool_)):
        raise GrfCopContractError(f"initial_in_contact must be bool or None, got {initial_in_contact!r}")
    t = _validate_times(times_s)
    fz = _as_1d_finite(raw_fz_n, t.size, "raw_fz_n")
    filt_fz = fz if filtered_fz_n is None else _as_1d_finite(filtered_fz_n, t.size, "filtered_fz_n")
    cfg = config or GrfHysteresisConfig()
    eng, rel, dwell = cfg.engage_n, cfg.release_n, cfg.dwell_s
    in_c = bool(fz[0] >= eng) if initial_in_contact is None else bool(initial_in_contact)
    pending: bool | None = None
    pending_t, seg, prev_ok = float(t[0]), 0, False
    c_out, a_out, s_out, st_out, trans = [], [], [], [], []

    for idx in range(t.size):
        ti, r_val, f_val = float(t[idx]), float(fz[idx]), float(filt_fz[idx])
        cand = True if r_val >= eng else (False if r_val < rel else None)
        if cand is not None and cand != in_c:
            if pending is not cand:
                pending, pending_t = cand, ti
            if ti - pending_t >= dwell:
                trans.append((idx, ti, "flight->stance" if cand else "stance->flight"))
                in_c, pending = cand, None
        elif cand == in_c:
            pending = None

        curr_ok = in_c and r_val >= rel and f_val >= rel
        seg += int(prev_ok and not curr_ok)
        prev_ok = curr_ok
        c_out.append(in_c)
        a_out.append(_gate_alpha(in_c, r_val, rel, eng))
        s_out.append(seg)
        st_out.append("stance" if in_c else "flight")

    res = (tuple(c_out), tuple(a_out), tuple(s_out), tuple(st_out), eng, rel, tuple(trans))
    return HysteresisGateResult(*res)


def zero_phase_filter_wrench_6d(times_s: ArrayLike, wrench_6d: ArrayLike | None = None, *, fs_hz: float | None = None, cutoff_hz: float | None = None, effective_cutoff_hz: float = 18.0, order: int = 2, strict_nyquist: bool = False) -> tuple[Array, FilterProvenance]:
    """Dual-pass zero-phase Butterworth 6D wrench filter; accepts (times, wrench) or (wrench, fs_hz=)."""
    fs_in: float | None = None
    if wrench_6d is None:
        if fs_hz is None: raise GrfCopContractError("fs_hz must be finite > 0 for raw wrench input")
        fs_in = _as_scalar(fs_hz, "fs_hz")
        if fs_in <= 0.0: raise GrfCopContractError(f"fs_hz must be finite > 0, got {fs_hz!r}")
        w = _as_f64(times_s, "wrench_6d")
        if w.ndim != 2 or w.shape[1] != 6 or w.shape[0] < 1: raise GrfCopContractError(f"wrench_6d must have shape (T>=1, 6), got {w.shape}")
        t = np.arange(w.shape[0], dtype=np.float64) / fs_in
    else:
        t = _validate_times(times_s); w = _as_f64(wrench_6d, "wrench_6d")
        if w.shape != (t.size, 6): raise GrfCopContractError(f"wrench_6d must be finite with shape ({t.size}, 6)")
        fs_in = None if fs_hz is None else _as_scalar(fs_hz, "fs_hz")
        if fs_in is not None and fs_in <= 0.0: raise GrfCopContractError(f"fs_hz must be finite > 0, got {fs_hz!r}")
    cutoff = _as_scalar(cutoff_hz, "cutoff_hz") if cutoff_hz is not None else _as_scalar(effective_cutoff_hz, "effective_cutoff_hz")
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) or int(order) < 1: raise GrfCopContractError("order must be an integer >= 1")
    if cutoff <= 0.0: raise GrfCopContractError("cutoff/effective_cutoff_hz must be finite > 0")
    design_hz = cutoff / ((math.sqrt(2.0) - 1.0) ** (1.0 / (2.0 * int(order))))
    fs = fs_in if fs_in is not None else (float(t.size - 1) / float(t[-1] - t[0]) if t.size >= 2 else 0.0)
    min_samples, nyq = 3 * (2 * ((int(order) + 1) // 2) + 1) + 1, 0.5 * fs
    if t.size < min_samples: reason = "short_span"
    elif nyq <= 0.0 or design_hz >= 0.95 * nyq:
        if strict_nyquist: raise SinglePlateNyquistError(f"design cutoff {design_hz:.4f} Hz >= 0.95 * Nyquist {0.95 * nyq:.4f} Hz")
        reason = "nyquist_exceeded"
    else: reason = ""
    prov = FilterProvenance(_RAW_FALLBACK_MODE if reason else _DUAL_PASS_MODE, not reason, cutoff, design_hz, int(order), 2, fs, int(t.size), reason, min_samples)
    if reason: return w.copy(), prov
    sos = signal.butter(int(order), design_hz, fs=fs, btype="low", output="sos")
    return np.asarray(signal.sosfiltfilt(sos, w, axis=0), dtype=np.float64), prov

# fmt: on
def _as_contact_mask(in_contact: ArrayLike | None, n: int | None) -> NDArray[np.bool_]:
    """Precondition: a 1-D boolean contact mask (of length ``n`` when given)."""
    if in_contact is None:
        raise GrfCopContractError("in_contact must be a 1-D boolean sequence, got None")
    mask = np.asarray(in_contact)
    if mask.ndim != 1 or mask.dtype != np.bool_:
        raise GrfCopContractError(
            "in_contact must be a 1-D boolean sequence, "
            f"got dtype {mask.dtype} shape {mask.shape}"
        )
    if n is not None and mask.size != n:
        raise GrfCopContractError(f"in_contact must have length {n}, got {mask.size}")
    return mask


def stance_intervals(in_contact: ArrayLike) -> tuple[tuple[int, int], ...]:
    """Return the half-open ``(start, stop)`` runs where ``in_contact`` is True."""
    mask = _as_contact_mask(in_contact, None)
    padded = np.concatenate(([False], mask, [False])).astype(np.int8)
    edges = np.diff(padded)
    starts, stops = np.flatnonzero(edges > 0), np.flatnonzero(edges < 0)
    return tuple((int(a), int(b)) for a, b in zip(starts, stops, strict=True))


def filter_wrench_per_stance(
    times_s: ArrayLike,
    wrench_6d: ArrayLike,
    in_contact: ArrayLike,
    *,
    effective_cutoff_hz: float,
    fs_hz: float | None = None,
) -> tuple[Array, FilterProvenance]:
    """Zero-phase filter the 6-D wrench within each stance interval (#15776 WP-3).

    Each contiguous ``in_contact`` run is filtered on its own (dual-pass Butterworth
    with the filter's own edge padding), at the sample rate of the whole series, so
    stance load is never smeared into flight frames and the stance edges are not
    pulled toward the zero flight load. Flight frames keep the raw wrench. A run
    too short to filter keeps its raw samples; the provenance ``fallback_reason``
    records how many runs fell back and why (``"short_span:1/2"``). With no stance
    run the result is an explicit raw fallback (``"no_stance"``). ``fs_hz``, when
    given, is the known sample rate (otherwise it is derived from ``times_s``).

    Preconditions (``GrfCopContractError``/``ValueError``): finite strictly
    increasing ``times_s``; finite ``wrench_6d`` of shape ``(T, 6)``; a boolean
    ``in_contact`` of length ``T``. Postcondition: the returned wrench has the
    input shape and equals the input on every flight frame.
    """
    t = _validate_times(times_s)
    w = _as_f64(wrench_6d, "wrench_6d")
    if w.shape != (t.size, 6):
        raise GrfCopContractError(f"wrench_6d must be finite with shape ({t.size}, 6)")
    mask = _as_contact_mask(in_contact, t.size)
    _, base = zero_phase_filter_wrench_6d(
        t, w, fs_hz=fs_hz, effective_cutoff_hz=effective_cutoff_hz
    )
    out = w.copy()
    runs = stance_intervals(mask)
    if not runs or base.sample_rate_hz <= 0.0:
        reason = "no_stance" if not runs else base.fallback_reason
        return out, replace(
            base, mode=_RAW_FALLBACK_MODE, applied=False, fallback_reason=reason
        )
    fallbacks: dict[str, int] = {}
    for start, stop in runs:
        seg, prov = zero_phase_filter_wrench_6d(
            t[start:stop],
            w[start:stop],
            fs_hz=base.sample_rate_hz,
            effective_cutoff_hz=effective_cutoff_hz,
        )
        out[start:stop] = seg
        if not prov.applied:
            fallbacks[prov.fallback_reason] = fallbacks.get(prov.fallback_reason, 0) + 1
    applied = sum(fallbacks.values()) < len(runs)
    reason = "; ".join(
        f"{why}:{count}/{len(runs)}" for why, count in sorted(fallbacks.items())
    )
    mode = _PER_STANCE_MODE if applied else _RAW_FALLBACK_MODE
    return out, replace(base, mode=mode, applied=applied, fallback_reason=reason)


def _restore_raw_where_cop_overshoots(
    raw_w: Array,
    filt_w: Array,
    support: Sequence[frozenset[str] | None],
    prov: FilterProvenance,
    *,
    origin: Vec3,
    ground_z: float,
    release_n: float,
) -> tuple[Array, FilterProvenance]:
    """Keep the raw wrench where filtering invents a CoP the raw data never had (#17395).

    Smoothing cannot place the CoP outside the span of the raw CoPs it averages.
    The Butterworth pass does so near a support change: it mixes in the load of a
    foot that has left the ground, and its undershoot makes ``M / Fz``
    ill-conditioned at toe-off. Such a frame falls back to its raw wrench, so an
    excursion present in the raw data is always kept. The span is taken per axis over
    the contiguous loaded frames that share the same ``support`` (loaded feet, or
    None when out of contact). Restored frames are counted in the provenance.
    """
    loaded = (raw_w[:, 2] >= release_n) & (filt_w[:, 2] >= release_n)
    n, out, restored, start = raw_w.shape[0], filt_w.copy(), 0, 0
    for stop in range(1, n + 1):
        same = stop < n and support[stop] == support[start]
        if same and loaded[stop] == loaded[start]:
            continue
        run, start = slice(start, stop), stop
        if support[run.start] is None or not loaded[run.start]:
            continue
        raw_cop, _ = compute_cop_and_free_moment(raw_w[run], origin, ground_z)
        filt_cop, _ = compute_cop_and_free_moment(filt_w[run], origin, ground_z)
        below = filt_cop < raw_cop.min(axis=0) - _COP_SPAN_TOL_M
        above = filt_cop > raw_cop.max(axis=0) + _COP_SPAN_TOL_M
        overshoot = np.any(below | above, axis=1)
        out[run][overshoot] = raw_w[run][overshoot]
        restored += int(np.count_nonzero(overshoot))
    if not restored:
        return out, prov
    note = f"cop_overshoot:{restored}/{n}"
    reason = "; ".join(part for part in (prov.fallback_reason, note) if part)
    return out, replace(prov, fallback_reason=reason)


def _reduce_contacts_by_foot(
    contacts_by_frame: Sequence[Sequence[ContactPointRecord]],
    *,
    origin: Vec3,
    ground_z: float,
    rel: float,
) -> tuple[Array, list[Vec3 | None], list[Vec3 | None], dict[str, Array]]:
    """Reduce contact frames to total wrench, raw CoP, centroid, and per-foot wrenches."""
    n = len(contacts_by_frame)
    raw_w = np.zeros((n, 6), dtype=np.float64)
    raw_cops: list[Vec3 | None] = []
    centroids: list[Vec3 | None] = []
    foot_raw: dict[str, Array] = {}
    for idx, fc in enumerate(contacts_by_frame):
        nf, nm, r_cop = compute_wrench_cop(
            fc, origin=origin, ground_z=ground_z, min_fz=rel
        )
        raw_w[idx, :3], raw_w[idx, 3:] = nf, nm
        raw_cops.append(r_cop)
        centroids.append(compute_pressure_centroid(fc, ground_z=ground_z))
        by_foot: dict[str, list[ContactPointRecord]] = {}
        for c in fc:
            by_foot.setdefault(c.foot, []).append(c)
        for foot, f_contacts in by_foot.items():
            if foot not in foot_raw:
                foot_raw[foot] = np.zeros((n, 6), dtype=np.float64)
            nf_f, nm_f, _ = compute_wrench_cop(
                f_contacts, origin=origin, ground_z=ground_z, min_fz=rel
            )
            foot_raw[foot][idx, :3], foot_raw[foot][idx, 3:] = nf_f, nm_f
    return raw_w, raw_cops, centroids, foot_raw


def _filter_contact_wrenches_by_foot(
    t: Array,
    raw_w: Array,
    foot_raw: Mapping[str, Array],
    cfg: GrfHysteresisConfig,
    *,
    effective_cutoff_hz: float,
) -> tuple[Array, FilterProvenance]:
    """Filter each foot's wrench over its own loaded stance intervals before summing (#17395).

    Filtering the combined bilateral wrench or keeping dwell frames inside the stance
    mask smears a lifted foot's load into the remaining stance foot's BoS margin.
    """
    t = _validate_times(t)
    w = _as_f64(raw_w, "raw_w")
    if w.shape != (t.size, 6):
        raise GrfCopContractError(f"raw_w must be finite with shape ({t.size}, 6)")
    cutoff = _as_scalar(effective_cutoff_hz, "effective_cutoff_hz")
    if cutoff <= 0.0:
        raise GrfCopContractError("effective_cutoff_hz must be finite > 0")
    if not foot_raw:
        return filter_wrench_per_stance(
            t, w, np.zeros(t.size, dtype=np.bool_), effective_cutoff_hz=cutoff
        )
    filt_w = np.zeros_like(w)
    provs: list[tuple[str, FilterProvenance]] = []
    for foot in sorted(foot_raw):
        fw = _as_f64(foot_raw[foot], f"foot_raw[{foot!r}]")
        if fw.shape != (t.size, 6):
            raise GrfCopContractError(
                f"foot_raw[{foot!r}] must be finite with shape ({t.size}, 6)"
            )
        foot_gate = compute_raw_fz_hysteresis(t, fw[:, 2], cfg)
        foot_stance = np.asarray(foot_gate.in_contact, dtype=np.bool_) & (
            fw[:, 2] >= cfg.release_n
        )
        ffw, fprov = filter_wrench_per_stance(
            t, fw, foot_stance, effective_cutoff_hz=cutoff
        )
        filt_w += ffw
        provs.append((foot, fprov))
    if filt_w.shape != w.shape or not np.all(np.isfinite(filt_w)):
        raise GrfCopContractError("filtered contact wrench must be finite")
    if len(provs) == 1:
        return filt_w, provs[0][1]
    applied = any(p.applied for _, p in provs)
    mode = _PER_STANCE_MODE if applied else _RAW_FALLBACK_MODE
    if not applied and all(p.fallback_reason == "no_stance" for _, p in provs):
        reason = "no_stance"
    else:
        reason = "; ".join(
            f"{ft}:{p.fallback_reason}" for ft, p in provs if p.fallback_reason
        )
    return filt_w, replace(
        provs[0][1], mode=mode, applied=applied, fallback_reason=reason
    )


# fmt: off


def _process_raw_wrench_stream(wrench_6d: ArrayLike, *, fs_hz: float, config: GrfHysteresisConfig, cutoff_hz: float, origin: Vec3, ground_z: float) -> RawWrenchCopStream:
    """Gate, filter and derive plane-z CoP from a raw (T, 6) wrench series (NaN when inactive)."""
    fs = _as_scalar(fs_hz, "fs_hz")
    if fs <= 0.0: raise GrfCopContractError(f"fs_hz must be finite > 0, got {fs_hz!r}")
    w = _as_f64(wrench_6d, "wrench_6d")
    if w.ndim != 2 or w.shape[1] != 6 or w.shape[0] < 1: raise GrfCopContractError(f"wrench_6d must have shape (T>=1, 6), got {w.shape}")
    n = w.shape[0]; t = np.arange(n, dtype=np.float64) / fs
    cfg = config if config is not None else GrfHysteresisConfig(); rel = cfg.release_n
    stance = compute_raw_fz_hysteresis(t, w[:, 2], cfg).in_contact
    filt_w, prov = filter_wrench_per_stance(t, w, stance, effective_cutoff_hz=cutoff_hz, fs_hz=fs)
    support: list[frozenset[str] | None] = [frozenset() if c else None for c in stance]
    filt_w, prov = _restore_raw_where_cop_overshoots(w, filt_w, support, prov, origin=origin, ground_z=ground_z, release_n=rel)
    gate = compute_raw_fz_hysteresis(t, w[:, 2], cfg, filtered_fz_n=filt_w[:, 2])
    active = np.asarray(gate.in_contact, dtype=np.bool_) & (w[:, 2] > rel) & (filt_w[:, 2] > rel)
    alpha = np.asarray(gate.gate_alpha, dtype=np.float64)
    seg_ids, seg = np.full(n, -1, dtype=np.int64), -1
    for k in range(n):
        if active[k]:
            seg += int(k == 0 or not active[k - 1]); seg_ids[k] = seg
    cop_xyz, tz = np.full((n, 3), np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64)
    act_idx = np.flatnonzero(active)
    if act_idx.size:
        cop_act, tz_act = compute_cop_and_free_moment(filt_w[act_idx], origin_m=origin, z_ground_m=ground_z)
        cop_xyz[act_idx], tz[act_idx] = cop_act, tz_act
    return RawWrenchCopStream(tuple(float(v) for v in t), cop_xyz[:, :2].copy(), cop_xyz, seg_ids, tz, active, alpha, w, filt_w, prov, cfg)


def _active_feet(
    contacts: Sequence[ContactPointRecord], rel: float, hulls: Mapping[str, Sequence[Point2D]] | None
) -> set[str]:
    """Return foot labels whose aggregated normal force meets ``rel``."""
    fz_by_foot: dict[str, float] = {}
    for c in contacts:
        if hulls is None or c.foot in hulls:
            fz_by_foot[c.foot] = fz_by_foot.get(c.foot, 0.0) + float(c.force_n[2])
    return {foot for foot, fz in fz_by_foot.items() if fz >= rel}


def _combined_active_hull(active: set[str], hulls: Mapping[str, Sequence[Point2D]]) -> list[Point2D]:
    """Build combined 2D convex hull polygon across active feet."""
    target = active or set(hulls.keys())
    if len(target) == 1:
        return list(hulls[next(iter(target))])
    pts = list(dict.fromkeys(pt for foot in sorted(target) for pt in hulls[foot]))
    if len(pts) < 3:
        return pts
    try:
        hull = ConvexHull(np.asarray(pts, dtype=np.float64))
        return [pts[int(i)] for i in hull.vertices]
    except QhullError:
        return pts


def _evaluate_frame_bos(
    contacts: Sequence[ContactPointRecord], cop: Vec3 | None, in_c: bool,
    hulls: Mapping[str, Sequence[Point2D]] | None, rel: float,
) -> tuple[bool, float, str]:
    """Evaluate BoS validity, signed margin, and contact state without clamping CoP."""
    active = _active_feet(contacts, rel, hulls)
    if not in_c:
        state = "flight"
    elif {"left", "right"}.issubset(active):
        state = "double_support"
    elif active in ({"left"}, {"right"}):
        state = f"{next(iter(active))}_only"
    else:
        state = "stance"
    if not hulls:
        return bool(in_c and cop is not None), 0.0, state
    if not in_c or cop is None:
        return False, 0.0, state
    margin = signed_distance_to_polygon_2d((cop[0], cop[1]), _combined_active_hull(active, hulls))
    return (margin >= 0.0), float(margin), state


def _to_wrench_pairs(w: Array) -> tuple[tuple[Vec3, Vec3], ...]:
    """Convert an (N, 6) wrench array into immutable ((Fx,Fy,Fz), (Mx,My,Mz)) tuples."""
    return tuple(((float(r[0]), float(r[1]), float(r[2])), (float(r[3]), float(r[4]), float(r[5]))) for r in w)


def process_grf_cop_stream(
    times_s: ArrayLike,
    contacts_by_frame: Sequence[Sequence[ContactPointRecord]] | None = None,
    *,
    fs_hz: float | None = None,
    foot_hulls: Mapping[str, Sequence[Point2D]] | None = None,
    config: GrfHysteresisConfig | None = None,
    origin: Vec3 = (0.0, 0.0, 0.0),
    ground_z: float = 0.0,
    cutoff_hz: float = 18.0,
) -> FilteredGrfCopStream | RawWrenchCopStream:
    """Filter 6D contact wrenches (or a raw (T,6) wrench with fs_hz=) before CoP derivation."""
    orig_arr = _as_vec3(origin, "origin")
    ground_z = _as_scalar(ground_z, "ground_z")
    origin = (float(orig_arr[0]), float(orig_arr[1]), float(orig_arr[2]))
    if contacts_by_frame is None:
        if fs_hz is None:
            raise GrfCopContractError("fs_hz is required for raw wrench_6d stream input")
        return _process_raw_wrench_stream(times_s, fs_hz=fs_hz, config=config or GrfHysteresisConfig(), cutoff_hz=cutoff_hz, origin=origin, ground_z=ground_z)
    t = _validate_times(times_s)
    if len(contacts_by_frame) != t.size:
        raise GrfCopContractError("contacts_by_frame length must match times_s")
    cfg = config or GrfHysteresisConfig()
    rel, orig_arr = cfg.release_n, np.asarray(origin, dtype=np.float64)

    raw_w, raw_cops, centroids, foot_raw = _reduce_contacts_by_foot(
        contacts_by_frame, origin=origin, ground_z=ground_z, rel=rel
    )
    filt_w, prov = _filter_contact_wrenches_by_foot(
        t, raw_w, foot_raw, cfg, effective_cutoff_hz=cutoff_hz
    )
    stance = compute_raw_fz_hysteresis(t, raw_w[:, 2], cfg).in_contact
    support = [frozenset(_active_feet(fc, rel, foot_hulls)) if c else None for fc, c in zip(contacts_by_frame, stance, strict=True)]
    filt_w, prov = _restore_raw_where_cop_overshoots(raw_w, filt_w, support, prov, origin=origin, ground_z=ground_z, release_n=rel)
    gate = compute_raw_fz_hysteresis(t, raw_w[:, 2], cfg, filtered_fz_n=filt_w[:, 2])
    g_raw_cops, filt_cops, bos_v, bos_m, states = [], [], [], [], []
    for idx, fc in enumerate(contacts_by_frame):
        ok = gate.in_contact[idx] and float(raw_w[idx, 2]) >= rel
        ff, fm = filt_w[idx, :3], filt_w[idx, 3:]
        cop_arr = center_of_pressure(ff, fm + np.cross(orig_arr, ff), ground_height_m=ground_z, min_fz=rel) if ok else None
        f_cop = None if cop_arr is None else (float(cop_arr[0]), float(cop_arr[1]), float(cop_arr[2]))
        g_raw_cops.append(raw_cops[idx] if ok else None)
        filt_cops.append(f_cop)
        valid, margin, state = _evaluate_frame_bos(fc, f_cop, gate.in_contact[idx], foot_hulls, rel)
        bos_v.append(valid)
        bos_m.append(margin)
        states.append(state)

    return FilteredGrfCopStream(
        tuple(float(v) for v in t), origin, float(ground_z), _to_wrench_pairs(raw_w), _to_wrench_pairs(filt_w),
        tuple(g_raw_cops), tuple(filt_cops), tuple(centroids), gate.in_contact, gate.gate_alpha,
        gate.cop_segment_id, tuple(states), tuple(bos_v), tuple(bos_m), prov, cfg,
    )
# fmt: on
