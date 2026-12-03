"""Momentum & Energy Ledger Slice 4: 3D viewer overlay linkage (#15692)."""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from numbers import Integral, Real
from types import MappingProxyType
from typing import Any, Final

from src.shared.python.body_part_viz.series_validation import validate_strictly_increasing_times  # fmt: skip
from src.shared.python.body_part_viz.viewer_strobe_controls import (  # fmt: skip
    BodyPartVisibilityState,
    CurledTorqueArrowSpec,
    FrozenClubStrobeSeries,
)
from src.shared.python.physics.energy_ledger_contract import UNAVAILABLE, EnergyLedgerSeries, LedgerScalar, UnavailableType  # fmt: skip

MAX_SIMULTANEOUS_OVERLAY_FAMILIES: Final[int] = 2
_ZTCF_STATUSES: Final[frozenset[str]] = frozenset({"not_requested", "available", "gated_unavailable"})  # fmt: skip
_DECOMP_FLAGS: Final[tuple[str, ...]] = ("kinetic", "potential", "actuator_work", "dissipation", "external_work", "linear_momentum", "angular_momentum")  # fmt: skip
_WORK_FLAGS: Final[tuple[str, ...]] = ("actuator_work", "external_work", "dissipation")
_TWO_PI: Final[float] = 2.0 * math.pi


class OverlayFamily(str, Enum):
    """Canonical 3D viewer overlay families linked to the energy ledger."""

    WORK_RATE = "work_rate"
    IMPULSE_FORCE = "impulse_force"
    TORQUE_COUPLE = "torque_couple"
    ZTCF_ZVCF_DECOMPOSITION = "ztcf_zvcf_decomposition"
    MOMENTUM_TRACE = "momentum_trace"


def _is_finite(val: object) -> bool:
    """Return True if ``val`` is a finite real number excluding booleans."""
    return isinstance(val, Real) and not isinstance(val, bool) and math.isfinite(val)


def _nonneg_int(val: object, label: str) -> int:
    """Validate non-negative integer (excluding bool) and return ``int``."""
    if isinstance(val, bool) or not isinstance(val, Integral):
        raise TypeError(f"{label} must be an integer")
    if int(val) < 0:
        raise ValueError(f"{label} must be non-negative")
    return int(val)


def _check_scalar(val: object, label: str, *, nonneg: bool = False) -> None:
    """Validate that a ledger scalar is ``UNAVAILABLE`` or a finite float."""
    if val is UNAVAILABLE or isinstance(val, UnavailableType):
        return
    if not _is_finite(val):
        raise ValueError(f"{label} must be UNAVAILABLE or a finite float")
    if nonneg and float(val) < -1e-15:  # type: ignore[arg-type]
        raise ValueError(f"{label} must be non-negative")


def _normalize_families(
    raw: Sequence[OverlayFamily | str],
) -> tuple[OverlayFamily, ...]:
    """Normalize, deduplicate preserving order, and enforce the 2-family cap."""
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise TypeError("selected_families must be a sequence of OverlayFamily")
    ordered: list[OverlayFamily] = []
    for item in raw:
        fam = item if isinstance(item, OverlayFamily) else OverlayFamily(item)
        if fam not in ordered:
            ordered.append(fam)
    if len(ordered) > MAX_SIMULTANEOUS_OVERLAY_FAMILIES:
        raise ValueError(f"at most {MAX_SIMULTANEOUS_OVERLAY_FAMILIES} simultaneous overlay families allowed")  # fmt: skip
    return tuple(ordered)


def _to_json(val: Any) -> Any:
    """Recursively convert frozen linkage contracts and sentinels to JSON."""
    if isinstance(val, Enum):
        return val.value
    if val is UNAVAILABLE or isinstance(val, UnavailableType):
        return "UNAVAILABLE"
    if is_dataclass(val) and not isinstance(val, type):
        return {f.name: _to_json(getattr(val, f.name)) for f in fields(val)}
    if isinstance(val, Mapping):
        return {str(k): _to_json(val[k]) for k in sorted(val)}
    return [_to_json(item) for item in val] if isinstance(val, (tuple, list)) else val


class _JsonContract:
    """Shared deterministic JSON serialization mixin."""

    def to_dict(self) -> dict[str, Any]:
        """Serialize contract to a deterministic JSON-compatible dict."""
        return dict(_to_json(self))


@dataclass(frozen=True)
class OverlayLinkageRequest(_JsonContract):
    """Validated request linking up to two overlay families to viewer frames."""

    selected_families: tuple[OverlayFamily, ...] = ()
    ztcf_zvcf_provenance_ok: bool = False
    time_tolerance_s: float = 1e-6
    frame_timestamps_s: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        """Validate family cap, provenance flag, tolerance, and timestamps."""
        fams = _normalize_families(self.selected_families)
        if not isinstance(self.ztcf_zvcf_provenance_ok, bool):
            raise TypeError("ztcf_zvcf_provenance_ok must be a bool")
        tol = self.time_tolerance_s
        if not _is_finite(tol) or float(tol) < 0.0:
            raise ValueError("time_tolerance_s must be a non-negative finite float")
        ts = self.frame_timestamps_s
        times = None if ts is None else validate_strictly_increasing_times(ts)
        object.__setattr__(self, "selected_families", fams)
        object.__setattr__(self, "time_tolerance_s", float(tol))
        object.__setattr__(self, "frame_timestamps_s", times)


@dataclass(frozen=True)
class ViewerOverlayAudit(_JsonContract):
    """Audit summary for #15663 viewer contracts, family cap, and ZTCF+ZVCF gating."""

    passed: bool
    requested_families: tuple[OverlayFamily, ...]
    family_count: int
    cap_respected: bool
    ztcf_zvcf_status: str
    visibility_valid: bool
    strobe_count: int
    torque_arrow_count: int
    violations: tuple[str, ...] = ()
    ztcf_zvcf_reason: str = ""

    def __post_init__(self) -> None:
        """Enforce audit consistency invariants."""
        if self.passed != (len(self.violations) == 0) or self.family_count != len(self.requested_families):  # fmt: skip
            raise ValueError("audit passed/family_count invariant mismatch")
        if self.ztcf_zvcf_status not in _ZTCF_STATUSES:
            raise ValueError(f"invalid ztcf_zvcf_status: {self.ztcf_zvcf_status!r}")
        _nonneg_int(self.strobe_count, "strobe_count")
        _nonneg_int(self.torque_arrow_count, "torque_arrow_count")


@dataclass(frozen=True)
class LinkedViewerFrame(_JsonContract):
    """Single viewer frame synchronized to its nearest energy ledger step."""

    frame_index: int
    time_s: float
    ledger_step_index: int
    kinetic_energy_j: LedgerScalar
    potential_energy_j: LedgerScalar
    mechanical_work_rate_w: LedgerScalar
    decomposition_status: str
    active_families: tuple[OverlayFamily, ...]

    def __post_init__(self) -> None:
        """Validate frame indices, timestamp, scalar channels, and family cap."""
        _nonneg_int(self.frame_index, "frame_index")
        _nonneg_int(self.ledger_step_index, "ledger_step_index")
        if not _is_finite(self.time_s):
            raise ValueError("time_s must be a finite float")
        _check_scalar(self.kinetic_energy_j, "kinetic_energy_j", nonneg=True)
        _check_scalar(self.potential_energy_j, "potential_energy_j")
        _check_scalar(self.mechanical_work_rate_w, "mechanical_work_rate_w")
        if self.decomposition_status not in _ZTCF_STATUSES or len(self.active_families) > MAX_SIMULTANEOUS_OVERLAY_FAMILIES:  # fmt: skip
            raise ValueError("invalid decomposition_status or active_families cap")


@dataclass(frozen=True)
class LedgerViewerLinkageBundle(_JsonContract):
    """Complete audited linkage bundle of viewer frames and provenance."""

    audit: ViewerOverlayAudit
    linked_frames: tuple[LinkedViewerFrame, ...]
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate audit, non-empty linked frames, and freeze provenance."""
        frames = tuple(self.linked_frames)
        if not isinstance(self.audit, ViewerOverlayAudit) or not frames or not all(isinstance(f, LinkedViewerFrame) for f in frames):  # fmt: skip
            raise ValueError("audit and non-empty LinkedViewerFrame tuple required")
        if not isinstance(self.provenance, Mapping):
            raise TypeError("provenance must be a mapping")
        object.__setattr__(self, "linked_frames", frames)
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))


def _check_overlays(visibility: object, strobes: object, arrows: object, times: tuple[float, ...] | None, tol: float) -> tuple[bool, int, int, tuple[str, ...]]:  # fmt: skip
    """Validate #15663 visibility, strobes, and curled torque arrows."""
    errs: list[str] = []
    vis_ok = isinstance(visibility, BodyPartVisibilityState) and all(
        _is_finite(v) and 0.0 <= float(v) <= 1.0
        for v in (
            visibility.default_opacity,
            *visibility.segment_opacity.values(),
        )  # fmt: skip
    )
    if not vis_ok:
        errs.append("invalid #15663 BodyPartVisibilityState")
    s_n = 0
    if strobes is not None:
        if not isinstance(strobes, FrozenClubStrobeSeries):
            errs.append("strobes must be a FrozenClubStrobeSeries or None")
        else:
            s_n, prev_i, prev_t = len(strobes.samples), -1, None
            for idx, s in enumerate(strobes.samples):
                if s.frame_idx <= prev_i or (prev_t is not None and s.time_s <= prev_t):
                    errs.append(f"strobe sample {idx} breaks monotonic ordering")
                prev_i, prev_t = s.frame_idx, s.time_s
                if times is not None and (s.frame_idx >= len(times) or abs(s.time_s - times[s.frame_idx]) > tol):  # fmt: skip
                    errs.append(f"strobe sample {idx} out of bounds or tolerance {tol:.3e} s")  # fmt: skip
    a_n = 0
    if isinstance(arrows, (str, bytes)) or not isinstance(arrows, Sequence):
        errs.append("arrows must be a sequence of CurledTorqueArrowSpec")
    else:
        a_n = len(arrows)
        for idx, a in enumerate(arrows):
            if not isinstance(a, CurledTorqueArrowSpec):
                errs.append(f"arrows[{idx}] is not a CurledTorqueArrowSpec")
            elif a.curl_direction != ("ccw" if a.signed_torque_nm >= 0.0 else "cw") or not (0.0 <= a.sweep_angle_rad < _TWO_PI):  # fmt: skip
                errs.append(f"arrows[{idx}] curl_direction/sweep mismatch")
    return vis_ok, s_n, a_n, tuple(errs)


def _eval_ztcf_zvcf(fams: tuple[OverlayFamily, ...], prov_ok: bool, series: EnergyLedgerSeries | None) -> tuple[str, str]:  # fmt: skip
    """Evaluate Slice 1 ZTCF+ZVCF provenance and finite channel availability."""
    if OverlayFamily.ZTCF_ZVCF_DECOMPOSITION not in fams:
        return "not_requested", ""
    if not prov_ok:
        return "gated_unavailable", "ZTCF+ZVCF provenance not verified (ztcf_zvcf_provenance_ok=False)"  # fmt: skip
    if series is not None:
        av = series.availability
        missing = [f for f in _DECOMP_FLAGS if not getattr(av, f)]
        if missing:
            return "gated_unavailable", f"unavailable ledger channels: {', '.join(missing)}"  # fmt: skip
    return "available", ""


def audit_viewer_overlay_contract(
    visibility: BodyPartVisibilityState,
    strobes: FrozenClubStrobeSeries | None,
    arrows: Sequence[CurledTorqueArrowSpec],
    request: OverlayLinkageRequest,
    *,
    series: EnergyLedgerSeries | None = None,
) -> ViewerOverlayAudit:
    """Audit #15663 visibility, strobes, torque arrows, 2-family cap, and ZTCF+ZVCF gating."""
    if not isinstance(request, OverlayLinkageRequest):
        raise TypeError("request must be an OverlayLinkageRequest")
    fams = tuple(dict.fromkeys(request.selected_families))
    cap_ok = len(fams) <= MAX_SIMULTANEOUS_OVERLAY_FAMILIES
    vis_ok, s_n, a_n, o_errs = _check_overlays(visibility, strobes, arrows, request.frame_timestamps_s, request.time_tolerance_s)  # fmt: skip
    errs = (() if cap_ok else (f"overlay count {len(fams)} > {MAX_SIMULTANEOUS_OVERLAY_FAMILIES}",)) + o_errs  # fmt: skip
    z_st, z_why = _eval_ztcf_zvcf(fams, request.ztcf_zvcf_provenance_ok, series)
    return ViewerOverlayAudit(not errs, fams, len(fams), cap_ok, z_st, vis_ok, s_n, a_n, errs, z_why)  # fmt: skip


def _compute_work_rates(series: EnergyLedgerSeries) -> tuple[LedgerScalar, ...]:
    """Compute per-step mechanical work rate (W), preserving UNAVAILABLE."""
    steps, av = series.steps, series.availability
    if len(steps) < 2 or not all(getattr(av, f) for f in _WORK_FLAGS):
        return tuple(UNAVAILABLE for _ in steps)
    w_net: list[float] = []
    for s in steps:
        wa, we, wd = s.actuator_work_j, s.external_work_j, s.dissipation_j
        if isinstance(wa, UnavailableType) or isinstance(we, UnavailableType) or isinstance(wd, UnavailableType):  # fmt: skip
            return tuple(UNAVAILABLE for _ in steps)
        w_net.append(float(wa) + float(we) - float(wd))
    n = len(steps)
    return tuple(
        (w_net[hi] - w_net[lo]) / (steps[hi].time_s - steps[lo].time_s)
        for i in range(n)
        for lo, hi in [
            ((0, 1) if i == 0 else ((n - 2, n - 1) if i == n - 1 else (i - 1, i + 1)))
        ]  # fmt: skip
    )


def _match_step_indices(ledger_times: tuple[float, ...], frame_times: tuple[float, ...], tol_s: float) -> tuple[int, ...]:  # fmt: skip
    """Map viewer timestamps to nearest ledger step indices within tolerance."""
    matched, prev, n = [], -1, len(ledger_times)
    for f_idx, t_f in enumerate(frame_times):
        pos = bisect.bisect_left(ledger_times, t_f)
        best = min((i for i in (pos - 1, pos) if 0 <= i < n), key=lambda i: abs(ledger_times[i] - t_f))  # fmt: skip
        if abs(ledger_times[best] - t_f) > tol_s or best < prev:
            raise ValueError(f"frame {f_idx} time {t_f:.6f}s violates tolerance {tol_s:.3e}s or monotonicity")  # fmt: skip
        prev = best
        matched.append(best)
    return tuple(matched)


def bind_ledger_to_viewer_frames(
    series: EnergyLedgerSeries,
    request: OverlayLinkageRequest,
    visibility: BodyPartVisibilityState,
    strobes: FrozenClubStrobeSeries | None,
    arrows: Sequence[CurledTorqueArrowSpec] = (),
) -> LedgerViewerLinkageBundle:
    """Bind an EnergyLedgerSeries to synchronized viewer frames with fail-closed audit."""
    if not isinstance(series, EnergyLedgerSeries) or not isinstance(request, OverlayLinkageRequest):  # fmt: skip
        raise TypeError("series must be EnergyLedgerSeries and request must be OverlayLinkageRequest")  # fmt: skip
    l_times = tuple(s.time_s for s in series.steps)
    f_times = l_times if request.frame_timestamps_s is None else request.frame_timestamps_s  # fmt: skip
    req = (
        request
        if request.frame_timestamps_s is not None
        else OverlayLinkageRequest(  # fmt: skip
            request.selected_families,
            request.ztcf_zvcf_provenance_ok,
            request.time_tolerance_s,
            f_times,  # fmt: skip
        )
    )
    audit = audit_viewer_overlay_contract(visibility, strobes, arrows, req, series=series)  # fmt: skip
    if not audit.passed:
        raise ValueError("; ".join(audit.violations))
    s_idxs, rates = _match_step_indices(l_times, f_times, req.time_tolerance_s), _compute_work_rates(series)  # fmt: skip
    frames = tuple(
        LinkedViewerFrame(
            f_i,
            t_f,
            s_i,
            series.steps[s_i].kinetic_j,
            series.steps[s_i].potential_j,
            rates[s_i],
            audit.ztcf_zvcf_status,
            audit.requested_families,
        )  # fmt: skip
        for f_i, (t_f, s_i) in enumerate(zip(f_times, s_idxs, strict=True))
    )
    prov: dict[str, Any] = {
        "schema_version": series.schema_version, "engine": series.engine, "issue": 15692,
        "ztcf_zvcf_provenance_ok": req.ztcf_zvcf_provenance_ok, "ztcf_zvcf_status": audit.ztcf_zvcf_status,
        "ztcf_zvcf_reason": audit.ztcf_zvcf_reason, "time_tolerance_s": req.time_tolerance_s,
        "frame_count": len(frames), "ledger_step_count": len(series.steps),
    }  # fmt: skip
    return LedgerViewerLinkageBundle(audit=audit, linked_frames=frames, provenance=prov)
