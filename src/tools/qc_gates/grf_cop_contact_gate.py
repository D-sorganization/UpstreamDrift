"""B3 GRF/CoP lead-side loading and native contact-pair QC gate (#16153).

Manifest blocker: lead-side GRF/CoP loading and native contact-pair consistency (the
diagnostic replay reported 0 native MuJoCo contact pairs while GRF was non-zero). The
gate passes only when, over one swing: weight shifts onto the lead foot and reaches the
configured share at impact, the lead-foot CoP stays inside the foot bounds while that
foot is loaded, normal forces are non-negative, and the native contact-pair count agrees
with the reported ground force on every frame. SI, float64, ``z_up_rh``; explicit
``if/raise`` guards (``python -O`` safe). Never lifts Owner Decision 3A.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Final, Literal

import numpy as np
from numpy.typing import NDArray

from src.tools.qc_gates.driver_impact_and_tee_gate import (
    CANONICAL_FRAME_ID,
    DriverImpactGateInputError,
    _require_finite_scalar,
    _require_float64_array,
    _require_frame,
)

DEFAULT_MIN_LEAD_SHARE_AT_IMPACT: Final[float] = 0.5
DEFAULT_CONTACT_FORCE_THRESHOLD_N: Final[float] = 1.0
DEFAULT_COP_MARGIN_M: Final[float] = 0.01


@dataclass(frozen=True, slots=True)
class GrfCopGateConfig:
    """Gate limits. The share floor may only rise; the other two may only shrink."""

    min_lead_share_at_impact: float = DEFAULT_MIN_LEAD_SHARE_AT_IMPACT
    contact_force_threshold_n: float = DEFAULT_CONTACT_FORCE_THRESHOLD_N
    cop_margin_m: float = DEFAULT_COP_MARGIN_M

    def __post_init__(self) -> None:
        for field in fields(self):
            value = _require_finite_scalar(getattr(self, field.name), field.name)
            canonical = float(field.default)  # type: ignore[arg-type]
            if field.name == "min_lead_share_at_impact":
                if not canonical <= value <= 1.0:
                    raise DriverImpactGateInputError(
                        f"{field.name}={value} outside [{canonical}, 1.0]"
                    )
            elif field.name == "cop_margin_m":
                if not 0.0 <= value <= canonical:
                    raise DriverImpactGateInputError(
                        f"{field.name}={value} outside [0, {canonical}]"
                    )
            elif not 0.0 < value <= canonical:
                raise DriverImpactGateInputError(
                    f"{field.name}={value} outside (0, {canonical}]"
                )


@dataclass(frozen=True, slots=True)
class GrfCopContactReport:
    """B3 report. ``passed`` is True iff ``failure_reasons`` is empty."""

    passed: bool
    lead_share_address: float
    lead_share_impact: float
    cop_outside_frame_count: int
    first_cop_outside_frame: int | None
    grf_without_contact_count: int
    contact_without_grf_count: int
    total_native_pairs: int
    failure_reasons: tuple[str, ...]
    owner_3a_hold_active: Literal[True] = True
    qualification_status: Literal["unqualified_appearance_only"] = (
        "unqualified_appearance_only"
    )


@dataclass(frozen=True, slots=True)
class LeadFootCop:
    """Raw lead-foot input: ``(T, 2)`` CoP in m and ``[[x_min, y_min], [x_max, y_max]]``."""

    cop_xy_m: object
    bounds_xy_m: object


def _require_lead_foot(
    raw: object, frames: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate the lead-foot CoP series and foot bounds; return float64 copies."""
    if not isinstance(raw, LeadFootCop):
        raise DriverImpactGateInputError("lead_foot must be a LeadFootCop")
    cop = _require_float64_array(raw.cop_xy_m, "lead_cop_xy_m", ndim=2, last_dim=2)
    if cop.shape[0] != frames:
        raise DriverImpactGateInputError(
            "force and CoP series must match timestamps_s length"
        )
    return cop, _require_bounds(raw.bounds_xy_m)


def _require_pair_counts(raw: object, frames: int) -> NDArray[np.int64]:
    """Return non-negative integer pair counts with shape ``(frames,)``; reject bool/float."""
    probe = np.asarray(raw)
    if probe.dtype.kind not in "iu":
        raise DriverImpactGateInputError(
            f"native_contact_pair_count dtype {probe.dtype} not allowed"
        )
    if probe.shape != (frames,):
        raise DriverImpactGateInputError(
            f"native_contact_pair_count must have shape ({frames},)"
        )
    if np.any(probe < 0):
        raise DriverImpactGateInputError("native_contact_pair_count must be >= 0")
    return probe.astype(np.int64)


def _require_impact_frame(raw: object, frames: int) -> int:
    """Return ``raw`` as an int index in ``[1, frames)`` so address precedes impact."""
    if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, (int, np.integer)):
        raise DriverImpactGateInputError("impact_frame must be an integer")
    index = int(raw)
    if not 1 <= index < frames:
        raise DriverImpactGateInputError(f"impact_frame={index} outside [1, {frames})")
    return index


def _require_bounds(raw: object) -> NDArray[np.float64]:
    """Return ``[[x_min, y_min], [x_max, y_max]]`` with each min below its max."""
    bounds = _require_float64_array(raw, "lead_foot_bounds_xy_m", ndim=2, last_dim=2)
    if bounds.shape[0] != 2 or np.any(bounds[0] >= bounds[1]):
        raise DriverImpactGateInputError(
            "lead_foot_bounds_xy_m must be [[min], [max]] with min < max"
        )
    return bounds


def _lead_share(lead: float, trail: float) -> float:
    """Lead-foot share of the total vertical load; 0.0 when there is no load."""
    total = lead + trail
    return lead / total + 0.0 if total > 0.0 else 0.0


def evaluate_grf_cop_contact_gate(
    *,
    timestamps_s: object,
    lead_fz_n: object,
    trail_fz_n: object,
    lead_foot: LeadFootCop,
    native_contact_pair_count: object,
    impact_frame: object,
    frame_id: str = CANONICAL_FRAME_ID,
    config: GrfCopGateConfig | None = None,
) -> GrfCopContactReport:
    """B3: lead-side loading, in-foot CoP and native contact pairs agree with the GRF."""
    cfg = config or GrfCopGateConfig()
    _require_frame(frame_id)
    t = _require_float64_array(timestamps_s, "timestamps_s", ndim=1)
    frames = int(t.shape[0])
    if frames < 2 or not np.all(np.diff(t) > 0.0):
        raise DriverImpactGateInputError("timestamps_s: need >= 2 increasing")
    lead = _require_float64_array(lead_fz_n, "lead_fz_n", ndim=1)
    trail = _require_float64_array(trail_fz_n, "trail_fz_n", ndim=1)
    if not lead.shape == trail.shape == t.shape:
        raise DriverImpactGateInputError(
            "force and CoP series must match timestamps_s length"
        )
    cop, bounds = _require_lead_foot(lead_foot, frames)
    pairs = _require_pair_counts(native_contact_pair_count, frames)
    impact = _require_impact_frame(impact_frame, frames)

    thr = cfg.contact_force_threshold_n
    share_address = _lead_share(float(lead[0]), float(trail[0]))
    share_impact = _lead_share(float(lead[impact]), float(trail[impact]))
    loaded = (lead > thr) | (trail > thr)
    lead_loaded = lead > thr
    outside = np.any(
        (cop < bounds[0] - cfg.cop_margin_m) | (cop > bounds[1] + cfg.cop_margin_m),
        axis=1,
    )
    outside &= lead_loaded
    outside_frames = np.flatnonzero(outside)
    grf_without_contact = int(np.count_nonzero(loaded & (pairs == 0)))
    contact_without_grf = int(np.count_nonzero(~loaded & (pairs > 0)))
    total_pairs = int(pairs.sum())

    reasons: list[str] = []
    if np.any(lead < 0.0) or np.any(trail < 0.0):
        reasons.append("B3_NEGATIVE_NORMAL_FORCE")
    if lead[0] + trail[0] <= thr or lead[impact] + trail[impact] <= thr:
        reasons.append("B3_NO_VERTICAL_LOAD")
    else:
        if share_impact < cfg.min_lead_share_at_impact:
            reasons.append("B3_LEAD_LOADING_BELOW_MIN")
        if share_impact <= share_address:
            reasons.append("B3_NO_WEIGHT_SHIFT")
    if outside_frames.size:
        reasons.append("B3_COP_OUTSIDE_LEAD_FOOT")
    if total_pairs == 0:
        reasons.append("B3_ZERO_NATIVE_CONTACT_PAIRS")
    if grf_without_contact:
        reasons.append("B3_GRF_WITHOUT_NATIVE_CONTACT")
    if contact_without_grf:
        reasons.append("B3_NATIVE_CONTACT_WITHOUT_GRF")
    return GrfCopContactReport(
        passed=not reasons,
        lead_share_address=share_address,
        lead_share_impact=share_impact,
        cop_outside_frame_count=int(outside_frames.size),
        first_cop_outside_frame=int(outside_frames[0]) if outside_frames.size else None,
        grf_without_contact_count=grf_without_contact,
        contact_without_grf_count=contact_without_grf,
        total_native_pairs=total_pairs,
        failure_reasons=tuple(reasons),
    )
