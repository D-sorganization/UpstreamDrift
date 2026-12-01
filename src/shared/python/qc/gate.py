"""Five-keyframe visual/physics QC gate (epic #16082, PR-C2, th_f5086f9eb4f5).

Gates Address, Top, Mid-Downswing/ISP, Impact and Follow-Through for grip
closure, mocap overlay sync, arrow visibility, trace continuity, ISP masking
and impact launch. The epic freeze pins gap 5e-3 m, closure residual 1e-10
and dt 1/60 s; capture/render budgets (weld rad, overlay RMSE, arrow px)
stay ``None`` until calibrated and report UNCONFIGURED, never a guessed one.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

from src.shared.python.qc.keyframes import (
    KEYFRAME_ORDER,
    KeyframeName,
    KeyframeObservation,
)


class QcStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    UNCONFIGURED = "unconfigured"


@dataclass(frozen=True)
class QcTolerances:
    """Budget set; unset (None) budgets block certification."""

    grip_position_m: float = 5e-3
    closure_residual: float = 1e-10
    max_frame_dt_s: float = 1.0 / 60.0
    grip_orientation_rad: float | None = None
    overlay_rmse_m: float | None = None
    arrow_min_screen_px: float | None = None

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if value is not None and not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be a positive finite budget")


@dataclass(frozen=True)
class CheckOutcome:
    keyframe: KeyframeName
    check: str
    status: QcStatus
    detail: str


@dataclass(frozen=True)
class QcGateResult:
    outcomes: tuple[CheckOutcome, ...]

    def count(self, status: QcStatus) -> int:
        """Return how many outcomes carry ``status`` in this gate run."""
        return sum(1 for o in self.outcomes if o.status is status)

    @property
    def certifies(self) -> bool:
        """True only when every outcome passed a configured budget."""
        return bool(self.outcomes) and self.count(QcStatus.PASS) == len(self.outcomes)


def _specs(
    obs: KeyframeObservation,
    check: str,
    entries: Sequence[tuple[str, float | None, float | None]],
    extra: Sequence[str] = (),
    minimum: bool = False,
) -> CheckOutcome:
    """Compare reported measurements against budgets: unreported values fail,
    uncalibrated budgets report UNCONFIGURED, FAIL outranks UNCONFIGURED."""
    fails, unconf = list(extra), []
    for label, value, budget in entries:
        if budget is None:
            unconf.append(f"{label} budget unset")
        elif value is None:
            fails.append(f"{label} not reported")
        elif not math.isfinite(value):
            fails.append(f"{label} is not finite ({value!r})")
        elif minimum and value < budget:
            fails.append(f"{label} {value:.4g} below {budget:.4g}")
        elif not minimum and (value < 0.0 or value > budget):
            fails.append(f"{label} {value:.4g} outside 0..{budget:.4g}")
    if fails:
        return CheckOutcome(obs.name, check, QcStatus.FAIL, "; ".join(fails))
    if unconf:
        return CheckOutcome(obs.name, check, QcStatus.UNCONFIGURED, "; ".join(unconf))
    return CheckOutcome(obs.name, check, QcStatus.PASS, "all budgets met")


def _check_grip(obs: KeyframeObservation, tol: QcTolerances) -> CheckOutcome:
    return _specs(
        obs,
        "grip",
        (
            ("gap m", obs.grip_gap_m, tol.grip_position_m),
            ("weld rad", obs.weld_error_rad, tol.grip_orientation_rad),
            ("|J_c v|", obs.velocity_closure, tol.closure_residual),
            ("|J_c a+Jv|", obs.accel_closure, tol.closure_residual),
        ),
    )


def _check_overlay(obs: KeyframeObservation, tol: QcTolerances) -> CheckOutcome:
    sync = obs.overlay_sync_s
    return _specs(
        obs,
        "overlay",
        (
            ("rmse m", obs.overlay_rmse_m, tol.overlay_rmse_m),
            ("sync s", None if sync is None else abs(sync), tol.max_frame_dt_s),
        ),
        () if obs.overlay_present else ("mocap overlay not present in frame",),
    )


def _check_arrows(obs: KeyframeObservation, tol: QcTolerances) -> CheckOutcome:
    px = obs.arrow_screen_px or {}
    return _specs(
        obs,
        "arrows",
        tuple(
            (f"{a} px", px.get(a), tol.arrow_min_screen_px) for a in obs.required_arrows
        ),
        minimum=True,
    )


def _check_trace(obs: KeyframeObservation, tol: QcTolerances) -> CheckOutcome:
    ts = obs.trace_timestamps_s
    gap: float | None = None
    gap_budget = tol.max_frame_dt_s
    extra: tuple[str, ...] = ()
    if ts is None:
        extra = ("trace timestamps not reported",)
    elif len(ts) < 2 or not all(math.isfinite(v) for v in ts):
        extra = ("trace needs at least two finite timestamps",)
    else:
        gaps = tuple(b - a for a, b in zip(ts, ts[1:], strict=False))
        # Only the largest gap feeds the budget, but every gap must be positive:
        # a frozen or rewound frame between valid neighbours is still a break.
        if min(gaps) <= 0.0:
            extra = ("trace timestamps must increase strictly",)
        else:
            gap = max(gaps)
            # A gap is a float64 difference of float64 stamps, so an exact 60 fps
            # clip rounds to a few ulp *over* the nominal period (47 of the 199
            # gaps of k/60 exceed 1/60). Forgive that representation error only:
            # at most 2 ulp of the largest stamp, which is ~1e13 times smaller
            # than the whole extra period a dropped frame adds. Budget stays 1/60.
            gap_budget = tol.max_frame_dt_s + 2.0 * math.ulp(max(ts))
    return _specs(
        obs,
        "trace",
        (
            ("frame dt s", obs.dt_s, tol.max_frame_dt_s),
            ("gap s", gap, gap_budget),
        ),
        extra,
    )


def _check_impact(obs: KeyframeObservation, tol: QcTolerances) -> CheckOutcome:
    speed, spin = obs.ball_speed_mps, obs.ball_spin_rpm
    if speed is None or spin is None:
        return _specs(obs, "impact", (), ("impact audit not reported",))
    extra: list[str] = []
    if not math.isfinite(speed) or speed <= 0.0:
        extra.append("ball speed must be finite and positive")
    if not math.isfinite(spin):
        extra.append("post-impact spin must be finite")
    return _specs(obs, "impact", (), extra)


def _check_isp(obs: KeyframeObservation, tol: QcTolerances) -> CheckOutcome:
    if obs.isp_valid is None:
        return CheckOutcome(
            obs.name, "isp", QcStatus.UNCONFIGURED, "isp_valid mask not reported"
        )
    extra = () if obs.isp_valid else ("isp_valid mask false at the ISP keyframe",)
    return _specs(obs, "isp", (), extra)


_GA = (_check_grip, _check_overlay, _check_arrows)

KEYFRAME_CHECKS: dict[KeyframeName, tuple[Callable[..., CheckOutcome], ...]] = {
    KeyframeName.ADDRESS: _GA,
    KeyframeName.TOP: (*_GA, _check_trace),
    KeyframeName.MID_DOWNSWING_ISP: (*_GA, _check_trace, _check_isp),
    KeyframeName.IMPACT: (*_GA, _check_trace, _check_impact),
    KeyframeName.FOLLOW_THROUGH: (*_GA, _check_trace),
}


def run_five_keyframe_qc(
    observations: Sequence[KeyframeObservation],
    tolerances: QcTolerances,
) -> QcGateResult:
    """Audit the five mandated keyframes; precondition is exactly one
    ``KeyframeObservation`` per keyframe (else ValueError/TypeError). One
    outcome per (keyframe, check); certification is fail-closed.
    """
    if not isinstance(tolerances, QcTolerances):
        raise TypeError("tolerances must be a QcTolerances instance")
    if any(not isinstance(o, KeyframeObservation) for o in observations):
        raise TypeError("observations must be KeyframeObservation records")
    by_name = {obs.name: obs for obs in observations}
    if set(by_name) != set(KEYFRAME_ORDER) or len(observations) != len(by_name):
        raise ValueError("expected exactly one observation per keyframe")
    outcomes = tuple(
        check(by_name[keyframe], tolerances)
        for keyframe in KEYFRAME_ORDER
        for check in KEYFRAME_CHECKS[keyframe]
    )
    return QcGateResult(outcomes)
