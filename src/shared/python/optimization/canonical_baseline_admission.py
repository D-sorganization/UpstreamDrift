"""Canonical-v2 MuJoCo baseline admission contract and gate (#15808 WP-1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
import math
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import ConvexHull

from src.shared.python.biomechanics.cop_grf_replay_harness import point_in_polygon_2d
from src.shared.python.optimization._finite_array import finite_real_array
from src.shared.python.optimization.admission import PREREGISTERED_TOLERANCES as _TOL
from src.shared.python.optimization import root_wrench_audit as _rwa

BADGE_FORWARD_REPLAYED: Literal["forward-replayed"] = "forward-replayed"
BADGE_ALLOCATION_ONLY: Literal["allocation-only"] = "allocation-only"
ReplayEvidenceBadge = Literal["forward-replayed", "allocation-only"]
_CH = ("feedforward", "intervention", "balance_correction", "saturation", "realized")
_GATES = (
    ("root_force", "max_root_force_bw", "root_force_bw_fraction"),
    ("root_moment", "max_root_moment_bw_height", "root_moment_bw_height_fraction"),
    ("impact_impulse_error", "impact_impulse_error", "impact_impulse_error_fraction"),
    ("stance_slip", "max_stance_slip_m", "stance_slip_m"),
    ("grip_weld_gap", "max_grip_weld_gap_m", "grip_weld_gap_m"),
    ("phase_feedback_rms", "feedback_rms_capacity", "feedback_rms_capacity_fraction"),
)


def _real(val: object, name: str) -> float:
    """Return ``val`` as a float; refuse bool (``True`` would become 1.0) and non-reals."""
    if isinstance(val, bool | np.bool_) or not isinstance(val, int | float | np.number):
        raise TypeError(f"{name} must be a real number, not {type(val).__name__}")
    return float(val)


def _arr(val: ArrayLike, name: str, shape: tuple[int, ...]) -> NDArray[np.float64]:
    """Coerce ``val`` to finite float64 and enforce exact ``shape``."""
    arr = finite_real_array(val, name)
    if arr.shape != shape:
        raise ValueError(f"{name} shape {arr.shape} != expected {shape}")
    return arr


def _times(times_s: ArrayLike, n: int | None = None) -> NDArray[np.float64]:
    """Validate strictly increasing 1D time base."""
    t = finite_real_array(times_s, "times_s")
    if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) <= 0) or (n and t.size != n):
        raise ValueError("times_s must be strictly increasing 1D of matching length")
    return t


def _mask(mask: ArrayLike | None, n: int) -> NDArray[np.bool_]:
    """Resolve optional boolean mask into a validated length-``n`` array."""
    if mask is None:
        return np.ones(n, dtype=bool)
    arr = np.asarray(mask, dtype=bool)
    if arr.shape != (n,) or int(np.count_nonzero(arr)) < 2:
        raise ValueError("mask must be boolean with >= 2 valid samples")
    return arr


def _phase_windows(phases: object) -> dict[str, tuple[float, float]]:
    """Validate named ``(start_s, end_s)`` swing-phase windows, start < end."""
    if not isinstance(phases, Mapping) or not phases:
        raise ValueError("swing phases must be a non-empty mapping of windows")
    windows: dict[str, tuple[float, float]] = {}
    for name, window in phases.items():
        if not isinstance(name, str) or not name:
            raise TypeError(f"phase names must be non-empty strings, got {name!r}")
        if not isinstance(window, Sequence) or len(window) != 2:
            raise ValueError(f"phase {name!r} needs a (start_s, end_s) pair")
        for bound in window:
            if isinstance(bound, bool) or not isinstance(bound, int | float):
                raise TypeError(f"phase {name!r} bounds must be real numbers")
        lo, hi = float(window[0]), float(window[1])
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f"phase {name!r} needs finite start < end")
        windows[name] = (lo, hi)
    return windows


@dataclass(frozen=True)
class BaselineAdmissionThresholds:
    """Preregistered admission thresholds for a canonical-v2 MuJoCo baseline."""

    root_force_bw_fraction: float = _TOL["root_force_bw_fraction"]
    root_moment_bw_height_fraction: float = _TOL["root_moment_bw_height_fraction"]
    impact_impulse_error_fraction: float = _TOL["impact_impulse_error_fraction"]
    stance_slip_m: float = _TOL["stance_slip_m"]
    grip_weld_gap_m: float = _TOL["grip_weld_gap_m"]
    replay_joint_rms_deg: float = 2.0
    centroidal_force_bw_fraction: float = _TOL["root_force_bw_fraction"]
    centroidal_moment_bw_height_fraction: float = _TOL["root_moment_bw_height_fraction"]
    feedback_rms_capacity_fraction: float = _TOL["feedback_rms_capacity_fraction"]
    cop_min_load_bw_fraction: float = 0.01

    def __post_init__(self) -> None:
        """Enforce positive finite values and prohibit loosening beyond contract."""
        for f in fields(self):
            _real(getattr(self, f.name), f.name)
        rf, rm = _TOL["root_force_bw_fraction"], _TOL["root_moment_bw_height_fraction"]
        ceils = {**_TOL, "centroidal_force_bw_fraction": rf}
        ceils["centroidal_moment_bw_height_fraction"] = rm
        for name, ceil in ceils.items():
            v = getattr(self, name)
            if not (math.isfinite(v) and 0.0 < v <= ceil + 1e-12):
                raise ValueError(f"{name}={v!r} outside (0, {ceil}]")
        if not (
            math.isfinite(self.cop_min_load_bw_fraction)
            and self.cop_min_load_bw_fraction >= 0.0
        ):
            raise ValueError("cop_min_load_bw_fraction must be finite and >= 0")

    @property
    def replay_joint_rms_rad(self) -> float:
        """Return replay joint RMS limit in radians."""
        return math.radians(self.replay_joint_rms_deg)


@dataclass(frozen=True)
class TorqueChannelDecomposition:
    """Strictly separated torque channels with accounting identity and work audit."""

    feedforward: NDArray[np.float64]
    intervention: NDArray[np.float64]
    balance_correction: NDArray[np.float64]
    saturation: NDArray[np.float64]
    realized: NDArray[np.float64]
    identity_atol: float = 1e-9

    def __post_init__(self) -> None:
        """Freeze channel arrays and fail closed if the torque identity breaks."""
        _real(self.identity_atol, "identity_atol")
        if not (math.isfinite(self.identity_atol) and self.identity_atol >= 0.0):
            raise ValueError("identity_atol must be finite and >= 0")
        arrs = [finite_real_array(getattr(self, n), n).copy() for n in _CH]
        sh = arrs[0].shape
        if len(sh) != 2 or sh[0] < 2 or sh[1] < 1 or any(a.shape != sh for a in arrs):
            raise ValueError(f"torque channels must share 2D (N>=2, J>=1), got {sh}")
        for name, a in zip(_CH, arrs, strict=True):
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        if not np.allclose(arrs[4], sum(arrs[:4]), rtol=0.0, atol=self.identity_atol):
            raise ValueError("realized torque must equal sum of separated channels")

    def feedback_rms_normalized(
        self, cap_nm: float | ArrayLike, mask: ArrayLike | None = None
    ) -> float:
        """Compute capacity-normalized RMS of phase ``balance_correction`` torque."""
        cap = finite_real_array(cap_nm, "torque_capacity_nm")
        n, j = self.balance_correction.shape
        if np.any(cap <= 0.0) or cap.ndim > 1 or (cap.ndim == 1 and cap.shape != (j,)):
            raise ValueError(f"torque_capacity_nm must be positive scalar or ({j},)")
        r = self.balance_correction[_mask(mask, n)] / cap
        return float(np.sqrt(np.mean(r * r)))

    def phase_feedback_rms_normalized(
        self,
        cap_nm: float | ArrayLike,
        times_s: ArrayLike,
        phases: Mapping[str, tuple[float, float]],
        mask: ArrayLike | None = None,
    ) -> dict[str, float]:
        """Capacity-normalized ``balance_correction`` RMS for each swing phase.

        Preconditions: ``phases`` maps non-empty names to finite
        ``(start_s, end_s)`` windows with start < end, and every phase holds at
        least two samples inside ``mask`` (else ``ValueError`` naming it; a
        phase outside the admitted interval is not silently skipped).
        Postcondition: one value per phase, in the mapping's order.
        """
        t = _times(times_s, self.balance_correction.shape[0])
        base = _mask(mask, t.size)
        rms: dict[str, float] = {}
        for name, (lo, hi) in _phase_windows(phases).items():
            sel = base & (t >= lo) & (t <= hi)
            if int(np.count_nonzero(sel)) < 2:
                raise ValueError(f"phase {name!r} has fewer than 2 admitted samples")
            rms[name] = self.feedback_rms_normalized(cap_nm, sel)
        return rms

    def mechanical_work_audit(
        self, times_s: ArrayLike, qd_rad_s: ArrayLike, mask: ArrayLike | None = None
    ) -> dict[str, float]:
        """Audit per-channel mechanical work (Joules) and conservation closure."""
        t = _times(times_s, self.realized.shape[0])
        s = _mask(mask, t.size)
        qs, ts = _arr(qd_rad_s, "qd", self.realized.shape)[s], t[s]
        w: dict[str, float] = {}
        for n in _CH:
            w[f"{n}_j"] = float(np.trapezoid((getattr(self, n)[s] * qs).sum(1), ts))
        parts = sum(w[f"{n}_j"] for n in _CH[:4])
        w["work_closure_error_j"] = abs(w["realized_j"] - parts)
        d = max(abs(w["realized_j"]), 1e-12)
        w["feedback_work_share"] = abs(w["balance_correction_j"]) / d
        return w


@dataclass(frozen=True)
class AdmittedIntervalRecord:
    """Cropped admitted interval with per-frame validity mask and evidence badge."""

    admitted_start_s: float
    admitted_end_s: float
    frame_valid_mask: tuple[bool, ...]
    badge: ReplayEvidenceBadge
    downgrade_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate interval ordering, mask size, and replay-evidence badge."""
        s, e = self.admitted_start_s, self.admitted_end_s
        if not (math.isfinite(s) and math.isfinite(e) and s < e):
            raise ValueError("admitted interval requires finite start < end")
        badges = (BADGE_FORWARD_REPLAYED, BADGE_ALLOCATION_ONLY)
        if len(self.frame_valid_mask) < 2 or self.badge not in badges:
            raise ValueError("invalid frame_valid_mask or badge")
        bad = self.n_valid_frames < 2 or self.downgrade_reasons
        if self.badge == BADGE_FORWARD_REPLAYED and bad:
            raise ValueError("forward-replayed requires >=2 valid frames")

    @property
    def n_valid_frames(self) -> int:
        """Number of frames marked valid inside the admitted interval."""
        return sum(self.frame_valid_mask)

    @classmethod
    def build(
        cls,
        times_s: ArrayLike,
        *,
        candidate_interval: tuple[float, float] | None = None,
        replay_passed: bool,
        downgrade_reasons: Sequence[str] = (),
    ) -> AdmittedIntervalRecord:
        """Crop ``times_s`` to ``candidate_interval`` and assign replay badge."""
        t = _times(times_s)
        s, e = candidate_interval or (float(t[0]), float(t[-1]))
        if not (math.isfinite(s) and math.isfinite(e) and t[0] <= s < e <= t[-1]):
            raise ValueError("candidate_interval must lie within [t[0], t[-1]]")
        inside = (t >= s) & (t <= e)
        reasons = tuple(downgrade_reasons) or (() if replay_passed else ("shortfall",))
        ok = replay_passed and int(np.count_nonzero(inside)) >= 2 and not reasons
        b: ReplayEvidenceBadge = BADGE_FORWARD_REPLAYED if ok else BADGE_ALLOCATION_ONLY
        return cls(float(s), float(e), tuple(bool(x) for x in inside), b, reasons)

    def badge_for_time(self, time_s: float) -> ReplayEvidenceBadge:
        """Issue ``self.badge`` inside the interval and ``allocation-only`` outside."""
        ok = self.admitted_start_s <= time_s <= self.admitted_end_s
        return self.badge if ok else BADGE_ALLOCATION_ONLY

    def crop_array(self, values: ArrayLike) -> NDArray[np.float64]:
        """Slice leading time axis of ``values`` to valid frames."""
        arr = finite_real_array(values, "values")
        if arr.shape[0] != len(self.frame_valid_mask):
            raise ValueError(f"expected leading dim {len(self.frame_valid_mask)}")
        return arr[np.asarray(self.frame_valid_mask, dtype=bool)]


@dataclass(frozen=True)
class BaselineAdmissionInput:
    """All physical, contact, replay, and torque inputs for baseline admission."""

    times_s: ArrayLike
    body_weight_n: float
    height_m: float
    impact_time_s: float
    impact_window_s: float
    root_wrench: ArrayLike
    impact_impulse_realized: float | ArrayLike
    impact_impulse_reference: float | ArrayLike
    stance_slip_m: ArrayLike
    grip_weld_gap_m: ArrayLike
    reference_q_rad: ArrayLike
    replay_q_rad: ArrayLike | None
    qd_rad_s: ArrayLike
    torque_decomposition: TorqueChannelDecomposition
    torque_capacity_nm: float | ArrayLike
    cop_xy_m: ArrayLike
    foot_normal_forces_n: Mapping[str, ArrayLike]
    foot_support_hulls_m: Mapping[str, Sequence[tuple[float, float]]]
    centroidal_momentum_dot: ArrayLike
    external_wrench_com: ArrayLike
    candidate_interval_s: tuple[float, float] | None = None
    root_wrench_causes: Mapping[str, ArrayLike] = field(default_factory=dict)
    swing_phases_s: Mapping[str, tuple[float, float]] | None = None


@dataclass(frozen=True)
class CanonicalBaselineAdmissionResult:
    """Admission verdict, named blockers, cropped interval, and full diagnostics."""

    admitted: bool
    blockers: tuple[str, ...]
    interval_record: AdmittedIntervalRecord
    root_wrench_audit: _rwa.RootWrenchAudit
    metrics: dict[str, float]
    mechanical_work_audit: dict[str, float]
    thresholds: BaselineAdmissionThresholds

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable summary of verdict, blockers, and diagnostics."""
        r = self.interval_record
        return {
            "admitted": self.admitted,
            "blockers": list(self.blockers),
            "interval_record": {**asdict(r), "n_valid_frames": r.n_valid_frames},
            "metrics": dict(self.metrics),
            "mechanical_work_audit": dict(self.mechanical_work_audit),
            "root_wrench_audit": self.root_wrench_audit.to_dict(),
        }


def _check_cop(
    inp: BaselineAdmissionInput, mask: NDArray[np.bool_], min_load: float
) -> tuple[int, int]:
    """Check loaded CoP containment in active foot hull via point_in_polygon_2d."""
    cop = _arr(inp.cop_xy_m, "cop_xy_m", (mask.size, 2))
    hulls, fz = inp.foot_support_hulls_m, inp.foot_normal_forces_n
    if not hulls or any(len(h) < 3 or f not in fz for f, h in hulls.items()):
        raise ValueError("each foot needs >=3 hull vertices and normal-force series")
    forces = {f: _arr(fz[f], f"fz[{f}]", (mask.size,)) for f in hulls}
    loaded, exc = 0, 0
    for i in np.flatnonzero(mask):
        act = [f for f, arr in forces.items() if float(arr[i]) > 0.0]
        if sum(float(forces[f][i]) for f in act) < max(min_load, 1e-9):
            continue
        loaded += 1
        pts = [pt for f in act for pt in hulls[f]]
        hull: Sequence[tuple[float, float]] = hulls[act[0]]
        if len(act) > 1:
            hull = [pts[int(k)] for k in ConvexHull(pts).vertices]
        if not point_in_polygon_2d((float(cop[i, 0]), float(cop[i, 1])), hull):
            exc += 1
    return loaded, exc


def evaluate_canonical_baseline_admission(
    admission_input: BaselineAdmissionInput,
    *,
    thresholds: BaselineAdmissionThresholds | None = None,
) -> CanonicalBaselineAdmissionResult:
    """Evaluate all canonical-v2 MuJoCo baseline admission gates (fail-closed)."""
    inp, cfg = admission_input, thresholds or BaselineAdmissionThresholds()
    for name in ("body_weight_n", "height_m", "impact_time_s", "impact_window_s"):
        _real(getattr(inp, name), name)
    t, bw, h = _times(inp.times_s), inp.body_weight_n, inp.height_m
    tq, span = inp.torque_decomposition, inp.candidate_interval_s
    if tq.realized.shape[0] != t.size:
        raise ValueError("torque_decomposition sample count must match times_s")
    mask = _mask(None if span is None else (t >= span[0]) & (t <= span[1]), t.size)
    rw = finite_real_array(inp.root_wrench, "root_wrench")
    cs = {k: finite_real_array(v, k)[mask] for k, v in inp.root_wrench_causes.items()}
    audit = _rwa.audit_root_wrench(
        times_s=t[mask],
        root_wrench=rw[mask],
        body_weight_n=bw,
        height_m=h,
        impact_time_s=inp.impact_time_s,
        impact_window_s=inp.impact_window_s,
        causes=cs,
    )
    ri = finite_real_array(inp.impact_impulse_realized, "impact_impulse_realized")
    rf = finite_real_array(inp.impact_impulse_reference, "impact_impulse_reference")
    if ri.shape != rf.shape or ri.ndim > 1 or float(np.linalg.norm(rf)) <= 0.0:
        raise ValueError("impact impulses require matching shape and non-zero ref")
    ref = _arr(inp.reference_q_rad, "reference_q_rad", tq.realized.shape)
    rms, rep_ok, down = float("inf"), False, ["missing_replay_trajectory"]
    if inp.replay_q_rad is not None:
        rep = _arr(inp.replay_q_rad, "replay_q_rad", ref.shape)
        rms = math.degrees(float(np.sqrt(np.mean((rep[mask] - ref[mask]) ** 2))))
        rep_ok = rms < cfg.replay_joint_rms_deg
        down = [] if rep_ok else [f"replay_rms={rms:.3f}>={cfg.replay_joint_rms_deg}"]
    loaded, exc = _check_cop(inp, mask, cfg.cop_min_load_bw_fraction * bw)
    hd = _arr(inp.centroidal_momentum_dot, "h_dot", (t.size, 6))[mask]
    ext = _arr(inp.external_wrench_com, "w_ext", (t.size, 6))[mask]
    cres, comps = np.abs(hd - ext), audit.components
    slip = float(np.max(np.abs(_arr(inp.stance_slip_m, "slip", (t.size,))[mask])))
    gap = float(np.max(np.abs(_arr(inp.grip_weld_gap_m, "gap", (t.size,))[mask])))
    fb = tq.feedback_rms_normalized(inp.torque_capacity_nm, mask)
    m = {
        "max_root_force_bw": max(c.max_normalized for c in comps[:3]),
        "max_root_moment_bw_height": max(c.max_normalized for c in comps[3:]),
        "impact_impulse_error": float(np.linalg.norm(ri - rf) / np.linalg.norm(rf)),
        "max_stance_slip_m": slip,
        "max_grip_weld_gap_m": gap,
        "replay_joint_rms_deg": rms,
        "cop_loaded_frames": float(loaded),
        "cop_excursion_frames": float(exc),
        "max_centroidal_force_bw": float(np.max(cres[:, :3]) / bw),
        "max_centroidal_moment_bw_height": float(np.max(cres[:, 3:]) / (bw * h)),
        "feedback_rms_capacity": fb,
    }
    out = [name for name, k, attr in _GATES if m[k] >= getattr(cfg, attr)]
    if inp.swing_phases_s is not None:
        cap, phases = inp.torque_capacity_nm, inp.swing_phases_s
        for name, v in tq.phase_feedback_rms_normalized(cap, t, phases, mask).items():
            m[f"feedback_rms_capacity.{name}"] = v
            if v >= cfg.feedback_rms_capacity_fraction:
                out.append(f"phase_feedback_rms:{name}")
    if not rep_ok:
        out.append("replay_joint_rms")
    if loaded == 0 or exc > 0:
        out.append("cop_outside_support_hull")
    cf, cm = cfg.centroidal_force_bw_fraction, cfg.centroidal_moment_bw_height_fraction
    mf, mm = m["max_centroidal_force_bw"], m["max_centroidal_moment_bw_height"]
    if mf >= cf or mm >= cm:
        out.append("centroidal_momentum_closure")
    rec = AdmittedIntervalRecord.build(
        t, candidate_interval=span, replay_passed=rep_ok, downgrade_reasons=down
    )
    work = tq.mechanical_work_audit(t, inp.qd_rad_s, mask=mask)
    return CanonicalBaselineAdmissionResult(
        not out, tuple(out), rec, audit, m, work, cfg
    )
