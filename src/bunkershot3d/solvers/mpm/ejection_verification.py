"""WP-5 F1 MPM sand-driven ball ejection verification and playback (#15805)."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ...exceptions import BunkerShot3DValueError
from ...fields import playback_timeline as pt
from ...fields.schema import ParticleKind
from ...metrics.realism_diagnostics import check_sand_ball_momentum_coupling
from ...provenance.hashing import canonical_json
from ..envelope import GRAVITY_M_S2, EnvelopeStatus
from ..protocol import FidelityTier

DEFAULT_MAX_MOMENTUM_REL_ERROR = 0.02
DEFAULT_MIN_SAND_IMPULSE_SHARE = 0.50
_VERDICTS = frozenset({EnvelopeStatus.BEYOND_VALIDATION, EnvelopeStatus.REFUSED})
_SAND = frozenset(
    {pt.ShotPhase.ADDRESS, pt.ShotPhase.SAND_IMPACT, pt.ShotPhase.SAND_EXIT}
)
_SUMMARY = "F1 MPM sand-driven ejection (ADR-0032/0033)"
_EPS, _HEX_LEN = 1e-12, 64


def _pos(name: str, value: float, *, zero_ok: bool = False) -> float:
    """Validate that ``value`` is finite and positive (or non-negative)."""
    val = float(value)
    if not math.isfinite(val) or (val < 0.0 if zero_ok else val <= 0.0):
        raise BunkerShot3DValueError(f"{name} out of domain: {value!r}")
    return val


def _vec(name: str, val: ArrayLike, dim: int | None = None) -> NDArray[np.float64]:
    """Coerce ``val`` to a finite 1-D vector of length 2 or 3."""
    arr = np.asarray(val, dtype=np.float64).reshape(-1)
    valid = (2, 3) if dim is None else (dim,)
    if arr.size not in valid or not bool(np.all(np.isfinite(arr))):
        raise BunkerShot3DValueError(f"{name} must be finite with dim in {valid}")
    return arr


def _to_3d(name: str, value: ArrayLike, y_m: float) -> NDArray[np.float64]:
    """Promote ``(N, 2)`` plane-strain ``(x, z)`` arrays to ``(N, 3)``."""
    arr = np.asarray(value, dtype=np.float64)
    bad = arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] not in (2, 3)
    if bad or not bool(np.all(np.isfinite(arr))):
        raise BunkerShot3DValueError(f"{name} must be finite (N>=1, 2|3)")
    if arr.shape[1] == 3:
        return arr
    out = np.empty((arr.shape[0], 3), dtype=np.float64)
    out[:, 0], out[:, 1], out[:, 2] = arr[:, 0], y_m, arr[:, 1]
    return out


def particle_snapshot_from_mpm_state(
    time_s: float, pos_m: ArrayLike, vel_m_s: ArrayLike, *, y_m: float = 0.0
) -> pt.ParticleSnapshot:
    """Convert F1 MPM ``(x, z)`` or ``(x, y, z)`` arrays to a snapshot."""
    t_val = _pos("time_s", time_s, zero_ok=True)
    y_val = float(y_m)
    if not math.isfinite(y_val):
        raise BunkerShot3DValueError(f"y_m must be finite, got {y_m!r}")
    p3 = _to_3d("positions_m", pos_m, y_val)
    v3 = _to_3d("velocities_m_s", vel_m_s, 0.0)
    return pt.ParticleSnapshot(t_val, p3, v3, ParticleKind.MATERIAL_POINT)


class F1ParticleSnapshotRecorder:
    """``ShotFieldRecorder`` capturing synchronized MPM particle snapshots."""

    def __init__(self, *, stride: int = 1, y_m: float = 0.0) -> None:
        """Configure snapshot stride and out-of-plane coordinate."""
        step = int(stride)
        if step < 1 or not math.isfinite(float(y_m)):
            raise BunkerShot3DValueError("stride must be >= 1 and y_m finite")
        self._stride, self._y_m, self._seen = step, float(y_m), -1
        self.snapshots: list[pt.ParticleSnapshot] = []

    def begin(self, grid: Any, *, time_step_s: float, n_steps: int) -> None:
        """Reset recorded snapshots at the start of an F1 whole-shot march."""
        _ = (grid, n_steps, _pos("time_step_s", time_step_s))
        self._seen = -1
        self.snapshots.clear()

    def sample(self, time_s: float, particles: Any, section: Any) -> None:
        """Copy live MPM particles on stride without retaining mutable buffers."""
        _ = section
        self._seen += 1
        if self._seen % self._stride != 0:
            return
        pos, vel = particles.position_m, particles.velocity_m_s
        snap = particle_snapshot_from_mpm_state(time_s, pos, vel, y_m=self._y_m)
        self.snapshots.append(snap)


@dataclass(frozen=True)
class F1MomentumReconciliation:
    """Ball momentum reconciliation against gravity, sand, and other contact."""

    ball_mass_kg: float
    dt_s: float
    ball_momentum_change_ns: tuple[float, ...]
    gravity_impulse_ns: tuple[float, ...]
    sand_on_ball_impulse_ns: tuple[float, ...]
    other_contact_impulse_ns: tuple[float, ...]
    imbalance_magnitude_ns: float
    relative_error: float
    max_rel_error: float
    sand_impulse_share: float
    passed: bool
    failure_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate dimensions, finite physical scalars, and pass/fault state."""
        _pos("ball_mass_kg", self.ball_mass_kg)
        _pos("dt_s", self.dt_s)
        _pos("max_rel_error", self.max_rel_error, zero_ok=True)
        _pos("relative_error", self.relative_error, zero_ok=True)
        if (
            not math.isfinite(self.sand_impulse_share)
            or not 0.0 <= self.sand_impulse_share <= 1.0
        ):
            raise BunkerShot3DValueError("sand_impulse_share must lie in [0, 1]")
        dim = len(self.ball_momentum_change_ns)
        vecs = (
            self.gravity_impulse_ns,
            self.sand_on_ball_impulse_ns,
            self.other_contact_impulse_ns,
        )
        if dim not in (2, 3) or any(len(v) != dim for v in vecs):
            raise BunkerShot3DValueError("momentum vectors must share dim 2 or 3")
        if self.passed == bool(self.failure_reasons):
            raise BunkerShot3DValueError("passed flag must match failure_reasons")

    def to_dict(self) -> dict[str, Any]:
        """Serialize reconciliation fields into a JSON-compatible dictionary."""
        return asdict(self)


def reconcile_f1_ball_momentum(
    ball_mass_kg: float,
    v_initial_m_s: ArrayLike,
    v_final_m_s: ArrayLike,
    dt_s: float,
    sand_impulse_ns: ArrayLike,
    other_contact_impulse_ns: ArrayLike | None = None,
    *,
    max_rel_error: float = DEFAULT_MAX_MOMENTUM_REL_ERROR,
    fail_closed: bool = True,
) -> F1MomentumReconciliation:
    """Reconcile ball momentum change against ``m*g*dt + J_sand + J_other``."""
    mass, dt = _pos("ball_mass_kg", ball_mass_kg), _pos("dt_s", dt_s)
    tol = _pos("max_rel_error", max_rel_error, zero_ok=True)
    v0 = _vec("v_initial_m_s", v_initial_m_s)
    dim = int(v0.size)
    v1 = _vec("v_final_m_s", v_final_m_s, dim=dim)
    sand = _vec("sand_impulse_ns", sand_impulse_ns, dim=dim)
    other = (
        np.zeros(dim, dtype=np.float64)
        if other_contact_impulse_ns is None
        else _vec("other_contact_impulse_ns", other_contact_impulse_ns, dim=dim)
    )
    gain, g_imp = mass * (v1 - v0), np.zeros(dim, dtype=np.float64)
    g_imp[-1] = -mass * GRAVITY_M_S2 * dt
    cpl = check_sand_ball_momentum_coupling(
        gain, g_imp + sand + other, rtol=tol, atol=0.0, fail_closed=False
    )
    s_mag, o_mag = float(np.linalg.norm(sand)), float(np.linalg.norm(other))
    share = s_mag / (s_mag + o_mag) if (s_mag + o_mag) > 0.0 else 0.0
    reasons: list[str] = []
    if not cpl.within_tolerance:
        reasons.append(f"relative imbalance {cpl.relative_imbalance:.4%} > {tol:.4%}")
    if s_mag <= _EPS:
        reasons.append("sand-on-ball impulse is zero on sand-driven ejection")
    elif float(sand[-1]) < 0.0 or float(np.dot(sand, gain)) <= 0.0:
        reasons.append("sand-on-ball impulse direction is unphysical for ejection")
    elif share < DEFAULT_MIN_SAND_IMPULSE_SHARE:
        reasons.append(f"sand share {share:.3f} < {DEFAULT_MIN_SAND_IMPULSE_SHARE:.2f}")
    if fail_closed and reasons:
        raise BunkerShot3DValueError("; ".join(reasons))
    return F1MomentumReconciliation(
        mass,
        dt,
        tuple(map(float, gain)),
        tuple(map(float, g_imp)),
        tuple(map(float, sand)),
        tuple(map(float, other)),
        cpl.imbalance_magnitude_Ns,
        cpl.relative_imbalance,
        tol,
        share,
        not reasons,
        tuple(reasons),
    )


def _f1_verdict(status: EnvelopeStatus | str) -> EnvelopeStatus:
    """Normalize and enforce ADR-0032/0033 F1 verdict ceiling."""
    try:
        res = status if isinstance(status, EnvelopeStatus) else EnvelopeStatus(status)
    except ValueError as exc:
        raise BunkerShot3DValueError(f"unknown verdict_status: {status!r}") from exc
    if res not in _VERDICTS:
        raise BunkerShot3DValueError("F1 verdict cannot exceed BEYOND_VALIDATION")
    return res


def build_f1_particle_playback_timeline(
    impact_frames: Sequence[pt.TimelineFrame],
    flight_frames: Sequence[pt.TimelineFrame] = (),
    rollout_frames: Sequence[pt.TimelineFrame] = (),
    *,
    verdict_status: EnvelopeStatus | str = EnvelopeStatus.BEYOND_VALIDATION,
    verdict_summary: str = _SUMMARY,
    free_surface_height_m: float = 0.0,
    handoff_tolerance_m: float = pt.MAX_HANDOFF_JUMP_M,
) -> pt.ShotPlaybackTimeline:
    """Build a validated F1 ``ShotPlaybackTimeline`` with MPM snapshots."""
    status = _f1_verdict(verdict_status)
    if not impact_frames or any(f.particles is None for f in impact_frames):
        raise BunkerShot3DValueError("F1 impact requires non-empty particle snapshots")
    for frame in (*impact_frames, *flight_frames, *rollout_frames):
        snap = frame.particles
        if snap is not None and snap.particle_kind is not ParticleKind.MATERIAL_POINT:
            raise BunkerShot3DValueError("F1 timeline requires MATERIAL_POINT")
    return pt.build_shot_playback_timeline(
        impact_frames=impact_frames,
        flight_frames=flight_frames,
        rollout_frames=rollout_frames,
        fidelity_tier=FidelityTier.F1,
        verdict_status=status,
        verdict_summary=verdict_summary,
        free_surface_height_m=free_surface_height_m,
        handoff_tolerance_m=handoff_tolerance_m,
    )


@dataclass(frozen=True)
class F1EjectionVerificationReport:
    """Deterministic verification report uniting momentum and F1 playback."""

    reconciliation: F1MomentumReconciliation
    timeline: pt.ShotPlaybackTimeline
    fidelity_tier: FidelityTier
    verdict_status: EnvelopeStatus
    handoff_jump_m: float
    passed: bool
    failure_reasons: tuple[str, ...] = ()
    report_digest: str = ""

    def __post_init__(self) -> None:
        """Enforce F1 tier honesty, continuity bounds, and SHA-256 digest."""
        tl, tier = self.timeline, self.fidelity_tier
        if tier is not FidelityTier.F1 or tl.fidelity_tier is not FidelityTier.F1:
            raise BunkerShot3DValueError("report and timeline require FidelityTier.F1")
        _f1_verdict(self.verdict_status)
        if tl.verdict_status is not self.verdict_status:
            raise BunkerShot3DValueError("verdict_status must match timeline")
        jump = _pos("handoff_jump_m", self.handoff_jump_m, zero_ok=True)
        if jump >= tl.handoff_tolerance_m or self.passed == bool(self.failure_reasons):
            raise BunkerShot3DValueError(
                "invalid handoff_jump_m or passed/reasons state"
            )
        payload = self.to_dict()
        payload.pop("report_digest", None)
        digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
        if not self.report_digest:
            object.__setattr__(self, "report_digest", digest)
        elif self.report_digest != digest or len(self.report_digest) != _HEX_LEN:
            raise BunkerShot3DValueError("report_digest mismatch")

    def to_dict(self) -> dict[str, Any]:
        """Serialize verification report into a deterministic dictionary."""
        tl, tier, verdict = self.timeline, self.fidelity_tier, self.verdict_status
        return {
            "fidelity_tier": tier.value,
            "verdict_status": verdict.value,
            "handoff_jump_m": float(self.handoff_jump_m),
            "n_timeline_frames": len(tl.frames),
            "timeline_digest": tl.source_digest,
            "reconciliation": self.reconciliation.to_dict(),
            "passed": bool(self.passed),
            "failure_reasons": list(self.failure_reasons),
            "report_digest": self.report_digest,
        }

    def to_json(self) -> str:
        """Serialize verification report into canonical JSON text."""
        return canonical_json(self.to_dict())


def verify_f1_mpm_ejection(
    reconciliation: F1MomentumReconciliation,
    timeline: pt.ShotPlaybackTimeline,
    *,
    fail_closed: bool = True,
) -> F1EjectionVerificationReport:
    """Verify F1 momentum reconciliation alongside particle playback."""
    if timeline.fidelity_tier is not FidelityTier.F1:
        raise BunkerShot3DValueError("verify_f1_mpm_ejection requires F1 timeline")
    status = _f1_verdict(timeline.verdict_status)
    frames, tol, jump_m = timeline.frames, timeline.handoff_tolerance_m, 0.0
    for prev, curr in zip(frames, frames[1:], strict=False):
        if prev.phase in _SAND and curr.phase is pt.ShotPhase.FLIGHT:
            jump_m = pt.verify_handoff_continuity(prev, curr, max_jump_m=tol)
            break
    reasons = list(reconciliation.failure_reasons)
    if status is EnvelopeStatus.REFUSED:
        reasons.append("verdict_status is refused")
    if fail_closed and reasons:
        raise BunkerShot3DValueError("; ".join(reasons))
    ok = not reasons
    return F1EjectionVerificationReport(
        reconciliation, timeline, FidelityTier.F1, status, jump_m, ok, tuple(reasons)
    )
