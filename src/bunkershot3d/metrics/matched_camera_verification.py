"""WP-6 matched-camera verification, tier selection, and 4-panel renderer (#15805)."""

from __future__ import annotations

import math
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..exceptions import BunkerShot3DValueError
from ..fields import playback_timeline as pt
from ..geometry.orientation_audit import OrientationAuditResult
from ..solvers.envelope import EnvelopeStatus
from ..solvers.protocol import FidelityTier
from . import realism_diagnostics as rd

__all__ = [
    "MatchedCameraComparisonPackage",
    "TierSelectionResult",
    "Wp6OwnerReviewGates",
    "build_matched_camera_verification_package",
    "render_four_frame_strip_rgba",
    "select_default_playback_tier",
]

Bounds2D = tuple[float, float, float, float]
_SAND = frozenset(
    {pt.ShotPhase.ADDRESS, pt.ShotPhase.SAND_IMPACT, pt.ShotPhase.SAND_EXIT}
)
_BG, _BRD, _SND = (20, 24, 32, 255), (68, 76, 92, 255), (194, 178, 128, 255)
_CLB, _BAL, _PRT = (96, 165, 250, 255), (250, 250, 210, 255), (46, 229, 157, 255)
_BADGE = {FidelityTier.F1: _PRT, FidelityTier.F0: (245, 158, 11, 255)}


def _bounds(name: str, val: Bounds2D) -> Bounds2D:
    """Validate finite 2-D camera bounds ``(u_min, u_max, w_min, w_max)``."""
    v = tuple(float(x) for x in val)
    if len(v) != 4 or not all(math.isfinite(x) for x in v):
        raise BunkerShot3DValueError(f"{name} must have 4 finite bounds")
    if v[0] >= v[1] or v[2] >= v[3]:
        raise BunkerShot3DValueError(f"{name} requires min < max")
    return (v[0], v[1], v[2], v[3])


@dataclass(frozen=True, slots=True)
class TierSelectionResult:
    """Honest ADR-0032/0033 playback tier selection outcome."""

    selected_tier: FidelityTier
    f1_available: bool
    is_fallback: bool
    tier_label: str
    verdict_status: EnvelopeStatus
    verdict_summary: str
    adr_references: tuple[str, ...] = ("ADR-0032", "ADR-0033")

    def __post_init__(self) -> None:
        """Enforce tier honesty and non-empty ADR-0032/0033 verdict stamps."""
        if not isinstance(self.f1_available, bool):
            raise BunkerShot3DValueError("f1_available must be a bool")
        t = FidelityTier(str(self.selected_tier))
        st = EnvelopeStatus(str(self.verdict_status))
        lb, sm = str(self.tier_label).strip(), str(self.verdict_summary).strip()
        exp = FidelityTier.F1 if self.f1_available else FidelityTier.F0
        bad = not lb or not sm or t is not exp or self.is_fallback == self.f1_available
        if bad or not lb.startswith(t.value):
            raise BunkerShot3DValueError("invalid or dishonest tier selection")
        object.__setattr__(self, "selected_tier", t)
        object.__setattr__(self, "verdict_status", st)


@dataclass(frozen=True, slots=True)
class Wp6OwnerReviewGates:
    """Checklist of WP-6 owner review gates for matched-camera verification."""

    forward_club_travel_ok: bool
    ball_visibility_ok: bool
    continuity_lt_1mm_ok: bool
    max_handoff_jump_m: float
    launch_angle_30_45_ok: bool
    backspin_4000_8000_ok: bool
    tier_verdict_stamps_ok: bool
    sand_driven_lift_ok: bool | None
    passed: bool
    failures: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate handoff jump finiteness and pass/failure consistency."""
        jump = float(self.max_handoff_jump_m)
        if not math.isfinite(jump) or jump < 0.0 or self.passed == bool(self.failures):
            raise BunkerShot3DValueError("invalid gate jump or passed state")
        object.__setattr__(self, "max_handoff_jump_m", jump)


@dataclass(frozen=True, slots=True, eq=False)
class MatchedCameraComparisonPackage:
    """Complete WP-6 matched-camera before/after verification package."""

    tier_selection: TierSelectionResult
    strip: rd.FourFrameVerificationStrip
    camera_bounds: Bounds2D
    timelines: tuple[pt.ShotPlaybackTimeline, pt.ShotPlaybackTimeline]
    orientation_audit: OrientationAuditResult
    realism_evaluation: rd.BunkerRealismEvaluation
    gates: Wp6OwnerReviewGates
    strip_rgba: NDArray[np.uint8] | None = None
    strip_png: bytes | None = None
    stamp_metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate camera bounds, gate pass state, and freeze buffers."""
        object.__setattr__(self, "camera_bounds", _bounds("bounds", self.camera_bounds))
        if not self.gates.passed:
            raise BunkerShot3DValueError("; ".join(self.gates.failures))
        if self.strip_rgba is not None:
            buf = np.array(self.strip_rgba, dtype=np.uint8, copy=True)
            buf.flags.writeable = False
            object.__setattr__(self, "strip_rgba", buf)
        meta = MappingProxyType(dict(self.stamp_metadata))
        object.__setattr__(self, "stamp_metadata", meta)


def select_default_playback_tier(
    f1_available: bool,
    *,
    f1_verdict_status: EnvelopeStatus | str = EnvelopeStatus.BEYOND_VALIDATION,
    f0_verdict_status: EnvelopeStatus | str = EnvelopeStatus.BEYOND_VALIDATION,
    reason: str = "",
) -> TierSelectionResult:
    """Select F1 when available or honestly fall back to F0 without masking."""
    if not isinstance(f1_available, bool):
        raise BunkerShot3DValueError("f1_available must be a bool")
    raw = f1_verdict_status if f1_available else f0_verdict_status
    try:
        st = EnvelopeStatus(str(raw))
    except ValueError as exc:
        raise BunkerShot3DValueError(f"unknown verdict_status: {raw!r}") from exc
    if st is EnvelopeStatus.REFUSED:
        raise BunkerShot3DValueError("selected playback tier verdict is refused")
    if f1_available:
        msg = reason.strip() or f"F1 selected ({st.value}; ADR-0032/ADR-0033)"
        lbl = "F1 (2-D plane-strain MPM continuum)"
        return TierSelectionResult(FidelityTier.F1, True, False, lbl, st, msg)
    fb = reason.strip() or f"F0 fallback, F1 unavailable ({st.value}; ADR-0032/0033)"
    lbl = "F0 (Dynamic RFT analytic fallback; F1 unavailable)"
    return TierSelectionResult(FidelityTier.F0, False, True, lbl, st, fb)


def _check_continuity(tl: pt.ShotPlaybackTimeline) -> tuple[bool, float]:
    """Verify < 1 mm phase-handoff continuity across the entire timeline."""
    tol, frms, mj = pt.MAX_HANDOFF_JUMP_M, tl.frames, 0.0
    if tl.handoff_tolerance_m > tol + 1e-12:
        return False, float(tl.handoff_tolerance_m)
    for a, b in zip(frms, frms[1:], strict=False):
        if a.phase in _SAND and b.phase is pt.ShotPhase.FLIGHT:
            mj = max(mj, pt.verify_handoff_continuity(a, b, max_jump_m=tol))
        elif a.phase is pt.ShotPhase.FLIGHT and b.phase is pt.ShotPhase.GREEN_ROLLOUT:
            mj = max(mj, pt.verify_handoff_continuity(a.ball, b.ball, max_jump_m=tol))
    return mj < tol, mj


def _evaluate_gates(
    tl: pt.ShotPlaybackTimeline,
    strip: rd.FourFrameVerificationStrip,
    ts: TierSelectionResult,
    audit: OrientationAuditResult,
    ev: rd.BunkerRealismEvaluation,
    mc: rd.MomentumCouplingReport | None,
) -> tuple[Wp6OwnerReviewGates, rd.BunkerRealismEvaluation]:
    """Evaluate every WP-6 owner review gate and return gates + realism eval."""
    fwd = audit.passed and not audit.is_backward_travel
    a0, t, v = tl.frames[0], tl.fidelity_tier, tl.verdict_status
    vis = a0.phase is pt.ShotPhase.ADDRESS and a0.ball.is_visible_above_sand
    cont, max_j = _check_continuity(tl)
    ev_a = (ev.launch_angle_deg, ev.backspin_rpm, ev.carry_m, ev.verdict_status)
    rl = rd.evaluate_bunker_realism_targets(
        *ev_a, fidelity_tier=ev.fidelity_tier, min_carry_m=ev.min_carry_m
    )
    st_ok = (
        t is ts.selected_tier is strip.candidate_tier is rl.fidelity_tier
        and v is ts.verdict_status is strip.candidate_verdict_status
        and v is rl.verdict_status is not EnvelopeStatus.REFUSED
    )
    lift: bool | None = None if mc is None else mc.within_tolerance
    if t is FidelityTier.F1:
        ph = (pt.ShotPhase.SAND_EXIT, pt.ShotPhase.FLIGHT)
        up = any(f.phase in ph and f.ball.velocity_m_s[2] > 0.0 for f in tl.frames)
        g = mc.p_ball_gain_kg_mps if mc else ()
        ok = bool(mc and mc.within_tolerance and len(g) > 1 and g[-1] > 0)
        lift = ok and mc is not None and mc.integrated_impulse_Ns[-1] > 0 and up
    checks = (
        (fwd, "forward club travel gate failed"),
        (vis, "ball visibility at address failed"),
        (cont, f"handoff continuity >= 1 mm ({max_j * 1e3:.3f} mm)"),
        (st_ok, "tier/verdict stamps mismatch or refused"),
        (lift is not False, "F1 sand-driven lift gate failed"),
    )
    fails = (*rl.failures, *(m for ok, m in checks if not ok))
    g_a = (fwd, vis, cont, max_j, rl.launch_angle_ok, rl.backspin_ok)
    return Wp6OwnerReviewGates(*g_a, st_ok, lift, not fails, fails), rl


def _encode_png(rgba: NDArray[np.uint8], meta: Mapping[str, Any]) -> bytes:
    """Encode a deterministic RGBA array and tEXt stamp chunks to PNG bytes."""

    def ck(tag: bytes, data: bytes) -> bytes:
        crc = struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        return struct.pack(">I", len(data)) + tag + data + crc

    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[r].tobytes() for r in range(h))
    ihdr = ck(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
    raw_m = sorted(meta.items())
    txt = [ck(b"tEXt", f"{k}\x00{v}".encode("latin1")) for k, v in raw_m]
    idat, iend = ck(b"IDAT", zlib.compress(raw, 6)), ck(b"IEND", b"")
    return b"".join([b"\x89PNG\r\n\x1a\n", ihdr, *txt, idat, iend])


def _draw_panel(
    sf: rd.VerificationStripFrame,
    tl: pt.ShotPlaybackTimeline | None,
    b: Bounds2D,
    pw: int,
    ph: int,
) -> NDArray[np.uint8]:
    """Render one deterministic orthographic verification panel."""
    el, az = math.radians(sf.elevation_deg), math.radians(sf.azimuth_deg)
    u0, u1, w0, w1 = b
    panel = np.empty((ph, pw, 4), dtype=np.uint8)
    panel[:, :], panel[0, :], panel[-1, :] = _BG, _BRD, _BRD
    panel[:, 0], panel[:, -1] = _BRD, _BRD
    panel[1:5, 1 : pw - 1] = _BADGE[FidelityTier(str(sf.fidelity_tier))]
    yy, xx = np.ogrid[:ph, :pw]

    def dot(p3: tuple[float, float, float], rad: int, rgba: tuple[int, ...]) -> int:
        u = -p3[0] * math.cos(az) - p3[1] * math.sin(az)
        d = p3[0] * math.sin(az) - p3[1] * math.cos(az)
        w = p3[2] * math.cos(el) + d * math.sin(el)
        cx = round((u - u0) / (u1 - u0) * (pw - 1))
        cy = round((w1 - w) / (w1 - w0) * (ph - 1))
        if rad >= 0:
            panel[(xx - cx) ** 2 + (yy - cy) ** 2 <= rad * rad] = rgba
        return cy

    sy = dot((0.0, 0.0, 0.0 if tl is None else tl.free_surface_height_m), -1, _SND)
    if 0 <= sy < ph:
        panel[sy, 1 : pw - 1] = _SND
    if tl is not None:
        tf = min(tl.frames, key=lambda f: abs(f.time_s - sf.time_s))
        pts = () if tf.particles is None else tf.particles.positions_m
        for p in pts:
            dot((float(p[0]), float(p[1]), float(p[2])), 1, _PRT)
        dot(tf.clubhead.position_m, 3, _CLB)
        dot(tf.ball.position_m, 3, _BAL)
    return panel


def render_four_frame_strip_rgba(
    strip: rd.FourFrameVerificationStrip,
    *,
    camera_bounds: Bounds2D = (-0.25, 0.45, -0.08, 0.25),
    baseline_timeline: pt.ShotPlaybackTimeline | None = None,
    candidate_timeline: pt.ShotPlaybackTimeline | None = None,
    panel_width_px: int = 120,
    panel_height_px: int = 90,
) -> tuple[NDArray[np.uint8], bytes, Mapping[str, Any]]:
    """Render deterministic 4-panel RGBA, PNG bytes, and stamp metadata."""
    b, pw, ph = _bounds("camera_bounds", camera_bounds), panel_width_px, panel_height_px
    if pw < 16 or ph < 16:
        raise BunkerShot3DValueError("panel dimensions must be >= 16 px")
    p = (
        (strip.baseline_frames, baseline_timeline),
        (strip.candidate_frames, candidate_timeline),
    )
    rows = [
        np.concatenate([_draw_panel(s, t, b, pw, ph) for s in fs], 1) for fs, t in p
    ]
    rgba = np.concatenate(rows, 0)
    rgba.flags.writeable = False
    sm = MappingProxyType({**dict(strip.metadata), "camera_bounds": b})
    return rgba, _encode_png(rgba, sm), sm


def build_matched_camera_verification_package(
    timelines: tuple[pt.ShotPlaybackTimeline, pt.ShotPlaybackTimeline],
    strip_frames: tuple[
        Sequence[rd.VerificationStripFrame], Sequence[rd.VerificationStripFrame]
    ],
    camera_bounds: tuple[Bounds2D, Bounds2D],
    orientation_audit: OrientationAuditResult,
    realism_evaluation: rd.BunkerRealismEvaluation,
    *,
    momentum_coupling: rd.MomentumCouplingReport | None = None,
    tier_selection: TierSelectionResult | None = None,
    render_strip: bool = True,
) -> MatchedCameraComparisonPackage:
    """Build and fail-closed verify a matched-camera WP-6 comparison package."""
    bb = _bounds("baseline_bounds", camera_bounds[0])
    cb = _bounds("candidate_bounds", camera_bounds[1])
    if any(abs(a - b) > 1e-6 for a, b in zip(bb, cb, strict=True)):
        raise BunkerShot3DValueError("camera_bounds mismatch between runs")
    strip = rd.build_four_frame_verification_strip(strip_frames[0], strip_frames[1])
    b_tl, c_tl = timelines
    v0 = c_tl.verdict_status
    ts = tier_selection or select_default_playback_tier(
        c_tl.fidelity_tier is FidelityTier.F1,
        f1_verdict_status=v0,
        f0_verdict_status=v0,
    )
    gates, real = _evaluate_gates(
        c_tl, strip, ts, orientation_audit, realism_evaluation, momentum_coupling
    )
    if not gates.passed:
        raise BunkerShot3DValueError("; ".join(gates.failures))
    rgba, png = (None, None)
    if render_strip:
        rgba, png, _ = render_four_frame_strip_rgba(
            strip, camera_bounds=cb, baseline_timeline=b_tl, candidate_timeline=c_tl
        )
    sm = {**dict(strip.metadata), "tier_label": ts.tier_label, "camera_bounds": cb}
    sm["is_fallback"] = ts.is_fallback
    return MatchedCameraComparisonPackage(
        ts, strip, cb, timelines, orientation_audit, real, gates, rgba, png, sm
    )
