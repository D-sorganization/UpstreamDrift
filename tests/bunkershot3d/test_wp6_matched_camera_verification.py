"""TDD tests for WP-6 matched-camera verification and tier selection (#15805)."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pytest

from bunkershot3d.exceptions import BunkerShot3DValueError
from bunkershot3d.fields import playback_timeline as pt
from bunkershot3d.fields.schema import ParticleKind
from bunkershot3d.geometry.delivery import DeliveryCondition, entry_velocity_m_s
from bunkershot3d.geometry.orientation_audit import audit_clubhead_orientation
from bunkershot3d.geometry.presets import get_preset
from bunkershot3d.metrics import matched_camera_verification as mcv
from bunkershot3d.metrics import realism_diagnostics as rd
from bunkershot3d.solvers.envelope import EnvelopeStatus
from bunkershot3d.solvers.protocol import FidelityTier
from src.shared.python.core.physics_constants import GRAVITY_M_S2

pytestmark = pytest.mark.unit
_ID = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_BND = (-0.25, 0.45, -0.05, 0.25)
_F0, _F1, _BV = FidelityTier.F0, FidelityTier.F1, EnvelopeStatus.BEYOND_VALIDATION
_B, _T, _P, _C = pt.BallState, pt.TimelineFrame, pt.ShotPhase, pt.ClubheadPose
_build = mcv.build_matched_camera_verification_package
_rnd, _sel = mcv.render_four_frame_strip_rgba, mcv.select_default_playback_tier


def _tl(
    t: FidelityTier, *, z0: float | None = None, tol: float = 1e-3
) -> pt.ShotPlaybackTimeline:
    """Build a continuous 4-phase ShotPlaybackTimeline fixture for F0 or F1."""
    z = pt.BALL_DIAMETER_M / 2.0 - 0.005 if z0 is None else z0
    p, v = np.array([[0.0, 0.0, -0.004]]), np.array([[4.0, 0.0, 3.0]])
    k, g = ParticleKind.MATERIAL_POINT, float(GRAVITY_M_S2)
    sn = (lambda x: pt.ParticleSnapshot(x, p, v, k)) if t is _F1 else (lambda _x: None)
    tau = (6.0 + math.sqrt(36.0 + 2.0 * g * 0.045)) / g
    c, b2 = _C((0.02, 0.0, 0.01), _ID), _B((0.035, 0.0, 0.045), (8.0, 0.0, 6.0))
    b1 = _B((0.01, 0.0, 0.015), (4.0, 0.0, 3.5))
    b3 = _B((0.035 + 8.0 * tau, 0.0, 0.0), (8.0, 0.0, 6.0 - g * tau))
    imp = [
        _T(0, 0.0, _P.ADDRESS, _B((0.0, 0.0, z), burial_depth_m=0.005), c, sn(0.0)),
        _T(1, 0.02, _P.SAND_IMPACT, b1, c, sn(0.02)),
        _T(2, 0.05, _P.SAND_EXIT, b2, c, sn(0.05)),
    ]
    flt = [_T(3, 0.05, _P.FLIGHT, b2, c), _T(4, 0.05 + tau, _P.FLIGHT, b3, c)]
    return pt.build_shot_playback_timeline(
        impact_frames=imp,
        flight_frames=flt,
        fidelity_tier=t,
        verdict_status=_BV,
        verdict_summary="ADR-0032/0033",
        free_surface_height_m=z - pt.BALL_DIAMETER_M / 2.0 + 0.005,
        handoff_tolerance_m=tol,
    )


def _sf(t: str, el: float = 12.0, az: float = 180.0) -> list[rd.VerificationStripFrame]:
    """Build 4 matched-camera strip frames covering canonical WP-6 phases."""
    sp = (("address", 0.0), ("sand_entry", 0.02), ("release", 0.05), ("landing", 1.25))
    c = rd.VerificationStripFrame
    return [c(p, x, el, az, t, "beyond_validation") for p, x in sp]


def _run(**kw: Any) -> mcv.MatchedCameraComparisonPackage:
    """Build a MatchedCameraComparisonPackage from concise test overrides."""
    vel = entry_velocity_m_s(speed_m_s=25.0, attack_angle_deg=-6.0).copy()
    vel[0] = -vel[0] if kw.get("rev") else vel[0]
    geo = get_preset("acushnet_example_1").geometry
    pos = np.outer(np.arange(4) * 0.002, vel)
    aud = audit_clubhead_orientation(geo, pos, delivery=DeliveryCondition(10.0, -6.0))
    tier: FidelityTier = kw.get("tier", _F1)
    ang, spin = float(kw.get("ang", 36.0)), float(kw.get("spin", 6000.0))
    rl = rd.evaluate_bunker_realism_targets(ang, spin, 12.0, _BV, fidelity_tier=tier)
    cv = (0.35, 0.0, 0.28)
    cp = rd.check_sand_ball_momentum_coupling(cv, cv) if kw.get("mc", True) else None
    sfs = (_sf("F0"), kw.get("f1") or _sf(tier.value))
    tls, bs = (_tl(_F0), kw.get("tl") or _tl(tier)), (_BND, kw.get("b2", _BND))
    return _build(
        tls, sfs, bs, aud, rl, momentum_coupling=cp, tier_selection=kw.get("ts")
    )


def test_select_default_playback_tier_f1_and_honest_f0_fallback() -> None:
    """Select F1 when available and honest F0 fallback with ADR-0032/0033 verdict."""
    f1, f0 = _sel(True), _sel(False)
    assert isinstance(f1, mcv.TierSelectionResult) and f1.selected_tier is _F1
    assert f1.f1_available and not f1.is_fallback and f1.tier_label.startswith("F1")
    assert f1.verdict_status is _BV and "ADR-0032" in f1.adr_references
    assert f0.selected_tier is _F0 and not f0.f1_available and f0.is_fallback
    assert f0.tier_label.startswith("F0") and "unavailable" in f0.tier_label.lower()
    assert f0.verdict_status is _BV and "ADR-0033" in f0.adr_references
    with pytest.raises(FrozenInstanceError):
        f0.selected_tier = _F1  # type: ignore[misc]
    with pytest.raises(BunkerShot3DValueError):
        _sel("false")  # type: ignore[arg-type]
    with pytest.raises(BunkerShot3DValueError, match="refused"):
        _sel(True, f1_verdict_status=EnvelopeStatus.REFUSED)


def test_build_matched_camera_package_passes_all_wp6_gates_for_f1() -> None:
    """Verified F0->F1 comparison passes every WP-6 owner review gate."""
    pkg = _run()
    g = pkg.gates
    assert isinstance(pkg, mcv.MatchedCameraComparisonPackage) and g.passed
    assert not g.failures and g.forward_club_travel_ok and g.ball_visibility_ok
    assert g.continuity_lt_1mm_ok and g.max_handoff_jump_m < 1e-3
    assert g.launch_angle_30_45_ok and g.backspin_4000_8000_ok
    assert g.tier_verdict_stamps_ok and g.sand_driven_lift_ok is True
    assert pkg.stamp_metadata["candidate_tier"] == "F1"
    assert pkg.stamp_metadata["overall_verdict_status"] == "beyond_validation"
    with pytest.raises(FrozenInstanceError):
        pkg.camera_bounds = (0.0, 1.0, 0.0, 1.0)  # type: ignore[misc]


def test_build_matched_camera_package_fails_on_camera_and_gate_violations() -> None:
    """Mismatched cameras, bad metrics, travel, continuity, lift, and masking fail."""
    cases = (
        ({"f1": _sf("F1", el=18.0)}, "elevation_deg"),
        ({"f1": _sf("F1", az=90.0)}, "azimuth_deg"),
        ({"b2": (-0.3, 0.45, -0.05, 0.25)}, "camera_bounds"),
        ({"rev": True}, "forward club travel"),
        ({"ang": 24.0}, "launch_angle_deg"),
        ({"spin": 3500.0}, "backspin_rpm"),
        ({"mc": False}, "sand-driven lift"),
        ({"tl": _tl(_F1, z0=-0.05)}, "visibility"),
        ({"tl": _tl(_F1, tol=0.005)}, "continuity"),
    )
    for kw, pat in cases:
        with pytest.raises(BunkerShot3DValueError, match=pat):
            _run(**kw)
    pkg0 = _run(tier=_F0, mc=False, ts=_sel(False))
    assert pkg0.gates.passed and pkg0.gates.sand_driven_lift_ok is None
    with pytest.raises(BunkerShot3DValueError, match="tier"):
        _run(tier=_F0, mc=False, ts=_sel(True))


def test_render_four_frame_strip_rgba(monkeypatch: pytest.MonkeyPatch) -> None:
    """Headless 4-panel renderer produces deterministic RGBA + PNG with stamps."""
    monkeypatch.delenv("DISPLAY", raising=False)
    pkg = _run()
    b_tl, c_tl = pkg.timelines
    kw: dict[str, Any] = {"camera_bounds": pkg.camera_bounds, "baseline_timeline": b_tl}
    r1, p1, meta = _rnd(pkg.strip, candidate_timeline=c_tl, **kw)
    assert pkg.strip_rgba is not None and pkg.strip_png is not None
    assert meta["phases"] == ("address", "sand_entry", "release", "landing")
    assert r1.shape == (180, 480, 4) and r1.dtype == np.uint8
    assert not r1.flags.writeable and np.array_equal(r1, pkg.strip_rgba)
    assert p1 == pkg.strip_png and p1.startswith(b"\x89PNG\r\n\x1a\n")
    assert b"beyond_validation" in p1 and b"F1" in p1
    assert np.unique(r1.reshape(-1, 4), axis=0).shape[0] >= 4
    assert meta["candidate_tier"] == "F1"
